import asyncio
import json
import os
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from model2vec import StaticModel

from semble.cache import save_index_to_cache
from semble.index import SembleIndex
from semble.mcp import _CACHE_MAX_SIZE, _IndexCache, create_server, serve
from semble.types import Chunk, ContentType, SearchResult
from semble.utils import format_results, is_git_url, resolve_chunk
from tests.conftest import make_chunk


def _tool_text(result: Any) -> str:
    """Extract the text string from an MCP call_tool result."""
    return result.content[0].text


async def _call_tool(
    cache: _IndexCache,
    tool: str,
    args: dict[str, Any],
    *,
    index_method: str,
    index_return: list[SearchResult],
    index_chunks: list[Chunk] | None = None,
) -> str:
    """Patch SembleIndex.from_path with a fake index and invoke the tool, returning the text."""
    fake_index = MagicMock(sources={})
    getattr(fake_index, index_method).return_value = index_return
    if index_chunks is not None:
        fake_index.chunks = index_chunks
    with patch("semble.mcp.SembleIndex.from_path", return_value=fake_index):
        server = create_server(cache)
        result = await server.call_tool(tool, args)
    return _tool_text(result)


@pytest.fixture()
def cache() -> _IndexCache:
    """An _IndexCache backed by a stub model."""
    c = _IndexCache()
    c._model_path = "/fake/model"
    c._model_ready.set()
    return c


def test_resolve_chunk() -> None:
    """_resolve_chunk returns the correct chunk and handles boundary and miss cases."""
    interior = make_chunk("line1\nline2\nline3", "src/a.py")  # start=1, end=3
    boundary = make_chunk("last line", "src/a.py")  # start=1, end=1 (single-line)

    # Line strictly inside a multi-line chunk hits the early-return path.
    assert resolve_chunk([interior], "src/a.py", 2) is interior

    # Line equal to end_line of a single-line chunk hits the fallback path.
    assert resolve_chunk([boundary], "src/a.py", 1) is boundary

    # Unknown file returns None.
    assert resolve_chunk([interior], "src/other.py", 1) is None

    # Line out of range returns None.
    assert resolve_chunk([interior], "src/a.py", 99) is None

    # Separator mismatch (e.g. backslash-stored path, forward-slash query) still matches.
    backslash_chunk = make_chunk("line1\nline2\nline3", "src\\a.py")
    assert resolve_chunk([backslash_chunk], "src/a.py", 2) is backslash_chunk


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("https://github.com/org/repo", True),
        ("http://github.com/org/repo", True),
        ("git://github.com/org/repo", True),
        ("ssh://git@github.com/org/repo", True),
        ("git+ssh://git@github.com/org/repo", True),
        ("file:///tmp/repo", True),
        ("git@github.com:org/repo", True),  # scp-like
        ("/local/path/to/repo", False),
        ("./relative/path", False),
        ("repo_name", False),
    ],
)
def test_is_git_url(path: str, expected: bool) -> None:
    """Remote git URLs are detected; local paths are not."""
    assert is_git_url(path) is expected


@pytest.mark.parametrize(
    ("max_snippet_lines", "has_content", "content_key"),
    [
        (None, True, "content"),
        (3, True, "content"),
        (0, False, None),
    ],
    ids=["full", "truncated", "location_only"],
)
def test_format_results(max_snippet_lines: int | None, has_content: bool, content_key: str | None) -> None:
    """format_results: consistent flat schema regardless of max_snippet_lines."""
    empty_out = format_results("query", [], max_snippet_lines)
    assert empty_out == {"query": "query", "results": []}

    chunks = [make_chunk(f"line1\nline2\nline3\nline4\ndef fn_{i}(): pass", f"f{i}.py") for i in range(3)]
    results = [SearchResult(chunk=c, score=round(0.1 * (i + 1), 3)) for i, c in enumerate(chunks)]
    out = format_results("foo", results, max_snippet_lines)
    assert out["query"] == "foo"
    for entry in out["results"]:
        assert "file_path" in entry
        assert "start_line" in entry
        assert "end_line" in entry
        assert "score" in entry
        assert "chunk" not in entry
        if has_content:
            assert content_key in entry
            if max_snippet_lines is not None:
                assert entry[content_key].count("\n") < max_snippet_lines
        else:
            assert "content" not in entry


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("source", "patch_target"),
    [
        ("local_tmp_path", "from_path"),
        ("https://github.com/org/repo", "from_git"),
    ],
    ids=["local_path", "git_url"],
)
async def test_index_cache_builds_and_caches(
    cache: _IndexCache, tmp_path: Path, source: str, patch_target: str
) -> None:
    """_IndexCache.get() builds via the correct SembleIndex.* entrypoint and caches subsequent calls."""
    resolved_source = str(tmp_path) if source == "local_tmp_path" else source
    fake_index = MagicMock()
    with (
        patch(f"semble.mcp.SembleIndex.{patch_target}", return_value=fake_index) as mock_build,
        patch("semble.mcp.save_index_to_cache") as mock_save,
        patch("semble.mcp.is_index_current", return_value=True),
    ):
        first = await cache.get(resolved_source)
        second = await cache.get(resolved_source)
        docs_first = await cache.get(resolved_source, content=(ContentType.DOCS,))
        docs_second = await cache.get(resolved_source, content=(ContentType.DOCS,))
    assert first is fake_index
    assert second is fake_index
    assert docs_first is fake_index
    assert docs_second is fake_index
    assert [call.kwargs["content"] for call in mock_build.call_args_list] == [
        (ContentType.CODE,),
        (ContentType.DOCS,),
    ]
    assert mock_save.call_count == 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("source", "patch_target", "expected_build_calls", "validate_called"),
    [
        ("local_tmp_path", "from_path", 2, True),
        ("https://github.com/org/repo", "from_git", 1, False),
    ],
    ids=["local_path_rebuilds_when_stale", "git_url_skips_revalidation"],
)
async def test_index_cache_staleness_check_scope(
    cache: _IndexCache,
    tmp_path: Path,
    source: str,
    patch_target: str,
    expected_build_calls: int,
    validate_called: bool,
) -> None:
    """Local paths are revalidated (and rebuilt when stale) on every get(); git URLs never are."""
    resolved_source = str(tmp_path) if source == "local_tmp_path" else source
    with (
        patch(f"semble.mcp.SembleIndex.{patch_target}", return_value=MagicMock()) as mock_build,
        patch("semble.mcp.save_index_to_cache"),
        patch("semble.mcp.is_index_current", return_value=False) as mock_validate,
        # Disable the cooldown: real build duration (here, just thread-dispatch overhead) would
        # otherwise sometimes exceed the gap between the two get() calls below, flaking the test.
        patch("semble.mcp._MIN_REVALIDATE_FACTOR", 0),
    ):
        await cache.get(resolved_source)
        await cache.get(resolved_source)
    assert mock_build.call_count == expected_build_calls
    assert mock_validate.called is validate_called


@pytest.mark.anyio
async def test_index_cache_reloads_when_another_process_refreshed_the_disk_cache(
    cache: _IndexCache, mock_model: StaticModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file change is picked up even if e.g. the CLI already saved a fresh index to disk."""
    monkeypatch.setenv("SEMBLE_CACHE_LOCATION", str(tmp_path / "cache"))
    repo = tmp_path / "repo"
    repo.mkdir()
    source = repo / "app.py"
    source.write_text("def old_function(): ...\n")
    with (
        patch("semble.index.index.load_model", return_value=(mock_model, cache._model_path)),
        patch("semble.mcp._MIN_REVALIDATE_FACTOR", 0),
    ):
        before = await cache.get(str(repo))
        source.write_text("def new_function(): ...\n")
        mtime_ns = source.stat().st_mtime_ns + 1_000_000_000  # differs even on filesystems with coarse mtimes
        os.utime(source, ns=(mtime_ns, mtime_ns))
        save_index_to_cache(SembleIndex.from_path(repo, model_path=cache._model_path), str(repo))
        after = await cache.get(str(repo))
        unchanged = await cache.get(str(repo))
    assert "old_function" in before.chunks[0].content
    assert "new_function" in after.chunks[0].content
    assert unchanged is after


@pytest.mark.anyio
async def test_index_cache_skips_staleness_check_during_cooldown(cache: _IndexCache, tmp_path: Path) -> None:
    """A slow-to-build local path is not revalidated again until its cooldown elapses."""
    cache_key = cache._compute_cache_key(str(tmp_path))
    cache._tasks[cache_key] = asyncio.create_task(_succeed())
    await asyncio.sleep(0)  # let the task finish
    cache._revalidate_after[cache_key] = time.monotonic() + 30.0  # a build that took 10s, just finished
    with patch("semble.mcp.is_index_current") as mock_validate:
        await cache._evict_if_stale(cache_key)
    mock_validate.assert_not_called()


async def _succeed() -> MagicMock:
    return MagicMock()


@pytest.mark.anyio
async def test_index_cache_skips_staleness_check_for_failed_task(cache: _IndexCache, tmp_path: Path) -> None:
    """A cached entry that finished with an exception is not revalidated; it is left for the normal retry path."""

    async def _raise() -> MagicMock:
        raise RuntimeError("boom")

    cache_key = cache._compute_cache_key(str(tmp_path))
    cache._tasks[cache_key] = asyncio.create_task(_raise())
    await asyncio.sleep(0)  # let the task finish
    with patch("semble.mcp.is_index_current") as mock_validate:
        await cache._evict_if_stale(cache_key)
    mock_validate.assert_not_called()


@pytest.mark.anyio
async def test_index_cache_does_not_evict_entry_replaced_during_validation(cache: _IndexCache, tmp_path: Path) -> None:
    """If a concurrent caller already replaced a stale entry, _evict_if_stale must not evict the new one."""
    cache_key = cache._compute_cache_key(str(tmp_path))
    cache._tasks[cache_key] = asyncio.create_task(_succeed())
    await asyncio.sleep(0)
    cache._revalidate_after[cache_key] = 0.0  # cooldown already elapsed

    replacement_task = object()

    def _replace_entry_then_report_stale(*args: object, **kwargs: object) -> bool:
        # Simulate a concurrent get() winning the race and installing a fresh task first.
        cache._tasks[cache_key] = replacement_task  # type: ignore[assignment]
        return False

    with patch("semble.mcp.is_index_current", side_effect=_replace_entry_then_report_stale):
        await cache._evict_if_stale(cache_key)
    assert cache._tasks.get(cache_key) is replacement_task


@pytest.mark.anyio
async def test_index_cache_evicts_on_failure(cache: _IndexCache, tmp_path: Path) -> None:
    """A failed build evicts the entry so the next call can retry."""
    call_count = 0

    def _failing_then_ok(path: str, **kwargs: object) -> MagicMock:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("build failed")
        return MagicMock()

    with patch("semble.mcp.SembleIndex.from_path", side_effect=_failing_then_ok):
        with pytest.raises(RuntimeError, match="build failed"):
            await cache.get(str(tmp_path))
        result = await cache.get(str(tmp_path))
    assert result is not None
    assert call_count == 2


@pytest.mark.anyio
async def test_index_cache_ignores_cache_save_failure(cache: _IndexCache, tmp_path: Path) -> None:
    """A cache save failure must not fail the MCP request."""
    fake_index = MagicMock()
    with (
        patch("semble.mcp.SembleIndex.from_path", return_value=fake_index),
        patch("semble.mcp.save_index_to_cache", side_effect=RuntimeError("save failed")),
    ):
        assert await cache.get(str(tmp_path)) is fake_index


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("search", {"query": "foo", "repo": "https://github.com/x/y"}),
        ("find_related", {"file_path": "src/foo.py", "line": 1, "repo": "https://github.com/x/y"}),
    ],
)
async def test_tool_index_failure(cache: _IndexCache, tool: str, args: dict[str, object]) -> None:
    """Both tools fail the call with the indexing error, so clients see isError instead of a normal result."""
    with patch("semble.mcp.SembleIndex.from_git", side_effect=RuntimeError("clone failed")):
        server = create_server(cache)
        with pytest.raises(ToolError, match="Failed to index.*clone failed"):
            await server.call_tool(tool, args)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("tool", "args", "method", "results", "chunks", "expected_substrings"),
    [
        pytest.param(
            "search",
            {"query": "cafe", "repo": "/some/path"},
            "search",
            [SearchResult(chunk=make_chunk('def cafe():\n    return "café 咖啡"', "example.py"), score=0.9)],
            None,
            ["example.py", "0.9", "café 咖啡"],
            id="search_with_results",
        ),
        pytest.param(
            "search",
            {"query": "nothing", "repo": "/some/path"},
            "search",
            [],
            None,
            ["No results found"],
            id="search_no_results",
        ),
        pytest.param(
            "find_related",
            {"file_path": "src/foo.py", "line": 1, "repo": "/some/path"},
            "find_related",
            [SearchResult(chunk=make_chunk('def cafe():\n    return "café 咖啡"', "example.py"), score=0.8)],
            [make_chunk("class Foo: pass", "src/foo.py")],
            ["example.py", "src/foo.py:1", "0.8", "café 咖啡"],
            id="find_related_with_results",
        ),
        pytest.param(
            "find_related",
            {"file_path": "src/foo.py", "line": 1, "repo": "/some/path"},
            "find_related",
            [],
            [make_chunk("class Foo: pass", "src/foo.py")],
            ["No related chunks found"],
            id="find_related_no_results",
        ),
        pytest.param(
            "find_related",
            {"file_path": "src/unknown.py", "line": 1, "repo": "/some/path"},
            "find_related",
            [],
            [],
            ["No chunk found"],
            id="find_related_unknown_file",
        ),
    ],
)
async def test_tool_output(
    cache: _IndexCache,
    tool: str,
    args: dict[str, Any],
    method: str,
    results: list[SearchResult],
    chunks: list[Chunk] | None,
    expected_substrings: list[str],
) -> None:
    """Search and find_related format results (or an empty-state message) through the server."""
    text = await _call_tool(cache, tool, args, index_method=method, index_return=results, index_chunks=chunks)
    for substring in expected_substrings:
        assert substring in text


@pytest.mark.anyio
async def test_search_multiple_repos(cache: _IndexCache) -> None:
    """A list of repos is searched through one merged index, which is reused while its parts are unchanged."""
    merged = MagicMock(sources={"one": "/p/one", "two": "/p/two"})
    merged.search.return_value = [SearchResult(chunk=make_chunk("x = 1", "one/a.py"), score=0.9)]
    with (
        patch("semble.mcp.SembleIndex.from_path", return_value=MagicMock()),
        patch("semble.mcp.SembleIndex.merge", return_value=merged) as merge,
        patch("semble.mcp.save_index_to_cache"),
    ):
        server = create_server(cache)
        result = await server.call_tool("search", {"query": "x", "repo": ["/p/one", "/p/two"]})
        await server.call_tool("search", {"query": "x", "repo": ["/p/one", "/p/two"]})
    payload = json.loads(_tool_text(result))
    assert payload["repos"] == merged.sources
    assert payload["results"][0]["file_path"] == "one/a.py"
    merge.assert_called_once()


@pytest.mark.anyio
async def test_search_builds_exact_content_indexes(
    cache: _IndexCache,
    mock_model: StaticModel,
    tmp_project: Path,
) -> None:
    """MCP search lazily builds the exact requested content index."""
    (tmp_project / "settings.toml").write_text("project = 'semble'\n")
    expected = [
        (None, {".py"}),
        ("docs", {".md"}),
        ("config", {".toml"}),
        ("all", {".md", ".py", ".toml"}),
    ]

    with (
        patch("semble.index.index.load_model", return_value=(mock_model, "/fake/model")),
        patch("semble.mcp.save_index_to_cache"),
    ):
        server = create_server(cache)
        for content, expected_suffixes in expected:
            args = {"query": "project", "repo": str(tmp_project), "top_k": 20}
            if content is not None:
                args["content"] = content
            result = await server.call_tool("search", args)
            payload = json.loads(_tool_text(result))
            assert {Path(item["file_path"]).suffix for item in payload["results"]} == expected_suffixes


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("load_err", "stdio_yields", "port"),
    [
        (None, True, None),
        (RuntimeError("boom"), True, None),
        (None, False, None),
        (None, True, 9000),
    ],
    ids=["model_loads", "model_load_fails", "cancel_pending_init", "http"],
)
async def test_serve_runs_transport(
    load_err: Exception | None,
    stdio_yields: bool,
    port: int | None,
) -> None:
    """serve() runs stdio, or HTTP when given a port, and handles all background init outcomes without raising."""

    async def fake_run(**_: Any) -> None:
        if stdio_yields:
            await asyncio.sleep(0.05)  # let the background init task run

    load_kwargs = (
        {"side_effect": load_err} if load_err else {"return_value": (MagicMock(spec=StaticModel), "/fake/model")}
    )
    with (
        patch("semble.mcp.load_model", **load_kwargs),
        patch("mcp.server.mcpserver.MCPServer.run_stdio_async", side_effect=fake_run) as mock_stdio,
        patch("mcp.server.mcpserver.MCPServer.run_streamable_http_async", side_effect=fake_run) as mock_http,
    ):
        await serve(port=port)

    if port is None:
        mock_stdio.assert_called_once()
        mock_http.assert_not_called()
    else:
        mock_http.assert_called_once_with(port=port)
        mock_stdio.assert_not_called()


@pytest.mark.anyio
async def test_serve_opens_stdio_before_model_loads() -> None:
    """Stdio must open before load_model() finishes."""
    stdio_opened = threading.Event()

    def blocking_load_model() -> StaticModel:
        assert stdio_opened.wait(timeout=1.0), "stdio did not open"
        return MagicMock(spec=StaticModel)

    async def fake_run_stdio() -> None:
        stdio_opened.set()
        await asyncio.sleep(0.05)

    with (
        patch("semble.mcp.load_model", side_effect=blocking_load_model),
        patch("mcp.server.mcpserver.MCPServer.run_stdio_async", side_effect=fake_run_stdio),
    ):
        await serve()


@pytest.mark.anyio
async def test_index_cache_awaits_model(tmp_path: Path) -> None:
    """get() blocks until the model is installed, then concurrent callers share one build."""
    cache = _IndexCache()  # no model yet
    fake_index = MagicMock()
    with patch("semble.mcp.SembleIndex.from_path", return_value=fake_index) as from_path:
        tasks = [asyncio.create_task(cache.get(str(tmp_path))) for _ in range(2)]
        await asyncio.sleep(0.01)
        assert not any(t.done() for t in tasks), "get() must block until the model is installed"
        cache._model_path = "/fake/model"
        cache._model_ready.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)
    assert results == [fake_index, fake_index]
    from_path.assert_called_once()


@pytest.mark.anyio
async def test_index_cache_propagates_model_error(tmp_path: Path) -> None:
    """If model load fails, awaiting tool calls re-raise the original exception."""
    cache = _IndexCache()
    get_task = asyncio.create_task(cache.get(str(tmp_path)))
    await asyncio.sleep(0.01)
    assert not get_task.done()
    cache._model_error = RuntimeError("HF download failed")
    cache._model_ready.set()
    with pytest.raises(RuntimeError, match="HF download failed"):
        await asyncio.wait_for(get_task, timeout=1.0)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("repo", "tool", "extra_args", "expected"),
    [
        ("file:///home/user/secret", "search", {"query": "foo"}, "Only https://"),
        ("ssh://internal-host/repo", "search", {"query": "foo"}, "Only https://"),
        ("git@github.com:org/repo", "search", {"query": "foo"}, "Only https://"),
        ("file:///home/user/secret", "find_related", {"file_path": "src/foo.py", "line": 1}, "Only https://"),
        ("ssh://internal-host/repo", "find_related", {"file_path": "src/foo.py", "line": 1}, "Only https://"),
        ([], "search", {"query": "foo"}, "at least one"),
    ],
    ids=["file_search", "ssh_search", "scp_search", "file_find_related", "ssh_find_related", "empty_list"],
)
async def test_tool_rejects_invalid_repo(
    cache: _IndexCache, repo: str | list[str], tool: str, extra_args: dict[str, object], expected: str
) -> None:
    """Both tools reject unsafe git transport schemes (ssh://, file://, SCP-form) and an empty repo list."""
    server = create_server(cache)
    with pytest.raises(ToolError, match=expected):
        await server.call_tool(tool, {**extra_args, "repo": repo})


@pytest.mark.anyio
async def test_index_cache_lru_eviction(cache: _IndexCache, tmp_path: Path) -> None:
    """_IndexCache evicts the least-recently-used entry when the cache is full."""
    dirs = [tmp_path / str(i) for i in range(_CACHE_MAX_SIZE + 1)]
    for d in dirs:
        d.mkdir()
    with patch("semble.mcp.SembleIndex.from_path", return_value=MagicMock()):
        for d in dirs[:_CACHE_MAX_SIZE]:
            await cache.get(str(d))
        first_key = cache._compute_cache_key(str(dirs[0]))
        assert first_key in cache._tasks
        await cache.get(str(dirs[_CACHE_MAX_SIZE]))
    assert first_key not in cache._tasks
    assert len(cache._tasks) == _CACHE_MAX_SIZE


@pytest.mark.anyio
async def test_index_cache_idle_timeout_eviction(cache: _IndexCache, tmp_path: Path) -> None:
    """Entries are dropped once unused for the idle timeout, which starts after the build and resets on access."""

    def slow_build(*args: Any, **kwargs: Any) -> MagicMock:
        time.sleep(0.15)  # longer than the timeout
        return MagicMock()

    key = cache._compute_cache_key(str(tmp_path))
    with (
        patch("semble.mcp._CACHE_IDLE_TIMEOUT", 0.1),
        patch("semble.mcp.SembleIndex.from_path", side_effect=slow_build),
        patch("semble.mcp.is_index_current", return_value=True),
    ):
        await cache.get(str(tmp_path))
        assert key in cache._tasks
        first_timer = cache._idle_timers[key]
        cache._merged = ([], MagicMock())
        await cache.get(str(tmp_path))
        assert first_timer.cancelled()
        assert key in cache._tasks
        await asyncio.sleep(0.3)
    assert key not in cache._tasks
    assert key not in cache._idle_timers
    assert cache._merged is None


def test_cache_evict(cache: _IndexCache, tmp_path: Path) -> None:
    """evict() removes an existing exact cache entry."""
    key = cache._compute_cache_key(str(tmp_path))
    cache._tasks[key] = MagicMock()
    cache.evict(key)
    assert key not in cache._tasks


def test_cache_evict_missing(cache: _IndexCache, tmp_path: Path) -> None:
    """evict() on an unknown key is a no-op."""
    cache.evict(cache._compute_cache_key(str(tmp_path)))  # should not raise
