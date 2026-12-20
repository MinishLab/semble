import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from model2vec import StaticModel

from semble import SembleIndex
from semble.index.create import create_index_from_path
from semble.index.files import FileStatus, get_file_status
from semble.types import ContentType
from tests.conftest import make_chunk


@pytest.fixture
def indexed_index(mock_model: Any, tmp_project: Path) -> SembleIndex:
    """SembleIndex built from tmp_project."""
    with patch("semble.index.index.load_model", return_value=(mock_model, "")):
        return SembleIndex.from_path(tmp_project)


@pytest.mark.parametrize(
    ("content", "md_in_results"),
    [
        ([ContentType.CODE], False),
        ([ContentType.DOCS], True),
        ([ContentType.CODE, ContentType.DOCS], True),
    ],
)
def test_index_markdown_inclusion(
    mock_model: StaticModel, tmp_project: Path, content: list[ContentType], md_in_results: bool
) -> None:
    """Markdown files are excluded for code-only and included when docs is requested."""
    _, _, chunks, _ = create_index_from_path(tmp_project, mock_model, content=content)
    has_md = ".md" in {Path(c.file_path).suffix for c in chunks}
    assert has_md is md_in_results


def test_include_text_files_deprecated(mock_model: Any, tmp_project: Path) -> None:
    """include_text_files=True warns and expands to all content types; False warns and resets to code-only."""
    from semble.index.index import _ALL_CONTENT, _DEFAULT_CONTENT

    with patch("semble.index.index.load_model", return_value=(mock_model, "")):
        with pytest.warns(DeprecationWarning, match="include_text_files is deprecated"):
            idx = SembleIndex.from_path(tmp_project, include_text_files=True)
        assert idx._content == _ALL_CONTENT

        with pytest.warns(DeprecationWarning, match="include_text_files is deprecated"):
            idx = SembleIndex.from_path(tmp_project, include_text_files=False)
        assert idx._content == _DEFAULT_CONTENT


def test_from_git_include_text_files_deprecated(mock_model: Any, tmp_project: Path) -> None:
    """from_git raises DeprecationWarning when include_text_files is passed."""
    fake_result = MagicMock()
    fake_result.returncode = 0
    with patch("semble.index.index.load_model", return_value=(mock_model, "")):
        with patch("subprocess.run", return_value=fake_result):
            with patch("semble.index.index.create_index_from_path") as mock_create:
                mock_create.return_value = (MagicMock(), MagicMock(), [make_chunk("x = 1", "f.py")], {})
                with pytest.warns(DeprecationWarning, match="include_text_files is deprecated"):
                    SembleIndex.from_git("https://example.com/repo", include_text_files=True)


def test_index_empty_returns_zero_chunks(mock_model: StaticModel, tmp_path: Path) -> None:
    """Indexing an empty directory yields zero files and chunks."""
    with pytest.raises(ValueError):
        create_index_from_path(tmp_path, mock_model)


@pytest.mark.parametrize(("max_file_bytes", "indexed"), [(1_000, False), (10_000, True)])
def test_max_file_bytes(
    mock_model: StaticModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    max_file_bytes: int,
    indexed: bool,
) -> None:
    """Files over MAX_FILE_BYTES are skipped with a warning naming them; files under it are indexed."""
    monkeypatch.setattr("semble.index.files.MAX_FILE_BYTES", max_file_bytes)
    (tmp_path / "small.py").write_text("def f():\n    return 1\n")
    (tmp_path / "big.py").write_bytes(b"x = 1\n" + b"#" * 5_000)
    with caplog.at_level(logging.WARNING, logger="semble.index.create"):
        _, _, chunks, _ = create_index_from_path(tmp_path, mock_model)
    assert any(chunk.file_path.endswith("big.py") for chunk in chunks) is indexed
    assert ("big.py" in caplog.text) is not indexed


def test_tiny_invalid_utf8_file_status_does_not_crash(tmp_path: Path) -> None:
    """Tiny files with invalid UTF-8 bytes are treated as non-empty."""
    path = tmp_path / "latin1.py"
    path.write_bytes(b"\xff")
    assert get_file_status(path, path.stat()) is FileStatus.VALID


def test_merge(mock_model: Any, tmp_project: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    """A merged index prefixes paths per repo, records sources, and searches both repos at once."""
    other = tmp_path_factory.mktemp("other")
    (other / "client.py").write_text("def call_login(password):\n    return http_post('/login', password)\n")
    with patch("semble.index.index.load_model", return_value=(mock_model, "")):
        parts = [(str(tmp_project), SembleIndex.from_path(tmp_project)), (str(other), SembleIndex.from_path(other))]
    merged = SembleIndex.merge(parts)

    main, side = tmp_project.name, other.name
    assert merged.sources == {main: str(tmp_project), side: str(other)}
    assert {c.file_path for c in merged.chunks} == {f"{main}/auth.py", f"{main}/utils.py", f"{side}/client.py"}
    assert {r.chunk.file_path for r in merged.search("login password", top_k=5)} >= {
        f"{main}/auth.py",
        f"{side}/client.py",
    }
    seed = next(c for c in merged.chunks if c.file_path == f"{side}/client.py")
    assert all(r.chunk.file_path.startswith(main) for r in merged.find_related(seed, top_k=5))


def test_merge_labels(indexed_index: SembleIndex) -> None:
    """Labels are the repo name in sorted source order, so they do not depend on argument order; repeats get -N."""
    url = "https://github.com/org/repo.git"
    a, b, c, d, e = (str(Path(p).resolve()) for p in ("/a/repo", "/b/repo", "/c/repo-2", "/d/repo", "/e/other"))
    sources = [url, d, c, e, a, b]
    merged = SembleIndex.merge([(source, indexed_index) for source in sources])
    assert merged.sources == {"repo": a, "repo-2": b, "repo-2-2": c, "repo-3": d, "other": e, "repo-4": url}
    assert SembleIndex.merge([(source, indexed_index) for source in reversed(sources)]).sources == merged.sources


@pytest.mark.parametrize(
    ("second", "match"),
    [
        (("/x/b", MagicMock(_model_path="/other/model")), "same model"),
        (("/x/a/../a", MagicMock(_model_path="")), "more than once"),
    ],
    ids=["different_model", "same_repo_twice"],
)
def test_merge_rejects_invalid_parts(indexed_index: SembleIndex, second: tuple[str, SembleIndex], match: str) -> None:
    """Merging refuses indexes from different models and the same repo passed under two spellings."""
    with pytest.raises(ValueError, match=match):
        SembleIndex.merge([("/x/a", indexed_index), second])


def test_index_language_counts(indexed_index: SembleIndex) -> None:
    """Language breakdown in stats includes python with at least one chunk."""
    stats = indexed_index.stats
    assert indexed_index.content == (ContentType.CODE,)
    assert "python" in stats.languages
    assert stats.languages["python"] > 0


@pytest.mark.parametrize(
    "query",
    [("authenticate token"), ("authenticate"), ("authentication")],
)
def test_search_modes(indexed_index: SembleIndex, query: str) -> None:
    """Each search mode returns a valid list of at most top_k results."""
    results = indexed_index.search(query, top_k=3)
    assert isinstance(results, list)
    assert len(results) <= 3


def test_search_constraints(indexed_index: SembleIndex) -> None:
    """search: top_k is respected; no duplicate chunks are returned."""
    assert len(indexed_index.search("function", top_k=1)) <= 1

    results = indexed_index.search("authenticate", top_k=5)
    assert len(results) == len(set(r.chunk for r in results))


def test_search_with_filter_paths_does_not_crash(indexed_index: SembleIndex) -> None:
    """Filtered search works regardless of where the selected chunk lives in the corpus."""
    target_path = indexed_index.chunks[-1].file_path
    results = indexed_index.search("function", top_k=3, filter_paths=[target_path])
    assert all(r.chunk.file_path == target_path for r in results)


@pytest.mark.parametrize(
    ("query", "filter_languages", "filter_paths", "expected_paths"),
    [
        ("authenticate", ["rust"], None, set()),
        ("authenticate", [], None, set()),
        ("authenticate", None, ["missing.py"], set()),
        ("authenticate", None, [], set()),
        ("authenticate", ["javascript"], ["auth.py"], set()),
        ("Config", None, ["auth.py"], {"auth.py"}),
        ("how does ConfigManager work", None, ["auth.py"], {"auth.py"}),
        ("Config", ["javascript"], None, {"app.js"}),
        ("Config", ["python"], ["auth.py"], {"auth.py"}),
    ],
)
def test_search_filters_enforce_intersection_empty_and_rerank_bounds(
    mock_model: Any,
    tmp_project: Path,
    query: str,
    filter_languages: list[str] | None,
    filter_paths: list[str] | None,
    expected_paths: set[str],
) -> None:
    """Language and path filters intersect, return [] when unmatched, and do not leak boosted definitions."""
    (tmp_project / "config.py").write_text("class Config:\n    port = 8080\n\nclass ConfigManager:\n    pass\n")
    (tmp_project / "app.js").write_text("function authenticate(token) {\n  return token === 'secret';\n}\n")
    with patch("semble.index.index.load_model", return_value=(mock_model, "")):
        index = SembleIndex.from_path(tmp_project)

    results = index.search(query, filter_languages=filter_languages, filter_paths=filter_paths)
    assert {r.chunk.file_path for r in results} == expected_paths


def test_find_related_unmatched_language_returns_empty(indexed_index: SembleIndex) -> None:
    """find_related returns [] when the seed chunk's language is absent from the index."""
    rust_seed = replace(make_chunk("fn authenticate() {}", "src/lib.rs"), language="rust")
    assert indexed_index.find_related(rust_seed, top_k=3) == []


def test_search_without_reranking(indexed_index: SembleIndex) -> None:
    """Filtered search works regardless of where the selected chunk lives in the corpus."""
    with patch("semble.search.rerank_topk") as mock:
        indexed_index.search("function", top_k=3, rerank=False)
        mock.assert_not_called()
    with patch("semble.search.rerank_topk") as mock:
        indexed_index.search("function", top_k=3, rerank=True)
        mock.assert_called()


@pytest.mark.parametrize(
    ("content", "expect_rerank"),
    [
        ([ContentType.CODE], True),
        ([ContentType.CODE, ContentType.DOCS], True),
        ([ContentType.DOCS], False),
        ([ContentType.CONFIG], False),
    ],
)
def test_search_rerank_default_by_content_type(
    mock_model: Any, content: list[ContentType], expect_rerank: bool
) -> None:
    """Reranking is on by default when code is indexed, off for non-code-only content."""
    index = SembleIndex(mock_model, MagicMock(), MagicMock(), [make_chunk("x = 1", "f.py")], "", content=content)
    with patch("semble.index.index.search", return_value=[]) as mock_search:
        index.search("function", top_k=3)
    assert mock_search.call_args.kwargs["rerank"] == expect_rerank


@pytest.mark.parametrize("query", ["", "   ", "\n\n"])
def test_search_empty_query_returns_empty(indexed_index: SembleIndex, query: str) -> None:
    """Empty / whitespace-only queries return [] across all modes."""
    assert indexed_index.search(query) == []


@pytest.mark.parametrize(
    ("disk_files", "chunk_paths", "expected"),
    [
        ({"foo.py": "hello world"}, ["foo.py", "foo.py"], {"foo.py": 11}),
        ({}, ["nonexistent.py"], {}),
    ],
    ids=["dedup-same-file", "missing-file-skipped"],
)
def test_compute_file_sizes(
    tmp_path: Path, disk_files: dict[str, str], chunk_paths: list[str], expected: dict[str, int]
) -> None:
    """_compute_file_sizes deduplicates paths and silently skips missing files."""
    for name, content in disk_files.items():
        (tmp_path / name).write_text(content)
    index = SembleIndex.__new__(SembleIndex)
    index.chunks = [make_chunk("c", p) for p in chunk_paths]
    assert index._compute_file_sizes(tmp_path) == expected


def test_find_related(indexed_index: SembleIndex) -> None:
    """find_related returns related chunks for a Chunk or SearchResult seed."""
    chunk = indexed_index.chunks[0]
    via_chunk = indexed_index.find_related(chunk, top_k=3)
    assert isinstance(via_chunk, list)
    assert len(via_chunk) <= 3
    assert all(r.chunk != chunk for r in via_chunk)

    # SearchResult form returns the same results as Chunk form.
    result = indexed_index.search("authenticate", top_k=1)[0]
    assert [r.chunk for r in indexed_index.find_related(result, top_k=3)] == [
        r.chunk for r in indexed_index.find_related(result.chunk, top_k=3)
    ]


def test_roundtrip(tmp_path: Path, indexed_index: SembleIndex) -> None:
    """Test that saving and loading a folder leads to the same data."""
    assert indexed_index.chunks[0].to_dict()["location"] == indexed_index.chunks[0].location
    indexed_index.save(tmp_path)
    assert "location" not in json.loads((tmp_path / "chunks.json").read_bytes())[0]
    with patch.object(StaticModel, "from_pretrained"):
        index_2 = SembleIndex.load_from_disk(tmp_path)
    assert index_2.chunks == indexed_index.chunks
    assert index_2._root == indexed_index._root


def test_load_save_roundtrip_preserves_manifest(tmp_path: Path, indexed_index: SembleIndex) -> None:
    """load_from_disk followed by save must preserve the incremental manifest."""
    save_a = tmp_path / "a"
    save_b = tmp_path / "b"
    indexed_index.save(save_a)
    with patch.object(StaticModel, "from_pretrained"):
        loaded = SembleIndex.load_from_disk(save_a)
    loaded.save(save_b)

    manifest_a = json.loads((save_a / "metadata.json").read_text())["files"]
    manifest_b = json.loads((save_b / "metadata.json").read_text())["files"]
    assert manifest_b == manifest_a
    assert len(manifest_b) > 0


def test_load_non_existent(tmp_path: Path, indexed_index: SembleIndex) -> None:
    """Test that saving and loading a folder leads to the same data."""
    with pytest.raises(FileNotFoundError):
        SembleIndex.load_from_disk(tmp_path / "temp")


def test_load_from_disk_missing_files_reports_them(tmp_path: Path) -> None:
    """When the directory exists but required index files are missing, the error lists them."""
    index_dir = tmp_path / "incomplete_index"
    index_dir.mkdir()
    # Create only one of the four expected files so the rest are reported as missing.
    (index_dir / "chunks.json").write_text("[]")

    with pytest.raises(FileNotFoundError, match="Missing:") as exc_info:
        SembleIndex.load_from_disk(index_dir)

    error_msg = str(exc_info.value)
    # The three missing files should all appear in the error message.
    assert "sparse_index" in error_msg
    assert "semantic_index" in error_msg
    assert "metadata.json" in error_msg
    # The file we did create should NOT be listed as missing.
    assert "chunks.json" not in error_msg


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("version", "SembleIndex.from_path"),
        ("sparse_model", "SEMBLE_SPARSE_MODEL_NAME"),
        ("counts", "inconsistent document counts"),
    ],
)
def test_load_from_disk_rejects_incompatible_state(
    corruption: str, message: str, tmp_path: Path, indexed_index: SembleIndex
) -> None:
    """Incompatible persistence metadata and component counts are rejected."""
    indexed_index.save(tmp_path)
    if corruption == "version":
        path = tmp_path / "metadata.json"
        data = json.loads(path.read_bytes())
        del data["cache_version"]
    elif corruption == "sparse_model":
        path = tmp_path / "metadata.json"
        data = json.loads(path.read_bytes())
        data["sparse_model_path"] = "other/sparse"
    else:
        path = tmp_path / "chunks.json"
        data = json.loads(path.read_bytes())[:-1]
    path.write_bytes(json.dumps(data).encode())

    with pytest.raises(ValueError, match=message):
        SembleIndex.load_from_disk(tmp_path)


def test_from_path_uses_cache_when_valid(tmp_project: Path) -> None:
    """from_path returns the cached index directly when get_validated_cache hits."""
    fake_cached = MagicMock(spec=SembleIndex)
    with patch("semble.index.index.get_validated_cache", return_value=tmp_project / "cache"):
        with patch.object(SembleIndex, "load_from_disk", return_value=fake_cached):
            result = SembleIndex.from_path(tmp_project)
    assert result is fake_cached


@pytest.mark.parametrize("ref", [None, "v1.0"])
def test_from_git_uses_cache_when_valid(ref: str | None) -> None:
    """from_git uses the cache for both URL-only and URL@ref cache keys."""
    fake_cached = MagicMock(spec=SembleIndex)
    with patch("semble.index.index.get_validated_cache", return_value=Path("/cache")):
        with patch.object(SembleIndex, "load_from_disk", return_value=fake_cached):
            result = SembleIndex.from_git("https://github.com/org/repo.git", ref=ref)
    assert result is fake_cached
