import json
import multiprocessing
import threading
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from semble.cache import load_previous_for_incremental
from semble.index import create
from semble.index.create import create_index_from_path
from semble.index.index import SembleIndex
from semble.index.sparse import enrich_for_sparse
from semble.index.sparse_index import SparseIndex
from semble.index.types import PreviousIndex, make_chunk_id
from semble.types import ContentType


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


@pytest.mark.parametrize("in_processes", [False, True])
@pytest.mark.parametrize(("embed_batch_size", "encode_calls"), [(1024, 1), (3, 2)])
def test_incremental_reindex_reuses_updates_and_prunes(
    mock_model: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    in_processes: bool,
    embed_batch_size: int,
    encode_calls: int,
) -> None:
    """One incremental pass reuses unchanged vectors, re-embeds changes, and keeps sparse slots current."""
    monkeypatch.setattr(create, "_EMBED_BATCH_SIZE", embed_batch_size)
    mock_model.encode.side_effect = lambda texts, **_: np.eye(mock_model.dim, dtype=np.float32)[
        [zlib.crc32(text.encode()) % mock_model.dim for text in texts]
    ]
    if in_processes:
        monkeypatch.setattr(create, "_MIN_FILES_FOR_PROCESSES", 0)
        monkeypatch.setenv("SEMBLE_INDEX_WORKERS", "2")
    _write_files(
        tmp_path,
        {
            "a.py": "def stable_anchor():\n    return 1\n",
            "b.py": "def changed_value():\n    return 2\n",
            "c.py": "def unique_gone():\n    return 3\n",
            "emptying.py": "def becomes_empty():\n    return 4\n",
        },
    )
    sparse_before, semantic_before, chunks_before, manifest_before = create_index_from_path(
        tmp_path, mock_model, display_root=tmp_path
    )
    assert mock_model.encode.call_count == encode_calls
    a_entry = manifest_before["a.py"]
    b_entry = manifest_before["b.py"]
    a_vectors_before = semantic_before.vectors[a_entry.start : a_entry.end].copy()
    b_vectors_before = semantic_before.vectors[b_entry.start : b_entry.end].copy()
    previous = PreviousIndex(
        chunks=chunks_before,
        vectors=semantic_before.vectors,
        manifest=manifest_before,
        sparse_index=sparse_before,
    )
    _, semantic_unchanged, _, _ = create_index_from_path(tmp_path, mock_model, display_root=tmp_path, previous=previous)
    assert semantic_unchanged.vectors is semantic_before.vectors

    (tmp_path / "b.py").write_text("def changed_value():\n    return 999\n")
    sparse_before, semantic_before, chunks_before, manifest_before = create_index_from_path(
        tmp_path, mock_model, display_root=tmp_path, previous=previous
    )
    assert semantic_before.vectors is previous.vectors
    previous = PreviousIndex(
        chunks=chunks_before,
        vectors=semantic_before.vectors,
        manifest=manifest_before,
        sparse_index=sparse_before,
    )

    (tmp_path / "c.py").unlink()
    (tmp_path / "emptying.py").write_text(" " * 128)
    _write_files(tmp_path, {"d.py": "def brand_new_term():\n    return 4\n"})
    sparse_after, semantic_after, chunks_after, manifest_after = create_index_from_path(
        tmp_path, mock_model, display_root=tmp_path, previous=previous
    )

    a_entry_after = manifest_after["a.py"]
    b_entry_after = manifest_after["b.py"]
    np.testing.assert_array_equal(semantic_after.vectors[a_entry_after.start : a_entry_after.end], a_vectors_before)
    assert not np.array_equal(
        b_vectors_before,
        semantic_after.vectors[b_entry_after.start : b_entry_after.end],
    )
    np.testing.assert_array_equal(semantic_after.vectors, mock_model.encode([chunk.content for chunk in chunks_after]))
    assert "c.py" not in manifest_after
    assert "d.py" in manifest_after
    assert manifest_after["emptying.py"].count == 0
    rebuilt = SparseIndex.empty()
    for chunk_id, chunk in zip(sparse_after.doc_order, chunks_after):
        rebuilt.add_document(chunk_id, enrich_for_sparse(chunk))
    rebuilt.set_doc_order(sparse_after.doc_order)
    for query in ("unique_gone", "becomes_empty", "brand_new_term"):
        np.testing.assert_allclose(sparse_after.get_scores(query), rebuilt.get_scores(query))
    expected_ids = {
        make_chunk_id(indexed_path, slot)
        for indexed_path, entry in manifest_after.items()
        for slot in range(entry.count)
    }
    assert set(sparse_after.doc_order) == expected_ids


def test_unreadable_file_is_skipped(mock_model: Any, tmp_path: Path) -> None:
    """A file that can't be read is left out of the index."""
    _write_files(tmp_path, {"a.py": "def a():\n    return 1\n", "b.py": "def b():\n    return 2\n"})
    read_file_text = create.read_file_text

    def read_or_fail(file_path: Path) -> str:
        if file_path.name == "b.py":
            raise PermissionError(file_path)
        return read_file_text(file_path)

    with patch.object(create, "read_file_text", read_or_fail):
        _, _, _, manifest = create_index_from_path(tmp_path, mock_model, display_root=tmp_path)
    assert list(manifest) == ["a.py"]


def test_chunks_in_process_when_pool_is_denied(
    mock_model: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Files are chunked in the main process when a sandbox denies creating the worker pool."""
    monkeypatch.setattr(create, "_MIN_FILES_FOR_PROCESSES", 0)
    monkeypatch.setenv("SEMBLE_INDEX_WORKERS", "2")
    _write_files(tmp_path, {"a.py": "def a():\n    return 1\n"})

    with patch.object(create, "ProcessPoolExecutor", side_effect=PermissionError(1, "Operation not permitted")):
        _, _, _, manifest = create_index_from_path(tmp_path, mock_model, display_root=tmp_path)
    assert list(manifest) == ["a.py"]


def test_worker_exits_with_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    """A chunking worker exits once its parent process is gone."""
    parent_end, worker_end = multiprocessing.Pipe()
    exited = threading.Event()
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: SimpleNamespace(sentinel=worker_end))
    monkeypatch.setattr(create.os, "_exit", lambda _: exited.set())
    monkeypatch.setattr(create.signal, "signal", lambda *_: None)

    create._init_worker()
    assert not exited.wait(0.1)
    parent_end.close()
    assert exited.wait(5)


def _build_valid_cache(index_path: Path, mock_model: Any) -> dict:
    """Build a real, well-formed on-disk index and return its metadata dict for mutation."""
    src = index_path.parent / "src"
    _write_files(src, {"a.py": "def a():\n    return 1\n", "b.py": "def b():\n    return 2\n"})

    with patch("semble.index.index.load_model", return_value=(mock_model, "my/model")):
        SembleIndex.from_path(src).save(index_path)
    return json.loads((index_path / "metadata.json").read_bytes())


@pytest.mark.parametrize(
    "corrupt",
    [
        "missing_cache",
        "missing_files_key",
        "metadata_mismatch",
        "sparse_model_mismatch",
        "component_length_mismatch",
        "length_mismatch",
        "overlapping_entries",
        "sparse_order_mismatch",
        "corrupt_json",
    ],
)
def test_load_previous_for_incremental_fails_closed(corrupt: str, tmp_path: Path, mock_model: Any) -> None:
    """Any structurally invalid or missing cache state yields None instead of raising."""
    index_path = tmp_path / "index"

    if corrupt != "missing_cache":
        metadata = _build_valid_cache(index_path, mock_model)
        if corrupt == "missing_files_key":
            del metadata["files"]
        elif corrupt == "metadata_mismatch":
            metadata["model_path"] = "other/model"
        elif corrupt == "sparse_model_mismatch":
            metadata["sparse_model_path"] = "other/sparse"
        elif corrupt == "component_length_mismatch":
            chunks_path = index_path / "chunks.json"
            chunks = json.loads(chunks_path.read_bytes())
            chunks_path.write_bytes(json.dumps(chunks[:-1]).encode())
        elif corrupt == "length_mismatch":
            metadata["files"]["a.py"]["count"] += 5
        elif corrupt == "overlapping_entries":
            metadata["files"]["b.py"]["start"] = metadata["files"]["a.py"]["start"]
        elif corrupt == "sparse_order_mismatch":
            sparse = SparseIndex.load(index_path / "sparse_index")
            sparse.doc_order.reverse()
            sparse.save(index_path / "sparse_index")
        elif corrupt == "corrupt_json":
            (index_path / "chunks.json").write_bytes(b"{not json")
        (index_path / "metadata.json").write_bytes(json.dumps(metadata).encode())

    with patch("semble.cache.find_index_from_cache_folder", return_value=index_path):
        result = load_previous_for_incremental("/some/path", "my/model", [ContentType.CODE])
    assert result is None


def test_load_previous_for_incremental_happy_path(mock_model: Any, tmp_path: Path) -> None:
    """A well-formed cache round-trips into a usable PreviousIndex."""
    index_path = tmp_path / "cache" / "index"
    _build_valid_cache(index_path, mock_model)

    with (
        patch("semble.cache.find_index_from_cache_folder", return_value=index_path),
        patch("semble.cache.resolve_model_name", return_value="my/model"),
    ):
        previous = load_previous_for_incremental(str(index_path.parent / "src"), None, [ContentType.CODE])

    assert previous is not None
    assert len(previous.chunks) == previous.vectors.shape[0] == len(previous.sparse_index.doc_order)
    assert "a.py" in previous.manifest
