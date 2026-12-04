import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from semble.index import sparse_index
from semble.index.sparse_index import SparseIndex, load_sparse_model
from tests.conftest import FakeSparseModel


def _build(docs: dict[str, str]) -> SparseIndex:
    index = SparseIndex.empty()
    for chunk_id, text in docs.items():
        index.add_document(chunk_id, text)
    index.set_doc_order(list(docs))
    return index


def test_scores_match_model_dot_product(fake_sparse_model: FakeSparseModel) -> None:
    """Scores equal the dot product of the model's query and document encodings."""
    docs = {"a": "def authenticate(token): return token", "b": "def login(password): pass"}
    index = _build(docs)
    model = fake_sparse_model
    expected = (model.encode_query("authenticate") @ model.encode_document(list(docs.values())).T).toarray().ravel()
    np.testing.assert_allclose(index.get_scores("authenticate"), expected, rtol=1e-5)
    assert index.get_scores("authenticate")[0] > index.get_scores("authenticate")[1]


def test_removed_documents_stop_scoring() -> None:
    """Removed documents stop scoring, and the new order must list exactly the remaining documents."""
    index = _build({"a": "authenticate", "b": "login"})
    index.remove_document("missing")
    index.remove_document("a")
    with pytest.raises(ValueError, match="exactly once"):
        index.set_doc_order(["a", "b"])
    index.set_doc_order(["b"])
    assert np.all(index.get_scores("authenticate") == 0)

    # Re-adding an id removed before set_doc_order replaces its postings, as incremental reindexing does.
    index.remove_document("b")
    index.add_document("b", "authenticate")
    index.set_doc_order(["b"])
    assert index.get_scores("login")[0] == 0
    assert index.get_scores("authenticate")[0] > 0


def test_merge_matches_single_corpus() -> None:
    """Merging two indexes scores identically to one index built over all documents with prefixed ids."""
    single = _build({"l/a": "invoice client", "l/b": "invoice endpoint", "r/c": "config host"})
    left = _build({"a": "invoice client", "b": "invoice endpoint"})
    right = _build({"c": "config host"})
    merged = SparseIndex.merge([("l", left), ("r", right)])
    assert merged.doc_order == single.doc_order
    np.testing.assert_allclose(merged.get_scores("invoice host"), single.get_scores("invoice host"))


def test_duplicate_add_document_raises() -> None:
    """Re-adding an already-indexed chunk_id raises, catching caller bugs."""
    index = _build({"a": "x"})
    with pytest.raises(ValueError, match="already indexed"):
        index.add_document("a", "y")


@pytest.mark.parametrize(
    ("mask", "expected_nonzero"),
    [
        (None, [0, 1]),
        (np.array([True, False]), [0]),
    ],
)
def test_weight_mask_zeroes_masked_docs(mask: np.ndarray | None, expected_nonzero: list[int]) -> None:
    """weight_mask zeroes out scores for masked-out positions, by global chunk order."""
    index = _build({"a": "shared", "b": "shared"})
    scores = index.get_scores("shared", weight_mask=mask)
    nonzero = [i for i, s in enumerate(scores) if s > 0]
    assert nonzero == expected_nonzero


@pytest.mark.parametrize("query", ["", "zzznonexistent"])
def test_unmatched_queries_return_all_zero(query: str) -> None:
    """Empty and unknown queries return an all-zero array sized to the corpus."""
    index = _build({"a": "foo", "b": "bar"})
    scores = index.get_scores(query)
    assert scores.shape == (2,)
    assert np.all(scores == 0)


def test_save_load_preserves_scores_and_doc_order(tmp_path: Path) -> None:
    """save/load roundtrips postings and doc_order, producing identical scores for a fixed query."""
    index = _build({"empty": "", "a": "authenticate token", "b": "login password"})
    index.save(tmp_path)

    loaded = SparseIndex.load(tmp_path)
    assert loaded.doc_order == index.doc_order
    np.testing.assert_array_equal(loaded.get_scores("authenticate"), index.get_scores("authenticate"))


def test_save_rejects_nul_in_chunk_ids(tmp_path: Path) -> None:
    """Chunk ids are saved NUL-terminated, so an id containing NUL can't be saved."""
    with pytest.raises(ValueError, match="NUL"):
        _build({"a\0b": "x"}).save(tmp_path)


@pytest.mark.parametrize(
    "corrupt",
    [
        {"weights": np.zeros(0, dtype=np.float32)},
        {"docs": np.array([-1], dtype=np.int32)},
        {"offsets": np.array([1, 1])},
        None,
    ],
    ids=["weights_mismatch", "negative_posting", "offsets_not_from_zero", "truncated_file"],
)
def test_load_rejects_corrupt_index(corrupt: dict[str, np.ndarray] | None, tmp_path: Path) -> None:
    """A saved index whose arrays don't describe the same documents, or that can't be read, is rejected."""
    _build({"a": "authenticate"}).save(tmp_path)
    index_path = tmp_path / "index.npz"
    if corrupt is None:
        index_path.write_bytes(index_path.read_bytes()[:50])
    else:
        with np.load(index_path) as arrays:
            saved = dict(arrays)
        np.savez(index_path, **{**saved, **corrupt})

    with pytest.raises(ValueError, match="Persisted sparse index"):
        SparseIndex.load(tmp_path)


@pytest.mark.parametrize(
    ("env_value", "expected_path"), [(None, "minishlab/shimmer"), ("local/shimmer", "local/shimmer")]
)
def test_load_sparse_model_path(monkeypatch: pytest.MonkeyPatch, env_value: str | None, expected_path: str) -> None:
    """The sparse model defaults to Shimmer and can be set with SEMBLE_SPARSE_MODEL_NAME."""
    if env_value is None:
        monkeypatch.delenv("SEMBLE_SPARSE_MODEL_NAME", raising=False)
    else:
        monkeypatch.setenv("SEMBLE_SPARSE_MODEL_NAME", env_value)
    sparse_index._load_cached.cache_clear()
    with patch("semble.index.sparse_index.SparseStaticModel.from_pretrained") as from_pretrained:
        load_sparse_model()
    assert from_pretrained.call_args.args == (expected_path,)


def test_load_sparse_model_unreachable_hub_raises_helpful_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unreachable Hub points to SEMBLE_SPARSE_MODEL_NAME instead of a generic Hub error."""
    monkeypatch.setenv("SEMBLE_SPARSE_MODEL_NAME", "offline/sparse")
    with patch(
        "semble.index.sparse_index.SparseStaticModel.from_pretrained", side_effect=LocalEntryNotFoundError("offline")
    ):
        with pytest.raises(RuntimeError, match="SEMBLE_SPARSE_MODEL_NAME"):
            load_sparse_model()


@pytest.mark.parametrize(
    ("message", "shown"),
    [
        ("Set norm_coefficient to `1.0`, which does not match config value `2.0`. Updating config.", False),
        ("Set k1 to `0.5`, which does not match config value `0.4`. Updating config.", True),
    ],
)
def test_load_sparse_model_hides_only_norm_coefficient_warning(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, message: str, shown: bool
) -> None:
    """Loading the sparse model hides model2vec's warning about our norm coefficient but keeps other warnings."""
    monkeypatch.setenv("SEMBLE_SPARSE_MODEL_NAME", f"filter/test-{shown}")
    with patch("semble.index.sparse_index.SparseStaticModel.from_pretrained"):
        load_sparse_model()
    logging.getLogger("model2vec.base").warning(message)
    assert (message in caplog.text) is shown
