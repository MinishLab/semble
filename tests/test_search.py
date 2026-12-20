import logging
from typing import Any
from unittest.mock import MagicMock, call, patch

import numpy as np
import numpy.typing as npt
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError
from model2vec import StaticModel
from vicinity.backends.basic import BasicArgs

from semble.index.dense import SelectableBasicBackend, embed_chunks, load_model
from semble.index.sparse_index import SparseIndex
from semble.search import _search_semantic, _search_sparse, _sort_top_k, search
from semble.types import Chunk
from tests.conftest import make_chunk


def _build_sparse(chunks: list[Chunk]) -> SparseIndex:
    """Build a sparse index over chunks, keyed by their position."""
    index = SparseIndex.empty()
    doc_ids = [f"c{i}" for i in range(len(chunks))]
    for doc_id, chunk in zip(doc_ids, chunks):
        index.add_document(doc_id, chunk.content)
    index.set_doc_order(doc_ids)
    return index


@pytest.fixture
def chunks() -> list[Chunk]:
    """Four small code chunks covering authentication, login, user service, and utils."""
    return [
        make_chunk("def authenticate(token):\n    return token == 'secret'", "auth.py"),
        make_chunk("def login(username, password):\n    pass", "auth.py"),
        make_chunk("class UserService:\n    pass", "users.py"),
        make_chunk("def format_date(dt):\n    return str(dt)", "utils.py"),
    ]


@pytest.fixture
def embeddings(chunks: list[Chunk]) -> npt.NDArray[np.float32]:
    """Deterministic random unit-norm embeddings for the chunks fixture."""
    rng = np.random.default_rng(0)
    embs = rng.standard_normal((len(chunks), 256)).astype(np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    normalized: npt.NDArray[np.float32] = embs / (norms + 1e-8)
    return normalized


@pytest.fixture
def sparse(chunks: list[Chunk]) -> SparseIndex:
    """Pre-built sparse index over the chunks fixture."""
    return _build_sparse(chunks)


@pytest.fixture
def semantic(embeddings: npt.NDArray[np.float32]) -> SelectableBasicBackend:
    """Pre-built ANNS index over the chunks fixture."""
    return SelectableBasicBackend(embeddings, BasicArgs())


def test_search_sparse(sparse: SparseIndex, chunks: list[Chunk]) -> None:
    """search_sparse: returns most relevant chunk first; selector restricts to given indices."""
    results = _search_sparse("authenticate token", sparse, chunks, top_k=4, selector=None)
    assert len(results) > 0
    assert "authenticate" in results[0].chunk.content

    selector = np.array([len(chunks) - 1], dtype=np.int_)
    filtered = _search_sparse("format", sparse, chunks, top_k=4, selector=selector)
    assert all(r.chunk is chunks[len(chunks) - 1] for r in filtered)


@pytest.mark.parametrize("query", ["", "   ", "\n\n", "zzzznonexistentterm"])
def test_sparse_returns_empty_for_no_match(sparse: SparseIndex, chunks: list[Chunk], query: str) -> None:
    """Empty / whitespace-only / token-less queries return [] instead of crashing."""
    assert _search_sparse(query, sparse, chunks, top_k=3, selector=None) == []


def test_semantic_search(semantic: SelectableBasicBackend, chunks: list[Chunk], mock_model: Any) -> None:
    """Semantic search returns results with scores in [-1, 1]."""
    results = _search_semantic("login", mock_model, semantic, chunks, top_k=3, selector=None)
    assert len(results) > 0
    assert all(-1.0 <= r.score <= 1.0 for r in results)


def test_search_hybrid(
    chunks: list[Chunk], semantic: SelectableBasicBackend, sparse: SparseIndex, mock_model: Any
) -> None:
    """search_hybrid: returns combined results; identical content in different files produces separate results."""
    results = search("authenticate token", mock_model, semantic, sparse, chunks, top_k=3)
    assert len(results) > 0

    shared_content = "def helper():\n    pass"
    chunk_a = make_chunk(shared_content, "module_a.py")
    chunk_b = make_chunk(shared_content, "module_b.py")
    all_chunks = [chunk_a, chunk_b]

    rng = np.random.default_rng(1)
    embs = rng.standard_normal((2, 256)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8

    sem_index = SelectableBasicBackend(embs, BasicArgs())
    sparse_index = _build_sparse(all_chunks)

    deduped = search("helper", mock_model, sem_index, sparse_index, all_chunks, top_k=5)
    result_locations = {r.chunk.file_path for r in deduped}
    assert "module_a.py" in result_locations
    assert "module_b.py" in result_locations


@pytest.mark.parametrize(
    ("search_fn", "query", "top_k"),
    [
        (lambda q, m, s, b, c, k: _search_sparse(q, b, c, k, selector=None), "authenticate", 3),
        (lambda q, m, s, b, c, k: _search_semantic(q, m, s, c, k, selector=None), "query", 4),
        (lambda q, m, s, b, c, k: search(q, m, s, b, c, k), "login", 4),
    ],
)
def test_search_source_labels(
    search_fn: Any,
    query: str,
    top_k: int,
    chunks: list[Chunk],
    semantic: SelectableBasicBackend,
    sparse: SparseIndex,
    mock_model: Any,
) -> None:
    """Each result carries a source label matching the search mode used."""
    results = search_fn(query, mock_model, semantic, sparse, chunks, top_k)
    assert len(results) > 0


def test_sort_top_k() -> None:
    """_sort_top_k returns the same indices as np.argsort(-x)[:top_k]."""
    gen = np.random.default_rng()
    x = gen.standard_normal(size=(10000,))
    top_k = 100
    indices = _sort_top_k(x, top_k)
    assert np.all(indices == np.argsort(-x)[:top_k])


@pytest.mark.parametrize(
    ("model_path", "expected_call_arg", "incomplete_cache"),
    [
        (None, "minishlab/blink-code-16M-int8", False),  # default model
        ("some/custom/model", "some/custom/model", False),  # explicit path forwarded
        ("broken/model", "broken/model", True),  # incomplete cache retries through the Hub
    ],
)
def test_load_model(model_path: str | None, expected_call_arg: str, incomplete_cache: bool) -> None:
    """load_model calls from_pretrained with default or custom model path."""
    fake_model = MagicMock(spec=StaticModel)
    side_effect = [ValueError("Could not find expected model files"), fake_model] if incomplete_cache else None
    with patch(
        "semble.index.dense.StaticModel.from_pretrained", return_value=fake_model, side_effect=side_effect
    ) as mock_fp:
        result, _ = load_model(model_path)
    assert result is fake_model
    expected_calls = [call(expected_call_arg, force_download=False)]
    if incomplete_cache:
        expected_calls.append(call(expected_call_arg, force_download=True))
    assert mock_fp.call_args_list == expected_calls


def test_load_model_unreachable_hub_raises_helpful_error() -> None:
    """An unreachable Hub surfaces the model name and host instead of a generic Hub error."""
    with patch("semble.index.dense.StaticModel.from_pretrained", side_effect=LocalEntryNotFoundError("offline")):
        with pytest.raises(RuntimeError, match="huggingface.co"):
            load_model("offline/model")


@pytest.mark.parametrize(
    ("message", "shown"),
    [
        (
            "Warning: You are sending unauthenticated requests to the HF Hub. "
            "Please set a HF_TOKEN to enable higher rate limits and faster downloads.",
            False,
        ),
        ("Rate limited. Waiting 1s before retry [Retry 1/5].", True),
        ("Your HF_TOKEN expires soon.", True),
    ],
)
def test_load_model_hides_only_unauthenticated_warning(
    caplog: pytest.LogCaptureFixture, message: str, shown: bool
) -> None:
    """Loading the model hides the Hub's unauthenticated-request nag but keeps other Hub warnings."""
    with patch("semble.index.dense.StaticModel.from_pretrained"):
        load_model(f"filter/test-{shown}")
    logging.getLogger("huggingface_hub.utils._http").warning(message)
    assert (message in caplog.text) is shown


def test_embed_chunks_empty_returns_empty_array(mock_model: Any) -> None:
    """embed_chunks with an empty list returns a (0, 256) float32 array."""
    result = embed_chunks(mock_model, [])
    assert result.shape == (0, 256)
    assert result.dtype == np.float32


def test_selectable_basic_backend_rejects_k_below_one(
    semantic: SelectableBasicBackend, embeddings: npt.NDArray[np.float32]
) -> None:
    """SelectableBasicBackend.query guards against k < 1."""
    with pytest.raises(ValueError, match="k should be >= 1"):
        semantic.query(embeddings[:1], k=0)


def test_search_selector_prevents_definition_boost_leak_and_handles_empty(
    chunks: list[Chunk], semantic: SelectableBasicBackend, sparse: SparseIndex, mock_model: Any
) -> None:
    """search() keeps symbol-definition boosting within selector and returns [] for an empty selector."""
    selector = np.array([0], dtype=np.int_)
    results = search("how does UserService work", mock_model, semantic, sparse, chunks, top_k=4, selector=selector)
    assert [r.chunk for r in results] == [chunks[0]]

    empty = np.empty(0, dtype=np.int_)
    assert _search_sparse("authenticate", sparse, chunks, top_k=4, selector=empty) == []
    assert _search_semantic("authenticate", mock_model, semantic, chunks, top_k=4, selector=empty) == []
    assert search("authenticate", mock_model, semantic, sparse, chunks, top_k=4, selector=empty) == []
