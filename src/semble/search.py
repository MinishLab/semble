import numpy as np
import numpy.typing as npt
from model2vec import StaticModel

from semble.index.dense import SelectableBasicBackend
from semble.index.sparse import selector_to_mask
from semble.index.sparse_index import SparseIndex
from semble.ranking import apply_query_boost, boost_multi_chunk_files, rerank_topk, resolve_alpha
from semble.types import Chunk, SearchResult

_RRF_K = 60


def _rrf_scores(scores: dict[Chunk, float]) -> dict[Chunk, float]:
    """Convert raw scores to RRF scores 1/(k + rank); higher raw score → rank 1."""
    if not scores:
        return scores
    ranked = sorted(scores, key=lambda c: -scores[c])
    return {chunk: 1.0 / (_RRF_K + rank) for rank, chunk in enumerate(ranked, 1)}


def _search_semantic(
    query: str,
    model: StaticModel,
    semantic_index: SelectableBasicBackend,
    chunks: list[Chunk],
    top_k: int,
    selector: npt.NDArray[np.int_] | None,
) -> list[SearchResult]:
    """Run semantic search for a query."""
    if selector is not None and len(selector) == 0:
        return []
    query_embedding = model.encode([query])
    indices, scores = semantic_index.query(query_embedding, k=top_k, selector=selector)[0]
    # Vicinity returns cosine distance; convert to similarity so higher = better.
    return [SearchResult(chunk=chunks[index], score=1.0 - float(distance)) for index, distance in zip(indices, scores)]


def _sort_top_k(arr: npt.NDArray, top_k: int) -> npt.NDArray[np.int_]:
    """Get the top k indices of an array in sort order."""
    neg_arr = -arr
    if top_k >= len(arr):
        return np.argsort(neg_arr)
    partitioned = np.argpartition(neg_arr, kth=top_k)[:top_k]
    return partitioned[np.argsort(neg_arr[partitioned])]


def _search_sparse(
    query: str,
    sparse_index: SparseIndex,
    chunks: list[Chunk],
    top_k: int,
    selector: npt.NDArray[np.int_] | None,
) -> list[SearchResult]:
    """Return chunks ranked by sparse score, excluding zero-score results."""
    if selector is not None and len(selector) == 0:
        return []
    mask = selector_to_mask(selector, len(chunks))
    scores: npt.NDArray[np.float32] = sparse_index.get_scores(query, weight_mask=mask)
    indices = _sort_top_k(scores, top_k)

    # Exclude chunks with zero score, no query tokens matched.
    return [SearchResult(chunk=chunks[i], score=float(scores[i])) for i in indices if scores[i] > 0]


def search(
    query: str,
    model: StaticModel,
    semantic_index: SelectableBasicBackend,
    sparse_index: SparseIndex,
    chunks: list[Chunk],
    top_k: int,
    alpha: float | None = None,
    selector: npt.NDArray[np.int_] | None = None,
    rerank: bool = True,
) -> list[SearchResult]:
    """Hybrid search: alpha-weighted combination of semantic and sparse scores.

    Both score sets are converted to RRF scores before combining, so alpha has
    a consistent meaning regardless of raw score magnitude.

    :param query: Search query string.
    :param model: Embedding model for semantic search.
    :param semantic_index: Pre-built semantic (vector) index.
    :param sparse_index: Pre-built sparse index.
    :param chunks: All indexed chunks (parallel to sparse index).
    :param top_k: Number of results to return.
    :param alpha: Weight for semantic score (1-alpha goes to sparse). None = auto-detect based on query type.
    :param selector: Optional array of chunk indices to filter results by.
    :param rerank: Whether to perform code-tuned reranking. On by default for code search, off for docs search.
    :return: List of search results sorted by combined score descending.
    """
    if selector is not None and len(selector) == 0:
        return []

    alpha_weight = resolve_alpha(query, alpha)

    # Over-fetch candidates so the merged pool is large enough after union and re-ranking.
    candidate_count = top_k * 5

    semantic = _search_semantic(query, model, semantic_index, chunks, candidate_count, selector)
    semantic_scores: dict[Chunk, float] = {result.chunk: result.score for result in semantic}
    sparse_scores = {
        result.chunk: result.score for result in _search_sparse(query, sparse_index, chunks, candidate_count, selector)
    }

    normalized_semantic = _rrf_scores(semantic_scores)
    normalized_sparse = _rrf_scores(sparse_scores)

    # Sort by start line to counteract randomness introduced by hashing.
    all_candidates = sorted(
        {*normalized_semantic, *normalized_sparse},
        key=lambda c: c.start_line,
    )
    combined_scores: dict[Chunk, float] = {
        chunk: alpha_weight * normalized_semantic.get(chunk, 0.0)
        + (1.0 - alpha_weight) * normalized_sparse.get(chunk, 0.0)
        for chunk in all_candidates
    }

    # Remove chunks that have 0.0 score
    combined_scores = {chunk: score for chunk, score in combined_scores.items() if score}

    if rerank:
        # Boost files with multiple relevant chunks.
        boost_multi_chunk_files(combined_scores)
        # Boost queries with specific identifiers in them.
        candidate_chunks = [chunks[i] for i in selector] if selector is not None else chunks
        combined_scores = apply_query_boost(combined_scores, query, candidate_chunks)
        # Rerank the top-k results by applying path-based penalties.
        ranked = rerank_topk(combined_scores, top_k, penalise_paths=alpha_weight < 1.0)
    else:
        sorted_by_score = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        ranked = sorted_by_score[:top_k]
    return [SearchResult(chunk=chunk, score=score) for chunk, score in ranked]
