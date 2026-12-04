from __future__ import annotations

import logging
import zipfile
from collections.abc import Collection
from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
from huggingface_hub.errors import LocalEntryNotFoundError
from model2vec.sparse import SparseStaticModel

from semble.utils import resolve_sparse_model_name

_NORM_COEFFICIENT = 1.0  # Query token weight exponent.


def _drop_norm_coefficient_warning(record: logging.LogRecord) -> bool:
    """Drop model2vec's warning that the norm coefficient we set differs from the model config."""
    return not record.getMessage().startswith("Set norm_coefficient")


def load_sparse_model() -> SparseStaticModel:
    """Load the sparse model set by SEMBLE_SPARSE_MODEL_NAME, or the default."""
    return _load_cached(resolve_sparse_model_name())


@cache
def _load_cached(model_path: str) -> SparseStaticModel:
    """Load a sparse model and cache it."""
    logging.getLogger("model2vec.base").addFilter(_drop_norm_coefficient_warning)
    try:
        return SparseStaticModel.from_pretrained(model_path, force_download=False, norm_coefficient=_NORM_COEFFICIENT)
    except LocalEntryNotFoundError as e:
        raise RuntimeError(
            f"Could not download sparse model '{model_path}' from the Hugging Face Hub (huggingface.co). This is a "
            "one-time download that is cached afterwards. Check your network access to the Hub, or set "
            "SEMBLE_SPARSE_MODEL_NAME to a local path."
        ) from e


class SparseIndex:
    """Inverted index of learned sparse document weights, supporting incremental document updates."""

    def __init__(
        self,
        doc_order: list[str],
        offsets: npt.NDArray[np.int64],
        docs: npt.NDArray[np.int32],
        weights: npt.NDArray[np.float32],
    ) -> None:
        """Create an index from postings sorted by token: token t's postings are at [offsets[t], offsets[t + 1])."""
        self._set_state(doc_order, offsets, docs, weights)

    @classmethod
    def empty(cls) -> SparseIndex:
        """Create an empty index."""
        offsets = np.zeros(load_sparse_model().dim + 1, dtype=np.int64)
        return cls([], offsets, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32))

    def add_document(self, chunk_id: str, text: str) -> None:
        """Index one document, rejecting duplicate IDs."""
        if chunk_id in self._positions or chunk_id in self._pending:
            raise ValueError(f"chunk_id already indexed: {chunk_id}")
        self._pending[chunk_id] = text

    def remove_document(self, chunk_id: str) -> None:
        """Remove a document's postings; no-op if chunk_id is not indexed."""
        if self._positions.pop(chunk_id, None) is None:
            self._pending.pop(chunk_id, None)

    def set_doc_order(self, chunk_ids: list[str]) -> None:
        """Encode added documents, drop removed ones, and set the chunk-list order get_scores' output is aligned to."""
        target = {chunk_id: i for i, chunk_id in enumerate(chunk_ids)}
        if len(target) != len(chunk_ids) or target.keys() != self._positions.keys() | self._pending.keys():
            raise ValueError("Document order must list every indexed document exactly once")

        # Existing postings, renumbered to their position in chunk_ids. Removed documents get -1 and are dropped.
        moves = [(doc, target[chunk_id]) for chunk_id, doc in self._positions.items()]
        old_docs, new_docs = np.array(moves, dtype=np.int64).reshape(-1, 2).T
        renumber = np.full(len(self.doc_order), -1, dtype=np.int64)
        renumber[old_docs] = new_docs
        docs = renumber[self._posting_docs]
        kept = docs >= 0

        # Postings of added documents.
        added = load_sparse_model().encode_document(list(self._pending.values()), max_length=None)
        added_docs = np.repeat(
            np.array([target[chunk_id] for chunk_id in self._pending], dtype=np.int64), np.diff(added.indptr)
        )

        self._set_state(
            *_sort_postings(
                chunk_ids,
                self._vocab_size,
                np.concatenate([docs[kept], added_docs]),
                np.concatenate([self._posting_tokens()[kept], added.indices]),
                np.concatenate([self._posting_weights[kept], added.data]),
            )
        )

    def get_scores(self, query: str, weight_mask: npt.NDArray[np.bool_] | None = None) -> npt.NDArray[np.float32]:
        """Score every document against a query.

        :param query: Search query.
        :param weight_mask: Optional boolean mask aligned with doc_order.
        :return: Scores aligned with doc_order.
        """
        scores: npt.NDArray[np.float32] = np.zeros(len(self.doc_order), dtype=np.float32)
        encoded = load_sparse_model().encode_query(query, max_length=None)
        for token, weight in zip(encoded.indices, encoded.data):
            start, end = self._offsets[token], self._offsets[token + 1]
            scores[self._posting_docs[start:end]] += weight * self._posting_weights[start:end]

        if weight_mask is not None:
            scores = scores * weight_mask
        return scores

    @classmethod
    def merge(cls, parts: list[tuple[str, SparseIndex]]) -> SparseIndex:
        """Combine indexes into one corpus, prefixing every chunk id with its part's label."""
        starts = np.cumsum([0] + [len(part.doc_order) for _, part in parts])
        return cls(
            *_sort_postings(
                [f"{label}/{chunk_id}" for label, part in parts for chunk_id in part.doc_order],
                max(part._vocab_size for _, part in parts),
                np.concatenate([part._posting_docs + start for (_, part), start in zip(parts, starts)]),
                np.concatenate([part._posting_tokens() for _, part in parts]),
                np.concatenate([part._posting_weights for _, part in parts]),
            )
        )

    def save(self, path: Path) -> None:
        """Persist the index to path/index.npz."""
        path.mkdir(parents=True, exist_ok=True)
        with (path / "index.npz").open("wb") as f:
            np.savez(
                f,
                doc_order=_pack(self.doc_order),
                offsets=self._offsets,
                docs=self._posting_docs,
                weights=self._posting_weights,
            )

    @classmethod
    def load(cls, path: Path) -> SparseIndex:
        """Load an index from path/index.npz."""
        try:
            with np.load(path / "index.npz") as arrays:
                doc_order = _unpack(arrays["doc_order"])
                offsets, docs, weights = (arrays[key] for key in ("offsets", "docs", "weights"))
        except zipfile.BadZipFile as exc:  # e.g. truncated by an interrupted save
            raise ValueError("Persisted sparse index is unreadable") from exc
        _check_consistent(doc_order, offsets, docs, weights)
        return cls(doc_order, offsets, docs, weights)

    def _set_state(
        self,
        doc_order: list[str],
        offsets: npt.NDArray[np.int64],
        docs: npt.NDArray[np.int32],
        weights: npt.NDArray[np.float32],
    ) -> None:
        """Replace the whole index with the given postings and clear pending changes."""
        self.doc_order = doc_order
        self._positions = {chunk_id: i for i, chunk_id in enumerate(doc_order)}
        self._offsets = offsets
        self._posting_docs = docs
        self._posting_weights = weights
        self._pending: dict[str, str] = {}  # added documents' text, encoded by set_doc_order

    @property
    def _vocab_size(self) -> int:
        return len(self._offsets) - 1

    def _posting_tokens(self) -> npt.NDArray[np.int64]:
        """Return the token id of each posting."""
        return np.repeat(np.arange(self._vocab_size), np.diff(self._offsets))


def _sort_postings(
    doc_order: list[str],
    vocab_size: int,
    docs: npt.NDArray[np.integer],
    tokens: npt.NDArray[np.integer],
    weights: npt.NDArray[np.floating],
) -> tuple[list[str], npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.float32]]:
    """Build SparseIndex constructor arguments from one (doc, token, weight) entry per posting, given in any order."""
    order = np.argsort(tokens, kind="stable")
    offsets = np.concatenate([[0], np.cumsum(np.bincount(tokens, minlength=vocab_size))]).astype(np.int64)
    return doc_order, offsets, docs[order].astype(np.int32), weights[order].astype(np.float32)


def _check_consistent(
    doc_order: list[str],
    offsets: npt.NDArray[np.integer],
    docs: npt.NDArray[np.integer],
    weights: npt.NDArray[np.floating],
) -> None:
    """Raise ValueError unless loaded postings and document order describe the same documents."""
    if (
        len(set(doc_order)) != len(doc_order)
        or len(offsets) < 1
        or offsets[0] != 0
        or np.any(np.diff(offsets) < 0)
        or offsets[-1] != len(docs)
        or len(weights) != len(docs)
        or (docs.size and (docs.min() < 0 or docs.max() >= len(doc_order)))
    ):
        raise ValueError("Persisted sparse index document state is inconsistent")


def _pack(strings: Collection[str]) -> npt.NDArray[np.uint8]:
    """Encode strings as NUL-terminated UTF-8 in one byte array, so they can be saved in an .npz."""
    packed = "\0".join([*strings, ""])
    if packed.count("\0") != len(strings):
        raise ValueError("Cannot save strings that contain a NUL character")
    return np.frombuffer(packed.encode(), dtype=np.uint8)


def _unpack(packed: npt.NDArray[np.uint8]) -> list[str]:
    """Decode strings encoded by _pack."""
    return packed.tobytes().decode().split("\0")[:-1]
