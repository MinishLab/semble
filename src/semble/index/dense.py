from __future__ import annotations

import logging
import threading
from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
from huggingface_hub.errors import LocalEntryNotFoundError
from huggingface_hub.utils.tqdm import disable_progress_bars
from model2vec import StaticModel
from vicinity.backends.basic import CosineBasicBackend
from vicinity.datatypes import QueryResult
from vicinity.utils import normalize

from semble.types import Chunk
from semble.utils import resolve_model_name

_MODEL_LOAD_TIMEOUT_SECONDS = 300
_DOWNLOAD_ADVICE = (
    "This is a one-time download that is cached afterwards. Check your network access to the Hub, or set "
    "SEMBLE_MODEL_NAME to a local path."
)


def _drop_unauthenticated_warning(record: logging.LogRecord) -> bool:
    """Drop the Hub's unauthenticated-request warning; the public model downloads fine without a token."""
    return "unauthenticated requests" not in record.getMessage()


@cache
def _load_cached(model_path: str) -> StaticModel:
    """Load a model and cache it, but only after the path resolves."""
    # Disable HF progress bars since the model is loaded silently in the background during indexing.
    disable_progress_bars()
    logging.getLogger("huggingface_hub.utils._http").addFilter(_drop_unauthenticated_warning)
    try:
        try:
            return StaticModel.from_pretrained(model_path, force_download=False)
        except ValueError:
            return StaticModel.from_pretrained(model_path, force_download=True)
    except LocalEntryNotFoundError as e:
        raise RuntimeError(
            f"Could not download model '{model_path}' from the Hugging Face Hub (huggingface.co). {_DOWNLOAD_ADVICE}"
        ) from e


def load_model(model_path: str | None = None) -> tuple[StaticModel, str]:
    """Return the current model, loading the default if none was provided."""
    if model_path is None:
        model_path = resolve_model_name()
    # The Hub's first request has no timeout, so a silent network would hang forever; wait on a daemon thread instead.
    outcome: list[StaticModel | Exception] = []

    def _load() -> None:
        try:
            outcome.append(_load_cached(model_path))
        except Exception as e:
            outcome.append(e)

    thread = threading.Thread(target=_load, daemon=True)
    thread.start()
    thread.join(_MODEL_LOAD_TIMEOUT_SECONDS)
    if not outcome:
        raise RuntimeError(
            f"Timed out after {_MODEL_LOAD_TIMEOUT_SECONDS}s loading model '{model_path}' from the Hugging Face Hub "
            f"(huggingface.co). {_DOWNLOAD_ADVICE}"
        )
    if isinstance(outcome[0], Exception):
        raise outcome[0]
    return outcome[0], model_path


def embed_chunks(model: StaticModel, chunks: list[Chunk]) -> npt.NDArray[np.float32]:
    """Embed chunks using the configured model."""
    if not chunks:
        return np.empty((0, model.dim), dtype=np.float32)
    return np.array(
        model.encode([c.content for c in chunks], use_multiprocessing=False, max_length=None), dtype=np.float32
    )


class SelectableBasicBackend(CosineBasicBackend):
    def _selector_dist(self, x: npt.NDArray, selector: npt.NDArray[np.int_]) -> npt.NDArray:
        """Compute cosine distance."""
        x_norm = normalize(x)
        sim = x_norm.dot(self._vectors[selector].T)
        return 1 - sim

    def query(self, vectors: npt.NDArray, k: int, selector: npt.NDArray[np.int_] | None = None) -> QueryResult:
        """Batched distance query.

        :param vectors: The vectors to query.
        :param k: The number of nearest neighbors to return.
        :param selector: Optional array of chunk indices to filter results by.
        :return: A list of tuples with the indices and distances.
        :raises ValueError: If k is less than 1.
        """
        if k < 1:
            raise ValueError(f"k should be >= 1, is now {k}")

        out: QueryResult = []
        num_vectors = len(self.vectors)
        effective_k = min(k, num_vectors)
        if selector is not None:
            effective_k = min(effective_k, len(selector))
        if effective_k == 0:
            return [(np.empty(0, dtype=np.int_), np.empty(0, dtype=self.vectors.dtype)) for _ in range(len(vectors))]

        # Batch the queries
        for index in range(0, len(vectors), 1024):
            batch = vectors[index : index + 1024]
            if selector is not None:
                distances = self._selector_dist(batch, selector)
            else:
                distances = self._dist(batch)

            # Efficiently get the k smallest distances
            indices = np.argpartition(distances, kth=effective_k - 1, axis=1)[:, :effective_k]
            sorted_indices = np.take_along_axis(
                indices, np.argsort(np.take_along_axis(distances, indices, axis=1)), axis=1
            )
            sorted_distances = np.take_along_axis(distances, sorted_indices, axis=1)

            # Extend the output with tuples of (indices, distances)
            if selector is not None:
                sorted_indices = selector[sorted_indices]
            out.extend(zip(sorted_indices, sorted_distances))

        return out

    def save(self, path: Path) -> None:
        """Save the selectable basic backend."""
        path.mkdir(parents=True, exist_ok=True)
        super().save(path)

    @classmethod
    def load(cls, path: Path) -> "SelectableBasicBackend":
        """Load a selectable basic backend."""
        loaded = super().load(path)
        return SelectableBasicBackend(loaded.vectors, loaded.arguments)
