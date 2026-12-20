import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from vicinity.backends.basic import BasicArgs

from semble.index import dense
from semble.index.dense import SelectableBasicBackend, load_model


def test_save_load_roundtrip(tmp_path: Path) -> None:
    """Test save and load roundtrip."""
    vecs = np.random.default_rng(seed=42).normal(size=(10, 32))
    args = BasicArgs()
    selectable = SelectableBasicBackend(vecs, args)
    selectable.save(tmp_path)

    selectable_2 = SelectableBasicBackend.load(tmp_path)
    assert np.allclose(selectable.vectors, selectable_2.vectors)


def test_query_empty_selector_returns_empty_arrays() -> None:
    """Querying with an empty selector returns empty index and distance arrays per query vector."""
    rng = np.random.default_rng(seed=42)
    selectable = SelectableBasicBackend(rng.normal(size=(5, 16)).astype(np.float32), BasicArgs())
    results = selectable.query(
        rng.normal(size=(2, 16)).astype(np.float32),
        k=3,
        selector=np.empty(0, dtype=np.int_),
    )
    assert len(results) == 2
    assert all(len(indices) == 0 and len(distances) == 0 for indices, distances in results)


def _raise_download_error(_path: str) -> None:
    raise RuntimeError("Could not download model")


@pytest.mark.parametrize(
    ("load", "message"),
    [(lambda _path: threading.Event().wait(), "Timed out"), (_raise_download_error, "Could not download")],
    ids=["hub_silent", "hub_error"],
)
def test_load_model_fails_instead_of_hanging(
    monkeypatch: pytest.MonkeyPatch, load: Callable[[str], object], message: str
) -> None:
    """load_model raises when the Hub never answers, and passes load errors through."""
    monkeypatch.setattr(dense, "_MODEL_LOAD_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(dense, "_load_cached", load)
    with pytest.raises(RuntimeError, match=message):
        load_model("some/model")
