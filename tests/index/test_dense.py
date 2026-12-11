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
