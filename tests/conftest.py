import re
import textwrap
import zlib
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import numpy.typing as npt
import pytest
from scipy.sparse import csr_matrix

from semble.types import Chunk


def make_chunk(content: str, file_path: str = "src/module.py") -> Chunk:
    """Create a minimal Chunk for use in tests."""
    return Chunk(
        content=content,
        file_path=file_path,
        start_line=1,
        end_line=content.count("\n") + 1,
        language="python",
    )


@pytest.fixture
def tmp_py_file(tmp_path: Path) -> Path:
    """A simple Python file with two functions."""
    code = textwrap.dedent(
        """\
        def add(a, b):
            \"\"\"Add two numbers.\"\"\"
            return a + b

        def subtract(a, b):
            return a - b

        X = 42
        """
    )
    f = tmp_path / "math_utils.py"
    f.write_text(code)
    return f


@pytest.fixture
def tmp_project(tmp_path: Path) -> Path:
    """A small project with a few Python files."""
    (tmp_path / "auth.py").write_text(
        textwrap.dedent(
            """\
            def authenticate(token):
                \"\"\"Verify an auth token.\"\"\"
                return token == "secret"

            def login(username, password):
                return authenticate(password)
            """
        )
    )
    (tmp_path / "utils.py").write_text(
        textwrap.dedent(
            """\
            def format_name(first, last):
                return f"{first} {last}"

            class Config:
                debug = False
                host = "localhost"
            """
        )
    )
    (tmp_path / "README.md").write_text("# Test project\n")
    return tmp_path


@pytest.fixture
def mock_model() -> MagicMock:
    """A model stub that returns deterministic random embeddings."""
    model = MagicMock()
    rng = np.random.default_rng(42)
    _dim = 256

    def _encode(texts: list[str], **kwargs: Any) -> npt.NDArray[np.float32]:
        embs = rng.standard_normal((len(texts), _dim)).astype(np.float32)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        normalized: npt.NDArray[np.float32] = embs / (norms + 1e-8)
        return normalized

    model.encode.side_effect = _encode
    model.dim = _dim
    return model


class FakeSparseModel:
    """Sparse model stand-in that weights hashed lowercase words by count, so tests need no download."""

    dim = 4096

    def encode_document(self, texts: list[str], **kwargs: Any) -> csr_matrix:
        """Encode each text as counts of its hashed words."""
        rows, cols = [], []
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                rows.append(row)
                cols.append(zlib.crc32(word.encode()) % self.dim)
        matrix = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(texts), self.dim))
        matrix.sum_duplicates()
        return matrix

    def encode_query(self, text: str, **kwargs: Any) -> csr_matrix:
        """Encode a query like a document."""
        return self.encode_document([text])


@pytest.fixture(autouse=True)
def fake_sparse_model(monkeypatch: pytest.MonkeyPatch) -> FakeSparseModel:
    """Replace the sparse model in every test."""
    model = FakeSparseModel()
    monkeypatch.setattr("semble.index.sparse_index.load_sparse_model", lambda: model)
    return model
