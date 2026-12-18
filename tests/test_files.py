from pathlib import Path

import pytest

from semble.index.files import (
    _CODE_LANGUAGES,
    _CONFIG_LANGUAGES,
    _DATA_LANGUAGES,
    _DOC_LANGUAGES,
    detect_language,
    get_extensions,
)
from semble.types import ContentType


@pytest.mark.parametrize(
    ("name", "content", "language"),
    [
        ("a.py", b"", "python"),
        ("b.js", b"", "javascript"),
        ("c.txt", b"", None),
        ("deploy", b"#!/bin/sh\nrsync -a src dst\n", "bash"),
        ("tool", b"#!/usr/bin/env python3.12\n", "python"),
        ("serve", b"#!/usr/bin/env -S node --no-warnings\n", "javascript"),
        ("utf8", b"#!/usr/bin/env -S PYTHONUTF8=1 python3\n", "python"),
        ("hook", b"#!/usr/bin/zsh\n", "zsh"),
        ("odd", b"#!/usr/bin/env unknown-interpreter\n", None),
        ("notes", b"no shebang here\n", None),
        ("bare", b"#!\n", None),
        ("env-only", b"#!/usr/bin/env\n", None),
        ("binary", b"\x7fELF\x02\x01\x01\x00", None),
        ("missing", None, None),
    ],
)
def test_detect_language(tmp_path: Path, name: str, content: bytes | None, language: str | None) -> None:
    """Languages come from the extension, or from the shebang of a file without one."""
    path = tmp_path / name
    if content is not None:
        path.write_bytes(content)
    assert detect_language(path) == language


def test_language_sets_are_consistent() -> None:
    """Code, doc, config, and data language sets are mutually disjoint."""
    sets = {"code": _CODE_LANGUAGES, "docs": _DOC_LANGUAGES, "config": _CONFIG_LANGUAGES, "data": _DATA_LANGUAGES}
    for a, set_a in sets.items():
        for b, set_b in sets.items():
            if a < b:
                assert set_a.isdisjoint(set_b), f"{a} and {b} overlap: {set_a & set_b}"


@pytest.mark.parametrize(
    ("types", "includes", "excludes"),
    [
        ([ContentType.CODE], [".py"], [".md", ".csv", ".toml"]),
        ([ContentType.DOCS], [".md"], [".py", ".csv", ".toml"]),
        ([ContentType.CONFIG], [".toml"], [".py", ".md", ".csv"]),
        ([ContentType.CODE, ContentType.DOCS], [".py", ".md"], [".csv", ".toml"]),
        (list(ContentType), [".py", ".md", ".toml"], []),
    ],
)
def test_get_extensions(types: list[ContentType], includes: list[str], excludes: list[str]) -> None:
    """get_extensions returns the right extensions for each combination of content types."""
    exts = set(get_extensions(types))
    for ext in includes:
        assert ext in exts
    for ext in excludes:
        assert ext not in exts


def test_all_excludes_data_extensions() -> None:
    """--content all does not include data file extensions (csv, json, tsv, psv)."""
    all_exts = set(get_extensions(list(ContentType)))
    for ext in (".csv", ".tsv", ".psv", ".json", ".json5"):
        assert ext not in all_exts, f"{ext} should not be indexed by 'all'"
