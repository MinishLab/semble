import os
import shutil
from pathlib import Path

import pytest

from semble.index.file_walker import walk_files
from semble.index.files import get_extensions
from semble.types import ContentType


def _touch(path: Path, content: str = "x = 1\n") -> None:
    """Create path (and any missing parents) and write content to it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


@pytest.mark.parametrize("relative_root", [False, True])
@pytest.mark.parametrize(
    ("files", "gitignore", "sembleignore", "expected"),
    [
        # Default-ignored dirs (.venv, node_modules, .cache) are always skipped.
        (
            ["src/a.py", ".venv/lib/b.py", "node_modules/pkg/c.py", ".cache/uv/d.py"],
            None,
            None,
            {"src/a.py"},
        ),
        # Root .gitignore excludes both directories and files.
        (
            ["src/keep.py", "local/ignored.py", "generated.py"],
            "local/\ngenerated.py\n# comment",
            None,
            {"src/keep.py"},
        ),
        # Negation (`!`) patterns re-include previously ignored files.
        (
            ["out/a.py", "out/keep.py"],
            "out/*\n!out/keep.py\n",
            None,
            {"out/keep.py"},
        ),
        # Allow-list style gitignore (`*` + `!*/` + `!*.py`) must not prune subdirs.
        (
            ["main.py", "internal/pkg/foo.py", "internal/pkg/bar.py"],
            "*\n!*/\n!*.py\n",
            None,
            {"main.py", "internal/pkg/foo.py", "internal/pkg/bar.py"},
        ),
        # Ignored-parent negation: out/* prunes out/deep/, so out/deep/keep.py must not leak.
        (
            ["out/deep/keep.py"],
            "out/*\n!out/deep/keep.py\n",
            None,
            set(),
        ),
        # Ignored-parent negation: out/* prunes out/deep/, so out/deep/keep.py must not leak.
        (
            ["out/deep/keep.py"],
            None,
            "out/*\n!out/deep/keep.py\n",
            set(),
        ),
        # Explicit file negation bypasses extension filter: !special.kjs is yielded even if .kjs is not in extensions.
        (
            ["special.kjs", "other.kjs", "main.py"],
            None,
            "*.kjs\n!special.kjs\n",
            {"main.py", "special.kjs"},
        ),
        # Glob negation without suffix does NOT bypass extension filter.
        (
            [".github/workflows/ci.yaml", "src/main.py"],
            None,
            "!.github/*\n",
            {"src/main.py"},
        ),
        # Directory negation does NOT bypass extension filter: files inside vendor/ still need a matching extension.
        (
            ["vendor/special.kjs", "vendor/main.py"],
            None,
            "*\n!vendor/\n",
            {"vendor/main.py"},
        ),
    ],
)
def test_walk_files_filtering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files: list[str],
    gitignore: str | None,
    sembleignore: str | None,
    expected: set[str],
    relative_root: bool,
) -> None:
    """Directory defaults, gitignore patterns, and negations filter the yielded files, also from a relative root."""
    for rel in files:
        _touch(tmp_path / rel)
    if gitignore is not None:
        (tmp_path / ".gitignore").write_text(gitignore)
    if sembleignore is not None:
        (tmp_path / ".sembleignore").write_text(sembleignore)

    if relative_root:
        monkeypatch.chdir(tmp_path)
    root = Path(".") if relative_root else tmp_path
    found = {p.relative_to(root).as_posix() for p in walk_files(root, [".py"])}
    assert found == expected


def test_walk_files_includes_scripts_by_shebang(tmp_path: Path) -> None:
    """A file without an extension is walked if its shebang names a language of the requested content."""
    _touch(tmp_path / "bin/backup", "#!/bin/sh\nrsync -a /srv/data backup-host:/srv/data\n")
    _touch(tmp_path / "bin/notes", "not a script\n")
    assert [p.name for p in walk_files(tmp_path, get_extensions([ContentType.CODE]))] == ["backup"]
    assert list(walk_files(tmp_path, get_extensions([ContentType.DOCS]))) == []


def test_walk_files_prunes_ignored_dirs(tmp_path: Path) -> None:
    """Ignored directories are pruned so os.walk never descends into them."""
    _touch(tmp_path / "src" / "a.py")
    _touch(tmp_path / "node_modules" / "deep" / "deeper" / "b.js")

    visited = list(walk_files(tmp_path, [".py", ".js"]))
    assert not any("node_modules" in str(v) for v in visited), visited


def test_is_ignored_skips_spec_with_unrelated_base(tmp_path: Path) -> None:
    """An IgnoreSpec whose base is not an ancestor of the path is silently skipped.

    When the first spec has an unrelated base, the ValueError is caught and the
    spec is skipped without crashing. A second spec with the correct base can
    still ignore the file.
    """
    from pathspec import GitIgnoreSpec

    from semble.index.file_walker import IgnoreSpec, _is_ignored

    # Create two unrelated directory trees
    project_a = tmp_path / "project_a"
    project_b = tmp_path / "project_b"
    project_a.mkdir()
    project_b.mkdir()

    target_file = project_a / "keep.py"
    target_file.write_text("x = 1\n")

    # Spec rooted at project_b — unrelated to target_file
    unrelated_spec = IgnoreSpec(
        base=project_b,
        spec=GitIgnoreSpec.from_lines(["*.py"]),
    )

    # With only the unrelated spec the file is not ignored (spec is skipped),
    # and, crucially, no exception is raised.
    ignored, _ = _is_ignored(target_file, False, [unrelated_spec])
    assert ignored is False

    # Spec rooted at project_a that ignores .py files
    matching_spec = IgnoreSpec(
        base=project_a,
        spec=GitIgnoreSpec.from_lines(["*.py"]),
    )

    # The unrelated spec is safely skipped; the matching spec ignores the file.
    ignored, _ = _is_ignored(target_file, False, [unrelated_spec, matching_spec])
    assert ignored is True


def test_walk_files_skips_symlinks(tmp_path: Path) -> None:
    """Symlinked files and directories are skipped; real paths are still walked."""
    # Real directory with a file
    real_dir = tmp_path / "real_pkg" / "src"
    _touch(real_dir / "mod.py")

    # A symlink to that directory from another location
    link_parent = tmp_path / "wrapper" / "src"
    link_parent.mkdir(parents=True)
    (link_parent / "linked").symlink_to(real_dir)

    # A symlink to a single file
    _touch(tmp_path / "original.py")
    (tmp_path / "link_to_original.py").symlink_to(tmp_path / "original.py")

    found = {p.relative_to(tmp_path).as_posix() for p in walk_files(tmp_path, [".py"])}

    # Real paths are present
    assert "real_pkg/src/mod.py" in found
    assert "original.py" in found

    # Symlink-based paths are absent
    assert "wrapper/src/linked/mod.py" not in found
    assert "link_to_original.py" not in found


def test_walk_files_skips_directory_deleted_during_walk(tmp_path: Path) -> None:
    """A directory removed after its parent was listed is skipped instead of raising."""
    _touch(tmp_path / "a" / "one.py")
    _touch(tmp_path / "b" / "two.py")

    walker = walk_files(tmp_path, [".py"])
    first = next(walker)
    shutil.rmtree(tmp_path / "b")

    assert [first, *walker] == [tmp_path / "a" / "one.py"]


@pytest.mark.skipif(os.name == "nt", reason="chmod cannot lock a directory on Windows")
def test_walk_files_skips_unreadable_directory(tmp_path: Path) -> None:
    """A directory we have no permission to open is skipped instead of raising."""
    _touch(tmp_path / "a.py")
    _touch(tmp_path / "locked" / "b.py")
    (tmp_path / "locked").chmod(0)
    found = list(walk_files(tmp_path, [".py"]))
    (tmp_path / "locked").chmod(0o700)  # let pytest clean up

    assert found == [tmp_path / "a.py"]


@pytest.mark.parametrize("layout", ["repo", "worktree", "no_git"])
def test_walk_files_honours_git_info_exclude(tmp_path: Path, layout: str) -> None:
    """Patterns in the root repo's .git/info/exclude are skipped, also when .git is a worktree file."""
    root = tmp_path / "root"
    _touch(root / "src" / "a.py")
    _touch(root / "worktrees" / "copy" / "src" / "a.py")
    common = tmp_path / "main" / ".git" if layout == "worktree" else root / ".git"
    if layout != "no_git":
        _touch(common / "info" / "exclude", "worktrees/\n")
    if layout == "worktree":
        gitdir = common / "worktrees" / "root"
        _touch(gitdir / "commondir", "../..\n")
        _touch(root / ".git", f"gitdir: {gitdir}\n")

    found = {p.relative_to(root).as_posix() for p in walk_files(root, [".py"])}
    expected = {"src/a.py"} if layout != "no_git" else {"src/a.py", "worktrees/copy/src/a.py"}
    assert found == expected


@pytest.mark.parametrize("search_root", ["app", "app/src"])
def test_walk_files_stops_at_nested_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search_root: str) -> None:
    """Searching inside a nested repo honours its own ignore rules but not the workspace's."""
    _touch(tmp_path / ".gitignore", "app/\n")
    app = tmp_path / "app"
    _touch(app / ".gitignore", "ignored.py\n")
    (app / ".git").mkdir()
    _touch(app / "src" / "auth.py")
    _touch(app / "src" / "ignored.py")
    monkeypatch.chdir(tmp_path)

    assert list(walk_files(tmp_path / search_root, [".py"])) == [app / "src" / "auth.py"]


@pytest.mark.parametrize(
    ("cwd", "search_root", "expected"),
    [
        (".", None, {"src/a.py"}),
        (".", "pkg", {"src/a.py"}),
        ("pkg", None, {"src/a.py", "deps/lib.py"}),
        ("other", "../pkg", {"src/a.py", "deps/lib.py"}),
    ],
    ids=["absolute", "relative", "cwd_below_ignore", "cwd_beside_root"],
)
def test_walk_files_honours_ignore_files_between_cwd_and_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cwd: str, search_root: str | None, expected: set[str]
) -> None:
    """Searching a subdirectory applies ignore files from the current directory down, but none above or beside it."""
    root = tmp_path.resolve()
    _touch(root / ".gitignore", "pkg/deps/\n")
    _touch(root / "pkg" / "src" / "a.py")
    _touch(root / "pkg" / "deps" / "lib.py")
    (root / "other").mkdir()
    monkeypatch.chdir(root / cwd)

    walk_root = Path(search_root) if search_root else root / "pkg"
    found = {p.relative_to(walk_root).as_posix() for p in walk_files(walk_root, [".py"])}
    assert found == expected
