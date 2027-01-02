import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from pathspec import GitIgnoreSpec

from semble.index.files import file_extension


@dataclass(frozen=True)
class IgnoreSpec:
    base: Path
    spec: GitIgnoreSpec


_DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git/",
        ".hg/",
        ".svn/",
        "__pycache__/",
        "node_modules/",
        ".venv/",
        "venv/",
        ".tox/",
        ".mypy_cache/",
        ".pytest_cache/",
        ".ruff_cache/",
        ".cache/",
        ".semble/",
        ".next/",
        "dist/",
        "build/",
        ".eggs/",
    }
)


def _load_ignore_for_dir(directory: Path) -> GitIgnoreSpec | None:
    """Loads a gitignore and sembleignore for a dir."""
    gitignore = directory / ".gitignore"
    sembleignore = directory / ".sembleignore"

    lines = []
    if gitignore.is_file():
        lines.extend(gitignore.read_text(encoding="utf-8", errors="ignore").splitlines())
    if sembleignore.is_file():
        lines.extend(sembleignore.read_text(encoding="utf-8", errors="ignore").splitlines())
    if lines:
        return GitIgnoreSpec.from_lines(lines)
    return None


def _load_git_info_exclude(root: Path) -> GitIgnoreSpec | None:
    """Load .git/info/exclude for a repo root, following a worktree's .git file to the common dir."""
    git = root / ".git"
    if git.is_file():
        # Worktree: ".git" holds "gitdir: <path>"; info/exclude lives in the common dir.
        git = root / git.read_text(encoding="utf-8", errors="ignore").strip().removeprefix("gitdir:").strip()
        commondir = git / "commondir"
        if commondir.is_file():
            git = git / commondir.read_text(encoding="utf-8").strip()
    exclude = git / "info" / "exclude"
    if exclude.is_file():
        return GitIgnoreSpec.from_lines(exclude.read_text(encoding="utf-8", errors="ignore").splitlines())
    return None


def walk_files(root: Path, extensions: Sequence[str], ignore: Sequence[str] | None = None) -> Iterator[Path]:
    """Yield files under root matching extensions, skipping ignored paths.

    Directories matching DEFAULT_IGNORED_DIRS plus any names in ignore are always
    skipped. If the root contains a .gitignore, its patterns are also honoured, as are
    the root repository's .git/info/exclude patterns. When root is below the current
    directory, parent ignore files apply up to the nearest Git root or current directory.

    :param root: Root directory to walk.
    :param extensions: List of file extensions to match.
    :param ignore: Additional patterns to ignore.
    :yield: Path to each file under root matching the criteria.
    :ytype: Path
    """
    extensions_set = frozenset(extensions)
    dir_patterns = list(sorted(_DEFAULT_IGNORED_DIRS)) + list(ignore or [])
    base_spec = GitIgnoreSpec.from_lines(dir_patterns, backend="simple")
    specs = [IgnoreSpec(base=root, spec=base_spec)]
    exclude_spec = _load_git_info_exclude(root)
    if exclude_spec is not None:
        specs.append(IgnoreSpec(base=root, spec=exclude_spec))
    cwd = Path.cwd().resolve()
    resolved_root = root.resolve()
    parents = []
    directory = root
    for parent in root.parents:
        resolved = parent.resolve()
        if not resolved.is_relative_to(cwd) or not resolved_root.is_relative_to(resolved):
            break
        if (directory / ".git").exists():
            break
        parents.append(parent)
        directory = parent
    for parent in reversed(parents):
        if (spec := _load_ignore_for_dir(parent)) is not None:
            specs.append(IgnoreSpec(base=parent, spec=spec))
    yield from _walk(root, specs, extensions_set)


def _is_ignored(path: Path, is_dir: bool, specs: list[IgnoreSpec]) -> tuple[bool, bool]:
    """Check if a path is ignored by any of the provided ignore specs."""
    path_str = str(path)
    ignored = False
    found = False
    for ignore_spec in specs:
        base = str(ignore_spec.base)
        # Paths under Path(".") have no "./" prefix.
        base = "" if base == "." else os.path.join(base, "")
        # If the base is not an ancestor of the path, this spec does not apply.
        if not path_str.startswith(base):
            continue

        relative_str = path_str[len(base) :].replace(os.sep, "/")
        # We need to add a trailing slash. Gitignore
        # matches dirs as trailing '/'.
        if is_dir:
            relative_str += "/"

        # Loop over all the patterns
        for pattern in ignore_spec.spec.patterns:
            # This pattern doesn't do anything.
            if pattern.include is None:
                continue

            if pattern.match_file(relative_str) is not None:
                ignored = pattern.include
                # Bypass extension filter only for negation patterns with a file
                # extension suffix (e.g. !special.kjs, !*.py). Patterns without
                # a suffix (e.g. !vendor/, !.github/*) target directories or
                # broad globs and should not bypass extension filtering.
                pat = pattern.pattern
                found = not ignored and isinstance(pat, str) and bool(Path(pat.rstrip("/")).suffix)

    return ignored, found


def _walk(
    directory: Path,
    inherited_specs: list[IgnoreSpec],
    extensions: frozenset[str],
) -> Iterator[Path]:
    """Recursive function for walking files under a directory."""
    try:
        with os.scandir(directory) as entries:
            # Don't follow symlinks
            items = sorted((Path(entry.path), entry) for entry in entries if not entry.is_symlink())
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return  # unreadable, or removed or replaced since its parent was listed

    spec = _load_ignore_for_dir(directory)
    if spec is not None:
        inherited_specs = [
            *inherited_specs,
            IgnoreSpec(base=directory, spec=spec),
        ]

    for item, entry in items:
        is_dir = entry.is_dir()
        is_ignored, found = _is_ignored(item, is_dir, inherited_specs)
        if is_ignored:
            continue

        if is_dir:
            yield from _walk(item, inherited_specs, extensions)
        elif entry.is_file() and (found or file_extension(item) in extensions):
            yield item
