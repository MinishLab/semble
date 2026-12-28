import hashlib
import json
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from semble.chunking.chunking import _DESIRED_CHUNK_LENGTH_CHARS
from semble.index.dense import SelectableBasicBackend
from semble.index.file_walker import walk_files
from semble.index.files import FileStatus, get_extensions, get_file_status
from semble.index.sparse_index import SparseIndex
from semble.index.types import CACHE_FORMAT_VERSION, FileManifestEntry, PersistencePath, PreviousIndex, make_chunk_id
from semble.types import CHUNKS_ADAPTER, ContentType
from semble.utils import is_git_url, resolve_model_name, resolve_sparse_model_name

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from semble.index import SembleIndex


def cache_key(path: str) -> str:
    """Compute the sha256 cache key for a local path or git URL."""
    if is_git_url(path):
        data = path.encode("utf-8")
    else:
        normalized = Path(path).expanduser().resolve()
        data = str(normalized).encode("utf-8")
    return hashlib.new("sha256", data).hexdigest()


def find_index_from_cache_folder(path: str, content: Sequence[ContentType] = (ContentType.CODE,)) -> Path:
    """Find an exact content index in the cache for a project path."""
    cache_dir = resolve_cache_folder() / cache_key(path)
    scope = "-".join(sorted({content_type.value for content_type in content}))
    return cache_dir / ("index" if scope == ContentType.CODE.value else f"index-{scope}")


def _windows_cache_dir(name: str) -> Path:
    """Get the default windows cache dir."""
    env_base = os.getenv("LOCALAPPDATA") or os.getenv("APPDATA")
    base = Path(env_base) if env_base is not None else Path.home() / "AppData" / "Local"
    return base / name / "Cache"


def _macos_cache_dir(name: str) -> Path:
    """Get the default macOS cache dir."""
    return Path.home() / "Library" / "Caches" / name


def _linux_cache_dir(name: str) -> Path:
    """Get the default Linux cache dir."""
    env_base = os.getenv("XDG_CACHE_HOME")
    base = Path(env_base) if env_base else Path.home() / ".cache"
    return base / name


def _get_valid_user_cache_dir() -> Path | None:
    """Gets the user cache dir if it is set and is a valid path."""
    user_cache_location = os.getenv("SEMBLE_CACHE_LOCATION")
    if user_cache_location is None:
        return None
    user_cache_dir = Path(user_cache_location)
    if not user_cache_dir.is_absolute():
        logger.warning("SEMBLE_CACHE_LOCATION is not an absolute path: %s", user_cache_location)
        return None

    return user_cache_dir


def resolve_cache_folder() -> Path:
    """Resolves a cache folder, respects SEMBLE_CACHE_LOCATION (highest precedence), XDG_CACHE_HOME."""
    name = "semble"
    if user_cache_dir := _get_valid_user_cache_dir():
        cache_dir = user_cache_dir
    elif sys.platform == "win32":
        cache_dir = _windows_cache_dir(name)
    elif sys.platform == "darwin":
        cache_dir = _macos_cache_dir(name)
    else:
        cache_dir = _linux_cache_dir(name)

    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def save_index_to_cache(index: "SembleIndex", path: str) -> None:
    """Save an index to the cache folder if it was freshly built."""
    if not index.loaded_from_disk:
        index.save(find_index_from_cache_folder(path, index.content))


def _metadata_matches(metadata: dict, model_path: str, content: Sequence[ContentType]) -> bool:
    """Return True if the stored metadata is compatible with the requested parameters."""
    try:
        content_type = tuple(ContentType(s) for s in metadata["content_type"])
        # chunk_size and cache_version are absent in indexes built before those fields were added;
        # treat that as a mismatch so old caches are transparently rebuilt in the current format.
        chunk_size_ok = metadata.get("chunk_size") == _DESIRED_CHUNK_LENGTH_CHARS
        version_ok = metadata.get("cache_version") == CACHE_FORMAT_VERSION
        return (
            metadata["model_path"] == model_path
            and metadata.get("sparse_model_path") == resolve_sparse_model_name()
            and set(content_type) == set(content)
            and chunk_size_ok
            and version_ok
        )
    except (KeyError, ValueError):
        return False


def _load_matching_metadata(
    path: str, model_path: str | None, content: Sequence[ContentType]
) -> tuple[PersistencePath, dict] | None:
    """Return the cached index files and metadata for path, or None if absent or built with other settings."""
    persistence_path = PersistencePath.from_path(find_index_from_cache_folder(path, content))
    if persistence_path.non_existing():
        return None
    try:
        metadata = json.loads(persistence_path.metadata.read_text(encoding="utf-8"))
    except ValueError:  # Truncated by a process killed mid-save; treat as a miss so the index is rebuilt.
        return None
    if model_path is None:
        model_path = resolve_model_name()
    if not _metadata_matches(metadata, model_path, content):
        return None
    return persistence_path, metadata


def get_validated_cache(path: str, model_path: str | None, content: Sequence[ContentType]) -> Path | None:
    """Validates the cache folder and returns the index path."""
    loaded = _load_matching_metadata(path, model_path, content)
    if loaded is None:
        return None
    persistence_path, metadata = loaded
    index_path = persistence_path.metadata.parent

    if is_git_url(str(path)):
        return index_path

    stored = {indexed_path: entry.get("mtime_ns") for indexed_path, entry in metadata.get("files", {}).items()}
    return index_path if _files_match(path, content, stored) else None


def is_index_current(index: "SembleIndex", path: str) -> bool:
    """Return True if an in-memory index of a local path still matches the files on disk."""
    indexed = {indexed_path: entry.mtime_ns for indexed_path, entry in index._manifest.items()}
    return _files_match(path, index.content, indexed)


def _files_match(path: str, content: Sequence[ContentType], mtimes: Mapping[str, int | None]) -> bool:
    """Return True if mtimes lists exactly the indexable files under path; stops at the first difference."""
    extensions = get_extensions(content)

    path_as_path = Path(path).resolve()
    root_prefix = os.path.join(str(path_as_path), "")
    matched = 0
    for file_path in walk_files(path_as_path, extensions=extensions):
        try:
            stat = file_path.stat()
            if get_file_status(file_path, stat) != FileStatus.VALID:
                continue
        except FileNotFoundError:
            continue  # deleted mid-walk
        if mtimes.get(str(file_path)[len(root_prefix) :]) != stat.st_mtime_ns:
            return False
        matched += 1
    return matched == len(mtimes)


def load_previous_for_incremental(
    path: str, model_path: str | None, content: Sequence[ContentType]
) -> PreviousIndex | None:
    """Load compatible index state for incremental reuse.

    :param path: Source path used to locate the cached index.
    :param model_path: Requested model, or None to use the default.
    :param content: Content types the cached index must support.
    :return: Previous index state, or None if the cache is unavailable or invalid.
    """
    try:
        loaded = _load_matching_metadata(path, model_path, content)
        if loaded is None:
            return None
        persistence_path, metadata = loaded

        raw_manifest = metadata.get("files")
        if not raw_manifest:
            return None
        manifest = {indexed_path: FileManifestEntry(**entry) for indexed_path, entry in raw_manifest.items()}

        chunks = CHUNKS_ADAPTER.validate_json(persistence_path.chunks.read_bytes())

        vectors = SelectableBasicBackend.load(persistence_path.semantic_index).vectors
        sparse_index = SparseIndex.load(persistence_path.sparse_index)
        chunk_count = len(chunks)
        if not (chunk_count == vectors.shape[0] == len(sparse_index.doc_order)):
            return None
        expected_ids: list[str] = []
        next_start = 0
        for indexed_path, entry in manifest.items():
            if entry.start != next_start or any(
                chunk.file_path != indexed_path for chunk in chunks[entry.start : entry.end]
            ):
                return None
            expected_ids.extend(make_chunk_id(indexed_path, slot) for slot in range(entry.count))
            next_start += entry.count
        if next_start != chunk_count or sparse_index.doc_order != expected_ids:
            return None

        return PreviousIndex(chunks=chunks, vectors=vectors, manifest=manifest, sparse_index=sparse_index)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        logger.debug("Unable to reuse incremental cache for %s", path, exc_info=True)
        return None
