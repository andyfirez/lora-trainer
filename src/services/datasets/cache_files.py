"""Names of the training caches stored beside prepared images.

Single source of truth for every trainer's disk cache, so invalidation and orphan
cleanup recognise all model families. Keep in sync with the writers in
``src/trainer``.
"""

import re
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple


class CacheKind(StrEnum):
    LATENT = "latent"
    TEXT = "text"


class CacheName(NamedTuple):
    stem: str
    kind: CacheKind


_PATTERNS: tuple[tuple[re.Pattern[str], CacheKind], ...] = (
    (re.compile(r"(?P<stem>.+)_(?:sdxl|flux1|flux2|anima)\.npz"), CacheKind.LATENT),
    (re.compile(r"(?P<stem>.+?)_(?:flux1_t5\d+|flux2_qwen3_\d+|anima_[0-9a-f]+)_te\.pt"), CacheKind.TEXT),
    (re.compile(r"(?P<stem>.+)_te\.npz"), CacheKind.TEXT),
)


def parse_cache_name(name: str) -> CacheName | None:
    """Return the image stem and kind of a cache file name, or ``None`` for other files."""
    for pattern, kind in _PATTERNS:
        match = pattern.fullmatch(name)
        if match is not None:
            return CacheName(match.group("stem"), kind)
    return None


def delete_caches(directory: Path, stem: str, kind: CacheKind | None = None) -> list[str]:
    """Delete the caches of one image (all kinds by default). Returns removed file names."""
    if not directory.is_dir():
        return []
    removed: list[str] = []
    for path in list(directory.iterdir()):
        parsed = parse_cache_name(path.name)
        if parsed is None or parsed.stem != stem or (kind is not None and parsed.kind != kind):
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError:
            continue
        removed.append(path.name)
    return removed
