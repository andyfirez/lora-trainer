"""Training disk cache invalidation for dataset images."""

from pathlib import Path

from src.services.datasets.cache_files import CacheKind, delete_caches
from src.services.datasets.preprocess import prepared_dir_path, resolve_prepared_path


def invalidate_te_cache_for_image(
    image_dir: str | Path,
    filename: str,
    target_resolution: int | None,
) -> None:
    if target_resolution is None:
        return
    prepared_dir = prepared_dir_path(image_dir, target_resolution)
    prepared_path = resolve_prepared_path(prepared_dir, filename)
    if prepared_path is None:
        return
    delete_caches(prepared_dir, prepared_path.stem, CacheKind.TEXT)
