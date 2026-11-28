"""Tests for training cache file naming."""

from pathlib import Path

import pytest
from src.services.datasets.cache_files import CacheKind, delete_caches, parse_cache_name
from src.services.datasets.reconcile import _remove_orphan_prepared_files


@pytest.mark.parametrize(
    ("name", "stem", "kind"),
    [
        ("a_sdxl.npz", "a", CacheKind.LATENT),
        ("my_te_photo_flux1.npz", "my_te_photo", CacheKind.LATENT),
        ("a_flux2.npz", "a", CacheKind.LATENT),
        ("a_anima.npz", "a", CacheKind.LATENT),
        ("a_sdxl_te.npz", "a_sdxl", CacheKind.TEXT),
        ("a_b_flux1_t5512_te.pt", "a_b", CacheKind.TEXT),
        ("a_flux2_qwen3_512_te.pt", "a", CacheKind.TEXT),
        ("a_anima_9f0c12_te.pt", "a", CacheKind.TEXT),
    ],
)
def test_parse_cache_name(name: str, stem: str, kind: CacheKind) -> None:
    assert parse_cache_name(name) == (stem, kind)


@pytest.mark.parametrize("name", ["a.png", "a_te.png", "_sdxl.npz", "a.npz"])
def test_parse_cache_name_ignores_other_files(name: str) -> None:
    assert parse_cache_name(name) is None


def test_delete_caches_only_touches_the_requested_stem(tmp_path: Path) -> None:
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    for name in ("a_flux1.npz", "a_te.npz", "a_b_flux1.npz", "a.png"):
        (prepared / name).write_bytes(b"x")

    assert sorted(delete_caches(prepared, "a")) == ["a_flux1.npz", "a_te.npz"]
    assert sorted(p.name for p in prepared.iterdir()) == ["a.png", "a_b_flux1.npz"]


def test_orphan_cleanup_keeps_caches_of_existing_images(tmp_path: Path) -> None:
    prepared = tmp_path / ".prepared" / "1024"
    prepared.mkdir(parents=True)
    kept = ["a.png", "a_flux1.npz", "a_anima.npz", "a_flux1_t5512_te.pt", "a_anima_ff00_te.pt"]
    orphans = ["gone_flux2.npz", "gone_flux2_qwen3_512_te.pt"]
    for name in (*kept, *orphans):
        (prepared / name).write_bytes(b"x")

    removed = _remove_orphan_prepared_files(image_dir=tmp_path, target_resolution=1024, disk_filenames=["a.png"])

    assert sorted(removed) == orphans
    assert sorted(p.name for p in prepared.iterdir()) == sorted(kept)
