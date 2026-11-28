"""Tests for per-step caption shuffling and dropout."""

import random
from pathlib import Path

from PIL import Image
from src.trainer.config import CaptionProcessingConfig, ConceptConfig, TrainConfig
from src.trainer.sdxl.caption import process_caption
from src.trainer.sdxl.dataset import ConceptDataset

TAGS = "1girl, smile, outdoors, sky, tree"


def test_shuffle_keeps_leading_tags_and_suffix() -> None:
    processing = CaptionProcessingConfig(shuffle_tags=True, keep_tokens=2)
    result = process_caption(["ohwx"], TAGS, " END", processing, random.Random(1))

    assert result.endswith(" END")
    tags = result.removesuffix(" END").split(", ")
    assert tags[:2] == ["ohwx", "1girl"]
    assert sorted(tags[2:]) == sorted(["smile", "outdoors", "sky", "tree"])
    assert tags[2:] != ["smile", "outdoors", "sky", "tree"]


def test_dropout_removes_the_whole_caption() -> None:
    assert process_caption(["ohwx"], TAGS, " END", CaptionProcessingConfig(dropout_rate=1.0)) == ""


def test_processing_is_off_by_default_and_keep_tokens_alone_does_not_enable_it() -> None:
    assert not CaptionProcessingConfig().enabled
    assert not CaptionProcessingConfig(keep_tokens=3).enabled
    assert process_caption(["ohwx"], TAGS, "", CaptionProcessingConfig()) == f"ohwx, {TAGS}"


def test_enabled_processing_turns_off_text_encoder_cache() -> None:
    config = TrainConfig(
        caption_processing={"shuffle_tags": True},
        cache_text_encoder_outputs=True,
        cache_text_encoder_outputs_to_disk=True,
    )
    assert not config.cache_text_encoder_outputs
    assert not config.cache_text_encoder_outputs_to_disk

    reloaded = TrainConfig.from_yaml(config.to_yaml())
    assert reloaded.caption_processing.shuffle_tags


def test_dataset_applies_processing_per_item(tmp_path: Path) -> None:
    Image.new("RGB", (64, 64)).save(tmp_path / "a.png")
    (tmp_path / "a.txt").write_text(TAGS, encoding="utf-8")
    concept = ConceptConfig(dataset_id=1, image_dir=str(tmp_path), prepared_dir=str(tmp_path), repeats=1)

    dataset = ConceptDataset(
        concept,
        64,
        cache_mode=True,
        caption_processing=CaptionProcessingConfig(shuffle_tags=True),
    )
    random.seed(0)
    captions = {dataset[0]["caption"] for _ in range(20)}

    assert len(captions) > 1
    assert all(sorted(c.split(", ")) == sorted(TAGS.split(", ")) for c in captions)
