"""Caption and sample prompt assembly with trigger words."""

import random

from src.trainer.config import CaptionProcessingConfig, ConceptConfig


def collect_trigger_words(concepts: list[ConceptConfig]) -> list[str]:
    if not concepts:
        return []
    return [word.strip() for word in concepts[0].trigger_words if word.strip()]


def join_trigger_words_and_text(trigger_words: list[str], text: str, suffix: str = "") -> str:
    parts = [word.strip() for word in trigger_words if word.strip()]
    if text.strip():
        parts.append(text.strip())
    caption = ", ".join(parts)
    return f"{caption}{suffix}"


def process_caption(
    trigger_words: list[str],
    text: str,
    suffix: str,
    processing: CaptionProcessingConfig,
    rng: random.Random | None = None,
) -> str:
    """Assemble one training caption, applying dropout and tag shuffling.

    A dropped caption is empty (trigger words and suffix included). The suffix is
    appended after shuffling so it stays last.
    """
    source = rng or random
    if processing.dropout_rate > 0 and source.random() < processing.dropout_rate:
        return ""
    caption = join_trigger_words_and_text(trigger_words, text)
    if processing.shuffle_tags:
        tags = [tag.strip() for tag in caption.split(",") if tag.strip()]
        head, tail = tags[: processing.keep_tokens], tags[processing.keep_tokens :]
        source.shuffle(tail)
        caption = ", ".join(head + tail)
    return f"{caption}{suffix}"


def apply_trigger_words_to_prompt(prompt: str, trigger_words: list[str]) -> str:
    stripped = prompt.strip()
    words = [word.strip() for word in trigger_words if word.strip()]
    if not words:
        return stripped
    prefix = ", ".join(words)
    if not stripped:
        return prefix
    lower_stripped = stripped.lower()
    lower_prefix = prefix.lower()
    if lower_stripped == lower_prefix or lower_stripped.startswith(f"{lower_prefix},"):
        return stripped
    return f"{prefix}, {stripped}"


def apply_trigger_words_to_sample_prompts(
    sample_prompts: list[str],
    trigger_words: list[str],
) -> list[str]:
    if not trigger_words:
        return sample_prompts
    return [apply_trigger_words_to_prompt(prompt, trigger_words) for prompt in sample_prompts]
