"""Anima text conditioning: Qwen3-0.6B followed by the LLM adapter (matches ComfyUI)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ANIMA_SEQUENCE_LENGTH = 512
_QWEN_EMPTY_TOKEN = 151643


class AnimaTextEncoder(nn.Module):
    """Both frozen text modules behind one ``.to()``; tokenizers are plain attributes."""

    def __init__(self, qwen: nn.Module, adapter: nn.Module, qwen_tokenizer, t5_tokenizer) -> None:
        super().__init__()
        self.qwen = qwen
        self.adapter = adapter
        self.qwen_tokenizer = qwen_tokenizer
        self.t5_tokenizer = t5_tokenizer

    def tokenize(self, caption: str) -> tuple[list[int], list[int]]:
        """Return ``(qwen_ids, t5_ids)``: raw text, no chat template, no padding."""
        qwen_ids = self.qwen_tokenizer(caption, add_special_tokens=False)["input_ids"]
        t5_ids = self.t5_tokenizer(
            caption, add_special_tokens=True, truncation=True, max_length=ANIMA_SEQUENCE_LENGTH
        )["input_ids"]
        return qwen_ids[:ANIMA_SEQUENCE_LENGTH] or [_QWEN_EMPTY_TOKEN], t5_ids

    def forward(self, captions: list[str]) -> Tensor:
        """``[B, 512, 1024]``; positions past the T5 length are zero."""
        device = next(self.qwen.parameters()).device
        outputs: list[Tensor] = []
        for caption in captions:
            qwen_ids, t5_ids = self.tokenize(caption)
            hidden = self.qwen(
                input_ids=torch.tensor([qwen_ids], device=device), use_cache=False
            ).last_hidden_state
            conditioned = self.adapter(hidden, torch.tensor([t5_ids], device=device))
            outputs.append(F.pad(conditioned, (0, 0, 0, ANIMA_SEQUENCE_LENGTH - conditioned.shape[1])))
        return torch.cat(outputs, dim=0)
