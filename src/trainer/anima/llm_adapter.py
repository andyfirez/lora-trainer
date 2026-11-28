"""Anima's LLM adapter: turns Qwen3 hidden states into the DiT's text conditioning.

A small transformer whose queries are embedded T5 token ids (no T5 encoder is involved)
and whose cross-attention context is the Qwen3 output. Its weights ship inside the DiT
checkpoint under ``llm_adapter.``; module names here mirror those keys. Written from the
published architecture, for a single unpadded sequence (no attention masks).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

T5_VOCAB_SIZE = 32128
_ROPE_THETA = 10000.0
_NORM_EPS = 1e-6


def _rope(length: int, dim: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Cos/sin tables ``[length, dim]`` (computed in float32)."""
    inv_freq = 1.0 / (_ROPE_THETA ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    angles = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv_freq)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def _apply_rope(x: Tensor, table: tuple[Tensor, Tensor]) -> Tensor:
    cos, sin = (t.to(x.dtype) for t in table)
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


class _Attention(nn.Module):
    def __init__(self, dim: int, context_dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=_NORM_EPS)
        self.k_proj = nn.Linear(context_dim, dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=_NORM_EPS)
        self.v_proj = nn.Linear(context_dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def _split(self, x: Tensor) -> Tensor:
        return x.view(*x.shape[:-1], self.heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        query_rope: tuple[Tensor, Tensor],
        key_rope: tuple[Tensor, Tensor],
    ) -> Tensor:
        q = self.q_norm(self._split(self.q_proj(x)).contiguous())
        k = self.k_norm(self._split(self.k_proj(context)).contiguous())
        v = self._split(self.v_proj(context))
        out = F.scaled_dot_product_attention(_apply_rope(q, query_rope), _apply_rope(k, key_rope), v)
        return self.o_proj(out.transpose(1, 2).flatten(2))


class _Block(nn.Module):
    def __init__(self, source_dim: int, dim: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.norm_self_attn = nn.RMSNorm(dim, eps=_NORM_EPS)
        self.self_attn = _Attention(dim, dim, heads)
        self.norm_cross_attn = nn.RMSNorm(dim, eps=_NORM_EPS)
        self.cross_attn = _Attention(dim, source_dim, heads)
        self.norm_mlp = nn.RMSNorm(dim, eps=_NORM_EPS)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        rope: tuple[Tensor, Tensor],
        context_rope: tuple[Tensor, Tensor],
    ) -> Tensor:
        normed = self.norm_self_attn(x)
        x = x + self.self_attn(normed, normed, rope, rope)
        x = x + self.cross_attn(self.norm_cross_attn(x), context, rope, context_rope)
        return x + self.mlp(self.norm_mlp(x))


class AnimaLLMAdapter(nn.Module):
    def __init__(
        self,
        *,
        dim: int = 1024,
        num_layers: int = 6,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.head_dim = dim // num_heads
        self.embed = nn.Embedding(T5_VOCAB_SIZE, dim)
        self.blocks = nn.ModuleList(_Block(dim, dim, num_heads, mlp_ratio) for _ in range(num_layers))
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.RMSNorm(dim, eps=_NORM_EPS)

    def forward(self, source_hidden_states: Tensor, target_input_ids: Tensor) -> Tensor:
        """``[B, S, D]`` Qwen3 states + ``[B, T]`` T5 ids -> ``[B, T, D]``."""
        context = source_hidden_states
        x = self.embed(target_input_ids).to(context.dtype)
        rope = _rope(x.shape[1], self.head_dim, x.device)
        context_rope = _rope(context.shape[1], self.head_dim, x.device)
        for block in self.blocks:
            x = block(x, context, rope, context_rope)
        return self.norm(self.out_proj(x))
