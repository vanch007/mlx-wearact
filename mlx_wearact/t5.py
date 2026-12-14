"""Pure MLX UMT5-XXL text encoder and tokenizer wrapper (no PyTorch dependency)."""
from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Sequence

import ftfy
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import regex as re
from transformers import AutoTokenizer

from .config import T5Config


def _clean_text(text: str) -> str:
    text = html.unescape(html.unescape(ftfy.fix_text(text))).strip()
    return re.sub(r"\s+", " ", text).strip()


class T5LayerNorm(nn.Module):
    """RMSNorm matching Wan's T5LayerNorm (float32 variance, cast to weight dtype)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        variance = mx.mean(mx.square(x.astype(mx.float32)), axis=-1, keepdims=True)
        normed = x.astype(mx.float32) * mx.rsqrt(variance + self.eps)
        return self.weight * normed.astype(self.weight.dtype)


class T5RelativeEmbedding(nn.Module):
    """Bidirectional T5 relative position bias."""

    def __init__(self, num_buckets: int, num_heads: int, bidirectional: bool = True, max_dist: int = 128):
        super().__init__()
        self.num_buckets = num_buckets
        self.num_heads = num_heads
        self.bidirectional = bidirectional
        self.max_dist = max_dist
        self.embedding = nn.Embedding(num_buckets, num_heads)

    def _relative_position_bucket(self, rel_pos: np.ndarray) -> np.ndarray:
        if self.bidirectional:
            num_buckets = self.num_buckets // 2
            rel_buckets = (rel_pos > 0).astype(np.int64) * num_buckets
            rel_pos = np.abs(rel_pos)
        else:
            num_buckets = self.num_buckets
            rel_buckets = np.zeros_like(rel_pos, dtype=np.int64)
            rel_pos = -np.minimum(rel_pos, 0)

        max_exact = num_buckets // 2
        is_small = rel_pos < max_exact
        # Avoid log(0) warning by clamping denominator input
        safe_pos = np.maximum(rel_pos, 1).astype(np.float64)
        rel_pos_large = max_exact + (
            np.log(safe_pos / max_exact)
            / math.log(self.max_dist / max_exact)
            * (num_buckets - max_exact)
        ).astype(np.int64)
        rel_pos_large = np.minimum(rel_pos_large, num_buckets - 1)
        rel_buckets += np.where(is_small, rel_pos, rel_pos_large)
        return rel_buckets

    def __call__(self, lq: int, lk: int) -> mx.array:
        rel_pos = np.arange(lk, dtype=np.int64)[None, :] - np.arange(lq, dtype=np.int64)[:, None]
        buckets = mx.array(self._relative_position_bucket(rel_pos), dtype=mx.int32)
        embeds = self.embedding(buckets)  # [Lq, Lk, num_heads]
        return mx.transpose(embeds, (2, 0, 1))[None, :, :, :]  # [1, num_heads, Lq, Lk]


class T5Attention(nn.Module):
    """Unscaled multi-head self-attention with relative position bias."""

    def __init__(self, dim: int, dim_attn: int, num_heads: int):
        super().__init__()
        assert dim_attn % num_heads == 0
        self.dim = dim
        self.dim_attn = dim_attn
        self.num_heads = num_heads
        self.head_dim = dim_attn // num_heads

        self.q = nn.Linear(dim, dim_attn, bias=False)
        self.k = nn.Linear(dim, dim_attn, bias=False)
        self.v = nn.Linear(dim, dim_attn, bias=False)
        self.o = nn.Linear(dim_attn, dim, bias=False)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        pos_bias: mx.array | None = None,
    ) -> mx.array:
        b, l, _ = x.shape
        n, d = self.num_heads, self.head_dim

        q = self.q(x).reshape(b, l, n, d).transpose(0, 2, 1, 3)  # [B, N, L, D]
        k = self.k(x).reshape(b, l, n, d).transpose(0, 2, 1, 3)
        v = self.v(x).reshape(b, l, n, d).transpose(0, 2, 1, 3)

        attn_bias = mx.zeros((b, n, l, l), dtype=x.dtype)
        if pos_bias is not None:
            attn_bias = attn_bias + pos_bias.astype(x.dtype)
        if mask is not None:
            if mask.ndim == 2:
                m = mask.reshape(b, 1, 1, l)
            else:
                m = mask[:, None, :, :]
            neg_inf = mx.array(-1e9, dtype=mx.float32).astype(x.dtype)
            attn_bias = mx.where(m == 0, neg_inf, attn_bias)

        # T5 does NOT scale QK by 1/sqrt(head_dim) -> scale=1.0
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=attn_bias)
        out = out.transpose(0, 2, 1, 3).reshape(b, l, n * d)
        return self.o(out)


class T5FeedForward(nn.Module):
    """GEGLU feed-forward block matching Wan's T5FeedForward."""

    def __init__(self, dim: int, dim_ffn: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, dim_ffn, bias=False)
        self.fc1 = nn.Linear(dim, dim_ffn, bias=False)
        self.fc2 = nn.Linear(dim_ffn, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(self.fc1(x) * nn.gelu_approx(self.gate_proj(x)))


class T5Block(nn.Module):
    """Single UMT5 encoder block."""

    def __init__(
        self,
        dim: int,
        dim_attn: int,
        dim_ffn: int,
        num_heads: int,
        num_buckets: int,
        shared_pos: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.shared_pos = shared_pos
        self.norm1 = T5LayerNorm(dim, eps=eps)
        self.attn = T5Attention(dim, dim_attn, num_heads)
        self.norm2 = T5LayerNorm(dim, eps=eps)
        self.ffn = T5FeedForward(dim, dim_ffn)
        self.pos_embedding = (
            None if shared_pos else T5RelativeEmbedding(num_buckets, num_heads, bidirectional=True)
        )

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        pos_bias: mx.array | None = None,
    ) -> mx.array:
        e = pos_bias if self.shared_pos else self.pos_embedding(x.shape[1], x.shape[1])
        x = x + self.attn(self.norm1(x), mask=mask, pos_bias=e)
        x = x + self.ffn(self.norm2(x))
        return x


class UMT5Encoder(nn.Module):
    """Pure MLX UMT5-XXL text encoder."""

    def __init__(self, config: T5Config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.dim)
        self.pos_embedding = (
            T5RelativeEmbedding(config.num_buckets, config.num_heads, bidirectional=True)
            if config.shared_pos
            else None
        )
        self.blocks = [
            T5Block(
                dim=config.dim,
                dim_attn=config.dim_attn,
                dim_ffn=config.dim_ffn,
                num_heads=config.num_heads,
                num_buckets=config.num_buckets,
                shared_pos=config.shared_pos,
                eps=config.eps,
            )
            for _ in range(config.num_layers)
        ]
        self.norm = T5LayerNorm(config.dim, eps=config.eps)

    def __call__(self, ids: mx.array, mask: mx.array | None = None) -> mx.array:
        x = self.token_embedding(ids)
        e = self.pos_embedding(x.shape[1], x.shape[1]) if self.config.shared_pos else None
        for block in self.blocks:
            x = block(x, mask=mask, pos_bias=e)
        x = self.norm(x)
        return x


class WanTextEncoderMLX:
    """Tokenizer + UMT5-XXL encoder producing zero-padded [B, 512, 4096] prompt embeddings."""

    def __init__(self, encoder: UMT5Encoder, tokenizer_dir: str | Path, seq_len: int = 512):
        self.encoder = encoder
        self.seq_len = seq_len
        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))

    def encode(self, prompts: str | Sequence[str]) -> mx.array:
        if isinstance(prompts, str):
            prompts = [prompts]
        cleaned = [_clean_text(p) for p in prompts]
        tok = self.tokenizer(
            cleaned,
            return_tensors="np",
            padding="max_length",
            truncation=True,
            max_length=self.seq_len,
            add_special_tokens=True,
        )
        ids = mx.array(tok["input_ids"], dtype=mx.int32)
        mask = mx.array(tok["attention_mask"], dtype=mx.int32)
        context = self.encoder(ids, mask=mask)
        # Zero out padding positions to match upstream WanTextEncoder
        valid_mask = (mask > 0)[:, :, None]
        context = mx.where(valid_mask, context, mx.zeros_like(context))
        mx.eval(context)
        return context
