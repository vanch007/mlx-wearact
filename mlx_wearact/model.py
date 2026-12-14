"""Pure MLX CausalWan22Model (Wan2.2-TI2V-5B TokenCat with window_chunk_sink KV cache)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import DITConfig


@dataclass(frozen=True)
class SeqLayout:
    frame_seqlen: int
    segments: tuple[tuple[str, int], ...]

    @property
    def total_frames(self) -> int:
        return sum(frames for _, frames in self.segments)

    @property
    def total_tokens(self) -> int:
        return self.total_frames * self.frame_seqlen

    def has(self, name: str) -> bool:
        return any(segment_name == name for segment_name, _ in self.segments)

    def frames(self, name: str) -> int:
        for segment_name, frames in self.segments:
            if segment_name == name:
                return frames
        raise KeyError(f"segment {name!r} not found")

    def span(self, name: str) -> tuple[int, int]:
        start = 0
        for segment_name, frames in self.segments:
            end = start + frames * self.frame_seqlen
            if segment_name == name:
                return start, end
            start = end
        raise KeyError(f"segment {name!r} not found")

    def spans(self) -> tuple[tuple[str, int, int], ...]:
        spans = []
        start = 0
        for name, frames in self.segments:
            end = start + frames * self.frame_seqlen
            spans.append((name, start, end))
            start = end
        return tuple(spans)


def sinusoidal_embedding_1d(dim: int, position: float) -> mx.array:
    """Compute Wan2.2 1D sinusoidal embedding in float64 (NumPy) -> mx.float32 [1, dim]."""
    assert dim % 2 == 0
    half = dim // 2
    freqs = np.power(10000.0, -np.arange(half, dtype=np.float64) / half)
    sinusoid = np.float64(position) * freqs
    emb = np.concatenate([np.cos(sinusoid), np.sin(sinusoid)], axis=0).astype(np.float32)
    return mx.array(emb)[None, :]


def build_rope_tables(head_dim: int, rope_time_offset: int, max_seq_len: int = 1024, theta: float = 10000.0):
    """Build 3D RoPE cos/sin tables in float64 -> mx.float32 matching Wan2.2."""
    c = head_dim // 2
    c_t = c - 2 * (c // 3)
    c_h = c // 3
    c_w = c // 3

    def _make(positions: np.ndarray, dim: int):
        inv_freq = 1.0 / np.power(theta, np.arange(0, dim, 2, dtype=np.float64) / dim)
        angles = np.outer(positions, inv_freq)
        return mx.array(np.cos(angles).astype(np.float32)), mx.array(np.sin(angles).astype(np.float32))

    total_len = max_seq_len + rope_time_offset
    pos_t = np.arange(total_len, dtype=np.float64) - float(rope_time_offset)
    pos_hw = np.arange(total_len, dtype=np.float64)

    cos_t, sin_t = _make(pos_t, c_t * 2)
    cos_h, sin_h = _make(pos_hw, c_h * 2)
    cos_w, sin_w = _make(pos_hw, c_w * 2)
    return (cos_t, cos_h, cos_w), (sin_t, sin_h, sin_w)


def _rope_rotate(x_part: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    b, seq_len, n, d = x_part.shape
    c = d // 2
    xf = x_part.astype(mx.float32).reshape(b, seq_len, n, c, 2)
    xr = xf[..., 0]
    xi = xf[..., 1]
    out_r = xr * cos - xi * sin
    out_i = xr * sin + xi * cos
    return mx.stack([out_r, out_i], axis=-1).reshape(b, seq_len, n, d).astype(x_part.dtype)


def _modulate_in(x: mx.array, e0: mx.array, e1: mx.array, eps: float) -> mx.array:
    b, l, c = x.shape
    num_frames = e0.shape[1]
    frame_seqlen = l // num_frames
    h = mx.fast.layer_norm(x, None, None, eps).astype(x.dtype)
    h = h.reshape(b, num_frames, frame_seqlen, c)
    return (h * (1.0 + e1) + e0).reshape(b, l, c)


def _gated_residual(x: mx.array, y: mx.array, gate: mx.array) -> mx.array:
    b, l, c = x.shape
    num_frames = gate.shape[1]
    frame_seqlen = l // num_frames
    return x + (y.reshape(b, num_frames, frame_seqlen, c) * gate).reshape(b, l, c)


def causal_rope_apply(
    x: mx.array,
    grid_size: tuple[int, int, int],
    freqs_cos: tuple[mx.array, mx.array, mx.array],
    freqs_sin: tuple[mx.array, mx.array, mx.array],
    start_frame: int = 0,
) -> mx.array:
    """Apply 3D RoPE in float32 to x of shape [B, L, num_heads, head_dim]."""
    _, l, _, _ = x.shape
    f, h, w = grid_size
    seq_len = f * h * w
    cos_t, cos_h, cos_w = freqs_cos
    sin_t, sin_h, sin_w = freqs_sin
    c_t, c_h, c_w = cos_t.shape[1], cos_h.shape[1], cos_w.shape[1]
    c = c_t + c_h + c_w

    if start_frame + f > cos_t.shape[0]:
        raise ValueError(f"RoPE time table overflow: start_frame={start_frame} + f={f} > {cos_t.shape[0]}")

    ct = mx.broadcast_to(cos_t[start_frame : start_frame + f].reshape(f, 1, 1, c_t), (f, h, w, c_t))
    ch = mx.broadcast_to(cos_h[:h].reshape(1, h, 1, c_h), (f, h, w, c_h))
    cw = mx.broadcast_to(cos_w[:w].reshape(1, 1, w, c_w), (f, h, w, c_w))
    cos = mx.concatenate([ct, ch, cw], axis=-1).reshape(1, seq_len, 1, c)

    st = mx.broadcast_to(sin_t[start_frame : start_frame + f].reshape(f, 1, 1, c_t), (f, h, w, c_t))
    sh = mx.broadcast_to(sin_h[:h].reshape(1, h, 1, c_h), (f, h, w, c_h))
    sw = mx.broadcast_to(sin_w[:w].reshape(1, 1, w, c_w), (f, h, w, c_w))
    sin = mx.concatenate([st, sh, sw], axis=-1).reshape(1, seq_len, 1, c)

    out = _rope_rotate(x[:, :seq_len], cos, sin)
    if seq_len < l:
        out = mx.concatenate([out, x[:, seq_len:]], axis=1)
    return out


class WanRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class WanLayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = False):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = mx.ones((dim,))
            self.bias = mx.zeros((dim,))
        else:
            self.weight = None
            self.bias = None

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.layer_norm(x, self.weight, self.bias, self.eps).astype(x.dtype)


class CausalWanSelfAttention(nn.Module):
    """Causal self-attention with dynamic_ref_sink + window_relative_rope + pin_first_chunk."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        local_attn_size: int = 4,
        sink_size: int = 0,
        qk_norm: bool = True,
        eps: float = 1e-6,
        dynamic_ref_sink: bool = True,
        window_relative_rope: bool = True,
        pin_first_chunk: bool = True,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.dynamic_ref_sink = dynamic_ref_sink
        self.window_relative_rope = window_relative_rope
        self.pin_first_chunk = pin_first_chunk

        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)
        self.o = nn.Linear(dim, dim, bias=True)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else None
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else None

    def _sdpa(self, q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        # Inputs [B, L, N, D] -> transpose to [B, N, L, D]
        q_t = q.transpose(0, 2, 1, 3)
        k_t = k.transpose(0, 2, 1, 3)
        v_t = v.transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q_t, k_t, v_t, scale=self.scale)
        return out.transpose(0, 2, 1, 3)

    def __call__(
        self,
        x: mx.array,
        grid_size: tuple[int, int, int],
        freqs_cos: tuple[mx.array, mx.array, mx.array],
        freqs_sin: tuple[mx.array, mx.array, mx.array],
        kv_cache: dict[str, Any],
        current_start: int = 0,
        num_ref_frames: int = 0,
        num_frame_per_block: int = 2,
        layout: SeqLayout | None = None,
        cache_mode: str = "denoise",
    ) -> mx.array:
        b, s, _ = x.shape
        n, d = self.num_heads, self.head_dim
        _, gh, gw = grid_size

        q = self.q(x)
        k = self.k(x)
        if self.norm_q is not None:
            q = self.norm_q(q)
        if self.norm_k is not None:
            k = self.norm_k(k)
        q = q.reshape(b, s, n, d)
        k = k.reshape(b, s, n, d)
        v = self.v(x).reshape(b, s, n, d)

        if cache_mode == "denoise":
            assert layout is not None and layout.has("noisy")
            frame_seqlen = layout.frame_seqlen
            current_start_frame = current_start // frame_seqlen
            past_first_chunk = current_start >= (num_ref_frames + num_frame_per_block) * frame_seqlen

            if self.dynamic_ref_sink:
                pin_frames = num_frame_per_block if (self.pin_first_chunk and past_first_chunk) else 0
                sink_frames = num_ref_frames + pin_frames
                history_window_tokens = self.local_attn_size * frame_seqlen
            else:
                sink_frames = self.sink_size
                history_window_tokens = (self.local_attn_size - self.sink_size) * frame_seqlen
            sink_tokens = sink_frames * frame_seqlen
            local_end_index = kv_cache["local_end_index"]

            cache_k_buf = kv_cache["k"]
            cache_v_buf = kv_cache["v"]
            if local_end_index == 0 or cache_k_buf is None:
                cached_k = mx.zeros((b, 0, n, d), dtype=v.dtype)
                cached_v = mx.zeros((b, 0, n, d), dtype=v.dtype)
            elif self.local_attn_size == -1:
                cached_k = cache_k_buf[:, :local_end_index]
                cached_v = cache_v_buf[:, :local_end_index]
            else:
                history_start = max(sink_tokens, local_end_index - history_window_tokens)
                if history_start <= sink_tokens:
                    cached_k = cache_k_buf[:, :local_end_index]
                    cached_v = cache_v_buf[:, :local_end_index]
                else:
                    cached_k = mx.concatenate(
                        [cache_k_buf[:, :sink_tokens], cache_k_buf[:, history_start:local_end_index]],
                        axis=1,
                    )
                    cached_v = mx.concatenate(
                        [cache_v_buf[:, :sink_tokens], cache_v_buf[:, history_start:local_end_index]],
                        axis=1,
                    )

            use_relative_rope = self.window_relative_rope and self.local_attn_size != -1
            if use_relative_rope and cached_k.shape[1] > 0:
                cached_parts = []
                if sink_tokens > 0:
                    cached_parts.append(
                        causal_rope_apply(
                            cached_k[:, :sink_tokens],
                            (sink_frames, gh, gw),
                            freqs_cos,
                            freqs_sin,
                            start_frame=0,
                        )
                    )
                history_tokens = cached_k.shape[1] - sink_tokens
                if history_tokens > 0:
                    cached_parts.append(
                        causal_rope_apply(
                            cached_k[:, sink_tokens:],
                            (history_tokens // frame_seqlen, gh, gw),
                            freqs_cos,
                            freqs_sin,
                            start_frame=sink_frames,
                        )
                    )
                cached_k = mx.concatenate(cached_parts, axis=1).astype(v.dtype)

            current_start_position = (
                sink_frames + (cached_k.shape[1] - sink_tokens) // frame_seqlen
                if use_relative_rope
                else current_start_frame
            )
            roped_q_parts = []
            roped_k_parts = []
            for _, start, end in layout.spans():
                seg_f = (end - start) // frame_seqlen
                roped_q_parts.append(
                    causal_rope_apply(
                        q[:, start:end], (seg_f, gh, gw), freqs_cos, freqs_sin, start_frame=current_start_position
                    ).astype(v.dtype)
                )
                roped_k_parts.append(
                    causal_rope_apply(
                        k[:, start:end], (seg_f, gh, gw), freqs_cos, freqs_sin, start_frame=current_start_position
                    ).astype(v.dtype)
                )
            roped_q = mx.concatenate(roped_q_parts, axis=1)
            current_k = mx.concatenate(roped_k_parts, axis=1)
            if cached_k.shape[1] > 0:
                attended_k = mx.concatenate([cached_k, current_k], axis=1)
                attended_v = mx.concatenate([cached_v, v], axis=1)
            else:
                attended_k = current_k
                attended_v = v
            out = self._sdpa(roped_q, attended_k, attended_v)

        elif cache_mode == "commit":
            frame_seqlen = gh * gw
            current_start_frame = current_start // frame_seqlen
            num_new_tokens = q.shape[1]
            current_end = current_start + num_new_tokens

            if self.dynamic_ref_sink:
                past_first_chunk = current_start >= (num_ref_frames + num_frame_per_block) * frame_seqlen
                pin_frames = num_frame_per_block if (self.pin_first_chunk and past_first_chunk) else 0
                sink_frames = num_ref_frames + pin_frames
            else:
                sink_frames = self.sink_size
            sink_tokens = sink_frames * frame_seqlen

            use_relative_rope = self.window_relative_rope and self.local_attn_size != -1
            if use_relative_rope:
                key_to_cache = k
                roped_q = causal_rope_apply(q, grid_size, freqs_cos, freqs_sin, start_frame=0).astype(v.dtype)
                current_k = causal_rope_apply(k, grid_size, freqs_cos, freqs_sin, start_frame=0).astype(v.dtype)
            else:
                roped_q = causal_rope_apply(
                    q, grid_size, freqs_cos, freqs_sin, start_frame=current_start_frame
                ).astype(v.dtype)
                key_to_cache = current_k = causal_rope_apply(
                    k, grid_size, freqs_cos, freqs_sin, start_frame=current_start_frame
                ).astype(v.dtype)

            physical_cache_size = kv_cache["physical_cache_size"]
            global_end_index = kv_cache["global_end_index"]
            cached_end_index = kv_cache["local_end_index"]
            logical_advance = current_end - global_end_index
            if logical_advance not in (0, num_new_tokens):
                raise RuntimeError(
                    f"KV cache logical gap: current_end({current_end}) - global_end_index({global_end_index}) "
                    f"= {logical_advance}, expected 0 or {num_new_tokens}"
                )

            if kv_cache["k"] is None or cached_end_index == 0:
                kv_cache["k"] = key_to_cache
                kv_cache["v"] = v
                local_end_index = num_new_tokens
            elif logical_advance == 0:
                prefix_len = cached_end_index - num_new_tokens
                if prefix_len > 0:
                    kv_cache["k"] = mx.concatenate([kv_cache["k"][:, :prefix_len], key_to_cache], axis=1)
                    kv_cache["v"] = mx.concatenate([kv_cache["v"][:, :prefix_len], v], axis=1)
                else:
                    kv_cache["k"] = key_to_cache
                    kv_cache["v"] = v
                local_end_index = cached_end_index
            elif self.local_attn_size != -1 and (num_new_tokens + cached_end_index > physical_cache_size):
                num_evicted = num_new_tokens + cached_end_index - physical_cache_size
                num_rolled = cached_end_index - num_evicted - sink_tokens
                if num_rolled < 0:
                    raise RuntimeError(
                        f"KV cache sink does not fit: physical({physical_cache_size}) - "
                        f"num_new({num_new_tokens}) - sink({sink_tokens}) = {num_rolled} < 0"
                    )
                k_parts = []
                v_parts = []
                if sink_tokens > 0:
                    k_parts.append(kv_cache["k"][:, :sink_tokens])
                    v_parts.append(kv_cache["v"][:, :sink_tokens])
                if num_rolled > 0:
                    k_parts.append(kv_cache["k"][:, sink_tokens + num_evicted : sink_tokens + num_evicted + num_rolled])
                    v_parts.append(kv_cache["v"][:, sink_tokens + num_evicted : sink_tokens + num_evicted + num_rolled])
                k_parts.append(key_to_cache)
                v_parts.append(v)
                kv_cache["k"] = mx.concatenate(k_parts, axis=1)
                kv_cache["v"] = mx.concatenate(v_parts, axis=1)
                local_end_index = cached_end_index + num_new_tokens - num_evicted
            else:
                kv_cache["k"] = mx.concatenate([kv_cache["k"], key_to_cache], axis=1)
                kv_cache["v"] = mx.concatenate([kv_cache["v"], v], axis=1)
                local_end_index = cached_end_index + num_new_tokens

            kv_cache["global_end_index"] = current_end
            kv_cache["local_end_index"] = local_end_index

            # Committed tokens attend only to themselves
            out = self._sdpa(roped_q, current_k, v)
        else:
            raise ValueError(f"Unknown cache_mode: {cache_mode!r}")

        return self.o(out.reshape(b, s, n * d))


class CausalWanCrossAttention(nn.Module):
    """Cross-attention with prompt KV caching."""

    def __init__(self, dim: int, num_heads: int, qk_norm: bool = True, eps: float = 1e-6):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)
        self.o = nn.Linear(dim, dim, bias=True)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else None
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else None

    def __call__(
        self,
        x: mx.array,
        context: mx.array,
        crossattn_cache: dict[str, Any] | None = None,
    ) -> mx.array:
        b, s, _ = x.shape
        n, d = self.num_heads, self.head_dim

        q = self.q(x)
        if self.norm_q is not None:
            q = self.norm_q(q)
        q = q.reshape(b, s, n, d).transpose(0, 2, 1, 3)

        if crossattn_cache is not None:
            if not crossattn_cache["is_init"]:
                k = self.k(context)
                if self.norm_k is not None:
                    k = self.norm_k(k)
                k = k.reshape(b, -1, n, d).transpose(0, 2, 1, 3)
                v = self.v(context).reshape(b, -1, n, d).transpose(0, 2, 1, 3)
                crossattn_cache["k"] = k
                crossattn_cache["v"] = v
                crossattn_cache["is_init"] = True
            else:
                k = crossattn_cache["k"]
                v = crossattn_cache["v"]
        else:
            k = self.k(context)
            if self.norm_k is not None:
                k = self.norm_k(k)
            k = k.reshape(b, -1, n, d).transpose(0, 2, 1, 3)
            v = self.v(context).reshape(b, -1, n, d).transpose(0, 2, 1, 3)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out.transpose(0, 2, 1, 3).reshape(b, s, n * d)
        return self.o(out)


class CausalWanAttentionBlock(nn.Module):
    def __init__(self, config: DITConfig):
        super().__init__()
        dim = config.dim
        eps = config.eps
        self.norm1 = WanLayerNorm(dim, eps=eps, elementwise_affine=False)
        self.self_attn = CausalWanSelfAttention(
            dim=dim,
            num_heads=config.num_heads,
            local_attn_size=config.local_attn_size,
            sink_size=config.sink_size,
            qk_norm=config.qk_norm,
            eps=eps,
            dynamic_ref_sink=config.dynamic_ref_sink,
            window_relative_rope=config.window_relative_rope,
            pin_first_chunk=config.pin_first_chunk,
        )
        self.norm3 = WanLayerNorm(dim, eps=eps, elementwise_affine=True) if config.cross_attn_norm else None
        self.cross_attn = CausalWanCrossAttention(dim=dim, num_heads=config.num_heads, qk_norm=config.qk_norm, eps=eps)
        self.norm2 = WanLayerNorm(dim, eps=eps, elementwise_affine=False)
        self.ffn_fc1 = nn.Linear(dim, config.ffn_dim, bias=True)
        self.ffn_fc2 = nn.Linear(config.ffn_dim, dim, bias=True)
        self.modulation = mx.zeros((1, 6, dim))

    def __call__(
        self,
        x: mx.array,
        e: mx.array,
        grid_size: tuple[int, int, int],
        freqs_cos: tuple[mx.array, mx.array, mx.array],
        freqs_sin: tuple[mx.array, mx.array, mx.array],
        context: mx.array,
        kv_cache: dict[str, Any],
        crossattn_cache: dict[str, Any] | None,
        current_start: int,
        num_ref_frames: int,
        num_frame_per_block: int,
        layout: SeqLayout | None,
        cache_mode: str,
    ) -> mx.array:
        b, l, c = x.shape
        num_frames = e.shape[1]
        frame_seqlen = l // num_frames

        # e: [B, num_frames, 6, C]
        mod = self.modulation[:, None, :, :] + e
        e0, e1, e2, e3, e4, e5 = mx.split(mod, 6, axis=2)  # each [B, num_frames, 1, C]

        h1 = _modulate_in(x, e0, e1, self.norm1.eps)
        y = self.self_attn(
            h1,
            grid_size=grid_size,
            freqs_cos=freqs_cos,
            freqs_sin=freqs_sin,
            kv_cache=kv_cache,
            current_start=current_start,
            num_ref_frames=num_ref_frames,
            num_frame_per_block=num_frame_per_block,
            layout=layout,
            cache_mode=cache_mode,
        )
        x = _gated_residual(x, y, e2)

        h3 = self.norm3(x) if self.norm3 is not None else x
        x = x + self.cross_attn(h3, context, crossattn_cache=crossattn_cache)

        h2 = _modulate_in(x, e3, e4, self.norm2.eps)
        ffn_out = self.ffn_fc2(nn.gelu_approx(self.ffn_fc1(h2)))
        x = _gated_residual(x, ffn_out, e5)
        return x


class CausalHead(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: tuple[int, int, int], eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.norm = WanLayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim, bias=True)
        self.modulation = mx.zeros((1, 2, dim))

    def __call__(self, x: mx.array, e: mx.array) -> mx.array:
        # x: [B, L, C], e: [B, num_frames, 1, C]
        b, l, c = x.shape
        num_frames = e.shape[1]
        frame_seqlen = l // num_frames
        mod = self.modulation[:, None, :, :] + e  # [B, num_frames, 2, C]
        e0, e1 = mx.split(mod, 2, axis=2)  # each [B, num_frames, 1, C]
        h = self.norm(x).reshape(b, num_frames, frame_seqlen, c)
        h = h * (1.0 + e1) + e0
        return self.head(h).reshape(b, l, -1)


class CausalWan22Model(nn.Module):
    """Pure MLX Causal Wan2.2-5B TokenCat DiT."""

    def __init__(self, config: DITConfig):
        super().__init__()
        self.config = config
        self.patch_size = tuple(config.patch_size)
        self.text_len = config.text_len
        self.in_dim = config.in_dim
        self.out_dim = config.out_dim
        self.dim = config.dim
        self.freq_dim = config.freq_dim
        self.num_heads = config.num_heads
        self.num_layers = config.num_layers
        self.tokencat_y_timestep_zero = config.tokencat_y_timestep_zero

        self.patch_embedding = nn.Conv3d(
            config.in_dim,
            config.dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding=0,
            bias=True,
        )
        self.text_fc1 = nn.Linear(config.text_dim, config.dim, bias=True)
        self.text_fc2 = nn.Linear(config.dim, config.dim, bias=True)
        self.time_fc1 = nn.Linear(config.freq_dim, config.dim, bias=True)
        self.time_fc2 = nn.Linear(config.dim, config.dim, bias=True)
        self.time_proj = nn.Linear(config.dim, config.dim * 6, bias=True)

        self.blocks = [CausalWanAttentionBlock(config) for _ in range(config.num_layers)]
        self.head = CausalHead(config.dim, config.out_dim, self.patch_size, eps=config.eps)

        self.rope_time_offset = 0
        self._rope_cache: dict[int, tuple] = {}
        self.freqs_cos, self.freqs_sin = self._get_rope_tables(0)

    def _get_rope_tables(self, offset: int):
        if offset not in self._rope_cache:
            self._rope_cache[offset] = build_rope_tables(self.dim // self.num_heads, offset)
        return self._rope_cache[offset]

    def set_rope_time_offset(self, offset: int) -> None:
        self.rope_time_offset = int(offset)
        self.freqs_cos, self.freqs_sin = self._get_rope_tables(self.rope_time_offset)

    def encode_text_context(self, prompt_embeds: mx.array) -> mx.array:
        """Project [B, L<=512, 4096] T5 embeddings to [B, 512, dim] once per prompt."""
        b, l, d = prompt_embeds.shape
        if l < self.text_len:
            pad = mx.zeros((b, self.text_len - l, d), dtype=prompt_embeds.dtype)
            prompt_embeds = mx.concatenate([prompt_embeds, pad], axis=1)
        return self.text_fc2(nn.gelu_approx(self.text_fc1(prompt_embeds)))

    def _time_embed_and_mod(self, timestep: float, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        sin_emb = sinusoidal_embedding_1d(self.freq_dim, timestep).astype(dtype)
        emb = self.time_fc2(nn.silu(self.time_fc1(sin_emb)))  # [1, dim]
        mod = self.time_proj(nn.silu(emb)).reshape(1, 1, 6, self.dim)  # [1, 1, 6, dim]
        return emb, mod

    def __call__(
        self,
        x: mx.array,
        timestep: float,
        context_proj: mx.array,
        kv_cache: list[dict[str, Any]],
        crossattn_cache: list[dict[str, Any]],
        current_start: int,
        num_ref_frames: int,
        tokencat_phase: str,
        y: mx.array | None = None,
        num_frame_per_block: int = 2,
    ) -> mx.array:
        """Forward pass in NTHWC latent layout: x [B, F, H, W, 48] -> flow_pred [B, F, H, W, 48]."""
        if tokencat_phase not in ("denoise", "commit"):
            raise ValueError(f"Unknown tokencat_phase: {tokencat_phase!r}")
        if tokencat_phase == "commit" and y is not None:
            raise ValueError("TokenCat commit must not include source tokens")

        b = x.shape[0]
        x_patch = self.patch_embedding(x)  # [B, F, H/2, W/2, dim]
        _, f, hp, wp, c = x_patch.shape
        grid_size = (f, hp, wp)
        frame_seqlen = hp * wp
        x_tokens = x_patch.reshape(b, f * frame_seqlen, c)

        layout: SeqLayout | None = None
        if tokencat_phase == "denoise":
            segments = [("noisy", f)]
            parts = [x_tokens]
            if y is not None:
                y_patch = self.patch_embedding(y)
                assert y_patch.shape[1:4] == (f, hp, wp), "Noisy/source grids must match"
                y_tokens = y_patch.reshape(b, f * frame_seqlen, c)
                segments.append(("source", f))
                parts.append(y_tokens)
            layout = SeqLayout(frame_seqlen=frame_seqlen, segments=tuple(segments))
            hidden_states = mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
        else:
            hidden_states = x_tokens

        dtype = hidden_states.dtype
        emb_x, mod_x = self._time_embed_and_mod(timestep, dtype)
        mod_x_frames = mx.broadcast_to(mod_x, (b, f, 6, self.dim))

        if tokencat_phase == "denoise" and y is not None:
            if self.tokencat_y_timestep_zero:
                _, mod_y = self._time_embed_and_mod(0.0, dtype)
            else:
                mod_y = mod_x
            mod_y_frames = mx.broadcast_to(mod_y, (b, f, 6, self.dim))
            modulation = mx.concatenate([mod_x_frames, mod_y_frames], axis=1)
        else:
            modulation = mod_x_frames

        for i, block in enumerate(self.blocks):
            hidden_states = block(
                hidden_states,
                e=modulation,
                grid_size=grid_size,
                freqs_cos=self.freqs_cos,
                freqs_sin=self.freqs_sin,
                context=context_proj,
                kv_cache=kv_cache[i],
                crossattn_cache=crossattn_cache[i],
                current_start=current_start,
                num_ref_frames=num_ref_frames,
                num_frame_per_block=num_frame_per_block,
                layout=layout,
                cache_mode=tokencat_phase,
            )

        if layout is not None:
            noisy_start, noisy_end = layout.span("noisy")
            hidden_states = hidden_states[:, noisy_start:noisy_end]

        head_emb = mx.broadcast_to(emb_x.reshape(b, 1, 1, self.dim), (b, f, 1, self.dim))
        out = self.head(hidden_states, head_emb)  # [B, f*hp*wp, pt*ph*pw*out_dim]

        pt, ph, pw = self.patch_size
        out = out.reshape(b, f, hp, wp, pt, ph, pw, self.out_dim)
        out = out.transpose(0, 1, 4, 2, 5, 3, 6, 7)
        out = out.reshape(b, f * pt, hp * ph, wp * pw, self.out_dim)
        return out
