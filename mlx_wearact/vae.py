"""Pure MLX Causal 3D Wan2.2 VAE (48-channel latent, native NTHWC layout)."""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from .config import VAEConfig

CACHE_T = 2

# Canonical Wan2.2-TI2V-5B 48-channel VAE normalization constants
WAN22_VAE_MEAN = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)

WAN22_VAE_STD = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)


def patchify_nthwc(x: mx.array, patch_size: int = 2) -> mx.array:
    """NTHWC equivalent of einops 'b c f (h q) (w r) -> b (c r q) f h w'."""
    if patch_size == 1:
        return x
    b, t, h, w, c = x.shape
    p = patch_size
    x = x.reshape(b, t, h // p, p, w // p, p, c)
    # Channel order in upstream is (c, r, q) where r is width-subpixel (axis 5), q is height-subpixel (axis 3)
    x = x.transpose(0, 1, 2, 4, 6, 5, 3)
    return x.reshape(b, t, h // p, w // p, c * p * p)


def unpatchify_nthwc(x: mx.array, patch_size: int = 2) -> mx.array:
    """NTHWC inverse of patchify_nthwc: 'b (c r q) f h w -> b c f (h q) (w r)'."""
    if patch_size == 1:
        return x
    b, t, h, w, cp2 = x.shape
    p = patch_size
    c = cp2 // (p * p)
    x = x.reshape(b, t, h, w, c, p, p)
    # (b, t, h, q=axis6, w, r=axis5, c=axis4)
    x = x.transpose(0, 1, 2, 6, 3, 5, 4)
    return x.reshape(b, t, h * p, w * p, c)


class CausalConv3d(nn.Module):
    """Causal 3D convolution in MLX NTHWC layout with fast Conv2d / matmul decomposition."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
    ):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding, padding)
        self.kernel_size = kernel_size
        self.stride = stride
        self.pad_t = 2 * padding[0]
        self.pad_h = padding[1]
        self.pad_w = padding[2]
        self.conv = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            bias=True,
        )

    def __call__(self, x: mx.array, cache_x: mx.array | None = None) -> mx.array:
        pad_t = self.pad_t
        if cache_x is not None and pad_t > 0:
            x = mx.concatenate([cache_x, x], axis=1)
            pad_t -= cache_x.shape[1]

        kt, kh, kw = self.kernel_size
        st, sh, sw = self.stride
        w = self.conv.weight  # (O, kT, kH, kW, I)
        bias = self.conv.bias

        # Fast path 1: pointwise 1x1x1 conv -> single matmul
        if kt == 1 and kh == 1 and kw == 1 and st == 1 and sh == 1 and sw == 1 and pad_t <= 0 and self.pad_h == 0 and self.pad_w == 0:
            out = mx.matmul(x, w[:, 0, 0, 0, :].T)
            return out + bias if bias is not None else out

        # Pad temporal dimension only if needed
        if pad_t > 0:
            x = mx.pad(x, [(0, 0), (pad_t, 0), (0, 0), (0, 0), (0, 0)])

        b_sz, t_in, h, w_sz, c_in = x.shape

        # Fast path 2: temporal-only (kT, 1, 1) conv -> temporal matmuls
        if kh == 1 and kw == 1 and sh == 1 and sw == 1 and self.pad_h == 0 and self.pad_w == 0:
            t_out = (t_in - kt) // st + 1
            out = None
            for dt in range(kt):
                sl = x[:, dt : dt + t_out * st : st]
                term = mx.matmul(sl, w[:, dt, 0, 0, :].T)
                out = term if out is None else (out + term)
            return out + bias if bias is not None else out

        # Fast path 3: 3D spatial-temporal conv -> sum of kT fast Metal Conv2d kernels (~3.7x faster)
        if sh == 1 and sw == 1:
            t_out = (t_in - kt) // st + 1
            out = None
            for dt in range(kt):
                sl = x[:, dt : dt + t_out * st : st].reshape(b_sz * t_out, h, w_sz, c_in)
                term = mx.conv2d(sl, w[:, dt], stride=(sh, sw), padding=(self.pad_h, self.pad_w))
                out = term if out is None else (out + term)
            if bias is not None:
                out = out + bias
            return out.reshape(b_sz, t_out, out.shape[1], out.shape[2], out.shape[3])

        # Fallback: generic Conv3d
        if self.pad_h > 0 or self.pad_w > 0:
            x = mx.pad(x, [(0, 0), (0, 0), (self.pad_h, self.pad_h), (self.pad_w, self.pad_w), (0, 0)])
        return self.conv(x)


class RMSNormChannelLast(nn.Module):
    """Fused Metal RMSNorm matching PyTorch F.normalize(x, dim=channel) * sqrt(dim) * gamma."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.gamma = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.gamma, 1e-12)


class Resample(nn.Module):
    """Spatial/temporal upsample or downsample in NTHWC layout."""

    def __init__(self, dim: int, mode: str):
        super().__init__()
        assert mode in ("none", "upsample2d", "upsample3d", "downsample2d", "downsample3d")
        self.dim = dim
        self.mode = mode

        if mode in ("upsample2d", "upsample3d"):
            self.conv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True)
            if mode == "upsample3d":
                self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode in ("downsample2d", "downsample3d"):
            self.conv = nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=0, bias=True)
            if mode == "downsample3d":
                self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))

    def __call__(self, x: mx.array, feat_cache: list | None = None, feat_idx: list[int] | None = None) -> mx.array:
        b, t, h, w, c = x.shape

        if self.mode == "upsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                cache_x = x[:, -CACHE_T:, :, :, :]
                if cache_x.shape[1] < 2 and feat_cache[idx] is not None and feat_cache[idx] != "Rep":
                    cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
                if cache_x.shape[1] < 2 and feat_cache[idx] is not None and feat_cache[idx] == "Rep":
                    cache_x = mx.concatenate([mx.zeros_like(cache_x), cache_x], axis=1)
                if feat_cache[idx] == "Rep":
                    x = self.time_conv(x)
                else:
                    x = self.time_conv(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                # [B, T, H, W, 2*C] -> [B, T*2, H, W, C]
                x = x.reshape(b, t, h, w, 2, c).transpose(0, 1, 4, 2, 3, 5).reshape(b, t * 2, h, w, c)

        t = x.shape[1]
        x2d = x.reshape(b * t, h, w, c)
        if self.mode in ("upsample2d", "upsample3d"):
            # Nearest-neighbor 2x upsample on H and W
            x2d = mx.repeat(mx.repeat(x2d, 2, axis=1), 2, axis=2)
            x2d = self.conv(x2d)
        elif self.mode in ("downsample2d", "downsample3d"):
            # ZeroPad2d((0, 1, 0, 1)) -> pad bottom of H and right of W by 1
            x2d = mx.pad(x2d, [(0, 0), (0, 1), (0, 1), (0, 0)])
            x2d = self.conv(x2d)
        _, h_out, w_out, c_out = x2d.shape
        x = x2d.reshape(b, t, h_out, w_out, c_out)

        if self.mode == "downsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x
                feat_idx[0] += 1
            else:
                cache_x = x[:, -1:, :, :, :]
                x = self.time_conv(mx.concatenate([feat_cache[idx][:, -1:, :, :, :], x], axis=1))
                feat_cache[idx] = cache_x
                feat_idx[0] += 1

        return x


class ResidualBlock(nn.Module):
    """Causal 3D residual block in NTHWC layout."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.norm1 = RMSNormChannelLast(in_dim)
        self.conv1 = CausalConv3d(in_dim, out_dim, 3, padding=1)
        self.norm2 = RMSNormChannelLast(out_dim)
        self.conv2 = CausalConv3d(out_dim, out_dim, 3, padding=1)
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else None

    def _causal_step(self, x: mx.array, conv: CausalConv3d, feat_cache: list | None, feat_idx: list[int] | None) -> mx.array:
        if feat_cache is None:
            return conv(x)
        idx = feat_idx[0]
        cache_x = x[:, -CACHE_T:, :, :, :]
        if cache_x.shape[1] < 2 and feat_cache[idx] is not None:
            cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
        out = conv(x, feat_cache[idx])
        feat_cache[idx] = cache_x
        feat_idx[0] += 1
        return out

    def __call__(self, x: mx.array, feat_cache: list | None = None, feat_idx: list[int] | None = None) -> mx.array:
        h = self.shortcut(x) if self.shortcut is not None else x
        x = nn.silu(self.norm1(x))
        x = self._causal_step(x, self.conv1, feat_cache, feat_idx)
        x = nn.silu(self.norm2(x))
        x = self._causal_step(x, self.conv2, feat_cache, feat_idx)
        return x + h


class AttentionBlock(nn.Module):
    """Single-head spatial self-attention in NTHWC layout."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.scale = 1.0 / math.sqrt(dim)
        self.norm = RMSNormChannelLast(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, stride=1, padding=0, bias=True)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        identity = x
        b, t, h, w, c = x.shape
        x2d = x.reshape(b * t, h, w, c)
        x2d = self.norm(x2d)
        qkv = self.to_qkv(x2d).reshape(b * t, 1, h * w, c * 3)
        q, k, v = mx.split(qkv, 3, axis=-1)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out.reshape(b * t, h, w, c)
        out = self.proj(out).reshape(b, t, h, w, c)
        return out + identity


class AvgDown3D(nn.Module):
    """Parameter-free average-pooling 3D shortcut downsample in NTHWC layout."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        assert (in_channels * self.factor) % out_channels == 0
        self.group_size = (in_channels * self.factor) // out_channels

    def __call__(self, x: mx.array) -> mx.array:
        pad_t = (self.factor_t - x.shape[1] % self.factor_t) % self.factor_t
        if pad_t > 0:
            x = mx.pad(x, [(0, 0), (pad_t, 0), (0, 0), (0, 0), (0, 0)])
        b, t, h, w, c = x.shape
        ft, fs = self.factor_t, self.factor_s
        x = x.reshape(b, t // ft, ft, h // fs, fs, w // fs, fs, c)
        x = x.transpose(0, 1, 3, 5, 7, 2, 4, 6)
        x = x.reshape(b, t // ft, h // fs, w // fs, self.out_channels, self.group_size)
        return mx.mean(x, axis=-1)


class DupUp3D(nn.Module):
    """Parameter-free channel-duplicating 3D shortcut upsample in NTHWC layout."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        assert (out_channels * self.factor) % in_channels == 0
        self.repeats = (out_channels * self.factor) // in_channels

    def __call__(self, x: mx.array, first_chunk: bool = False) -> mx.array:
        b, t, h, w, _ = x.shape
        ft, fs = self.factor_t, self.factor_s
        x = mx.repeat(x, self.repeats, axis=-1)
        x = x.reshape(b, t, h, w, self.out_channels, ft, fs, fs)
        x = x.transpose(0, 1, 5, 2, 6, 3, 7, 4)
        x = x.reshape(b, t * ft, h * fs, w * fs, self.out_channels)
        if first_chunk and ft > 1:
            x = x[:, ft - 1 :, :, :, :]
        return x


class DownResidualBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        mult: int,
        temperal_downsample: bool = False,
        down_flag: bool = False,
    ):
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(mult):
            layers.append(ResidualBlock(cur, out_dim))
            cur = out_dim
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            layers.append(Resample(out_dim, mode=mode))
        self.downsamples = layers

    def __call__(self, x: mx.array, feat_cache: list | None = None, feat_idx: list[int] | None = None) -> mx.array:
        x_in = x
        for module in self.downsamples:
            x = module(x, feat_cache, feat_idx)
        return x + self.avg_shortcut(x_in)


class UpResidualBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        mult: int,
        temperal_upsample: bool = False,
        up_flag: bool = False,
    ):
        super().__init__()
        self.avg_shortcut = (
            DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2 if up_flag else 1,
            )
            if up_flag
            else None
        )
        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(mult):
            layers.append(ResidualBlock(cur, out_dim))
            cur = out_dim
        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            layers.append(Resample(out_dim, mode=mode))
        self.upsamples = layers

    def __call__(
        self,
        x: mx.array,
        feat_cache: list | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> mx.array:
        x_main = x
        for module in self.upsamples:
            x_main = module(x_main, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            return x_main + self.avg_shortcut(x, first_chunk=first_chunk)
        return x_main


def _causal_conv_cached(
    x: mx.array, conv: CausalConv3d, feat_cache: list | None, feat_idx: list[int] | None
) -> mx.array:
    if feat_cache is None:
        return conv(x)
    idx = feat_idx[0]
    cache_x = x[:, -CACHE_T:, :, :, :]
    if cache_x.shape[1] < 2 and feat_cache[idx] is not None:
        cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
    out = conv(x, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return out


class Encoder3d(nn.Module):
    def __init__(
        self,
        dim: int = 160,
        z_dim: int = 96,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temperal_downsample: tuple[bool, ...] = (False, True, True),
    ):
        super().__init__()
        dims = [dim * u for u in (1,) + tuple(dim_mult)]
        self.conv1 = CausalConv3d(12, dims[0], 3, padding=1)
        self.downsamples = [
            DownResidualBlock(
                in_dim=in_d,
                out_dim=out_d,
                mult=num_res_blocks,
                temperal_downsample=temperal_downsample[i] if i < len(temperal_downsample) else False,
                down_flag=(i != len(dim_mult) - 1),
            )
            for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:]))
        ]
        out_dim = dims[-1]
        self.middle = [
            ResidualBlock(out_dim, out_dim),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim),
        ]
        self.head_norm = RMSNormChannelLast(out_dim)
        self.head_conv = CausalConv3d(out_dim, z_dim, 3, padding=1)

    def __call__(self, x: mx.array, feat_cache: list | None = None, feat_idx: list[int] | None = None) -> mx.array:
        x = _causal_conv_cached(x, self.conv1, feat_cache, feat_idx)
        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx)
        for layer in self.middle:
            if isinstance(layer, ResidualBlock):
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)
        x = nn.silu(self.head_norm(x))
        x = _causal_conv_cached(x, self.head_conv, feat_cache, feat_idx)
        return x


class Decoder3d(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        z_dim: int = 48,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temperal_upsample: tuple[bool, ...] = (True, True, False),
    ):
        super().__init__()
        dims = [dim * u for u in (dim_mult[-1],) + tuple(dim_mult[::-1])]
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.middle = [
            ResidualBlock(dims[0], dims[0]),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0]),
        ]
        self.upsamples = [
            UpResidualBlock(
                in_dim=in_d,
                out_dim=out_d,
                mult=num_res_blocks + 1,
                temperal_upsample=temperal_upsample[i] if i < len(temperal_upsample) else False,
                up_flag=(i != len(dim_mult) - 1),
            )
            for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:]))
        ]
        out_dim = dims[-1]
        self.head_norm = RMSNormChannelLast(out_dim)
        self.head_conv = CausalConv3d(out_dim, 12, 3, padding=1)

    def __call__(
        self,
        x: mx.array,
        feat_cache: list | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> mx.array:
        x = _causal_conv_cached(x, self.conv1, feat_cache, feat_idx)
        for layer in self.middle:
            if isinstance(layer, ResidualBlock):
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)
        for layer in self.upsamples:
            x = layer(x, feat_cache, feat_idx, first_chunk=first_chunk)
        x = nn.silu(self.head_norm(x))
        x = _causal_conv_cached(x, self.head_conv, feat_cache, feat_idx)
        return x


def _count_causal_conv3d(module: nn.Module) -> int:
    count = 0
    for _, m in module.named_modules():
        if isinstance(m, CausalConv3d):
            count += 1
    return count


class WanVAE22(nn.Module):
    """Pure MLX Wan2.2 48-channel causal streaming 3D VAE."""

    def __init__(self, config: VAEConfig):
        super().__init__()
        self.config = config
        self.z_dim = config.z_dim
        self.temperal_downsample = tuple(config.temperal_downsample)
        self.temperal_upsample = self.temperal_downsample[::-1]

        self.encoder = Encoder3d(
            dim=config.dim,
            z_dim=config.z_dim * 2,
            dim_mult=config.dim_mult,
            num_res_blocks=config.num_res_blocks,
            temperal_downsample=self.temperal_downsample,
        )
        self.conv1 = CausalConv3d(config.z_dim * 2, config.z_dim * 2, 1)
        self.conv2 = CausalConv3d(config.z_dim, config.z_dim, 1)
        self.decoder = Decoder3d(
            dim=config.dec_dim,
            z_dim=config.z_dim,
            dim_mult=config.dim_mult,
            num_res_blocks=config.num_res_blocks,
            temperal_upsample=self.temperal_upsample,
        )

        if config.z_dim == len(WAN22_VAE_MEAN):
            self._mean = mx.array(WAN22_VAE_MEAN, dtype=mx.float32).reshape(1, 1, 1, 1, config.z_dim)
            self._inv_std = (1.0 / mx.array(WAN22_VAE_STD, dtype=mx.float32)).reshape(1, 1, 1, 1, config.z_dim)
        else:
            self._mean = mx.zeros((1, 1, 1, 1, config.z_dim), dtype=mx.float32)
            self._inv_std = mx.ones((1, 1, 1, 1, config.z_dim), dtype=mx.float32)
        self._enc_feat_map: list = []
        self._dec_feat_map: list = []
        self.clear_cache()

    def clear_cache(self) -> None:
        self._enc_feat_map = [None] * _count_causal_conv3d(self.encoder)
        self._dec_feat_map = [None] * _count_causal_conv3d(self.decoder)

    def encode(self, x: mx.array) -> mx.array:
        """Non-streaming encode of [B, T, H, W, 3] -> [B, T_lat, H/16, W/16, 48]."""
        self.clear_cache()
        out = self.cached_encode(x, first_chunk=True)
        self.clear_cache()
        return out

    def cached_encode(self, x: mx.array, first_chunk: bool = False) -> mx.array:
        """Streaming encode preserving causal encoder feature cache.

        Input:  x [1, T, H, W, 3] in [-1, 1]
        Output: mu [1, T_lat, H/16, W/16, 48] normalized
        """
        x = patchify_nthwc(x, patch_size=2)
        t = x.shape[1]
        if first_chunk:
            iter_ = 1 + (t - 1) // 4
        else:
            assert t % 4 == 0, f"Non-leading chunk must have a multiple of 4 pixel frames, got {t}"
            iter_ = t // 4

        parts: list[mx.array] = []
        for i in range(iter_):
            feat_idx = [0]
            if first_chunk:
                sl = slice(0, 1) if i == 0 else slice(1 + 4 * (i - 1), 1 + 4 * i)
            else:
                sl = slice(4 * i, 4 * (i + 1))
            out_i = self.encoder(x[:, sl, :, :, :], feat_cache=self._enc_feat_map, feat_idx=feat_idx)
            mx.eval(out_i)
            parts.append(out_i)

        out = mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
        moments = self.conv1(out)
        mu, _ = mx.split(moments, 2, axis=-1)
        mean = self._mean.astype(mu.dtype)
        inv_std = self._inv_std.astype(mu.dtype)
        mu = (mu - mean) * inv_std
        return mu

    def cached_decode(self, z: mx.array, first_chunk: bool = False) -> mx.array:
        """Streaming decode preserving causal decoder feature cache.

        Input:  z [1, T_lat, H/16, W/16, 48] normalized
        Output: pixels [1, T_pix, H, W, 3] clamped to [-1, 1] in float32
        """
        mean = self._mean.astype(z.dtype)
        inv_std = self._inv_std.astype(z.dtype)
        z = z / inv_std + mean
        x = self.conv2(z)

        parts: list[mx.array] = []
        for i in range(x.shape[1]):
            feat_idx = [0]
            out_i = self.decoder(
                x[:, i : i + 1, :, :, :],
                feat_cache=self._dec_feat_map,
                feat_idx=feat_idx,
                first_chunk=(first_chunk and i == 0),
            )
            mx.eval(out_i)
            parts.append(out_i)

        out = mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
        out = unpatchify_nthwc(out, patch_size=2).astype(mx.float32)
        return mx.clip(out, -1.0, 1.0)
