"""Configuration dataclasses and 480p resolution buckets for WearAct-MLX."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


# Canonical 480p aspect-ratio buckets (height, width) matching training & WearAct-Bench.
ASPECT_RATIO_BUCKETS_480: dict[str, tuple[int, int]] = {
    "1.733": (832, 480),   # 9:16 portrait
    "1.353": (736, 544),   # 3:4 portrait
    "1.0":   (640, 640),   # 1:1 square
    "0.739": (544, 736),   # 4:3 landscape
    "0.577": (480, 832),   # 16:9 landscape
}


def resolve_480p_bucket(source_height: int, source_width: int) -> tuple[int, int, str]:
    """Select the nearest WearAct-480p resolution bucket (height, width, ratio_key)."""
    if source_height <= 0 or source_width <= 0:
        raise ValueError(f"Invalid video frame geometry: {source_height}x{source_width}")
    ratio = float(source_height) / float(source_width)
    ratio_key = min(ASPECT_RATIO_BUCKETS_480, key=lambda key: abs(float(key) - ratio))
    target_h, target_w = ASPECT_RATIO_BUCKETS_480[ratio_key]
    return int(target_h), int(target_w), ratio_key


@dataclass
class DITConfig:
    model_type: str = "ti2v"
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_len: int = 512
    in_dim: int = 48
    out_dim: int = 48
    dim: int = 3072
    ffn_dim: int = 14336
    freq_dim: int = 256
    text_dim: int = 4096
    num_heads: int = 24
    num_layers: int = 30
    qk_norm: bool = True
    cross_attn_norm: bool = True
    eps: float = 1e-6
    local_attn_size: int = 4
    sink_size: int = 0
    enable_tokencat: bool = True
    tokencat_y_timestep_zero: bool = True
    dynamic_ref_sink: bool = True
    window_relative_rope: bool = True
    pin_first_chunk: bool = True
    num_frame_per_block: int = 2


@dataclass
class VAEConfig:
    dim: int = 160
    dec_dim: int = 256
    z_dim: int = 48
    dim_mult: tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 2
    temperal_downsample: tuple[bool, ...] = (False, True, True)


@dataclass
class T5Config:
    vocab_size: int = 256384
    dim: int = 4096
    dim_attn: int = 4096
    dim_ffn: int = 10240
    num_heads: int = 64
    num_layers: int = 24
    num_buckets: int = 32
    shared_pos: bool = False
    seq_len: int = 512
    eps: float = 1e-6


@dataclass
class WearActConfig:
    dit: DITConfig = field(default_factory=DITConfig)
    vae: VAEConfig = field(default_factory=VAEConfig)
    t5: T5Config = field(default_factory=T5Config)
    max_num_ref: int = 8
    num_frame_per_block: int = 2
    denoising_step_list: tuple[int, ...] = (1000, 500)
    denoising_step_list_first_chunk: tuple[int, ...] = (1000, 750, 500, 250)
    warp_denoising_step: bool = True
    timestep_shift: float = 5.0
    dtype: str = "bfloat16"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WearActConfig":
        dit_data = dict(data.get("dit", {}))
        if "patch_size" in dit_data:
            dit_data["patch_size"] = tuple(dit_data["patch_size"])
        vae_data = dict(data.get("vae", {}))
        if "dim_mult" in vae_data:
            vae_data["dim_mult"] = tuple(vae_data["dim_mult"])
        if "temperal_downsample" in vae_data:
            vae_data["temperal_downsample"] = tuple(vae_data["temperal_downsample"])
        t5_data = dict(data.get("t5", {}))
        return cls(
            dit=DITConfig(**dit_data),
            vae=VAEConfig(**vae_data),
            t5=T5Config(**t5_data),
            max_num_ref=int(data.get("max_num_ref", 8)),
            num_frame_per_block=int(data.get("num_frame_per_block", 2)),
            denoising_step_list=tuple(data.get("denoising_step_list", (1000, 500))),
            denoising_step_list_first_chunk=tuple(
                data.get("denoising_step_list_first_chunk", (1000, 750, 500, 250))
            ),
            warp_denoising_step=bool(data.get("warp_denoising_step", True)),
            timestep_shift=float(data.get("timestep_shift", 5.0)),
            dtype=str(data.get("dtype", "bfloat16")),
        )

    @classmethod
    def load(cls, path: str | Path) -> "WearActConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
