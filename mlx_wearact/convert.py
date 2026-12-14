"""Convert WearAct-480p + Wan2.2-TI2V-5B PyTorch checkpoints into a pure MLX model directory.

Note: PyTorch is ONLY needed during this one-time conversion step.
At inference time, `mlx_wearact` runs 100% on pure MLX without PyTorch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from .config import DITConfig, T5Config, VAEConfig, WearActConfig
from .model import CausalWan22Model
from .t5 import UMT5Encoder
from .vae import WanVAE22


def _pt_to_mx(tensor, target_dtype: mx.Dtype | None = None) -> mx.array:
    """Bit-exact PyTorch tensor -> MLX array conversion (including bfloat16 without fp32 upcast)."""
    import torch

    t = tensor.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        arr = mx.array(t.view(torch.uint16).numpy()).view(mx.bfloat16)
    elif t.dtype == torch.float16:
        arr = mx.array(t.numpy(), dtype=mx.float16)
    elif t.dtype == torch.float32:
        arr = mx.array(t.numpy(), dtype=mx.float32)
    else:
        arr = mx.array(t.float().numpy(), dtype=mx.float32)
    if target_dtype is not None and arr.dtype != target_dtype:
        arr = arr.astype(target_dtype)
    return arr


def _strip_dit_prefix(key: str) -> str:
    for prefix in (
        "module.",
        "model._fsdp_wrapped_module.",
        "_fsdp_wrapped_module.",
        "model_state_dict.",
        "generator_ema.",
        "generator.",
        "ema.",
        "model.",
    ):
        if key.startswith(prefix):
            key = key[len(prefix) :]
    return key


def convert_dit(ckpt_path: Path, out_file: Path, dit_cfg: DITConfig, target_dtype: mx.Dtype) -> None:
    """Convert WearAct-480p CausalWan22Model checkpoint -> dit.safetensors."""
    import torch
    from safetensors import safe_open

    path = ckpt_path
    if path.is_dir():
        for name in ("model.safetensors", "diffusion_pytorch_model.safetensors", "model.pt"):
            if (path / name).is_file():
                path = path / name
                break

    print(f"[DiT] Loading {path} ...")
    raw: dict[str, Any] = {}
    if path.suffix == ".safetensors":
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                raw[k] = f.get_tensor(k)
    else:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        for ck in ("state_dict", "model", "ema", "generator_ema", "generator"):
            if isinstance(saved.get(ck), dict):
                saved = saved[ck]
                break
        raw = {k: v for k, v in saved.items() if isinstance(v, torch.Tensor)}

    mlx_weights: dict[str, mx.array] = {}
    for k_raw, v in raw.items():
        k = _strip_dit_prefix(k_raw)
        if k.startswith("text_embedding.0."):
            k = k.replace("text_embedding.0.", "text_fc1.", 1)
        elif k.startswith("text_embedding.2."):
            k = k.replace("text_embedding.2.", "text_fc2.", 1)
        elif k.startswith("time_embedding.0."):
            k = k.replace("time_embedding.0.", "time_fc1.", 1)
        elif k.startswith("time_embedding.2."):
            k = k.replace("time_embedding.2.", "time_fc2.", 1)
        elif k.startswith("time_projection.1."):
            k = k.replace("time_projection.1.", "time_proj.", 1)
        else:
            k = re.sub(r"^(blocks\.\d+)\.ffn\.0\.", r"\1.ffn_fc1.", k)
            k = re.sub(r"^(blocks\.\d+)\.ffn\.2\.", r"\1.ffn_fc2.", k)

        arr = _pt_to_mx(v, target_dtype=target_dtype)
        if k == "patch_embedding.weight":
            # PyTorch Conv3d (O, I, kT, kH, kW) -> MLX Conv3d (O, kT, kH, kW, I)
            arr = mx.transpose(arr, (0, 2, 3, 4, 1))
        mlx_weights[k] = arr

    # Verify strict key + shape match against CausalWan22Model
    model = CausalWan22Model(dit_cfg)
    expected = dict(tree_flatten(model.parameters()))
    missing = set(expected.keys()) - set(mlx_weights.keys())
    extra = set(mlx_weights.keys()) - set(expected.keys())
    if missing or extra:
        raise ValueError(f"[DiT] Key mismatch! missing={sorted(missing)[:10]}, extra={sorted(extra)[:10]}")
    for k, exp_v in expected.items():
        if mlx_weights[k].shape != exp_v.shape:
            raise ValueError(f"[DiT] Shape mismatch for {k}: got {mlx_weights[k].shape}, expected {exp_v.shape}")

    print(f"[DiT] Saving {len(mlx_weights)} tensors -> {out_file} ...")
    mx.save_safetensors(str(out_file), mlx_weights)
    print(f"[DiT] Done ({out_file.stat().st_size / (1024**3):.2f} GB)")


def _map_vae_key(k: str) -> tuple[str, str]:
    """Map PyTorch Wan2.2 VAE key -> (mlx_key, kind)."""
    if k in ("conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias"):
        base, leaf = k.split(".")
        return f"{base}.conv.{leaf}", ("conv3d" if leaf == "weight" else "other")
    if k in ("encoder.conv1.weight", "encoder.conv1.bias", "decoder.conv1.weight", "decoder.conv1.bias"):
        parts = k.split(".")
        return f"{parts[0]}.{parts[1]}.conv.{parts[2]}", ("conv3d" if parts[2] == "weight" else "other")

    # Head
    if k.endswith(".head.0.gamma"):
        return k.replace(".head.0.gamma", ".head_norm.gamma"), "norm_gamma"
    if ".head.2." in k:
        new_k = k.replace(".head.2.", ".head_conv.conv.")
        return new_k, ("conv3d" if k.endswith(".weight") else "other")

    # ResidualBlock inside downsamples/upsamples/middle
    if ".residual.0.gamma" in k:
        return k.replace(".residual.0.gamma", ".norm1.gamma"), "norm_gamma"
    if ".residual.2." in k:
        return k.replace(".residual.2.", ".conv1.conv."), ("conv3d" if k.endswith(".weight") else "other")
    if ".residual.3.gamma" in k:
        return k.replace(".residual.3.gamma", ".norm2.gamma"), "norm_gamma"
    if ".residual.6." in k:
        return k.replace(".residual.6.", ".conv2.conv."), ("conv3d" if k.endswith(".weight") else "other")
    if ".shortcut." in k:
        return k.replace(".shortcut.", ".shortcut.conv."), ("conv3d" if k.endswith(".weight") else "other")

    # Resample
    if ".resample.1." in k:
        return k.replace(".resample.1.", ".conv."), ("conv2d" if k.endswith(".weight") else "other")
    if ".time_conv." in k:
        return k.replace(".time_conv.", ".time_conv.conv."), ("conv3d" if k.endswith(".weight") else "other")

    # AttentionBlock
    if ".middle.1.norm.gamma" in k:
        return k, "norm_gamma"
    if ".middle.1.to_qkv.weight" in k or ".middle.1.proj.weight" in k:
        return k, "conv2d"
    if ".middle.1.to_qkv.bias" in k or ".middle.1.proj.bias" in k:
        return k, "other"

    raise ValueError(f"Unmapped VAE key: {k}")


def convert_vae(vae_path: Path, out_file: Path, vae_cfg: VAEConfig, target_dtype: mx.Dtype) -> None:
    """Convert Wan2.2_VAE.pth -> vae.safetensors (channels-last MLX layout)."""
    import torch

    print(f"[VAE] Loading {vae_path} ...")
    raw = torch.load(vae_path, map_location="cpu", weights_only=False)
    mlx_weights: dict[str, mx.array] = {}
    for k_raw, v in raw.items():
        k, kind = _map_vae_key(k_raw)
        arr = _pt_to_mx(v, target_dtype=target_dtype)
        if kind == "conv3d":
            # (O, I, kT, kH, kW) -> (O, kT, kH, kW, I)
            arr = mx.transpose(arr, (0, 2, 3, 4, 1))
        elif kind == "conv2d":
            # (O, I, kH, kW) -> (O, kH, kW, I)
            arr = mx.transpose(arr, (0, 2, 3, 1))
        elif kind == "norm_gamma":
            arr = arr.reshape(-1)
        mlx_weights[k] = arr

    model = WanVAE22(vae_cfg)
    expected = dict(tree_flatten(model.parameters()))
    missing = set(expected.keys()) - set(mlx_weights.keys())
    extra = set(mlx_weights.keys()) - set(expected.keys())
    if missing or extra:
        raise ValueError(f"[VAE] Key mismatch! missing={sorted(missing)[:10]}, extra={sorted(extra)[:10]}")
    for k, exp_v in expected.items():
        if mlx_weights[k].shape != exp_v.shape:
            raise ValueError(f"[VAE] Shape mismatch for {k}: got {mlx_weights[k].shape}, expected {exp_v.shape}")

    print(f"[VAE] Saving {len(mlx_weights)} tensors -> {out_file} ...")
    mx.save_safetensors(str(out_file), mlx_weights)
    print(f"[VAE] Done ({out_file.stat().st_size / (1024**3):.2f} GB)")


def convert_t5(t5_path: Path, out_file: Path, t5_cfg: T5Config, target_dtype: mx.Dtype) -> None:
    """Convert models_t5_umt5-xxl-enc-bf16.pth -> t5.safetensors."""
    import torch

    print(f"[T5] Loading {t5_path} ...")
    raw = torch.load(t5_path, map_location="cpu", weights_only=False)
    mlx_weights: dict[str, mx.array] = {}
    for k_raw, v in raw.items():
        k = re.sub(r"^(blocks\.\d+)\.ffn\.gate\.0\.", r"\1.ffn.gate_proj.", k_raw)
        mlx_weights[k] = _pt_to_mx(v, target_dtype=target_dtype)

    model = UMT5Encoder(t5_cfg)
    expected = dict(tree_flatten(model.parameters()))
    missing = set(expected.keys()) - set(mlx_weights.keys())
    extra = set(mlx_weights.keys()) - set(expected.keys())
    if missing or extra:
        raise ValueError(f"[T5] Key mismatch! missing={sorted(missing)[:10]}, extra={sorted(extra)[:10]}")
    for k, exp_v in expected.items():
        if mlx_weights[k].shape != exp_v.shape:
            raise ValueError(f"[T5] Shape mismatch for {k}: got {mlx_weights[k].shape}, expected {exp_v.shape}")

    print(f"[T5] Saving {len(mlx_weights)} tensors -> {out_file} ...")
    mx.save_safetensors(str(out_file), mlx_weights)
    print(f"[T5] Done ({out_file.stat().st_size / (1024**3):.2f} GB)")


def convert_all(
    base_dir: Path,
    checkpoint_dir: Path,
    output_dir: Path,
    dtype: str = "bfloat16",
    only: set[str] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    target_dtype = mx.bfloat16 if dtype in ("bfloat16", "bf16") else (
        mx.float16 if dtype in ("float16", "fp16") else mx.float32
    )

    # Read base config.json if present to populate DiTConfig
    base_cfg_path = base_dir / "config.json"
    dit_cfg = DITConfig()
    if base_cfg_path.is_file():
        raw_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))
        for field_name in ("dim", "eps", "ffn_dim", "freq_dim", "in_dim", "model_type", "num_heads", "num_layers", "out_dim", "text_len"):
            if field_name in raw_cfg:
                setattr(dit_cfg, field_name, raw_cfg[field_name])

    config = WearActConfig(dit=dit_cfg, vae=VAEConfig(), t5=T5Config(), dtype=dtype)
    config.save(output_dir / "config.json")

    if only is None or "dit" in only:
        convert_dit(checkpoint_dir, output_dir / "dit.safetensors", config.dit, target_dtype)
    if only is None or "vae" in only:
        convert_vae(base_dir / "Wan2.2_VAE.pth", output_dir / "vae.safetensors", config.vae, target_dtype)
    if only is None or "t5" in only:
        convert_t5(base_dir / "models_t5_umt5-xxl-enc-bf16.pth", output_dir / "t5.safetensors", config.t5, target_dtype)
    if only is None or "tokenizer" in only:
        src_tok = base_dir / "google" / "umt5-xxl"
        dst_tok = output_dir / "tokenizer"
        if dst_tok.exists():
            shutil.rmtree(dst_tok)
        shutil.copytree(src_tok, dst_tok)
        print(f"[Tokenizer] Copied {src_tok} -> {dst_tok}")

    print(f"\nPure MLX WearAct model ready at: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert WearAct-480p + Wan2.2-TI2V-5B to pure MLX safetensors.")
    parser.add_argument("--base-dir", type=Path, required=True, help="Path to Wan2.2-TI2V-5B directory")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to WearAct-480p directory or model.safetensors")
    parser.add_argument("--output", type=Path, required=True, help="Output pure MLX model directory")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--only", nargs="+", choices=["dit", "vae", "t5", "tokenizer"], default=None)
    args = parser.parse_args()
    convert_all(
        base_dir=args.base_dir.expanduser().resolve(),
        checkpoint_dir=args.checkpoint.expanduser().resolve(),
        output_dir=args.output.expanduser().resolve(),
        dtype=args.dtype,
        only=set(args.only) if args.only else None,
    )


if __name__ == "__main__":
    main()
