"""Real-weight numerical parity tests comparing converted pure MLX weights vs upstream PyTorch."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import mlx.core as mx
import numpy as np
from PIL import Image
import torch

UPSTREAM_WAN = Path("/Users/vanch/mlx-wearact/upstream/WearAct/demo/third_party/wan_src")
if str(UPSTREAM_WAN) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_WAN))

from mlx_wearact.config import WearActConfig
from mlx_wearact.model import CausalWan22Model
from mlx_wearact.t5 import UMT5Encoder, WanTextEncoderMLX
from mlx_wearact.vae import WanVAE22


def _report(name: str, pt: torch.Tensor, ml: mx.array):
    a = pt.detach().float().cpu().numpy()
    b = np.array(ml.astype(mx.float32))
    assert a.shape == b.shape, f"[{name}] shape mismatch: pt={a.shape} vs mlx={b.shape}"
    max_abs = float(np.max(np.abs(a - b)))
    mean_abs = float(np.mean(np.abs(a - b)))
    cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(f"  [{name}] shape={a.shape} max_abs={max_abs:.4e} mean_abs={mean_abs:.4e} cos={cos:.6f}")
    return cos


def verify_vae(base_dir: Path, mlx_dir: Path):
    print("\n=== Real-Weight Parity: Wan2.2 VAE (48ch, bf16) ===")
    from utils.wan_wrapper import WanVAEWrapper

    cfg = WearActConfig.load(mlx_dir / "config.json")
    mx_vae = WanVAE22(cfg.vae)
    w = mx.load(str(mlx_dir / "vae.safetensors"))
    mx_vae.load_weights(list(w.items()), strict=True)
    mx.eval(mx_vae.parameters())

    pt_vae = WanVAEWrapper(str(base_dir)).to(dtype=torch.float32).eval()

    # 9 frames @ 64x64 -> tests all spatial downsamples + 2 streaming chunks quickly on CPU
    rng = np.random.default_rng(42)
    vid_np = rng.uniform(-1.0, 1.0, size=(1, 9, 64, 64, 3)).astype(np.float32)

    vid_pt = torch.from_numpy(vid_np).permute(0, 4, 1, 2, 3).to(torch.float32)  # NCTHW
    pt_vae.clear_cache()
    with torch.no_grad():
        z0_pt = pt_vae.encode_to_latent(vid_pt[:, :, :5], use_cache=True, first_chunk=True)
        z1_pt = pt_vae.encode_to_latent(vid_pt[:, :, 5:9], use_cache=True, first_chunk=False)
        d0_pt = pt_vae.decode_to_pixel(z0_pt, first_chunk=True)
        d1_pt = pt_vae.decode_to_pixel(z1_pt, first_chunk=False)

    vid_mx = mx.array(vid_np, dtype=mx.bfloat16)
    mx_vae.clear_cache()
    t0 = time.perf_counter()
    z0_mx = mx_vae.cached_encode(vid_mx[:, :5], first_chunk=True).astype(mx.bfloat16)
    z1_mx = mx_vae.cached_encode(vid_mx[:, 5:9], first_chunk=False).astype(mx.bfloat16)
    d0_mx = mx_vae.cached_decode(z0_mx, first_chunk=True)
    d1_mx = mx_vae.cached_decode(z1_mx, first_chunk=False)
    mx.eval(z0_mx, z1_mx, d0_mx, d1_mx)
    print(f"  MLX VAE encode+decode 9 frames (64x64): {(time.perf_counter() - t0)*1000:.1f} ms")

    c1 = _report("VAE enc chunk0", z0_pt.permute(0, 1, 3, 4, 2), z0_mx)
    c2 = _report("VAE enc chunk1", z1_pt.permute(0, 1, 3, 4, 2), z1_mx)
    c3 = _report("VAE dec chunk0", d0_pt.permute(0, 1, 3, 4, 2), d0_mx)
    c4 = _report("VAE dec chunk1", d1_pt.permute(0, 1, 3, 4, 2), d1_mx)
    assert min(c1, c2) > 0.999 and min(c3, c4) > 0.995, f"VAE parity too low: {c1, c2, c3, c4}"


def verify_t5(base_dir: Path, mlx_dir: Path):
    print("\n=== Real-Weight Parity: UMT5-XXL (bf16) ===")
    from wan.modules.t5 import umt5_xxl
    from wan.modules.tokenizers import HuggingfaceTokenizer

    cfg = WearActConfig.load(mlx_dir / "config.json")
    mx_t5 = UMT5Encoder(cfg.t5)
    w = mx.load(str(mlx_dir / "t5.safetensors"))
    mx_t5.load_weights(list(w.items()), strict=True)
    mx.eval(mx_t5.parameters())
    enc_mx = WanTextEncoderMLX(mx_t5, mlx_dir / "tokenizer", seq_len=cfg.t5.seq_len)

    prompt = "Replace the person's top with the pink-and-white tweed collarless jacket in [image1]."
    t0 = time.perf_counter()
    out_mx = enc_mx.encode(prompt)
    print(f"  MLX UMT5-XXL encode: {(time.perf_counter() - t0)*1000:.1f} ms")

    pt_t5 = umt5_xxl(dtype=torch.bfloat16, device=torch.device("cpu")).eval()
    pt_t5.load_state_dict(torch.load(base_dir / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu", weights_only=False))
    tok = HuggingfaceTokenizer(str(base_dir / "google/umt5-xxl"), seq_len=512)
    ids, mask = tok([prompt])
    seq_lens = mask.gt(0).sum(dim=1).long()
    with torch.no_grad():
        out_pt = pt_t5(ids, mask)
        for u, v in zip(out_pt, seq_lens):
            u[v:] = 0.0

    cos = _report("UMT5-XXL prompt_embeds", out_pt, out_mx)
    assert cos > 0.985, f"T5 parity below 0.985: {cos}"


def verify_dit(base_dir: Path, ckpt_dir: Path, mlx_dir: Path):
    print("\n=== Real-Weight Parity: WearAct-480p CausalWan22Model (bf16) ===")
    import wan.wan22.modules.causal_model as cm_mod
    from safetensors import safe_open
    from utils.wan_wrapper import WanDiffusionWrapper, apply_inference_window_flags
    from types import SimpleNamespace

    def _sdpa_cpu(q, k, v, **kwargs):
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return out.transpose(1, 2).contiguous()

    cm_mod.flash_attention = _sdpa_cpu

    cfg = WearActConfig.load(mlx_dir / "config.json")
    mx_dit = CausalWan22Model(cfg.dit)
    w = mx.load(str(mlx_dir / "dit.safetensors"))
    mx_dit.load_weights(list(w.items()), strict=True)
    mx.eval(mx_dit.parameters())
    mx_dit.set_rope_time_offset(1)

    pt_wrap = WanDiffusionWrapper(
        model_name=str(base_dir),
        timestep_shift=5.0,
        local_attn_size=4,
        sink_size=0,
        tokencat_y_timestep_zero=True,
        load_weights=False,
    )
    pt_dit = pt_wrap.model
    pt_dit.num_frame_per_block = 2
    apply_inference_window_flags(
        pt_dit,
        SimpleNamespace(dynamic_ref_sink=True, rope_mode="window_chunk_sink"),
        local_attn_size=4,
        num_frame_per_block=2,
    )
    pt_dit.set_rope_time_offset(1)

    raw = {}
    ckpt_file = ckpt_dir / "model.safetensors" if ckpt_dir.is_dir() else ckpt_dir
    with safe_open(str(ckpt_file), framework="pt", device="cpu") as f:
        for k in f.keys():
            nk = k
            if nk.startswith("model."):
                nk = nk[6:]
            raw[nk] = f.get_tensor(k)
    pt_dit.load_state_dict(raw, strict=True)
    pt_dit.to(dtype=torch.bfloat16).eval()

    # Small spatial grid (8x8 latent -> 4x4 patches -> 16 tokens/frame) for fast CPU PyTorch check
    tokens = 16
    block = 2
    num_ref = 1
    phys_tokens = (8 + 2 + 4 + 2) * tokens

    pt_kv = [
        {
            "k": torch.zeros(1, phys_tokens, 24, 128, dtype=torch.bfloat16),
            "v": torch.zeros(1, phys_tokens, 24, 128, dtype=torch.bfloat16),
            "global_end_index": torch.zeros(1, dtype=torch.long),
            "local_end_index": torch.zeros(1, dtype=torch.long),
        }
        for _ in range(30)
    ]
    pt_cross = [{"k": torch.zeros(1, 512, 24, 128, dtype=torch.bfloat16), "v": torch.zeros(1, 512, 24, 128, dtype=torch.bfloat16), "is_init": False} for _ in range(30)]

    mx_kv = [{"k": None, "v": None, "global_end_index": 0, "local_end_index": 0, "physical_cache_size": phys_tokens} for _ in range(30)]
    mx_cross = [{"k": None, "v": None, "is_init": False} for _ in range(30)]

    torch.manual_seed(7)
    prompt_pt = torch.randn(1, 512, 4096, dtype=torch.bfloat16)
    ref_pt = torch.randn(1, 48, 1, 8, 8, dtype=torch.bfloat16)
    x_pt = torch.randn(1, 48, 2, 8, 8, dtype=torch.bfloat16)
    y_pt = torch.randn(1, 48, 2, 8, 8, dtype=torch.bfloat16)

    prompt_mx = mx.array(prompt_pt.float().numpy(), dtype=mx.bfloat16)
    ctx_mx = mx_dit.encode_text_context(prompt_mx)
    ref_mx = mx.array(ref_pt.permute(0, 2, 3, 4, 1).float().numpy(), dtype=mx.bfloat16)
    x_mx = mx.array(x_pt.permute(0, 2, 3, 4, 1).float().numpy(), dtype=mx.bfloat16)
    y_mx = mx.array(y_pt.permute(0, 2, 3, 4, 1).float().numpy(), dtype=mx.bfloat16)

    with torch.no_grad():
        out_ref_pt = pt_dit(
            ref_pt, t=torch.zeros(1, tokens, dtype=torch.long), context=prompt_pt, seq_len=4 * tokens,
            y=None, kv_cache=pt_kv, crossattn_cache=pt_cross,
            current_start=0, cache_start=0, num_ref_frames=1, tokencat_phase="commit", num_frame_per_block=2,
        )
        out_den_pt = pt_dit(
            x_pt, t=torch.full((1, 2 * tokens), 1000, dtype=torch.long), context=prompt_pt, seq_len=4 * tokens,
            y=y_pt, kv_cache=pt_kv, crossattn_cache=pt_cross,
            current_start=tokens, cache_start=tokens, num_ref_frames=1, tokencat_phase="denoise", num_frame_per_block=2,
        )

    t0 = time.perf_counter()
    out_ref_mx = mx_dit(
        ref_mx, timestep=0.0, context_proj=ctx_mx, kv_cache=mx_kv, crossattn_cache=mx_cross,
        current_start=0, num_ref_frames=1, tokencat_phase="commit", y=None, num_frame_per_block=2,
    )
    out_den_mx = mx_dit(
        x_mx, timestep=1000.0, context_proj=ctx_mx, kv_cache=mx_kv, crossattn_cache=mx_cross,
        current_start=tokens, num_ref_frames=1, tokencat_phase="denoise", y=y_mx, num_frame_per_block=2,
    )
    mx.eval(out_ref_mx, out_den_mx)
    print(f"  MLX DiT ref_commit + denoise: {(time.perf_counter() - t0)*1000:.1f} ms")

    c1 = _report("DiT ref commit", out_ref_pt.permute(0, 2, 3, 4, 1), out_ref_mx)
    c2 = _report("DiT chunk0 denoise", out_den_pt.permute(0, 2, 3, 4, 1), out_den_mx)
    assert min(c1, c2) > 0.995, f"DiT parity below 0.995: {c1, c2}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=Path("/Users/vanch/mlx-wearact/weights/Wan2.2-TI2V-5B"))
    parser.add_argument("--checkpoint", type=Path, default=Path("/Users/vanch/mlx-wearact/weights/WearAct-480p"))
    parser.add_argument("--mlx-dir", type=Path, default=Path("/Users/vanch/mlx-wearact/models/wearact-480p-mlx"))
    parser.add_argument("--only", nargs="+", choices=["vae", "t5", "dit"], default=None)
    args = parser.parse_args()
    only = set(args.only) if args.only else {"vae", "t5", "dit"}
    if "vae" in only:
        verify_vae(args.base_dir, args.mlx_dir)
    if "t5" in only:
        verify_t5(args.base_dir, args.mlx_dir)
    if "dit" in only:
        verify_dit(args.base_dir, args.checkpoint, args.mlx_dir)
    print("\nREAL-WEIGHT PARITY VERIFICATION PASSED!")


if __name__ == "__main__":
    main()
