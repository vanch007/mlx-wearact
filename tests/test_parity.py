"""Numerical parity tests comparing pure MLX WearAct modules against upstream PyTorch."""
from __future__ import annotations

from pathlib import Path
import sys

import mlx.core as mx
import numpy as np
import torch

# Make upstream wan_src importable for reference comparison
UPSTREAM_WAN = Path("/Users/vanch/mlx-wearact/upstream/WearAct/demo/third_party/wan_src")
if str(UPSTREAM_WAN) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_WAN))

from mlx_wearact.config import DITConfig, T5Config, VAEConfig
from mlx_wearact.convert import _map_vae_key, _pt_to_mx, _strip_dit_prefix
from mlx_wearact.model import CausalWan22Model
from mlx_wearact.scheduler import FlowMatchScheduler as MLXScheduler
from mlx_wearact.t5 import UMT5Encoder
from mlx_wearact.vae import WanVAE22, patchify_nthwc, unpatchify_nthwc


def _assert_close(name: str, pt: torch.Tensor, ml: mx.array, atol: float = 1e-4, rtol: float = 1e-3):
    a = pt.detach().float().cpu().numpy()
    b = np.array(ml.astype(mx.float32))
    assert a.shape == b.shape, f"[{name}] shape mismatch: pt={a.shape} vs mlx={b.shape}"
    max_abs = float(np.max(np.abs(a - b)))
    mean_abs = float(np.mean(np.abs(a - b)))
    cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(f"  [PASS? {name}] max_abs={max_abs:.6e}, mean_abs={mean_abs:.6e}, cos={cos:.7f}")
    assert max_abs <= atol or (np.allclose(a, b, atol=atol, rtol=rtol)), (
        f"[{name}] parity failed: max_abs={max_abs}, mean_abs={mean_abs}, cos={cos}"
    )


def test_scheduler_parity():
    print("=== Test 1: FlowMatchScheduler ===")
    from utils.scheduler import FlowMatchScheduler as PTScheduler

    pt_s = PTScheduler(num_inference_steps=1000, shift=5.0, sigma_min=0.0, extra_one_step=True)
    mx_s = MLXScheduler(num_inference_steps=1000, shift=5.0, sigma_min=0.0, extra_one_step=True)

    np.testing.assert_allclose(pt_s.sigmas.numpy(), mx_s.sigmas_np, atol=1e-6)
    np.testing.assert_allclose(pt_s.timesteps.numpy(), mx_s.timesteps_np, atol=1e-4)

    grid = torch.cat([pt_s.timesteps.cpu(), torch.zeros(1)])
    steps_pt = grid[1000 - torch.tensor([1000, 750, 500, 250])].numpy()
    steps_mx = np.array(mx_s.warp_steps([1000, 750, 500, 250]))
    np.testing.assert_allclose(steps_pt, steps_mx, atol=1e-4)

    x0_pt = torch.randn(2, 48, 8, 8)
    eps_pt = torch.randn(2, 48, 8, 8)
    t_val = float(steps_pt[1])
    noisy_pt = pt_s.add_noise(x0_pt, eps_pt, torch.tensor([t_val, t_val]))
    noisy_mx = mx_s.add_noise(mx.array(x0_pt.numpy()), mx.array(eps_pt.numpy()), t_val)
    _assert_close("scheduler.add_noise", noisy_pt, noisy_mx, atol=1e-5)


def test_patchify_parity():
    print("=== Test 2: VAE patchify / unpatchify ===")
    from wan.wan22.modules.vae2_2 import patchify, unpatchify

    x_pt = torch.randn(1, 3, 5, 16, 16)
    p_pt = patchify(x_pt, patch_size=2)  # NCTHW
    u_pt = unpatchify(p_pt, patch_size=2)

    x_mx = mx.array(x_pt.permute(0, 2, 3, 4, 1).numpy())  # NTHWC
    p_mx = patchify_nthwc(x_mx, patch_size=2)
    u_mx = unpatchify_nthwc(p_mx, patch_size=2)

    _assert_close("patchify", p_pt.permute(0, 2, 3, 4, 1), p_mx, atol=1e-6)
    _assert_close("unpatchify", u_pt.permute(0, 2, 3, 4, 1), u_mx, atol=1e-6)


def test_t5_parity():
    print("=== Test 3: UMT5Encoder ===")
    from wan.modules.t5 import T5Encoder

    torch.manual_seed(0)
    pt_t5 = T5Encoder(
        vocab=128, dim=64, dim_attn=64, dim_ffn=128,
        num_heads=4, num_layers=2, num_buckets=32, shared_pos=False, dropout=0.0,
    ).eval()
    cfg = T5Config(
        vocab_size=128, dim=64, dim_attn=64, dim_ffn=128,
        num_heads=4, num_layers=2, num_buckets=32, shared_pos=False, seq_len=16,
    )
    mx_t5 = UMT5Encoder(cfg)

    import re
    sd = {}
    for k, v in pt_t5.state_dict().items():
        k2 = re.sub(r"^(blocks\.\d+)\.ffn\.gate\.0\.", r"\1.ffn.gate_proj.", k)
        sd[k2] = _pt_to_mx(v, mx.float32)
    mx_t5.load_weights(list(sd.items()), strict=True)
    mx.eval(mx_t5.parameters())

    ids_pt = torch.tensor([[1, 5, 12, 3, 0, 0, 0, 0]], dtype=torch.long)
    mask_pt = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.long)
    with torch.no_grad():
        out_pt = pt_t5(ids_pt, mask_pt)
    out_mx = mx_t5(mx.array(ids_pt.numpy(), dtype=mx.int32), mx.array(mask_pt.numpy(), dtype=mx.int32))
    mx.eval(out_mx)
    _assert_close("UMT5Encoder", out_pt, out_mx, atol=1e-4)


def test_vae_streaming_parity():
    print("=== Test 4: Causal Wan2.2 VAE (multi-chunk cached_encode & cached_decode) ===")
    from wan.wan22.modules.vae2_2 import WanVAE_

    torch.manual_seed(1)
    pt_vae = WanVAE_(
        dim=16, dec_dim=16, z_dim=8, dim_mult=[1, 2, 2, 2],
        num_res_blocks=1, temperal_downsample=[False, True, True], dropout=0.0,
    ).eval()
    cfg = VAEConfig(dim=16, dec_dim=16, z_dim=8, dim_mult=(1, 2, 2, 2), num_res_blocks=1, temperal_downsample=(False, True, True))
    mx_vae = WanVAE22(cfg)

    # Override normalization constants to match z_dim=8
    mean = torch.linspace(-0.2, 0.2, 8)
    inv_std = torch.linspace(0.8, 1.2, 8)
    mx_vae._mean = mx.array(mean.numpy(), dtype=mx.float32).reshape(1, 1, 1, 1, 8)
    mx_vae._inv_std = mx.array(inv_std.numpy(), dtype=mx.float32).reshape(1, 1, 1, 1, 8)

    sd = {}
    for k, v in pt_vae.state_dict().items():
        k2, kind = _map_vae_key(k)
        arr = _pt_to_mx(v, mx.float32)
        if kind == "conv3d":
            arr = mx.transpose(arr, (0, 2, 3, 4, 1))
        elif kind == "conv2d":
            arr = mx.transpose(arr, (0, 2, 3, 1))
        elif kind == "norm_gamma":
            arr = arr.reshape(-1)
        sd[k2] = arr
    mx_vae.load_weights(list(sd.items()), strict=True)
    mx.eval(mx_vae.parameters())

    # 13 pixel frames -> chunk0 (5 frames -> 2 latents), chunk1 (8 frames -> 2 latents)
    vid_pt = torch.randn(1, 3, 13, 32, 32)
    pt_vae.clear_cache()
    mx_vae.clear_cache()
    with torch.no_grad():
        z0_pt = pt_vae.cached_encode(vid_pt[:, :, :5], [mean, inv_std], first_chunk=True)
        z1_pt = pt_vae.cached_encode(vid_pt[:, :, 5:13], [mean, inv_std], first_chunk=False)
        d0_pt = pt_vae.cached_decode(z0_pt, [mean, inv_std], first_chunk=True).clamp(-1, 1)
        d1_pt = pt_vae.cached_decode(z1_pt, [mean, inv_std], first_chunk=False).clamp(-1, 1)

    vid_mx = mx.array(vid_pt.permute(0, 2, 3, 4, 1).numpy())
    z0_mx = mx_vae.cached_encode(vid_mx[:, :5], first_chunk=True)
    z1_mx = mx_vae.cached_encode(vid_mx[:, 5:13], first_chunk=False)
    d0_mx = mx_vae.cached_decode(z0_mx, first_chunk=True)
    d1_mx = mx_vae.cached_decode(z1_mx, first_chunk=False)
    mx.eval(z0_mx, z1_mx, d0_mx, d1_mx)

    _assert_close("VAE.cached_encode[chunk0]", z0_pt.permute(0, 2, 3, 4, 1), z0_mx, atol=2e-4)
    _assert_close("VAE.cached_encode[chunk1]", z1_pt.permute(0, 2, 3, 4, 1), z1_mx, atol=2e-4)
    _assert_close("VAE.cached_decode[chunk0]", d0_pt.permute(0, 2, 3, 4, 1), d0_mx, atol=2e-4)
    _assert_close("VAE.cached_decode[chunk1]", d1_pt.permute(0, 2, 3, 4, 1), d1_mx, atol=2e-4)


def test_dit_streaming_parity():
    print("=== Test 5: CausalWan22Model (ref commit + 4 streaming chunks with window eviction & pin_first_chunk) ===")
    import re
    from wan.wan22.modules.causal_model import CausalWan22Model as PTModel
    from wan.wan22.modules import attention as wan_attn

    # Patch flash_attention to SDPA for CPU test
    def _sdpa_cpu(q, k, v, **kwargs):
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return out.transpose(1, 2).contiguous()

    import wan.wan22.modules.causal_model as cm_mod
    cm_mod.flash_attention = _sdpa_cpu

    torch.manual_seed(2)
    pt_dit = PTModel(
        model_type="ti2v", patch_size=(1, 2, 2), text_len=8,
        in_dim=16, out_dim=16, dim=96, ffn_dim=192, freq_dim=32, text_dim=32,
        num_heads=4, num_layers=2, local_attn_size=4, sink_size=0,
        qk_norm=True, cross_attn_norm=True, eps=1e-6,
        enable_tokencat=True, tokencat_y_timestep_zero=True,
    ).eval()
    pt_dit.num_frame_per_block = 2
    pt_dit.set_dynamic_ref_sink(True)
    pt_dit.set_window_relative_rope(True)
    pt_dit.set_pin_first_chunk(True)
    pt_dit.set_rope_time_offset(1)
    # init_weights zeros head.head.weight; randomize it so outputs are non-zero!
    torch.nn.init.normal_(pt_dit.head.head.weight, std=0.02)
    torch.nn.init.normal_(pt_dit.head.head.bias, std=0.02)

    cfg = DITConfig(
        model_type="ti2v", patch_size=(1, 2, 2), text_len=8,
        in_dim=16, out_dim=16, dim=96, ffn_dim=192, freq_dim=32, text_dim=32,
        num_heads=4, num_layers=2, local_attn_size=4, sink_size=0,
        qk_norm=True, cross_attn_norm=True, eps=1e-6,
        enable_tokencat=True, tokencat_y_timestep_zero=True,
        dynamic_ref_sink=True, window_relative_rope=True, pin_first_chunk=True,
        num_frame_per_block=2,
    )
    mx_dit = CausalWan22Model(cfg)
    mx_dit.set_rope_time_offset(1)

    sd = {}
    for k_raw, v in pt_dit.state_dict().items():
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
        arr = _pt_to_mx(v, mx.float32)
        if k == "patch_embedding.weight":
            arr = mx.transpose(arr, (0, 2, 3, 4, 1))
        sd[k] = arr
    mx_dit.load_weights(list(sd.items()), strict=True)
    mx.eval(mx_dit.parameters())

    # Spatial grid: latent 4x4 -> patch grid 2x2 -> tokens = 4 per frame
    tokens = 4
    num_ref = 1
    block = 2
    phys_frames = 1 + block + 4 + block  # max_ref(1) + pin(2) + W(4) + P(2) = 9
    phys_tokens = phys_frames * tokens

    pt_kv = [
        {
            "k": torch.zeros(1, phys_tokens, 4, 24),
            "v": torch.zeros(1, phys_tokens, 4, 24),
            "global_end_index": torch.zeros(1, dtype=torch.long),
            "local_end_index": torch.zeros(1, dtype=torch.long),
        }
        for _ in range(2)
    ]
    pt_cross = [{"k": torch.zeros(1, 8, 4, 24), "v": torch.zeros(1, 8, 4, 24), "is_init": False} for _ in range(2)]

    mx_kv = [
        {"k": None, "v": None, "global_end_index": 0, "local_end_index": 0, "physical_cache_size": phys_tokens}
        for _ in range(2)
    ]
    mx_cross = [{"k": None, "v": None, "is_init": False} for _ in range(2)]

    prompt_pt = torch.randn(1, 8, 32)
    context_mx = mx_dit.encode_text_context(mx.array(prompt_pt.numpy()))

    def run_step(x_pt, y_pt, t_val, start_frame, phase):
        f = x_pt.shape[2]
        t_tok = torch.full((1, f * tokens), int(t_val), dtype=torch.long)
        with torch.no_grad():
            out_pt = pt_dit(
                x_pt, t=t_tok, context=prompt_pt, seq_len=2 * block * tokens,
                y=y_pt, kv_cache=pt_kv, crossattn_cache=pt_cross,
                current_start=start_frame * tokens, cache_start=start_frame * tokens,
                num_ref_frames=num_ref, tokencat_phase=phase, num_frame_per_block=block,
            )
        x_mx = mx.array(x_pt.permute(0, 2, 3, 4, 1).numpy())
        y_mx = mx.array(y_pt.permute(0, 2, 3, 4, 1).numpy()) if y_pt is not None else None
        out_mx = mx_dit(
            x_mx, timestep=float(t_val), context_proj=context_mx,
            kv_cache=mx_kv, crossattn_cache=mx_cross,
            current_start=start_frame * tokens, num_ref_frames=num_ref,
            tokencat_phase=phase, y=y_mx, num_frame_per_block=block,
        )
        mx.eval(out_mx)
        _assert_close(f"DiT[{phase}@f={start_frame},t={t_val}]", out_pt.permute(0, 2, 3, 4, 1), out_mx, atol=2e-4)

    # Commit ref
    ref_pt = torch.randn(1, 16, 1, 4, 4)
    run_step(ref_pt, None, 0, 0, "commit")

    # Stream 5 chunks (10 frames > phys_frames=9 -> triggers sliding window eviction + pin_first_chunk!)
    for chunk_idx in range(5):
        sf = num_ref + chunk_idx * block
        x_pt = torch.randn(1, 16, block, 4, 4)
        y_pt = torch.randn(1, 16, block, 4, 4)
        run_step(x_pt, y_pt, 900, sf, "denoise")
        run_step(x_pt, y_pt, 500, sf, "denoise")
        run_step(x_pt, None, 0, sf, "commit")


if __name__ == "__main__":
    test_scheduler_parity()
    test_patchify_parity()
    test_t5_parity()
    test_vae_streaming_parity()
    test_dit_streaming_parity()
    print("\nALL SYNTHETIC PARITY TESTS PASSED!")
