# mlx-wearact

Pure Apple Silicon **MLX** port of [TaobaoTmall-AlgorithmProducts/WearAct](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct) (`WearAct-480p`, built on `Wan2.2-TI2V-5B`) for streaming video virtual try-on.

- **100% Pure MLX at Inference Time** — zero PyTorch dependency after one-time weight conversion.
- **Native Metal `NTHWC` Layout** — end-to-end channels-last execution across Causal 3D Wan2.2 VAE and CausalWan22Model DiT.
- **Exact `window_chunk_sink` KV Cache** — `dynamic_ref_sink`, `window_relative_rope`, `pin_first_chunk`, and 4-step chunk 0 -> 2-step subsequent chunk denoising for constant memory over long videos.
- **Zero-Loss Apple Silicon Optimizations** — `CausalConv3d` decomposed into fast Metal `Conv2d` / `matmul` kernels (2.2× VAE decode speedup), `mx.fast.rms_norm`, 4 GiB Metal buffer cap, and optional post-encode UMT5-XXL unload (52% peak memory reduction).

## Benchmarks (Apple M3 Max 128GB, `bfloat16`, 832×480)

| Metric | Baseline MLX | Optimized MLX |
|---|---|---|
| **15s Video (330 frames @ 22 FPS, 42 chunks)** | 12m 55s (774.5 s) | **6m 33s (392.7 s)** |
| **Steady Chunk (8 frames, 2-step)** | 12.5–24.2 s | **7.0–8.5 s (~1.03 FPS)** |
| **VAE Encode / Decode (8 frames)** | 1.60 s / 7.15 s | **0.78 s / 2.75 s** |
| **Peak Memory Footprint** | 65.0 GiB | **31.3 GiB** (25.1 GiB RSS) |

## Numerical Parity vs Upstream PyTorch

- **Synthetic (float32)**: `cos = 1.000000`, `max_abs <= 2.37e-6` across `FlowMatchScheduler`, `UMT5Encoder`, multi-chunk `WanVAE22`, and `CausalWan22Model` (including sliding-window eviction & `pin_first_chunk`).
- **Real Weights (bfloat16)**: Wan2.2 VAE video decode **PSNR 54.28 dB** (`cos = 0.999962`), 5B DiT 30L `cos = 0.99959`, UMT5-XXL `cos = 0.9989`.

## Installation

```bash
git clone https://github.com/vanch007/mlx-wearact.git
cd mlx-wearact
pip install -e .
```

## Quick Start (Pure MLX Weights from Hugging Face)

Download the pre-converted pure MLX weights from [`vanch007/WearAct-480p-MLX`](https://huggingface.co/vanch007/WearAct-480p-MLX):

```bash
huggingface-cli download vanch007/WearAct-480p-MLX --local-dir models/wearact-480p-mlx
```

Run streaming video virtual try-on:

```bash
mlx-wearact \
  --model models/wearact-480p-mlx \
  --input-video input.mp4 \
  --reference-image garment.png \
  --prompt "Replace the person's top with the garment in [image1], preserving the person's identity, motion, and background." \
  --output-video outputs/result.mp4 \
  --save-compare-video outputs/compare.mp4
```

### Python API

```python
from PIL import Image
from mlx_wearact import WearActPipeline

pipe = WearActPipeline.from_pretrained("models/wearact-480p-mlx")
for chunk in pipe.stream(prompt, video_rgb_uint8, Image.open("garment.png")):
    print(f"Chunk {chunk.chunk_index + 1}/{chunk.total_chunks}: {chunk.frames.shape} ({chunk.total_ms:.0f} ms)")
```

## Optional: Convert Upstream PyTorch Checkpoints Yourself

PyTorch is only required if converting directly from `Wan-AI/Wan2.2-TI2V-5B` + `TaobaoTmall-AlgorithmProducts/WearAct-480p`:

```bash
mlx-wearact-convert \
  --base-dir weights/Wan2.2-TI2V-5B \
  --checkpoint weights/WearAct-480p \
  --output models/wearact-480p-mlx \
  --dtype bfloat16
```

## Acknowledgements

- Upstream model & research: [TaobaoTmall-AlgorithmProducts/WearAct](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct)
- Base backbone: [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
- Framework: [Apple MLX](https://github.com/ml-explore/mlx)
