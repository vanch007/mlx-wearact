"""Pure MLX WearAct-480p streaming video virtual try-on pipeline."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Iterator, Sequence

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps

from .config import WearActConfig, resolve_480p_bucket
from .model import CausalWan22Model
from .scheduler import FlowMatchScheduler
from .t5 import UMT5Encoder, WanTextEncoderMLX
from .vae import WanVAE22


def crop_and_resize(image: Image.Image, target_height: int, target_width: int) -> Image.Image:
    """Aspect-preserving cover resize + center crop matching source-video training preprocessing."""
    return ImageOps.fit(
        image.convert("RGB"),
        (target_width, target_height),
        method=Image.Resampling.BILINEAR,
        centering=(0.5, 0.5),
    )


def resize_and_pad(image: Image.Image, target_height: int, target_width: int) -> Image.Image:
    """Aspect-preserving fit resize + centered zero-padding so garments are never cropped."""
    return ImageOps.pad(
        image.convert("RGB"),
        (target_width, target_height),
        method=Image.Resampling.BILINEAR,
        color=0,
        centering=(0.5, 0.5),
    )


@dataclass
class StreamingChunkOutput:
    """One decoded chunk yielded live during streaming generation."""
    chunk_index: int
    total_chunks: int
    frame_start: int
    frame_end: int
    num_steps: int
    frames: np.ndarray            # [n, H, W, 3] float32 in [0, 1]
    source_frames: np.ndarray     # [n, H, W, 3] uint8
    reference_canvas: np.ndarray  # [H, W, 3] uint8
    encode_ms: float
    denoise_ms: float
    decode_ms: float
    total_ms: float


@dataclass
class WearActPipelineOutput:
    """Full video output returned when calling `pipe(...)`."""
    frames: np.ndarray  # [T, H, W, 3] float32 in [0, 1]


def _resolve_dtype(name: str) -> mx.Dtype:
    mapping = {
        "bfloat16": mx.bfloat16,
        "bf16": mx.bfloat16,
        "float16": mx.float16,
        "fp16": mx.float16,
        "float32": mx.float32,
        "fp32": mx.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name!r}")
    return mapping[name]


class WearActPipeline:
    """Pure MLX streaming causal Wan2.2-5B TokenCat pipeline for WearAct-480p."""

    def __init__(
        self,
        dit: CausalWan22Model,
        vae: WanVAE22,
        text_encoder: WanTextEncoderMLX,
        config: WearActConfig,
        dtype: mx.Dtype = mx.bfloat16,
    ):
        self.dit = dit
        self.vae = vae
        self.text_encoder = text_encoder
        self.config = config
        self.dtype = dtype
        self.scheduler = FlowMatchScheduler(
            num_inference_steps=1000,
            num_train_timesteps=1000,
            shift=config.timestep_shift,
            sigma_max=1.0,
            sigma_min=0.0,
            extra_one_step=True,
        )

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, dtype: str | None = None) -> "WearActPipeline":
        """Load a converted pure-MLX WearAct model directory."""
        root = Path(model_dir).expanduser().resolve()
        config = WearActConfig.load(root / "config.json")
        mx_dtype = _resolve_dtype(dtype or config.dtype)

        # 1. DiT
        dit = CausalWan22Model(config.dit)
        dit_weights = mx.load(str(root / "dit.safetensors"))
        dit_weights = {k: v.astype(mx_dtype) for k, v in dit_weights.items()}
        dit.load_weights(list(dit_weights.items()), strict=True)
        mx.eval(dit.parameters())

        # 2. VAE
        vae = WanVAE22(config.vae)
        vae_weights = mx.load(str(root / "vae.safetensors"))
        vae_weights = {k: v.astype(mx_dtype) for k, v in vae_weights.items()}
        vae.load_weights(list(vae_weights.items()), strict=True)
        mx.eval(vae.parameters())

        # 3. UMT5-XXL
        t5_model = UMT5Encoder(config.t5)
        t5_weights = mx.load(str(root / "t5.safetensors"))
        t5_weights = {k: v.astype(mx_dtype) for k, v in t5_weights.items()}
        t5_model.load_weights(list(t5_weights.items()), strict=True)
        mx.eval(t5_model.parameters())
        text_encoder = WanTextEncoderMLX(
            encoder=t5_model,
            tokenizer_dir=root / "tokenizer",
            seq_len=config.t5.seq_len,
        )

        return cls(dit=dit, vae=vae, text_encoder=text_encoder, config=config, dtype=mx_dtype)

    def _schedule(self, first: bool = False) -> list[float]:
        values = (
            self.config.denoising_step_list_first_chunk
            if first and self.config.denoising_step_list_first_chunk
            else self.config.denoising_step_list
        )
        if self.config.warp_denoising_step:
            return self.scheduler.warp_steps(values)
        return [float(v) for v in values]

    def _init_caches(self, frames: int, lat_h: int, lat_w: int, block: int, num_ref_frames: int):
        ph, pw = self.dit.patch_size[-2:]
        if lat_h % ph or lat_w % pw:
            raise ValueError(f"Latent dimensions {lat_h}x{lat_w} must be divisible by patch size {ph}x{pw}")
        tokens = (lat_h // ph) * (lat_w // pw)
        if self.config.dit.local_attn_size == -1:
            size = frames + num_ref_frames
        else:
            pin = block if self.config.dit.pin_first_chunk else 0
            size = max(self.config.max_num_ref, num_ref_frames) + pin + self.config.dit.local_attn_size + block
        physical_cache_size = size * tokens
        kv = [
            {
                "k": None,
                "v": None,
                "global_end_index": 0,
                "local_end_index": 0,
                "physical_cache_size": physical_cache_size,
            }
            for _ in range(self.dit.num_layers)
        ]
        cross = [{"k": None, "v": None, "is_init": False} for _ in range(self.dit.num_layers)]
        return tokens, kv, cross

    @staticmethod
    def prepare(
        video: Sequence[Image.Image] | np.ndarray,
        reference_image: Image.Image | str | Path | Sequence[Image.Image | str | Path],
        *,
        height: int | None = None,
        width: int | None = None,
        block_size: int = 2,
    ) -> tuple[np.ndarray, list[np.ndarray], tuple[int, int, int, str]]:
        """Preprocess source video frames and garment reference(s) for WearAct-480p."""
        if isinstance(video, np.ndarray):
            if video.dtype != np.uint8 or video.ndim != 4 or video.shape[-1] != 3:
                raise ValueError("numpy video must be uint8 [T, H, W, 3] RGB")
            pil_frames = [Image.fromarray(frame) for frame in video]
        else:
            pil_frames = list(video)
        if not pil_frames:
            raise ValueError("video must be nonempty")
        if (height is None) != (width is None):
            raise ValueError("height and width must be supplied together")

        w0, h0 = pil_frames[0].size
        if height is None:
            h, w, ratio_key = resolve_480p_bucket(h0, w0)
        else:
            h, w = int(height), int(width)
            ratio_key = f"{h / w:.3f}"

        hp, wp = math.ceil(h / 32) * 32, math.ceil(w / 32) * 32

        def _place_on_grid(img: Image.Image) -> np.ndarray:
            if (wp, hp) == (w, h):
                return np.asarray(img)
            padded = Image.new("RGB", (wp, hp))
            padded.paste(img, (0, 0))
            return np.asarray(padded)

        pixels = np.stack([_place_on_grid(crop_and_resize(frame, h, w)) for frame in pil_frames])

        latent_count = math.ceil((len(pil_frames) - 1) / 4) + 1
        if latent_count > 1:
            latent_count = math.ceil(latent_count / block_size) * block_size
        pixel_count = 4 * (latent_count - 1) + 1
        if pixel_count > len(pixels):
            pixels = np.concatenate([pixels, np.repeat(pixels[-1:], pixel_count - len(pixels), axis=0)])

        refs_raw = (
            [reference_image]
            if isinstance(reference_image, (Image.Image, str, Path))
            else list(reference_image)
        )
        ref_arrays: list[np.ndarray] = []
        for item in refs_raw:
            pil_ref = item.convert("RGB") if isinstance(item, Image.Image) else Image.open(item).convert("RGB")
            ref_arrays.append(_place_on_grid(resize_and_pad(pil_ref, h, w)))

        return pixels, ref_arrays, (len(pil_frames), h, w, ratio_key)

    def _encode_ref_latents(self, ref_arrays: Sequence[np.ndarray]) -> mx.array:
        latents = []
        for ref in ref_arrays:
            self.vae.clear_cache()
            # [1, 1, H, W, 3] in [-1, 1]
            arr = (ref.astype(np.float32) / 255.0) * 2.0 - 1.0
            x = mx.array(arr[None, None, :, :, :], dtype=self.dtype)
            lat = self.vae.encode(x).astype(self.dtype)
            mx.eval(lat)
            latents.append(lat)
        self.vae.clear_cache()
        return mx.concatenate(latents, axis=1) if len(latents) > 1 else latents[0]

    def _encode_source_chunk(self, chunk_pixels: np.ndarray, first: bool) -> mx.array:
        arr = chunk_pixels.astype(np.float32) / 127.5 - 1.0
        x = mx.array(arr[None, :, :, :, :], dtype=self.dtype)  # [1, T, H, W, 3]
        lat = self.vae.cached_encode(x, first_chunk=first).astype(self.dtype)
        mx.eval(lat)
        return lat

    def _decode_chunk(self, latent_block: mx.array, first: bool) -> np.ndarray:
        decoded = self.vae.cached_decode(latent_block, first_chunk=first)  # [1, T, H, W, 3] in [-1, 1]
        decoded = mx.clip(decoded * 0.5 + 0.5, 0.0, 1.0)
        mx.eval(decoded)
        return np.array(decoded[0], dtype=np.float32)

    def stream(
        self,
        prompt: str,
        video: Sequence[Image.Image] | np.ndarray,
        reference_image: Image.Image | str | Path | Sequence[Image.Image | str | Path],
        *,
        height: int | None = None,
        width: int | None = None,
        seed: int = 42,
        unload_text_encoder: bool = False,
    ) -> Iterator[StreamingChunkOutput]:
        """Yield decoded pixel chunks progressively as each chunk finishes denoising + VAE decoding."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")

        # Cap Metal buffer cache so long videos never bloat memory footprint
        mx.set_cache_limit(4 * 1024 * 1024 * 1024)

        pixels, ref_arrays, (orig_count, h, w, _) = self.prepare(
            video,
            reference_image,
            height=height,
            width=width,
            block_size=self.config.num_frame_per_block,
        )
        frame_count = (len(pixels) - 1) // 4 + 1
        block = 1 if frame_count == 1 else int(self.config.num_frame_per_block)
        total_chunks = frame_count // block
        if len(ref_arrays) > self.config.max_num_ref:
            raise ValueError(f"Received {len(ref_arrays)} references, exceeding max_num_ref={self.config.max_num_ref}")

        noise_key = mx.random.key(int(seed))
        step_key = mx.random.key(int(seed) + 1)

        self.vae.clear_cache()
        try:
            # 1. Encode garment reference(s)
            ref_latents = self._encode_ref_latents(ref_arrays)  # [1, N_ref, H/16, W/16, 48]
            num_ref = int(ref_latents.shape[1])
            lat_h, lat_w = int(ref_latents.shape[2]), int(ref_latents.shape[3])
            tokens, kv, cross = self._init_caches(frame_count, lat_h, lat_w, block, num_ref)
            self.dit.set_rope_time_offset(num_ref)

            # 2. Encode text prompt + project once
            if self.text_encoder is None:
                raise RuntimeError("Text encoder was unloaded; reload pipeline to encode a new prompt.")
            prompt_embeds = self.text_encoder.encode(prompt).astype(self.dtype)
            context_proj = self.dit.encode_text_context(prompt_embeds)
            mx.eval(context_proj)
            del prompt_embeds
            if unload_text_encoder:
                self.text_encoder = None
                mx.clear_cache()

            def _predict(latent: mx.array, timestep: float, start_frame: int, phase: str, y: mx.array | None = None) -> mx.array:
                flow_pred = self.dit(
                    latent,
                    timestep=timestep,
                    context_proj=context_proj,
                    kv_cache=kv,
                    crossattn_cache=cross,
                    current_start=start_frame * tokens,
                    num_ref_frames=num_ref,
                    tokencat_phase=phase,
                    y=y,
                    num_frame_per_block=block,
                )
                pred_x0 = self.scheduler.convert_flow_pred_to_x0(flow_pred, latent, timestep)
                if phase == "commit":
                    # Materialize updated KV cache arrays so graphs never chain across chunks
                    mx.eval(pred_x0, *[c["k"] for c in kv], *[c["v"] for c in kv])
                else:
                    mx.eval(pred_x0)
                return pred_x0

            # 3. Prime persistent KV sink with reference garment latents
            _predict(ref_latents, 0.0, 0, "commit", y=None)
            # Also materialize cross-attention cache
            mx.eval(*[c["k"] for c in cross], *[c["v"] for c in cross])
            self.vae.clear_cache()

            # 4. Stream chunks
            pixel_cursor = 0
            for chunk_idx in range(total_chunks):
                is_first = chunk_idx == 0
                num_chunk_pixels = (1 + 4 * (block - 1)) if is_first else (4 * block)
                chunk_src = pixels[pixel_cursor : pixel_cursor + num_chunk_pixels]

                t_chunk_start = time.perf_counter()

                # Stage 1: Causal 3D VAE encode
                source_latent = self._encode_source_chunk(chunk_src, first=is_first)
                t_enc_end = time.perf_counter()

                # Stage 2: Few-step causal TokenCat denoising + KV commit
                noise_key, sub_noise = mx.random.split(noise_key)
                x = mx.random.normal(source_latent.shape, dtype=self.dtype, key=sub_noise)
                steps = self._schedule(first=is_first)
                start_frame = num_ref + chunk_idx * block
                clean = x
                for step_idx, step in enumerate(steps):
                    clean = _predict(x, step, start_frame, "denoise", y=source_latent)
                    if step_idx + 1 < len(steps):
                        step_key, sub_step = mx.random.split(step_key)
                        fresh = mx.random.normal(clean.shape, dtype=self.dtype, key=sub_step)
                        x = self.scheduler.add_noise(clean, fresh, steps[step_idx + 1])
                        mx.eval(x)
                _predict(clean, 0.0, start_frame, "commit", y=None)
                t_den_end = time.perf_counter()

                # Stage 3: Causal 3D VAE decode
                decoded = self._decode_chunk(clean, first=is_first)  # [T_pix, H_pad, W_pad, 3]
                t_dec_end = time.perf_counter()

                valid_n = min(decoded.shape[0], max(0, orig_count - pixel_cursor))
                out_frames = decoded[:valid_n, :h, :w, :]
                src_crop = chunk_src[:valid_n, :h, :w]
                ref_crop = ref_arrays[0][:h, :w]

                yield StreamingChunkOutput(
                    chunk_index=chunk_idx,
                    total_chunks=total_chunks,
                    frame_start=pixel_cursor,
                    frame_end=pixel_cursor + valid_n,
                    num_steps=len(steps),
                    frames=out_frames,
                    source_frames=src_crop,
                    reference_canvas=ref_crop,
                    encode_ms=(t_enc_end - t_chunk_start) * 1000.0,
                    denoise_ms=(t_den_end - t_enc_end) * 1000.0,
                    decode_ms=(t_dec_end - t_den_end) * 1000.0,
                    total_ms=(t_dec_end - t_chunk_start) * 1000.0,
                )
                pixel_cursor += valid_n
        finally:
            self.vae.clear_cache()
            mx.clear_cache()

    def __call__(
        self,
        prompt: str,
        video: Sequence[Image.Image] | np.ndarray,
        reference_image: Image.Image | str | Path | Sequence[Image.Image | str | Path],
        *,
        height: int | None = None,
        width: int | None = None,
        seed: int = 42,
    ) -> WearActPipelineOutput:
        chunks = [
            chunk.frames
            for chunk in self.stream(prompt, video, reference_image, height=height, width=width, seed=seed)
        ]
        return WearActPipelineOutput(frames=np.concatenate(chunks, axis=0))
