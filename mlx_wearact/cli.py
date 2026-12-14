#!/usr/bin/env python3
"""Pure MLX WearAct-480p streaming video virtual try-on CLI for Apple Silicon."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import imageio
import numpy as np
from PIL import Image

from .pipeline import StreamingChunkOutput, WearActPipeline


def _read_video_rgb(path: Path, max_frames: int | None = None) -> tuple[np.ndarray, float]:
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 16.0)
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if max_frames is not None and len(frames) >= max_frames:
                break
    finally:
        cap.release()
    if not frames or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Could not decode video or read valid FPS: {path}")
    return np.stack(frames), fps


def _to_uint8(frames: np.ndarray) -> np.ndarray:
    return np.clip(np.round(frames * 255.0), 0, 255).astype(np.uint8)


def _open_mp4_writer(path: Path, fps: float) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        return imageio.get_writer(
            str(path),
            format="FFMPEG",
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            quality=None,
            ffmpeg_params=["-crf", "18", "-movflags", "+faststart"],
            macro_block_size=1,
        )
    except Exception:
        return _FFmpegPipeWriter(path, fps)


class _FFmpegPipeWriter:
    """Fallback H.264 MP4 writer using system ffmpeg subprocess."""

    def __init__(self, path: Path, fps: float):
        self.path = path
        self.fps = fps
        self._proc = None

    def append_data(self, frame_rgb: np.ndarray) -> None:
        import subprocess

        h, w, _ = frame_rgb.shape
        if self._proc is None:
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{self.fps}",
                "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
                str(self.path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(frame_rgb, dtype=np.uint8).tobytes())

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait()
            self._proc = None


def _render_showcase_panel(
    chunk: StreamingChunkOutput,
    local_idx: int,
    generated_u8: np.ndarray,
) -> np.ndarray:
    src = chunk.source_frames[local_idx]
    ref = chunk.reference_canvas
    gen = generated_u8[local_idx]
    h, w, _ = gen.shape

    hud_h = 68
    panel_w = w * 3
    canvas = np.zeros((h + hud_h, panel_w, 3), dtype=np.uint8)
    canvas[:, :] = (18, 20, 26)
    canvas[hud_h:, :w] = src
    canvas[hud_h:, w : 2 * w] = ref
    canvas[hud_h:, 2 * w : 3 * w] = gen
    canvas[hud_h:, w - 1 : w + 1] = (46, 50, 62)
    canvas[hud_h:, 2 * w - 1 : 2 * w + 1] = (46, 50, 62)

    img_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    chunk_num = chunk.chunk_index + 1
    title = (
        f"WearAct-480p MLX  |  Chunk {chunk_num:02d}/{chunk.total_chunks:02d}  |  "
        f"Frames {chunk.frame_start:03d}-{chunk.frame_end - 1:03d}  |  "
        f"{chunk.num_steps}-Step Causal ({chunk.total_ms / 1000.0:.2f}s)"
    )
    cv2.putText(img_bgr, title, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 247, 250), 2, cv2.LINE_AA)

    bar_x0, bar_y0, bar_h = 16, hud_h - 12, 5
    bar_w = panel_w - 32
    seg_w = max(4, bar_w // max(chunk.total_chunks, 1))
    for k in range(chunk.total_chunks):
        x0 = bar_x0 + k * seg_w
        x1 = min(bar_x0 + (k + 1) * seg_w - 3, panel_w - 16)
        if x1 <= x0:
            x1 = x0 + 2
        color = (0, 120, 255) if k == chunk.chunk_index else ((82, 214, 156) if k < chunk.chunk_index else (62, 66, 80))
        cv2.rectangle(img_bgr, (x0, bar_y0), (x1, bar_y0 + bar_h), color, -1)

    for idx, label in enumerate(("Source Input", "Target Garment", f"WearAct-MLX Chunk {chunk_num:02d}")):
        x_pos = idx * w + 14
        y_pos = hud_h + 30
        cv2.rectangle(img_bgr, (x_pos - 6, y_pos - 20), (x_pos + len(label) * 11 + 8, y_pos + 8), (18, 20, 26), -1)
        cv2.putText(img_bgr, label, (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)

    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser(description="WearAct-480p pure MLX streaming video virtual try-on CLI.")
    parser.add_argument("--model", required=True, help="Path to converted pure MLX model directory")
    parser.add_argument("--input-video", required=True, help="Source input video path")
    parser.add_argument("--reference-image", required=True, help="Target garment reference image path")
    parser.add_argument("--prompt", required=True, help="Try-on prompt (Chinese or English, e.g. with [image1])")
    parser.add_argument("--output-video", required=True, help="Output try-on MP4 path")
    parser.add_argument("--save-compare-video", default=None, help="Optional side-by-side Input | Reference | Output MP4 path")
    parser.add_argument("--save-stream-showcase", default=None, help="Optional chunk-by-chunk showcase MP4 path")
    parser.add_argument("--stream-chunks-dir", default=None, help="Optional directory to save each decoded chunk MP4")
    parser.add_argument("--height", type=int, default=None, help="Explicit height (defaults to nearest 480p bucket)")
    parser.add_argument("--width", type=int, default=None, help="Explicit width (defaults to nearest 480p bucket)")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional limit on number of input frames")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--dtype", default=None, choices=["bfloat16", "float16", "float32"], help="Optional dtype override")
    args = parser.parse_args()

    if (args.height is None) != (args.width is None):
        parser.error("--height and --width must be supplied together")

    video, fps = _read_video_rgb(Path(args.input_video), max_frames=args.max_frames)
    reference = Image.open(args.reference_image).convert("RGB")

    pipe = WearActPipeline.from_pretrained(args.model, dtype=args.dtype)

    out_path = Path(args.output_video)
    out_writer = _open_mp4_writer(out_path, fps)
    cmp_writer = _open_mp4_writer(Path(args.save_compare_video), fps) if args.save_compare_video else None
    show_writer = _open_mp4_writer(Path(args.save_stream_showcase), fps) if args.save_stream_showcase else None
    chunks_dir = Path(args.stream_chunks_dir) if args.stream_chunks_dir else None
    if chunks_dir is not None:
        chunks_dir.mkdir(parents=True, exist_ok=True)

    total_frames = 0
    try:
        for chunk in pipe.stream(
            args.prompt,
            video,
            reference,
            height=args.height,
            width=args.width,
            seed=args.seed,
            unload_text_encoder=True,
        ):
            gen_u8 = _to_uint8(chunk.frames)
            n_frames = len(gen_u8)
            total_frames += n_frames
            print(
                f"[Chunk {chunk.chunk_index + 1:02d}/{chunk.total_chunks:02d} | "
                f"frames {chunk.frame_start:03d}-{chunk.frame_end - 1:03d} | "
                f"{chunk.num_steps}-step causal] "
                f"enc={chunk.encode_ms:.0f}ms den={chunk.denoise_ms:.0f}ms dec={chunk.decode_ms:.0f}ms "
                f"total={chunk.total_ms:.0f}ms",
                flush=True,
            )

            chunk_writer = (
                _open_mp4_writer(
                    chunks_dir / f"chunk_{chunk.chunk_index:03d}_frames_{chunk.frame_start:03d}_{chunk.frame_end - 1:03d}.mp4",
                    fps,
                )
                if chunks_dir is not None
                else None
            )
            try:
                for i in range(n_frames):
                    frame_gen = gen_u8[i]
                    out_writer.append_data(frame_gen)
                    if chunk_writer is not None:
                        chunk_writer.append_data(frame_gen)
                    if cmp_writer is not None:
                        cmp_writer.append_data(
                            np.concatenate([chunk.source_frames[i], chunk.reference_canvas, frame_gen], axis=1)
                        )
                    if show_writer is not None:
                        show_writer.append_data(_render_showcase_panel(chunk, i, gen_u8))
            finally:
                if chunk_writer is not None:
                    chunk_writer.close()
    finally:
        out_writer.close()
        if cmp_writer is not None:
            cmp_writer.close()
        if show_writer is not None:
            show_writer.close()

    print(f"Saved {total_frames} streamed frames ({fps:g} FPS) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
