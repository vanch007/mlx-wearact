"""Pure MLX FlowMatchScheduler matching Wan2.2 / WearAct."""
from __future__ import annotations

import mlx.core as mx
import numpy as np


class FlowMatchScheduler:
    """Flow-matching noise scheduler with shift warping."""

    def __init__(
        self,
        num_inference_steps: int = 1000,
        num_train_timesteps: int = 1000,
        shift: float = 5.0,
        sigma_max: float = 1.0,
        sigma_min: float = 0.0,
        extra_one_step: bool = True,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.extra_one_step = extra_one_step
        self.sigmas_np: np.ndarray
        self.timesteps_np: np.ndarray
        self.set_timesteps(num_inference_steps)

    def set_timesteps(self, num_inference_steps: int = 1000) -> None:
        sigma_start = self.sigma_min + (self.sigma_max - self.sigma_min)
        if self.extra_one_step:
            # Match torch.linspace(sigma_start, sigma_min, N + 1)[:-1] in float32 then shift
            sigmas = np.linspace(
                sigma_start, self.sigma_min, num_inference_steps + 1, dtype=np.float32
            )[:-1]
        else:
            sigmas = np.linspace(
                sigma_start, self.sigma_min, num_inference_steps, dtype=np.float32
            )
        sigmas = self.shift * sigmas / (1.0 + (self.shift - 1.0) * sigmas)
        self.sigmas_np = sigmas.astype(np.float64)
        self.timesteps_np = (sigmas * self.num_train_timesteps).astype(np.float64)

    def warp_steps(self, step_list: list[int] | tuple[int, ...]) -> list[float]:
        """Map integer step indices [0..1000] through the shifted timestep grid."""
        grid = np.concatenate([self.timesteps_np.astype(np.float32), np.zeros(1, dtype=np.float32)])
        return [float(grid[1000 - int(s)]) for s in step_list]

    def sigma_for_timestep(self, timestep: float) -> float:
        idx = int(np.argmin(np.abs(self.timesteps_np - float(timestep))))
        return float(self.sigmas_np[idx])

    def add_noise(self, original_samples: mx.array, noise: mx.array, timestep: float) -> mx.array:
        """Forward corruption: x_t = (1 - sigma) * x_0 + sigma * eps."""
        sigma = mx.array(self.sigma_for_timestep(timestep), dtype=mx.float32)
        out = (1.0 - sigma) * original_samples.astype(mx.float32) + sigma * noise.astype(mx.float32)
        return out.astype(noise.dtype)

    def convert_flow_pred_to_x0(
        self, flow_pred: mx.array, xt: mx.array, timestep: float
    ) -> mx.array:
        """x0 = x_t - sigma_t * flow_pred, computed in float32."""
        sigma = mx.array(self.sigma_for_timestep(timestep), dtype=mx.float32)
        x0 = xt.astype(mx.float32) - sigma * flow_pred.astype(mx.float32)
        return x0.astype(flow_pred.dtype)
