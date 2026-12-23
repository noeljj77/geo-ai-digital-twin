"""Block B4: conditional DDPM / DDIM diffusion digital twin for peak flood depth.

The denoiser is a ``diffusers.UNet2DModel`` that sees ``[y_t, x_norm]`` (10 channels);
its output is preconditioned into a noise prediction ``eps_hat`` (see ``forward``). Targets are diffused in scaled units
``y_scaled = y_m / y_scale``; samples are mapped back to metres and clamped at zero.

DDIM uses ``timestep_spacing="leading"`` (first step ``t = T - T/steps``). With the
``squaredcos_cap_v2`` schedule, ``alpha_bar_999`` is about 2e-9, so "trailing" spacing
(first step ``t = 999``) amplifies any noise-prediction error by ~2e4 in the unclipped
``y0`` estimate and the samples diverge.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from diffusers import DDIMScheduler, DDPMScheduler, UNet2DModel
from torch import nn

from src.training.physics_loss import recover_y0_m

UNET_KWARGS: dict[str, Any] = {
    "sample_size": 128,
    "in_channels": 10,
    "out_channels": 1,
    "layers_per_block": 2,
    "block_out_channels": (32, 64, 128, 128),
    "down_block_types": ("DownBlock2D", "DownBlock2D", "DownBlock2D", "AttnDownBlock2D"),
    "up_block_types": ("AttnUpBlock2D", "UpBlock2D", "UpBlock2D", "UpBlock2D"),
}


class ConditionalFloodDiffusion(nn.Module):
    """Conditional diffusion model ``p(y | x)`` over the (1, 128, 128) peak-depth field.

    Args:
        num_train_timesteps: DDPM training horizon ``T``.
        unet_kwargs: Overrides for :data:`UNET_KWARGS` (the spec architecture by default).
    """

    def __init__(self, num_train_timesteps: int = 1000, unet_kwargs: dict[str, Any] | None = None) -> None:
        super().__init__()
        kwargs = dict(UNET_KWARGS)
        kwargs.update(unet_kwargs or {})
        self.unet_kwargs = kwargs
        self.unet = UNet2DModel(**kwargs)
        self.num_train_timesteps = int(num_train_timesteps)
        self.noise_scheduler = DDPMScheduler(num_train_timesteps=self.num_train_timesteps,
                                             beta_schedule="squaredcos_cap_v2", clip_sample=False)
        self.ddim_scheduler = DDIMScheduler(num_train_timesteps=self.num_train_timesteps,
                                            beta_schedule="squaredcos_cap_v2", clip_sample=False,
                                            set_alpha_to_one=False, timestep_spacing="leading")
        self.register_buffer("alphas_cumprod", self.noise_scheduler.alphas_cumprod.clone().float(),
                             persistent=False)

    @property
    def device(self) -> torch.device:
        """Device of the denoiser parameters."""
        return next(self.unet.parameters()).device

    def forward(self, y_t: torch.Tensor, timesteps: torch.Tensor, x_norm: torch.Tensor) -> torch.Tensor:
        """Predict ``eps`` from noisy scaled depth ``y_t`` (B, 1, H, W), integer
        ``timesteps`` (B,) and normalized conditioning ``x_norm`` (B, 9, H, W).

        Preconditioned output ``eps_hat = sqrt(1 - alpha_bar_t) * y_t + sqrt(alpha_bar_t) * F``
        where ``F`` is the U-Net output (F plays the role of ``v``). At high noise the
        optimal ``eps`` is almost ``y_t`` itself; a plain U-Net reproduces that identity
        only to a few percent, and the ``y0`` recovery multiplies the error by
        ``sqrt((1 - alpha_bar_t) / alpha_bar_t)`` (about 16 at t = 960). The skip term makes
        that identity exact. Training loss stays ``MSE(eps_hat, eps)``.
        """
        ab = self.alphas_cumprod[timesteps].to(y_t.dtype).view(-1, 1, 1, 1)
        f = self.unet(torch.cat([y_t, x_norm], dim=1), timesteps).sample
        return torch.sqrt(1.0 - ab) * y_t + torch.sqrt(ab) * f

    def add_noise(self, y_scaled: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """Forward diffusion ``q(y_t | y_0)``."""
        ab = self.alphas_cumprod[timesteps].view(-1, 1, 1, 1)
        return torch.sqrt(ab) * y_scaled + torch.sqrt(1.0 - ab) * noise

    def predict_y0_from_eps(self, y_t: torch.Tensor, eps_hat: torch.Tensor, timesteps: torch.Tensor,
                            y_scale: float | torch.Tensor) -> torch.Tensor:
        """Denoised depth estimate in metres (unclamped), reused by training and XAI."""
        return recover_y0_m(y_t, eps_hat, self.alphas_cumprod[timesteps], y_scale)

    @torch.no_grad()
    def sample_ensemble(self, x_norm: torch.Tensor, y_scale: float, n_samples: int = 20, num_steps: int = 25,
                        seed: int | Sequence[int] | None = None, chunk_size: int = 32,
                        eta: float = 0.0) -> torch.Tensor:
        """Draw ``n_samples`` DDIM realizations for every conditioning input.

        The initial noise is drawn up front on the CPU, so results for a given seed do not
        depend on ``chunk_size``. With one seed per input, inputs that share a seed also
        share their members' noise, which pairs NbS strategies of the same storm.

        Args:
            x_norm: Normalized conditioning (B, 9, H, W).
            y_scale: Target scale from ``norm_stats.json``.
            n_samples: Ensemble members per input.
            num_steps: DDIM denoising steps.
            seed: Seed of the initial noise (``None`` uses the global RNG state), or a
                sequence of ``B`` seeds, one per input.
            chunk_size: Members denoised per forward pass.
            eta: DDIM stochasticity (0 = deterministic given the initial noise).

        Returns:
            Depths in metres, ``>= 0``, shape (B, n_samples, 1, H, W), on the CPU.
        """
        was_training = self.training
        self.eval()
        dev = self.device
        b, _, h, w = x_norm.shape
        if isinstance(seed, Sequence):
            if len(seed) != b:
                raise ValueError(f"got {len(seed)} seeds for {b} inputs")
            noise = torch.cat([torch.randn((n_samples, 1, h, w), generator=torch.Generator().manual_seed(int(s)))
                               for s in seed])
        else:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed) if seed is not None else int(torch.randint(0, 2**31 - 1, (1,)).item()))
            noise = torch.randn((b * n_samples, 1, h, w), generator=gen, dtype=torch.float32)
        cond = x_norm.to(dev, dtype=torch.float32).repeat_interleave(n_samples, dim=0)
        sched = DDIMScheduler.from_config(self.ddim_scheduler.config)
        sched.set_timesteps(num_steps, device=dev)
        out = torch.empty((b * n_samples, 1, h, w), dtype=torch.float32)
        for start in range(0, b * n_samples, chunk_size):
            stop = min(start + chunk_size, b * n_samples)
            y = noise[start:stop].to(dev)
            c = cond[start:stop]
            for t in sched.timesteps:
                t_batch = torch.full((stop - start,), int(t), device=dev, dtype=torch.long)
                eps = self(y, t_batch, c)
                y = sched.step(eps, t, y, eta=eta, generator=None).prev_sample
            out[start:stop] = (y * y_scale).clamp_min(0.0).cpu()
        if was_training:
            self.train()
        return out.view(b, n_samples, 1, h, w)


def build_diffusion_model(config: dict[str, Any]) -> ConditionalFloodDiffusion:
    """Spec-architecture model with ``T`` from ``config["diffusion"]["train_timesteps"]``."""
    return ConditionalFloodDiffusion(num_train_timesteps=int(config["diffusion"]["train_timesteps"]))
