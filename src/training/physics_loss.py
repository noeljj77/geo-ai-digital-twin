"""Block B4: differentiable physics-consistency residuals for the diffusion twin.

The residuals act on the denoised depth estimate ``y0_hat_m`` (metres) recovered from
the DDPM noise prediction ``eps_hat`` at timestep ``t``::

    y0_scaled_hat = (y_t - sqrt(1 - alpha_bar_t) * eps_hat) / sqrt(alpha_bar_t + 1e-8)
    y0_hat_m      = y0_scaled_hat * y_scale

Every per-sample residual is weighted by ``w_t = (t <= physics_max_t) * alpha_bar_t`` so
high-noise timesteps, where the recovery divides by a tiny ``sqrt(alpha_bar_t)``, inject
no exploding gradients. Weighted means are ``sum_b(w_b * r_b) / B``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

DEM_CHANNEL: int = 0
SLOPE_CHANNEL: int = 1
HAND_CHANNEL: int = 2
RIDGE_DRY_TOL_M: float = 0.02


def recover_y0_m(y_t: torch.Tensor, eps_hat: torch.Tensor, alpha_bar_t: torch.Tensor,
                 y_scale: float | torch.Tensor) -> torch.Tensor:
    """Recover the denoised depth (metres) from a noisy scaled sample and predicted noise.

    Args:
        y_t: Noisy scaled sample (B, 1, H, W).
        eps_hat: Predicted noise (B, 1, H, W).
        alpha_bar_t: Cumulative alpha product at each sample's timestep (B,).
        y_scale: Target scale used for ``y_scaled = y_m / y_scale``.
    """
    ab = alpha_bar_t.to(y_t.dtype).view(-1, 1, 1, 1)
    y0_scaled = (y_t - torch.sqrt(1.0 - ab) * eps_hat) / torch.sqrt(ab + 1e-8)
    return y0_scaled * y_scale


def ridge_mask(x_raw: torch.Tensor, hand_thresh_m: float, slope_thresh: float) -> torch.Tensor:
    """Steep elevated ridge cells ``(hand > hand_thresh_m) & (slope > slope_thresh)`` as
    a float mask (B, 1, H, W) from the physical 9-channel input ``x_raw``."""
    hand = x_raw[:, HAND_CHANNEL:HAND_CHANNEL + 1]
    slope = x_raw[:, SLOPE_CHANNEL:SLOPE_CHANNEL + 1]
    return ((hand > hand_thresh_m) & (slope > slope_thresh)).to(x_raw.dtype)


class PhysicsConsistencyLoss(nn.Module):
    """Weighted non-negativity, ridge-dryness and basin-volume residuals.

    Args:
        lambda_neg: Weight of ``loss_nonneg``.
        lambda_topo: Weight of ``loss_topo``.
        lambda_vol: Weight of ``loss_volume``.
        physics_max_t: Timesteps above this get zero physics weight.
        hand_ridge_thresh_m: HAND threshold (m) defining ridges.
        slope_ridge_thresh: Slope threshold (m/m) defining ridges.
    """

    def __init__(self, lambda_neg: float = 1.0, lambda_topo: float = 0.5, lambda_vol: float = 0.25,
                 physics_max_t: int = 600, hand_ridge_thresh_m: float = 6.0,
                 slope_ridge_thresh: float = 0.06) -> None:
        super().__init__()
        self.lambda_neg = float(lambda_neg)
        self.lambda_topo = float(lambda_topo)
        self.lambda_vol = float(lambda_vol)
        self.physics_max_t = int(physics_max_t)
        self.hand_ridge_thresh_m = float(hand_ridge_thresh_m)
        self.slope_ridge_thresh = float(slope_ridge_thresh)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "PhysicsConsistencyLoss":
        """Build from the ``diffusion`` section of ``config.yaml``."""
        d = config["diffusion"]
        return cls(lambda_neg=d["lambda_neg"], lambda_topo=d["lambda_topo"], lambda_vol=d["lambda_vol"],
                   physics_max_t=d["physics_max_t"], hand_ridge_thresh_m=d["hand_ridge_thresh_m"],
                   slope_ridge_thresh=d["slope_ridge_thresh"])

    def timestep_weights(self, timesteps: torch.Tensor, alpha_bar_t: torch.Tensor) -> torch.Tensor:
        """``w_t = (t <= physics_max_t) * alpha_bar_t`` per sample (B,)."""
        valid_t = (timesteps <= self.physics_max_t).to(alpha_bar_t.dtype)
        return valid_t * alpha_bar_t

    def residuals(self, y0_hat_m: torch.Tensor, y0_true_m: torch.Tensor, x_raw: torch.Tensor,
                  weights: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Physics residuals of a depth estimate already in metres.

        Args:
            y0_hat_m: Estimated depth (B, 1, H, W), metres.
            y0_true_m: Reference depth (B, 1, H, W), metres.
            x_raw: Physical 9-channel input (B, 9, H, W).
            weights: Per-sample weights (B,).
        """
        b = y0_hat_m.shape[0]
        w = weights.to(y0_hat_m.dtype)
        nonneg = torch.relu(-y0_hat_m).pow(2).flatten(1).mean(1)
        ridge = ridge_mask(x_raw, self.hand_ridge_thresh_m, self.slope_ridge_thresh)
        ridge_excess = torch.relu(y0_hat_m - RIDGE_DRY_TOL_M).pow(2) * ridge
        topo = ridge_excess.flatten(1).sum(1) / ridge.flatten(1).sum(1).clamp_min(1.0)
        vol_true = y0_true_m.flatten(1).sum(1)
        vol_hat = torch.relu(y0_hat_m).flatten(1).sum(1)
        volume = (vol_hat - vol_true).abs() / (vol_true + 1.0)
        terms = {
            "loss_nonneg": (w * nonneg).sum() / b,
            "loss_topo": (w * topo).sum() / b,
            "loss_volume": (w * volume).sum() / b,
        }
        total = (self.lambda_neg * terms["loss_nonneg"] + self.lambda_topo * terms["loss_topo"]
                 + self.lambda_vol * terms["loss_volume"])
        return total, terms

    def forward(self, y_t: torch.Tensor, eps_hat: torch.Tensor, timesteps: torch.Tensor,
                alphas_cumprod: torch.Tensor, y_scale: float | torch.Tensor, y0_true_m: torch.Tensor,
                x_raw: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Recover ``y0_hat_m`` from ``eps_hat`` and return ``(total, terms)``.

        Args:
            y_t: Noisy scaled sample (B, 1, H, W).
            eps_hat: Predicted noise (B, 1, H, W).
            timesteps: Integer timesteps (B,).
            alphas_cumprod: Scheduler cumulative alphas (T,), on the same device.
            y_scale: Target scale.
            y0_true_m: Ground-truth depth (B, 1, H, W), metres.
            x_raw: Physical 9-channel input (B, 9, H, W).
        """
        alpha_bar_t = alphas_cumprod[timesteps]
        y0_hat_m = recover_y0_m(y_t, eps_hat, alpha_bar_t, y_scale)
        return self.residuals(y0_hat_m, y0_true_m, x_raw, self.timestep_weights(timesteps, alpha_bar_t))
