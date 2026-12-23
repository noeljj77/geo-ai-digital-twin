"""Block B7: Integrated Gradients attribution of the twin's predicted flood volume.

The attributed scalar is the basin volume proxy ``sum(ReLU(y0_hat_m))`` (metres summed
over cells) of the physics-guided twin's one-step denoised estimate at a fixed timestep
``t = 100``. The noisy input ``y_t`` is built once per scenario from the simulated depth
and a fixed-seed noise field, and only the 9-channel conditioning ``x_norm`` is
attributed (baseline: zeros, i.e. the training mean; for ``nbs_mask`` it is "no NbS").
The deterministic U-Net's ``sum(prediction)`` is attributed the same way for comparison.

Run: ``python -m src.evaluation.xai_attribution [--smoke-test] [--device auto|cpu|cuda]``
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from torch import nn

from src.data.build_dataset import CHANNEL_NAMES
from src.data.dataset import load_processed_data, normalize_x
from src.data.hydro_simulator import resolve_device
from src.models.diffusion_twin import ConditionalFloodDiffusion
from src.models.unet_baseline import DeterministicFloodUNet
from src.training.train_diffusion import load_diffusion_checkpoint
from src.utils.seed import DEFAULT_CONFIG_PATH, load_config, set_seed

logger = logging.getLogger(__name__)

XAI_TIMESTEP: int = 100
NOISE_SEED: int = 1234
NBS_ORDER: tuple[str, ...] = ("baseline", "mangrove_buffer", "wetland_detention", "hybrid_nbs")


class DiffusionVolumeWrapper(nn.Module):
    """``x_norm -> sum(ReLU(y0_hat_m))`` at a fixed timestep with a fixed noisy sample.

    Args:
        model: Trained diffusion twin.
        y_t: Fixed noisy scaled sample for this scenario (1, 1, H, W).
        y_scale: Target scale.
        timestep: Fixed diffusion timestep.
    """

    def __init__(self, model: ConditionalFloodDiffusion, y_t: torch.Tensor, y_scale: float,
                 timestep: int = XAI_TIMESTEP) -> None:
        super().__init__()
        self.model, self.y_scale, self.timestep = model, float(y_scale), int(timestep)
        self.register_buffer("y_t", y_t)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        b = x_norm.shape[0]
        y_t = self.y_t.expand(b, -1, -1, -1)
        t = torch.full((b,), self.timestep, device=x_norm.device, dtype=torch.long)
        y0 = self.model.predict_y0_from_eps(y_t, self.model(y_t, t, x_norm), t, self.y_scale)
        return torch.relu(y0).flatten(1).sum(1)


class UNetVolumeWrapper(nn.Module):
    """``x_norm -> sum(U-Net depth)``."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        return self.model(x_norm).flatten(1).sum(1)


def select_scenarios(data: dict[str, Any], n_storms: int = 3) -> np.ndarray:
    """Rows of all 4 NbS states for the ``n_storms`` test storms with the largest
    simulated baseline flood volume."""
    test_idx = np.asarray(data["splits"]["test_indices"])
    sids, types = np.asarray(data["storm_ids"]), np.asarray(data["nbs_types"]).astype(str)
    base = [i for i in test_idx if types[i] == "baseline"]
    vols = {int(sids[i]): float(data["Y"][i].sum()) for i in base}
    worst = sorted(vols, key=vols.get, reverse=True)[:n_storms]
    rows = [int(i) for s in worst for n in NBS_ORDER for i in test_idx if sids[i] == s and types[i] == n]
    return np.asarray(rows, dtype=np.int64)


def _integrated_gradients(wrapper: nn.Module, x: torch.Tensor, n_steps: int) -> tuple[np.ndarray, float]:
    ig = IntegratedGradients(wrapper)
    attr, delta = ig.attribute(x, baselines=torch.zeros_like(x), n_steps=n_steps, internal_batch_size=8,
                               return_convergence_delta=True)
    return attr.detach().cpu().numpy()[0], float(delta.abs().item())


def channel_importance(attr: np.ndarray) -> np.ndarray:
    """Percent share of total ``|attribution|`` per channel for (S, 9, H, W) maps."""
    per_ch = np.abs(attr).sum(axis=(0, 2, 3))
    return 100.0 * per_ch / max(per_ch.sum(), 1e-12)


def run_xai(config: dict[str, Any], smoke_test: bool = False, device: str = "auto") -> pd.DataFrame:
    """Attribute both models on the selected scenarios and save the CSV and maps."""
    set_seed(int(config["seed"]))
    dev = resolve_device(device)
    models_dir, metrics_dir = Path(config["paths"]["models"]), Path(config["paths"]["metrics"])
    n_steps = 8 if smoke_test else 32
    data = load_processed_data(config)
    rows = select_scenarios(data)
    model, ckpt = load_diffusion_checkpoint(models_dir / "diffusion_phys.pt", dev)
    for p in model.parameters():
        p.requires_grad_(False)
    norm_stats, y_scale = ckpt["norm_stats"], float(ckpt["norm_stats"]["y_scale"])

    unet = None
    unet_path = models_dir / "unet_baseline.pt"
    if unet_path.is_file():
        uck = torch.load(unet_path, map_location=dev, weights_only=True)
        unet = DeterministicFloodUNet(**uck["model_kwargs"]).to(dev).eval()
        unet.load_state_dict(uck["model_state"])
        for p in unet.parameters():
            p.requires_grad_(False)
    else:
        logger.warning("unet_baseline.pt not found; skipping the U-Net comparison")

    gen = torch.Generator(device="cpu").manual_seed(NOISE_SEED)
    noise = torch.randn((1, 1) + data["Y"].shape[-2:], generator=gen)
    ab = model.alphas_cumprod[XAI_TIMESTEP].cpu()
    attrs, attrs_unet, deltas, volumes = [], [], [], []
    for r in rows:
        x = torch.from_numpy(np.asarray(normalize_x(data["X"][r:r + 1], norm_stats), dtype=np.float32)).to(dev)
        y_scaled = torch.from_numpy(data["Y"][r:r + 1] / y_scale)
        y_t = (ab.sqrt() * y_scaled + (1 - ab).sqrt() * noise).float().to(dev)
        wrapper = DiffusionVolumeWrapper(model, y_t, y_scale).to(dev)
        a, d = _integrated_gradients(wrapper, x, n_steps)
        attrs.append(a)
        deltas.append(d)
        with torch.no_grad():
            volumes.append(float(wrapper(x)))
        if unet is not None:
            attrs_unet.append(_integrated_gradients(UNetVolumeWrapper(unet), x, n_steps)[0])
    attr = np.stack(attrs).astype(np.float32)
    imp = channel_importance(attr)
    df = pd.DataFrame({"channel_idx": np.arange(len(CHANNEL_NAMES)), "channel_name": list(CHANNEL_NAMES),
                       "importance_pct": imp})
    if attrs_unet:
        df["importance_pct_unet"] = channel_importance(np.stack(attrs_unet))
    df.to_csv(metrics_dir / "xai_channel_importance.csv", index=False, encoding="utf-8")
    np.savez_compressed(
        metrics_dir / "xai_maps.npz", attributions=attr, spatial_attribution=attr.sum(axis=1),
        attributions_unet=np.stack(attrs_unet).astype(np.float32) if attrs_unet else np.zeros(0, np.float32),
        sample_indices=rows, storm_ids=np.asarray(data["storm_ids"])[rows],
        nbs_types=np.asarray(data["nbs_types"])[rows].astype(str), dem=data["X"][rows[0], 0],
        predicted_volume=np.asarray(volumes), convergence_delta=np.asarray(deltas),
        timestep=np.int64(XAI_TIMESTEP), ig_steps=np.int64(n_steps))
    logger.info("IG on %d scenarios (%d steps); max |convergence delta| %.4g of volume %.1f", len(rows), n_steps,
                max(deltas), float(np.mean(volumes)))
    return df


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Block B7: Integrated Gradients channel attribution.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--smoke-test", action="store_true", help="8 IG steps instead of 32.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(run_xai(load_config(args.config, smoke=args.smoke_test), smoke_test=args.smoke_test, device=args.device).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
