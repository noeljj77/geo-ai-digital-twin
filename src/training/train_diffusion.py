"""Block B4: train the conditional diffusion twin (physics-guided or standard ablation).

Run: ``python -m src.training.train_diffusion [--smoke-test] [--use-physics-loss | --no-physics-loss]
[--device auto|cpu|cuda]``

Loss is ``MSE(eps_hat, eps)`` (standard) or ``MSE(eps_hat, eps) + phys_loss`` (physics-guided).
The best checkpoint is selected on a fixed-noise validation ``eps`` MSE, which is the same
criterion for both variants so the ablation compares like with like.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import FloodDigitalTwinDataset, compute_and_save_norm_stats, load_processed_data, make_loader
from src.data.hydro_simulator import resolve_device
from src.evaluation.metrics import compute_flood_metrics
from src.models.diffusion_twin import ConditionalFloodDiffusion, build_diffusion_model
from src.training.physics_loss import RIDGE_DRY_TOL_M, PhysicsConsistencyLoss, ridge_mask
from src.utils.seed import DEFAULT_CONFIG_PATH, load_config, set_seed

logger = logging.getLogger(__name__)

EVAL_CHUNK_SIZE: int = 40
TIMING_REPEATS: int = 3


def variant_name(use_physics_loss: bool) -> str:
    """``"diffusion_phys"`` or ``"diffusion_std"`` (checkpoint / metrics file stem)."""
    return "diffusion_phys" if use_physics_loss else "diffusion_std"


def diffusion_step_loss(model: ConditionalFloodDiffusion, batch: dict[str, Any], y_scale: float,
                        phys: PhysicsConsistencyLoss | None, device: torch.device,
                        generator: torch.Generator | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    """One denoising objective evaluation on a batch.

    Args:
        model: Diffusion twin.
        batch: Loader batch with ``x``, ``x_raw`` and ``y`` (metres).
        y_scale: Target scale.
        phys: Physics loss, or ``None`` for the standard objective.
        device: Compute device.
        generator: Optional CPU generator for reproducible noise / timesteps.

    Returns:
        ``(total_loss, parts)`` where ``parts`` holds float logs of each term.
    """
    x = batch["x"].to(device, non_blocking=True)
    x_raw = batch["x_raw"].to(device, non_blocking=True)
    y_m = batch["y"].to(device, non_blocking=True)
    b = y_m.shape[0]
    if generator is None:
        noise = torch.randn_like(y_m)
        t = torch.randint(0, model.num_train_timesteps, (b,), device=device)
    else:
        noise = torch.randn(y_m.shape, generator=generator).to(device)
        t = torch.randint(0, model.num_train_timesteps, (b,), generator=generator).to(device)
    y_t = model.add_noise(y_m / y_scale, noise, t)
    eps_hat = model(y_t, t, x)
    mse = F.mse_loss(eps_hat, noise)
    parts = {"mse": float(mse.detach())}
    total = mse
    if phys is not None:
        phys_total, terms = phys(y_t, eps_hat, t, model.alphas_cumprod, y_scale, y_m, x_raw)
        total = mse + phys_total
        parts["phys"] = float(phys_total.detach())
        parts.update({k: float(v.detach()) for k, v in terms.items()})
    return total, parts


@torch.no_grad()
def _validate(model: ConditionalFloodDiffusion, loader: DataLoader, y_scale: float,
              phys: PhysicsConsistencyLoss, device: torch.device, seed: int) -> dict[str, float]:
    """Fixed-noise validation: identical noise and timesteps every epoch."""
    model.eval()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    sums: dict[str, float] = {}
    count = 0
    for batch in loader:
        _, parts = diffusion_step_loss(model, batch, y_scale, phys, device, generator=gen)
        n = batch["y"].shape[0]
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v * n
        count += n
    return {k: v / max(count, 1) for k, v in sums.items()}


@torch.no_grad()
def predict_ensembles(model: ConditionalFloodDiffusion, loader: DataLoader, y_scale: float, n_samples: int,
                      num_steps: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ensembles for every sample of ``loader``. All NbS strategies of a storm share the
    same initial noise (seed ``seed + storm_id``), so counterfactual differences are paired.

    Returns:
        ``(ens (N, M, 1, H, W), true (N, 1, H, W), x_raw (N, 9, H, W), indices (N,))``.
    """
    ens, trues, raws, idxs = [], [], [], []
    for batch in loader:
        seeds = [seed + int(s) for s in batch["storm_id"]]
        ens.append(model.sample_ensemble(batch["x"], y_scale, n_samples=n_samples, num_steps=num_steps,
                                         seed=seeds, chunk_size=EVAL_CHUNK_SIZE).numpy())
        trues.append(batch["y"].numpy())
        raws.append(batch["x_raw"].numpy())
        idxs.append(batch["index"].numpy())
    return np.concatenate(ens), np.concatenate(trues), np.concatenate(raws), np.concatenate(idxs)


def measure_sampling_ms(model: ConditionalFloodDiffusion, x_norm: torch.Tensor, y_scale: float, n_samples: int,
                        num_steps: int, repeats: int = TIMING_REPEATS) -> float:
    """Mean wall time (ms) to generate ``n_samples`` members for ONE scenario, after warm-up."""
    x1 = x_norm[:1]
    dev = model.device
    model.sample_ensemble(x1, y_scale, n_samples=n_samples, num_steps=num_steps, seed=0,
                          chunk_size=EVAL_CHUNK_SIZE)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for r in range(repeats):
        model.sample_ensemble(x1, y_scale, n_samples=n_samples, num_steps=num_steps, seed=r + 1,
                              chunk_size=EVAL_CHUNK_SIZE)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return (time.perf_counter() - t0) * 1000.0 / repeats


def physics_diagnostics(depth_m: np.ndarray, true_m: np.ndarray, x_raw: np.ndarray,
                        phys: PhysicsConsistencyLoss) -> dict[str, float]:
    """Unweighted physics residuals (all weights 1) of a depth field vs. the truth, plus
    the fraction of ridge cells wetter than the 0.02 m tolerance."""
    pred_t, true_t, raw_t = (torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
                             for a in (depth_m, true_m, x_raw))
    _, terms = phys.residuals(pred_t, true_t, raw_t, torch.ones(pred_t.shape[0]))
    ridge = ridge_mask(raw_t, phys.hand_ridge_thresh_m, phys.slope_ridge_thresh).bool()
    wet_ridge = (pred_t > RIDGE_DRY_TOL_M) & ridge
    out = {k: float(v) for k, v in terms.items()}
    out["ridge_wet_frac"] = float(wet_ridge.sum()) / max(float(ridge.sum()), 1.0)
    return out


def train_diffusion(config: dict[str, Any], smoke_test: bool = False, use_physics_loss: bool = True,
                    device: str = "auto") -> dict[str, Any]:
    """Train one diffusion variant, keep the best validation checkpoint, evaluate the
    test-set ensemble mean and write ``<variant>.pt`` and ``<variant>_test_metrics.json``."""
    seed = int(config["seed"])
    set_seed(seed)
    dev = resolve_device(device)
    tcfg, dcfg = config["training"], config["diffusion"]
    epochs = int(tcfg["diffusion_epochs_smoke" if smoke_test else "diffusion_epochs_full"])
    num_steps = int(dcfg["ddim_steps_smoke" if smoke_test else "ddim_steps_full"])
    n_members = int(dcfg["ensemble_size_smoke" if smoke_test else "ensemble_size_full"])
    name = variant_name(use_physics_loss)
    models_dir, metrics_dir = Path(config["paths"]["models"]), Path(config["paths"]["metrics"])

    data = load_processed_data(config)
    X, Y, splits = data["X"], data["Y"], data["splits"]
    train_idx = np.asarray(splits["train_indices"])
    norm_stats = compute_and_save_norm_stats(X[train_idx], Y[train_idx], models_dir / "norm_stats.json")
    y_scale = float(norm_stats["y_scale"])

    def subset(split: str, augment: bool) -> FloodDigitalTwinDataset:
        return FloodDigitalTwinDataset(X, Y, splits[f"{split}_indices"], data["storm_ids"], data["nbs_types"],
                                       norm_stats, augment=augment)

    bs = int(tcfg["batch_size"])
    train_loader = make_loader(subset("train", True), bs, shuffle=True, seed=seed)
    val_loader = make_loader(subset("val", False), bs, shuffle=False)
    test_loader = make_loader(subset("test", False), bs, shuffle=False)

    model = build_diffusion_model(config).to(dev)
    phys_metric = PhysicsConsistencyLoss.from_config(config)
    phys_train = phys_metric if use_physics_loss else None
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr_diffusion"]),
                            weight_decay=float(tcfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ckpt_path = models_dir / f"{name}.pt"
    best_val, best_epoch, history = float("inf"), -1, []
    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        sums: dict[str, float] = {}
        seen = 0
        for batch in train_loader:
            loss, parts = diffusion_step_loss(model, batch, y_scale, phys_train, dev)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            n = batch["y"].shape[0]
            parts["total"] = float(loss.detach())
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v * n
            seen += n
        sched.step()
        train_parts = {f"train_{k}": v / max(seen, 1) for k, v in sums.items()}
        val_parts = {f"val_{k}": v for k, v in _validate(model, val_loader, y_scale, phys_metric, dev,
                                                         seed + 1).items()}
        record = {"epoch": epoch, **train_parts, **val_parts}
        history.append(record)
        logger.info("%s epoch %3d/%d  train_total=%.5f  train_mse=%.5f  val_mse=%.5f  val_phys=%.5f", name, epoch,
                    epochs, record["train_total"], record["train_mse"], record["val_mse"], record["val_phys"])
        if record["val_mse"] < best_val:
            best_val, best_epoch = record["val_mse"], epoch
            torch.save({"model_state": model.state_dict(), "unet_kwargs": model.unet_kwargs,
                        "num_train_timesteps": model.num_train_timesteps, "epoch": epoch, "val_mse": best_val,
                        "use_physics_loss": use_physics_loss, "norm_stats": norm_stats, "config": config,
                        "smoke_test": smoke_test}, ckpt_path)
    train_time_s = time.perf_counter() - t_start

    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    t_eval = time.perf_counter()
    ens, true, x_raw, _ = predict_ensembles(model, test_loader, y_scale, n_members, num_steps, seed)
    test_ensemble_total_s = time.perf_counter() - t_eval
    ens_mean = ens.mean(axis=1)
    metrics: dict[str, Any] = compute_flood_metrics(ens_mean, true)
    sample_x = next(iter(test_loader))["x"]
    metrics.update({
        "model": name,
        "use_physics_loss": use_physics_loss,
        "avg_ensemble_inference_ms": measure_sampling_ms(model, sample_x, y_scale, n_members, num_steps),
        "single_sample_inference_ms": measure_sampling_ms(model, sample_x, y_scale, 1, num_steps),
        "test_ensemble_total_s": test_ensemble_total_s,
        "ensemble_size": n_members,
        "ddim_steps": num_steps,
        "ens_std_mean_m": float(ens.std(axis=1).mean()),
        "physics_pred_mean": physics_diagnostics(ens_mean, true, x_raw, phys_metric),
        "physics_true": physics_diagnostics(true, true, x_raw, phys_metric),
        "best_epoch": best_epoch,
        "best_val_mse": best_val,
        "epochs": epochs,
        "n_test_samples": int(len(true)),
        "train_time_s": train_time_s,
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "y_scale": y_scale,
        "device": str(dev),
        "smoke_test": smoke_test,
        "history": history,
    })
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / f"{name}_test_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("Saved %s and %s_test_metrics.json", ckpt_path, name)
    return metrics


def load_diffusion_checkpoint(path: str | Path, device: str | torch.device = "cpu"
                              ) -> tuple[ConditionalFloodDiffusion, dict[str, Any]]:
    """Rebuild a trained diffusion twin and return ``(model.eval(), checkpoint)``."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    model = ConditionalFloodDiffusion(num_train_timesteps=int(ckpt["num_train_timesteps"]),
                                      unet_kwargs=ckpt["unet_kwargs"])
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Block B4: train the conditional diffusion twin.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--smoke-test", action="store_true", help="2 epochs, 8 DDIM steps, 4 members.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--use-physics-loss", dest="use_physics_loss", action="store_true",
                       help="MSE + physics residuals (default); writes diffusion_phys.*")
    group.add_argument("--no-physics-loss", dest="use_physics_loss", action="store_false",
                       help="Standard MSE ablation; writes diffusion_std.*")
    parser.set_defaults(use_physics_loss=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    metrics = train_diffusion(load_config(args.config, smoke=args.smoke_test), smoke_test=args.smoke_test,
                              use_physics_loss=args.use_physics_loss, device=args.device)
    keys = ("rmse_all", "rmse_wet", "mae_wet", "csi_01", "iou_01", "csi_03", "iou_03", "volume_bias_pct",
            "avg_ensemble_inference_ms", "single_sample_inference_ms", "ens_std_mean_m", "best_epoch",
            "train_time_s")
    for k in keys:
        print(f"{k:>26}: {metrics[k]:.4f}" if isinstance(metrics[k], float) else f"{k:>26}: {metrics[k]}")


if __name__ == "__main__":
    main()
