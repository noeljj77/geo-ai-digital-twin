"""Block B3: train and evaluate the deterministic U-Net baseline.

Run: ``python -m src.training.train_unet [--smoke-test] [--device auto|cpu|cuda]``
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
from torch.utils.data import DataLoader

from src.data.dataset import (FloodDigitalTwinDataset, compute_and_save_norm_stats, load_processed_data,
                              make_loader)
from src.data.hydro_simulator import resolve_device
from src.evaluation.metrics import compute_flood_metrics
from src.models.unet_baseline import DeterministicFloodUNet
from src.utils.seed import DEFAULT_CONFIG_PATH, load_config, set_seed

logger = logging.getLogger(__name__)

WET_THRESHOLD_M: float = 0.05
WET_WEIGHT: float = 2.0
MODEL_KWARGS: dict[str, Any] = {"in_channels": 9, "out_channels": 1, "channels": (32, 64, 128, 256)}


def unet_loss(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``L1(pred, y) + 2.0 * wet_cell_L1`` with ``wet_mask = (y > 0.05)``."""
    abs_err = (pred - y).abs()
    wet = (y > WET_THRESHOLD_M).float()
    return abs_err.mean() + WET_WEIGHT * (abs_err * wet).sum() / (wet.sum() + 1e-6)


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(pred_m, true_m, indices)`` for every sample of ``loader``."""
    model.eval()
    preds, trues, idxs = [], [], []
    for batch in loader:
        preds.append(model(batch["x"].to(device)).cpu().numpy())
        trues.append(batch["y"].numpy())
        idxs.append(batch["index"].numpy())
    return np.concatenate(preds), np.concatenate(trues), np.concatenate(idxs)


@torch.no_grad()
def measure_inference_ms(model: torch.nn.Module, x: torch.Tensor, device: torch.device, repeats: int = 20) -> float:
    """Mean single-sample forward latency (ms) after warm-up."""
    model.eval()
    x = x[:1].to(device)
    for _ in range(3):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(repeats):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) * 1000.0 / repeats


def _evaluate_loss(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            x, y = batch["x"].to(device), batch["y"].to(device)
            total += float(unet_loss(model(x), y)) * x.shape[0]
            count += x.shape[0]
    return total / max(count, 1)


def train_unet(config: dict[str, Any], smoke_test: bool = False, device: str = "auto") -> dict[str, Any]:
    """Train the U-Net on the train split, keep the best validation checkpoint, then
    evaluate it on the test split. Writes ``norm_stats.json``, ``unet_baseline.pt`` and
    ``unet_test_metrics.json``; returns the test-metrics dictionary."""
    seed = int(config["seed"])
    set_seed(seed)
    dev = resolve_device(device)
    tcfg = config["training"]
    epochs = int(tcfg["unet_epochs_smoke" if smoke_test else "unet_epochs_full"])
    models_dir, metrics_dir = Path(config["paths"]["models"]), Path(config["paths"]["metrics"])

    data = load_processed_data(config)
    X, Y, splits = data["X"], data["Y"], data["splits"]
    train_idx = np.asarray(splits["train_indices"])
    norm_stats = compute_and_save_norm_stats(X[train_idx], Y[train_idx], models_dir / "norm_stats.json")

    def subset(name: str, augment: bool) -> FloodDigitalTwinDataset:
        return FloodDigitalTwinDataset(X, Y, splits[f"{name}_indices"], data["storm_ids"], data["nbs_types"],
                                       norm_stats, augment=augment)

    bs = int(tcfg["batch_size"])
    train_loader = make_loader(subset("train", True), bs, shuffle=True, seed=seed)
    val_loader = make_loader(subset("val", False), bs, shuffle=False)
    test_loader = make_loader(subset("test", False), bs, shuffle=False)

    model = DeterministicFloodUNet(**MODEL_KWARGS).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr_unet"]), weight_decay=float(tcfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ckpt_path = models_dir / "unet_baseline.pt"
    best_val, best_epoch, history = float("inf"), -1, []
    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for batch in train_loader:
            x, y = batch["x"].to(dev, non_blocking=True), batch["y"].to(dev, non_blocking=True)
            loss = unet_loss(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            running += float(loss) * x.shape[0]
            seen += x.shape[0]
        sched.step()
        train_loss = running / max(seen, 1)
        val_loss = _evaluate_loss(model, val_loader, dev)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        logger.info("epoch %3d/%d  train_loss=%.5f  val_loss=%.5f", epoch, epochs, train_loss, val_loss)
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            torch.save({"model_state": model.state_dict(), "model_kwargs": MODEL_KWARGS, "epoch": epoch,
                        "val_loss": val_loss, "norm_stats": norm_stats, "config": config,
                        "smoke_test": smoke_test}, ckpt_path)
    train_time_s = time.perf_counter() - t_start

    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    pred, true, _ = predict(model, test_loader, dev)
    metrics = compute_flood_metrics(pred, true)
    sample_x = next(iter(test_loader))["x"]
    metrics.update({
        "model": "deterministic_unet",
        "avg_inference_ms": measure_inference_ms(model, sample_x, dev),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "epochs": epochs,
        "n_test_samples": int(len(true)),
        "train_time_s": train_time_s,
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "device": str(dev),
        "smoke_test": smoke_test,
        "history": history,
    })
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / "unet_test_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("Saved %s and unet_test_metrics.json", ckpt_path)
    return metrics


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Block B3: train the deterministic U-Net baseline.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--smoke-test", action="store_true", help="2 epochs.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    metrics = train_unet(load_config(args.config, smoke=args.smoke_test), smoke_test=args.smoke_test, device=args.device)
    keys = ("rmse_all", "rmse_wet", "mae_wet", "csi_01", "iou_01", "csi_03", "iou_03", "volume_bias_pct",
            "avg_inference_ms", "best_epoch", "train_time_s")
    for k in keys:
        print(f"{k:>16}: {metrics[k]:.4f}" if isinstance(metrics[k], float) else f"{k:>16}: {metrics[k]}")


if __name__ == "__main__":
    main()
