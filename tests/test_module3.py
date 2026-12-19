"""Module 3 (Block B3) tests: normalization, dataset, metrics, U-Net and smoke training."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.data.dataset import (FloodDigitalTwinDataset, compute_and_save_norm_stats, denormalize_x,
                              load_norm_stats, load_processed_data, normalize_x)
from src.evaluation.metrics import compute_flood_metrics
from src.models.unet_baseline import DeterministicFloodUNet
from src.utils.seed import PROJECT_ROOT, load_config

GRID = 128


def _run(module: str, cfg_path: Path) -> None:
    proc = subprocess.run([sys.executable, "-m", module, "--smoke-test", "--device", "auto", "--config", str(cfg_path)],
                          cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=900)
    assert proc.returncode == 0, f"{module} failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> dict:
    base = tmp_path_factory.mktemp("m3")
    cfg = copy.deepcopy(load_config(PROJECT_ROOT / "config.yaml"))
    for key in cfg["paths"]:
        cfg["paths"][key] = str(base / key)
    cfg["data"]["num_storms_smoke"] = 6
    cfg.pop("project_root", None)
    cfg_path = base / "config.yaml"
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh)
    _run("src.data.build_dataset", cfg_path)
    _run("src.training.train_unet", cfg_path)
    cfg = load_config(cfg_path)
    return {"cfg": cfg, "data": load_processed_data(cfg)}


def test_norm_stats_train_only(env: dict) -> None:
    cfg, data = env["cfg"], env["data"]
    stats = load_norm_stats(Path(cfg["paths"]["models"]) / "norm_stats.json")
    tr = np.asarray(data["splits"]["train_indices"])
    X_tr, Y_tr = data["X"][tr], data["Y"][tr]
    assert stats["num_train_samples"] == len(tr)
    for c in range(9):
        if c == 5:
            assert stats["mean"][c] == 0.0 and stats["std"][c] == 1.0
            continue
        assert np.isclose(stats["mean"][c], X_tr[:, c].astype(np.float64).mean(), rtol=1e-6, atol=1e-8)
        assert np.isclose(stats["std"][c], max(X_tr[:, c].astype(np.float64).std(), 1e-6), rtol=1e-6)
    assert stats["y_scale"] == pytest.approx(max(float(np.percentile(Y_tr, 99.5)), 1.0))
    # Statistics over all splits differ: val/test did not leak into the training stats.
    leak = compute_and_save_norm_stats(data["X"], data["Y"], Path(cfg["paths"]["metrics"]) / "leak.json")
    assert not np.allclose(leak["mean"], stats["mean"])


def test_normalize_roundtrip(env: dict) -> None:
    stats = load_norm_stats(Path(env["cfg"]["paths"]["models"]) / "norm_stats.json")
    x = env["data"]["X"][:3]
    xn = normalize_x(x, stats)
    assert np.allclose(denormalize_x(xn, stats), x, atol=1e-4)
    assert np.array_equal(xn[:, 5], x[:, 5])  # nbs_mask stays raw
    xt = torch.from_numpy(x)
    assert torch.allclose(denormalize_x(normalize_x(xt, stats), stats), xt, atol=1e-4)
    assert np.allclose(normalize_x(xt, stats).numpy(), xn, atol=1e-5)


def test_dataset_items_and_augmentation(env: dict) -> None:
    data = env["data"]
    stats = load_norm_stats(Path(env["cfg"]["paths"]["models"]) / "norm_stats.json")
    idx = data["splits"]["train_indices"]
    ds = FloodDigitalTwinDataset(data["X"], data["Y"], idx, data["storm_ids"], data["nbs_types"], stats)
    item = ds[0]
    assert set(item) == {"x", "y", "x_raw", "storm_id", "nbs_type", "index"}
    assert item["x"].shape == (9, GRID, GRID) and item["y"].shape == (1, GRID, GRID)
    assert item["x"].dtype == torch.float32 and item["index"] == idx[0]
    assert torch.allclose(item["x"], normalize_x(item["x_raw"], stats))
    assert torch.equal(item["y"], torch.from_numpy(data["Y"][idx[0]]))

    aug = FloodDigitalTwinDataset(data["X"], data["Y"], idx, data["storm_ids"], data["nbs_types"], stats, augment=True)
    torch.manual_seed(5)
    seen_non_identity = False
    for _ in range(8):
        a = aug[1]
        x0 = torch.from_numpy(data["X"][idx[1]])
        y0 = torch.from_numpy(data["Y"][idx[1]])
        matched = False
        for k in range(4):
            for fh in (False, True):
                for fv in (False, True):
                    def tf(t: torch.Tensor) -> torch.Tensor:
                        t = torch.rot90(t, k, dims=(-2, -1))
                        t = t.flip(-1) if fh else t
                        return t.flip(-2) if fv else t
                    if torch.equal(tf(x0), a["x_raw"]):
                        matched = matched or torch.equal(tf(y0), a["y"])
        assert matched, "x_raw and y were not transformed identically"
        seen_non_identity |= not torch.equal(a["x_raw"], x0)
    assert seen_non_identity


def test_unet_forward() -> None:
    model = DeterministicFloodUNet()
    x = torch.randn(2, 9, GRID, GRID)
    out = model(x)
    assert out.shape == (2, 1, GRID, GRID) and (out >= 0.0).all() and torch.isfinite(out).all()
    out.mean().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_metrics_exact_values() -> None:
    true = np.array([[0.0, 0.2], [0.5, 0.0]])
    pred = np.array([[0.0, 0.2], [0.3, 0.3]])
    m = compute_flood_metrics(pred, true)
    assert m["rmse_all"] == pytest.approx(np.sqrt(0.13 / 4))
    assert m["rmse_wet"] == pytest.approx(np.sqrt(0.13 / 3))
    assert m["mae_wet"] == pytest.approx(0.5 / 3)
    assert m["csi_01"] == pytest.approx(2 / 3) and m["iou_01"] == pytest.approx(2 / 3)
    assert m["csi_03"] == pytest.approx(0.0) and m["iou_03"] == pytest.approx(0.0)
    assert m["volume_bias_pct"] == pytest.approx(100 * 0.1 / 0.7, rel=1e-6)
    # Pooled CSI vs per-sample-mean IoU differ on a two-sample batch.
    t2 = np.array([[1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]).reshape(2, 1, 2, 2)
    p2 = np.array([[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]]).reshape(2, 1, 2, 2)
    m2 = compute_flood_metrics(p2, t2)
    assert m2["csi_01"] == pytest.approx(0.75) and m2["iou_01"] == pytest.approx(0.5)
    perfect = compute_flood_metrics(true, true)
    assert perfect["rmse_all"] == 0.0 and perfect["csi_01"] == 1.0 and perfect["volume_bias_pct"] == 0.0


def test_smoke_training_artifacts(env: dict) -> None:
    cfg = env["cfg"]
    ckpt_path = Path(cfg["paths"]["models"]) / "unet_baseline.pt"
    metrics_path = Path(cfg["paths"]["metrics"]) / "unet_test_metrics.json"
    assert ckpt_path.is_file() and metrics_path.is_file()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert {"model_state", "model_kwargs", "epoch", "val_loss", "norm_stats", "config"} <= set(ckpt)
    model = DeterministicFloodUNet(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state"])
    with metrics_path.open("r", encoding="utf-8") as fh:
        m = json.load(fh)
    for key in ("rmse_all", "rmse_wet", "mae_wet", "csi_01", "iou_01", "csi_03", "iou_03", "volume_bias_pct",
                "avg_inference_ms"):
        assert np.isfinite(m[key]), key
    assert m["avg_inference_ms"] > 0.0 and m["epochs"] == cfg["training"]["unet_epochs_smoke"]
    assert 0.0 <= m["csi_01"] <= 1.0 and m["n_test_samples"] == len(env["data"]["splits"]["test_indices"])
