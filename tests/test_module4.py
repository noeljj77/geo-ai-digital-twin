"""Module 4 (Block B4) tests: physics loss, diffusion twin sampling and smoke training."""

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

from src.models.diffusion_twin import ConditionalFloodDiffusion
from src.training.physics_loss import PhysicsConsistencyLoss, recover_y0_m
from src.training.train_diffusion import load_diffusion_checkpoint
from src.utils.seed import PROJECT_ROOT, load_config, set_seed

GRID = 128
Y_SCALE = 2.5


def _run(module: str, cfg_path: Path, *extra: str) -> None:
    cmd = [sys.executable, "-m", module, "--smoke-test", "--device", "auto", "--config", str(cfg_path), *extra]
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=900)
    assert proc.returncode == 0, f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> dict:
    base = tmp_path_factory.mktemp("m4")
    cfg = copy.deepcopy(load_config(PROJECT_ROOT / "config.yaml"))
    for key in cfg["paths"]:
        cfg["paths"][key] = str(base / key)
    cfg["data"]["num_storms_smoke"] = 6
    cfg.pop("project_root", None)
    cfg_path = base / "config.yaml"
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh)
    _run("src.data.build_dataset", cfg_path)
    _run("src.training.train_diffusion", cfg_path, "--use-physics-loss")
    _run("src.training.train_diffusion", cfg_path, "--no-physics-loss")
    return {"cfg": load_config(cfg_path)}


def _synthetic_case(b: int = 4) -> dict[str, torch.Tensor]:
    """Valley water, a dry steep ridge block (hand 10 m, slope 0.1) and exact noise."""
    gen = torch.Generator().manual_seed(0)
    x_raw = torch.zeros(b, 9, GRID, GRID)
    x_raw[:, 2, :, 96:] = 10.0
    x_raw[:, 1, :, 96:] = 0.1
    y_true = torch.zeros(b, 1, GRID, GRID)
    y_true[:, :, 20:100, 10:80] = torch.rand(b, 1, 80, 70, generator=gen) * 1.5
    noise = torch.randn(b, 1, GRID, GRID, generator=gen)
    return {"x_raw": x_raw, "y_true": y_true, "noise": noise}


def _loss_at(phys: PhysicsConsistencyLoss, case: dict[str, torch.Tensor], y_hat_m: torch.Tensor,
             t: torch.Tensor, ab_all: torch.Tensor) -> tuple[float, dict[str, float]]:
    """Physics loss when the network predicts the noise that maps exactly to ``y_hat_m``."""
    ab = ab_all[t].view(-1, 1, 1, 1)
    y_t = torch.sqrt(ab) * case["y_true"] / Y_SCALE + torch.sqrt(1 - ab) * case["noise"]
    # eps_hat chosen so that the recovered y0 equals y_hat_m.
    eps_hat = (y_t - torch.sqrt(ab + 1e-8) * y_hat_m / Y_SCALE) / torch.sqrt(1 - ab)
    total, terms = phys(y_t, eps_hat, t, ab_all, Y_SCALE, case["y_true"], case["x_raw"])
    return float(total), {k: float(v) for k, v in terms.items()}


def test_physics_loss_zero_on_truth_and_increases() -> None:
    model = ConditionalFloodDiffusion()
    ab_all = model.alphas_cumprod
    phys = PhysicsConsistencyLoss()
    case = _synthetic_case()
    t = torch.tensor([10, 100, 300, 550])

    # Exact ground-truth noise recovers the truth: every residual is ~0.
    ab = ab_all[t].view(-1, 1, 1, 1)
    y_t = torch.sqrt(ab) * case["y_true"] / Y_SCALE + torch.sqrt(1 - ab) * case["noise"]
    y0 = recover_y0_m(y_t, case["noise"], ab_all[t], Y_SCALE)
    assert torch.allclose(y0, case["y_true"], atol=1e-4)
    total0, terms0 = phys(y_t, case["noise"], t, ab_all, Y_SCALE, case["y_true"], case["x_raw"])
    assert float(total0) < 1e-6 and all(v < 1e-6 for v in terms0.values())

    neg = case["y_true"].clone()
    neg[:, :, 0:10, 0:10] = -0.5
    total_neg, terms_neg = _loss_at(phys, case, neg, t, ab_all)
    assert terms_neg["loss_nonneg"] > 1e-4 and total_neg > float(total0)

    ridge_wet = case["y_true"].clone()
    ridge_wet[:, :, 40:80, 100:120] = 0.6
    total_r, terms_r = _loss_at(phys, case, ridge_wet, t, ab_all)
    assert terms_r["loss_topo"] > 1e-3 and terms_r["loss_volume"] > 0.0 and total_r > float(total0)
    # More ridge water -> strictly larger topographic residual.
    ridge_wetter = ridge_wet.clone()
    ridge_wetter[:, :, 40:80, 100:120] = 1.2
    assert _loss_at(phys, case, ridge_wetter, t, ab_all)[1]["loss_topo"] > terms_r["loss_topo"]


def test_physics_loss_ignores_high_noise_timesteps() -> None:
    model = ConditionalFloodDiffusion()
    phys = PhysicsConsistencyLoss(physics_max_t=600)
    case = _synthetic_case(2)
    bad = case["y_true"] - 1.0
    total, _ = _loss_at(phys, case, bad, torch.tensor([700, 999]), model.alphas_cumprod)
    assert total == 0.0
    total_low, _ = _loss_at(phys, case, bad, torch.tensor([50, 700]), model.alphas_cumprod)
    assert total_low > 0.0


def test_predict_y0_and_gradients() -> None:
    torch.manual_seed(0)
    model = ConditionalFloodDiffusion()
    case = _synthetic_case(2)
    t = torch.tensor([5, 400])
    y_t = model.add_noise(case["y_true"] / Y_SCALE, case["noise"], t)
    y0 = model.predict_y0_from_eps(y_t, case["noise"], t, Y_SCALE)
    assert torch.allclose(y0, case["y_true"], atol=1e-4)
    x_norm = torch.randn(2, 9, GRID, GRID)
    eps_hat = model(y_t, t, x_norm)
    assert eps_hat.shape == (2, 1, GRID, GRID)
    total, _ = PhysicsConsistencyLoss()(y_t, eps_hat, t, model.alphas_cumprod, Y_SCALE, case["y_true"],
                                        case["x_raw"])
    (torch.nn.functional.mse_loss(eps_hat, case["noise"]) + total).backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_sample_ensemble_shape_and_determinism() -> None:
    torch.manual_seed(0)
    model = ConditionalFloodDiffusion()
    x_norm = torch.randn(2, 9, GRID, GRID)
    ens = model.sample_ensemble(x_norm, Y_SCALE, n_samples=3, num_steps=2, seed=7, chunk_size=4)
    assert ens.shape == (2, 3, 1, GRID, GRID)
    assert torch.isfinite(ens).all() and (ens >= 0.0).all()
    again = model.sample_ensemble(x_norm, Y_SCALE, n_samples=3, num_steps=2, seed=7, chunk_size=6)
    assert torch.allclose(ens, again, atol=1e-5), "results depend on chunk size"
    other = model.sample_ensemble(x_norm, Y_SCALE, n_samples=3, num_steps=2, seed=8, chunk_size=6)
    assert not torch.allclose(ens, other)
    assert not torch.allclose(ens[:, 0], ens[:, 1]), "ensemble members are identical"
    same_x = x_norm[:1].repeat(2, 1, 1, 1)
    paired = model.sample_ensemble(same_x, Y_SCALE, n_samples=2, num_steps=2, seed=[7, 7])
    assert torch.allclose(paired[0], paired[1], atol=1e-5), "equal seeds must give paired members"
    unpaired = model.sample_ensemble(same_x, Y_SCALE, n_samples=2, num_steps=2, seed=[7, 8])
    assert not torch.allclose(unpaired[0], unpaired[1])


def test_training_step_is_repeatable() -> None:
    def run() -> torch.Tensor:
        set_seed(0)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = ConditionalFloodDiffusion().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for _ in range(3):
            y, x = torch.randn(2, 1, GRID, GRID, device=dev), torch.randn(2, 9, GRID, GRID, device=dev)
            loss = model(y, torch.tensor([10, 500], device=dev), x).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return torch.cat([p.detach().flatten() for p in model.parameters()]).cpu()

    assert torch.equal(run(), run())


@pytest.mark.parametrize("variant,use_phys", [("diffusion_phys", True), ("diffusion_std", False)])
def test_smoke_training_artifacts(env: dict, variant: str, use_phys: bool) -> None:
    cfg = env["cfg"]
    ckpt_path = Path(cfg["paths"]["models"]) / f"{variant}.pt"
    metrics_path = Path(cfg["paths"]["metrics"]) / f"{variant}_test_metrics.json"
    assert ckpt_path.is_file() and metrics_path.is_file()
    model, ckpt = load_diffusion_checkpoint(ckpt_path, "cpu")
    assert ckpt["use_physics_loss"] is use_phys and ckpt["smoke_test"] is True
    with metrics_path.open("r", encoding="utf-8") as fh:
        m = json.load(fh)
    for key in ("rmse_all", "rmse_wet", "mae_wet", "csi_01", "iou_01", "csi_03", "iou_03", "volume_bias_pct",
                "avg_ensemble_inference_ms", "single_sample_inference_ms"):
        assert np.isfinite(m[key]), key
    assert m["avg_ensemble_inference_ms"] > 0.0 and m["single_sample_inference_ms"] > 0.0
    assert m["use_physics_loss"] is use_phys and m["model"] == variant
    assert m["epochs"] == cfg["training"]["diffusion_epochs_smoke"]
    assert m["ensemble_size"] == cfg["diffusion"]["ensemble_size_smoke"]
    assert m["ddim_steps"] == cfg["diffusion"]["ddim_steps_smoke"]
    history = m["history"]
    assert len(history) == m["epochs"] and all(np.isfinite(h["val_mse"]) for h in history)
    assert ("train_phys" in history[0]) is use_phys
    x = torch.randn(1, 9, GRID, GRID)
    ens = model.sample_ensemble(x, float(ckpt["norm_stats"]["y_scale"]), n_samples=2, num_steps=2, seed=0)
    assert ens.shape == (1, 2, 1, GRID, GRID) and torch.isfinite(ens).all() and (ens >= 0).all()
