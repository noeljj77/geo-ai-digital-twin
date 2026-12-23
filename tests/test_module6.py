"""Module 6 (Block B6) tests: depth-damage curve, CVaR, Pareto logic and the B6 runner."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.nbs_params import NBS_COSTS_MUSD
from src.evaluation.risk_optimizer import (STRATEGY_ORDER, compute_realization_losses, cvar,
                                           depth_to_damage_ratio, pareto_optimal, rank_nbs_strategies)
from src.evaluation.run_risk_optimizer import run_risk_optimizer
from src.utils.seed import PROJECT_ROOT, load_config

GRID = 8


def test_damage_curve_endpoints_and_monotonic() -> None:
    assert depth_to_damage_ratio(np.array([0.0]))[0] == 0.0
    assert depth_to_damage_ratio(np.array([5.0]))[0] == 1.0
    assert depth_to_damage_ratio(np.array([-1.0, 9.0])).tolist() == [0.0, 1.0]
    assert depth_to_damage_ratio(np.array([0.5, 1.0, 2.0, 3.0])).tolist() == [0.25, 0.45, 0.70, 0.85]
    d = np.linspace(0.0, 5.0, 501)
    assert (np.diff(depth_to_damage_ratio(d)) > 0).all()


def test_realization_losses() -> None:
    depth = np.zeros((2, 3, GRID, GRID))
    depth[1, :, 0, 0] = 1.0
    assets, pop = np.full((GRID, GRID), 2.0), np.full((GRID, GRID), 10.0)
    loss, exposed = compute_realization_losses(depth, assets, pop)
    assert loss.shape == (2, 3) and exposed.shape == (2, 3)
    assert np.allclose(loss[0], 0.0) and np.allclose(loss[1], 0.9) and np.allclose(exposed[1], 10.0)


def test_cvar_and_ranking_properties() -> None:
    losses = np.arange(1, 101, dtype=float)
    assert cvar(losses) == pytest.approx(np.mean([96, 97, 98, 99, 100]))
    rng = np.random.default_rng(0)
    storms = np.repeat(np.arange(5), 4)
    types = np.tile(np.array(STRATEGY_ORDER), 5)
    scale = np.tile([1.0, 0.6, 0.95, 0.55], 5)
    y_ens = rng.gamma(2.0, 0.4, (20, 6, GRID, GRID)) * scale[:, None, None, None]
    assets, pop = rng.uniform(0, 3, (GRID, GRID)), rng.uniform(0, 50, (GRID, GRID))
    df = rank_nbs_strategies(y_ens, storms, types, assets, pop, NBS_COSTS_MUSD)
    assert df["nbs_type"].tolist() == list(STRATEGY_ORDER) and (df["n_realizations"] == 30).all()
    assert (df["cvar_95_loss_musd"] >= df["expected_loss_musd"] - 1e-9).all()
    base = df.iloc[0]
    assert base["avoided_loss_musd"] == 0.0 and np.isnan(base["bcr"]) and np.isnan(base["cvar_efficiency"])
    nb = df.iloc[1]
    assert nb["avoided_loss_lo"] <= nb["avoided_loss_musd"] <= nb["avoided_loss_hi"]
    best = df.loc[df["expected_loss_musd"].idxmin()]
    assert best["loss_minus_best_musd"] == 0.0 and best["loss_minus_best_hi"] == 0.0
    assert nb["bcr"] == pytest.approx(nb["avoided_loss_musd"] / NBS_COSTS_MUSD["mangrove_buffer"])
    assert nb["avoided_loss_musd"] > 0 and nb["population_protected_mean"] > 0


def test_pareto_logic() -> None:
    cost = np.array([0.0, 12.0, 18.0, 26.0])
    assert pareto_optimal(cost, np.array([100.0, 60.0, 80.0, 50.0])).tolist() == [True, True, False, True]
    assert pareto_optimal(cost, np.array([100.0, 60.0, 60.0, 70.0])).tolist() == [True, True, False, False]
    assert pareto_optimal(np.array([5.0, 5.0]), np.array([1.0, 1.0])).tolist() == [True, True]


def test_runner_outputs(tmp_path: Path) -> None:
    cfg = copy.deepcopy(load_config(PROJECT_ROOT / "config.yaml"))
    for key in cfg["paths"]:
        cfg["paths"][key] = str(tmp_path / key)
        Path(cfg["paths"][key]).mkdir(parents=True)
    rng = np.random.default_rng(1)
    storms = np.repeat([3, 8, 12], 4)
    types = np.tile(np.array(STRATEGY_ORDER), 3)
    y_true = rng.gamma(2.0, 0.3, (12, 128, 128)).astype(np.float32)
    y_ens = np.clip(y_true[:, None] + rng.normal(0, 0.1, (12, 5, 128, 128)), 0, None).astype(np.float32)
    np.savez(Path(cfg["paths"]["metrics"]) / "test_ensembles.npz", y_ens_phys=y_ens, y_true=y_true,
             storm_ids=storms, nbs_types=types, test_indices=np.arange(12))
    np.savez(Path(cfg["paths"]["data_processed"]) / "exposure.npz",
             asset_value_musd=rng.uniform(0, 0.05, (128, 128)).astype(np.float32),
             population_count=rng.uniform(0, 3, (128, 128)).astype(np.float32))
    run_risk_optimizer(cfg)
    df = pd.read_csv(Path(cfg["paths"]["metrics"]) / "nbs_ranking.csv")
    assert df["nbs_type"].tolist() == list(STRATEGY_ORDER) and df["is_pareto_optimal"].dtype == bool
    assert (df["cvar_95_loss_musd"] >= df["expected_loss_musd"] - 1e-9).all()
    with np.load(Path(cfg["paths"]["metrics"]) / "loss_distributions.npz", allow_pickle=False) as npz:
        for n in STRATEGY_ORDER:
            assert npz[f"loss_{n}"].shape == (3, 5) and npz[f"loss_true_{n}"].shape == (3,)
            assert np.isfinite(npz[f"loss_{n}"]).all()
