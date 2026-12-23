"""Module 5 (Block B5) tests: UQ calibration metrics, counterfactual pairing and the B5 runner."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.evaluation.counterfactual_eval import NBS_TYPES, evaluate_counterfactual_fidelity, pair_storms
from src.evaluation.uq_metrics import compute_uq_calibration, crps_ensemble, summarize_ensemble
from src.utils.seed import PROJECT_ROOT, load_config

GRID = 16


def _run(module: str, cfg_path: Path, *extra: str) -> None:
    cmd = [sys.executable, "-m", module, "--device", "auto", "--config", str(cfg_path), *extra]
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=900)
    assert proc.returncode == 0, f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> dict:
    base = tmp_path_factory.mktemp("m5")
    cfg = copy.deepcopy(load_config(PROJECT_ROOT / "config.yaml"))
    for key in cfg["paths"]:
        cfg["paths"][key] = str(base / key)
    cfg["data"]["num_storms_smoke"] = 6
    cfg.pop("project_root", None)
    cfg_path = base / "config.yaml"
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh)
    _run("src.data.build_dataset", cfg_path, "--smoke-test")
    _run("src.training.train_diffusion", cfg_path, "--smoke-test", "--use-physics-loss")
    _run("src.training.train_diffusion", cfg_path, "--smoke-test", "--no-physics-loss")
    _run("src.evaluation.run_uq_counterfactual", cfg_path, "--smoke-test")
    return {"cfg": load_config(cfg_path), "cfg_path": cfg_path}


def _random_case(seed: int = 0, b: int = 3, n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    truth = np.clip(rng.normal(0.4, 0.5, (b, GRID, GRID)), 0, None).astype(np.float32)
    ens = np.clip(truth[:, None] + rng.normal(0, 0.2, (b, n, GRID, GRID)), 0, None).astype(np.float32)
    return ens, truth


def test_summarize_ensemble() -> None:
    ens, _ = _random_case()
    s = summarize_ensemble(ens)
    assert set(s) == {"mean_depth", "std_depth", "q05", "q95", "exceedance_03", "exceedance_05"}
    assert all(v.shape == (3, GRID, GRID) for v in s.values())
    assert np.allclose(s["mean_depth"], ens.mean(1), atol=1e-6)
    assert np.allclose(s["exceedance_03"], (ens > 0.3).mean(1))
    assert (s["q05"] <= s["q95"]).all() and (s["exceedance_05"] <= s["exceedance_03"]).all()
    assert np.allclose(summarize_ensemble(ens[:, :, None])["std_depth"], s["std_depth"])


def test_crps_exact_and_perfect() -> None:
    ens, truth = _random_case(1, b=2, n=5)
    crps = crps_ensemble(ens, truth)
    e, y = ens.astype(np.float64), truth.astype(np.float64)
    brute = (np.abs(e - y[:, None]).mean(1)
             - 0.5 * np.abs(e[:, :, None] - e[:, None, :]).mean(axis=(1, 2)))
    assert np.allclose(crps, brute, atol=1e-9)
    assert (crps >= -1e-9).all()
    perfect = np.repeat(truth[:, None], 5, axis=1)
    cal = compute_uq_calibration(perfect, truth)
    assert cal["crps_global"] == pytest.approx(0.0, abs=1e-9) and cal["crps_wet"] == pytest.approx(0.0, abs=1e-9)
    assert cal["brier_03"] == 0.0 and cal["brier_05"] == 0.0 and cal["picp_90"] == 1.0 and cal["mpiw_90"] == 0.0
    # A deterministic ensemble reduces CRPS to MAE.
    shifted = np.repeat((truth + 0.1)[:, None], 4, axis=1)
    assert compute_uq_calibration(shifted, truth)["crps_global"] == pytest.approx(0.1, abs=1e-6)


def test_calibration_bounds_and_reliability() -> None:
    ens, truth = _random_case(2, b=4, n=10)
    cal = compute_uq_calibration(ens, truth)
    for k in ("brier_03", "brier_05", "picp_90"):
        assert 0.0 <= cal[k] <= 1.0, k
    assert cal["mpiw_90"] >= 0.0 and cal["crps_wet"] >= 0.0
    rc = cal["reliability_curve"]
    assert len(rc["bin_centers"]) == 10 and sum(rc["bin_counts"]) == truth.size
    for p, o, c in zip(rc["predicted_prob"], rc["observed_freq"], rc["bin_counts"]):
        if c:
            assert 0.0 <= p <= 1.0 and 0.0 <= o <= 1.0
        else:
            assert p is None and o is None
    with pytest.raises(ValueError):
        compute_uq_calibration(ens, truth[:2])


def test_counterfactual_pairing_and_perfect_fidelity() -> None:
    rng = np.random.default_rng(3)
    storms = [11, 4, 27]
    sids, types, maps = [], [], []
    for sid in storms:
        base = np.clip(rng.normal(0.5, 0.3, (GRID, GRID)), 0, None)
        for k, nbs in enumerate(("baseline",) + NBS_TYPES):
            sids.append(sid)
            types.append(nbs)
            maps.append(base * (1.0 - 0.05 * k))
    order = rng.permutation(len(sids))
    sids_a, types_a = np.array(sids)[order], np.array(types)[order]
    truth = np.stack(maps)[order]
    table, incomplete = pair_storms(sids_a, types_a)
    assert sorted(table) == sorted(storms) and incomplete == []
    res = evaluate_counterfactual_fidelity(truth, truth, sids_a, types_a)
    assert res["n_storms_matched"] == 3 and res["matched_storms"] == sorted(storms)
    for nbs, k in zip(NBS_TYPES, (1, 2, 3)):
        m = res["per_nbs"][nbs]
        assert m["delta_rmse_m"] == 0.0 and m["vol_reduction_abs_err_pct"] == 0.0
        assert m["delta_pearson_r"] == pytest.approx(1.0) and m["true_vol_reduction_pct"] == pytest.approx(5.0 * k)
    noisy = truth + rng.normal(0, 0.05, truth.shape)
    res2 = evaluate_counterfactual_fidelity(noisy, truth, sids_a, types_a)
    assert res2["overall"]["delta_rmse_m"] > 0.0 and res2["overall"]["n_pairs"] == 9
    # Dropping one NbS row leaves that storm unmatched.
    keep = ~((sids_a == 4) & (types_a == "wetland_detention"))
    res3 = evaluate_counterfactual_fidelity(truth[keep], truth[keep], sids_a[keep], types_a[keep])
    assert res3["unmatched_storms"] == [4] and res3["n_storms_matched"] == 2


def test_runner_outputs(env: dict) -> None:
    cfg = env["cfg"]
    metrics_dir = Path(cfg["paths"]["metrics"])
    with np.load(metrics_dir / "test_ensembles.npz", allow_pickle=False) as npz:
        b = {k: npz[k] for k in npz.files}
    with (Path(cfg["paths"]["data_processed"]) / "splits.json").open("r", encoding="utf-8") as fh:
        splits = json.load(fh)
    n_test, n_mem = len(splits["test_indices"]), cfg["diffusion"]["ensemble_size_smoke"]
    for key in ("y_ens_phys", "y_ens_std"):
        assert b[key].shape == (n_test, n_mem, 128, 128) and np.isfinite(b[key]).all() and (b[key] >= 0).all()
    assert b["y_true"].shape == (n_test, 128, 128)
    assert np.array_equal(b["test_indices"], splits["test_indices"])
    assert set(b["nbs_types"].tolist()) == {"baseline", *NBS_TYPES}

    with (metrics_dir / "uq_metrics.json").open("r", encoding="utf-8") as fh:
        uq = json.load(fh)
    with (metrics_dir / "counterfactual_metrics.json").open("r", encoding="utf-8") as fh:
        cf = json.load(fh)
    for name in ("diffusion_phys", "diffusion_std"):
        u = uq[name]
        assert np.isfinite(u["crps_wet"]) and 0 <= u["brier_03"] <= 1 and 0 <= u["picp_90"] <= 1
        assert u["ensemble_size"] == n_mem
        c = cf[name]
        assert c["n_storms_matched"] == len(splits["test_storms"]) and c["unmatched_storms"] == []
        assert set(c["per_nbs"]) == set(NBS_TYPES)
    for name in ("unet_baseline", "cell_regression"):
        assert (name in uq) == (name != "unet_baseline")  # this fixture trains no U-Net
    assert np.isfinite(uq["cell_regression"]["crps_wet_true"])
    assert all(m["single_ms"] > 0 and m["batch_ms"] > 0 for m in uq["runtime"]["methods"].values())
    # Cache reuse yields identical metrics.
    _run("src.evaluation.run_uq_counterfactual", env["cfg_path"], "--smoke-test", "--use-cache")
    with (metrics_dir / "uq_metrics.json").open("r", encoding="utf-8") as fh:
        uq2 = json.load(fh)
    assert uq2["diffusion_phys"]["crps_wet"] == uq["diffusion_phys"]["crps_wet"]
