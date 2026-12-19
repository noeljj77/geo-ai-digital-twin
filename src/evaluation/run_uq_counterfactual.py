"""Block B5: generate test-set ensembles once, then score calibration and NbS counterfactuals.

Run: ``python -m src.evaluation.run_uq_counterfactual [--smoke-test] [--device auto|cpu|cuda] [--use-cache]``

Writes ``outputs/metrics/test_ensembles.npz`` (``y_ens_phys``, optional ``y_ens_std``,
``y_true``, ``storm_ids``, ``nbs_types``, ``test_indices``), ``uq_metrics.json`` and
``counterfactual_metrics.json``. Both diffusion variants receive the same initial noise
(same seed), so their ensembles are paired.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.data.dataset import FloodDigitalTwinDataset, load_processed_data, make_loader
from src.data.hydro_simulator import resolve_device
from src.evaluation.counterfactual_eval import evaluate_counterfactual_fidelity
from src.evaluation.uq_metrics import compute_uq_calibration
from src.training.train_diffusion import load_diffusion_checkpoint, predict_ensembles
from src.utils.seed import DEFAULT_CONFIG_PATH, load_config, set_seed

logger = logging.getLogger(__name__)

VARIANTS: tuple[tuple[str, str], ...] = (("phys", "diffusion_phys"), ("std", "diffusion_std"))
ENSEMBLE_SEED_OFFSET: int = 5000


def land_mask(config: dict[str, Any]) -> np.ndarray | None:
    """Cells outside the fixed-stage coastal boundary, from ``base_terrain.npz``."""
    path = Path(config["paths"]["data_raw"]) / "base_terrain.npz"
    if not path.is_file():
        logger.warning("base_terrain.npz not found at %s; counterfactual volumes use all cells", path)
        return None
    with np.load(path, allow_pickle=False) as npz:
        return ~npz["coast_mask"].astype(bool)


def _load_cache(path: Path, test_idx: np.ndarray, n_members: int, num_steps: int) -> dict[str, np.ndarray] | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as npz:
        cache = {k: npz[k] for k in npz.files}
    ok = (np.array_equal(cache.get("test_indices"), test_idx) and int(cache.get("ensemble_size", -1)) == n_members
          and int(cache.get("ddim_steps", -1)) == num_steps)
    if not ok:
        logger.info("Cached ensembles do not match the current split / settings; regenerating")
        return None
    return cache


def generate_test_ensembles(config: dict[str, Any], smoke_test: bool, device: str) -> dict[str, np.ndarray]:
    """Sample every available diffusion checkpoint on the test split.

    Returns the arrays written to ``test_ensembles.npz`` plus ``generation_time_s_<v>``.
    """
    dev = resolve_device(device)
    dcfg = config["diffusion"]
    n_members = int(dcfg["ensemble_size_smoke" if smoke_test else "ensemble_size_full"])
    num_steps = int(dcfg["ddim_steps_smoke" if smoke_test else "ddim_steps_full"])
    models_dir = Path(config["paths"]["models"])
    data = load_processed_data(config)
    test_idx = np.asarray(data["splits"]["test_indices"], dtype=np.int64)
    out: dict[str, np.ndarray] = {}
    for short, name in VARIANTS:
        ckpt_path = models_dir / f"{name}.pt"
        if not ckpt_path.is_file():
            if short == "phys":
                raise FileNotFoundError(f"{ckpt_path} is required; run src.training.train_diffusion first")
            logger.warning("%s not found; skipping the standard ablation", ckpt_path)
            continue
        model, ckpt = load_diffusion_checkpoint(ckpt_path, dev)
        norm_stats = ckpt["norm_stats"]
        ds = FloodDigitalTwinDataset(data["X"], data["Y"], test_idx, data["storm_ids"], data["nbs_types"],
                                     norm_stats, augment=False)
        loader = make_loader(ds, int(config["training"]["batch_size"]), shuffle=False)
        t0 = time.perf_counter()
        ens, true, _, idx = predict_ensembles(model, loader, float(norm_stats["y_scale"]), n_members, num_steps,
                                              int(config["seed"]) + ENSEMBLE_SEED_OFFSET)
        out[f"generation_time_s_{short}"] = np.float64(time.perf_counter() - t0)
        if not np.array_equal(idx, test_idx):
            raise RuntimeError("loader order does not match test_indices")
        out[f"y_ens_{short}"] = ens[:, :, 0].astype(np.float32)
        out["y_true"] = true[:, 0].astype(np.float32)
        logger.info("%s: %d scenarios x %d members in %.1f s", name, ens.shape[0], n_members,
                    float(out[f"generation_time_s_{short}"]))
        del model
    out.update({
        "storm_ids": np.asarray(data["storm_ids"])[test_idx].astype(np.int64),
        "nbs_types": np.asarray(data["nbs_types"])[test_idx].astype(str),
        "test_indices": test_idx,
        "ensemble_size": np.int64(n_members),
        "ddim_steps": np.int64(num_steps),
    })
    return out


def run_uq_counterfactual(config: dict[str, Any], smoke_test: bool = False, device: str = "auto",
                          use_cache: bool = False) -> dict[str, Any]:
    """Generate (or reuse) the cached test ensembles and write the B5 metric files."""
    set_seed(int(config["seed"]))
    metrics_dir = Path(config["paths"]["metrics"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    cache_path = metrics_dir / "test_ensembles.npz"
    dcfg = config["diffusion"]
    n_members = int(dcfg["ensemble_size_smoke" if smoke_test else "ensemble_size_full"])
    num_steps = int(dcfg["ddim_steps_smoke" if smoke_test else "ddim_steps_full"])
    test_idx = np.asarray(load_processed_data(config)["splits"]["test_indices"], dtype=np.int64)

    bundle = _load_cache(cache_path, test_idx, n_members, num_steps) if use_cache else None
    if bundle is None:
        bundle = generate_test_ensembles(config, smoke_test, device)
        np.savez_compressed(cache_path, **bundle)
        logger.info("Saved %s", cache_path)
    else:
        logger.info("Reusing %s", cache_path)

    mask = land_mask(config)
    meta = {"ensemble_size": n_members, "ddim_steps": num_steps, "n_test_samples": int(test_idx.size),
            "smoke_test": smoke_test, "volume_mask": "land (coast excluded)" if mask is not None else "all cells"}
    uq: dict[str, Any] = {"meta": meta}
    cf: dict[str, Any] = {"meta": meta}
    oracle = evaluate_counterfactual_fidelity(bundle["y_true"], bundle["y_true"], bundle["storm_ids"],
                                              bundle["nbs_types"], valid_mask=mask)
    cf["simulator_reference"] = {n: m["true_vol_reduction_pct"] for n, m in oracle["per_nbs"].items()}
    for short, name in VARIANTS:
        key = f"y_ens_{short}"
        if key not in bundle:
            continue
        ens = bundle[key]
        uq[name] = compute_uq_calibration(ens, bundle["y_true"])
        gen_key = f"generation_time_s_{short}"
        if gen_key in bundle:
            uq[name]["generation_time_s"] = float(bundle[gen_key])
        cf[name] = evaluate_counterfactual_fidelity(ens.mean(axis=1), bundle["y_true"], bundle["storm_ids"],
                                                    bundle["nbs_types"], valid_mask=mask)
    with (metrics_dir / "uq_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(uq, fh, indent=2)
    with (metrics_dir / "counterfactual_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(cf, fh, indent=2)
    logger.info("Saved uq_metrics.json and counterfactual_metrics.json")
    return {"uq": uq, "counterfactual": cf}


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Block B5: UQ calibration and counterfactual fidelity.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--smoke-test", action="store_true", help="Smoke ensemble size and DDIM steps.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--use-cache", action="store_true",
                        help="Reuse test_ensembles.npz when it matches the split and settings.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    res = run_uq_counterfactual(load_config(args.config), smoke_test=args.smoke_test, device=args.device,
                                use_cache=args.use_cache)
    for _, name in VARIANTS:
        if name not in res["uq"]:
            continue
        u = res["uq"][name]
        print(f"{name}: crps_wet={u['crps_wet']:.4f} mae_mean_wet={u['mae_ens_mean_wet']:.4f} "
              f"brier_03={u['brier_03']:.4f} brier_05={u['brier_05']:.4f} picp_90={u['picp_90']:.3f} "
              f"mpiw_90={u['mpiw_90']:.3f}")
        for nbs, m in res["counterfactual"][name]["per_nbs"].items():
            print(f"  {nbs:>18}: true_red={m['true_vol_reduction_pct']:6.2f}% gen_red={m['gen_vol_reduction_pct']:6.2f}% "
                  f"abs_err={m['vol_reduction_abs_err_pct']:5.2f} delta_rmse={m['delta_rmse_m']:.4f} "
                  f"r={m['delta_pearson_r']}")


if __name__ == "__main__":
    main()
