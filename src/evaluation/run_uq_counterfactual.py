"""Block B5: generate test-set ensembles once, then score calibration and NbS counterfactuals.

Run: ``python -m src.evaluation.run_uq_counterfactual [--smoke-test] [--device auto|cpu|cuda] [--use-cache]``

Writes ``outputs/metrics/test_ensembles.npz`` (``y_ens_phys``, optional ``y_ens_std``,
``y_true``, ``storm_ids``, ``nbs_types``, ``test_indices``), ``uq_metrics.json`` and
``counterfactual_metrics.json``. Noise is seeded per storm, so ensembles are paired across
NbS strategies and across both diffusion variants. Two deterministic references are scored
on the same scenarios: the U-Net (``y_unet``, if trained) and a per-cell regression on the
storm parameters (``y_reg``). ``uq_metrics.json`` also holds a runtime benchmark in which
every method produces the same number of realizations in one batch.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.dataset import FloodDigitalTwinDataset, load_processed_data, make_loader, normalize_x
from src.data.hydro_simulator import resolve_device, simulate_flood_batch
from src.data.nbs_params import NBS_STRATEGIES
from src.evaluation.counterfactual_eval import evaluate_counterfactual_fidelity
from src.evaluation.metrics import compute_flood_metrics
from src.evaluation.uq_metrics import compute_uq_calibration
from src.models.unet_baseline import DeterministicFloodUNet
from src.training.train_diffusion import load_diffusion_checkpoint, predict_ensembles
from src.training.train_unet import predict
from src.utils.seed import DEFAULT_CONFIG_PATH, load_config, set_seed

logger = logging.getLogger(__name__)

VARIANTS: tuple[tuple[str, str], ...] = (("phys", "diffusion_phys"), ("std", "diffusion_std"))
DETERMINISTIC: tuple[tuple[str, str], ...] = (("y_unet", "unet_baseline"), ("y_reg", "cell_regression"))
ENSEMBLE_SEED_OFFSET: int = 5000
NOISE_PAIRING: str = "per_storm"
BENCHMARK_BATCH: int = 20
BENCHMARK_REPEATS: int = 5
REGRESSION_RIDGE: float = 1e-2


def _storm_features(x_raw: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Quadratic response surface plus pure cubic rain and surge terms, (N, 12)."""
    r, d, s = ((x_raw[:, 6:9, 0, 0].astype(np.float64) - center) / scale).T
    return np.stack([np.ones_like(r), r, d, s, r * r, d * d, s * s, r * d, r * s, d * s, r**3, s**3], axis=1)


def predict_cell_regression(data: dict[str, Any], test_idx: np.ndarray) -> np.ndarray:
    """Per-cell ridge regression of depth on (rain, duration, surge), one fit per NbS strategy.

    A deliberately simple reference: it knows nothing about terrain or footprints and is
    only possible because the whole dataset uses one terrain. Fitted on the train split.
    """
    X, Y, types = data["X"], data["Y"][:, 0], np.asarray(data["nbs_types"]).astype(str)
    train_idx = np.asarray(data["splits"]["train_indices"], dtype=np.int64)
    storms = X[train_idx][:, 6:9, 0, 0].astype(np.float64)
    center, scale = storms.mean(axis=0), storms.std(axis=0) + 1e-9
    out = np.zeros((test_idx.size, *Y.shape[1:]), dtype=np.float32)
    for nbs in NBS_STRATEGIES:
        tr, te = train_idx[types[train_idx] == nbs], np.flatnonzero(types[test_idx] == nbs)
        if te.size == 0:
            continue
        a = _storm_features(X[tr], center, scale)
        coef = np.linalg.solve(a.T @ a + REGRESSION_RIDGE * np.eye(a.shape[1]), a.T @ Y[tr].reshape(tr.size, -1))
        out[te] = np.maximum(_storm_features(X[test_idx[te]], center, scale) @ coef, 0.0).reshape(te.size, *Y.shape[1:])
    return out


def _load_unet(models_dir: Path, dev: torch.device) -> tuple[torch.nn.Module, dict[str, Any]] | None:
    path = models_dir / "unet_baseline.pt"
    if not path.is_file():
        logger.warning("%s not found; skipping the deterministic U-Net", path)
        return None
    ckpt = torch.load(path, map_location=dev, weights_only=True)
    model = DeterministicFloodUNet(**ckpt["model_kwargs"]).to(dev).eval()
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt


def _elapsed_ms(fn: Any, dev: torch.device) -> float:
    """Wall time (ms) of one ``fn()`` call."""
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    fn()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return (time.perf_counter() - t0) * 1000.0


def _sample_batch(model: Any, x: torch.Tensor, steps: int, b: int) -> None:
    model.sample_ensemble(x, 1.0, n_samples=b, num_steps=steps, seed=0)


def benchmark_runtime(config: dict[str, Any], smoke_test: bool, device: str) -> dict[str, Any]:
    """Runtime of one realization and of ``BENCHMARK_BATCH`` batched realizations per method.

    The solver runs the test storm of median duration, since its cost grows with duration.
    Methods take turns and the fastest of ``BENCHMARK_REPEATS`` runs is kept, because laptop
    timings vary severalfold; ``batch_ms_max`` records the slowest.
    """
    dev = resolve_device(device)
    data = load_processed_data(config)
    test_idx = np.asarray(data["splits"]["test_indices"], dtype=np.int64)
    dur = data["X"][test_idx, 7, 0, 0]
    x_raw = data["X"][test_idx[np.argsort(dur)[len(dur) // 2]]]
    with np.load(Path(config["paths"]["data_raw"]) / "base_terrain.npz", allow_pickle=False) as npz:
        dem, coast = npz["dem"], npz["coast_mask"]
    rain, hours, surge = (float(v) for v in x_raw[6:9, 0, 0])

    def solver(b: int) -> None:
        rep = lambda a: np.repeat(a[None], b, axis=0)  # noqa: E731
        simulate_flood_batch(dem, rep(x_raw[3]), rep(x_raw[4]), coast, np.ones((b, *dem.shape), np.float32), rain,
                             hours, surge, pixel_size_m=float(config["pixel_size_m"]), config=config, device=dev)

    n = BENCHMARK_BATCH
    calls: dict[str, Any] = {"hydrodynamic_simulator": solver}
    models_dir = Path(config["paths"]["models"])

    def conditioning(norm_stats: dict[str, Any]) -> torch.Tensor:
        return torch.from_numpy(np.asarray(normalize_x(x_raw[None], norm_stats), dtype=np.float32))

    loaded = _load_unet(models_dir, dev)
    if loaded:
        unet, ckpt = loaded
        x_unet = conditioning(ckpt["norm_stats"]).to(dev)
        calls["unet_baseline"] = lambda b: unet(x_unet.repeat(b, 1, 1, 1))
    steps = int(config["diffusion"]["ddim_steps_smoke" if smoke_test else "ddim_steps_full"])
    for _, name in VARIANTS:
        if (models_dir / f"{name}.pt").is_file():
            model, ckpt = load_diffusion_checkpoint(models_dir / f"{name}.pt", dev)
            calls[name] = partial(_sample_batch, model, conditioning(ckpt["norm_stats"]), steps)
    times: dict[str, dict[int, list[float]]] = {name: {1: [], n: []} for name in calls}
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)  # inference needs no deterministic kernels
    try:
        with torch.no_grad():
            for i in range(BENCHMARK_REPEATS + 1):  # round 0 is a warm-up
                for name, call in calls.items():
                    for b in (1, n):
                        ms = _elapsed_ms(lambda: call(b), dev)
                        if i:
                            times[name][b].append(ms)
    finally:
        torch.use_deterministic_algorithms(deterministic)
    methods = {name: {"single_ms": min(t[1]), "batch_ms": min(t[n]), "batch_ms_max": max(t[n])}
               for name, t in times.items()}
    return {"batch_size": n, "repeats": BENCHMARK_REPEATS, "storm_duration_hr": hours, "ddim_steps": steps,
            "methods": methods, "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"}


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
          and int(cache.get("ddim_steps", -1)) == num_steps and str(cache.get("noise_pairing")) == NOISE_PAIRING)
    if not ok:
        logger.info("Cached ensembles do not match the current split / settings; regenerating")
        return None
    return cache


def generate_test_ensembles(config: dict[str, Any], smoke_test: bool, device: str) -> dict[str, np.ndarray]:
    """Sample every available diffusion checkpoint and both deterministic references on
    the test split.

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
    loaded = _load_unet(models_dir, dev)
    if loaded:
        unet, ckpt = loaded
        ds = FloodDigitalTwinDataset(data["X"], data["Y"], test_idx, data["storm_ids"], data["nbs_types"],
                                     ckpt["norm_stats"], augment=False)
        out["y_unet"] = predict(unet, make_loader(ds, int(config["training"]["batch_size"]), shuffle=False),
                                dev)[0][:, 0].astype(np.float32)
    out["y_reg"] = predict_cell_regression(data, test_idx)
    out.update({
        "storm_ids": np.asarray(data["storm_ids"])[test_idx].astype(np.int64),
        "nbs_types": np.asarray(data["nbs_types"])[test_idx].astype(str),
        "test_indices": test_idx,
        "ensemble_size": np.int64(n_members),
        "ddim_steps": np.int64(num_steps),
        "noise_pairing": np.array(NOISE_PAIRING),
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
            "smoke_test": smoke_test, "noise_pairing": NOISE_PAIRING, "volume_mask": "land (coast excluded)" if mask is not None else "all cells"}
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
        uq[name]["flood_metrics"] = compute_flood_metrics(ens.mean(axis=1), bundle["y_true"])
    for key, name in DETERMINISTIC:
        if key not in bundle:
            continue
        # A single forecast is a one-member ensemble, for which CRPS equals the absolute error.
        scores = compute_uq_calibration(bundle[key][:, None], bundle["y_true"])
        uq[name] = {k: scores[k] for k in ("crps_global", "crps_wet", "crps_wet_true", "brier_03", "brier_05")}
        uq[name]["flood_metrics"] = compute_flood_metrics(bundle[key], bundle["y_true"])
        cf[name] = evaluate_counterfactual_fidelity(bundle[key], bundle["y_true"], bundle["storm_ids"],
                                                    bundle["nbs_types"], valid_mask=mask)
    uq["runtime"] = benchmark_runtime(config, smoke_test, device)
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
    res = run_uq_counterfactual(load_config(args.config, smoke=args.smoke_test), smoke_test=args.smoke_test, device=args.device,
                                use_cache=args.use_cache)
    for _, name in VARIANTS:
        if name not in res["uq"]:
            continue
        u = res["uq"][name]
        print(f"{name}: crps_wet={u['crps_wet']:.4f} mae_mean_wet={u['mae_ens_mean_wet']:.4f} "
              f"brier_03={u['brier_03']:.4f} brier_05={u['brier_05']:.4f} picp_90={u['picp_90']:.3f} "
              f"mpiw_90={u['mpiw_90']:.3f}")
    for _, name in (*DETERMINISTIC, *VARIANTS):
        if name in res["uq"]:
            u = res["uq"][name]
            print(f"{name:>16}: rmse={u['flood_metrics']['rmse_all']:.4f} crps_wet_true={u['crps_wet_true']:.4f}")
    print(json.dumps(res["uq"]["runtime"], indent=1))
    for _, name in VARIANTS:
        if name not in res["uq"]:
            continue
        for nbs, m in res["counterfactual"][name]["per_nbs"].items():
            print(f"  {nbs:>18}: true_red={m['true_vol_reduction_pct']:6.2f}% gen_red={m['gen_vol_reduction_pct']:6.2f}% "
                  f"abs_err={m['vol_reduction_abs_err_pct']:5.2f} delta_rmse={m['delta_rmse_m']:.4f} "
                  f"r={m['delta_pearson_r']}")


if __name__ == "__main__":
    main()
