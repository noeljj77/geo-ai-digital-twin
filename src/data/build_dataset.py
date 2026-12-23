"""Block B2: build the paired (X, Y) NbS-scenario dataset with the hydrodynamic teacher.

For every sampled storm all four NbS strategies are simulated (one batched solver
call per storm), giving counterfactual pairs that share the storm forcing. Samples
are split strictly by ``storm_id``.

Run: ``python -m src.data.build_dataset [--smoke-test] [--device auto|cpu|cuda]``
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.download_data import fetch_or_generate_base_terrain
from src.data.hydro_simulator import resolve_device, simulate_flood_batch
from src.data.nbs_params import NBS_STRATEGIES, apply_nbs_intervention
from src.utils.seed import DEFAULT_CONFIG_PATH, load_config, set_seed

logger = logging.getLogger(__name__)

CHANNEL_NAMES: tuple[str, ...] = ("dem", "slope", "hand", "mannings_n", "infiltration_storage", "nbs_mask",
                                  "peak_rain_mm_hr", "duration_hr", "storm_surge_m")
STORM_PARAMS: tuple[str, ...] = ("peak_rain_mm_hr", "duration_hr", "storm_surge_m")
WET_THRESHOLD_M: float = 0.05


def sample_storms(num_storms: int, storm_ranges: dict[str, list[float]], rng: np.random.Generator) -> pd.DataFrame:
    """Latin-hypercube sample of (peak rain, duration, surge) so that mild, severe and
    extreme compound events are all represented. Returns one row per ``storm_id``."""
    cols: dict[str, Any] = {"storm_id": np.arange(num_storms, dtype=np.int64)}
    for name in STORM_PARAMS:
        lo, hi = storm_ranges[name]
        u = (rng.permutation(num_storms) + rng.uniform(0.0, 1.0, num_storms)) / num_storms
        cols[name] = lo + u * (hi - lo)
    return pd.DataFrame(cols)


def split_storms(storm_ids: np.ndarray, fractions: dict[str, float], rng: np.random.Generator) -> dict[str, list[int]]:
    """Disjoint train/val/test partition of storm ids (each split gets at least one storm)."""
    n = len(storm_ids)
    if n < 3:
        raise ValueError("Need at least 3 storms for a train/val/test split.")
    perm = rng.permutation(storm_ids)
    n_train = max(1, int(round(fractions["train"] * n)))
    n_val = max(1, int(round(fractions["val"] * n)))
    n_train = min(n_train, n - n_val - 1)
    return {
        "train": sorted(int(s) for s in perm[:n_train]),
        "val": sorted(int(s) for s in perm[n_train:n_train + n_val]),
        "test": sorted(int(s) for s in perm[n_train + n_val:]),
    }


def assemble_x(terrain: dict[str, np.ndarray], fields: dict[str, Any], storm: dict[str, float]) -> np.ndarray:
    """Stack the immutable 9-channel input tensor ``(9, H, W)`` float32."""
    shape = terrain["dem"].shape
    chans = [terrain["dem"], terrain["slope"], terrain["hand"], fields["mannings_n"],
             fields["infiltration_storage"], fields["nbs_mask"]]
    chans += [np.full(shape, storm[name], dtype=np.float32) for name in STORM_PARAMS]
    return np.stack(chans).astype(np.float32)


def _load_terrain(config: dict[str, Any]) -> dict[str, np.ndarray]:
    path = Path(config["paths"]["data_raw"]) / "base_terrain.npz"
    if not path.exists():
        logger.warning("%s missing; running Block B1 terrain builder first.", path)
        fetch_or_generate_base_terrain(config)
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def build_dataset(config: dict[str, Any], smoke_test: bool = False, device: str = "auto") -> dict[str, Any]:
    """Simulate all (storm x NbS) scenarios and save ``dataset.npz``, ``metadata.csv``
    and ``splits.json`` to ``config["paths"]["data_processed"]``.

    Metadata depth statistics (``mean_depth_m``, ``max_depth_m``, ``wet_area_km2``) are
    computed over land cells (excluding the sea boundary ``coast_mask``); ``wet`` means
    depth > 0.05 m. ``sim_time_ms`` is the batched solver wall time divided by the
    number of NbS strategies (amortized per-scenario latency).
    """
    seed = int(config["seed"])
    set_seed(seed)
    dev = resolve_device(device)
    terrain = _load_terrain(config)
    land = ~terrain["coast_mask"].astype(bool)
    cell_km2 = (float(config["pixel_size_m"]) / 1000.0) ** 2
    num_storms = int(config["data"]["num_storms_smoke" if smoke_test else "num_storms_full"])
    rng = np.random.default_rng(seed)
    storms = sample_storms(num_storms, config["data"]["storm_ranges"], rng)
    splits_storms = split_storms(storms["storm_id"].to_numpy(), config["data"]["splits"], rng)

    n_nbs = len(NBS_STRATEGIES)
    size = int(config["grid_size"])
    n_samples = num_storms * n_nbs
    X = np.zeros((n_samples, len(CHANNEL_NAMES), size, size), dtype=np.float32)
    Y = np.zeros((n_samples, 1, size, size), dtype=np.float32)
    storm_ids = np.zeros(n_samples, dtype=np.int64)
    nbs_types = np.empty(n_samples, dtype=f"<U{max(len(s) for s in NBS_STRATEGIES)}")
    rows: list[dict[str, Any]] = []

    logger.info("Simulating %d storms x %d NbS = %d scenarios on %s", num_storms, n_nbs, n_samples, dev)
    for storm in tqdm(storms.to_dict("records"), desc="storms", unit="storm"):
        sid = int(storm["storm_id"])
        fields = [apply_nbs_intervention(terrain, nbs, np.random.default_rng([seed, sid, k]))
                  for k, nbs in enumerate(NBS_STRATEGIES)]
        h_max, batch_ms = simulate_flood_batch(
            terrain["dem"], np.stack([f["mannings_n"] for f in fields]),
            np.stack([f["infiltration_storage"] for f in fields]), terrain["coast_mask"],
            np.stack([f["surge_attenuation"] for f in fields]), float(storm["peak_rain_mm_hr"]),
            float(storm["duration_hr"]), float(storm["storm_surge_m"]),
            pixel_size_m=float(config["pixel_size_m"]), config=config, device=dev)
        for k, nbs in enumerate(NBS_STRATEGIES):
            idx = sid * n_nbs + k
            X[idx] = assemble_x(terrain, fields[k], storm)
            Y[idx, 0] = h_max[k]
            storm_ids[idx] = sid
            nbs_types[idx] = nbs
            depth_land = h_max[k][land]
            rows.append({
                "sample_id": idx, "storm_id": sid, "nbs_type": nbs,
                "peak_rain_mm_hr": float(storm["peak_rain_mm_hr"]), "duration_hr": float(storm["duration_hr"]),
                "storm_surge_m": float(storm["storm_surge_m"]), "cost_musd": float(fields[k]["cost_musd"]),
                "sim_time_ms": batch_ms / n_nbs, "mean_depth_m": float(depth_land.mean()),
                "max_depth_m": float(depth_land.max()),
                "wet_area_km2": float((depth_land > WET_THRESHOLD_M).sum() * cell_km2),
            })

    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise FloatingPointError("Non-finite values in assembled dataset.")
    out_dir = Path(config["paths"]["data_processed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "dataset.npz", X=X, Y=Y, storm_ids=storm_ids, nbs_types=nbs_types)
    meta = pd.DataFrame(rows).sort_values("sample_id").reset_index(drop=True)
    meta.to_csv(out_dir / "metadata.csv", index=False, encoding="utf-8")
    split_json: dict[str, list[int]] = {}
    for name, sids in splits_storms.items():
        split_json[f"{name}_indices"] = [int(i) for i in np.flatnonzero(np.isin(storm_ids, sids))]
    for name, sids in splits_storms.items():
        split_json[f"{name}_storms"] = sids
    with (out_dir / "splits.json").open("w", encoding="utf-8") as fh:
        json.dump(split_json, fh, indent=2)
    logger.info("Saved dataset.npz X=%s Y=%s, metadata.csv, splits.json to %s", X.shape, Y.shape, out_dir)
    return {"X_shape": X.shape, "Y_shape": Y.shape, "num_storms": num_storms, "splits": splits_storms,
            "metadata": meta, "device": str(dev)}


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Block B2: build the NbS scenario dataset.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--smoke-test", action="store_true", help="12 storms x 4 NbS = 48 scenarios.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(args.config, smoke=args.smoke_test)
    summary = build_dataset(config, smoke_test=args.smoke_test, device=args.device)
    meta: pd.DataFrame = summary["metadata"]
    print(f"X {summary['X_shape']}  Y {summary['Y_shape']}  device={summary['device']}")
    print("storms per split:", {k: len(v) for k, v in summary["splits"].items()})
    print(f"sim_time_ms per scenario: mean={meta['sim_time_ms'].mean():.1f} "
          f"min={meta['sim_time_ms'].min():.1f} max={meta['sim_time_ms'].max():.1f}")
    print(meta.groupby("nbs_type")[["mean_depth_m", "max_depth_m", "wet_area_km2"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
