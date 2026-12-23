"""Block B5: ensemble summaries and probabilistic calibration metrics.

Ensembles are arrays ``y_ens`` of shape (B, N, H, W) (a singleton channel axis
(B, N, 1, H, W) is accepted) holding N depth realizations in metres per scenario.
"""

from __future__ import annotations

from typing import Any

import numpy as np

WET_THRESHOLD_M: float = 0.05
RELIABILITY_THRESHOLD_M: float = 0.3
RELIABILITY_BINS: int = 10
BOOTSTRAP_SAMPLES: int = 2000


def _as_ensemble(y_ens: np.ndarray) -> np.ndarray:
    """Return (B, N, H, W) float32, dropping a singleton channel axis."""
    arr = np.asarray(y_ens, dtype=np.float32)
    if arr.ndim == 5 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 4:
        raise ValueError(f"y_ens must be (B, N, H, W) or (B, N, 1, H, W); got {arr.shape}")
    return arr


def _as_truth(y_true: np.ndarray) -> np.ndarray:
    """Return (B, H, W) float32, dropping a singleton channel axis."""
    arr = np.asarray(y_true, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 3:
        raise ValueError(f"y_true must be (B, H, W) or (B, 1, H, W); got {arr.shape}")
    return arr


def summarize_ensemble(y_ens: np.ndarray) -> dict[str, np.ndarray]:
    """Per-cell ensemble statistics, each (B, H, W) float32.

    Keys: ``mean_depth``, ``std_depth``, ``q05``, ``q95``, ``exceedance_03`` (fraction of
    members with depth > 0.3 m) and ``exceedance_05`` (> 0.5 m).
    """
    ens = _as_ensemble(y_ens)
    q05, q95 = np.quantile(ens, [0.05, 0.95], axis=1)
    return {
        "mean_depth": ens.mean(axis=1),
        "std_depth": ens.std(axis=1),
        "q05": q05.astype(np.float32),
        "q95": q95.astype(np.float32),
        "exceedance_03": (ens > 0.3).mean(axis=1, dtype=np.float32),
        "exceedance_05": (ens > 0.5).mean(axis=1, dtype=np.float32),
    }


def crps_ensemble(y_ens: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Exact empirical CRPS per cell, ``mean|X - y| - 0.5 * mean|X - X'|`` over all N^2
    member pairs, returned as (B, H, W) float64.

    The pair term uses the sorted-sample identity
    ``sum_ij |x_i - x_j| = 2 * sum_k (2k - N + 1) * x_(k)`` (k = 0..N-1), which avoids the
    N^2 memory cost.
    """
    ens = _as_ensemble(y_ens).astype(np.float64)
    truth = _as_truth(y_true).astype(np.float64)
    n = ens.shape[1]
    abs_err = np.abs(ens - truth[:, None]).mean(axis=1)
    srt = np.sort(ens, axis=1)
    weights = (2.0 * np.arange(n) - n + 1.0).reshape(1, n, 1, 1)
    pair_mean = 2.0 * (weights * srt).sum(axis=1) / (n * n)
    return abs_err - 0.5 * pair_mean


def reliability_curve(prob: np.ndarray, outcome: np.ndarray, n_bins: int = RELIABILITY_BINS) -> dict[str, list]:
    """Reliability diagram data for probabilistic forecasts of a binary event.

    Bins are equal-width on [0, 1] (1.0 falls in the last bin). Empty bins report
    ``None`` for the predicted and observed values.

    Returns:
        ``{"bin_centers", "predicted_prob", "observed_freq", "bin_counts"}`` lists.
    """
    p = np.asarray(prob, dtype=np.float64).ravel()
    o = np.asarray(outcome, dtype=np.float64).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins)
    p_sum = np.bincount(idx, weights=p, minlength=n_bins)
    o_sum = np.bincount(idx, weights=o, minlength=n_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return {
        "bin_centers": [float(c) for c in centers],
        "predicted_prob": [float(p_sum[i] / counts[i]) if counts[i] else None for i in range(n_bins)],
        "observed_freq": [float(o_sum[i] / counts[i]) if counts[i] else None for i in range(n_bins)],
        "bin_counts": [int(c) for c in counts],
    }


def bootstrap_ci(values: np.ndarray, n_boot: int = BOOTSTRAP_SAMPLES, seed: int = 0) -> list[float]:
    """95% percentile-bootstrap interval of the mean over the first axis (test storms)."""
    v = np.asarray(values, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))
    return [float(q) for q in np.percentile(v[idx].mean(axis=1), [2.5, 97.5])]


def compute_uq_calibration(y_ens: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    """Calibration and sharpness of a depth ensemble against the truth.

    Returns:
        ``crps_global`` / ``crps_wet`` (mean CRPS over all cells / the union wet region
        ``(y_true > 0.05) | (ensemble mean > 0.05)``), ``crps_wet_true`` (over ``y_true > 0.05``
        only, the same cells for every model, so use it to compare models), ``mae_ens_mean_wet`` (the
        deterministic reference CRPS reduces to), ``brier_03`` / ``brier_05`` (over all
        cells), ``picp_90`` and ``mpiw_90`` (coverage and mean width of the [q05, q95]
        interval over wet ground-truth cells ``y_true > 0.05``), ``spread_wet_m``,
        ``reliability_curve`` for ``P(h > 0.3 m)`` and cell counts.
    """
    ens = _as_ensemble(y_ens)
    truth = _as_truth(y_true)
    if ens.shape[0] != truth.shape[0] or ens.shape[2:] != truth.shape[1:]:
        raise ValueError(f"shape mismatch: y_ens {ens.shape} vs y_true {truth.shape}")
    stats = summarize_ensemble(ens)
    crps = crps_ensemble(ens, truth)
    wet_union = (truth > WET_THRESHOLD_M) | (stats["mean_depth"] > WET_THRESHOLD_M)
    wet_true = truth > WET_THRESHOLD_M
    obs_03 = (truth > 0.3).astype(np.float64)
    obs_05 = (truth > 0.5).astype(np.float64)
    inside = (truth >= stats["q05"]) & (truth <= stats["q95"])
    width = stats["q95"] - stats["q05"]
    n_wet_union, n_wet_true = int(wet_union.sum()), int(wet_true.sum())
    return {
        "crps_global": float(crps.mean()),
        "crps_wet": float(crps[wet_union].mean()) if n_wet_union else 0.0,
        "crps_wet_true": float(crps[wet_true].mean()) if n_wet_true else 0.0,
        "mae_ens_mean_wet": float(np.abs(stats["mean_depth"] - truth)[wet_union].mean()) if n_wet_union else 0.0,
        "brier_03": float(((stats["exceedance_03"] - obs_03) ** 2).mean()),
        "brier_05": float(((stats["exceedance_05"] - obs_05) ** 2).mean()),
        "picp_90": float(inside[wet_true].mean()) if n_wet_true else 1.0,
        "mpiw_90": float(width[wet_true].mean()) if n_wet_true else 0.0,
        "spread_wet_m": float(stats["std_depth"][wet_union].mean()) if n_wet_union else 0.0,
        "reliability_curve": reliability_curve(stats["exceedance_03"], obs_03),
        "ensemble_size": int(ens.shape[1]),
        "n_samples": int(ens.shape[0]),
        "n_cells": int(truth.size),
        "n_wet_cells_union": n_wet_union,
        "n_wet_cells_true": n_wet_true,
    }
