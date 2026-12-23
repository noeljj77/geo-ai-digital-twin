"""Block B5: counterfactual fidelity of NbS effects.

For every held-out storm the twin's predicted change ``delta_gen = base_gen - nbs_gen``
is compared with the simulator's ``delta_true = true_base - true_nbs`` for each NbS.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.evaluation.uq_metrics import bootstrap_ci

BASELINE: str = "baseline"
NBS_TYPES: tuple[str, ...] = ("mangrove_buffer", "wetland_detention", "hybrid_nbs")


def _maps(arr: np.ndarray) -> np.ndarray:
    """(B, H, W) float64 from (B, H, W) or (B, 1, H, W)."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 4 and a.shape[1] == 1:
        a = a[:, 0]
    if a.ndim != 3:
        raise ValueError(f"expected (B, H, W) or (B, 1, H, W); got {a.shape}")
    return a


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    """Pearson correlation, ``None`` when either input is constant."""
    a, b = a.ravel(), b.ravel()
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return None
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


def pair_storms(storm_ids: np.ndarray, nbs_types: np.ndarray) -> tuple[dict[int, dict[str, int]], list[int]]:
    """Map ``storm_id -> {nbs_type: row index}`` and list storms lacking a baseline or
    any of the three NbS variants."""
    table: dict[int, dict[str, int]] = {}
    for row, (sid, nbs) in enumerate(zip(np.asarray(storm_ids).tolist(), np.asarray(nbs_types).tolist())):
        table.setdefault(int(sid), {})[str(nbs)] = row
    incomplete = [sid for sid, rows in table.items() if BASELINE not in rows or any(n not in rows for n in NBS_TYPES)]
    return table, sorted(incomplete)


def _summary(dg: list[np.ndarray], dt: list[np.ndarray], red_true: list[float], red_gen: list[float]
             ) -> dict[str, Any]:
    g, t = np.concatenate([d.ravel() for d in dg]), np.concatenate([d.ravel() for d in dt])
    rt, rg = np.asarray(red_true), np.asarray(red_gen)
    return {
        "n_pairs": len(dg),
        "delta_rmse_m": float(np.sqrt(np.mean((g - t) ** 2))),
        "delta_mae_m": float(np.mean(np.abs(g - t))),
        "delta_pearson_r": _pearson(g, t),
        "true_vol_reduction_pct": float(rt.mean()),
        "gen_vol_reduction_pct": float(rg.mean()),
        "vol_reduction_abs_err_pct": float(np.abs(rg - rt).mean()),
        "sign_agreement": float(np.mean(np.sign(rg) == np.sign(rt))),
    }


def evaluate_counterfactual_fidelity(y_ens_mean: np.ndarray, y_true: np.ndarray, storm_ids: np.ndarray,
                                     nbs_types: np.ndarray, valid_mask: np.ndarray | None = None
                                     ) -> dict[str, Any]:
    """Compare predicted and simulated NbS depth reductions storm by storm.

    Args:
        y_ens_mean: Ensemble-mean depth per test scenario (B, H, W) or (B, 1, H, W), metres.
        y_true: Simulated depth (same shape).
        storm_ids: Storm id per row (B,).
        nbs_types: NbS strategy per row (B,).
        valid_mask: Optional (H, W) boolean mask of cells used for volumes and deltas
            (e.g. land cells, excluding the fixed-stage coastal boundary).

    Returns:
        ``{"per_nbs": {nbs: metrics}, "overall": metrics, "n_storms_matched",
        "matched_storms", "unmatched_storms", "per_storm"}``. Metrics: ``delta_rmse_m``,
        ``delta_mae_m``, ``delta_pearson_r`` (pooled over cells and storms),
        ``true_vol_reduction_pct`` / ``gen_vol_reduction_pct`` (mean of per-storm
        ``100 * (V_base - V_nbs) / V_base``), ``vol_reduction_abs_err_pct`` (mean
        per-storm absolute difference) and ``sign_agreement``. Per-NbS entries add 95%
        bootstrap intervals over storms, ``true_`` / ``gen_vol_reduction_ci95``.
    """
    gen, true = _maps(y_ens_mean), _maps(y_true)
    if gen.shape != true.shape:
        raise ValueError(f"shape mismatch {gen.shape} vs {true.shape}")
    mask = np.ones(gen.shape[1:], dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    table, incomplete = pair_storms(storm_ids, nbs_types)
    matched = sorted(sid for sid in table if sid not in incomplete)
    acc: dict[str, dict[str, list]] = {n: {"dg": [], "dt": [], "rt": [], "rg": []} for n in NBS_TYPES}
    per_storm: list[dict[str, Any]] = []
    for sid in matched:
        rows = table[sid]
        b = rows[BASELINE]
        vt_b, vg_b = true[b][mask].sum(), gen[b][mask].sum()
        for nbs in NBS_TYPES:
            r = rows[nbs]
            d_true = (true[b] - true[r])[mask]
            d_gen = (gen[b] - gen[r])[mask]
            red_t = 100.0 * (vt_b - true[r][mask].sum()) / max(vt_b, 1e-8)
            red_g = 100.0 * (vg_b - gen[r][mask].sum()) / max(vg_b, 1e-8)
            for key, val in (("dg", d_gen), ("dt", d_true), ("rt", float(red_t)), ("rg", float(red_g))):
                acc[nbs][key].append(val)
            per_storm.append({"storm_id": sid, "nbs_type": nbs, "true_vol_reduction_pct": float(red_t),
                              "gen_vol_reduction_pct": float(red_g),
                              "delta_rmse_m": float(np.sqrt(np.mean((d_gen - d_true) ** 2)))})
    if not matched:
        raise ValueError("no storm has a baseline and all three NbS variants")
    per_nbs = {n: {**_summary(a["dg"], a["dt"], a["rt"], a["rg"]), "true_vol_reduction_ci95": bootstrap_ci(a["rt"]),
                   "gen_vol_reduction_ci95": bootstrap_ci(a["rg"])} for n, a in acc.items()}
    overall = _summary(sum((a["dg"] for a in acc.values()), []), sum((a["dt"] for a in acc.values()), []),
                       sum((a["rt"] for a in acc.values()), []), sum((a["rg"] for a in acc.values()), []))
    return {
        "per_nbs": per_nbs,
        "overall": overall,
        "n_storms_matched": len(matched),
        "matched_storms": matched,
        "unmatched_storms": incomplete,
        "per_storm": per_storm,
    }
