"""Block B6: exposure damage modelling and robust CVaR_95 Pareto ranking of NbS strategies.

Losses are per-event (per test storm realization), not annualized: ``bcr`` compares the
mean avoided loss of one held-out event with the one-off intervention cost. It is not a
lifetime benefit-cost ratio, which would need event probabilities and a time horizon.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

DAMAGE_DEPTHS_M: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
DAMAGE_RATIOS: tuple[float, ...] = (0.0, 0.25, 0.45, 0.70, 0.85, 1.0)
CVAR_ALPHA: float = 0.95
BOOTSTRAP_SAMPLES: int = 2000
BASELINE: str = "baseline"
STRATEGY_ORDER: tuple[str, ...] = ("baseline", "mangrove_buffer", "wetland_detention", "hybrid_nbs")


def depth_to_damage_ratio(depth_m: np.ndarray) -> np.ndarray:
    """JRC-style piecewise-linear depth-damage curve, clipped to [0, 1]."""
    ratio = np.interp(np.asarray(depth_m, dtype=np.float64), DAMAGE_DEPTHS_M, DAMAGE_RATIOS)
    return np.clip(ratio, 0.0, 1.0)


def compute_realization_losses(depth_samples: np.ndarray, asset_value_musd: np.ndarray,
                               population_count: np.ndarray, pop_thresh_m: float = 0.3
                               ) -> tuple[np.ndarray, np.ndarray]:
    """Economic damage (M USD) and exposed population for every depth realization.

    Args:
        depth_samples: Depth maps (..., H, W), e.g. (storms, members, H, W).
        asset_value_musd: Asset value per cell (H, W).
        population_count: Residents per cell (H, W).
        pop_thresh_m: Depth above which residents count as exposed.

    Returns:
        ``(loss_musd, pop_exposed)``, each with the leading shape of ``depth_samples``.
    """
    depth = np.asarray(depth_samples, dtype=np.float64)
    assets = np.asarray(asset_value_musd, dtype=np.float64)
    pop = np.asarray(population_count, dtype=np.float64)
    loss = (depth_to_damage_ratio(depth) * assets).sum(axis=(-2, -1))
    exposed = ((depth > pop_thresh_m) * pop).sum(axis=(-2, -1))
    return loss, exposed


def cvar(losses: np.ndarray, alpha: float = CVAR_ALPHA) -> float:
    """Mean of the worst ``ceil((1 - alpha) * K)`` losses."""
    flat = np.sort(np.asarray(losses, dtype=np.float64).ravel())[::-1]
    k = max(1, math.ceil(round((1.0 - alpha) * flat.size, 9)))
    return float(flat[:k].mean())


def pareto_optimal(cost: np.ndarray, risk: np.ndarray) -> np.ndarray:
    """Boolean mask of points not dominated when minimizing both ``cost`` and ``risk``."""
    cost, risk = np.asarray(cost, dtype=np.float64), np.asarray(risk, dtype=np.float64)
    keep = np.ones(cost.size, dtype=bool)
    for i in range(cost.size):
        dominated = (cost <= cost[i]) & (risk <= risk[i]) & ((cost < cost[i]) | (risk < risk[i]))
        keep[i] = not dominated.any()
    return keep


def strategy_realizations(values: np.ndarray, storm_ids: np.ndarray, nbs_types: np.ndarray
                          ) -> dict[str, np.ndarray]:
    """Group per-row realization arrays (rows, members) into ``{nbs: (storms, members)}``
    with storms sorted by id, so strategies are paired storm by storm."""
    sids, types = np.asarray(storm_ids), np.asarray(nbs_types).astype(str)
    common = sorted(set.intersection(*(set(sids[types == n].tolist()) for n in STRATEGY_ORDER)))
    out = {}
    for nbs in STRATEGY_ORDER:
        rows = [int(np.flatnonzero((sids == s) & (types == nbs))[0]) for s in common]
        out[nbs] = np.asarray(values)[rows]
    return out


def bootstrap_storms(loss_by: dict[str, np.ndarray], best: str, n_boot: int = BOOTSTRAP_SAMPLES, seed: int = 0
                     ) -> dict[str, dict[str, list[float]]]:
    """95% intervals from resampling test storms, using the same draw for every strategy.

    Returns ``{nbs: {"avoided", "cvar_reduction", "minus_best": [low, high]}}`` where
    ``minus_best`` is the expected-loss difference to strategy ``best``.
    """
    n_storms = len(loss_by[BASELINE])
    draws = np.random.default_rng(seed).integers(0, n_storms, (n_boot, n_storms))
    mean = {n: v.mean(axis=1)[draws].mean(axis=1) for n, v in loss_by.items()}
    tail = {n: np.asarray([cvar(v[d]) for d in draws]) for n, v in loss_by.items()}

    def ci(a: np.ndarray) -> list[float]:
        return [float(q) for q in np.percentile(a, [2.5, 97.5])]

    return {n: {"avoided": ci(mean[BASELINE] - mean[n]), "cvar_reduction": ci(tail[BASELINE] - tail[n]),
                "minus_best": ci(mean[n] - mean[best])} for n in loss_by}


def rank_nbs_strategies(y_ens: np.ndarray, storm_ids: np.ndarray, nbs_types: np.ndarray,
                        asset_value_musd: np.ndarray, population_count: np.ndarray,
                        costs_musd: dict[str, float]) -> pd.DataFrame:
    """Risk metrics of all four strategies over every (test storm x ensemble member).

    Args:
        y_ens: Depth ensembles (rows, members, H, W) or (rows, H, W) for a single realization.
        storm_ids, nbs_types: Per-row storm id and strategy.
        asset_value_musd, population_count: Exposure grids (H, W).
        costs_musd: Strategy cost in M USD.

    Returns:
        One row per strategy with ``nbs_type, cost_musd, expected_loss_musd,
        avoided_loss_musd, cvar_95_loss_musd, cvar_95_reduction_musd,
        population_exposed_mean, population_protected_mean, bcr, cvar_efficiency,
        is_pareto_optimal, n_realizations``, plus ``loss_minus_best_musd`` (expected loss
        minus that of the lowest-loss strategy) and 95% storm-bootstrap bounds ``*_lo`` /
        ``*_hi`` for the avoided loss, CVaR reduction and ``loss_minus_best``.
    """
    ens = np.asarray(y_ens)
    if ens.ndim == 3:
        ens = ens[:, None]
    loss, pop = compute_realization_losses(ens, asset_value_musd, population_count)
    loss_by, pop_by = strategy_realizations(loss, storm_ids, nbs_types), strategy_realizations(pop, storm_ids, nbs_types)
    base_el, base_cvar = float(loss_by[BASELINE].mean()), cvar(loss_by[BASELINE])
    base_pop = float(pop_by[BASELINE].mean())
    best = min(STRATEGY_ORDER, key=lambda n: float(loss_by[n].mean()))
    ci = bootstrap_storms(loss_by, best)
    rows = []
    for nbs in STRATEGY_ORDER:
        el, cv, cost = float(loss_by[nbs].mean()), cvar(loss_by[nbs]), float(costs_musd[nbs])
        avoided, cv_red = base_el - el, base_cvar - cv
        rows.append({
            "nbs_type": nbs, "cost_musd": cost, "expected_loss_musd": el, "avoided_loss_musd": avoided,
            "cvar_95_loss_musd": cv, "cvar_95_reduction_musd": cv_red,
            "population_exposed_mean": float(pop_by[nbs].mean()),
            "population_protected_mean": base_pop - float(pop_by[nbs].mean()),
            "bcr": avoided / cost if cost > 0 else float("nan"),
            "cvar_efficiency": cv_red / cost if cost > 0 else float("nan"),
            "n_realizations": int(loss_by[nbs].size),
            "loss_minus_best_musd": el - float(loss_by[best].mean()),
            "avoided_loss_lo": ci[nbs]["avoided"][0], "avoided_loss_hi": ci[nbs]["avoided"][1],
            "cvar_95_reduction_lo": ci[nbs]["cvar_reduction"][0], "cvar_95_reduction_hi": ci[nbs]["cvar_reduction"][1],
            "loss_minus_best_lo": ci[nbs]["minus_best"][0], "loss_minus_best_hi": ci[nbs]["minus_best"][1],
        })
    df = pd.DataFrame(rows)
    df["is_pareto_optimal"] = pareto_optimal(df["cost_musd"].to_numpy(), df["cvar_95_loss_musd"].to_numpy())
    return df
