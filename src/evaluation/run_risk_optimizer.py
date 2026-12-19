"""Block B6: rank NbS strategies from the cached test ensembles.

Run: ``python -m src.evaluation.run_risk_optimizer [--model phys|std]``

Reads ``outputs/metrics/test_ensembles.npz`` and ``data/processed/exposure.npz``; writes
``outputs/metrics/nbs_ranking.csv`` and ``outputs/metrics/loss_distributions.npz``
(``loss_<nbs>`` / ``pop_<nbs>`` arrays (storms, members) from the twin, plus
``loss_true_<nbs>`` from the simulator for reference).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.nbs_params import NBS_COSTS_MUSD
from src.evaluation.risk_optimizer import (STRATEGY_ORDER, compute_realization_losses, rank_nbs_strategies,
                                           strategy_realizations)
from src.utils.seed import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)


def run_risk_optimizer(config: dict[str, Any], model: str = "phys") -> pd.DataFrame:
    """Compute and save the strategy ranking and per-strategy loss distributions."""
    metrics_dir = Path(config["paths"]["metrics"])
    with np.load(metrics_dir / "test_ensembles.npz", allow_pickle=False) as npz:
        key = f"y_ens_{model}"
        if key not in npz.files:
            raise KeyError(f"{key} not in test_ensembles.npz; run src.evaluation.run_uq_counterfactual first")
        y_ens, y_true = npz[key], npz["y_true"]
        storm_ids, nbs_types = npz["storm_ids"], npz["nbs_types"]
    with np.load(Path(config["paths"]["data_processed"]) / "exposure.npz", allow_pickle=False) as npz:
        assets, pop = npz["asset_value_musd"], npz["population_count"]

    df = rank_nbs_strategies(y_ens, storm_ids, nbs_types, assets, pop, NBS_COSTS_MUSD)
    df.insert(1, "model", f"diffusion_{model}")
    sim = rank_nbs_strategies(y_true, storm_ids, nbs_types, assets, pop, NBS_COSTS_MUSD)
    df["sim_expected_loss_musd"] = sim["expected_loss_musd"].to_numpy()
    df["sim_avoided_loss_musd"] = sim["avoided_loss_musd"].to_numpy()
    df.to_csv(metrics_dir / "nbs_ranking.csv", index=False, encoding="utf-8")

    loss, popx = compute_realization_losses(y_ens, assets, pop)
    loss_true, _ = compute_realization_losses(y_true, assets, pop)
    by_loss = strategy_realizations(loss, storm_ids, nbs_types)
    by_pop = strategy_realizations(popx, storm_ids, nbs_types)
    by_true = strategy_realizations(loss_true, storm_ids, nbs_types)
    arrays = {f"loss_{n}": by_loss[n] for n in STRATEGY_ORDER}
    arrays.update({f"pop_{n}": by_pop[n] for n in STRATEGY_ORDER})
    arrays.update({f"loss_true_{n}": by_true[n] for n in STRATEGY_ORDER})
    arrays["strategies"] = np.asarray(STRATEGY_ORDER)
    np.savez_compressed(metrics_dir / "loss_distributions.npz", **arrays)
    logger.info("Saved nbs_ranking.csv and loss_distributions.npz")
    return df


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Block B6: CVaR_95 Pareto ranking of NbS strategies.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model", default="phys", choices=["phys", "std"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    df = run_risk_optimizer(load_config(args.config), model=args.model)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 3):
        print(df.drop(columns=["model"]))


if __name__ == "__main__":
    main()
