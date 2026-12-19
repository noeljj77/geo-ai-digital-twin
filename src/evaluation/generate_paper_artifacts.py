"""Block B7: benchmark table (CSV + LaTeX booktabs) and the five 300-DPI paper figures.

Run: ``python -m src.evaluation.generate_paper_artifacts``

Inputs: ``metadata.csv``, ``*_test_metrics.json``, ``uq_metrics.json``,
``counterfactual_metrics.json``, ``test_ensembles.npz``, ``nbs_ranking.csv``,
``xai_channel_importance.csv`` and ``xai_maps.npz``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from src.utils.seed import DEFAULT_CONFIG_PATH, load_config  # noqa: E402

logger = logging.getLogger(__name__)

DPI: int = 300
ENSEMBLE_REF: int = 20
SMOOTH_SIGMA_PX: float = 1.5
FIGURES: tuple[str, ...] = ("fig1_counterfactual_comparison.png", "fig2_uncertainty_exceedance.png",
                            "fig3_cvar_pareto_ranking.png", "fig4_xai_attribution.png",
                            "fig5_speedup_benchmark.png")
NBS_LABELS: dict[str, str] = {"baseline": "Baseline", "mangrove_buffer": "Mangrove", "wetland_detention": "Wetland",
                              "hybrid_nbs": "Hybrid"}
TABLE_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("rmse_all_m", "RMSE (m)", "{:.3f}"), ("rmse_wet_m", "RMSE$_{wet}$ (m)", "{:.3f}"),
    ("csi_01", "CSI$_{0.1}$", "{:.3f}"), ("csi_03", "CSI$_{0.3}$", "{:.3f}"),
    ("volume_bias_pct", "Vol. bias (\\%)", "{:+.1f}"), ("crps_wet_m", "CRPS$_{wet}$ (m)", "{:.3f}"),
    ("picp_90", "PICP$_{90}$", "{:.2f}"), ("cf_vol_err_pct", "$\\Delta$Vol err (pp)", "{:.2f}"),
    ("single_ms", "1 run (ms)", "{:.1f}"), ("ensemble20_ms", "20 runs (ms)", "{:.0f}"),
    ("speedup_vs_solver", "Speed-up", "{:.1f}x"),
)


def _json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        logger.warning("missing %s", path)
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def build_benchmark_table(config: dict[str, Any]) -> pd.DataFrame:
    """One row per model; the solver row carries only its measured latency.

    ``ensemble20_ms`` is the wall time of 20 realizations for one scenario: 20 solver
    runs, 20 U-Net passes, or the diffusion twin's measured ensemble time rescaled to 20
    members when it was measured with another size (smoke runs).
    """
    metrics_dir = Path(config["paths"]["metrics"])
    meta = pd.read_csv(Path(config["paths"]["data_processed"]) / "metadata.csv")
    solver_ms = float(meta["sim_time_ms"].mean())
    uq = _json(metrics_dir / "uq_metrics.json") or {}
    cf = _json(metrics_dir / "counterfactual_metrics.json") or {}
    rows: list[dict[str, Any]] = [{"model": "Hydrodynamic simulator", "single_ms": solver_ms,
                                   "ensemble20_ms": ENSEMBLE_REF * solver_ms}]
    unet = _json(metrics_dir / "unet_test_metrics.json")
    if unet:
        rows.append({"model": "Deterministic U-Net", "rmse_all_m": unet["rmse_all"], "rmse_wet_m": unet["rmse_wet"],
                     "csi_01": unet["csi_01"], "csi_03": unet["csi_03"], "volume_bias_pct": unet["volume_bias_pct"],
                     "single_ms": unet["avg_inference_ms"], "ensemble20_ms": ENSEMBLE_REF * unet["avg_inference_ms"]})
    for name, label in (("diffusion_std", "Standard diffusion"), ("diffusion_phys", "Physics-guided diffusion")):
        m = _json(metrics_dir / f"{name}_test_metrics.json")
        if not m:
            continue
        row = {"model": label, "rmse_all_m": m["rmse_all"], "rmse_wet_m": m["rmse_wet"], "csi_01": m["csi_01"],
               "csi_03": m["csi_03"], "volume_bias_pct": m["volume_bias_pct"],
               "single_ms": m["single_sample_inference_ms"],
               "ensemble20_ms": m["avg_ensemble_inference_ms"] * ENSEMBLE_REF / max(m["ensemble_size"], 1)}
        if name in uq:
            row.update({"crps_wet_m": uq[name]["crps_wet"], "picp_90": uq[name]["picp_90"],
                        "brier_03": uq[name]["brier_03"]})
        if name in cf:
            row["cf_vol_err_pct"] = cf[name]["overall"]["vol_reduction_abs_err_pct"]
        rows.append(row)
    df = pd.DataFrame(rows)
    for col, _, _ in TABLE_COLUMNS:
        if col not in df:
            df[col] = np.nan
    df["speedup_vs_solver"] = df["ensemble20_ms"].iloc[0] / df["ensemble20_ms"]
    return df


def to_latex_booktabs(df: pd.DataFrame) -> str:
    """Render the benchmark table as a booktabs ``tabular`` (no jinja2 dependency)."""
    cols = [c for c in TABLE_COLUMNS if c[0] in df]
    lines = ["\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule",
             "Model & " + " & ".join(h for _, h, _ in cols) + " \\\\", "\\midrule"]
    for _, row in df.iterrows():
        cells = ["--" if pd.isna(row[c]) else fmt.format(row[c]) for c, _, fmt in cols]
        lines.append(f"{row['model']} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def _severest_storm(ens: dict[str, np.ndarray]) -> dict[str, int]:
    types = ens["nbs_types"].astype(str)
    base = np.flatnonzero(types == "baseline")
    sid = int(ens["storm_ids"][base[np.argmax(ens["y_true"][base].sum(axis=(1, 2)))]])
    return {n: int(np.flatnonzero((ens["storm_ids"] == sid) & (types == n))[0]) for n in NBS_LABELS}


def _imshow(ax: plt.Axes, img: np.ndarray, title: str, **kw: Any) -> Any:
    im = ax.imshow(img, origin="upper", **kw)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def fig1_counterfactual(ens: dict[str, np.ndarray], rows: dict[str, int], path: Path) -> None:
    """Top: predicted mean depth per strategy; bottom: true vs predicted reduction."""
    mean = ens["y_ens_phys"].mean(axis=1)
    vmax = float(np.percentile(mean[list(rows.values())], 99.5))
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), constrained_layout=True)
    for ax, (n, r) in zip(axes[0], rows.items()):
        im = _imshow(ax, mean[r], f"{NBS_LABELS[n]}: predicted mean depth", cmap="Blues", vmin=0, vmax=vmax)
    fig.colorbar(im, ax=axes[0], shrink=0.8, label="depth (m)")
    deltas = []
    for n in ("mangrove_buffer", "hybrid_nbs"):
        deltas.append((f"{NBS_LABELS[n]}: true $\\Delta h$", ens["y_true"][rows["baseline"]] - ens["y_true"][rows[n]]))
        deltas.append((f"{NBS_LABELS[n]}: predicted $\\Delta h$", mean[rows["baseline"]] - mean[rows[n]]))
    lim = max(float(np.percentile(np.abs(d), 99.5)) for _, d in deltas) or 1e-3
    for ax, (title, d) in zip(axes[1], deltas):
        im = _imshow(ax, d, title, cmap="RdBu", vmin=-lim, vmax=lim)
    fig.colorbar(im, ax=axes[1], shrink=0.8, label="depth reduction (m)")
    fig.suptitle(f"Counterfactual NbS comparison, severest test storm (id {int(ens['storm_ids'][rows['baseline']])})")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fig2_uncertainty(ens: dict[str, np.ndarray], row: int, uq: dict[str, Any] | None, path: Path) -> None:
    """Mean, spread and exceedance for the severest baseline scenario + reliability."""
    members = ens["y_ens_phys"][row]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    for ax, img, title, kw in ((axes[0], members.mean(0), "Mean depth (m)", {"cmap": "Blues"}),
                               (axes[1], members.std(0), "Ensemble std dev (m)", {"cmap": "magma"}),
                               (axes[2], (members > 0.5).mean(0), "P(h > 0.5 m)",
                                {"cmap": "viridis", "vmin": 0, "vmax": 1})):
        fig.colorbar(_imshow(ax, img, title, **kw), ax=ax, shrink=0.8)
    ax = axes[3]
    ax.plot([0, 1], [0, 1], color="0.6", ls="--", lw=1, label="perfect")
    for name, label, color in (("diffusion_phys", "Physics-guided", "C0"), ("diffusion_std", "Standard", "C1")):
        if uq and name in uq:
            rc = uq[name]["reliability_curve"]
            pts = [(p, o) for p, o in zip(rc["predicted_prob"], rc["observed_freq"]) if p is not None]
            ax.plot(*zip(*pts), marker="o", color=color, label=label)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="forecast P(h > 0.3 m)", ylabel="observed frequency",
           title="Reliability (test set)")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fig3_pareto(ranking: pd.DataFrame, path: Path) -> None:
    """Cost vs CVaR_95 with the Pareto frontier, and benefit-cost ratios."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    par = ranking[ranking["is_pareto_optimal"]].sort_values("cost_musd")
    a1.plot(par["cost_musd"], par["cvar_95_loss_musd"], color="C3", lw=1.5, label="Pareto frontier")
    for _, r in ranking.iterrows():
        a1.scatter(r["cost_musd"], r["cvar_95_loss_musd"], s=60, color="C3" if r["is_pareto_optimal"] else "0.5",
                   zorder=3)
        a1.annotate(NBS_LABELS[r["nbs_type"]], (r["cost_musd"], r["cvar_95_loss_musd"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=9)
    a1.set(xlabel="intervention cost (M USD)", ylabel="CVaR$_{95}$ event loss (M USD)",
           title="Cost vs tail risk")
    a1.legend(fontsize=8)
    nbs = ranking[ranking["nbs_type"] != "baseline"]
    bars = a2.bar([NBS_LABELS[n] for n in nbs["nbs_type"]], nbs["bcr"], color=["C2", "C0", "C4"][:len(nbs)])
    a2.axhline(1.0, color="0.4", ls="--", lw=1)
    a2.bar_label(bars, fmt="%.2f", fontsize=9)
    a2.set(ylabel="benefit-cost ratio (per event)", title="Benefit-cost ratio")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fig4_xai(imp: pd.DataFrame, maps: dict[str, np.ndarray], path: Path) -> None:
    """Channel importance bars and the severest scenario's spatial attribution."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    y = np.arange(len(imp))
    has_unet = "importance_pct_unet" in imp
    h = 0.4 if has_unet else 0.7
    a1.barh(y - (h / 2 if has_unet else 0), imp["importance_pct"], height=h, color="C0", label="Physics-guided twin")
    if has_unet:
        a1.barh(y + h / 2, imp["importance_pct_unet"], height=h, color="C1", label="U-Net")
    a1.set_yticks(y, imp["channel_name"])
    a1.invert_yaxis()
    a1.set(xlabel="Integrated Gradients importance (%)", title="Input channel importance")
    a1.legend(fontsize=8)
    dem = maps["dem"]
    att = gaussian_filter(maps["spatial_attribution"][0].astype(np.float64), sigma=SMOOTH_SIGMA_PX)
    lim = float(np.percentile(np.abs(att), 99.5)) or 1e-6
    im = a2.imshow(att, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="upper")
    a2.contour(dem, levels=10, colors="k", linewidths=0.4, alpha=0.6)
    a2.set_xticks([])
    a2.set_yticks([])
    a2.set_title(f"Spatial attribution (sum over channels, Gaussian sigma {SMOOTH_SIGMA_PX} px) with DEM contours\n"
                 f"storm {int(maps['storm_ids'][0])}, {maps['nbs_types'][0]}", fontsize=9)
    fig.colorbar(im, ax=a2, shrink=0.8, label="attribution to volume")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fig5_speed(table: pd.DataFrame, path: Path) -> None:
    """Log-scale runtime of 20 realizations per scenario with speed-up labels."""
    keep = table[table["model"].isin(["Hydrodynamic simulator", "Deterministic U-Net", "Physics-guided diffusion"])]
    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    bars = ax.bar(keep["model"], keep["ensemble20_ms"] / 1000.0, color=["0.5", "C1", "C0"][:len(keep)])
    ax.set_yscale("log")
    ax.set(ylabel="wall time for 20 realizations (s, log)", title="Inference cost per scenario (RTX 3060 Laptop)")
    labels = ["reference" if i == 0 else f"{s:.1f}x faster" for i, s in enumerate(keep["speedup_vs_solver"])]
    ax.bar_label(bars, labels=labels, fontsize=9)
    ax.margins(y=0.25)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def generate_paper_artifacts(config: dict[str, Any]) -> dict[str, Path]:
    """Write the benchmark table and the five figures; return their paths."""
    metrics_dir, fig_dir = Path(config["paths"]["metrics"]), Path(config["paths"]["figures"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    table = build_benchmark_table(config)
    table.to_csv(metrics_dir / "benchmark_table.csv", index=False, encoding="utf-8")
    (metrics_dir / "benchmark_table.tex").write_text(to_latex_booktabs(table), encoding="utf-8")
    with np.load(metrics_dir / "test_ensembles.npz", allow_pickle=False) as npz:
        ens = {k: npz[k] for k in npz.files}
    with np.load(metrics_dir / "xai_maps.npz", allow_pickle=False) as npz:
        maps = {k: npz[k] for k in npz.files}
    rows = _severest_storm(ens)
    out = {name: fig_dir / name for name in FIGURES}
    fig1_counterfactual(ens, rows, out[FIGURES[0]])
    fig2_uncertainty(ens, rows["baseline"], _json(metrics_dir / "uq_metrics.json"), out[FIGURES[1]])
    fig3_pareto(pd.read_csv(metrics_dir / "nbs_ranking.csv"), out[FIGURES[2]])
    fig4_xai(pd.read_csv(metrics_dir / "xai_channel_importance.csv"), maps, out[FIGURES[3]])
    fig5_speed(table, out[FIGURES[4]])
    out["benchmark_csv"] = metrics_dir / "benchmark_table.csv"
    out["benchmark_tex"] = metrics_dir / "benchmark_table.tex"
    logger.info("Saved benchmark table and %d figures to %s", len(FIGURES), fig_dir)
    return out


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Block B7: benchmark table and paper figures.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    generate_paper_artifacts(load_config(args.config))
    cfg = load_config(args.config)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.precision", 3):
        print(pd.read_csv(Path(cfg["paths"]["metrics"]) / "benchmark_table.csv"))


if __name__ == "__main__":
    main()
