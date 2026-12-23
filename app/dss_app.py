"""Block B7: Streamlit decision-support app for NbS flood adaptation scenarios.

Launch: ``streamlit run app/dss_app.py``

The inference engine :func:`run_dss_inference` is pure Python, so tests call it
headlessly. The app only loads trained artifacts; it never trains.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import load_processed_data, normalize_x  # noqa: E402
from src.data.hydro_simulator import resolve_device  # noqa: E402
from src.evaluation.risk_optimizer import compute_realization_losses, cvar  # noqa: E402
from src.models.unet_baseline import DeterministicFloodUNet  # noqa: E402
from src.training.train_diffusion import load_diffusion_checkpoint  # noqa: E402
from src.utils.seed import DEFAULT_CONFIG_PATH, load_config  # noqa: E402

NBS_OPTIONS: tuple[str, ...] = ("baseline", "mangrove_buffer", "wetland_detention", "hybrid_nbs")
NBS_LABELS: dict[str, str] = {"baseline": "No intervention", "mangrove_buffer": "Mangrove buffer",
                              "wetland_detention": "Wetland storage", "hybrid_nbs": "Hybrid"}
FOOTPRINT_CHANNEL, RAIN_CHANNEL, DURATION_CHANNEL, SURGE_CHANNEL = 5, 6, 7, 8
FLOODED_THRESHOLD_M: float = 0.1
DSS_SEED: int = 2024
CVAR_MIN_MEMBERS: int = 21  # with fewer members the worst 5% is a single realization


def forcing_warnings(config: dict[str, Any], peak_rain_mm_hr: float, storm_surge_m: float) -> list[str]:
    """Messages for storm forcing outside the range the models were trained on."""
    ranges = config["data"]["storm_ranges"]
    out = []
    for label, key, value, unit in (("Peak rain", "peak_rain_mm_hr", peak_rain_mm_hr, "mm/hr"),
                                    ("Storm surge", "storm_surge_m", storm_surge_m, "m")):
        lo, hi = ranges[key]
        if not lo - 1e-6 <= value <= hi + 1e-6:
            out.append(f"{label} {value:.1f} {unit} is outside the training range {lo:g} to {hi:g} {unit}. "
                       "The prediction is an extrapolation and may be badly wrong.")
    return out


def load_dss_assets(config_path: str | Path = DEFAULT_CONFIG_PATH, device: str = "auto") -> dict[str, Any]:
    """Load the twin (``diffusion_phys.pt``, else ``unet_baseline.pt``), data, exposure and ranking."""
    config = load_config(config_path)
    dev = resolve_device(device)
    models_dir, metrics_dir = Path(config["paths"]["models"]), Path(config["paths"]["metrics"])
    phys = models_dir / "diffusion_phys.pt"
    if phys.is_file():
        model, ckpt = load_diffusion_checkpoint(phys, dev)
        kind = "diffusion_phys"
    else:
        ckpt = torch.load(models_dir / "unet_baseline.pt", map_location=dev, weights_only=True)
        model = DeterministicFloodUNet(**ckpt["model_kwargs"]).to(dev).eval()
        model.load_state_dict(ckpt["model_state"])
        kind = "unet_baseline"
    data = load_processed_data(config)
    test_idx = np.asarray(data["splits"]["test_indices"], dtype=np.int64)
    with np.load(Path(config["paths"]["data_processed"]) / "exposure.npz", allow_pickle=False) as npz:
        exposure = {k: npz[k] for k in npz.files}
    with np.load(Path(config["paths"]["data_raw"]) / "base_terrain.npz", allow_pickle=False) as npz:
        coast, river = npz["coast_mask"].astype(bool), npz["channel_mask"].astype(bool)
    ranking_path = metrics_dir / "nbs_ranking.csv"
    return {
        "config": config, "device": dev, "model": model, "model_kind": kind, "norm_stats": ckpt["norm_stats"],
        "X": data["X"], "storm_ids": np.asarray(data["storm_ids"]),
        "nbs_types": np.asarray(data["nbs_types"]).astype(str), "test_indices": test_idx,
        "test_storms": sorted(set(np.asarray(data["storm_ids"])[test_idx].tolist())),
        "asset_value_musd": exposure["asset_value_musd"], "population_count": exposure["population_count"],
        "coast_mask": coast, "river_mask": river,
        "ranking": pd.read_csv(ranking_path) if ranking_path.is_file() else None,
    }


def _row(assets: dict[str, Any], storm_id: int, nbs: str) -> int:
    sel = (assets["storm_ids"] == storm_id) & (assets["nbs_types"] == nbs)
    rows = np.flatnonzero(sel)
    if rows.size == 0:
        raise KeyError(f"no scenario for storm {storm_id} / {nbs}")
    return int(rows[0])


def run_dss_inference(storm_index: int, rain_mult: float, surge_offset_m: float, nbs_type: str, n_samples: int,
                      num_steps: int, assets_bundle: dict[str, Any]) -> dict[str, Any]:
    """Generate the chosen strategy and the baseline under modified storm forcing.

    Args:
        storm_index: Position in the sorted list of held-out test storms.
        rain_mult: Multiplier on peak rainfall intensity.
        surge_offset_m: Added to the peak storm surge (result clamped at 0).
        nbs_type: One of :data:`NBS_OPTIONS`.
        n_samples: Ensemble members (ignored by the deterministic U-Net fallback).
        num_steps: DDIM steps.
        assets_bundle: Output of :func:`load_dss_assets`.

    Returns:
        KPIs ``peak_depth_m, flooded_area_km2, expected_loss_musd, cvar_95_loss_musd,
        avoided_loss_musd, inference_ms``, the same depth and area
        without sea and river cells (``peak_land_depth_m, flooded_land_km2``), and (H, W) maps ``mean_depth,
        delta_vs_baseline, exceedance_03, std_depth``, and ``warnings`` (list of messages
        when the forcing leaves the training range).
    """
    a = assets_bundle
    if nbs_type not in NBS_OPTIONS:
        raise ValueError(f"unknown nbs_type {nbs_type}")
    storm_id = int(a["test_storms"][storm_index])
    x_raw = a["X"][[_row(a, storm_id, "baseline"), _row(a, storm_id, nbs_type)]].astype(np.float32).copy()
    x_raw[:, RAIN_CHANNEL] *= float(rain_mult)
    x_raw[:, SURGE_CHANNEL] = np.maximum(x_raw[:, SURGE_CHANNEL] + float(surge_offset_m), 0.0)
    x = torch.from_numpy(np.asarray(normalize_x(x_raw, a["norm_stats"]), dtype=np.float32))
    t0 = time.perf_counter()
    if a["model_kind"].startswith("diffusion"):
        # Same seed for both rows: baseline and strategy share initial noise (paired members).
        ens = np.concatenate([a["model"].sample_ensemble(x[i:i + 1], float(a["norm_stats"]["y_scale"]),
                                                         n_samples=int(n_samples), num_steps=int(num_steps),
                                                         seed=DSS_SEED).numpy()[:, :, 0] for i in range(2)])
    else:
        with torch.no_grad():
            ens = a["model"](x.to(a["device"])).cpu().numpy()[:, :, :]
    inference_ms = (time.perf_counter() - t0) * 1000.0
    loss, _ = compute_realization_losses(ens, a["asset_value_musd"], a["population_count"])
    base, cur = ens[0], ens[1]
    mean = cur.mean(axis=0)
    dry_land = ~(a["coast_mask"] | a["river_mask"])
    px_km2 = (float(a["config"]["pixel_size_m"]) / 1000.0) ** 2
    return {
        "storm_id": storm_id, "nbs_type": nbs_type, "model_kind": a["model_kind"],
        "peak_depth_m": float(mean.max()),
        "flooded_area_km2": float((mean > FLOODED_THRESHOLD_M).sum() * px_km2),
        "peak_land_depth_m": float(mean[dry_land].max()),
        "flooded_land_km2": float((mean[dry_land] > FLOODED_THRESHOLD_M).sum() * px_km2),
        "expected_loss_musd": float(loss[1].mean()),
        "cvar_95_loss_musd": cvar(loss[1]),
        "avoided_loss_musd": float(loss[0].mean() - loss[1].mean()),
        "inference_ms": inference_ms,
        "mean_depth": mean,
        "delta_vs_baseline": base.mean(axis=0) - mean,
        "exceedance_03": (cur > 0.3).mean(axis=0),
        "std_depth": cur.std(axis=0),
        "footprint": x_raw[1, FOOTPRINT_CHANNEL] > 0.5,
        "peak_rain_mm_hr": float(x_raw[1, RAIN_CHANNEL, 0, 0]),
        "storm_surge_m": float(x_raw[1, SURGE_CHANNEL, 0, 0]),
        "n_members": int(ens.shape[1]),
        "warnings": forcing_warnings(a["config"], float(x_raw[1, RAIN_CHANNEL, 0, 0]),
                                     float(x_raw[1, SURGE_CHANNEL, 0, 0])),
    }


def storm_label(assets: dict[str, Any], storm_index: int) -> str:
    """Describe a test storm by its unmodified forcing."""
    storm_id = int(assets["test_storms"][storm_index])
    x = assets["X"][_row(assets, storm_id, "baseline"), :, 0, 0]
    return (f"Storm {storm_id}: {x[RAIN_CHANNEL]:.0f} mm/hr rain, {x[DURATION_CHANNEL]:.0f} h, "
            f"{x[SURGE_CHANNEL]:.1f} m surge")


def ranking_view(ranking: pd.DataFrame) -> pd.DataFrame:
    """Readable strategy table: plain names, with 95% intervals over test storms in brackets."""
    best = ranking["expected_loss_musd"].idxmin()
    rows = []
    for i, r in ranking.iterrows():
        base = r["nbs_type"] == "baseline"
        verdict = ("Lowest average damage" if i == best else
                   "Higher damage than the lowest" if r["loss_minus_best_lo"] > 0 else
                   "No clear difference from the lowest")
        rows.append({"Strategy": NBS_LABELS[r["nbs_type"]], "Cost (M USD)": f"{r['cost_musd']:.0f}",
                     "Average damage per storm (M USD)": f"{r['expected_loss_musd']:.0f}",
                     "Damage avoided per storm (M USD)": "none" if base else
                     f"{r['avoided_loss_musd']:.0f} ({r['avoided_loss_lo']:.0f} to {r['avoided_loss_hi']:.0f})",
                     "Worst-case damage (M USD)": f"{r['cvar_95_loss_musd']:.0f}", "Comparison": verdict})
    return pd.DataFrame(rows)


def make_map_figure(chosen: dict[str, Any], other: dict[str, Any], assets: dict[str, Any], dark: bool) -> Any:
    """Four maps: depth for both strategies on one scale, their difference, and flood probability."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    surface, ink, sea = ("#0e1117", "#fafafa", "#3a4252") if dark else ("#ffffff", "#262730", "#c9ced6")
    river_c, green = "#7d8796", "#00a36c"
    coast, river = assets["coast_mask"], assets["river_mask"]
    size_km = coast.shape[0] * float(assets["config"]["pixel_size_m"]) / 1000.0
    extent = (0.0, size_km, size_km, 0.0)
    name, other_name = NBS_LABELS[chosen["nbs_type"]], NBS_LABELS[other["nbs_type"]]
    change = chosen["mean_depth"] - other["mean_depth"]
    land = ~coast
    depth_max = max(float(np.percentile(r["mean_depth"][land], 99.5)) for r in (chosen, other)) or 1.0
    lim = max(float(np.percentile(np.abs(change[land]), 99.5)), 0.05)
    purple = LinearSegmentedColormap.from_list("p", ["#f7f5fb", "#9e8ac8", "#4a1486"])
    panels = (
        (other["mean_depth"], f"Water depth: {other_name}", "metres", "Blues", 0.0, depth_max, "max",
         other["footprint"]),
        (chosen["mean_depth"], f"Water depth: {name}", "metres", "Blues", 0.0, depth_max, "max", chosen["footprint"]),
        (change, f"Change from {other_name}: {name}", "metres (blue = less water, red = more)", "RdBu_r", -lim, lim, "both",
         chosen["footprint"]),
        (chosen["exceedance_03"], f"Chance of water over 0.3 m: {name}", "0 = in no prediction, 1 = in every prediction",
         purple, 0.0, 1.0, "neither", chosen["footprint"]),
    )
    fig = Figure(figsize=(10.5, 11.4), dpi=150, facecolor=surface, layout="constrained")
    for ax, (field, title, unit, cmap, lo, hi, extend, footprint) in zip(fig.subplots(2, 2).flat, panels):
        im = ax.imshow(np.ma.masked_where(coast, field), cmap=cmap, vmin=lo, vmax=hi, extent=extent)
        ax.set_facecolor(sea)
        ax.contour(river, levels=[0.5], colors=river_c, linewidths=0.9, extent=extent, origin="upper")
        if footprint.any():
            ax.contour(footprint, levels=[0.5], colors=green, linewidths=1.6, extent=extent, origin="upper")
        ax.set_title(title, color=ink, fontsize=15, loc="left")
        ax.set_xlabel("km", color=ink, fontsize=12)
        ax.set_xticks(range(int(size_km) + 1))
        ax.set_yticks(range(int(size_km) + 1))
        ax.tick_params(colors=ink, labelsize=12)
        bar = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.9, aspect=32, extend=extend)
        bar.set_label(unit, color=ink, fontsize=12)
        bar.ax.tick_params(colors=ink, labelsize=12)
    fig.legend(handles=[Patch(color=sea, label="Sea"), Line2D([], [], color=river_c, label="River bank"),
                        Line2D([], [], color=green, lw=2, label="Mangrove or wetland area")],
               loc="outside upper left", ncols=3, frameon=False, labelcolor=ink, fontsize=13)
    return fig


def main() -> None:
    """Streamlit layout: sidebar controls, KPI strip, side-by-side maps, strategy table."""
    import streamlit as st

    st.set_page_config(page_title="Flood Digital Twin", layout="wide")
    # Streamlit cuts long metric text with an ellipsis; wrap it instead.
    st.markdown("""<style>
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {white-space: normal !important; overflow: visible;}
        [data-testid="stTable"] th {white-space: nowrap;} [data-testid="stTable"] thead th {white-space: normal;}
        [data-testid="stMetricLabel"] {min-height: 4.2rem; align-items: flex-end;}
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {white-space: normal !important; overflow: visible;}
        [data-testid="stMetricValue"] {font-size: 2rem;}
        .block-container {padding-top: 3.5rem;}</style>""", unsafe_allow_html=True)
    st.title("Flood Digital Twin")
    st.markdown("Compare natural flood defences for a coastal town under different storms.")
    st.caption("Research prototype on synthetic terrain. Results are not validated for real planning decisions.")

    @st.cache_resource(show_spinner="Loading the trained model...")
    def _assets() -> dict[str, Any]:
        return load_dss_assets()

    assets = _assets()
    sb = st.sidebar
    sb.header("Scenario")
    storm_index = sb.selectbox("Test storm", range(len(assets["test_storms"])),
                               format_func=lambda i: f"Storm {assets['test_storms'][i]}")
    sb.caption(storm_label(assets, storm_index))
    rain_mult = sb.slider("Rainfall multiplier", 0.7, 1.5, 1.0, 0.05)
    surge_offset = sb.slider("Extra storm surge (m)", -0.5, 1.0, 0.0, 0.1)
    nbs = sb.selectbox("Strategy", NBS_OPTIONS, index=3, format_func=NBS_LABELS.get)
    other_nbs = sb.selectbox("Compare with", NBS_OPTIONS, index=0, format_func=NBS_LABELS.get)
    n_samples = sb.slider("Number of predictions", 4, 20, 8,
                          help="How many possible flood maps the model draws. More is steadier but slower.")
    num_steps = int(assets["config"]["diffusion"]["ddim_steps_full"])
    if sb.button("Run scenario", type="primary") or "results" not in st.session_state:
        with st.spinner("Predicting flood maps..."):
            st.session_state["results"] = [run_dss_inference(storm_index, rain_mult, surge_offset, k, n_samples,
                                                             num_steps, assets) for k in (nbs, other_nbs)]
    res, other = st.session_state["results"]
    for message in res["warnings"]:
        st.warning(message)
    st.subheader(f"{NBS_LABELS[res['nbs_type']]} compared with {NBS_LABELS[other['nbs_type']].lower()}")
    st.caption(f"Storm {res['storm_id']}, peak rain {res['peak_rain_mm_hr']:.0f} mm/hr, surge {res['storm_surge_m']:.2f} m, "
               f"{res['n_members']} predictions per strategy. Small figures show the change from the comparison.")
    tail = "Average of worst 5% damage (M USD)" if res["n_members"] >= CVAR_MIN_MEMBERS else \
        "Worst damage in any prediction (M USD)"
    same = res["nbs_type"] == other["nbs_type"]
    for col, (label, key, fmt, color) in zip(st.columns(5), (
            ("Deepest water on land (m)", "peak_land_depth_m", ".2f", "inverse"),
            ("Flooded land, over 0.1 m deep (sq km)", "flooded_land_km2", ".2f", "inverse"),
            ("Average damage (M USD)", "expected_loss_musd", ".1f", "inverse"),
            (tail, "cvar_95_loss_musd", ".1f", "inverse"),
            ("Damage avoided vs no intervention (M USD)", "avoided_loss_musd", ".1f", "normal"))):
        col.metric(label, f"{res[key]:{fmt}}", None if same else f"{res[key] - other[key]:+{fmt}}",
                   delta_color=color)
    dark = getattr(getattr(getattr(st, "context", None), "theme", None), "type", "light") == "dark"
    st.pyplot(make_map_figure(res, other, assets, dark))
    st.subheader("How the strategies rank across all test storms")
    st.caption("These figures do not change with the sidebar. Brackets show the 95% range over test storms. "
               "Worst-case damage is the average of the worst 5% of predictions (CVaR 95).")
    if assets["ranking"] is not None:
        st.table(ranking_view(assets["ranking"]).set_index("Strategy"))
        with st.expander("All ranking columns"):
            st.caption("bcr is the avoided loss of one average test storm divided by the one-off cost, not a lifetime "
                       "benefit-cost ratio. The sim_ columns come from the simulator.")
            st.dataframe(assets["ranking"], hide_index=True)
    else:
        st.warning("nbs_ranking.csv not found; run src.evaluation.run_risk_optimizer.")


if __name__ == "__main__":
    main()
