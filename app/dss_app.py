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
RAIN_CHANNEL, SURGE_CHANNEL = 6, 8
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
    ranking_path = metrics_dir / "nbs_ranking.csv"
    return {
        "config": config, "device": dev, "model": model, "model_kind": kind, "norm_stats": ckpt["norm_stats"],
        "X": data["X"], "storm_ids": np.asarray(data["storm_ids"]),
        "nbs_types": np.asarray(data["nbs_types"]).astype(str), "test_indices": test_idx,
        "test_storms": sorted(set(np.asarray(data["storm_ids"])[test_idx].tolist())),
        "asset_value_musd": exposure["asset_value_musd"], "population_count": exposure["population_count"],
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
        avoided_loss_musd, inference_ms`` and (H, W) maps ``mean_depth,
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
    px_km2 = (float(a["config"]["pixel_size_m"]) / 1000.0) ** 2
    return {
        "storm_id": storm_id, "nbs_type": nbs_type, "model_kind": a["model_kind"],
        "peak_depth_m": float(mean.max()),
        "flooded_area_km2": float((mean > FLOODED_THRESHOLD_M).sum() * px_km2),
        "expected_loss_musd": float(loss[1].mean()),
        "cvar_95_loss_musd": cvar(loss[1]),
        "avoided_loss_musd": float(loss[0].mean() - loss[1].mean()),
        "inference_ms": inference_ms,
        "mean_depth": mean,
        "delta_vs_baseline": base.mean(axis=0) - mean,
        "exceedance_03": (cur > 0.3).mean(axis=0),
        "std_depth": cur.std(axis=0),
        "peak_rain_mm_hr": float(x_raw[1, RAIN_CHANNEL, 0, 0]),
        "storm_surge_m": float(x_raw[1, SURGE_CHANNEL, 0, 0]),
        "n_members": int(ens.shape[1]),
        "warnings": forcing_warnings(a["config"], float(x_raw[1, RAIN_CHANNEL, 0, 0]),
                                     float(x_raw[1, SURGE_CHANNEL, 0, 0])),
    }


def main() -> None:
    """Streamlit layout: sidebar controls, KPI strip, three maps, strategy table."""
    import matplotlib.pyplot as plt
    import streamlit as st

    st.set_page_config(page_title="GeoAI Flood Digital Twin DSS", layout="wide")
    st.title("Generative GeoAI Digital Twin: Nature-Based Flood Adaptation")

    @st.cache_resource
    def _assets() -> dict[str, Any]:
        return load_dss_assets()

    assets = _assets()
    st.caption(f"Model: {assets['model_kind']} on {assets['device']}. Test storms only; no training happens here.")
    sb = st.sidebar
    sb.header("Scenario")
    storm_index = sb.selectbox("Test storm", range(len(assets["test_storms"])),
                               format_func=lambda i: f"storm {assets['test_storms'][i]}")
    rain_mult = sb.slider("Rainfall multiplier", 0.7, 1.5, 1.0, 0.05)
    surge_offset = sb.slider("Storm surge offset (m)", -0.5, 1.0, 0.0, 0.1)
    nbs = sb.selectbox("NbS strategy", NBS_OPTIONS, index=3)
    n_samples = sb.slider("Ensemble members", 4, 20, 8)
    num_steps = int(assets["config"]["diffusion"]["ddim_steps_full"])
    if sb.button("Run scenario", type="primary"):
        with st.spinner("Generating ensemble..."):
            st.session_state["result"] = run_dss_inference(storm_index, rain_mult, surge_offset, nbs, n_samples,
                                                           num_steps, assets)
    res = st.session_state.get("result")
    if res is None:
        st.info("Choose a scenario in the sidebar and press Run scenario.")
    else:
        for message in res["warnings"]:
            st.warning(message)
        cols = st.columns(5)
        cols[0].metric("Peak depth", f"{res['peak_depth_m']:.2f} m")
        cols[1].metric("Flooded area (>0.1 m)", f"{res['flooded_area_km2']:.2f} km2")
        cols[2].metric("Expected loss", f"{res['expected_loss_musd']:.1f} M USD")
        tail_label = "CVaR95 loss" if res["n_members"] >= CVAR_MIN_MEMBERS else "CVaR95 loss (worst member)"
        cols[3].metric(tail_label, f"{res['cvar_95_loss_musd']:.1f} M USD")
        cols[4].metric("Avoided vs baseline", f"{res['avoided_loss_musd']:.1f} M USD")
        st.caption(f"Storm {res['storm_id']}, {res['nbs_type']}, peak rain {res['peak_rain_mm_hr']:.0f} mm/hr, "
                   f"surge {res['storm_surge_m']:.2f} m, inference {res['inference_ms']:.0f} ms.")
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
        lim = float(np.abs(res["delta_vs_baseline"]).max()) or 1e-3
        for ax, key, title, kw in ((axes[0], "mean_depth", "Mean depth (m)", {"cmap": "Blues", "vmin": 0}),
                                   (axes[1], "delta_vs_baseline", "Savings vs baseline, delta h (m)",
                                    {"cmap": "RdBu", "vmin": -lim, "vmax": lim}),
                                   (axes[2], "exceedance_03", "P(h > 0.3 m)",
                                    {"cmap": "viridis", "vmin": 0, "vmax": 1})):
            fig.colorbar(ax.imshow(res[key], **kw), ax=ax, shrink=0.85)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
        st.pyplot(fig)
        plt.close(fig)
    st.subheader("NbS strategy ranking (test-set ensembles)")
    st.caption("bcr is the avoided loss of one average test storm divided by the one-off cost, not a lifetime "
               "benefit-cost ratio. The _lo and _hi columns are 95% intervals over test storms.")
    if assets["ranking"] is not None:
        st.dataframe(assets["ranking"], use_container_width=True, hide_index=True)
    else:
        st.warning("nbs_ranking.csv not found; run src.evaluation.run_risk_optimizer.")


if __name__ == "__main__":
    main()
