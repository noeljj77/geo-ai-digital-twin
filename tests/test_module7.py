"""Module 7 (Block B7) tests: smoke pipeline end to end, figures, LaTeX table, XAI and DSS."""

from __future__ import annotations

import ast
import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi import HTTPException

from src.evaluation.generate_paper_artifacts import FIGURES
from src.utils.seed import PROJECT_ROOT, load_config

sys.path.insert(0, str(PROJECT_ROOT / "app"))
import dss_app  # noqa: E402
import web_app  # noqa: E402

EMOJI = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\U0000FE0F\U0000200D]")


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> dict:
    base = tmp_path_factory.mktemp("m7")
    cfg = copy.deepcopy(load_config(PROJECT_ROOT / "config.yaml"))
    for key in cfg["paths"]:
        cfg["paths"][key] = str(base / key)
    cfg.pop("project_root", None)
    cfg_path = base / "config.yaml"
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh)
    proc = subprocess.run([sys.executable, "run_pipeline.py", "--mode", "smoke", "--device", "auto", "--config",
                           str(cfg_path)], cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8",
                          timeout=900)
    assert proc.returncode == 0, f"smoke pipeline failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}"
    return {"cfg": load_config(cfg_path), "cfg_path": cfg_path}


def test_five_figures(env: dict) -> None:
    fig_dir = Path(env["cfg"]["paths"]["figures"])
    assert sorted(p.name for p in fig_dir.glob("*.png")) == sorted(FIGURES)
    for name in FIGURES:
        img = mpimg.imread(fig_dir / name)
        assert img.ndim == 3 and img.shape[0] > 500 and img.shape[1] > 500, name


def test_benchmark_table(env: dict) -> None:
    metrics_dir = Path(env["cfg"]["paths"]["metrics"])
    tex = (metrics_dir / "benchmark_table.tex").read_text(encoding="utf-8")
    assert tex.startswith("\\begin{tabular}") and tex.rstrip().endswith("\\end{tabular}")
    assert all(k in tex for k in ("\\toprule", "\\midrule", "\\bottomrule"))
    df = pd.read_csv(metrics_dir / "benchmark_table.csv")
    assert df["model"].tolist() == ["Hydrodynamic simulator", "Per-cell regression", "Deterministic U-Net",
                                    "Standard diffusion", "Physics-guided diffusion"]
    assert (df["ensemble20_ms"].dropna() > 0).all() and df["ensemble20_ms"].notna().sum() == 4 and df["speedup_vs_solver"].iloc[0] == pytest.approx(1.0)


def test_xai_importance(env: dict) -> None:
    metrics_dir = Path(env["cfg"]["paths"]["metrics"])
    df = pd.read_csv(metrics_dir / "xai_channel_importance.csv")
    assert list(df.columns[:3]) == ["channel_idx", "channel_name", "importance_pct"] and len(df) == 9
    assert df["importance_pct"].sum() == pytest.approx(100.0, abs=0.1) and (df["importance_pct"] >= 0).all()
    with np.load(metrics_dir / "xai_maps.npz", allow_pickle=False) as npz:
        assert npz["attributions"].shape[1:] == (9, 128, 128)
        assert npz["spatial_attribution"].shape[1:] == (128, 128) and np.isfinite(npz["attributions"]).all()


def test_dss_source_and_readme_clean() -> None:
    src = (PROJECT_ROOT / "app" / "dss_app.py").read_text(encoding="utf-8")
    ast.parse(src)
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    for text in (src, readme):
        assert not EMOJI.search(text)
    assert "streamlit run app/dss_app.py" in readme


def test_dss_headless_inference(env: dict) -> None:
    assets = dss_app.load_dss_assets(env["cfg_path"])
    res = dss_app.run_dss_inference(0, 1.2, 0.3, "hybrid_nbs", 2, 2, assets)
    for k in ("peak_depth_m", "flooded_area_km2", "expected_loss_musd", "cvar_95_loss_musd", "avoided_loss_musd",
              "inference_ms"):
        assert np.isfinite(res[k]), k
    assert res["cvar_95_loss_musd"] >= res["expected_loss_musd"] - 1e-9 and res["inference_ms"] > 0
    for k in ("mean_depth", "delta_vs_baseline", "exceedance_03", "std_depth"):
        assert res[k].shape == (128, 128) and np.isfinite(res[k]).all(), k
    assert (res["mean_depth"] >= 0).all() and ((res["exceedance_03"] >= 0) & (res["exceedance_03"] <= 1)).all()
    assert dss_app.forcing_warnings(env["cfg"], 100.0, 1.5) == []
    assert len(dss_app.forcing_warnings(env["cfg"], 240.0, 3.8)) == 2
    base = dss_app.run_dss_inference(0, 1.0, 0.0, "baseline", 2, 2, assets)
    assert base["avoided_loss_musd"] == pytest.approx(0.0, abs=1e-9)
    assert res["footprint"].any() and not base["footprint"].any()
    assert 0 <= res["flooded_land_km2"] <= res["flooded_area_km2"]
    for dark in (False, True):
        fig = dss_app.make_map_figure(res, base, assets, dark)
        assert [ax.get_title(loc="left") for ax in fig.axes[:2]] == ["Water depth: No intervention",
                                                                     "Water depth: Hybrid"]
    view = dss_app.ranking_view(assets["ranking"])
    assert set(view["Strategy"]) == set(dss_app.NBS_LABELS.values())
    assert (view["Comparison"] == "Lowest average damage").sum() == 1
    assert dss_app.storm_label(assets, 0).startswith("Storm ")


def test_web_app_endpoints(env: dict) -> None:
    app = web_app.create_app(env["cfg_path"])
    routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}
    scene = json.loads(json.dumps(routes["/api/scene"](), allow_nan=False))
    cells = scene["size"] ** 2
    assert all(len(scene[k]) == cells for k in ("dem", "coast", "river", "property_musd"))
    request = web_app.Scenario(storm_index=0, strategy="hybrid_nbs", compare_with="baseline", n_samples=4)
    reply = json.loads(json.dumps(routes["/api/run"](request), allow_nan=False))
    assert all(len(reply[s][k]) == cells for s in ("chosen", "other") for k in ("depth", "chance", "plants"))
    assert set(reply["chosen"]["plants"]) == {0, 1, 2} and set(reply["other"]["plants"]) == {0}
    assert reply["other"]["kpis"]["avoided_loss_musd"] == pytest.approx(0.0, abs=1e-9)
    for bad in ({"storm_index": 999}, {"storm_index": 0, "strategy": "seawall"}):
        with pytest.raises(HTTPException):
            routes["/api/run"](web_app.Scenario(**bad))
    with pytest.raises(ValueError):
        web_app.Scenario(storm_index=0, rain_mult=9.0)


def test_web_page_is_offline_and_clean() -> None:
    web = PROJECT_ROOT / "app" / "web"
    for name in ("index.html", "style.css", "main.js"):
        text = (web / name).read_text(encoding="utf-8")
        assert not EMOJI.search(text) and "http://" not in text and "https://" not in text, name
    for name in ("three.module.min.js", "three.core.min.js", "OrbitControls.js", "THREE_LICENSE"):
        assert (web / "vendor" / name).stat().st_size > 0, name
