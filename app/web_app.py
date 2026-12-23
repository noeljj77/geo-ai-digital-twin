"""3D web interface for the flood digital twin.

Launch: ``python app/web_app.py`` and open http://127.0.0.1:8600

Serves the page in ``app/web`` and two JSON endpoints. Predictions come from
:func:`dss_app.run_dss_inference`, the same engine as the Streamlit app. The server
listens on this computer only and needs no internet connection.
"""

from __future__ import annotations

import argparse
import mimetypes
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).resolve().parent
for _p in (APP_DIR.parent, APP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dss_app  # noqa: E402
from src.data.nbs_params import N_MANGROVE  # noqa: E402
from src.utils.seed import DEFAULT_CONFIG_PATH  # noqa: E402

# Windows can map .js to text/plain in the registry, and browsers then refuse to run it.
mimetypes.add_type("text/javascript", ".js")

ROUGHNESS_CHANNEL: int = 3
CACHE_LIMIT: int = 64
KPI_KEYS: tuple[str, ...] = ("peak_land_depth_m", "flooded_land_km2", "expected_loss_musd", "cvar_95_loss_musd",
                             "avoided_loss_musd")


class Scenario(BaseModel):
    """One request from the page: a storm, its changes, and the two strategies to compare."""

    storm_index: int = Field(ge=0)
    rain_mult: float = Field(1.0, ge=0.7, le=1.5)
    surge_offset_m: float = Field(0.0, ge=-0.5, le=1.0)
    strategy: str = "hybrid_nbs"
    compare_with: str = "baseline"
    n_samples: int = Field(8, ge=4, le=20)


def _flat(field: np.ndarray, digits: int) -> list[float]:
    return np.round(field.astype(np.float64), digits).ravel().tolist()


def scene_payload(assets: dict[str, Any]) -> dict[str, Any]:
    """Everything that does not change between runs: terrain, property, storms and ranking."""
    dem = assets["X"][0, 0]
    ranking = assets["ranking"]
    return {
        "size": int(dem.shape[0]), "cell_m": float(assets["config"]["pixel_size_m"]),
        "dem": _flat(dem, 2), "coast": _flat(assets["coast_mask"], 0), "river": _flat(assets["river_mask"], 0),
        "property_musd": _flat(assets["asset_value_musd"], 3),
        "storms": [dss_app.storm_label(assets, i) for i in range(len(assets["test_storms"]))],
        "strategies": dss_app.NBS_LABELS,
        "ranking": None if ranking is None else dss_app.ranking_view(ranking).to_dict(orient="records"),
    }


def strategy_payload(result: dict[str, Any], assets: dict[str, Any]) -> dict[str, Any]:
    """Maps and headline numbers of one strategy. ``plants``: 0 none, 1 mangrove, 2 wetland."""
    row = dss_app._row(assets, result["storm_id"], result["nbs_type"])
    mangrove = np.isclose(assets["X"][row, ROUGHNESS_CHANNEL], N_MANGROVE, atol=1e-3)
    plants = np.where(result["footprint"], np.where(mangrove, 1, 2), 0)
    return {"id": result["nbs_type"], "name": dss_app.NBS_LABELS[result["nbs_type"]],
            "depth": _flat(result["mean_depth"], 3), "chance": _flat(result["exceedance_03"], 2),
            "plants": plants.ravel().tolist(), "kpis": {k: float(result[k]) for k in KPI_KEYS}}


def create_app(config_path: str | Path = DEFAULT_CONFIG_PATH, device: str = "auto") -> FastAPI:
    """Build the server. The model loads once, here, and predictions run one at a time."""
    assets = dss_app.load_dss_assets(config_path, device)
    steps = int(assets["config"]["diffusion"]["ddim_steps_full"])
    scene = scene_payload(assets)
    cache: dict[tuple, dict[str, Any]] = {}
    lock = threading.Lock()
    app = FastAPI(title="Flood Digital Twin", docs_url=None, redoc_url=None, openapi_url=None)

    def predict(s: Scenario, nbs: str) -> dict[str, Any]:
        key = (s.storm_index, round(s.rain_mult, 3), round(s.surge_offset_m, 3), nbs, s.n_samples)
        with lock:
            if key not in cache:
                if len(cache) >= CACHE_LIMIT:
                    cache.pop(next(iter(cache)))
                cache[key] = dss_app.run_dss_inference(*key[:4], s.n_samples, steps, assets)
            return cache[key]

    @app.get("/api/scene")
    def get_scene() -> dict[str, Any]:
        return scene

    @app.post("/api/run")
    def run(s: Scenario) -> dict[str, Any]:
        if s.storm_index >= len(assets["test_storms"]):
            raise HTTPException(422, "That storm does not exist.")
        if not {s.strategy, s.compare_with} <= set(dss_app.NBS_OPTIONS):
            raise HTTPException(422, "That strategy does not exist.")
        chosen, other = predict(s, s.strategy), predict(s, s.compare_with)
        return {"storm_id": chosen["storm_id"], "peak_rain_mm_hr": chosen["peak_rain_mm_hr"],
                "storm_surge_m": chosen["storm_surge_m"], "n_members": chosen["n_members"],
                "tail_is_worst_member": chosen["n_members"] < dss_app.CVAR_MIN_MEMBERS,
                "warnings": chosen["warnings"], "chosen": strategy_payload(chosen, assets),
                "other": strategy_payload(other, assets)}

    app.mount("/", StaticFiles(directory=APP_DIR / "web", html=True), name="web")
    return app


def main() -> None:
    """Command line entry point."""
    import uvicorn

    parser = argparse.ArgumentParser(description="3D web interface for the flood digital twin")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--port", type=int, default=8600)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    args = parser.parse_args()
    print("Loading the trained model...", flush=True)
    app = create_app(args.config, args.device)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Open {url} (press Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
