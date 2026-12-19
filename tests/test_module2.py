"""Module 2 (Block B2) tests: NbS parameterizer, hydrodynamic teacher and dataset builder."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import ndimage

from src.data.build_dataset import CHANNEL_NAMES, build_dataset, sample_storms
from src.data.download_data import fetch_or_generate_base_terrain
from src.data.hydro_simulator import diffusive_wave_step, simulate_flood_event
from src.data.nbs_params import NBS_COSTS_MUSD, NBS_STRATEGIES, apply_nbs_intervention
from src.utils.seed import PROJECT_ROOT, load_config

GRID = 128
META_COLUMNS = ["sample_id", "storm_id", "nbs_type", "peak_rain_mm_hr", "duration_hr", "storm_surge_m",
                "cost_musd", "sim_time_ms", "mean_depth_m", "max_depth_m", "wet_area_km2"]


def _tmp_config(base: Path) -> dict:
    cfg = copy.deepcopy(load_config(PROJECT_ROOT / "config.yaml"))
    for key in cfg["paths"]:
        p = base / key
        p.mkdir(parents=True, exist_ok=True)
        cfg["paths"][key] = str(p)
    return cfg


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> dict:
    cfg = _tmp_config(tmp_path_factory.mktemp("m2"))
    base = fetch_or_generate_base_terrain(cfg, force_synthetic=True)
    summary = build_dataset(cfg, smoke_test=True, device="auto")
    out = Path(cfg["paths"]["data_processed"])
    with np.load(out / "dataset.npz", allow_pickle=False) as npz:
        data = {k: npz[k] for k in npz.files}
    meta = pd.read_csv(out / "metadata.csv", encoding="utf-8")
    with (out / "splits.json").open("r", encoding="utf-8") as fh:
        splits = json.load(fh)
    return {"cfg": cfg, "terrain": base, "data": data, "meta": meta, "splits": splits, "summary": summary}


# ----------------------------------------------------------------------------
# NbS parameterizer
# ----------------------------------------------------------------------------
def test_nbs_fields(env: dict) -> None:
    t = env["terrain"]
    channel, coast = t["channel_mask"], t["coast_mask"]
    water = channel | coast
    rng = np.random.default_rng(0)
    out = {k: apply_nbs_intervention(t, k, np.random.default_rng(1)) for k in NBS_STRATEGIES}
    base = out["baseline"]
    assert base["nbs_mask"].sum() == 0 and np.all(base["surge_attenuation"] == 1.0)
    assert np.all(base["mannings_n"][channel] == np.float32(0.030))
    assert set(np.unique(base["mannings_n"])) <= {np.float32(0.030), np.float32(0.035), np.float32(0.055)}
    assert np.all(base["infiltration_storage"][water] == 0.0)
    for k, f in out.items():
        for key in ("mannings_n", "infiltration_storage", "nbs_mask", "surge_attenuation"):
            assert f[key].shape == (GRID, GRID) and f[key].dtype == np.float32
        assert f["cost_musd"] == NBS_COSTS_MUSD[k]
        assert 0.02 <= f["mannings_n"].min() and f["mannings_n"].max() <= 0.25
        assert set(np.unique(f["nbs_mask"])) <= {0.0, 1.0}
        assert not (f["nbs_mask"].astype(bool) & water).any()

    mg = out["mangrove_buffer"]["nbs_mask"].astype(bool)
    dist_coast = ndimage.distance_transform_edt(~coast)
    assert mg.sum() > 100 and dist_coast[mg].max() <= 18.0
    assert np.all(out["mangrove_buffer"]["mannings_n"][mg] == np.float32(0.18))
    assert np.all(out["mangrove_buffer"]["surge_attenuation"][mg] == np.float32(0.55))
    assert np.allclose(out["mangrove_buffer"]["infiltration_storage"][mg] - base["infiltration_storage"][mg], 25.0)

    wl = out["wetland_detention"]["nbs_mask"].astype(bool)
    assert wl.sum() > 50 and np.all(t["hand"][wl] < 2.5)
    assert np.all(out["wetland_detention"]["mannings_n"][wl] == np.float32(0.09))
    assert np.allclose(out["wetland_detention"]["infiltration_storage"][wl] - base["infiltration_storage"][wl], 70.0)

    hy = out["hybrid_nbs"]
    assert np.all(hy["mannings_n"][channel] == np.float32(0.022))
    assert hy["nbs_mask"].sum() > max(mg.sum(), wl.sum()) * 0.9
    # Footprint jitter: different generators give different footprints.
    other = apply_nbs_intervention(t, "mangrove_buffer", rng)["nbs_mask"]
    assert not np.array_equal(other, out["mangrove_buffer"]["nbs_mask"])
    with pytest.raises(ValueError):
        apply_nbs_intervention(t, "seawall", rng)


# ----------------------------------------------------------------------------
# Hydrodynamic teacher
# ----------------------------------------------------------------------------
def test_routing_step_conserves_mass_and_positivity() -> None:
    g = torch.Generator().manual_seed(0)
    h = torch.rand((2, 32, 32), generator=g) * 2.0
    h[:, :8] = 0.0
    dem = torch.rand((32, 32), generator=g) * 5.0
    n = torch.full((32, 32), 0.035)
    h_new = h.clone()
    for _ in range(50):
        prev = h_new
        h_new = diffusive_wave_step(h_new, dem, n, 15.0, 30.0, 1e-4, 0.24)
        assert (h_new >= 0.0).all()
        assert (h_new >= (1.0 - 0.24) * prev - 1e-6).all()  # limiter: release <= 24% of h
    assert torch.allclose(h_new.sum(dim=(1, 2)), h.sum(dim=(1, 2)), rtol=1e-5)


def test_dry_without_forcing(env: dict) -> None:
    t = env["terrain"]
    f = apply_nbs_intervention(t, "baseline", np.random.default_rng(0))
    h_max, ms = simulate_flood_event(t["dem"], f["mannings_n"], f["infiltration_storage"], t["coast_mask"],
                                     f["surge_attenuation"], 0.0, 4.0, 0.0, device="auto")
    assert h_max.shape == (GRID, GRID) and h_max.dtype == np.float32
    assert np.all(h_max == 0.0) and ms > 0.0


def test_physical_monotonicity(env: dict) -> None:
    t = env["terrain"]
    f = apply_nbs_intervention(t, "baseline", np.random.default_rng(0))
    land = ~t["coast_mask"]
    vols = []
    for rain, surge in ((50.0, 0.8), (100.0, 1.6)):
        h_max, _ = simulate_flood_event(t["dem"], f["mannings_n"], f["infiltration_storage"], t["coast_mask"],
                                        f["surge_attenuation"], rain, 6.0, surge, config=env["cfg"], device="auto")
        assert np.isfinite(h_max).all() and (h_max >= 0.0).all()
        vols.append(float(h_max[land].sum()))
    assert vols[1] > vols[0] * 1.2


# ----------------------------------------------------------------------------
# Dataset builder
# ----------------------------------------------------------------------------
def test_storm_sampling_is_latin_hypercube() -> None:
    ranges = {"peak_rain_mm_hr": [40.0, 160.0], "duration_hr": [4.0, 16.0], "storm_surge_m": [0.5, 2.8]}
    df = sample_storms(20, ranges, np.random.default_rng(3))
    for name, (lo, hi) in ranges.items():
        bins = np.floor((df[name].to_numpy() - lo) / (hi - lo) * 20).astype(int)
        assert sorted(bins) == list(range(20))


def test_dataset_shapes_and_channels(env: dict) -> None:
    d, t, cfg = env["data"], env["terrain"], env["cfg"]
    n = cfg["data"]["num_storms_smoke"] * len(NBS_STRATEGIES)
    assert d["X"].shape == (n, 9, GRID, GRID) and d["X"].dtype == np.float32
    assert d["Y"].shape == (n, 1, GRID, GRID) and d["Y"].dtype == np.float32
    assert d["storm_ids"].shape == (n,) and d["nbs_types"].shape == (n,)
    assert np.isfinite(d["X"]).all() and np.isfinite(d["Y"]).all()
    assert (d["Y"] >= 0.0).all() and d["Y"].max() > 0.5
    assert len(CHANNEL_NAMES) == 9
    X = d["X"]
    for c, key in enumerate(("dem", "slope", "hand")):
        assert np.array_equal(X[:, c], np.broadcast_to(t[key], X[:, c].shape))
    assert X[:, 3].min() >= 0.02 and X[:, 3].max() <= 0.25
    assert X[:, 4].min() >= 0.0
    assert set(np.unique(X[:, 5])) <= {0.0, 1.0}
    for c, name in zip((6, 7, 8), ("peak_rain_mm_hr", "duration_hr", "storm_surge_m")):
        lo, hi = cfg["data"]["storm_ranges"][name]
        per_sample = X[:, c].reshape(n, -1)
        assert np.all(per_sample.min(axis=1) == per_sample.max(axis=1))
        assert lo <= per_sample.min() and per_sample.max() <= hi
    # Every storm carries all four strategies with identical forcing.
    for sid in np.unique(d["storm_ids"]):
        idx = np.flatnonzero(d["storm_ids"] == sid)
        assert sorted(d["nbs_types"][idx]) == sorted(NBS_STRATEGIES)
        assert np.all(X[idx, 6:, 0, 0] == X[idx[0], 6:, 0, 0])


def test_metadata_csv(env: dict) -> None:
    meta, d = env["meta"], env["data"]
    assert list(meta.columns) == META_COLUMNS
    assert len(meta) == len(d["Y"]) and list(meta["sample_id"]) == list(range(len(meta)))
    assert np.array_equal(meta["storm_id"].to_numpy(), d["storm_ids"])
    assert list(meta["nbs_type"]) == list(d["nbs_types"])
    assert all(meta["cost_musd"] == meta["nbs_type"].map(NBS_COSTS_MUSD))
    assert (meta["sim_time_ms"] > 0).all() and (meta["wet_area_km2"] >= 0).all()
    assert meta.notna().all().all()


def test_splits_by_storm(env: dict) -> None:
    s, d = env["splits"], env["data"]
    train, val, test = (set(s[f"{k}_storms"]) for k in ("train", "val", "test"))
    assert not (train & val) and not (train & test) and not (val & test)
    assert train | val | test == set(int(x) for x in np.unique(d["storm_ids"]))
    assert (len(train), len(val), len(test)) == (8, 2, 2)
    all_idx = s["train_indices"] + s["val_indices"] + s["test_indices"]
    assert sorted(all_idx) == list(range(len(d["Y"])))
    for k, storms in (("train", train), ("val", val), ("test", test)):
        assert set(int(x) for x in d["storm_ids"][s[f"{k}_indices"]]) == storms


def test_causal_nbs_efficacy(env: dict) -> None:
    d, t = env["data"], env["terrain"]
    land = ~t["coast_mask"]
    vol = d["Y"][:, 0][:, land].sum(axis=1) * 900.0  # m^3
    df = pd.DataFrame({"storm": d["storm_ids"], "nbs": d["nbs_types"], "vol": vol})
    pivot = df.pivot(index="storm", columns="nbs", values="vol")
    assert pivot["hybrid_nbs"].mean() < pivot["baseline"].mean()
    assert pivot["wetland_detention"].mean() < pivot["baseline"].mean()
    assert (pivot["wetland_detention"] <= pivot["baseline"]).all()
