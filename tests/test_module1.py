"""Module 1 (Block B1) tests: config, seeding, terrain features and exposure grids."""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import ndimage

from src.data import download_data
from src.data.download_data import (compute_hand, compute_slope, fetch_or_generate_base_terrain,
                                    generate_coastal_basin_dem, process_real_dem)
from src.data.exposure import build_exposure_layers, developable_mask
from src.utils.seed import PROJECT_ROOT, load_config, set_seed

GRID = 128
TERRAIN_KEYS = ("dem", "slope", "hand", "channel_mask", "coast_mask", "source_tag")


def _tmp_config(base: Path) -> dict:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    cfg = copy.deepcopy(cfg)
    for key in cfg["paths"]:
        p = base / key
        p.mkdir(parents=True, exist_ok=True)
        cfg["paths"][key] = str(p)
    return cfg


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


@pytest.fixture(scope="module")
def tmp_artifacts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("m1")
    cfg = _tmp_config(base)
    terrain = fetch_or_generate_base_terrain(cfg, force_synthetic=True)
    exp_path = Path(cfg["paths"]["data_processed"]) / "exposure.npz"
    build_exposure_layers(terrain, seed=int(cfg["seed"]), save_path=exp_path)
    return Path(cfg["paths"]["data_raw"]) / "base_terrain.npz", exp_path


@pytest.fixture(scope="module")
def project_artifacts() -> tuple[Path, Path]:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    terrain_path = Path(cfg["paths"]["data_raw"]) / "base_terrain.npz"
    exp_path = Path(cfg["paths"]["data_processed"]) / "exposure.npz"
    if not terrain_path.exists() or not exp_path.exists():
        terrain = fetch_or_generate_base_terrain(cfg)
        build_exposure_layers(terrain, seed=int(cfg["seed"]), save_path=exp_path)
    return terrain_path, exp_path


@pytest.fixture(params=["tmp", "project"])
def artifacts(request: pytest.FixtureRequest) -> tuple[dict, dict]:
    terrain_path, exp_path = request.getfixturevalue(f"{request.param}_artifacts")
    return _load(terrain_path), _load(exp_path)


# ----------------------------------------------------------------------------
def test_load_config_resolves_and_creates_paths() -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    assert cfg["seed"] == 42 and cfg["grid_size"] == GRID and cfg["pixel_size_m"] == 30.0
    assert cfg["data"]["num_storms_full"] == 125 and cfg["data"]["num_storms_smoke"] == 12
    assert abs(sum(cfg["data"]["splits"].values()) - 1.0) < 1e-9
    assert cfg["simulator"]["max_flux_fraction"] == 0.24
    assert cfg["diffusion"]["train_timesteps"] == 1000
    for key in ("data_raw", "data_processed", "models", "metrics", "figures"):
        p = Path(cfg["paths"][key])
        assert p.is_absolute() and p.is_dir()


def test_smoke_paths_are_separate(tmp_path: Path) -> None:
    full, smoke = load_config(), load_config(smoke=True)
    assert all(full["paths"][k] != smoke["paths"][k] for k in full["paths"])
    assert Path(smoke["project_root"]) == PROJECT_ROOT / "outputs" / "smoke"
    custom = tmp_path / "config.yaml"
    custom.write_text((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    assert load_config(custom, smoke=True)["project_root"] == str(tmp_path.resolve())


def test_set_seed_reproducible() -> None:
    set_seed(123)
    a = (np.random.rand(5), torch.rand(5))
    set_seed(123)
    b = (np.random.rand(5), torch.rand(5))
    assert np.array_equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert torch.backends.cudnn.deterministic is True


def test_terrain_schema_and_physics(artifacts: tuple[dict, dict]) -> None:
    terrain, _ = artifacts
    assert set(TERRAIN_KEYS) <= set(terrain)
    for key in ("dem", "slope", "hand"):
        a = terrain[key]
        assert a.shape == (GRID, GRID) and a.dtype == np.float32
        assert np.isfinite(a).all()
    for key in ("channel_mask", "coast_mask"):
        assert terrain[key].shape == (GRID, GRID) and terrain[key].dtype == bool
    dem, slope, hand = terrain["dem"], terrain["slope"], terrain["hand"]
    drainage = terrain["channel_mask"] | terrain["coast_mask"]
    assert (slope >= 0.0).all() and (hand >= 0.0).all()
    assert np.all(hand[drainage] == 0.0)
    assert terrain["channel_mask"].sum() > 0
    assert 0.0 <= dem.min() and dem.max() <= 25.0 and 18.0 <= dem.max()
    coast = terrain["coast_mask"]
    assert coast[120:].all() and not coast[:120].any()
    assert dem[coast].max() <= 0.4 + 1e-6
    assert not (terrain["channel_mask"] & coast).any()
    assert str(terrain["source_tag"])


def test_synthetic_basin_structure(tmp_artifacts: tuple[Path, Path]) -> None:
    terrain = _load(tmp_artifacts[0])
    assert str(terrain["source_tag"]) == download_data.SYNTHETIC_SOURCE_TAG
    channel, coast, dem = terrain["channel_mask"], terrain["coast_mask"], terrain["dem"]
    # The whole drainage network is one 8-connected component draining to the coast.
    labels, n = ndimage.label(channel | coast, structure=np.ones((3, 3)))
    assert n == 1
    # Main channel reaches the coastline row and the beds are below adjacent land.
    assert channel[119].any()
    land = ~(channel | coast)
    assert dem[land].min() >= 0.8 - 1e-6
    floodplain = land & (terrain["hand"] < 2.5)
    assert floodplain.sum() > 1000
    assert np.percentile(dem[floodplain], 95) <= 4.0
    # Steep upland ridges exist for the B4 topographic physics loss.
    assert ((terrain["hand"] > 6.0) & (terrain["slope"] > 0.06)).sum() > 50


def test_exposure_schema_and_placement(artifacts: tuple[dict, dict]) -> None:
    terrain, exposure = artifacts
    water = terrain["channel_mask"] | terrain["coast_mask"]
    dev = developable_mask(terrain)
    for key in ("asset_value_musd", "population_count"):
        a = exposure[key]
        assert a.shape == (GRID, GRID) and a.dtype == np.float32
        assert np.isfinite(a).all() and (a >= 0.0).all()
        assert np.all(a[water] == 0.0)
        assert np.all(a[~dev] == 0.0)
        assert a[~water].sum() > 0.0 and (a > 0).sum() > 1000
    assert 450.0 <= exposure["asset_value_musd"].sum() <= 650.0
    assert 35000.0 <= exposure["population_count"].sum() <= 55000.0
    # Exposure concentrates in coastal/floodplain corridors (low HAND).
    low = terrain["hand"] < 3.0
    assert exposure["asset_value_musd"][low].sum() / exposure["asset_value_musd"].sum() > 0.6


def test_deterministic_reproducibility(tmp_path: Path, tmp_artifacts: tuple[Path, Path]) -> None:
    cfg = _tmp_config(tmp_path)
    terrain = fetch_or_generate_base_terrain(cfg, force_synthetic=True)
    exposure = build_exposure_layers(terrain, seed=int(cfg["seed"]), save_path=tmp_path / "exposure.npz")
    ref_t, ref_e = _load(tmp_artifacts[0]), _load(tmp_artifacts[1])
    for key in TERRAIN_KEYS:
        assert np.array_equal(np.asarray(terrain[key]), ref_t[key]), key
    for key in ref_e:
        assert np.array_equal(exposure[key], ref_e[key]), key
    a, b = generate_coastal_basin_dem(seed=42), generate_coastal_basin_dem(seed=42)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["dem"], generate_coastal_basin_dem(seed=7)["dem"])


def test_slope_and_hand_analytic() -> None:
    rows = np.mgrid[0:16, 0:16][0].astype(np.float32)
    plane = 0.3 * rows  # 0.3 m per 30 m cell -> slope 0.01
    assert np.allclose(compute_slope(plane, 30.0), 0.01, atol=1e-6)
    drain = np.zeros((16, 16), dtype=bool)
    drain[0, :] = True
    hand = compute_hand(plane, drain)
    assert np.allclose(hand, plane - plane[0, 0])
    assert np.all(compute_hand(-plane, drain) == 0.0)  # clamped non-negative


def test_process_real_dem_offline(tmp_path: Path) -> None:
    import rasterio
    from rasterio.transform import Affine

    rng = np.random.default_rng(0)
    h, w = 300, 260
    r, c = np.mgrid[0:h, 0:w].astype(np.float64)
    elev = 40.0 + 0.2 * r + 8.0 * np.sin(c / 25.0) + ndimage.gaussian_filter(rng.standard_normal((h, w)), 6) * 20
    elev = elev.astype(np.float32)
    elev[10:30, 10:40] = -9999.0  # nodata block
    path = tmp_path / "fake_dem.tif"
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32",
                       crs="EPSG:32618", transform=Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4500000.0),
                       nodata=-9999.0) as dst:
        dst.write(elev, 1)
    out = process_real_dem(path, size=GRID)
    dem, channel, coast = out["dem"], out["channel_mask"], out["coast_mask"]
    assert dem.shape == (GRID, GRID) and dem.dtype == np.float32 and np.isfinite(dem).all()
    assert coast[120:].all() and dem[coast].max() <= 0.4 + 1e-6
    assert channel.sum() >= GRID and not (channel & coast).any()
    _, n = ndimage.label(channel | coast, structure=np.ones((3, 3)))
    assert n == 1


def test_tier1_failure_falls_back_with_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           caplog: pytest.LogCaptureFixture) -> None:
    def boom(_raw_dir: Path) -> tuple[Path, str]:
        raise TimeoutError("simulated network timeout")

    monkeypatch.setattr(download_data, "_download_hf_dem", boom)
    cfg = _tmp_config(tmp_path)
    with caplog.at_level(logging.WARNING, logger=download_data.__name__):
        terrain = fetch_or_generate_base_terrain(cfg, force_synthetic=False)
    assert str(terrain["source_tag"]) == download_data.SYNTHETIC_SOURCE_TAG
    assert any("FALLBACK" in rec.getMessage() for rec in caplog.records)
    assert (Path(cfg["paths"]["data_raw"]) / "base_terrain.npz").exists()
