"""Block B1: base terrain acquisition and derived terrain features.

Tier 1 attempts an auth-free lookup of one small GeoTIFF DEM from the Hugging Face
dataset ``chrimerss/FloodSimBench`` and conditions it into a 128 x 128 coastal basin.
Tier 2 is a deterministic synthetic coastal-riverine basin; it is the default and is
also used whenever Tier 1 fails (the fallback is always logged, never silent).

Run: ``python -m src.data.download_data [--try-hf-dem] [--config config.yaml]``
"""

from __future__ import annotations

import argparse
import heapq
import logging
import threading
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
from scipy import ndimage

from src.utils.seed import DEFAULT_CONFIG_PATH, load_config, set_seed

logger = logging.getLogger(__name__)

HF_REPO_ID: str = "chrimerss/FloodSimBench"
HF_REPO_TYPE: str = "dataset"
HF_TIMEOUT_S: float = 10.0
HF_DOWNLOAD_BUDGET_S: float = 180.0
HF_MAX_DEM_BYTES: int = 64 * 1024 * 1024
HF_PREFERRED_SITES: tuple[str, ...] = ("NYC001", "SF001", "MIA001", "HOU001", "LA001")

COAST_ROW_FRACTION: float = 120.0 / 128.0
UPLAND_MAX_M: float = 22.0
MAX_ELEV_M: float = 25.0
COAST_MAX_M: float = 0.4
LAND_MIN_M: float = 0.8
SYNTHETIC_SOURCE_TAG: str = "synthetic:coastal_basin_v1"

T = TypeVar("T")


# ----------------------------------------------------------------------------
# Terrain features
# ----------------------------------------------------------------------------
def compute_slope(dem: np.ndarray, pixel_size_m: float) -> np.ndarray:
    """Slope magnitude (m/m) from central finite differences (one-sided at edges)."""
    dz_dy, dz_dx = np.gradient(dem.astype(np.float64), pixel_size_m)
    return np.sqrt(dz_dx**2 + dz_dy**2).astype(np.float32)


def compute_hand(dem: np.ndarray, drainage_mask: np.ndarray) -> np.ndarray:
    """Height Above Nearest Drainage: elevation minus the elevation of the
    Euclidean-nearest drainage cell, clamped to be non-negative."""
    if not drainage_mask.any():
        raise ValueError("drainage_mask is empty; HAND is undefined.")
    _, (iy, ix) = ndimage.distance_transform_edt(~drainage_mask, return_indices=True)
    hand = dem.astype(np.float64) - dem.astype(np.float64)[iy, ix]
    hand[drainage_mask] = 0.0
    return np.clip(hand, 0.0, None).astype(np.float32)


# ----------------------------------------------------------------------------
# Tier 2: deterministic synthetic coastal-riverine basin
# ----------------------------------------------------------------------------
def _smooth_noise(rng: np.random.Generator, size: int, sigma: float) -> np.ndarray:
    field = ndimage.gaussian_filter(rng.standard_normal((size, size)), sigma, mode="reflect")
    return field / (field.std() + 1e-12)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rasterize_polyline(rows: np.ndarray, cols: np.ndarray, size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    r = np.clip(np.round(rows).astype(int), 0, size - 1)
    c = np.clip(np.round(cols).astype(int), 0, size - 1)
    mask[r, c] = True
    return mask


def _bezier(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float],
            n: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n)
    r = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0]
    c = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1]
    return r, c


def _segment_distance(rows: np.ndarray, cols: np.ndarray, a: tuple[float, float],
                      b: tuple[float, float]) -> np.ndarray:
    ar, ac = a
    br, bc = b
    vr, vc = br - ar, bc - ac
    t = ((rows - ar) * vr + (cols - ac) * vc) / (vr * vr + vc * vc)
    t = np.clip(t, 0.0, 1.0)
    return np.hypot(rows - (ar + t * vr), cols - (ac + t * vc))


def generate_coastal_basin_dem(size: int = 128, seed: int = 42) -> dict[str, np.ndarray]:
    """Deterministic synthetic coastal-riverine basin.

    Layout (north at row 0): upland ridges (8-22 m) in the north, a meandering main
    river draining north-to-south into the coast, two side tributaries, low-lying
    floodplains (0.8-3.5 m) flanking the river, and an explicit coastline along the
    southern rows (``rows >= 120`` for ``size=128``, ``dem <= 0.4 m``).

    Returns:
        Dict with ``dem`` (float32, m), ``channel_mask`` (bool) and ``coast_mask`` (bool).
    """
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:size, 0:size].astype(np.float64)
    coast_row = int(round(size * COAST_ROW_FRACTION))
    north = np.clip((coast_row - rows) / coast_row, 0.0, 1.0)

    # 1. Regional seaward ramp + multi-frequency elevation field.
    dem = (1.5 + 14.0 * north**0.85
           + 2.2 * _smooth_noise(rng, size, 0.14 * size)
           + 1.2 * _smooth_noise(rng, size, 0.06 * size)
           + 0.45 * _smooth_noise(rng, size, 0.025 * size))

    # 2. Upland ridges with sharp cross-profiles (fade towards the coast).
    s = size / 128.0
    ridge_specs = [((6, 4), (52, 30)), ((4, 92), (40, 124)), ((48, 96), (84, 124)), ((14, 40), (26, 54))]
    for (a, b) in ridge_specs:
        jitter = rng.uniform(-3.0, 3.0, size=4) * s
        pa = (a[0] * s + jitter[0], a[1] * s + jitter[1])
        pb = (b[0] * s + jitter[2], b[1] * s + jitter[3])
        d = _segment_distance(rows, cols, pa, pb)
        amp = rng.uniform(5.5, 7.5)
        dem += amp * np.exp(-0.5 * (d / (2.4 * s)) ** 2) * north**0.5

    # 3. Main river centreline (north -> coast) and two tributaries.
    phase = rng.uniform(0.0, 2.0 * np.pi, size=2)
    r_main = np.linspace(0.0, coast_row + 1.0, 6000)
    c_main = (0.5 * size + 0.11 * size * np.sin(2 * np.pi * r_main / (0.70 * size) + phase[0])
              + 0.045 * size * np.sin(2 * np.pi * r_main / (0.27 * size) + phase[1]))
    main_line = _rasterize_polyline(r_main, c_main, size)

    def main_col(r: float) -> float:
        return float(np.interp(r, r_main, c_main))

    j1, j2 = 0.45 * coast_row, 0.68 * coast_row
    t1_r, t1_c = _bezier((0.06 * size, 0.07 * size), (0.30 * size, 0.18 * size), (j1, main_col(j1)))
    t2_r, t2_c = _bezier((0.16 * size, 0.94 * size), (0.45 * size, 0.88 * size), (j2, main_col(j2)))
    trib_line = _rasterize_polyline(np.concatenate([t1_r, t2_r]), np.concatenate([t1_c, t2_c]), size)

    d_main = ndimage.distance_transform_edt(~main_line)
    d_trib = ndimage.distance_transform_edt(~trib_line)

    # 4. Valley / floodplain carving (valleys only lower the surface).
    bed_main = 0.25 + 1.45 * north
    bed_trib = 0.40 + 2.60 * north
    fp_w_main, fp_w_trib = 13.0 * s, 5.0 * s
    fp_main = np.clip(bed_main + 0.65 + 2.4 * (d_main / fp_w_main) ** 1.3, 0.8, 3.5)
    fp_trib = np.clip(bed_trib + 0.50 + 1.6 * (d_trib / fp_w_trib) ** 1.3, 0.8, 3.5)
    w_main = 1.0 - _smoothstep(0.75 * fp_w_main, 1.6 * fp_w_main, d_main)
    w_trib = 1.0 - _smoothstep(0.75 * fp_w_trib, 1.8 * fp_w_trib, d_trib)
    dem = np.minimum(dem, dem * (1.0 - w_main) + fp_main * w_main)
    dem = np.minimum(dem, dem * (1.0 - w_trib) + fp_trib * w_trib)

    # 5. Coastal lowland transition and minimum land elevation.
    land = rows < coast_row
    dem = np.where(land, np.minimum(dem, LAND_MIN_M + 0.22 * (coast_row - 1 - rows)), dem)
    dem = np.where(land, np.maximum(dem, LAND_MIN_M), dem)

    # 6. Rescale the upland portion so ridges peak at UPLAND_MAX_M.
    pivot = 4.0
    land_max = float(dem[land].max())
    if land_max > pivot:
        dem = np.where(dem > pivot, pivot + (dem - pivot) * (UPLAND_MAX_M - pivot) / (land_max - pivot), dem)

    # 7. Burn the drainage network (monotonic beds draining to the coast).
    channel_mask = ((d_main <= 1.0) | (d_trib <= 0.5)) & land
    main_cells = (d_main <= 1.0) & land
    dem = np.where(main_cells, bed_main, dem)
    trib_cells = channel_mask & ~main_cells
    dem = np.where(trib_cells, np.minimum(dem, bed_trib), dem)

    # 8. Coastline / estuary rows: 0.0-0.4 m sloping seaward.
    coast_mask = rows >= coast_row
    span = max(size - 1 - coast_row, 1)
    coast_elev = COAST_MAX_M * 0.95 * (size - 1 - rows) / span
    dem = np.where(coast_mask, np.clip(coast_elev, 0.0, COAST_MAX_M), dem)

    dem = np.clip(dem, 0.0, MAX_ELEV_M).astype(np.float32)
    return {"dem": dem, "channel_mask": channel_mask.astype(bool), "coast_mask": coast_mask.astype(bool)}


# ----------------------------------------------------------------------------
# Tier 1: Hugging Face DEM
# ----------------------------------------------------------------------------
def _run_with_timeout(fn: Callable[[], T], timeout_s: float, label: str) -> T:
    """Run ``fn`` in a daemon thread and raise ``TimeoutError`` if it exceeds ``timeout_s``."""
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # re-raised in the caller thread below
            box["error"] = exc

    worker = threading.Thread(target=target, name=f"hf-{label}", daemon=True)
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        raise TimeoutError(f"{label} exceeded {timeout_s:.0f} s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _download_hf_dem(raw_dir: Path) -> tuple[Path, str]:
    """Return a local path to one small FloodSimBench DEM GeoTIFF (cached in
    ``raw_dir/hf_dem``) and its source tag. Raises on any failure or timeout."""
    local_dir = raw_dir / "hf_dem"
    for site in HF_PREFERRED_SITES:
        cached = local_dir / site / f"{site}_DEM.tif"
        if cached.is_file() and cached.stat().st_size > 0:
            logger.info("Tier 1: using cached Hugging Face DEM %s", cached)
            return cached, f"hf:{HF_REPO_ID}/{site}/{site}_DEM.tif"

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()

    def lookup() -> str:
        for site in HF_PREFERRED_SITES:
            for entry in api.list_repo_tree(HF_REPO_ID, path_in_repo=site, repo_type=HF_REPO_TYPE, token=False):
                size = getattr(entry, "size", None)
                if entry.path.lower().endswith("_dem.tif") and size and size <= HF_MAX_DEM_BYTES:
                    return entry.path
        raise FileNotFoundError(f"No DEM GeoTIFF <= {HF_MAX_DEM_BYTES} bytes found in {HF_REPO_ID}")

    filename = _run_with_timeout(lookup, HF_TIMEOUT_S, "hf-lookup")
    logger.info("Tier 1: downloading %s from %s", filename, HF_REPO_ID)

    def download() -> str:
        return hf_hub_download(HF_REPO_ID, filename, repo_type=HF_REPO_TYPE, local_dir=local_dir,
                               etag_timeout=HF_TIMEOUT_S, token=False)

    path = Path(_run_with_timeout(download, HF_DOWNLOAD_BUDGET_S, "hf-download"))
    return path, f"hf:{HF_REPO_ID}/{filename}"


def _drainage_accumulation(dem: np.ndarray, outlet_mask: np.ndarray) -> np.ndarray:
    """Contributing area (cells) via priority-flood D8 routing towards ``outlet_mask``."""
    h, w = dem.shape
    filled = dem.astype(np.float64).copy()
    visited = outlet_mask.copy()
    receiver = np.full(h * w, -1, dtype=np.int64)
    heap: list[tuple[float, int]] = [(float(filled[r, c]), int(r * w + c)) for r, c in np.argwhere(outlet_mask)]
    heapq.heapify(heap)
    order: list[int] = []
    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while heap:
        z, idx = heapq.heappop(heap)
        order.append(idx)
        r, c = divmod(idx, w)
        for dr, dc in nbrs:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and not visited[rr, cc]:
                visited[rr, cc] = True
                filled[rr, cc] = max(filled[rr, cc], z + 1e-5)
                receiver[rr * w + cc] = idx
                heapq.heappush(heap, (float(filled[rr, cc]), rr * w + cc))
    acc = np.ones(h * w, dtype=np.float64)
    for idx in reversed(order):
        rcv = receiver[idx]
        if rcv >= 0:
            acc[rcv] += acc[idx]
    return acc.reshape(h, w)


def process_real_dem(path: str | Path, size: int = 128) -> dict[str, np.ndarray]:
    """Condition a real DEM GeoTIFF into the fixed coastal-basin frame.

    Steps: centre square crop + average resampling to ``size x size`` with rasterio,
    nodata fill (nearest valid), rotation so the lowest edge faces south, robust
    normalisation to ``0-22 m``, an explicit southern coastline (``dem <= 0.4 m``),
    and a priority-flood drainage network burned into the surface.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    with rasterio.open(Path(path)) as src:
        side = min(src.height, src.width)
        window = Window((src.width - side) // 2, (src.height - side) // 2, side, side)
        arr = src.read(1, window=window, out_shape=(size, size), resampling=Resampling.average, masked=True)
    data = np.ma.filled(arr.astype(np.float64), np.nan)
    valid = np.isfinite(data) & (data > -500.0) & (data < 9000.0)
    if valid.mean() < 0.5:
        raise ValueError(f"DEM has only {100 * valid.mean():.1f}% valid cells")
    if not valid.all():
        idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        data = data[tuple(idx)]

    edge_means = [data[0].mean(), data[:, 0].mean(), data[-1].mean(), data[:, -1].mean()]  # top, left, bottom, right
    k = {2: 0, 1: 1, 0: 2, 3: 3}[int(np.argmin(edge_means))]
    data = np.rot90(data, k).copy()

    p2, p98 = np.percentile(data, [2.0, 98.0])
    if p98 - p2 < 1e-3:
        raise ValueError("DEM is flat after resampling")
    dem = np.clip(UPLAND_MAX_M * (data - p2) / (p98 - p2), 0.0, MAX_ELEV_M)
    dem = ndimage.gaussian_filter(dem, 0.6, mode="nearest")

    rows = np.mgrid[0:size, 0:size][0].astype(np.float64)
    coast_row = int(round(size * COAST_ROW_FRACTION))
    coast_mask = rows >= coast_row
    land = ~coast_mask
    dem = np.where(land, np.minimum(dem, LAND_MIN_M + 0.22 * (coast_row - 1 - rows)), dem)
    dem = np.where(land, np.maximum(dem, LAND_MIN_M), dem)
    span = max(size - 1 - coast_row, 1)
    dem = np.where(coast_mask, np.clip(COAST_MAX_M * 0.95 * (size - 1 - rows) / span, 0.0, COAST_MAX_M), dem)

    acc = _drainage_accumulation(dem, coast_mask)
    thresh = max(64.0, float(np.quantile(acc[land], 0.96)))
    channel_mask = (acc >= thresh) & land
    if channel_mask.sum() < size:
        raise ValueError("Derived drainage network is degenerate")
    dem = np.where(channel_mask, np.maximum(dem - 0.5, 0.45), dem)
    return {"dem": np.clip(dem, 0.0, MAX_ELEV_M).astype(np.float32),
            "channel_mask": channel_mask.astype(bool), "coast_mask": coast_mask.astype(bool)}


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------
def fetch_or_generate_base_terrain(config: dict, force_synthetic: bool = True) -> dict[str, np.ndarray]:
    """Build the base terrain (Tier 1 Hugging Face DEM, else Tier 2 synthetic),
    derive ``slope`` and ``hand`` and save ``data/raw/base_terrain.npz``.

    Tier 2 is the project default (``force_synthetic=True``): every FloodSimBench DEM
    is a 1 m building-resolved urban tile, which carries no river / floodplain /
    coastline structure at the 30 m basin scale. Pass ``force_synthetic=False`` to
    attempt Tier 1 (with logged fallback to Tier 2).

    Returns:
        Dict with ``dem``, ``slope``, ``hand`` (float32, m or m/m), ``channel_mask``,
        ``coast_mask`` (bool) and ``source_tag`` (0-d str array).
    """
    size = int(config["grid_size"])
    pixel_size_m = float(config["pixel_size_m"])
    raw_dir = Path(config["paths"]["data_raw"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    base: dict[str, np.ndarray] | None = None
    source_tag = SYNTHETIC_SOURCE_TAG
    if force_synthetic:
        logger.info("Tier 1 not requested (force_synthetic=True); using Tier 2 deterministic synthetic basin.")
    else:
        try:
            dem_path, tag = _download_hf_dem(raw_dir)
            base = process_real_dem(dem_path, size=size)
            source_tag = tag
            logger.info("Tier 1 succeeded: %s", source_tag)
        except Exception as exc:  # documented fallback, always logged
            logger.warning("Tier 1 Hugging Face DEM unavailable (%s: %s). FALLBACK to Tier 2 "
                           "deterministic synthetic coastal basin.", type(exc).__name__, exc)
            base = None
    if base is None:
        base = generate_coastal_basin_dem(size=size, seed=int(config["seed"]))
        source_tag = SYNTHETIC_SOURCE_TAG

    drainage = base["channel_mask"] | base["coast_mask"]
    terrain: dict[str, np.ndarray] = {
        "dem": base["dem"].astype(np.float32),
        "slope": compute_slope(base["dem"], pixel_size_m),
        "hand": compute_hand(base["dem"], drainage),
        "channel_mask": base["channel_mask"].astype(bool),
        "coast_mask": base["coast_mask"].astype(bool),
        "source_tag": np.array(source_tag),
    }
    out_path = raw_dir / "base_terrain.npz"
    np.savez(out_path, **terrain)
    logger.info("Saved %s (source=%s)", out_path, source_tag)
    return terrain


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Block B1: build base terrain and terrain features.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--try-hf-dem", action="store_true",
                        help="Attempt the Tier 1 Hugging Face DEM (default: Tier 2 synthetic basin).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    set_seed(int(config["seed"]))
    t = fetch_or_generate_base_terrain(config, force_synthetic=not args.try_hf_dem)
    for key in ("dem", "slope", "hand"):
        a = t[key]
        print(f"{key:>6}: shape={a.shape} dtype={a.dtype} min={a.min():.4f} max={a.max():.4f} mean={a.mean():.4f}")
    print(f"channel cells={int(t['channel_mask'].sum())} coast cells={int(t['coast_mask'].sum())} "
          f"source={t['source_tag']}")


if __name__ == "__main__":
    main()
