"""Block B1: asset-value and population exposure grids anchored on developable land.

Run: ``python -m src.data.exposure [--config config.yaml]`` (requires ``data/raw/base_terrain.npz``).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from scipy import ndimage

from src.utils.seed import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config, set_seed

logger = logging.getLogger(__name__)

DEVELOPABLE_SLOPE_MAX: float = 0.06
ASSET_TOTAL_RANGE_MUSD: tuple[float, float] = (480.0, 620.0)
POPULATION_TOTAL_RANGE: tuple[float, float] = (38000.0, 52000.0)
DEFAULT_EXPOSURE_PATH: Path = PROJECT_ROOT / "data" / "processed" / "exposure.npz"


def developable_mask(base_terrain: dict[str, np.ndarray]) -> np.ndarray:
    """Cells that can host development: gentle slope, outside channels and the coast."""
    water = base_terrain["channel_mask"].astype(bool) | base_terrain["coast_mask"].astype(bool)
    return (base_terrain["slope"] < DEVELOPABLE_SLOPE_MAX) & ~water


def build_exposure_layers(base_terrain: dict[str, np.ndarray], seed: int = 42,
                          save_path: str | Path | None = None) -> dict[str, np.ndarray]:
    """Generate spatially realistic urban/coastal exposure grids.

    Development is restricted to developable land (``slope < 0.06``, outside
    ``channel_mask`` and ``coast_mask``) and concentrated in coastal and floodplain
    corridors (low distance to coast, low HAND) around a handful of settlement cores.

    Args:
        base_terrain: Dict with ``dem``, ``slope``, ``hand``, ``channel_mask``, ``coast_mask``.
        seed: RNG seed (deterministic output for a fixed seed and terrain).
        save_path: Output ``.npz`` path (default ``data/processed/exposure.npz``).

    Returns:
        Dict with ``asset_value_musd`` and ``population_count`` (float32, shape of the
        DEM; totals ~480-620 M USD and ~38,000-52,000 residents).
    """
    rng = np.random.default_rng(seed)
    hand = base_terrain["hand"].astype(np.float64)
    coast = base_terrain["coast_mask"].astype(bool)
    size_r, size_c = hand.shape
    dev = developable_mask(base_terrain)
    if dev.sum() == 0:
        raise ValueError("No developable cells in base terrain.")

    # Corridor affinity: proximity to the coast and to low-lying floodplain land.
    dist_coast_px = ndimage.distance_transform_edt(~coast)
    corridor = 0.55 * np.exp(-dist_coast_px / 30.0) + 0.45 * np.exp(-hand / 2.5)

    # Settlement cores sampled on developable corridor land.
    weights = (corridor * dev).ravel()
    weights = weights / weights.sum()
    n_cores = 7
    centers = rng.choice(weights.size, size=n_cores, replace=False, p=weights)
    rows, cols = np.mgrid[0:size_r, 0:size_c].astype(np.float64)
    cores = np.zeros_like(hand)
    for idx in centers:
        cr, cc = divmod(int(idx), size_c)
        sigma = rng.uniform(4.0, 9.0)
        amp = rng.uniform(0.6, 1.0)
        cores += amp * np.exp(-((rows - cr) ** 2 + (cols - cc) ** 2) / (2.0 * sigma**2))

    texture = ndimage.gaussian_filter(rng.standard_normal(hand.shape), 2.0)
    texture = 1.0 + 0.25 * texture / (texture.std() + 1e-12)
    density = dev * corridor * (0.12 + cores) * np.clip(texture, 0.5, 1.5)

    # Assets concentrate more strongly in the cores (commercial), population is broader.
    asset_w = density**1.3
    pop_tex = ndimage.gaussian_filter(rng.standard_normal(hand.shape), 3.0)
    pop_w = density * np.clip(1.0 + 0.3 * pop_tex / (pop_tex.std() + 1e-12), 0.4, 1.8)
    total_assets = rng.uniform(*ASSET_TOTAL_RANGE_MUSD)
    total_pop = rng.uniform(*POPULATION_TOTAL_RANGE)
    asset = (asset_w / asset_w.sum() * total_assets).astype(np.float32)
    pop = (pop_w / pop_w.sum() * total_pop).astype(np.float32)
    asset[~dev] = 0.0
    pop[~dev] = 0.0

    out = {"asset_value_musd": asset, "population_count": pop}
    path = Path(save_path) if save_path is not None else DEFAULT_EXPOSURE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    logger.info("Saved %s (assets=%.1f M USD, population=%.0f)", path, float(asset.sum()), float(pop.sum()))
    return out


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Block B1: build exposure layers.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    set_seed(int(config["seed"]))
    terrain_path = Path(config["paths"]["data_raw"]) / "base_terrain.npz"
    with np.load(terrain_path, allow_pickle=False) as npz:
        terrain = {k: npz[k] for k in npz.files}
    out = build_exposure_layers(terrain, seed=int(config["seed"]),
                                save_path=Path(config["paths"]["data_processed"]) / "exposure.npz")
    for key, a in out.items():
        print(f"{key:>17}: shape={a.shape} dtype={a.dtype} total={a.sum():.2f} max={a.max():.4f} "
              f"nonzero_cells={int((a > 0).sum())}")


if __name__ == "__main__":
    main()
