"""Block B2: Nature-based Solution (NbS) parameterizer.

Translates an NbS strategy into the surface fields consumed by the hydrodynamic
teacher: Manning roughness, infiltration / detention storage, the binary
intervention footprint and a coastal surge attenuation factor.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

NBS_STRATEGIES: tuple[str, ...] = ("baseline", "mangrove_buffer", "wetland_detention", "hybrid_nbs")
NBS_COSTS_MUSD: dict[str, float] = {
    "baseline": 0.0,
    "mangrove_buffer": 12.0,
    "wetland_detention": 18.0,
    "hybrid_nbs": 26.0,
}

FLOODPLAIN_HAND_M: float = 3.0
N_FLOODPLAIN, N_UPLAND, N_CHANNEL = 0.035, 0.055, 0.030
STORAGE_FLOODPLAIN_MM, STORAGE_UPLAND_MM, STORAGE_WATER_MM = 12.0, 22.0, 0.0
N_MANGROVE, MANGROVE_STORAGE_ADD_MM, MANGROVE_SURGE_ATTENUATION = 0.18, 25.0, 0.55
N_WETLAND, WETLAND_STORAGE_ADD_MM, WETLAND_HAND_MAX_M = 0.09, 70.0, 2.5
WETLAND_COAST_DIST_RANGE: tuple[float, float] = (12.0, 75.0)  # broad lower/middle floodplain (cells)
N_CHANNEL_UPGRADED = 0.022


def baseline_surface_fields(base_terrain: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Unmodified surface: roughness and storage by land class, no NbS, no attenuation."""
    hand = base_terrain["hand"]
    water = base_terrain["channel_mask"].astype(bool) | base_terrain["coast_mask"].astype(bool)
    floodplain = (hand <= FLOODPLAIN_HAND_M) & ~water
    shape = hand.shape
    n = np.full(shape, N_UPLAND, dtype=np.float32)
    n[floodplain] = N_FLOODPLAIN
    n[water] = N_CHANNEL
    storage = np.full(shape, STORAGE_UPLAND_MM, dtype=np.float32)
    storage[floodplain] = STORAGE_FLOODPLAIN_MM
    storage[water] = STORAGE_WATER_MM
    return {
        "mannings_n": n,
        "infiltration_storage": storage,
        "nbs_mask": np.zeros(shape, dtype=np.float32),
        "surge_attenuation": np.ones(shape, dtype=np.float32),
    }


def mangrove_buffer_footprint(base_terrain: dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Coastal / estuarine vegetated band adjacent to ``coast_mask`` with jittered
    along-shore width and lateral extent, plus a short estuarine fringe on the lower
    river banks. Channel and coast cells are never part of the footprint."""
    channel = base_terrain["channel_mask"].astype(bool)
    coast = base_terrain["coast_mask"].astype(bool)
    land = ~(channel | coast)
    h, w = coast.shape
    cols = np.arange(w)[None, :]
    dist_coast = ndimage.distance_transform_edt(~coast)
    profile = ndimage.gaussian_filter1d(rng.standard_normal(w), sigma=10.0, mode="wrap")
    profile = profile / (profile.std() + 1e-12)
    width = np.clip(rng.uniform(5.0, 7.0) + 1.5 * profile, 3.0, 9.0)[None, :]
    c0 = int(rng.integers(0, 10))
    c1 = w - int(rng.integers(0, 10))
    band = land & (dist_coast <= width) & (cols >= c0) & (cols < c1)
    estuary_len = float(rng.integers(10, 18))
    dist_channel = ndimage.distance_transform_edt(~channel)
    estuary = land & (dist_channel <= 2.0) & (dist_coast <= estuary_len)
    return band | estuary


def wetland_detention_footprint(base_terrain: dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Two or three jittered elliptical detention wetlands on low-HAND floodplain
    corridors flanking the river (12-75 cells inland), placed in distinct along-river reaches."""
    hand = base_terrain["hand"]
    channel = base_terrain["channel_mask"].astype(bool)
    coast = base_terrain["coast_mask"].astype(bool)
    land = ~(channel | coast)
    low = land & (hand < WETLAND_HAND_MAX_M)
    dist_channel = ndimage.distance_transform_edt(~channel)
    dist_coast = ndimage.distance_transform_edt(~coast)
    cand = (low & (dist_channel >= 1.5) & (dist_channel <= 12.0)
            & (dist_coast >= WETLAND_COAST_DIST_RANGE[0]) & (dist_coast <= WETLAND_COAST_DIST_RANGE[1]))
    if not cand.any():
        raise ValueError("No floodplain cells available for wetland detention.")
    rows, cols = np.mgrid[0:hand.shape[0], 0:hand.shape[1]].astype(np.float64)
    cand_rows = rows[cand]
    n_wet = int(rng.integers(2, 4))
    edges = np.linspace(cand_rows.min(), cand_rows.max() + 1.0, n_wet + 1)
    footprint = np.zeros(hand.shape, dtype=bool)
    for k in range(n_wet):
        reach = cand & (rows >= edges[k]) & (rows < edges[k + 1])
        idx = np.flatnonzero(reach)
        if idx.size == 0:
            continue
        cr, cc = divmod(int(rng.choice(idx)), hand.shape[1])
        a, b = rng.uniform(7.0, 11.0), rng.uniform(4.5, 7.0)
        theta = rng.uniform(0.0, np.pi)
        dr, dc = rows - cr, cols - cc
        u = (dr * np.cos(theta) + dc * np.sin(theta)) / a
        v = (-dr * np.sin(theta) + dc * np.cos(theta)) / b
        footprint |= (u**2 + v**2 <= 1.0) & low
    if not footprint.any():
        raise ValueError("Wetland footprint is empty.")
    return footprint


def apply_nbs_intervention(base_terrain: dict[str, np.ndarray], nbs_type: str,
                           rng: np.random.Generator) -> dict[str, np.ndarray | float]:
    """Return the surface fields for one NbS strategy.

    Args:
        base_terrain: Dict with ``hand``, ``channel_mask`` and ``coast_mask``.
        nbs_type: One of :data:`NBS_STRATEGIES`.
        rng: Generator driving the footprint jitter.

    Returns:
        Dict with ``mannings_n``, ``infiltration_storage`` (mm), ``nbs_mask`` (0/1),
        ``surge_attenuation`` (all float32, grid-shaped) and ``cost_musd`` (float).
    """
    if nbs_type not in NBS_STRATEGIES:
        raise ValueError(f"Unknown nbs_type {nbs_type!r}; expected one of {NBS_STRATEGIES}.")
    fields = baseline_surface_fields(base_terrain)
    n, storage = fields["mannings_n"], fields["infiltration_storage"]
    mask, atten = fields["nbs_mask"], fields["surge_attenuation"]

    if nbs_type in ("mangrove_buffer", "hybrid_nbs"):
        mangrove = mangrove_buffer_footprint(base_terrain, rng)
        mask[mangrove] = 1.0
        n[mangrove] = N_MANGROVE
        storage[mangrove] += MANGROVE_STORAGE_ADD_MM
        atten[mangrove] = MANGROVE_SURGE_ATTENUATION
    if nbs_type in ("wetland_detention", "hybrid_nbs"):
        wetland = wetland_detention_footprint(base_terrain, rng) & (mask == 0.0)
        mask[wetland] = 1.0
        n[wetland] = N_WETLAND
        storage[wetland] += WETLAND_STORAGE_ADD_MM
    if nbs_type == "hybrid_nbs":
        n[base_terrain["channel_mask"].astype(bool)] = N_CHANNEL_UPGRADED

    return {
        "mannings_n": n.astype(np.float32),
        "infiltration_storage": storage.astype(np.float32),
        "nbs_mask": mask.astype(np.float32),
        "surge_attenuation": atten.astype(np.float32),
        "cost_musd": float(NBS_COSTS_MUSD[nbs_type]),
    }
