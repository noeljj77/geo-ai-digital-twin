"""Block B2: vectorized PyTorch 2D diffusive-wave hydrodynamic teacher.

Rainfall (triangular hyetograph) minus infiltration storage feeds surface water that
is routed between 4-neighbour cells with Manning fluxes driven by water-surface
head differences. A coastal surge hydrograph is imposed as a fixed-stage boundary
on ``coast_mask`` (reduced next to vegetated buffers via ``surge_attenuation``).
A proportional outflow limiter guarantees mass conservation and non-negativity.

Time stepping: the storm is split into ``S = min(max_substeps, max(40, int(duration_hr * 10)))``
hyetograph steps; each step is routed with ``ceil(step_s / dt_sec)`` sub-iterations
of ``dt_eff <= dt_sec`` so that simulated time matches the storm duration.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

DEFAULT_SIMULATOR: dict[str, float] = {
    "dt_sec": 15.0,
    "max_substeps": 160,
    "h_min_m": 0.0001,
    "max_flux_fraction": 0.24,
}
RAIN_PEAK_FRACTION: float = 0.4
SURGE_PEAK_FRACTION: float = 0.5
HEAD_SHARE_CAP: float = 0.25  # per-direction outflow <= 25% of the head difference (no overshoot)
COAST_ATTENUATION_WINDOW: int = 5
_WALL: float = 1.0e6


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Map ``auto|cpu|cuda`` (or a torch.device) to an available torch.device."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    return torch.device(device)


def rain_intensity_mm_hr(t_hr: float, peak_rain_mm_hr: float, duration_hr: float) -> float:
    """Triangular hyetograph peaking at ``0.4 * duration_hr``."""
    t_peak = RAIN_PEAK_FRACTION * duration_hr
    if t_hr <= 0.0 or t_hr >= duration_hr:
        return 0.0
    if t_hr <= t_peak:
        return peak_rain_mm_hr * t_hr / t_peak
    return peak_rain_mm_hr * (duration_hr - t_hr) / (duration_hr - t_peak)


def surge_stage_m(t_hr: float, storm_surge_m: float, duration_hr: float) -> float:
    """Smooth surge hydrograph rising from 0 to ``storm_surge_m`` at ``0.5 * duration_hr``."""
    x = min(max(t_hr / duration_hr, 0.0), 1.0)
    return storm_surge_m * math.sin(math.pi * x) ** 2


def _neighbours(field: torch.Tensor, pad_value: float) -> torch.Tensor:
    """Stack the N, S, W, E neighbours of ``field`` (..., H, W) -> (4, ..., H, W)."""
    p = F.pad(field, (1, 1, 1, 1), mode="constant", value=pad_value)
    return torch.stack([p[..., :-2, 1:-1], p[..., 2:, 1:-1], p[..., 1:-1, :-2], p[..., 1:-1, 2:]], dim=0)


def _face_terms(dem: torch.Tensor, n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Static interface terms: ``max(dem, dem_nbr)`` and ``1 / n_eff`` with ``n_eff = 0.5 (n + n_nbr)``."""
    z_face = torch.maximum(dem.unsqueeze(0), _neighbours(dem, _WALL))
    inv_n_eff = 2.0 / (n.unsqueeze(0) + _neighbours(n, 1.0))
    return z_face, inv_n_eff


def _route(h: torch.Tensor, dem: torch.Tensor, z_face: torch.Tensor, inv_n_eff: torch.Tensor,
           dt: float, dx: float, h_min: float, max_flux_fraction: float) -> torch.Tensor:
    eta = dem + h
    eta0 = eta.unsqueeze(0)
    eta_nb = _neighbours(eta, _WALL)
    d_eta = torch.relu(eta0 - eta_nb)
    h_flow = torch.clamp(torch.maximum(eta0, eta_nb) - z_face, min=0.0)
    # Manning: v = (1/n_eff) h_flow^(2/3) sqrt(d_eta/dx);  out = v * h_flow * dt / dx
    out = inv_n_eff * h_flow.pow(5.0 / 3.0) * torch.sqrt(d_eta / dx + 1e-12) * (dt / dx)
    out = torch.minimum(out, HEAD_SHARE_CAP * d_eta)  # zero where d_eta == 0
    out = out * (h > h_min).unsqueeze(0)
    out_sum = out.sum(dim=0)
    # Mass-conservation & stability limiter: total release <= max_flux_fraction * h.
    scale = torch.clamp(max_flux_fraction * h / (out_sum + 1e-12), max=1.0)
    out = out * scale.unsqueeze(0)
    out_sum = out.sum(dim=0)
    out_n, out_s, out_w, out_e = out[0], out[1], out[2], out[3]
    inflow = (F.pad(out_s[..., :-1, :], (0, 0, 1, 0)) + F.pad(out_n[..., 1:, :], (0, 0, 0, 1))
              + F.pad(out_e[..., :, :-1], (1, 0, 0, 0)) + F.pad(out_w[..., :, 1:], (0, 1, 0, 0)))
    return torch.relu(h - out_sum + inflow)


def diffusive_wave_step(h: torch.Tensor, dem: torch.Tensor, n: torch.Tensor, dt: float, dx: float,
                        h_min: float, max_flux_fraction: float) -> torch.Tensor:
    """One mass-conserving explicit diffusive-wave routing step on a closed domain.

    For each 4-neighbour face with positive head difference ``d_eta``: effective flow
    depth ``h_flow = max(eta, eta_nbr) - max(dem, dem_nbr)``, ``n_eff = 0.5 (n + n_nbr)``,
    ``v = (1/n_eff) h_flow^(2/3) sqrt(d_eta/dx)`` and ``out = v h_flow dt / dx``. Outflows
    are capped at 25% of ``d_eta`` per face and rescaled so their sum never exceeds
    ``max_flux_fraction * h``.

    Args:
        h: Water depth (m), shape (..., H, W).
        dem: Bed elevation (m), broadcastable to ``h``.
        n: Manning roughness, broadcastable to ``h``.
        dt: Time step (s).
        dx: Cell size (m).
        h_min: Depth below which a cell does not release water (m).
        max_flux_fraction: Maximum fraction of ``h`` a cell may release per step.

    Returns:
        Updated non-negative depth with identical total volume.
    """
    dem_b = dem.expand_as(h)
    z_face, inv_n_eff = _face_terms(dem_b, n.expand_as(h))
    return _route(h, dem_b, z_face, inv_n_eff, dt, dx, h_min, max_flux_fraction)


@torch.inference_mode()
def simulate_flood_batch(dem: np.ndarray, mannings_n: np.ndarray, infiltration_storage: np.ndarray,
                         coast_mask: np.ndarray, surge_attenuation: np.ndarray, peak_rain_mm_hr: float,
                         duration_hr: float, storm_surge_m: float, pixel_size_m: float = 30.0,
                         config: dict[str, Any] | None = None,
                         device: str | torch.device = "cpu") -> tuple[np.ndarray, float]:
    """Simulate ``B`` surface variants (e.g. NbS strategies) under the same storm.

    ``dem`` and ``coast_mask`` are (H, W); ``mannings_n``, ``infiltration_storage`` and
    ``surge_attenuation`` are (B, H, W). Returns ``(h_max (B, H, W) float32, elapsed_ms)``
    where ``elapsed_ms`` is the wall-clock time for the whole batch.
    """
    sim = dict(DEFAULT_SIMULATOR)
    if config:
        sim.update(config.get("simulator", config))
    dev = resolve_device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    atten = np.asarray(surge_attenuation, dtype=np.float32)
    coast_factor_np = np.stack([ndimage.minimum_filter(a, size=COAST_ATTENUATION_WINDOW, mode="nearest")
                                for a in atten])
    f32 = dict(dtype=torch.float32, device=dev)
    n = torch.as_tensor(np.asarray(mannings_n), **f32)
    batch = n.shape[0]
    z = torch.as_tensor(dem, **f32).expand(batch, -1, -1).contiguous()
    storage = torch.as_tensor(np.asarray(infiltration_storage), **f32) / 1000.0
    coast = torch.as_tensor(np.asarray(coast_mask, dtype=bool), device=dev).expand(batch, -1, -1)
    coast_factor = torch.as_tensor(coast_factor_np, **f32)
    z_face, inv_n_eff = _face_terms(z, n)

    S = int(min(int(sim["max_substeps"]), max(40, int(duration_hr * 10))))
    step_hr = duration_hr / S
    step_s = step_hr * 3600.0
    n_route = max(1, math.ceil(step_s / float(sim["dt_sec"])))
    dt_eff = step_s / n_route
    h_min, ff = float(sim["h_min_m"]), float(sim["max_flux_fraction"])

    h = torch.zeros_like(z)
    h_max = torch.zeros_like(z)
    for s in range(S):
        for k in range(n_route):
            t_hr = (s + (k + 0.5) / n_route) * step_hr
            dh_rain = rain_intensity_mm_hr(t_hr, peak_rain_mm_hr, duration_hr) * (dt_eff / 3600.0) / 1000.0
            # Rainfall first fills the remaining infiltration / detention storage.
            avail = h + dh_rain
            infil = torch.minimum(avail, storage)
            storage = storage - infil
            h = avail - infil
            # Fixed-stage surge boundary on the coast.
            coast_h = torch.clamp(surge_stage_m(t_hr, storm_surge_m, duration_hr) * coast_factor - z, min=0.0)
            h = torch.where(coast, coast_h, h)
            h = _route(h, z, z_face, inv_n_eff, dt_eff, pixel_size_m, h_min, ff)
            h = torch.where(coast, coast_h, h)
            h_max = torch.maximum(h_max, h)

    result = h_max.cpu().numpy().astype(np.float32)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return result, elapsed_ms


def simulate_flood_event(dem: np.ndarray, mannings_n: np.ndarray, infiltration_storage: np.ndarray,
                         coast_mask: np.ndarray, surge_attenuation: np.ndarray, peak_rain_mm_hr: float,
                         duration_hr: float, storm_surge_m: float, pixel_size_m: float = 30.0,
                         config: dict[str, Any] | None = None,
                         device: str | torch.device = "cpu") -> tuple[np.ndarray, float]:
    """Simulate one compound rainfall + surge event and return peak flood depth.

    Args:
        dem: Bed elevation (m), (H, W).
        mannings_n: Manning roughness, (H, W).
        infiltration_storage: Initial infiltration / detention capacity (mm), (H, W).
        coast_mask: Boolean fixed-stage sea boundary, (H, W).
        surge_attenuation: Surge stage multiplier (1 = none), (H, W); each coast cell's
            boundary stage uses the minimum attenuation within 2 cells.
        peak_rain_mm_hr: Peak rainfall intensity (mm/hr).
        duration_hr: Storm duration (hr).
        storm_surge_m: Peak surge stage (m above datum).
        pixel_size_m: Cell size (m).
        config: Full config (uses ``config["simulator"]``) or a simulator dict; defaults
            to :data:`DEFAULT_SIMULATOR`.
        device: ``auto``, ``cpu`` or ``cuda``.

    Returns:
        ``(h_max, elapsed_ms)``: peak depth (m, float32, (H, W)) and wall-clock time.
    """
    h_max, elapsed_ms = simulate_flood_batch(
        dem, np.asarray(mannings_n)[None], np.asarray(infiltration_storage)[None], coast_mask,
        np.asarray(surge_attenuation)[None], peak_rain_mm_hr, duration_hr, storm_surge_m,
        pixel_size_m=pixel_size_m, config=config, device=device)
    return h_max[0], elapsed_ms
