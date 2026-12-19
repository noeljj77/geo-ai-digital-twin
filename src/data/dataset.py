"""Block B3: 9-channel conditioning pipeline (normalization, PyTorch dataset, loaders).

Normalization statistics are computed strictly on the training split. The binary
``nbs_mask`` channel (index 5) is kept raw (mean 0, std 1) so it stays interpretable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.build_dataset import CHANNEL_NAMES

NBS_MASK_CHANNEL: int = 5


def load_processed_data(config: dict[str, Any]) -> dict[str, Any]:
    """Load ``dataset.npz`` and ``splits.json`` from ``config["paths"]["data_processed"]``."""
    out_dir = Path(config["paths"]["data_processed"])
    with np.load(out_dir / "dataset.npz", allow_pickle=False) as npz:
        data: dict[str, Any] = {k: npz[k] for k in npz.files}
    with (out_dir / "splits.json").open("r", encoding="utf-8") as fh:
        data["splits"] = json.load(fh)
    return data


def compute_and_save_norm_stats(X_train: np.ndarray, Y_train: np.ndarray, save_path: str | Path) -> dict[str, Any]:
    """Per-channel mean / std (``std >= 1e-6``) of training inputs and the target scale
    ``y_scale = max(percentile(Y_train, 99.5), 1.0)``; saved as JSON.

    Args:
        X_train: Training inputs (N, 9, H, W).
        Y_train: Training targets (N, 1, H, W) in metres.
        save_path: Output JSON path (normally ``outputs/models/norm_stats.json``).
    """
    n_ch = X_train.shape[1]
    mean = np.zeros(n_ch, dtype=np.float64)
    std = np.ones(n_ch, dtype=np.float64)
    for c in range(n_ch):
        chan = X_train[:, c].astype(np.float64)
        mean[c] = chan.mean()
        std[c] = max(float(chan.std()), 1e-6)
    mean[NBS_MASK_CHANNEL], std[NBS_MASK_CHANNEL] = 0.0, 1.0
    stats = {
        "channel_names": list(CHANNEL_NAMES),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "y_scale": float(max(np.percentile(Y_train, 99.5), 1.0)),
        "num_train_samples": int(X_train.shape[0]),
    }
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    return stats


def load_norm_stats(path: str | Path) -> dict[str, Any]:
    """Read a ``norm_stats.json`` file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _stat_arrays(x: np.ndarray | torch.Tensor, norm_stats: dict[str, Any]) -> tuple[Any, Any]:
    shape = (len(norm_stats["mean"]), 1, 1)
    if isinstance(x, torch.Tensor):
        mean = torch.tensor(norm_stats["mean"], dtype=x.dtype, device=x.device).view(shape)
        std = torch.tensor(norm_stats["std"], dtype=x.dtype, device=x.device).view(shape)
    else:
        mean = np.asarray(norm_stats["mean"], dtype=np.float32).reshape(shape)
        std = np.asarray(norm_stats["std"], dtype=np.float32).reshape(shape)
    return mean, std


def normalize_x(x: np.ndarray | torch.Tensor, norm_stats: dict[str, Any]) -> np.ndarray | torch.Tensor:
    """Standardize a (..., 9, H, W) array or tensor with the training statistics."""
    mean, std = _stat_arrays(x, norm_stats)
    return (x - mean) / std


def denormalize_x(x_norm: np.ndarray | torch.Tensor, norm_stats: dict[str, Any]) -> np.ndarray | torch.Tensor:
    """Invert :func:`normalize_x`."""
    mean, std = _stat_arrays(x_norm, norm_stats)
    return x_norm * std + mean


class FloodDigitalTwinDataset(Dataset):
    """Samples ``{"x", "y", "x_raw", "storm_id", "nbs_type", "index"}`` for a subset.

    ``x`` is the normalized 9-channel input, ``x_raw`` the physical input and ``y`` the
    peak depth in metres (1, H, W). With ``augment=True`` the same random horizontal /
    vertical flips and 90-degree rotation are applied to ``x``, ``x_raw`` and ``y``.
    """

    def __init__(self, X: np.ndarray, Y: np.ndarray, indices: list[int] | np.ndarray, storm_ids: np.ndarray,
                 nbs_types: np.ndarray, norm_stats: dict[str, Any], augment: bool = False) -> None:
        self.X, self.Y = X, Y
        self.indices = np.asarray(indices, dtype=np.int64)
        self.storm_ids, self.nbs_types = storm_ids, nbs_types
        self.norm_stats = norm_stats
        self.augment = augment

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, i: int) -> dict[str, Any]:
        idx = int(self.indices[i])
        x_raw = torch.from_numpy(np.ascontiguousarray(self.X[idx], dtype=np.float32))
        y = torch.from_numpy(np.ascontiguousarray(self.Y[idx], dtype=np.float32))
        if self.augment:
            k = int(torch.randint(0, 4, (1,)).item())
            flip_h, flip_v = bool(torch.randint(0, 2, (1,)).item()), bool(torch.randint(0, 2, (1,)).item())
            x_raw, y = (torch.rot90(t, k, dims=(-2, -1)) for t in (x_raw, y))
            if flip_h:
                x_raw, y = x_raw.flip(-1), y.flip(-1)
            if flip_v:
                x_raw, y = x_raw.flip(-2), y.flip(-2)
            x_raw, y = x_raw.contiguous(), y.contiguous()
        return {
            "x": normalize_x(x_raw, self.norm_stats),
            "y": y,
            "x_raw": x_raw,
            "storm_id": int(self.storm_ids[idx]),
            "nbs_type": str(self.nbs_types[idx]),
            "index": idx,
        }


def default_num_workers() -> int:
    """``0`` on Windows (spawn-based workers are slow and fragile), else ``2``."""
    return 0 if os.name == "nt" else 2


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int = 42) -> DataLoader:
    """DataLoader with platform-appropriate workers and a seeded shuffle order."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=default_num_workers(),
                      generator=gen, pin_memory=torch.cuda.is_available(), drop_last=False)
