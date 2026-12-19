"""Block B3: deterministic flood-map skill metrics in physical metres."""

from __future__ import annotations

import numpy as np

WET_THRESHOLD_M: float = 0.05


def _as_samples(a: np.ndarray) -> np.ndarray:
    """Reshape (H, W) -> (1, H*W), (B, H, W) / (B, C, H, W) -> (B, -1)."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 2:
        return a.reshape(1, -1)
    return a.reshape(a.shape[0], -1)


def _binary_scores(pred: np.ndarray, true: np.ndarray, thresh: float) -> tuple[float, float]:
    """Pooled CSI = TP / (TP + FP + FN) over all cells of all samples, and IoU averaged
    per sample. An empty union counts as perfect agreement (1.0)."""
    p, t = pred > thresh, true > thresh
    tp = np.logical_and(p, t).sum(axis=1)
    union = np.logical_or(p, t).sum(axis=1)
    csi = float(tp.sum() / union.sum()) if union.sum() > 0 else 1.0
    iou = np.where(union > 0, tp / np.maximum(union, 1), 1.0)
    return csi, float(iou.mean())


def compute_flood_metrics(pred_m: np.ndarray, true_m: np.ndarray) -> dict[str, float]:
    """Skill of predicted vs true peak depth (metres).

    Returns ``rmse_all``; ``rmse_wet`` and ``mae_wet`` over the union wet mask
    ``(true > 0.05) | (pred > 0.05)`` (0.0 if empty); ``csi_01``, ``iou_01``,
    ``csi_03``, ``iou_03`` at 0.1 m and 0.3 m (CSI pooled over all cells, IoU averaged
    per sample); and ``volume_bias_pct = 100 (sum(pred) - sum(true)) / (sum(true) + 1e-8)``.
    """
    pred, true = _as_samples(pred_m), _as_samples(true_m)
    if pred.shape != true.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {true.shape}")
    err = pred - true
    wet = (true > WET_THRESHOLD_M) | (pred > WET_THRESHOLD_M)
    csi_01, iou_01 = _binary_scores(pred, true, 0.1)
    csi_03, iou_03 = _binary_scores(pred, true, 0.3)
    return {
        "rmse_all": float(np.sqrt(np.mean(err**2))),
        "rmse_wet": float(np.sqrt(np.mean(err[wet] ** 2))) if wet.any() else 0.0,
        "mae_wet": float(np.mean(np.abs(err[wet]))) if wet.any() else 0.0,
        "csi_01": csi_01,
        "iou_01": iou_01,
        "csi_03": csi_03,
        "iou_03": iou_03,
        "volume_bias_pct": float(100.0 * (pred.sum() - true.sum()) / (true.sum() + 1e-8)),
    }
