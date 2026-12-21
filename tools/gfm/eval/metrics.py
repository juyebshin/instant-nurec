# SPDX-License-Identifier: Apache-2.0
"""E-sem metrics: pooled-confusion mIoU over the 16 nuScenes-lidarseg eval classes (plan G-05b, Step 6).

Conventions (every scorer and the verdict must follow them):

* ``pred`` (uint8): class 0..15, ``PRED_UNKNOWN`` = 254 (covered by a Gaussian but unknown), ``PRED_UNCOVERED`` = 255.
* ``gt`` (uint8): class 0..15, ``GT_IGNORE`` = 255 (ignored / noise GT; those points are dropped, never scored).
* Confusion matrix: shape ``(16, 18)``, rows = GT class, columns = predicted class 0..15, column 16 = unknown (254),
  column 17 = uncovered (255). Integer point counts; confusions are additive across points and scenes (pooling).
* All mIoU / IoU / coverage values are in **percentage points** (0..100), never fractions.

IoU rules.
* Primary (``covered_only=False``): unknown / uncovered predictions are misses: a false negative for the GT class and
  no false positive for any class. ``IoU_c = TP_c / (TP_c + FN_c + FP_c)``, FN_c = whole GT row minus TP, FP_c = the
  class-c column over other GT rows. mIoU = mean over classes with at least one GT point.
* Covered-only (``covered_only=True``): columns 16 and 17 are dropped first. Classes are averaged when they have at
  least one *covered* GT point (a class whose GT points are all uncovered has no defined IoU there).
* Coverage = covered (pred < 254) share of the non-ignored GT points.
"""

from __future__ import annotations

import numpy as np


N_CLASSES = 16
PRED_UNKNOWN = 254
PRED_UNCOVERED = 255
GT_IGNORE = 255
N_PRED_COLS = N_CLASSES + 2
COL_UNKNOWN = N_CLASSES
COL_UNCOVERED = N_CLASSES + 1
RANGE_BINS_M = ((0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 50.0))


def range_bin_label(lo: float, hi: float) -> str:
    return f"{lo:g}-{hi:g}"


def confusion(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Confusion ``(16, 18)`` int64 from per-point ``pred`` and ``gt`` (uint8). GT-ignored points are dropped."""
    pred = np.asarray(pred).reshape(-1)
    gt = np.asarray(gt).reshape(-1)
    if pred.shape != gt.shape:
        raise ValueError(f"pred {pred.shape} and gt {gt.shape} differ")
    keep = gt != GT_IGNORE
    pred, gt = pred[keep].astype(np.int64), gt[keep].astype(np.int64)
    if gt.size and (gt.min() < 0 or gt.max() >= N_CLASSES):
        raise ValueError(f"gt must be in 0..{N_CLASSES - 1} or {GT_IGNORE} (ignore)")
    special = (pred == PRED_UNKNOWN) | (pred == PRED_UNCOVERED)
    if pred.size and (pred[~special].min(initial=0) < 0 or pred[~special].max(initial=0) >= N_CLASSES):
        raise ValueError(f"pred must be in 0..{N_CLASSES - 1}, {PRED_UNKNOWN} or {PRED_UNCOVERED}")
    col = pred.copy()
    col[pred == PRED_UNKNOWN] = COL_UNKNOWN
    col[pred == PRED_UNCOVERED] = COL_UNCOVERED
    flat = np.bincount(gt * N_PRED_COLS + col, minlength=N_CLASSES * N_PRED_COLS)
    return flat.reshape(N_CLASSES, N_PRED_COLS).astype(np.int64)


def range_bin_confusions(pred: np.ndarray, gt: np.ndarray, ranges: np.ndarray, bins=RANGE_BINS_M) -> dict:
    """Per-range-bin confusions, keys ``"0-10"`` etc. Bins are ``[lo, hi)``; the last bin also includes ``hi``."""
    pred, gt, ranges = (np.asarray(x).reshape(-1) for x in (pred, gt, ranges))
    if not pred.shape == gt.shape == ranges.shape:
        raise ValueError("pred, gt and ranges must have the same length")
    out = {}
    for i, (lo, hi) in enumerate(bins):
        sel = (ranges >= lo) & ((ranges <= hi) if i == len(bins) - 1 else (ranges < hi))
        out[range_bin_label(lo, hi)] = confusion(pred[sel], gt[sel])
    return out


def per_class_iou(conf: np.ndarray, covered_only: bool = False) -> np.ndarray:
    """Per-class IoU in percentage points, shape ``(..., n_classes)``; NaN for classes absent from GT (see module doc).

    ``conf`` may carry leading batch dimensions (used by the bootstrap).
    """
    conf = np.asarray(conf, dtype=np.float64)
    n = conf.shape[-2]  # classes (16 for E-sem; E-con reuses this with its own class count)
    if conf.shape[-1] <= n:
        raise ValueError(f"confusion must be (..., n, > n) with the unknown / uncovered columns last, got {conf.shape}")
    cls = conf[..., :n]  # covered columns
    tp = np.diagonal(cls, axis1=-2, axis2=-1)
    row = cls.sum(-1) if covered_only else conf.sum(-1)  # GT points counted for the class
    fp = cls.sum(-2) - tp
    denom = row + fp  # = tp + fn + fp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(row > 0, 100.0 * tp / denom, np.nan)
    return iou


def miou(conf: np.ndarray, covered_only: bool = False) -> np.ndarray | float:
    """Pooled-confusion mIoU in percentage points: mean of ``per_class_iou`` over classes present in GT."""
    iou = per_class_iou(conf, covered_only)
    present = ~np.isnan(iou)
    n = present.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(n > 0, np.where(present, iou, 0.0).sum(-1) / n, np.nan)
    return float(out) if np.ndim(out) == 0 else out


def coverage(conf: np.ndarray) -> float:
    """Percentage points of non-ignored GT points whose prediction is covered (pred < 254)."""
    conf = np.asarray(conf, dtype=np.float64)
    total = conf.sum()
    return float("nan") if total == 0 else float(100.0 * conf[..., : conf.shape[-2]].sum() / total)


def summarize(conf: np.ndarray) -> dict:
    """Primary and secondary E-sem numbers for one pooled confusion (percentage points)."""
    return {
        "miou": miou(conf),
        "miou_covered_only": miou(conf, covered_only=True),
        "coverage": coverage(conf),
        "per_class_iou": [None if np.isnan(v) else float(v) for v in per_class_iou(conf)],
        "n_points": int(np.sum(conf)),
    }
