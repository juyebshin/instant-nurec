"""Per-Gaussian class histograms -> readouts (pure numpy; no gsplat, safe to import in CPU tests).

Channel layout (N, 32): 0..C-1 = class list v0 classes, 31 = every non-ego pixel (``tools/gfm/lift.py``).
"""

from __future__ import annotations

import numpy as np


N_CHANNELS = 32
ANY_CHANNEL = 31  # every non-ego pixel
NO_LABEL = 255
TAU_W = 1.0  # native-pixel area; a priori (plan Step 2), sensitivity 0.25 / 4 on dev only


def readouts(H, n_classes: int, tau_w: float = TAU_W) -> dict[str, np.ndarray]:
    """Per-Gaussian readouts of a histogram: weight (labelled area), p (class distribution; uniform where weight is
    0), sem_logits = log(p + 1e-6), entropy (nats), labelled_frac = weight / any-pixel area (0 where never seen),
    unknown = weight < tau_w."""
    H = np.asarray(H.detach().cpu() if hasattr(H, "detach") else H, np.float64)
    counts = np.clip(H[:, :n_classes], 0.0, None)  # gradients of exact zeros can come back as -0 / tiny negatives
    weight = counts.sum(1)
    safe = np.where(weight > 0, weight, 1.0)[:, None]
    p = np.where(weight[:, None] > 0, counts / safe, 1.0 / n_classes)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -(np.where(p > 0, p * np.log(p), 0.0)).sum(1)
    seen = H[:, ANY_CHANNEL]
    return {
        "weight": weight.astype(np.float32),
        "p": p.astype(np.float32),
        "sem_logits": np.log(p + 1e-6).astype(np.float32),
        "entropy": entropy.astype(np.float32),
        "labelled_frac": np.where(seen > 0, weight / np.where(seen > 0, seen, 1.0), 0.0).astype(np.float32),
        "unknown": weight < tau_w,
    }
