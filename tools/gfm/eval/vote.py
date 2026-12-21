"""Point vote of a LiDAR point over Gaussians (G-05b plan Step 6). Pure numpy / scipy, no torch, no GPU.

For each point:
1. Gaussians within ``r_vote`` (0.3 m) of the point that are *known* (histogram weight >= tau_w) and have kernel
   weight > 0 vote with ``w = opacity * exp(-0.5 d^T Sigma^-1 d)`` (Sigma from the Gaussian's quaternion wxyz and
   linear scales) times their class distribution ``p`` mapped to the eval classes (``p_eval = p_list @ M``; list
   classes mapped to ``ignore`` have a zero row, i.e. their mass is dropped). The point takes the argmax of the summed
   votes; if the summed vote is 0 (every voter's mass was dropped) it is UNKNOWN (254).
2. If no known voter exists: the nearest known Gaussian within ``r_fallback`` (1 m) gives the label (argmax of its
   ``p_eval``; UNKNOWN if its mass was all dropped).
3. If no known Gaussian is within 1 m: UNKNOWN (254) when some (unknown) Gaussian is within 1 m, UNCOVERED (255) when
   nothing is.

With ``r_fallback=None`` (plan v1 E-sem: density readout, no fallback) step 2 is skipped: a point with no known voter
is UNKNOWN when some Gaussian is within ``r_vote``, UNCOVERED when none is.
"""

from __future__ import annotations

import itertools

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from scipy.spatial import cKDTree


UNKNOWN = 254
UNCOVERED = 255
R_VOTE = 0.3
R_FALLBACK = 1.0
MIN_WEIGHT = 1e-8  # opacity * kernel below this counts as 0
CHUNK = 2048
MAX_PAIRS = 3_000_000  # neighbour pairs per group: bounds the working memory (~0.5 GB per million pairs)
WORKERS = 1  # threads of the KD-tree queries (points.py --workers)  # points per query block (bounds the neighbour lists)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """(n, 4) wxyz -> (n, 3, 3); quaternions are normalised first."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(-1, 3, 3)


def kernel(points: np.ndarray, mu: np.ndarray, quats: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """exp(-0.5 d^T Sigma^-1 d) with Sigma = R diag(s^2) R^T, d = point - mu (all (n, .), paired rows)."""
    d = np.asarray(points, np.float64) - mu
    local = np.einsum("nji,nj->ni", quat_to_rotmat(np.asarray(quats, np.float64)), d)  # R^T d
    return np.exp(-0.5 * np.sum((local / np.asarray(scales, np.float64)) ** 2, axis=1))


def precision6(quats: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """(n, 6) float32 = (xx, yy, zz, xy, xz, yz) of Sigma^-1 = R diag(1 / s^2) R^T."""
    R = quat_to_rotmat(np.asarray(quats, np.float64))
    P = np.einsum("nij,nj,nkj->nik", R, 1.0 / np.asarray(scales, np.float64) ** 2, R)
    return np.stack([P[:, 0, 0], P[:, 1, 1], P[:, 2, 2], P[:, 0, 1], P[:, 0, 2], P[:, 1, 2]], 1).astype(np.float32)


def kernel_precision(d: np.ndarray, P6: np.ndarray) -> np.ndarray:
    """exp(-0.5 d^T Sigma^-1 d) from displacement rows ``d`` (n, 3) and ``precision6`` rows (float64 arithmetic; the
    quadratic form is >= 0 for a covariance, so rounding below 0 is clipped)."""
    d = np.asarray(d, np.float64)
    P6 = np.asarray(P6, np.float64)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    q = (P6[:, 0] * x * x + P6[:, 1] * y * y + P6[:, 2] * z * z
         + 2.0 * (P6[:, 3] * x * y + P6[:, 4] * x * z + P6[:, 5] * y * z))
    return np.exp(-0.5 * np.maximum(q, 0.0))


def hist_to_eval(H_rows: np.ndarray, n_classes: int, M: np.ndarray, tau_w: float) -> tuple[np.ndarray, np.ndarray]:
    """Histogram rows (n, 32) -> (p_eval (n, E), known (n,)). ``known`` = labelled weight >= tau_w; p = counts / weight."""
    counts = np.clip(np.asarray(H_rows[:, :n_classes], np.float64), 0.0, None)
    weight = counts.sum(1)
    p = counts / np.where(weight > 0, weight, 1.0)[:, None]
    return (p @ M).astype(np.float32), weight >= tau_w


def precompute_eval_labels(H: np.ndarray, n_classes: int, M: np.ndarray, tau_w: float, chunk: int = 1 << 21
                           ) -> tuple[np.ndarray, np.ndarray]:
    """``hist_to_eval`` over a whole histogram in chunks: (p_eval (N, E) float16, known (N,)), so a vote only gathers."""
    p = np.empty((len(H), M.shape[1]), np.float16)
    known = np.empty(len(H), bool)
    for a in range(0, len(H), chunk):
        pe, k = hist_to_eval(H[a:a + chunk], n_classes, M, tau_w)
        p[a:a + chunk], known[a:a + chunk] = pe, k
    return p, known


def gather_labels(p_eval: np.ndarray, known: np.ndarray) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    return lambda idx: (p_eval[idx].astype(np.float32), known[idx])


@dataclass
class Source:
    """A set of Gaussians (a KD-tree over the centres) with per-Gaussian labels.

    ``labels(idx) -> (p_eval (n, E), known (n,))`` is called on the neighbour indices only, so the histogram of a
    26 M Gaussian scene is never expanded."""

    positions: np.ndarray
    quats: np.ndarray
    scales: np.ndarray
    opacities: np.ndarray
    labels: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
    tree: cKDTree = field(default=None)
    precision: np.ndarray | None = None  # (N, 6) ``precision6``; computed on the gathered rows when None

    def __post_init__(self):
        if self.tree is None:
            self.tree = cKDTree(np.asarray(self.positions, np.float64), balanced_tree=False, compact_nodes=False)


def neighbours(tree: cKDTree, pts: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Flat (point index, Gaussian index) pairs within ``r``."""
    lists = tree.query_ball_point(pts, r, workers=WORKERS)
    lens = np.fromiter((len(x) for x in lists), np.int64, len(lists))
    g = np.fromiter(itertools.chain.from_iterable(lists), np.int64, int(lens.sum()))
    return np.repeat(np.arange(len(pts)), lens), g


def _fallback(pts: np.ndarray, sources: list[Source], r_fallback: float) -> np.ndarray:
    """Labels of points with no known voter: nearest known Gaussian within ``r_fallback``, else 254 / 255."""
    parts = []
    for s in sources:
        pt, g = neighbours(s.tree, pts, r_fallback)
        if len(pt):
            p, known = s.labels(g)
            parts.append((pt, np.linalg.norm(s.positions[g] - pts[pt], axis=1), p, known))
    res = np.full(len(pts), UNCOVERED, np.uint8)
    if not parts:
        return res
    pt, d, p, known = (np.concatenate(x) for x in zip(*parts))
    res[np.bincount(pt, minlength=len(pts)) > 0] = UNKNOWN
    kk = np.nonzero(known)[0]
    if len(kk):
        order = kk[np.lexsort((d[kk], pt[kk]))]  # by point, then distance
        first = order[np.unique(pt[order], return_index=True)[1]]
        res[pt[first]] = np.where(p[first].sum(1) > 0, p[first].argmax(1), UNKNOWN).astype(np.uint8)
    return res


def _split(pts: np.ndarray, sources: list[Source], r: float) -> list[np.ndarray]:
    """Index groups of ``pts`` whose neighbour pairs within ``r`` stay under ``MAX_PAIRS`` (a single point may exceed
    it), so the memory of one group is bounded however dense the Gaussians are."""
    counts = np.zeros(len(pts), np.int64)
    for s in sources:
        counts += s.tree.query_ball_point(pts, r, workers=WORKERS, return_length=True)
    cum = np.cumsum(counts)
    groups, start = [], 0
    while start < len(pts):
        base = cum[start - 1] if start else 0
        end = max(int(np.searchsorted(cum, base + MAX_PAIRS, side="right")), start + 1)
        groups.append(np.arange(start, end))
        start = end
    return groups


def _vote_chunk(pts: np.ndarray, sources: list[Source], n_eval: int, r_vote: float, r_fallback: float | None
                ) -> np.ndarray:
    P = len(pts)
    V = np.zeros((P, n_eval))
    n_known = np.zeros(P, np.int64)
    near = np.zeros(P, bool)  # some Gaussian within r_vote
    for s in sources:
        pt, g = neighbours(s.tree, pts, r_vote)
        if not len(pt):
            continue
        near[pt] = True
        d = pts[pt] - s.positions[g]
        P6 = s.precision[g] if s.precision is not None else precision6(s.quats[g], s.scales[g])
        w = s.opacities[g] * kernel_precision(d, P6)
        keep = w > MIN_WEIGHT  # kernel weights below this are treated as 0 (they cannot move an argmax)
        pt, g, w = pt[keep], g[keep], w[keep]
        if not len(pt):
            continue
        p, known = s.labels(g)
        use = known
        pt_u, wp = pt[use], w[use, None] * p[use]
        if len(pt_u):
            starts = np.flatnonzero(np.diff(pt_u, prepend=-1))  # pt is ascending: one segment per point
            V[pt_u[starts]] += np.add.reduceat(wp, starts, axis=0)
            n_known[pt_u[starts]] += np.diff(np.append(starts, len(pt_u)))
    pred = np.full(P, UNCOVERED, np.uint8)
    has = n_known > 0
    voted = has & (V.sum(1) > 0)
    pred[voted] = V[voted].argmax(1)
    pred[has & ~voted] = UNKNOWN

    if r_fallback is None:
        pred[~has & near] = UNKNOWN
        return pred
    todo = np.nonzero(~has)[0]
    if len(todo):
        sub = pts[todo]
        for idx in _split(sub, sources, r_fallback):
            pred[todo[idx]] = _fallback(sub[idx], sources, r_fallback)
    return pred


def vote(points: np.ndarray, sources: list[Source], n_eval: int, r_vote: float = R_VOTE,
         r_fallback: float | None = R_FALLBACK) -> np.ndarray:
    """uint8 label per point: eval class, ``UNKNOWN`` or ``UNCOVERED``. ``points`` (P, 3) in the Gaussians' frame."""
    points = np.asarray(points, np.float64)
    out = np.empty(len(points), np.uint8)
    for a in range(0, len(points), CHUNK):
        chunk = points[a:a + CHUNK]
        for idx in _split(chunk, sources, r_vote):
            out[a + idx] = _vote_chunk(chunk[idx], sources, n_eval, r_vote, r_fallback)
    return out
