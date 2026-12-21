"""The point vote of ``vote.py`` on torch tensors (GPU in production, CPU in the tests): same rule, hash-grid neighbours.

Rule (identical to ``vote.py``, see there): known Gaussians within 0.3 m vote with ``opacity * kernel * p_eval``; no
known voter -> the nearest known Gaussian within 1 m; else 254 when some Gaussian is within 1 m, 255 when none.

Neighbour search: Gaussians are sorted by the integer cell of side ``r`` (one grid per radius); a point scans its 27
neighbouring cells and keeps the pairs with distance <= r. Groups of points are sized by the *raw* pair count (before
the distance filter), so the working memory is bounded: about 100 bytes per raw pair.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


UNKNOWN = 254
UNCOVERED = 255
R_VOTE = 0.3
R_FALLBACK = 1.0
MIN_WEIGHT = 1e-8
MAX_RAW_PAIRS = 24_000_000
CHUNK = 8192
_OFF = 1 << 20  # cell index offset (cells are signed); 21 bits per axis


def precision6(quats: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """(n, 6) = (xx, yy, zz, xy, xz, yz) of Sigma^-1 = R diag(1 / s^2) R^T; quats wxyz, linear scales."""
    q = quats / quats.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)
    P = torch.einsum("nij,nj,nkj->nik", R, 1.0 / scales**2, R)
    return torch.stack([P[:, 0, 0], P[:, 1, 1], P[:, 2, 2], P[:, 0, 1], P[:, 0, 2], P[:, 1, 2]], 1)


def hist_to_eval(H: torch.Tensor, n_classes: int, M: torch.Tensor, tau_w: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Histogram rows (n, 32) -> (p_eval (n, E), known (n,)): the same rule as ``vote.hist_to_eval``."""
    counts = H[:, :n_classes].clamp(min=0)
    weight = counts.sum(1)
    p = counts / torch.where(weight > 0, weight, torch.ones_like(weight))[:, None]
    return p @ M, weight >= tau_w


def _keys(cells: torch.Tensor) -> torch.Tensor:
    c = cells + _OFF
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


class Grid:
    """Gaussian indices sorted by the integer cell (side ``r``) of their centre."""

    def __init__(self, positions: torch.Tensor, r: float):
        self.r = r
        keys, self.order = torch.sort(_keys(torch.floor(positions / r).long()))
        self.ukeys, counts = torch.unique_consecutive(keys, return_counts=True)
        self.ustart = torch.cumsum(counts, 0) - counts
        self.ucount = counts
        d = positions.device
        self.offsets = torch.tensor([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)],
                                    device=d, dtype=torch.long)

    def ranges(self, pts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(starts, counts), each (P, 27): the sorted-order ranges of the cells around each point."""
        cell = torch.floor(pts / self.r).long()
        keys = _keys((cell[:, None, :] + self.offsets[None]).reshape(-1, 3))
        pos = torch.searchsorted(self.ukeys, keys).clamp_(max=len(self.ukeys) - 1)
        hit = self.ukeys[pos] == keys
        zero = torch.zeros_like(pos)
        return (torch.where(hit, self.ustart[pos], zero).view(len(pts), 27),
                torch.where(hit, self.ucount[pos], zero).view(len(pts), 27))

    def pairs(self, pts: torch.Tensor, positions: torch.Tensor, r: float) -> tuple[torch.Tensor, torch.Tensor,
                                                                                 torch.Tensor]:
        """(pt, g, d2) of the Gaussians within ``r`` of each point; ``pt`` ascending."""
        starts, counts = self.ranges(pts)
        flat = counts.reshape(-1)
        cell = torch.repeat_interleave(torch.arange(len(flat), device=pts.device), flat)
        base = torch.cumsum(flat, 0) - flat
        within = torch.arange(len(cell), device=pts.device) - base[cell]
        g = self.order[starts.reshape(-1)[cell] + within]
        pt = cell // 27
        d = pts[pt] - positions[g]
        d2 = (d * d).sum(1)
        keep = d2 <= r * r
        return pt[keep], g[keep], d2[keep]


@dataclass
class Source:
    positions: torch.Tensor   # (N, 3)
    precision: torch.Tensor   # (N, 6)
    opacities: torch.Tensor   # (N,)
    p_eval: torch.Tensor      # (N, E)
    known: torch.Tensor       # (N,) bool
    grids: dict = field(default_factory=dict)

    def grid(self, r: float) -> Grid:
        if r not in self.grids:
            self.grids[r] = Grid(self.positions, r)
        return self.grids[r]


def _groups(pts: torch.Tensor, sources: list[Source], r: float) -> list[tuple[int, int]]:
    """Consecutive point ranges whose raw pair count stays under ``MAX_RAW_PAIRS`` (a single point may exceed it)."""
    raw = torch.zeros(len(pts), dtype=torch.long, device=pts.device)
    for s in sources:
        raw += s.grid(r).ranges(pts)[1].sum(1)
    cum = torch.cumsum(raw, 0).cpu()
    out, start = [], 0
    while start < len(pts):
        base = int(cum[start - 1]) if start else 0
        end = max(int(torch.searchsorted(cum, torch.tensor(base + MAX_RAW_PAIRS), right=True)), start + 1)
        out.append((start, min(end, len(pts))))
        start = end
    return out


def _vote_group(pts: torch.Tensor, sources: list[Source], n_eval: int, r_vote: float
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(P, n_eval) vote sums, (P,) number of known voters, (P,) some Gaussian within ``r_vote``."""
    V = torch.zeros(len(pts), n_eval, dtype=pts.dtype, device=pts.device)
    nk = torch.zeros(len(pts), dtype=torch.long, device=pts.device)
    near = torch.zeros(len(pts), dtype=torch.bool, device=pts.device)
    for s in sources:
        pt, g, _ = s.grid(r_vote).pairs(pts, s.positions, r_vote)
        if not len(pt):
            continue
        near[pt] = True
        d = pts[pt] - s.positions[g]
        P6 = s.precision[g].to(pts.dtype)
        x, y, z = d.unbind(1)
        q = (P6[:, 0] * x * x + P6[:, 1] * y * y + P6[:, 2] * z * z
             + 2.0 * (P6[:, 3] * x * y + P6[:, 4] * x * z + P6[:, 5] * y * z))
        w = s.opacities[g].to(pts.dtype) * torch.exp(-0.5 * q.clamp(min=0))
        keep = (w > MIN_WEIGHT) & s.known[g]
        pt, g, w = pt[keep], g[keep], w[keep]
        V.index_add_(0, pt, w[:, None] * s.p_eval[g].to(pts.dtype))
        nk += torch.bincount(pt, minlength=len(pts))
    return V, nk, near


def _fallback_group(pts: torch.Tensor, sources: list[Source], r: float) -> torch.Tensor:
    """Labels of points with no known voter: nearest known Gaussian within ``r``, else 254 / 255."""
    P = len(pts)
    res = torch.full((P,), UNCOVERED, dtype=torch.uint8, device=pts.device)
    best_d = torch.full((P,), float("inf"), dtype=pts.dtype, device=pts.device)
    best_p = torch.zeros(P, sources[0].p_eval.shape[1], dtype=pts.dtype, device=pts.device)
    has_known = torch.zeros(P, dtype=torch.bool, device=pts.device)
    for s in sources:
        pt, g, d2 = s.grid(r).pairs(pts, s.positions, r)
        if not len(pt):
            continue
        res[torch.unique(pt)] = UNKNOWN
        k = s.known[g]
        pt, g, d2 = pt[k], g[k], d2[k].to(pts.dtype)
        if not len(pt):
            continue
        dmin = torch.full((P,), float("inf"), dtype=pts.dtype, device=pts.device).scatter_reduce(
            0, pt, d2, "amin", include_self=True)
        at_min = torch.nonzero(d2 == dmin[pt])[:, 0]
        first = torch.full((P,), len(pt), dtype=torch.long, device=pts.device).scatter_reduce(
            0, pt[at_min], at_min, "amin", include_self=True)
        sel = torch.nonzero(first < len(pt))[:, 0]
        cand_d, cand_p = dmin[sel], s.p_eval[g[first[sel]]].to(pts.dtype)
        better = cand_d < best_d[sel]
        sel, cand_d, cand_p = sel[better], cand_d[better], cand_p[better]
        best_d[sel], best_p[sel] = cand_d, cand_p
        has_known[sel] = True
    lab = torch.where(best_p.sum(1) > 0, best_p.argmax(1), torch.full_like(res, UNKNOWN, dtype=torch.long)).to(
        torch.uint8)
    res[has_known] = lab[has_known]
    return res


@torch.no_grad()
def vote(points: torch.Tensor, sources: list[Source], n_eval: int, r_vote: float = R_VOTE,
         r_fallback: float | None = R_FALLBACK) -> torch.Tensor:
    """uint8 label per point (eval class, 254 or 255); ``points`` (P, 3) float on the sources' device.
    ``r_fallback=None``: no fallback (``vote.vote``)."""
    out = torch.empty(len(points), dtype=torch.uint8, device=points.device)
    for a in range(0, len(points), CHUNK):
        chunk = points[a:a + CHUNK]
        for lo, hi in _groups(chunk, sources, r_vote):
            sub = chunk[lo:hi]
            V, nk, near = _vote_group(sub, sources, n_eval, r_vote)
            pred = torch.full((len(sub),), UNCOVERED, dtype=torch.uint8, device=points.device)
            has = nk > 0
            voted = has & (V.sum(1) > 0)
            pred[voted] = V[voted].argmax(1).to(torch.uint8)
            pred[has & ~voted] = UNKNOWN
            if r_fallback is None:
                pred[~has & near] = UNKNOWN
                out[a + lo:a + hi] = pred
                continue
            todo = torch.nonzero(~has)[:, 0]
            if len(todo):
                fb = sub[todo]
                for flo, fhi in _groups(fb, sources, r_fallback):
                    pred[todo[flo:fhi]] = _fallback_group(fb[flo:fhi], sources, r_fallback)
            out[a + lo:a + hi] = pred
    return out
