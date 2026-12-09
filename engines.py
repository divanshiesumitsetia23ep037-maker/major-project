"""Spatial traversal engines for 2D recurrences with top/left dependencies.

All engines compute exactly the same recurrence:

    S(i,j) = step( XP(i,j), S(i-1,j), S(i,j-1) )

where S is a tuple of state tensors (h,) for GRU-type cells or (h, c) for LSTM-type cells,
XP(i,j) is the pre-computed input projection, and out-of-image neighbours take the supplied
boundary states (zeros by default).

Tensor layout (D = scan directions, batched; B = batch):
    xp            [D, B, H, W, G]
    states        tuple of [D, B, H, W, Hd]
    init_top      tuple of [D, B, W, Hd]   states of the virtual row i = -1
    init_left     tuple of [D, B, H, Hd]   states of the virtual column j = -1
    step_fn(xp_k [D, N, G], top tuple of [D, N, Hd], left tuple of [D, N, Hd]) -> tuple of [D, N, Hd]

Engines
  raster_scan            pixel-by-pixel reference: H*W sequential steps (correctness reference)
  wavefront_scan         anti-diagonal (i + j = t) processing: H + W - 1 sequential steps
  tiled_wavefront_scan   tiles of Th x Tw processed in tile-level wavefront order; each tile is an
                         intra-tile wavefront. Boundary states are passed between tiles so the
                         result is mathematically identical to the global scan
                         (independent=True resets boundaries: the base paper's patch protocol).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, Sequence

import torch

StepFn = Callable[[torch.Tensor, tuple, tuple], tuple]


def _zeros_like_boundary(ref: torch.Tensor, n_states: int, D: int, B: int, L: int, Hd: int):
    return tuple(ref.new_zeros(D, B, L, Hd) for _ in range(n_states))


# ----------------------------------------------------------------------------------------------
# Raster (pixel-by-pixel) reference
# ----------------------------------------------------------------------------------------------
def raster_scan(step_fn: StepFn, xp: torch.Tensor, n_states: int, hidden: int,
                init_top=None, init_left=None):
    D, B, H, W, _ = xp.shape
    if init_top is None:
        init_top = _zeros_like_boundary(xp, n_states, D, B, W, hidden)
    if init_left is None:
        init_left = _zeros_like_boundary(xp, n_states, D, B, H, hidden)
    prev_row = [tuple(s[:, :, j] for s in init_top) for j in range(W)]
    rows = []
    for i in range(H):
        left = tuple(s[:, :, i] for s in init_left)
        cur = []
        for j in range(W):
            new = step_fn(xp[:, :, i, j], prev_row[j], left)
            cur.append(new)
            left = new
        rows.append(cur)
        prev_row = cur
    return tuple(
        torch.stack([torch.stack([rows[i][j][k] for j in range(W)], dim=2) for i in range(H)], dim=2)
        for k in range(n_states)
    )


# ----------------------------------------------------------------------------------------------
# Global anti-diagonal wavefront (skewed representation)
# ----------------------------------------------------------------------------------------------
@lru_cache(maxsize=64)
def _skew_indices(H: int, W: int, device_str: str):
    """col_of[i, t] = t - i clamped (for gathering x along W into skewed time axis),
    t_of[i, j] = i + j (for un-skewing)."""
    T = H + W - 1
    dev = torch.device(device_str)
    i = torch.arange(H, device=dev).view(H, 1)
    t = torch.arange(T, device=dev).view(1, T)
    col_of = (t - i).clamp(0, W - 1)
    j = torch.arange(W, device=dev).view(1, W)
    t_of = i + j
    return col_of, t_of


def skew(x: torch.Tensor) -> torch.Tensor:
    """[D, B, H, W, F] -> [D, B, H, H+W-1, F] with skewed[..., i, t, :] = x[..., i, t-i, :] (garbage where invalid)."""
    D, B, H, W, F = x.shape
    col_of, _ = _skew_indices(H, W, str(x.device))
    idx = col_of.view(1, 1, H, -1, 1).expand(D, B, H, col_of.shape[1], F)
    return torch.gather(x, 3, idx)


def unskew(xs: torch.Tensor, W: int) -> torch.Tensor:
    """[D, B, H, T, F] -> [D, B, H, W, F] with out[..., i, j, :] = xs[..., i, i+j, :]."""
    D, B, H, T, F = xs.shape
    _, t_of = _skew_indices(H, W, str(xs.device))
    idx = t_of.view(1, 1, H, W, 1).expand(D, B, H, W, F)
    return torch.gather(xs, 3, idx)


def wavefront_scan(step_fn: StepFn, xp: torch.Tensor, n_states: int, hidden: int,
                   init_top=None, init_left=None, return_steps: bool = False):
    """Process anti-diagonals t = i + j in H + W - 1 sequential steps.

    At step t only the valid rows lo..hi (lo = max(0, t-W+1), hi = min(H-1, t)) are computed, so
    the work per step equals the diagonal length (no masked waste)."""
    D, B, H, W, G = xp.shape
    T = H + W - 1
    Hd = hidden
    xs = skew(xp)  # [D, B, H, T, G]
    zero_row = xp.new_zeros(D, B, 1, Hd)
    prev = None  # tuple of [D, B, H, Hd] (full column; invalid rows are zero)
    cols = [[] for _ in range(n_states)]
    for t in range(T):
        lo, hi = max(0, t - W + 1), min(H - 1, t)
        k = hi - lo + 1
        # top neighbour of row i is state at (i-1, j) = prev column row i-1
        tops, lefts = [], []
        for s in range(n_states):
            if prev is None:
                top_s = xp.new_zeros(D, B, k, Hd)
                left_s = xp.new_zeros(D, B, k, Hd)
            else:
                if lo == 0:
                    top_s = torch.cat([zero_row, prev[s][:, :, 0:hi]], dim=2) if hi > 0 else zero_row
                else:
                    top_s = prev[s][:, :, lo - 1:hi]
                left_s = prev[s][:, :, lo:hi + 1]
            if init_top is not None and lo == 0:
                # row 0 at column j = t uses the virtual row -1
                b = init_top[s][:, :, t:t + 1]
                top_s = torch.cat([b, top_s[:, :, 1:]], dim=2)
            if init_left is not None and hi == t:
                # row hi = t is at column j = 0 and uses the virtual column -1
                b = init_left[s][:, :, t:t + 1]
                left_s = torch.cat([left_s[:, :, :-1], b], dim=2) if k > 1 else b
            tops.append(top_s.reshape(D, B * k, Hd))
            lefts.append(left_s.reshape(D, B * k, Hd))
        x_t = xs[:, :, lo:hi + 1, t].reshape(D, B * k, G)
        new = step_fn(x_t, tuple(tops), tuple(lefts))
        full = []
        for s in range(n_states):
            v = new[s].reshape(D, B, k, Hd)
            if lo > 0 or hi < H - 1:
                v = torch.nn.functional.pad(v, (0, 0, lo, H - 1 - hi))
            full.append(v)
            cols[s].append(v)
        prev = tuple(full)
    out = tuple(unskew(torch.stack(c, dim=3), W) for c in cols)
    return (out, T) if return_steps else out


# ----------------------------------------------------------------------------------------------
# Tiled wavefront (dependency preserving or independent tiles)
# ----------------------------------------------------------------------------------------------
def tile_grid(H: int, W: int, th: int, tw: int):
    rows = [(a, min(a + th, H)) for a in range(0, H, th)]
    cols = [(b, min(b + tw, W)) for b in range(0, W, tw)]
    return rows, cols


def tiled_wavefront_scan(step_fn: StepFn, proj_fn: Callable[[slice, slice], torch.Tensor], H: int, W: int,
                         n_states: int, hidden: int, tile: Sequence[int] = (64, 64), independent: bool = False,
                         ref: torch.Tensor | None = None, D: int | None = None, B: int | None = None,
                         inner: str = "wavefront", collect: bool = True, on_tile=None):
    """Tiled traversal.

    proj_fn(rows: slice, cols: slice) -> xp tile [D, B, th, tw, G] (input projection computed lazily per
    tile, so memory stays tile-sized). Tiles are visited in tile-diagonal order s = a + b; tiles on the
    same tile-diagonal are independent of each other (only their top/left neighbours on diagonal s-1
    are needed) and are batched together when their shapes match.

    Returns tuple of full state maps [D, B, H, W, Hd] if collect, else None (on_tile callback receives
    (row_slice, col_slice, states) for streaming consumers such as a 1x1 output head).
    """
    th, tw = tile
    rows, cols = tile_grid(H, W, th, tw)
    nr, nc = len(rows), len(cols)
    inner_fn = wavefront_scan if inner == "wavefront" else raster_scan
    # boundary storage: bottom row of tile (a,b) and right column of tile (a,b)
    bottom = {}
    right = {}
    outs = None
    for s in range(nr + nc - 1):
        group = [(a, s - a) for a in range(max(0, s - nc + 1), min(nr, s + 1))]
        # batch tiles with identical shape
        by_shape = {}
        for a, b in group:
            shp = (rows[a][1] - rows[a][0], cols[b][1] - cols[b][0])
            by_shape.setdefault(shp, []).append((a, b))
        for (h_t, w_t), tiles in by_shape.items():
            xps, tops, lefts = [], [], []
            for a, b in tiles:
                rs, cs = slice(*rows[a]), slice(*cols[b])
                xp_t = proj_fn(rs, cs)
                xps.append(xp_t)
                Dd, Bb = xp_t.shape[0], xp_t.shape[1]
                if independent or a == 0:
                    tops.append(tuple(xp_t.new_zeros(Dd, Bb, w_t, hidden) for _ in range(n_states)))
                else:
                    tops.append(bottom.pop((a - 1, b)))
                if independent or b == 0:
                    lefts.append(tuple(xp_t.new_zeros(Dd, Bb, h_t, hidden) for _ in range(n_states)))
                else:
                    lefts.append(right.pop((a, b - 1)))
            nb = len(tiles)
            xp_cat = torch.cat(xps, dim=1)  # batch tiles along B
            top_cat = tuple(torch.cat([t[k] for t in tops], dim=1) for k in range(n_states))
            left_cat = tuple(torch.cat([l[k] for l in lefts], dim=1) for k in range(n_states))
            st = inner_fn(step_fn, xp_cat, n_states, hidden, init_top=top_cat, init_left=left_cat)
            Bb = xps[0].shape[1]
            for n, (a, b) in enumerate(tiles):
                st_n = tuple(x[:, n * Bb:(n + 1) * Bb] for x in st)
                if not independent:
                    if a + 1 < nr:
                        bottom[(a, b)] = tuple(x[:, :, -1] for x in st_n)
                    if b + 1 < nc:
                        right[(a, b)] = tuple(x[:, :, :, -1] for x in st_n)
                rs, cs = slice(*rows[a]), slice(*cols[b])
                if on_tile is not None:
                    on_tile(rs, cs, st_n)
                if collect:
                    if outs is None:
                        Dd = st_n[0].shape[0]
                        outs = tuple(st_n[0].new_zeros(Dd, Bb, H, W, hidden) for _ in range(n_states))
                        outs = tuple(o.clone() for o in outs)
                    # out-of-place assembly keeps autograd intact
                    for k in range(n_states):
                        outs[k][:, :, rs, cs] = st_n[k]
    return outs


def dependency_stages(H: int, W: int, tile=None, mode: str = "wavefront") -> int:
    """Number of strictly sequential dependency stages (ideal, unlimited processing elements)."""
    if mode == "raster":
        return H * W
    if mode == "wavefront" or tile is None:
        return H + W - 1
    th, tw = tile
    # dependency-preserving tiles: the global diagonal structure is unchanged -> still H + W - 1 stages
    # if tiles on a tile-diagonal overlap in time; scheduled tile-by-tile-diagonal it is:
    nr, nc = -(-H // th), -(-W // tw)
    return (nr + nc - 1) * (th + tw - 1)
