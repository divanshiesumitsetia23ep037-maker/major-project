"""Multi-direction 2D recurrent layer.

Directions (origin corner of the scan):
    0 top-left (TL)  1 top-right (TR)  2 bottom-left (BL)  3 bottom-right (BR)
Each direction is implemented by flipping the input so that the scan always runs from (0,0) and
flipping the output back, so every direction's output is aligned with the original pixels before fusion.
All directions are batched along a leading D axis and processed by one traversal.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..quant.quantizers import QuantSpec, WeightQuantizer
from ..traversal.engines import raster_scan, tiled_wavefront_scan, wavefront_scan
from .cells import MDCell

DIR_FLIPS = {0: (), 1: (3,), 2: (2,), 3: (2, 3)}   # dims of [B, C, H, W]
DIR_SETS = {1: [0], 2: [0, 3], 4: [0, 1, 2, 3]}


class MDRNNLayer(nn.Module):
    def __init__(self, in_ch: int, hidden: int, cell: str = "gru", agg: str = "avg", n_dirs: int = 4,
                 shared: bool = False, fusion: str = "concat", wq=None, state_bits: int | None = None,
                 traversal: str = "wavefront", tile=(64, 64), independent_tiles: bool = False,
                 forget_bias: float = 1.0):
        super().__init__()
        self.dirs = DIR_SETS[n_dirs]
        self.D = len(self.dirs)
        self.hidden = hidden
        self.fusion = fusion
        self.traversal = traversal
        self.tile = tuple(tile)
        self.independent_tiles = independent_tiles
        Dw = 1 if shared else self.D
        wq = QuantSpec.from_any(wq)
        self.cell = MDCell(cell, hidden, Dw, agg=agg, wq=wq, state_bits=state_bits, forget_bias=forget_bias)
        G = self.cell.n_proj * hidden
        bound = math.sqrt(6.0 / (in_ch + G // self.cell.n_proj))
        self.W_in = nn.Parameter(torch.empty(Dw, in_ch, G).uniform_(-bound, bound))
        self.b_in = nn.Parameter(torch.zeros(Dw, G))
        self.cell.bias_init(self.b_in)
        self.qW = WeightQuantizer(wq, tuple(self.W_in.shape))
        if fusion == "learned":
            self.dir_logits = nn.Parameter(torch.zeros(self.D))
        self.last_steps = None

    @property
    def out_channels(self):
        return self.hidden * (self.D if self.fusion == "concat" else 1)

    def _orient(self, x):
        # x [B, C, H, W] -> [D, B, C, H, W]
        return torch.stack([torch.flip(x, DIR_FLIPS[d]) if DIR_FLIPS[d] else x for d in self.dirs], 0)

    def _deorient(self, y):
        # y [D, B, Hd, H, W] -> list of D tensors aligned to the original image
        return [torch.flip(y[n], DIR_FLIPS[d]) if DIR_FLIPS[d] else y[n] for n, d in enumerate(self.dirs)]

    def _project(self, xo, W, b):
        # xo [D, B, C, H, W] -> [D, B, H, W, G]
        D, B, C, H, Wd = xo.shape
        xf = xo.permute(0, 1, 3, 4, 2).reshape(D, B * H * Wd, C)
        if W.shape[0] == 1 and D != 1:
            p = (xf.reshape(1, D * B * H * Wd, C) @ W).reshape(D, B * H * Wd, -1) + b.view(1, 1, -1)
        else:
            p = torch.bmm(xf, W) + b.unsqueeze(1)
        return p.view(D, B, H, Wd, -1)

    def forward(self, x):
        B, C, H, W = x.shape
        Wq = self.qW(self.W_in)
        step = self.cell.make_step()
        xo = self._orient(x)
        ns, Hd = self.cell.n_states, self.hidden
        if self.traversal == "tiled":
            def proj(rs, cs):
                return self._project(xo[:, :, :, rs, cs], Wq, self.b_in)
            states = tiled_wavefront_scan(step, proj, H, W, ns, Hd, tile=self.tile,
                                          independent=self.independent_tiles)
        else:
            xp = self._project(xo, Wq, self.b_in)
            if self.traversal == "raster":
                states = raster_scan(step, xp, ns, Hd)
            elif self.traversal == "wavefront":
                states = wavefront_scan(step, xp, ns, Hd)
            else:
                raise ValueError(self.traversal)
        h = states[0].permute(0, 1, 4, 2, 3)  # [D, B, Hd, H, W]
        outs = self._deorient(h)
        if self.fusion == "concat":
            return torch.cat(outs, 1)
        if self.fusion == "sum":
            return torch.stack(outs, 0).sum(0)
        if self.fusion == "mean":
            return torch.stack(outs, 0).mean(0)
        if self.fusion == "learned":
            w = torch.softmax(self.dir_logits, 0)
            return (torch.stack(outs, 0) * w.view(-1, 1, 1, 1, 1)).sum(0)
        raise ValueError(self.fusion)

    def quantizers(self):
        out = [("W_in", self.W_in, self.qW), ("U", self.cell.U, self.cell.qU)]
        if hasattr(self.cell, "Uh"):
            out.append(("Uh", self.cell.Uh, self.cell.qUh))
        return out
