"""Weight and activation quantizers with straight-through estimators (STE).

Weight modes (all symmetric around zero):
  fp        full precision (identity)
  int<k>    symmetric uniform integer, levels {-(2^(k-1)-1) .. 2^(k-1)-1} * s  (e.g. int8, int4, int2=ternary-like)
            The symmetric range deliberately drops the extra negative level of two's complement
            (the asymmetry problem the presentation identifies for 2-bit weights).
            Step size s is learnable (LSQ, Esser et al. 2020) and initialised from the weights.
  binary    sign(w) * alpha,  alpha = mean|w| (per output channel or per tensor)
  ternary   {-1, 0, +1} * alpha with threshold Delta = t * mean|w|
            t fixed (default 0.7, Li & Liu "Ternary Weight Networks") or learnable;
            alpha = mean of |w| over non-zero codes (TWN closed form) or learnable.

Weights in this code base are stored as [..., in_features, out_features] (used as x @ W), so the
output channel is the last axis; "per-channel" statistics reduce over axis -2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn


def ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def ste_sign(x: torch.Tensor) -> torch.Tensor:
    s = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    return x + (s - x).detach()


@dataclass
class QuantSpec:
    mode: str = "fp"              # fp | int8 | int4 | ... | binary | ternary
    per_channel: bool = True
    ternary_t: float = 0.7        # Delta = t * mean|w|
    learn_threshold: bool = False
    learn_scale: bool = False     # ternary/binary: learnable alpha (init from closed form)
    use_scale: bool = True        # ternary/binary: False -> pure {-1,0,1} (no alpha)

    @property
    def bits(self) -> float:
        if self.mode == "fp":
            return 32.0
        if self.mode == "binary":
            return 1.0
        if self.mode == "ternary":
            return math.log2(3)
        if self.mode.startswith("int"):
            return float(int(self.mode[3:]))
        raise ValueError(self.mode)

    @staticmethod
    def from_any(x) -> "QuantSpec":
        if x is None:
            return QuantSpec()
        if isinstance(x, QuantSpec):
            return x
        if isinstance(x, str):
            return QuantSpec(mode=x)
        return QuantSpec(**x)


class WeightQuantizer(nn.Module):
    """Quantizes a weight tensor shaped [..., in, out]. Leading dims (e.g. scan directions) are
    treated as independent tensors, so each direction gets its own scale/threshold."""

    def __init__(self, spec: QuantSpec, weight_shape: tuple[int, ...]):
        super().__init__()
        self.spec = QuantSpec.from_any(spec)
        self.weight_shape = tuple(weight_shape)
        m = self.spec.mode
        stat_shape = list(weight_shape)
        stat_shape[-2] = 1
        if not self.spec.per_channel:
            stat_shape[-1] = 1
        self.stat_shape = tuple(stat_shape)
        # persisted in state_dict so a reloaded checkpoint keeps its learned scales/thresholds
        self.register_buffer("init_flag", torch.zeros(1))
        if m.startswith("int"):
            self.qmax = 2 ** (int(m[3:]) - 1) - 1
            self.step = nn.Parameter(torch.ones(self.stat_shape))
        if m == "ternary" and self.spec.learn_threshold:
            # t = sigmoid(raw) * 1.5 keeps 0 < t < 1.5
            t0 = min(max(self.spec.ternary_t / 1.5, 1e-3), 1 - 1e-3)
            self.raw_t = nn.Parameter(torch.full(self.stat_shape, math.log(t0 / (1 - t0))))
        if m in ("ternary", "binary") and self.spec.learn_scale:
            self.alpha = nn.Parameter(torch.ones(self.stat_shape))

    def _reduce_dims(self):
        return (-2,) if self.spec.per_channel else (-2, -1)

    @torch.no_grad()
    def _lazy_init(self, w: torch.Tensor):
        m = self.spec.mode
        dims = self._reduce_dims()
        if m.startswith("int"):
            # LSQ init: 2*mean|w|/sqrt(qmax), but never smaller than max|w|/qmax for k>=4 (low clipping)
            s_lsq = 2 * w.abs().mean(dim=dims, keepdim=True) / math.sqrt(self.qmax)
            s_max = w.abs().amax(dim=dims, keepdim=True) / self.qmax
            s = s_max if self.qmax >= 7 else s_lsq
            self.step.data.copy_(s.clamp_min(1e-8))
        if m in ("ternary", "binary") and self.spec.learn_scale:
            if m == "binary":
                a = w.abs().mean(dim=dims, keepdim=True)
            else:
                delta = self.threshold(w)
                mask = (w.abs() > delta).float()
                a = (w.abs() * mask).sum(dim=dims, keepdim=True) / mask.sum(dim=dims, keepdim=True).clamp_min(1)
            self.alpha.data.copy_(a.clamp_min(1e-8))
        self.init_flag.fill_(1.0)

    @property
    def initialized(self) -> bool:
        return bool(self.init_flag.item() > 0)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints saved before init_flag existed: they were trained, hence initialized
        if prefix + "init_flag" not in state_dict:
            state_dict[prefix + "init_flag"] = torch.ones(1)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def t_value(self):
        if self.spec.mode == "ternary" and self.spec.learn_threshold:
            return torch.sigmoid(self.raw_t) * 1.5
        return self.spec.ternary_t

    def threshold(self, w: torch.Tensor) -> torch.Tensor:
        dims = self._reduce_dims()
        return self.t_value() * w.abs().mean(dim=dims, keepdim=True)

    def codes_and_scale(self, w: torch.Tensor):
        """Return (integer codes, scale) such that w_q = codes * scale. Used for export."""
        m = self.spec.mode
        dims = self._reduce_dims()
        if m == "fp":
            return w, torch.ones(())
        if m.startswith("int"):
            s = self.step.abs() + 1e-12
            q = torch.clamp(torch.round(w / s), -self.qmax, self.qmax)
            return q, s
        if m == "binary":
            q = torch.where(w >= 0, torch.ones_like(w), -torch.ones_like(w))
            if not self.spec.use_scale:
                return q, torch.ones(())
            a = self.alpha.abs() if self.spec.learn_scale else w.abs().mean(dim=dims, keepdim=True)
            return q, a
        if m == "ternary":
            delta = self.threshold(w)
            q = (w > delta).float() - (w < -delta).float()
            if not self.spec.use_scale:
                return q, torch.ones(())
            if self.spec.learn_scale:
                a = self.alpha.abs()
            else:
                mask = q.abs()
                a = (w.abs() * mask).sum(dim=dims, keepdim=True) / mask.sum(dim=dims, keepdim=True).clamp_min(1)
            return q, a
        raise ValueError(m)

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        m = self.spec.mode
        if m == "fp":
            return w
        if not self.initialized:
            self._lazy_init(w)
        dims = self._reduce_dims()
        if m.startswith("int"):
            # LSQ with gradient scaling g = 1/sqrt(N * qmax)
            n = w.numel() / max(1, self.step.numel())
            g = 1.0 / math.sqrt(n * self.qmax)
            s = self.step.abs() + 1e-12
            s = s * g + (s - s * g).detach()  # grad scale trick
            v = torch.clamp(w / s, -self.qmax, self.qmax)
            return ste_round(v) * s
        if m == "binary":
            # STE with gradient cancelled outside |w| <= 1 (hardtanh STE)
            wc = torch.clamp(w, -1.0, 1.0)
            q = ste_sign(wc)
            if not self.spec.use_scale:
                return q
            a = self.alpha.abs() if self.spec.learn_scale else w.abs().mean(dim=dims, keepdim=True).detach()
            return q * a
        if m == "ternary":
            delta = self.threshold(w)
            if not self.spec.learn_threshold:
                delta = delta.detach()
            hard = (w > delta).float() - (w < -delta).float()
            if self.spec.learn_threshold:
                # Soft surrogate for d(q)/d(delta): q ~ tanh((|w|-delta)/tau) * sign(w) near the boundary
                tau = 0.1 * w.abs().mean(dim=dims, keepdim=True).detach() + 1e-8
                soft = torch.sign(w) * torch.sigmoid((w.abs() - delta) / tau)
                q = soft + (hard - soft).detach()
                # pass identity gradient to w as well (STE)
                q = q + (w - w.detach())
            else:
                q = w + (hard - w).detach()
            if not self.spec.use_scale:
                return q
            if self.spec.learn_scale:
                a = self.alpha.abs()
            else:
                mask = hard.abs()
                a = ((w.abs() * mask).sum(dim=dims, keepdim=True) / mask.sum(dim=dims, keepdim=True).clamp_min(1)).detach()
            return q * a
        raise ValueError(m)

    @torch.no_grad()
    def stats(self, w: torch.Tensor) -> dict:
        if self.spec.mode == "fp":
            return dict(mode="fp", numel=w.numel())
        q, _ = self.codes_and_scale(w)
        out = dict(mode=self.spec.mode, numel=w.numel(), zero=float((q == 0).float().mean()))
        if self.spec.mode in ("ternary", "binary"):
            out.update(pos=float((q > 0).float().mean()), neg=float((q < 0).float().mean()))
        if self.spec.mode == "ternary":
            t = self.t_value()
            out["t"] = float(t.mean()) if torch.is_tensor(t) else float(t)
        return out


class ActQuant(nn.Module):
    """Fixed-point fake quantization of bounded activations (base paper Eq. 3a-3c).

    signed=True  (tanh range [-1,1)):  f = k-1, range [-1, 1-2^-f]
    signed=False (sigmoid range [0,1)): f = k,   range [0, 1-2^-f]
    """

    def __init__(self, bits: int | None, signed: bool = True):
        super().__init__()
        self.bits = bits
        self.signed = signed

    def forward(self, x):
        if not self.bits or self.bits >= 32:
            return x
        k = self.bits
        if self.bits == 1:
            return ste_sign(x) if self.signed else x + ((x > 0.5).float() - x).detach()
        f = k - 1 if self.signed else k
        lo = -1.0 if self.signed else 0.0
        hi = 1.0 - 2.0 ** (-f)
        xs = torch.clamp(x, lo, hi) * (2 ** f)
        return ste_round(xs) / (2 ** f)
