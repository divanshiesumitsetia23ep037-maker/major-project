"""Task networks built from MDRNN layers, plus CNN reference models.

MNISTNet  : [optional CNN frontend] -> MD-RNN layer(s) -> head
              head 'flatten' = base-paper FC over all pixels' outputs (4*NH*H*W*10 weights)
              head 'pool'    = global avg+max pooling -> FC (hardware friendly, far fewer weights)
SegNet    : [optional full-resolution CNN frontend] -> MD-RNN layer(s) (optionally at stride 2)
              -> 1x1 conv on [MD features (upsampled), frontend features] -> 1 text logit per pixel
SmallCNN / UNetSmall: non-recurrent reference models (comparison only).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..quant.quantizers import QuantSpec, WeightQuantizer
from .mdrnn_layer import MDRNNLayer


class QConv2d(nn.Conv2d):
    def __init__(self, *a, wq=None, **k):
        super().__init__(*a, **k)
        self.wspec = QuantSpec.from_any(wq)
        o = self.weight.shape[0]
        self.q = WeightQuantizer(self.wspec, (1, self.weight[0].numel(), o))

    def qweight(self):
        if self.wspec.mode == "fp":
            return self.weight
        o = self.weight.shape[0]
        w = self.weight.reshape(o, -1).t().unsqueeze(0)
        return self.q(w).squeeze(0).t().reshape_as(self.weight)

    def forward(self, x):
        return self._conv_forward(x, self.qweight(), self.bias)


class QLinear(nn.Linear):
    def __init__(self, i, o, bias=True, wq=None):
        super().__init__(i, o, bias=bias)
        self.wspec = QuantSpec.from_any(wq)
        self.q = WeightQuantizer(self.wspec, (1, i, o))

    def qweight(self):
        if self.wspec.mode == "fp":
            return self.weight
        return self.q(self.weight.t().unsqueeze(0)).squeeze(0).t()

    def forward(self, x):
        return F.linear(x, self.qweight(), self.bias)


def conv_bn_act(i, o, k=3, s=1, wq=None, depthwise=False):
    if depthwise and i == o:
        return nn.Sequential(
            QConv2d(i, i, k, s, k // 2, groups=i, bias=False, wq=wq), nn.BatchNorm2d(i), nn.ReLU(inplace=True),
            QConv2d(i, o, 1, bias=False, wq=wq), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
    return nn.Sequential(QConv2d(i, o, k, s, k // 2, bias=False, wq=wq), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class ResBlock(nn.Module):
    def __init__(self, c, wq=None, depthwise=False):
        super().__init__()
        self.a = conv_bn_act(c, c, wq=wq, depthwise=depthwise)
        self.b = nn.Sequential(QConv2d(c, c, 3, 1, 1, bias=False, wq=wq), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)))


class Frontend(nn.Module):
    """Lightweight CNN feature extractor. `pool` = number of 2x max-pool stages after the convs."""

    def __init__(self, in_ch, ch=32, n_res=1, pool=0, wq=None, depthwise=False):
        super().__init__()
        layers = [conv_bn_act(in_ch, ch, wq=wq)]
        layers += [ResBlock(ch, wq=wq, depthwise=depthwise) for _ in range(n_res)]
        for _ in range(pool):
            layers += [nn.MaxPool2d(2), conv_bn_act(ch, ch, wq=wq, depthwise=depthwise)]
        self.net = nn.Sequential(*layers)
        self.out_channels = ch

    def forward(self, x):
        return self.net(x)


def _md_stack(in_ch, md: dict, wq, n_layers=1):
    layers = nn.ModuleList()
    c = in_ch
    for _ in range(n_layers):
        L = MDRNNLayer(c, md.get("hidden", 32), cell=md.get("cell", "gru"), agg=md.get("agg", "avg"),
                       n_dirs=md.get("dirs", 4), shared=md.get("shared", False), fusion=md.get("fusion", "concat"),
                       wq=wq, state_bits=md.get("state_bits"), traversal=md.get("traversal", "wavefront"),
                       tile=md.get("tile", (64, 64)), independent_tiles=md.get("independent_tiles", False),
                       forget_bias=md.get("forget_bias", 1.0))
        layers.append(L)
        c = L.out_channels
    return layers, c


class MNISTNet(nn.Module):
    def __init__(self, md: dict, frontend: dict | None = None, head: str = "pool", dropout: float = 0.3,
                 wq=None, wq_head=None, input_bits: int | None = None, n_layers: int = 1, residual: bool = False):
        super().__init__()
        wq_head = wq if wq_head is None else wq_head
        self.input_bits = input_bits
        self.front = Frontend(1, **frontend, wq=wq) if frontend else None
        c = self.front.out_channels if self.front else 1
        self.md, c = _md_stack(c, md, wq, n_layers)
        self.residual = residual
        self.drop = nn.Dropout(dropout)
        self.head_type = head
        size = 28 // (2 ** (frontend.get("pool", 0) if frontend else 0))
        if head == "flatten":
            self.fc = QLinear(c * size * size, 10, wq=wq_head)
        else:
            self.fc = QLinear(2 * c, 10, wq=wq_head)

    def features(self, x):
        if self.input_bits == 1:
            x = (x > 0).float() * 2 - 1
        h = self.front(x) if self.front else x
        for i, L in enumerate(self.md):
            y = L(h)
            h = h + y if (self.residual and i > 0 and y.shape == h.shape) else y
        return h

    def forward(self, x):
        h = self.features(x)
        if self.head_type == "flatten":
            z = h.flatten(1)
        else:
            z = torch.cat([F.adaptive_avg_pool2d(h, 1).flatten(1), F.adaptive_max_pool2d(h, 1).flatten(1)], 1)
        return self.fc(self.drop(z))


class SegNet(nn.Module):
    def __init__(self, md: dict, in_ch: int = 3, frontend: dict | None = None, dropout: float = 0.1,
                 wq=None, wq_head=None, n_layers: int = 1, md_stride: int = 1, skip: bool = True):
        super().__init__()
        wq_head = wq if wq_head is None else wq_head
        frontend = dict(frontend or {})
        hid = frontend.pop("head_hidden", 0)
        self.front = Frontend(in_ch, **frontend, wq=wq) if frontend else None
        c0 = self.front.out_channels if self.front else in_ch
        self.md_stride = md_stride
        self.down = QConv2d(c0, c0, 3, 2, 1, wq=wq) if md_stride == 2 else None
        self.md, c = _md_stack(c0, md, wq, n_layers)
        self.skip = skip and self.front is not None
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        head_in = c + (c0 if self.skip else 0)
        if hid:
            self.head = nn.Sequential(QConv2d(head_in, hid, 3, 1, 1, wq=wq_head), nn.ReLU(inplace=True),
                                      QConv2d(hid, 1, 1, wq=wq_head))
        else:
            self.head = QConv2d(head_in, 1, 1, wq=wq_head)

    def forward(self, x):
        H, W = x.shape[-2:]
        f = self.front(x) if self.front else x
        h = self.down(f) if self.down is not None else f
        for L in self.md:
            h = L(h)
        if self.md_stride == 2:
            h = F.interpolate(h, size=(H, W), mode="bilinear", align_corners=False)
        h = self.drop(h)
        if self.skip:
            h = torch.cat([h, f], 1)
        return self.head(h).squeeze(1)


class SmallCNN(nn.Module):
    """MNIST CNN reference (~ 0.1-0.3M params)."""

    def __init__(self, ch=32, dropout=0.3, wq=None):
        super().__init__()
        self.net = nn.Sequential(conv_bn_act(1, ch, wq=wq), conv_bn_act(ch, ch, wq=wq), nn.MaxPool2d(2),
                                 conv_bn_act(ch, 2 * ch, wq=wq), conv_bn_act(2 * ch, 2 * ch, wq=wq), nn.MaxPool2d(2),
                                 conv_bn_act(2 * ch, 4 * ch, wq=wq), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Dropout(dropout), QLinear(4 * ch, 10, wq=wq))

    def forward(self, x):
        return self.net(x)


class UNetSmall(nn.Module):
    """Lightweight U-Net reference for DIBCO (comparison only)."""

    def __init__(self, in_ch=3, ch=24, depth=3, wq=None):
        super().__init__()
        self.enc = nn.ModuleList()
        self.dec = nn.ModuleList()
        c = in_ch
        chans = []
        for d in range(depth):
            o = ch * 2 ** d
            self.enc.append(nn.Sequential(conv_bn_act(c, o, wq=wq), conv_bn_act(o, o, wq=wq)))
            chans.append(o)
            c = o
        self.mid = nn.Sequential(conv_bn_act(c, 2 * c, wq=wq), conv_bn_act(2 * c, c, wq=wq))
        for d in reversed(range(depth)):
            o = chans[d]
            self.dec.append(nn.Sequential(conv_bn_act(c + o, o, wq=wq), conv_bn_act(o, o, wq=wq)))
            c = o
        self.out = QConv2d(c, 1, 1, wq=wq)

    def forward(self, x):
        H, W = x.shape[-2:]
        skips = []
        h = x
        for e in self.enc:
            h = e(h)
            skips.append(h)
            h = F.max_pool2d(h, 2, ceil_mode=True)
        h = self.mid(h)
        for d, s in zip(self.dec, reversed(skips)):
            h = F.interpolate(h, size=s.shape[-2:], mode="bilinear", align_corners=False)
            h = d(torch.cat([h, s], 1))
        return self.out(h).squeeze(1)


def build_model(cfg: dict) -> nn.Module:
    m = dict(cfg["model"])
    kind = m.pop("kind")
    if "wq" in m:
        m["wq"] = QuantSpec.from_any(m["wq"])
    if "wq_head" in m and m["wq_head"] is not None:
        m["wq_head"] = QuantSpec.from_any(m["wq_head"])
    return {"mnist_md": MNISTNet, "seg_md": SegNet, "mnist_cnn": SmallCNN, "unet": UNetSmall}[kind](**m)


def md_layers(model):
    return [m for m in model.modules() if isinstance(m, MDRNNLayer)]
