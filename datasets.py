"""Datasets: MNIST (classification) and DIBCO (pixel-wise binarization).

Everything is held as tensors on the training device; augmentation is applied batch-wise on the
device to avoid data-loader bottlenecks with small recurrent models.

Leakage rules enforced here:
  * MNIST validation indices are a fixed 5% subset of the official training set; the official test
    set is only touched by `split="test"`.
  * DIBCO splits are document level (data/splits/dibco_split.json). Patches are cropped on the fly
    from training documents only. DIBCO 2017 documents are split="test".
  * Normalisation constants are fixed (x/255 -> [-1,1]), never fitted on data.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def find_data_root(hint: str | None = None) -> Path:
    cands = [hint, os.environ.get("MDRNN_DATA"), "data/processed",
             str(Path(__file__).resolve().parents[2] / "data" / "processed"), "/kaggle/input"]
    for c in cands:
        if not c:
            continue
        hits = glob.glob(os.path.join(c, "**", "mnist.npz"), recursive=True)
        if hits:
            return Path(hits[0]).parent
    raise FileNotFoundError("processed data (mnist.npz) not found; run scripts/prepare_data.py")


def find_splits(root: Path) -> Path:
    for c in [root / "splits", root.parent / "splits", Path("data/splits")]:
        if (c / "dibco_split.json").exists():
            return c
    hits = glob.glob(str(root.parent) + "/**/dibco_split.json", recursive=True)
    if hits:
        return Path(hits[0]).parent
    raise FileNotFoundError("splits not found")


# ----------------------------------------------------------------------------------------------
# MNIST
# ----------------------------------------------------------------------------------------------
class MNISTData:
    def __init__(self, root: Path, device, split: str):
        d = np.load(root / "mnist.npz")
        val_idx = np.load(find_splits(root) / "mnist_val_indices.npy")
        if split == "test":
            x, y = d["x_test"], d["y_test"]
        else:
            x, y = d["x_train"], d["y_train"]
            mask = np.zeros(len(x), bool)
            mask[val_idx] = True
            if split == "val":
                x, y = x[mask], y[mask]
            elif split == "train":
                x, y = x[~mask], y[~mask]
            elif split == "trainval":
                pass
            else:
                raise ValueError(split)
        self.x = torch.from_numpy(x).to(device).float().div_(255).mul_(2).sub_(1).unsqueeze(1)
        self.y = torch.from_numpy(y).to(device)

    def __len__(self):
        return len(self.y)

    def batches(self, bs, shuffle=False, aug=None, gen=None):
        n = len(self)
        idx = torch.randperm(n, device=self.x.device, generator=gen) if shuffle else torch.arange(n, device=self.x.device)
        for i in range(0, n, bs):
            j = idx[i:i + bs]
            x = self.x[j]
            if aug:
                x = mnist_augment(x, **aug, gen=gen)
            yield x, self.y[j]


def mnist_augment(x, rot=10.0, shift=0.1, scale=0.1, shear=0.0, gen=None, p=1.0):
    B = x.shape[0]
    dev = x.device

    def U(lo, hi):
        return torch.rand(B, device=dev, generator=gen) * (hi - lo) + lo

    a = U(-rot, rot) * math.pi / 180
    s = U(1 - scale, 1 + scale)
    sh = U(-shear, shear) * math.pi / 180
    tx, ty = U(-shift, shift), U(-shift, shift)
    cos, sin = torch.cos(a), torch.sin(a)
    theta = torch.stack([torch.stack([cos / s, (-sin + torch.tan(sh)) / s, tx], 1),
                         torch.stack([sin / s, cos / s, ty], 1)], 1)
    if p < 1.0:
        keep = torch.rand(B, device=dev, generator=gen) > p
        eye = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]], device=dev).expand(B, 2, 3)
        theta = torch.where(keep.view(B, 1, 1), eye, theta)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    # background is -1 after normalisation
    return F.grid_sample(x + 1, grid, align_corners=False, padding_mode="zeros") - 1


# ----------------------------------------------------------------------------------------------
# DIBCO
# ----------------------------------------------------------------------------------------------
class DIBCOData:
    def __init__(self, root: Path, split: str, device, gray: bool = False, keep_on_cpu: bool = False):
        self.root = root / "dibco" if (root / "dibco").exists() else root
        ids = json.load(open(find_splits(root) / "dibco_split.json"))[split]
        self.ids = ids
        self.gray = gray
        self.device = device
        self.imgs, self.gts = [], []
        dev = "cpu" if keep_on_cpu else device
        for doc in ids:
            im = Image.open(self.root / f"{doc}_img.png").convert("L" if gray else "RGB")
            a = np.array(im)
            if a.ndim == 2:
                a = a[..., None]
            g = np.array(Image.open(self.root / f"{doc}_gt.png")) > 127
            self.imgs.append(torch.from_numpy(a).permute(2, 0, 1).contiguous().to(dev))  # uint8 [C,H,W]
            self.gts.append(torch.from_numpy(g).to(dev))
        self.areas = np.array([g.numel() for g in self.gts], dtype=np.float64)

    @property
    def in_ch(self):
        return 1 if self.gray else 3

    def weights(self, i):
        p = self.root / f"weights_{self.ids[i]}.npz"
        if not p.exists():
            return None, None
        w = np.load(p)
        return w["recall"], w["precision"]

    @staticmethod
    def norm(x_uint8):
        return x_uint8.float().div(255).mul(2).sub(1)

    def sample(self, bs, P, rng: np.random.Generator, aug: dict | None = None):
        """Random training patches. Returns x [B,C,P,P] in [-1,1], y [B,P,P] float {0,1}."""
        aug = aug or {}
        sc = 1.0
        if aug.get("scale"):
            sc = float(np.exp(rng.uniform(-aug["scale"], aug["scale"])))
        S = max(8, int(round(P * sc)))
        prob = self.areas / self.areas.sum()
        docs = rng.choice(len(self.imgs), size=bs, p=prob)
        xs, ys = [], []
        for d in docs:
            im, gt = self.imgs[d], self.gts[d]
            H, W = gt.shape
            s = min(S, H, W)
            i = rng.integers(0, H - s + 1)
            j = rng.integers(0, W - s + 1)
            x = im[:, i:i + s, j:j + s]
            y = gt[i:i + s, j:j + s]
            if s != S:
                x = F.pad(x[None].float(), (0, S - s, 0, S - s), mode="replicate")[0].to(torch.uint8)
                y = F.pad(y[None, None].float(), (0, S - s, 0, S - s))[0, 0] > 0.5
            xs.append(x)
            ys.append(y)
        x = self.norm(torch.stack(xs).to(self.device))
        y = torch.stack(ys).to(self.device).float()
        if S != P:
            x = F.interpolate(x, size=(P, P), mode="bilinear", align_corners=False)
            y = (F.interpolate(y[:, None], size=(P, P), mode="bilinear", align_corners=False)[:, 0] > 0.5).float()
        if aug:
            x, y = dibco_augment(x, y, rng, **{k: v for k, v in aug.items() if k != "scale"})
        return x, y


def dibco_augment(x, y, rng, flip=True, rot90=True, color=0.2, gray_p=0.0, noise=0.03, invert_p=0.0, blur_p=0.0):
    B = x.shape[0]
    dev = x.device
    if flip:
        m = torch.from_numpy(rng.random(B) < 0.5).to(dev)
        x = torch.where(m.view(B, 1, 1, 1), x.flip(3), x)
        y = torch.where(m.view(B, 1, 1), y.flip(2), y)
        m = torch.from_numpy(rng.random(B) < 0.5).to(dev)
        x = torch.where(m.view(B, 1, 1, 1), x.flip(2), x)
        y = torch.where(m.view(B, 1, 1), y.flip(1), y)
    if rot90 and x.shape[-1] == x.shape[-2]:
        m = torch.from_numpy(rng.random(B) < 0.5).to(dev)
        x = torch.where(m.view(B, 1, 1, 1), x.transpose(2, 3), x)
        y = torch.where(m.view(B, 1, 1), y.transpose(1, 2), y)
    if color:
        # contrast, brightness, per-channel gain, gamma (on [0,1] scale)
        z = (x + 1) / 2
        c = torch.from_numpy(rng.uniform(1 - color, 1 + color, (B, 1, 1, 1))).float().to(dev)
        b = torch.from_numpy(rng.uniform(-color / 2, color / 2, (B, 1, 1, 1))).float().to(dev)
        g = torch.from_numpy(rng.uniform(1 - color / 2, 1 + color / 2, (B, x.shape[1], 1, 1))).float().to(dev)
        gm = torch.from_numpy(np.exp(rng.uniform(-color, color, (B, 1, 1, 1)))).float().to(dev)
        mean = z.mean(dim=(1, 2, 3), keepdim=True)
        z = ((z - mean) * c + mean + b) * g
        z = z.clamp(1e-4, 1) ** gm
        x = z * 2 - 1
    if gray_p and x.shape[1] == 3:
        m = torch.from_numpy(rng.random(B) < gray_p).to(dev)
        gx = x.mean(1, keepdim=True).expand_as(x)
        x = torch.where(m.view(B, 1, 1, 1), gx, x)
    if blur_p:
        m = torch.from_numpy(rng.random(B) < blur_p).to(dev)
        k = torch.tensor([1.0, 2.0, 1.0], device=dev)
        k = (k[:, None] * k[None, :]) / 16
        C = x.shape[1]
        xb = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k.expand(C, 1, 3, 3), groups=C)
        x = torch.where(m.view(B, 1, 1, 1), xb, x)
    if noise:
        sig = torch.from_numpy(rng.uniform(0, noise, (B, 1, 1, 1))).float().to(dev)
        x = x + torch.randn_like(x) * sig
    return x.clamp(-1.5, 1.5), y


@torch.no_grad()
def predict_document(model, img_uint8: torch.Tensor, P: int = 64, stride: int | None = None, bs: int = 64,
                     device=None, amp: bool = True, full: bool = False):
    """Sliding-window probability map for one document. img [C,H,W] uint8 -> prob [H,W] float (cpu).

    full=True runs the model on the whole document at once (dependency-preserving scan over the
    entire image, i.e. no patch boundaries)."""
    device = device or next(model.parameters()).device
    C, H, W = img_uint8.shape
    x = DIBCOData.norm(img_uint8.to(device))[None]
    if full:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out = torch.sigmoid(model(x).float())[0]
        return out.cpu()
    stride = stride or P // 2
    Hp = max(P, math.ceil((H - P) / stride) * stride + P)
    Wp = max(P, math.ceil((W - P) / stride) * stride + P)
    xp = F.pad(x, (0, Wp - W, 0, Hp - H), mode="replicate")
    acc = torch.zeros(Hp, Wp, device=device)
    cnt = torch.zeros(Hp, Wp, device=device)
    # cosine window to down-weight patch borders (where the recurrence has least context)
    wv = torch.hann_window(P + 2, periodic=False, device=device)[1:-1]
    win = (wv[:, None] * wv[None, :]).clamp_min(1e-3) if stride < P else torch.ones(P, P, device=device)
    coords = [(i, j) for i in range(0, Hp - P + 1, stride) for j in range(0, Wp - P + 1, stride)]
    for k in range(0, len(coords), bs):
        cc = coords[k:k + bs]
        batch = torch.stack([xp[0, :, i:i + P, j:j + P] for i, j in cc])
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            pr = torch.sigmoid(model(batch).float())
        for (i, j), p in zip(cc, pr):
            acc[i:i + P, j:j + P] += p * win
            cnt[i:i + P, j:j + P] += win
    return (acc / cnt.clamp_min(1e-6))[:H, :W].cpu()
