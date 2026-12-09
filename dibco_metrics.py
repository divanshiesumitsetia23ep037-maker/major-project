"""DIBCO document-binarization metrics.

Convention: boolean arrays with True = text (foreground), False = background.

Implements the official DIBCO measures:
  * F-measure (FM), Precision, Recall
  * pseudo F-measure (Fps), pseudo-Recall, pseudo-Precision (Ntirogiannis et al., TIP 2013)
    using the official per-image recall/precision weight maps (BinEvalWeights output)
  * PSNR (images in {0,1}, C = 1)
  * DRD (Lu, Kot & Shi, IEEE SPL 2004) with 5x5 inverse-distance weights and NUBN over 8x8 blocks
plus pixel accuracy, IoU and Dice.

Validated against the example shipped with the official DIBCO_metrics tool
(tests/test_dibco_metrics.py): FM 93.5987, Fps 97.6863, PSNR 15.8163, DRD 1.8681.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve


def _drd_weight_matrix(n: int = 5) -> np.ndarray:
    c = n // 2
    w = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == c and j == c:
                continue
            w[i, j] = 1.0 / np.sqrt((i - c) ** 2 + (j - c) ** 2)
    return w / w.sum()


_DRD_W = _drd_weight_matrix(5)


def drd(pred: np.ndarray, gt: np.ndarray, block: int = 8) -> float:
    """Distance Reciprocal Distortion. pred/gt bool (True=text)."""
    g = gt.astype(np.float64)
    b = pred.astype(np.float64)
    H, W = g.shape
    # For every pixel k: sum_{window} W(i,j) * |G(i,j) - B(k)|.
    # Since B(k) is a constant for the window, sum W*|G - b_k| = b_k ? sum W*(1-G) : sum W*G.
    gp = np.pad(g, 2, mode="constant", constant_values=0.0)  # pad handled via mask below
    ones = np.pad(np.ones_like(g), 2, mode="constant", constant_values=0.0)
    sum_wg = convolve(gp, _DRD_W[::-1, ::-1], mode="constant")[2:-2, 2:-2]
    sum_w = convolve(ones, _DRD_W[::-1, ::-1], mode="constant")[2:-2, 2:-2]
    drd_k = np.where(b > 0.5, sum_w - sum_wg, sum_wg)
    flipped = b != g
    total = float(drd_k[flipped].sum())
    # NUBN: number of non-uniform 8x8 blocks of the ground truth (partial blocks ignored).
    hb, wb = H // block, W // block
    blocks = g[: hb * block, : wb * block].reshape(hb, block, wb, block).sum(axis=(1, 3))
    nubn = int(((blocks > 0) & (blocks < block * block)).sum())
    return total / max(nubn, 1)


def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float((pred.astype(np.float64) != gt.astype(np.float64)).mean())
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def confusion(pred: np.ndarray, gt: np.ndarray):
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(pred.size - tp - fp - fn)
    return tp, fp, fn, tn


def pseudo_fmeasure(pred: np.ndarray, gt: np.ndarray, r_weights: np.ndarray, p_weights: np.ndarray):
    """Pseudo-recall/precision with the official weight maps (Ntirogiannis et al. 2013).

    Rps = sum(B*G*Rw) / sum(G*Rw)
    Pps = sum(B*G) / sum(B*(1+Pw))    (Pw is 0 on text pixels, >0 on background near text)
    Weight maps are the official .dat files reshaped in row-major (C) order. Both formulas
    reproduce the official tool's example output to 4 decimals.
    """
    b = pred.astype(np.float64)
    g = gt.astype(np.float64)
    rw = r_weights.astype(np.float64)
    pw = p_weights.astype(np.float64)
    rps = (b * g * rw).sum() / max((g * rw).sum(), 1e-12)
    pps = (b * g).sum() / max((b * (1.0 + pw)).sum(), 1e-12)
    fps = 2 * rps * pps / max(rps + pps, 1e-12)
    return 100 * fps, 100 * rps, 100 * pps


def dibco_metrics(pred: np.ndarray, gt: np.ndarray, r_weights=None, p_weights=None) -> dict:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp, fp, fn, tn = confusion(pred, gt)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f = 2 * p * r / max(p + r, 1e-12)
    out = dict(
        fmeasure=100 * f,
        precision=100 * p,
        recall=100 * r,
        psnr=psnr(pred, gt),
        drd=drd(pred, gt),
        accuracy=100 * (tp + tn) / pred.size,
        iou=100 * tp / max(tp + fp + fn, 1),
        dice=100 * 2 * tp / max(2 * tp + fp + fn, 1),
        tp=tp, fp=fp, fn=fn, tn=tn,
    )
    if r_weights is not None and p_weights is not None:
        fps, rps, pps = pseudo_fmeasure(pred, gt, r_weights, p_weights)
        out.update(pfmeasure=fps, precall=rps, pprecision=pps)
    return out


def aggregate(per_doc: list[dict]) -> dict:
    """Official DIBCO aggregation: arithmetic mean of each per-image score."""
    keys = [k for k in per_doc[0] if k not in ("tp", "fp", "fn", "tn", "doc_id")]
    agg = {k: float(np.mean([d[k] for d in per_doc if k in d])) for k in keys}
    # Also report the pooled (micro) pixel F-measure, clearly labelled.
    tp = sum(d["tp"] for d in per_doc)
    fp = sum(d["fp"] for d in per_doc)
    fn = sum(d["fn"] for d in per_doc)
    agg["micro_fmeasure"] = 100 * 2 * tp / max(2 * tp + fp + fn, 1)
    return agg
