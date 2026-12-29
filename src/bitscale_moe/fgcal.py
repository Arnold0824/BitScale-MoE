"""Foreground-aware INT8 PTQ calibration (FgCal-PTQ) and layer sensitivity mixed-precision selector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class CalibrationResult:
    method: str
    clip_threshold: float
    scale: float
    fg_mse: float
    bg_mse: float
    weighted_mse: float


def build_foreground_mask(
    feat_h: int,
    feat_w: int,
    boxes_norm_xyxy: Sequence[Tuple[float, float, float, float]],
    sigma_scale: float = 0.75,
) -> np.ndarray:
    """Create a soft Gaussian foreground mask [feat_h, feat_w] in [0, 1] from normalized GT boxes."""
    mask = np.zeros((feat_h, feat_w), dtype=np.float32)
    if not boxes_norm_xyxy:
        return mask
    yy, xx = np.mgrid[0:feat_h, 0:feat_w].astype(np.float32)
    for x1, y1, x2, y2 in boxes_norm_xyxy:
        cx = 0.5 * (x1 + x2) * feat_w
        cy = 0.5 * (y1 + y2) * feat_h
        bw = max(1.0, (x2 - x1) * feat_w)
        bh = max(1.0, (y2 - y1) * feat_h)
        sx = max(0.8, 0.5 * bw * sigma_scale)
        sy = max(0.8, 0.5 * bh * sigma_scale)
        g = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)).astype(np.float32)
        mask = np.maximum(mask, g)
    return mask


def build_saliency_foreground_mask(
    canvas_bgr: np.ndarray,
    feat_h: int,
    feat_w: int,
    valid_rect_xyxy: Optional[Tuple[int, int, int, int]] = None,
    gamma: float = 1.0,
) -> np.ndarray:
    """Label-free tiny-structure saliency mask in [0, 1] via Sobel gradient + DoG contrast.

    Requires zero GT annotations and works uniformly on RGB and thermal IR imagery.
    Letterbox padding outside `valid_rect_xyxy` is strictly zeroed out before normalization.
    """
    import cv2

    if canvas_bgr.ndim == 3:
        gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    else:
        gray = canvas_bgr.astype(np.float32)
        if gray.max() > 1.5:
            gray = gray / 255.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    g_fine = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
    g_coarse = cv2.GaussianBlur(gray, (0, 0), sigmaX=4.0)
    dog = np.abs(g_fine - g_coarse)

    sal = 0.5 * grad + 0.5 * dog
    h, w = sal.shape[:2]
    if valid_rect_xyxy is not None:
        vx1, vy1, vx2, vy2 = valid_rect_xyxy
        vx1, vy1 = max(0, min(w, int(vx1))), max(0, min(h, int(vy1)))
        vx2, vy2 = max(vx1 + 1, min(w, int(vx2))), max(vy1 + 1, min(h, int(vy2)))
        valid_mask = np.zeros((h, w), dtype=np.float32)
        # Slightly erode interior edges by 2px so letterbox seam step does not dominate saliency
        ex1, ey1 = min(vx2 - 1, vx1 + 2), min(vy2 - 1, vy1 + 2)
        ex2, ey2 = max(ex1 + 1, vx2 - 2), max(ey1 + 1, vy2 - 2)
        valid_mask[ey1:ey2, ex1:ex2] = 1.0
        sal = sal * valid_mask
        vals = sal[valid_mask > 0.5]
    else:
        vals = sal.reshape(-1)

    if vals.size == 0:
        return np.zeros((feat_h, feat_w), dtype=np.float32)
    hi = float(np.percentile(vals, 99.5))
    if hi <= 1e-6:
        return np.zeros((feat_h, feat_w), dtype=np.float32)
    sal = np.clip(sal / hi, 0.0, 1.0)
    if gamma != 1.0:
        sal = np.power(sal, gamma, dtype=np.float32)
    if sal.shape != (feat_h, feat_w):
        sal = cv2.resize(sal, (feat_w, feat_h), interpolation=cv2.INTER_AREA)
    return np.clip(sal.astype(np.float32), 0.0, 1.0)


def _fake_quant_sym_int8(x: np.ndarray, alpha: float) -> np.ndarray:
    alpha = max(float(alpha), 1e-8)
    scale = alpha / 127.0
    q = np.clip(np.round(x / scale), -127.0, 127.0)
    return q * scale


def _kl_divergence_threshold(abs_vals: np.ndarray, weights: Optional[np.ndarray], bins: int = 1024) -> float:
    vmax = float(np.max(abs_vals))
    if vmax <= 1e-8:
        return 1e-6
    hist, edges = np.histogram(abs_vals, bins=bins, range=(0.0, vmax), weights=weights)
    hist = hist.astype(np.float64)
    total = float(hist.sum())
    if total <= 0:
        return vmax
    # Search candidate cutoffs from bin 128..bins in coarse steps for speed & stability
    target_bins = 128
    best_div = float("inf")
    best_alpha = vmax
    step = max(1, (bins - target_bins) // 64)
    for t in range(target_bins, bins + 1, step):
        ref = hist[:t].copy()
        outlier = hist[t:].sum()
        ref[-1] += outlier
        ref_sum = ref.sum()
        if ref_sum <= 0:
            continue
        p = ref / ref_sum
        # Build quantized distribution strictly from unclipped hist[:t] (so clipping incurs KL penalty)
        src_t = hist[:t]
        edges_idx = np.linspace(0, t, target_bins + 1)
        q_dist = np.zeros_like(ref)
        for bi in range(target_bins):
            s = int(np.floor(edges_idx[bi]))
            e = int(np.floor(edges_idx[bi + 1]))
            if e <= s:
                e = min(t, s + 1)
            seg = src_t[s:e]
            nz_mask = seg > 0
            nz = int(np.count_nonzero(nz_mask))
            if nz > 0:
                q_dist[s:e][nz_mask] = seg.sum() / nz
        q_sum = q_dist.sum()
        if q_sum <= 0:
            continue
        q = np.maximum(q_dist / q_sum, 1e-12)
        q /= q.sum()
        valid = p > 0
        div = float(np.sum(p[valid] * np.log(p[valid] / q[valid])))
        if div < best_div:
            best_div = div
            best_alpha = float(edges[t])
    return max(best_alpha, 1e-6)


def calibrate_activation(
    activations: np.ndarray,
    method: str = "fgcal_mse",
    fg_weights: Optional[np.ndarray] = None,
    fg_importance: float = 0.80,
    percentile: float = 99.9,
    num_candidates: int = 40,
) -> CalibrationResult:
    """Solve symmetric INT8 clipping threshold alpha for an activation array.

    Supported methods:
      - 'minmax'
      - 'percentile'
      - 'kld' (global entropy calibration)
      - 'mse' (global OMSE calibration)
      - 'fgcal_mse' (foreground-background dual-distribution weighted MSE)
      - 'fgcal_kld' (foreground-weighted entropy KL calibration)
    """
    x = np.asarray(activations, dtype=np.float32).reshape(-1)
    abs_x = np.abs(x)
    vmax = float(np.max(abs_x)) if abs_x.size > 0 else 1e-6
    if vmax <= 1e-8:
        return CalibrationResult(method, 1e-6, 1e-6 / 127.0, 0.0, 0.0, 0.0)

    if fg_weights is not None:
        w = np.asarray(fg_weights, dtype=np.float32).reshape(-1)
        if w.shape != x.shape:
            raise ValueError(f"fg_weights shape {w.shape} != activations shape {x.shape}")
        w = np.clip(w, 0.0, 1.0)
    else:
        w = None

    m = method.lower()
    if m == "minmax":
        alpha = vmax
    elif m == "percentile":
        alpha = float(np.percentile(abs_x, percentile))
    elif m == "kld":
        alpha = _kl_divergence_threshold(abs_x, weights=None)
    elif m == "fgcal_kld":
        if w is None:
            raise ValueError("fgcal_kld requires fg_weights")
        # Emphasize foreground pixels without ignoring background completely
        sample_w = (1.0 - fg_importance) + fg_importance * (w * max(1.0, (1.0 - float(w.mean())) / max(float(w.mean()), 1e-4)))
        alpha = _kl_divergence_threshold(abs_x, weights=sample_w)
    elif m in ("mse", "fgcal_mse"):
        if m == "fgcal_mse" and w is None:
            raise ValueError("fgcal_mse requires fg_weights")
        fg_mask = (w > 0.1) if w is not None else np.ones_like(x, dtype=bool)
        bg_mask = ~fg_mask if w is not None else np.zeros_like(x, dtype=bool)
        candidates = np.linspace(0.20 * vmax, vmax, num_candidates)
        best_obj = float("inf")
        alpha = vmax
        for cand in candidates:
            q = _fake_quant_sym_int8(x, float(cand))
            err = (x - q) ** 2
            if m == "mse" or not np.any(fg_mask) or not np.any(bg_mask):
                obj = float(np.mean(err))
            else:
                fg_e = float(np.sum(err[fg_mask] * w[fg_mask]) / max(float(np.sum(w[fg_mask])), 1e-8))
                bg_e = float(np.mean(err[bg_mask]))
                obj = fg_importance * fg_e + (1.0 - fg_importance) * bg_e
            if obj < best_obj:
                best_obj = obj
                alpha = float(cand)
    else:
        raise ValueError(f"Unknown calibration method: {method}")

    alpha = max(alpha, 1e-6)
    q = _fake_quant_sym_int8(x, alpha)
    err = (x - q) ** 2
    if w is not None and np.any(w > 0.1) and np.any(w <= 0.1):
        fg_mse = float(np.sum(err * w) / max(float(np.sum(w)), 1e-8))
        bg_w = 1.0 - w
        bg_mse = float(np.sum(err * bg_w) / max(float(np.sum(bg_w)), 1e-8))
        weighted_mse = fg_importance * fg_mse + (1.0 - fg_importance) * bg_mse
    else:
        fg_mse = bg_mse = weighted_mse = float(np.mean(err))

    return CalibrationResult(
        method=m,
        clip_threshold=alpha,
        scale=alpha / 127.0,
        fg_mse=fg_mse,
        bg_mse=bg_mse,
        weighted_mse=weighted_mse,
    )


def select_mixed_precision_layers(
    layer_stats: Sequence[Dict[str, float | str]],
    max_latency_overhead_ms: float,
) -> List[str]:
    """Greedy sensitivity-to-latency knapsack keeping the most sensitive layers in FP16.

    Each item in `layer_stats` requires:
      - 'name': layer identifier
      - 'sensitivity': ΔAP_tiny loss when quantized to INT8 (higher = keep in FP16)
      - 'delta_latency_ms': extra latency (FP16 - INT8) if kept in FP16 (>= 0)
    """
    candidates = []
    for s in layer_stats:
        sens = float(s["sensitivity"])
        dlat = max(0.0, float(s["delta_latency_ms"]))
        if sens <= 0.0:
            continue
        ratio = sens / max(dlat, 1e-4)
        candidates.append((ratio, sens, dlat, str(s["name"])))

    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    kept: List[str] = []
    used = 0.0
    for _, _, dlat, name in candidates:
        if used + dlat <= max_latency_overhead_ms + 1e-9:
            kept.append(name)
            used += dlat
    return kept
