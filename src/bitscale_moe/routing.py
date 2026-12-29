"""Three-factor conformal-uncertainty budgeted router for BitScale-MoE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .tiling import TileSpec


@dataclass
class RouterConfig:
    alpha_density: float = 0.40
    beta_uncertainty: float = 0.35
    gamma_weak: float = 0.25
    small_area_ratio: float = 0.0025
    conf_low: float = 0.03
    conf_high: float = 0.45
    conformal_threshold: float = 0.35
    min_score_threshold: float = 0.05
    k_max: int = 4


@dataclass
class RoutingDecision:
    selected_indices: List[int]
    tile_scores: np.ndarray
    density_scores: np.ndarray
    uncertainty_scores: np.ndarray
    weak_scores: np.ndarray
    complexity_signal: float


def calibrate_conformal_threshold(
    nonconformity_scores: Sequence[float],
    alpha: float = 0.10,
) -> float:
    """Finite-sample split conformal quantile q_hat = Quantile_{(n+1)(1-alpha)/n}(s).

    For tiny-object recall protection, feed `s_i = 1 - max_score_matched_to_tiny_gt_i`
    on a held-out calibration/val split, then convert threshold back to confidence `1 - q_hat`.
    """
    arr = np.asarray(list(nonconformity_scores), dtype=np.float64)
    if arr.size == 0:
        raise ValueError("nonconformity_scores must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = arr.size
    q_level = min(1.0, max(0.0, np.ceil((n + 1) * (1.0 - alpha)) / n))
    # Sort ascending; numpy 'higher' matches finite-sample conservative order statistic
    try:
        return float(np.quantile(arr, q_level, method="higher"))
    except TypeError:  # pragma: no cover
        return float(np.quantile(arr, q_level, interpolation="higher"))


def _safe_norm(vec: np.ndarray, ref_scale: float | None = None) -> np.ndarray:
    if vec.size == 0:
        return vec
    denom = ref_scale if ref_scale is not None else float(np.max(vec))
    if denom <= 1e-8:
        return np.zeros_like(vec, dtype=np.float32)
    return np.clip(vec / denom, 0.0, 1.0).astype(np.float32)


def compute_tile_scores(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    tiles: Sequence[TileSpec],
    img_h: int,
    img_w: int,
    cfg: RouterConfig,
    weak_feature_map: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-tile (total, density, uncertainty, weak_response) vectors in [0, 1]."""
    num_tiles = len(tiles)
    d_raw = np.zeros(num_tiles, dtype=np.float32)
    u_raw = np.zeros(num_tiles, dtype=np.float32)
    w_raw = np.zeros(num_tiles, dtype=np.float32)

    img_area = float(max(img_h * img_w, 1))
    small_area_abs = cfg.small_area_ratio * img_area

    if boxes_xyxy.size > 0 and scores.size > 0:
        bw = np.maximum(0.0, boxes_xyxy[:, 2] - boxes_xyxy[:, 0])
        bh = np.maximum(0.0, boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
        areas = bw * bh
        cx = 0.5 * (boxes_xyxy[:, 0] + boxes_xyxy[:, 2])
        cy = 0.5 * (boxes_xyxy[:, 1] + boxes_xyxy[:, 3])
        is_small = areas <= small_area_abs
        is_mid = (scores >= cfg.conf_low) & (scores <= cfg.conf_high)
        is_uncertain = is_small & (scores >= cfg.conf_low) & (scores <= cfg.conformal_threshold)

        # Ambiguity peaks at 0.5 inside [0, 1] and increases near conformal boundary
        amb = 1.0 - np.abs(2.0 * np.clip(scores, 0.0, 1.0) - 1.0)

        for ti, spec in enumerate(tiles):
            in_tile = (cx >= spec.x1) & (cx < spec.x2) & (cy >= spec.y1) & (cy < spec.y2)
            # Include right/bottom image borders
            if spec.on_right_border:
                in_tile |= (cx == spec.x2) & (cy >= spec.y1) & (cy <= spec.y2)
            if spec.on_bottom_border:
                in_tile |= (cy == spec.y2) & (cx >= spec.x1) & (cx <= spec.x2)

            small_in = in_tile & is_small & (scores >= cfg.conf_low)
            d_raw[ti] = float(np.log1p(np.sum(small_in)))
            u_raw[ti] = float(np.sum(amb[in_tile & is_uncertain]))
            w_raw[ti] = float(np.sum(scores[in_tile & is_mid]))

    if weak_feature_map is not None and weak_feature_map.size > 0:
        fh, fw = weak_feature_map.shape[:2]
        fmap = weak_feature_map.astype(np.float32)
        if fmap.ndim == 3:
            fmap = np.mean(np.abs(fmap), axis=0)
        for ti, spec in enumerate(tiles):
            fx1 = max(0, min(fw - 1, int(np.floor(spec.x1 / img_w * fw))))
            fx2 = max(fx1 + 1, min(fw, int(np.ceil(spec.x2 / img_w * fw))))
            fy1 = max(0, min(fh - 1, int(np.floor(spec.y1 / img_h * fh))))
            fy2 = max(fy1 + 1, min(fh, int(np.ceil(spec.y2 / img_h * fh))))
            w_raw[ti] += float(np.mean(fmap[fy1:fy2, fx1:fx2]))

    # Use fixed log-saturation anchors so empty scenes genuinely stay near 0.0!
    d_norm = np.clip(d_raw / np.log1p(12.0), 0.0, 1.0).astype(np.float32)
    u_norm = np.clip(u_raw / 4.0, 0.0, 1.0).astype(np.float32)
    w_norm = _safe_norm(w_raw, ref_scale=max(3.0, float(np.max(w_raw))))

    wsum = max(cfg.alpha_density + cfg.beta_uncertainty + cfg.gamma_weak, 1e-8)
    total = (
        cfg.alpha_density * d_norm
        + cfg.beta_uncertainty * u_norm
        + cfg.gamma_weak * w_norm
    ) / wsum
    return total.astype(np.float32), d_norm, u_norm, w_norm


def route_tiles(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    tiles: Sequence[TileSpec],
    img_h: int,
    img_w: int,
    cfg: RouterConfig,
    k_budget: int | None = None,
    weak_feature_map: Optional[np.ndarray] = None,
    top_m_complexity: int = 2,
) -> RoutingDecision:
    """Select at most min(k_budget, cfg.k_max) tiles above cfg.min_score_threshold."""
    total, d_norm, u_norm, w_norm = compute_tile_scores(
        boxes_xyxy, scores, tiles, img_h, img_w, cfg, weak_feature_map=weak_feature_map
    )
    cap = cfg.k_max if k_budget is None else min(int(k_budget), cfg.k_max)
    cap = max(0, cap)
    order = np.argsort(-total, kind="stable")
    selected = [int(i) for i in order if total[i] >= cfg.min_score_threshold][:cap]

    m = max(1, min(top_m_complexity, len(total)))
    top_vals = total[order[:m]] if len(total) > 0 else np.zeros(1, dtype=np.float32)
    complexity = float(np.mean(top_vals))
    return RoutingDecision(
        selected_indices=selected,
        tile_scores=total,
        density_scores=d_norm,
        uncertainty_scores=u_norm,
        weak_scores=w_norm,
        complexity_signal=complexity,
    )
