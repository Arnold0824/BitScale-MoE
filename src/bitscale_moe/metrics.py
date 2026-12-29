"""Detection metrics (mAP50, mAP50-95, AI-TOD AP_vt/t/s/m), tail latency, energy, and paired bootstrap."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

_RECALL_POINTS_101 = np.linspace(0.0, 1.0, 101, dtype=np.float64)


# AI-TOD-v2 standard object scale bands (area = w*h, sqrt(area) thresholds in pixels)
AITOD_SCALE_BINS: Dict[str, Tuple[float, float]] = {
    "vt": (2.0 ** 2, 8.0 ** 2),
    "t": (8.0 ** 2, 16.0 ** 2),
    "s": (16.0 ** 2, 32.0 ** 2),
    "m": (32.0 ** 2, 64.0 ** 2),
}


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ab = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = aa[:, None] + ab[None, :] - inter
    return (inter / np.maximum(union, 1e-8)).astype(np.float32)


def _compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Exact COCOeval 101-point interpolated AP (matches pycocotools.COCOeval to <1e-12)."""
    if recalls.size == 0:
        return 0.0
    mpre = np.maximum.accumulate(np.asarray(precisions, dtype=np.float64)[::-1])[::-1]
    inds = np.searchsorted(recalls, _RECALL_POINTS_101, side="left")
    vals = np.zeros(101, dtype=np.float64)
    valid = inds < mpre.size
    vals[valid] = mpre[inds[valid]]
    return float(np.mean(vals))


def _eval_class_multi_iou(
    preds_by_img: Dict[int, np.ndarray],
    gts_by_img: Dict[int, np.ndarray],
    cls_id: int,
    iou_thrs: np.ndarray,
    area_range: Tuple[float, float] | None = None,
) -> np.ndarray | None:
    """Evaluate one class across all IoU thresholds using exact COCO/AI-TOD areaRng + gtIgnore semantics.

    When `area_range = (lo, hi)` is set:
      - All GTs of `cls_id` remain in the matching pool; GTs outside `[lo, hi)` are marked `gt_ignore=True`
        and sorted AFTER non-ignored GTs so non-ignored GTs always take matching priority.
      - Predictions are NOT pre-filtered by `area_range` before matching (avoiding boundary false FNs/FPs).
      - A prediction matched to an ignored GT is marked `dt_ignore=True` (neither TP nor FP for this scale band).
      - An unmatched prediction whose area lies outside `[lo, hi)` is also marked `dt_ignore=True`.
    """
    n_thr = iou_thrs.size
    npos = 0
    all_scores: List[np.ndarray] = []
    all_tp: List[np.ndarray] = []
    all_dt_ign: List[np.ndarray] = []

    img_ids = set(gts_by_img.keys()) | set(preds_by_img.keys())
    for img_id in img_ids:
        gts = gts_by_img.get(img_id)
        if gts is not None and gts.size > 0:
            g = gts[gts[:, 4] == cls_id][:, :4]
        else:
            g = np.zeros((0, 4), dtype=np.float32)

        if g.shape[0] > 0:
            if area_range is not None:
                g_areas = np.maximum(0.0, g[:, 2] - g[:, 0]) * np.maximum(0.0, g[:, 3] - g[:, 1])
                gt_ign = (g_areas < area_range[0]) | (g_areas >= area_range[1])
                # Sort non-ignored GTs before ignored GTs (exact COCOeval priority)
                g_ord = np.argsort(gt_ign.astype(np.int8), kind="stable")
                g = g[g_ord]
                gt_ign = gt_ign[g_ord]
            else:
                gt_ign = np.zeros(g.shape[0], dtype=bool)
            npos += int(np.sum(~gt_ign))
        else:
            gt_ign = np.zeros(0, dtype=bool)

        preds = preds_by_img.get(img_id)
        if preds is None or preds.size == 0:
            continue
        p = preds[preds[:, 5] == cls_id]
        if p.size == 0:
            continue

        order = np.argsort(-p[:, 4], kind="stable")
        p = p[order]
        scores = p[:, 4].astype(np.float64)
        n_p = p.shape[0]
        tp = np.zeros((n_p, n_thr), dtype=np.float64)
        dt_ign = np.zeros((n_p, n_thr), dtype=bool)

        if area_range is not None:
            p_areas = np.maximum(0.0, p[:, 2] - p[:, 0]) * np.maximum(0.0, p[:, 3] - p[:, 1])
            p_out_of_range = (p_areas < area_range[0]) | (p_areas >= area_range[1])
        else:
            p_out_of_range = np.zeros(n_p, dtype=bool)

        if g.shape[0] > 0:
            iou_mat = box_iou_matrix(p[:, :4], g)  # [Np, Ng]
            matched = np.zeros((n_thr, g.shape[0]), dtype=bool)
            non_ign_mask = ~gt_ign
            has_non_ign = bool(np.any(non_ign_mask))
            has_ign = bool(np.any(gt_ign))

            for i in range(n_p):
                row = iou_mat[i]
                max_iou = float(row.max())
                out_rng = bool(p_out_of_range[i])
                if max_iou < iou_thrs[0]:
                    if out_rng:
                        dt_ign[i, :] = True
                    continue
                for t_idx in range(n_thr):
                    thr = iou_thrs[t_idx]
                    m_j = -1
                    if has_non_ign:
                        cand_valid = np.where(non_ign_mask & (~matched[t_idx]), row, -1.0)
                        j_v = int(np.argmax(cand_valid))
                        if cand_valid[j_v] >= thr:
                            m_j = j_v
                    if m_j >= 0:
                        tp[i, t_idx] = 1.0
                        matched[t_idx, m_j] = True
                        continue
                    if has_ign:
                        cand_ign = np.where(gt_ign & (~matched[t_idx]), row, -1.0)
                        j_i = int(np.argmax(cand_ign))
                        if cand_ign[j_i] >= thr:
                            dt_ign[i, t_idx] = True
                            matched[t_idx, j_i] = True
                            continue
                    if out_rng:
                        dt_ign[i, t_idx] = True
        elif area_range is not None:
            dt_ign[p_out_of_range, :] = True

        all_scores.append(scores)
        all_tp.append(tp)
        all_dt_ign.append(dt_ign)

    if npos == 0:
        return None
    if not all_scores:
        return np.zeros(n_thr, dtype=np.float64)

    sc_cat = np.concatenate(all_scores)
    tp_cat = np.concatenate(all_tp, axis=0)
    ign_cat = np.concatenate(all_dt_ign, axis=0)
    ord_g = np.argsort(-sc_cat, kind="stable")
    tp_cat = tp_cat[ord_g]
    ign_cat = ign_cat[ord_g]

    valid = (~ign_cat).astype(np.float64)
    tp_valid = tp_cat * valid
    fp_valid = (1.0 - tp_cat) * valid
    cum_tp = np.cumsum(tp_valid, axis=0)
    cum_fp = np.cumsum(fp_valid, axis=0)
    rec = cum_tp / float(npos)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-8)

    aps = np.zeros(n_thr, dtype=np.float64)
    for t_idx in range(n_thr):
        aps[t_idx] = _compute_ap_101(rec[:, t_idx], prec[:, t_idx])
    return aps


def evaluate_detection_metrics(
    preds_by_img: Dict[int, np.ndarray],
    gts_by_img: Dict[int, np.ndarray],
    num_classes: int,
) -> Dict[str, float]:
    """Compute mAP50, mAP50-95, and AI-TOD-style AP50/AP50-95 scale bins (vt, t, s, m)."""
    iou_thrs = np.linspace(0.50, 0.95, 10)

    def _agg(area_range: Tuple[float, float] | None) -> Tuple[float, float]:
        rows = []
        for c in range(num_classes):
            r = _eval_class_multi_iou(preds_by_img, gts_by_img, c, iou_thrs, area_range=area_range)
            if r is not None:
                rows.append(r)
        if not rows:
            return 0.0, 0.0
        mean_per_thr = np.mean(np.stack(rows, axis=0), axis=0)
        return float(mean_per_thr[0]), float(np.mean(mean_per_thr))

    map50, map50_95 = _agg(None)
    out: Dict[str, float] = {"mAP50": map50, "mAP50_95": map50_95}
    for bin_name, rng in AITOD_SCALE_BINS.items():
        ap50_b, ap_b = _agg(rng)
        out[f"AP50_{bin_name}"] = ap50_b
        out[f"AP_{bin_name}"] = ap_b
    return out


def _collect_class_matches(
    preds_by_img: Dict[int, np.ndarray],
    gts_by_img: Dict[int, np.ndarray],
    cls_id: int,
    iou_thrs: np.ndarray,
    img_ids: Sequence[int],
    area_range: Tuple[float, float] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect globally score-sorted match arrays plus per-image GT counts for exact COCO AP & bootstrap.

    Returns:
      img_idx_sorted: [M] int32 index into img_ids for each detection
      tp_valid_sorted: [M, T] float64 (1 where TP and not dt_ign)
      fp_valid_sorted: [M, T] float64 (1 where FP and not dt_ign)
      npos_per_img: [N_img] int64 count of non-ignored GTs per image
    """
    n_thr = iou_thrs.size
    n_imgs = len(img_ids)
    npos_per_img = np.zeros((n_imgs,), dtype=np.int64)
    all_scores: List[np.ndarray] = []
    all_img_idx: List[np.ndarray] = []
    all_tp: List[np.ndarray] = []
    all_dt_ign: List[np.ndarray] = []

    for pos_i, img_id in enumerate(img_ids):
        p_raw = preds_by_img.get(img_id, np.zeros((0, 6), dtype=np.float32))
        g_raw = gts_by_img.get(img_id, np.zeros((0, 5), dtype=np.float32))

        g = g_raw[g_raw[:, 4] == cls_id] if g_raw.shape[0] > 0 else np.zeros((0, 5), dtype=np.float32)
        p = p_raw[p_raw[:, 5] == cls_id] if p_raw.shape[0] > 0 else np.zeros((0, 6), dtype=np.float32)

        if g.shape[0] > 0:
            if area_range is not None:
                ga = np.maximum(0.0, g[:, 2] - g[:, 0]) * np.maximum(0.0, g[:, 3] - g[:, 1])
                gt_ign = (ga < area_range[0]) | (ga >= area_range[1])
            else:
                gt_ign = np.zeros((g.shape[0],), dtype=bool)
            gt_ord = np.argsort(gt_ign.astype(np.int8), kind="stable")
            g = g[gt_ord]
            gt_ign = gt_ign[gt_ord]
            npos_per_img[pos_i] = int(np.count_nonzero(~gt_ign))
        else:
            gt_ign = np.zeros((0,), dtype=bool)

        if p.shape[0] == 0:
            continue

        order = np.argsort(-p[:, 4], kind="stable")
        p = p[order]
        scores = p[:, 4].astype(np.float64)
        n_p = p.shape[0]

        if area_range is not None:
            pa = np.maximum(0.0, p[:, 2] - p[:, 0]) * np.maximum(0.0, p[:, 3] - p[:, 1])
            p_out_of_range = (pa < area_range[0]) | (pa >= area_range[1])
        else:
            p_out_of_range = np.zeros((n_p,), dtype=bool)

        tp = np.zeros((n_p, n_thr), dtype=np.float64)
        dt_ign = np.zeros((n_p, n_thr), dtype=bool)

        if g.shape[0] > 0:
            iou_mat = box_iou_matrix(p[:, :4], g[:, :4])
            matched = np.zeros((n_thr, g.shape[0]), dtype=bool)
            non_ign_mask = ~gt_ign
            has_non_ign = bool(np.any(non_ign_mask))
            has_ign = bool(np.any(gt_ign))

            for i in range(n_p):
                row = iou_mat[i]
                max_iou = float(row.max())
                out_rng = bool(p_out_of_range[i])
                if max_iou < iou_thrs[0]:
                    if out_rng:
                        dt_ign[i, :] = True
                    continue
                for t_idx in range(n_thr):
                    thr = iou_thrs[t_idx]
                    m_j = -1
                    if has_non_ign:
                        cand_valid = np.where(non_ign_mask & (~matched[t_idx]), row, -1.0)
                        j_v = int(np.argmax(cand_valid))
                        if cand_valid[j_v] >= thr:
                            m_j = j_v
                    if m_j >= 0:
                        tp[i, t_idx] = 1.0
                        matched[t_idx, m_j] = True
                        continue
                    if has_ign:
                        cand_ign = np.where(gt_ign & (~matched[t_idx]), row, -1.0)
                        j_i = int(np.argmax(cand_ign))
                        if cand_ign[j_i] >= thr:
                            dt_ign[i, t_idx] = True
                            matched[t_idx, j_i] = True
                            continue
                    if out_rng:
                        dt_ign[i, t_idx] = True
        elif area_range is not None:
            dt_ign[p_out_of_range, :] = True

        all_scores.append(scores)
        all_img_idx.append(np.full((n_p,), pos_i, dtype=np.int32))
        all_tp.append(tp)
        all_dt_ign.append(dt_ign)

    if not all_scores:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0, n_thr), dtype=np.uint8),
            None,
            npos_per_img,
        )

    sc_cat = np.concatenate(all_scores)
    img_cat = np.concatenate(all_img_idx)
    tp_cat = np.concatenate(all_tp, axis=0)
    ign_cat = np.concatenate(all_dt_ign, axis=0)
    ord_g = np.argsort(-sc_cat, kind="stable")
    img_cat = img_cat[ord_g]
    tp_cat = tp_cat[ord_g]
    ign_cat = ign_cat[ord_g]

    keep = np.any(~ign_cat, axis=1)
    if not bool(np.all(keep)):
        img_cat = img_cat[keep]
        tp_cat = tp_cat[keep]
        ign_cat = ign_cat[keep]

    tp_u8 = ((tp_cat > 0.5) & (~ign_cat)).astype(np.uint8)
    tp_pos = np.flatnonzero(np.any(tp_u8, axis=1)).astype(np.int32)
    tp_sub = tp_u8[tp_pos]

    ign_u8 = ign_cat.astype(np.uint8)
    ign_pos = np.flatnonzero(np.any(ign_u8, axis=1)).astype(np.int32)
    if ign_pos.size > 0:
        ign_sub = ign_u8[ign_pos]
        ign_map = np.searchsorted(ign_pos, tp_pos, side="right").astype(np.int32)
        ign_pack = (ign_pos, ign_sub, ign_map)
    else:
        ign_pack = None

    return img_cat, tp_pos, tp_sub, ign_pack, npos_per_img


def _ap_from_weighted_matches(
    img_idx: np.ndarray,
    tp_pos: np.ndarray,
    tp_sub: np.ndarray,
    ign_pack: Tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    npos_per_img: np.ndarray,
    img_weights: np.ndarray,
) -> np.ndarray | None:
    """Exact 101-pt COCO AP for an integer-weighted bootstrap resample of images (TP-compressed, bit-exact)."""
    npos = int(np.dot(img_weights, npos_per_img))
    if npos == 0:
        return None
    n_thr = tp_sub.shape[1]
    if tp_pos.size == 0 or img_idx.size == 0:
        return np.zeros(n_thr, dtype=np.float64)
    ww = img_weights[img_idx]
    w_tp = ww[tp_pos]
    nz = w_tp > 0
    if not bool(np.any(nz)):
        return np.zeros(n_thr, dtype=np.float64)
    cum_w = np.cumsum(ww, dtype=np.int64)
    tp_pos_nz = tp_pos[nz]
    w_tp_nz = w_tp[nz].astype(np.int64)[:, None]
    cum_tp = np.cumsum(tp_sub[nz] * w_tp_nz, axis=0, dtype=np.int64)
    cum_tot = cum_w[tp_pos_nz][:, None]
    if ign_pack is not None:
        ign_pos, ign_sub, ign_map = ign_pack
        w_ign = ww[ign_pos].astype(np.int64)[:, None]
        cum_ign_full = np.empty((ign_pos.size + 1, n_thr), dtype=np.int64)
        cum_ign_full[0, :] = 0
        np.cumsum(ign_sub * w_ign, axis=0, dtype=np.int64, out=cum_ign_full[1:])
        cum_tot = cum_tot - cum_ign_full[ign_map[nz]]
    rec = cum_tp / float(npos)
    prec = cum_tp / np.maximum(cum_tot.astype(np.float64), 1e-8)
    mpre = np.maximum.accumulate(prec[::-1, :], axis=0)[::-1, :]
    aps = np.empty(n_thr, dtype=np.float64)
    n_pts = mpre.shape[0]
    for t_idx in range(n_thr):
        inds = np.searchsorted(rec[:, t_idx], _RECALL_POINTS_101, side="left")
        valid_i = inds < n_pts
        if bool(np.any(valid_i)):
            aps[t_idx] = float(np.sum(mpre[inds[valid_i], t_idx]) / 101.0)
        else:
            aps[t_idx] = 0.0
    return aps


def precompute_coco_bootstrap_cache(
    preds_by_img: Dict[int, np.ndarray],
    gts_by_img: Dict[int, np.ndarray],
    num_classes: int,
    img_ids: Sequence[int] | None = None,
    bins: Sequence[str] = ("all", "vt", "t"),
) -> dict:
    """Precompute per-(bin, class) globally sorted match structures for fast dataset-level COCO bootstrap."""
    ids = list(sorted(set(gts_by_img.keys()) | set(preds_by_img.keys()))) if img_ids is None else list(img_ids)
    iou_thrs = np.linspace(0.50, 0.95, 10)
    by_bin: Dict[str, List[tuple]] = {}
    for b in bins:
        rng = None if b == "all" else AITOD_SCALE_BINS[b]
        by_bin[b] = [_collect_class_matches(preds_by_img, gts_by_img, c, iou_thrs, ids, area_range=rng) for c in range(num_classes)]
    return {"img_ids": ids, "num_classes": num_classes, "bins": list(bins), "by_bin": by_bin}


def eval_coco_cache_weighted(cache: dict, img_weights: np.ndarray) -> Dict[str, float]:
    """Evaluate exact COCO metrics on a weighted image multiset from a precomputed match cache."""
    out: Dict[str, float] = {}
    for b in cache["bins"]:
        rows = []
        for img_idx, tp_pos, tp_sub, ign_pack, npos_i in cache["by_bin"][b]:
            r = _ap_from_weighted_matches(img_idx, tp_pos, tp_sub, ign_pack, npos_i, img_weights)
            if r is not None:
                rows.append(r)
        if not rows:
            ap50, ap = 0.0, 0.0
        else:
            mean_per_thr = np.mean(np.stack(rows, axis=0), axis=0)
            ap50, ap = float(mean_per_thr[0]), float(np.mean(mean_per_thr))
        if b == "all":
            out["mAP50"] = ap50
            out["mAP50_95"] = ap
        else:
            out[f"AP50_{b}"] = ap50
            out[f"AP_{b}"] = ap
    return out


_FORK_BOOT_STATE: dict = {}


def _boot_worker_chunk(task: Tuple[int, int]) -> Tuple[int, Dict[str, np.ndarray]]:
    start, end = task
    caches: Sequence[dict] = _FORK_BOOT_STATE["caches"]
    weights: List[np.ndarray] = _FORK_BOOT_STATE["weights"]
    metrics: Sequence[str] = _FORK_BOOT_STATE["metrics"]
    out = {m: np.empty((end - start,), dtype=np.float64) for m in metrics}
    n_c = float(len(caches))
    for offset, bi in enumerate(range(start, end)):
        w = weights[bi]
        if len(caches) == 1:
            res = eval_coco_cache_weighted(caches[0], w)
            for m in metrics:
                out[m][offset] = res[m]
        else:
            ms = [eval_coco_cache_weighted(c, w) for c in caches]
            for m in metrics:
                out[m][offset] = sum(x[m] for x in ms) / n_c
    return start, out


def draw_bootstrap_weights(n_imgs: int, n_boot: int, seed: int) -> List[np.ndarray]:
    """Generate deterministic image-resampling weight vectors for paired COCO bootstrap."""
    rng = np.random.default_rng(seed)
    return [np.bincount(rng.integers(0, n_imgs, size=n_imgs), minlength=n_imgs) for _ in range(n_boot)]


def eval_coco_bootstrap_samples(
    caches: Sequence[dict],
    weights: List[np.ndarray],
    metrics: Sequence[str] = ("mAP50", "mAP50_95", "AP50_vt", "AP50_t"),
    n_workers: int = 0,
) -> Dict[str, np.ndarray]:
    """Evaluate exact dataset-level COCO metrics over a pre-drawn list of image-weight vectors.

    Uses Linux fork multiprocessing when available and n_boot >= 64 (bit-exact vs single-process).
    """
    n_boot = len(weights)
    if n_workers <= 0:
        n_workers = min(16, max(1, (os.cpu_count() or 1) // 2))
    use_fork = n_workers > 1 and n_boot >= 64 and ("fork" in mp.get_all_start_methods())

    out = {m: np.empty((n_boot,), dtype=np.float64) for m in metrics}
    if not use_fork:
        n_c = float(len(caches))
        for bi, w in enumerate(weights):
            if len(caches) == 1:
                res = eval_coco_cache_weighted(caches[0], w)
                for m in metrics:
                    out[m][bi] = res[m]
            else:
                ms = [eval_coco_cache_weighted(c, w) for c in caches]
                for m in metrics:
                    out[m][bi] = sum(x[m] for x in ms) / n_c
        return out

    _FORK_BOOT_STATE.clear()
    _FORK_BOOT_STATE["caches"] = caches
    _FORK_BOOT_STATE["weights"] = weights
    _FORK_BOOT_STATE["metrics"] = tuple(metrics)
    chunk_sz = max(1, (n_boot + n_workers - 1) // n_workers)
    tasks = [(i, min(n_boot, i + chunk_sz)) for i in range(0, n_boot, chunk_sz)]
    ctx = mp.get_context("fork")
    try:
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks)), mp_context=ctx) as ex:
            for start, part in ex.map(_boot_worker_chunk, tasks):
                end = start + len(next(iter(part.values())))
                for m in metrics:
                    out[m][start:end] = part[m]
    finally:
        _FORK_BOOT_STATE.clear()
    return out


def summarize_paired_bootstrap_samples(
    obs_a: Dict[str, float],
    obs_b: Dict[str, float],
    samples_a: Dict[str, np.ndarray],
    samples_b: Dict[str, np.ndarray],
    metrics: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for m in metrics:
        bd = samples_a[m] - samples_b[m]
        n_boot = bd.size
        p_low = float((np.sum(bd <= 0.0) + 1.0) / (n_boot + 1.0))
        p_high = float((np.sum(bd >= 0.0) + 1.0) / (n_boot + 1.0))
        p_two = float(min(1.0, 2.0 * min(p_low, p_high)))
        out[m] = {
            "obs_a": round(obs_a[m], 5),
            "obs_b": round(obs_b[m], 5),
            "obs_diff": round(obs_a[m] - obs_b[m], 5),
            "boot_mean_diff": round(float(np.mean(bd)), 5),
            "ci95_low": round(float(np.percentile(bd, 2.5)), 5),
            "ci95_high": round(float(np.percentile(bd, 97.5)), 5),
            "p_value": float(p_two),
        }
    return out


def paired_coco_bootstrap(
    caches_a: Sequence[dict],
    caches_b: Sequence[dict],
    metrics: Sequence[str] = ("mAP50", "mAP50_95", "AP50_vt", "AP50_t"),
    n_boot: int = 2000,
    seed: int = 20261224,
    n_workers: int = 0,
) -> Dict[str, Dict[str, float]]:
    """True dataset-level paired image-resampled COCO bootstrap (supports single-seed or pooled multi-seed caches).

    Draws identical image resamples with replacement for methods A and B, computes exact dataset-level
    COCO AP averaged across provided seed caches, and reports finite-sample Phipson-Smyth p-values.
    """
    if not caches_a or len(caches_a) != len(caches_b):
        raise ValueError("caches_a and caches_b must be non-empty sequences of equal length")
    ids = caches_a[0]["img_ids"]
    for ca, cb in zip(caches_a, caches_b):
        if ca["img_ids"] != ids or cb["img_ids"] != ids:
            raise ValueError("All caches in paired_coco_bootstrap must share identical sorted img_ids")
    n_imgs = len(ids)
    ones = np.ones((n_imgs,), dtype=np.int64)

    obs_a = {m: float(np.mean([eval_coco_cache_weighted(ca, ones)[m] for ca in caches_a])) for m in metrics}
    obs_b = {m: float(np.mean([eval_coco_cache_weighted(cb, ones)[m] for cb in caches_b])) for m in metrics}

    weights = draw_bootstrap_weights(n_imgs, n_boot, seed)
    samples_a = eval_coco_bootstrap_samples(caches_a, weights, metrics=metrics, n_workers=n_workers)
    samples_b = eval_coco_bootstrap_samples(caches_b, weights, metrics=metrics, n_workers=n_workers)
    return summarize_paired_bootstrap_samples(obs_a, obs_b, samples_a, samples_b, metrics)


def summarize_latencies(latencies_ms: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(latencies_ms), dtype=np.float64)
    if arr.size == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "fps": 0.0}
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": mean_ms,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "fps": float(1000.0 / max(mean_ms, 1e-6)),
    }


def energy_mj_per_frame(mean_power_w: float, mean_latency_ms: float) -> float:
    """Energy per frame in millijoules: W * (ms / 1000) * 1000 = W * ms."""
    return float(max(0.0, mean_power_w) * max(0.0, mean_latency_ms))


def paired_bootstrap_pvalue(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 20261224,
) -> Dict[str, float]:
    """Two-sided paired bootstrap test with Phipson-Smyth (2010) finite-sample p-value."""
    a = np.asarray(list(scores_a), dtype=np.float64)
    b = np.asarray(list(scores_b), dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("scores_a and scores_b must have identical non-empty shape")
    diff = a - b
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boots = np.mean(diff[idx], axis=1)
    p_low = float((np.sum(boots <= 0.0) + 1.0) / (n_boot + 1.0))
    p_high = float((np.sum(boots >= 0.0) + 1.0) / (n_boot + 1.0))
    p_two = float(min(1.0, 2.0 * min(p_low, p_high)))
    return {
        "mean_diff": obs,
        "ci95_low": float(np.percentile(boots, 2.5)),
        "ci95_high": float(np.percentile(boots, 97.5)),
        "p_value": p_two,
    }
