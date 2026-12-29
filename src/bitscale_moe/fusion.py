"""Coverage-aware, scale-gated NMS-free fusion across global E1 and foveated E2 tiles.

Fast NumPy-vectorized cross-source/cross-tile merging preserves native intra-source
NMS-free detections while eliminating Python O(N^2) tail latency spikes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .tiling import TileSpec, interior_edge_distance


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    cls_id: int
    source: str  # "e1" or "e2"
    tile_index: int = -1  # -1 for global E1

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def size_geom(self) -> float:
        return float(np.sqrt(self.width * self.height))


@dataclass
class FusionConfig:
    ramp_margin_ratio: float = 0.12
    min_edge_weight: float = 0.25
    handoff_px: float = 32.0
    seam_iou_thresh: float = 0.55
    e1_tiny_penalty: float = 0.75
    e2_large_penalty: float = 0.80
    score_mode: str = "noisy_or"  # "noisy_or" (probabilistic cross-expert consensus) or "max"
    max_per_class: int = 500


def _merge_class_arrays(
    boxes: np.ndarray,      # [N, 4] float32
    raw_scores: np.ndarray, # [N] float32
    weights: np.ndarray,    # [N] float32
    src_ids: np.ndarray,    # [N] int32 (0=e1, tile_index+1=e2)
    cls_id: int,
    iou_thresh: float,
    score_mode: str = "noisy_or",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized cross-source greedy WBF merge returning (boxes[M,4], scores[M], out_src[M]).

    out_src encodes: 0 = e1, >0 = e2 tile_index+1, -1 = fused across sources.
    Mathematically identical to greedy WBF over all N boxes: isolated vertices with no
    cross-source overlap >= iou_thresh bypass the greedy loop in one vectorized slice.
    """
    n = boxes.shape[0]
    if n == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    wscores = raw_scores * weights
    order = np.argsort(-wscores, kind="stable")
    boxes = boxes[order]
    wscores = wscores[order]
    src_ids = src_ids[order]

    # Fast path: single detection or all detections come from a single source (no cross-source pairs)
    if n == 1 or bool(np.all(src_ids == src_ids[0])):
        return boxes, np.minimum(1.0, wscores).astype(np.float32, copy=False), src_ids

    # Vectorized IoU matrix over sorted candidates (fast C/SIMD)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    ix1 = np.maximum(x1[:, None], x1[None, :])
    iy1 = np.maximum(y1[:, None], y1[None, :])
    ix2 = np.minimum(x2[:, None], x2[None, :])
    iy2 = np.minimum(y2[:, None], y2[None, :])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    union = areas[:, None] + areas[None, :] - inter
    valid_pair = (inter >= iou_thresh * np.maximum(union, 1e-8)) & (src_ids[:, None] != src_ids[None, :])

    # Symmetric adjacency: boxes with degree 0 never merge and never get consumed
    has_partner = valid_pair.any(axis=1)
    if not bool(has_partner.any()):
        return boxes, np.minimum(1.0, wscores).astype(np.float32, copy=False), src_ids

    iso_mask = ~has_partner
    out_b_chunks: List[np.ndarray] = []
    out_s_chunks: List[np.ndarray] = []
    out_src_chunks: List[np.ndarray] = []
    if bool(iso_mask.any()):
        out_b_chunks.append(boxes[iso_mask])
        out_s_chunks.append(np.minimum(1.0, wscores[iso_mask]).astype(np.float32, copy=False))
        out_src_chunks.append(src_ids[iso_mask])

    act_idx = np.flatnonzero(has_partner)
    sub_valid = valid_pair[np.ix_(act_idx, act_idx)]
    sub_boxes = boxes[act_idx]
    sub_wscores = wscores[act_idx]
    sub_src = src_ids[act_idx]
    m = act_idx.shape[0]

    assigned = np.zeros(m, dtype=bool)
    merged_b: List[np.ndarray] = []
    merged_s: List[float] = []
    merged_src: List[int] = []
    noisy_or = score_mode == "noisy_or"

    for i in range(m):
        if assigned[i]:
            continue
        assigned[i] = True
        cands = np.flatnonzero(sub_valid[i] & (~assigned))
        if cands.size == 0:
            merged_b.append(sub_boxes[i])
            merged_s.append(float(min(1.0, sub_wscores[i])))
            merged_src.append(int(sub_src[i]))
            continue

        seen = {int(sub_src[i])}
        members = [i]
        for j in cands:
            sj = int(sub_src[j])
            if sj in seen:
                continue
            seen.add(sj)
            assigned[j] = True
            members.append(int(j))

        if len(members) == 1:
            merged_b.append(sub_boxes[i])
            merged_s.append(float(min(1.0, sub_wscores[i])))
            merged_src.append(int(sub_src[i]))
        else:
            ws = sub_wscores[members]
            tot = float(ws.sum())
            if tot > 1e-8:
                mb = (sub_boxes[members] * ws[:, None]).sum(axis=0) / tot
                if noisy_or:
                    fused_sc = float(min(1.0, 1.0 - float(np.prod(1.0 - np.clip(ws, 0.0, 0.99)))))
                else:
                    fused_sc = float(min(1.0, float(ws.max())))
                merged_b.append(mb.astype(np.float32, copy=False))
                merged_s.append(fused_sc)
                merged_src.append(-1)

    if merged_b:
        out_b_chunks.append(np.stack(merged_b, axis=0).astype(np.float32, copy=False))
        out_s_chunks.append(np.asarray(merged_s, dtype=np.float32))
        out_src_chunks.append(np.asarray(merged_src, dtype=np.int32))

    if not out_b_chunks:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    if len(out_b_chunks) == 1:
        return out_b_chunks[0], out_s_chunks[0], out_src_chunks[0]
    return np.concatenate(out_b_chunks, axis=0), np.concatenate(out_s_chunks, axis=0), np.concatenate(out_src_chunks, axis=0)


def _prepare_weighted_arrays(
    e1_arr: np.ndarray,            # [N1, 6] float32 (x1,y1,x2,y2,score,cls)
    e2_arr: np.ndarray,            # [N2, 6] float32 (x1,y1,x2,y2,score,cls)
    e2_tile_idx: np.ndarray,       # [N2] int32
    tiles: Sequence[TileSpec],
    selected_tile_indices: Sequence[int],
    cfg: FusionConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized coverage-gating & tile-edge feathering for E1 and E2 arrays."""
    b_list: List[np.ndarray] = []
    s_list: List[np.ndarray] = []
    w_list: List[np.ndarray] = []
    c_list: List[np.ndarray] = []
    src_list: List[np.ndarray] = []

    n_tiles = len(tiles)
    sel_list = [int(i) for i in selected_tile_indices]

    if e1_arr.shape[0] > 0:
        b1 = e1_arr[:, :4].astype(np.float32, copy=False)
        s1 = e1_arr[:, 4].astype(np.float32, copy=False)
        c1 = np.rint(e1_arr[:, 5]).astype(np.int32)
        if sel_list and cfg.e1_tiny_penalty != 1.0:
            cx = 0.5 * (b1[:, 0] + b1[:, 2])
            cy = 0.5 * (b1[:, 1] + b1[:, 3])
            sx1 = np.asarray([tiles[i].x1 for i in sel_list], dtype=np.float32)
            sy1 = np.asarray([tiles[i].y1 for i in sel_list], dtype=np.float32)
            sx2 = np.asarray([tiles[i].x2 for i in sel_list], dtype=np.float32)
            sy2 = np.asarray([tiles[i].y2 for i in sel_list], dtype=np.float32)
            covered = ((cx[:, None] >= sx1[None, :]) & (cx[:, None] <= sx2[None, :]) &
                       (cy[:, None] >= sy1[None, :]) & (cy[:, None] <= sy2[None, :])).any(axis=1)
            sz1 = np.sqrt(np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1]))
            w1 = np.where(covered & (sz1 < cfg.handoff_px), np.float32(cfg.e1_tiny_penalty), np.float32(1.0))
        else:
            w1 = np.ones((b1.shape[0],), dtype=np.float32)
        b_list.append(b1)
        s_list.append(s1)
        w_list.append(w1)
        c_list.append(c1)
        src_list.append(np.zeros((b1.shape[0],), dtype=np.int32))

    if e2_arr.shape[0] > 0 and sel_list and n_tiles > 0:
        sel_mask = np.zeros((n_tiles,), dtype=bool)
        sel_mask[sel_list] = True
        ti_all = e2_tile_idx.astype(np.int32, copy=False)
        valid = (ti_all >= 0) & (ti_all < n_tiles)
        keep = np.zeros_like(valid)
        keep[valid] = sel_mask[ti_all[valid]]
        if bool(keep.any()):
            b2 = e2_arr[keep, :4].astype(np.float32, copy=False)
            s2 = e2_arr[keep, 4].astype(np.float32, copy=False)
            c2 = np.rint(e2_arr[keep, 5]).astype(np.int32)
            ti = ti_all[keep]

            tx1 = np.asarray([t.x1 for t in tiles], dtype=np.float32)
            ty1 = np.asarray([t.y1 for t in tiles], dtype=np.float32)
            tx2 = np.asarray([t.x2 for t in tiles], dtype=np.float32)
            ty2 = np.asarray([t.y2 for t in tiles], dtype=np.float32)
            t_left = np.asarray([not t.on_left_border for t in tiles], dtype=bool)
            t_right = np.asarray([not t.on_right_border for t in tiles], dtype=bool)
            t_top = np.asarray([not t.on_top_border for t in tiles], dtype=bool)
            t_bottom = np.asarray([not t.on_bottom_border for t in tiles], dtype=bool)
            t_fallback = np.maximum(tx2 - tx1, ty2 - ty1)
            t_margin = np.maximum(1.0, cfg.ramp_margin_ratio * np.minimum(tx2 - tx1, ty2 - ty1)).astype(np.float32)

            cx2 = 0.5 * (b2[:, 0] + b2[:, 2])
            cy2 = 0.5 * (b2[:, 1] + b2[:, 3])
            dist = np.full((b2.shape[0],), np.inf, dtype=np.float32)
            m_l = t_left[ti]
            if bool(m_l.any()):
                dist = np.where(m_l, np.minimum(dist, cx2 - tx1[ti]), dist)
            m_r = t_right[ti]
            if bool(m_r.any()):
                dist = np.where(m_r, np.minimum(dist, tx2[ti] - cx2), dist)
            m_t = t_top[ti]
            if bool(m_t.any()):
                dist = np.where(m_t, np.minimum(dist, cy2 - ty1[ti]), dist)
            m_b = t_bottom[ti]
            if bool(m_b.any()):
                dist = np.where(m_b, np.minimum(dist, ty2[ti] - cy2), dist)
            dist = np.where(np.isinf(dist), t_fallback[ti], np.maximum(0.0, dist))

            w2 = np.clip(dist / t_margin[ti], cfg.min_edge_weight, 1.0).astype(np.float32)
            if cfg.e2_large_penalty != 1.0:
                sz2 = np.sqrt(np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1]))
                w2 = np.where(sz2 >= cfg.handoff_px, w2 * np.float32(cfg.e2_large_penalty), w2)

            b_list.append(b2)
            s_list.append(s2)
            w_list.append(w2)
            c_list.append(c2)
            src_list.append(ti + 1)

    if not b_list:
        empty4 = np.zeros((0, 4), dtype=np.float32)
        empty1 = np.zeros((0,), dtype=np.float32)
        emptyi = np.zeros((0,), dtype=np.int32)
        return empty4, empty1, empty1, emptyi, emptyi
    if len(b_list) == 1:
        return b_list[0], s_list[0], w_list[0], c_list[0], src_list[0]
    return (
        np.concatenate(b_list, axis=0),
        np.concatenate(s_list, axis=0),
        np.concatenate(w_list, axis=0),
        np.concatenate(c_list, axis=0),
        np.concatenate(src_list, axis=0),
    )


def coverage_aware_fuse_arrays(
    e1_arr: np.ndarray,
    e2_arr: np.ndarray,
    e2_tile_idx: np.ndarray,
    tiles: Sequence[TileSpec],
    selected_tile_indices: Sequence[int],
    cfg: FusionConfig,
    max_per_class: int | None = None,
) -> np.ndarray:
    """Zero-object NumPy fast path for coverage-aware NMS-free fusion.

    Args:
      e1_arr: [N1, 6] float32 array of (x1, y1, x2, y2, score, cls_id).
      e2_arr: [N2, 6] float32 array of (x1, y1, x2, y2, score, cls_id).
      e2_tile_idx: [N2] int32 tile indices corresponding to e2_arr rows.

    Returns:
      [M, 6] float32 array of fused (x1, y1, x2, y2, score, cls_id) sorted by score desc.
    """
    boxes, scores, weights, cls_ids, src_ids = _prepare_weighted_arrays(
        e1_arr, e2_arr, e2_tile_idx, tiles, selected_tile_indices, cfg
    )
    if boxes.shape[0] == 0:
        return np.zeros((0, 6), dtype=np.float32)

    cap = cfg.max_per_class if max_per_class is None else max_per_class
    out_chunks: List[np.ndarray] = []
    for cid in np.unique(cls_ids):
        mask = cls_ids == cid
        cb = boxes[mask]
        cs = scores[mask]
        cw = weights[mask]
        csrc = src_ids[mask]
        if cap > 0 and cb.shape[0] > cap:
            top_idx = np.argpartition(-(cs * cw), cap)[:cap]
            cb, cs, cw, csrc = cb[top_idx], cs[top_idx], cw[top_idx], csrc[top_idx]
        mb, ms, _ = _merge_class_arrays(
            boxes=cb,
            raw_scores=cs,
            weights=cw,
            src_ids=csrc,
            cls_id=int(cid),
            iou_thresh=cfg.seam_iou_thresh,
            score_mode=cfg.score_mode,
        )
        if mb.shape[0] > 0:
            chunk = np.empty((mb.shape[0], 6), dtype=np.float32)
            chunk[:, :4] = mb
            chunk[:, 4] = ms
            chunk[:, 5] = float(cid)
            out_chunks.append(chunk)

    if not out_chunks:
        return np.zeros((0, 6), dtype=np.float32)
    merged = out_chunks[0] if len(out_chunks) == 1 else np.concatenate(out_chunks, axis=0)
    order = np.argsort(-merged[:, 4], kind="stable")
    return merged[order]


def coverage_aware_fuse(
    e1_dets: Sequence[Detection],
    e2_dets: Sequence[Detection],
    tiles: Sequence[TileSpec],
    selected_tile_indices: Sequence[int],
    cfg: FusionConfig,
    max_per_class: int | None = None,
) -> List[Detection]:
    """Fuse E1 global detections with E2 high-res tile detections without full global NMS."""
    e1_arr = (
        np.asarray([[d.x1, d.y1, d.x2, d.y2, d.score, float(d.cls_id)] for d in e1_dets], dtype=np.float32)
        if e1_dets
        else np.zeros((0, 6), dtype=np.float32)
    )
    if e2_dets:
        e2_arr = np.asarray([[d.x1, d.y1, d.x2, d.y2, d.score, float(d.cls_id)] for d in e2_dets], dtype=np.float32)
        e2_ti = np.asarray([d.tile_index for d in e2_dets], dtype=np.int32)
    else:
        e2_arr = np.zeros((0, 6), dtype=np.float32)
        e2_ti = np.zeros((0,), dtype=np.int32)

    boxes, scores, weights, cls_ids, src_ids = _prepare_weighted_arrays(
        e1_arr, e2_arr, e2_ti, tiles, selected_tile_indices, cfg
    )
    if boxes.shape[0] == 0:
        return []

    cap = cfg.max_per_class if max_per_class is None else max_per_class
    out_b: List[np.ndarray] = []
    out_s: List[np.ndarray] = []
    out_c: List[np.ndarray] = []
    out_src: List[np.ndarray] = []

    for cid in np.unique(cls_ids):
        mask = cls_ids == cid
        cb = boxes[mask]
        cs = scores[mask]
        cw = weights[mask]
        csrc = src_ids[mask]
        if cap > 0 and cb.shape[0] > cap:
            top_idx = np.argpartition(-(cs * cw), cap)[:cap]
            cb, cs, cw, csrc = cb[top_idx], cs[top_idx], cw[top_idx], csrc[top_idx]
        mb, ms, msrc = _merge_class_arrays(
            boxes=cb,
            raw_scores=cs,
            weights=cw,
            src_ids=csrc,
            cls_id=int(cid),
            iou_thresh=cfg.seam_iou_thresh,
            score_mode=cfg.score_mode,
        )
        if mb.shape[0] > 0:
            out_b.append(mb)
            out_s.append(ms)
            out_c.append(np.full((mb.shape[0],), int(cid), dtype=np.int32))
            out_src.append(msrc)

    if not out_b:
        return []
    all_b = np.concatenate(out_b, axis=0)
    all_s = np.concatenate(out_s, axis=0)
    all_c = np.concatenate(out_c, axis=0)
    all_src = np.concatenate(out_src, axis=0)
    order = np.argsort(-all_s, kind="stable")
    all_b, all_s, all_c, all_src = all_b[order], all_s[order], all_c[order], all_src[order]

    return [
        Detection(
            float(all_b[k, 0]),
            float(all_b[k, 1]),
            float(all_b[k, 2]),
            float(all_b[k, 3]),
            float(all_s[k]),
            int(all_c[k]),
            "fused" if all_src[k] == -1 else ("e1" if all_src[k] == 0 else "e2"),
            -1 if all_src[k] <= 0 else int(all_src[k] - 1),
        )
        for k in range(all_b.shape[0])
    ]
