#!/usr/bin/env python3
"""Zero-training error decomposition for BitScale-MoE routing & fusion on VisDrone dev_val.

Caches raw E1@640, E2@tile (all 9 tiles of 3x3 grid) detections once in RAM,
then evaluates fusion bugs, handoff/border penalties, K=1/2/4/6/9 budgets, and oracle routing in seconds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bitscale_moe.config import load_config
from bitscale_moe.fusion import Detection, FusionConfig, coverage_aware_fuse
from bitscale_moe.metrics import evaluate_detection_metrics
from bitscale_moe.routing import RouterConfig, route_tiles
from bitscale_moe.tiling import TileSpec, build_tile_grid, map_boxes_to_global
from bitscale_moe.trt_runtime import TrtEngineRunner, decode_batch_raw_to_tile_boxes, decode_onnx_outputs_single
from phase0_probe import _dets_to_arr, _gpu_crop_letterbox_batch, _gpu_upload_and_letterbox_scout, _load_yolo_gt


def _eval_cached(
    cache: list,
    num_classes: int,
    rcfg: RouterConfig,
    fcfg: FusionConfig,
    k_budget: int,
    oracle_mode: bool = False,
    neighbor_aware_feather: bool = False,
    score_mode: str = "max",
) -> dict:
    preds: Dict[int, np.ndarray] = {}
    gts: Dict[int, np.ndarray] = {}
    for item in cache:
        idx = item["idx"]
        ih, iw = item["ih"], item["iw"]
        tiles: List[TileSpec] = item["tiles"]
        e1_dets: List[Detection] = item["e1_dets"]
        e2_by_tile: Dict[int, List[Detection]] = item["e2_by_tile"]
        gt = item["gt"]
        gts[idx] = gt

        if k_budget == 9:
            sel = list(range(len(tiles)))
        elif oracle_mode:
            # Rank tiles by count of tiny/small GT centers inside tile
            t_counts = np.zeros(len(tiles), dtype=np.float32)
            if gt.size > 0:
                gw = gt[:, 2] - gt[:, 0]
                gh = gt[:, 3] - gt[:, 1]
                garea = gw * gh
                gcx = 0.5 * (gt[:, 0] + gt[:, 2])
                gcy = 0.5 * (gt[:, 1] + gt[:, 3])
                # Prioritize smaller GT objects (1 / sqrt(area))
                weight = 1.0 / np.maximum(np.sqrt(garea), 8.0)
                for ti, sp in enumerate(tiles):
                    m = (gcx >= sp.x1) & (gcx <= sp.x2) & (gcy >= sp.y1) & (gcy <= sp.y2)
                    t_counts[ti] = float(weight[m].sum())
            sel = [int(i) for i in np.argsort(-t_counts, kind="stable")[:k_budget]]
        else:
            b1 = np.asarray([[d.x1, d.y1, d.x2, d.y2] for d in e1_dets], dtype=np.float32) if e1_dets else np.zeros((0, 4), dtype=np.float32)
            s1 = np.asarray([d.score for d in e1_dets], dtype=np.float32) if e1_dets else np.zeros((0,), dtype=np.float32)
            dec = route_tiles(b1, s1, tiles, ih, iw, rcfg, k_budget=k_budget)
            sel = dec.selected_indices

        e2_sel: List[Detection] = []
        for ti in sel:
            e2_sel.extend(e2_by_tile.get(ti, []))

        if not neighbor_aware_feather and score_mode == "max":
            fused = coverage_aware_fuse(e1_dets, e2_sel, tiles, sel, fcfg)
        else:
            fused = _fuse_ablation(e1_dets, e2_sel, tiles, sel, fcfg, neighbor_aware_feather, score_mode)
        preds[idx] = _dets_to_arr(fused)
    return evaluate_detection_metrics(preds, gts, num_classes)


def _fuse_ablation(
    e1_dets: Sequence[Detection],
    e2_dets: Sequence[Detection],
    tiles: Sequence[TileSpec],
    selected_tile_indices: Sequence[int],
    cfg: FusionConfig,
    neighbor_aware_feather: bool,
    score_mode: str,
    max_per_class: int = 500,
) -> List[Detection]:
    sel_set = set(selected_tile_indices)
    sel_specs = [tiles[i] for i in selected_tile_indices]
    # Map grid (r, c) -> selected tile check for neighbor-aware feathering
    sel_rc = {(tiles[i].row, tiles[i].col) for i in sel_set}
    by_cls: Dict[int, List[Tuple[float, float, float, float, float, float, int]]] = {}

    for d in e1_dets:
        cx = 0.5 * (d.x1 + d.x2)
        cy = 0.5 * (d.y1 + d.y2)
        covered = any((s.x1 <= cx <= s.x2) and (s.y1 <= cy <= s.y2) for s in sel_specs)
        w = cfg.e1_tiny_penalty if (covered and d.size_geom < cfg.handoff_px) else 1.0
        by_cls.setdefault(d.cls_id, []).append((d.x1, d.y1, d.x2, d.y2, d.score, w, 0))

    for d in e2_dets:
        if d.tile_index not in sel_set:
            continue
        sp = tiles[d.tile_index]
        margin = max(1.0, cfg.ramp_margin_ratio * min(sp.width, sp.height))
        if neighbor_aware_feather:
            # Only feather toward borders shared with ANOTHER selected tile
            dists: List[float] = []
            cx = 0.5 * (d.x1 + d.x2)
            cy = 0.5 * (d.y1 + d.y2)
            if not sp.on_left_border and (sp.row, sp.col - 1) in sel_rc:
                dists.append(max(0.0, cx - sp.x1))
            if not sp.on_right_border and (sp.row, sp.col + 1) in sel_rc:
                dists.append(max(0.0, sp.x2 - cx))
            if not sp.on_top_border and (sp.row - 1, sp.col) in sel_rc:
                dists.append(max(0.0, cy - sp.y1))
            if not sp.on_bottom_border and (sp.row + 1, sp.col) in sel_rc:
                dists.append(max(0.0, sp.y2 - cy))
            dist = min(dists) if dists else float("inf")
        else:
            from bitscale_moe.tiling import interior_edge_distance
            dist = interior_edge_distance((d.x1, d.y1, d.x2, d.y2), sp)
        w_cov = float(min(1.0, max(cfg.min_edge_weight, dist / margin))) if np.isfinite(dist) else 1.0
        if d.size_geom >= cfg.handoff_px:
            w_cov *= cfg.e2_large_penalty
        by_cls.setdefault(d.cls_id, []).append((d.x1, d.y1, d.x2, d.y2, d.score, w_cov, d.tile_index + 1))

    merged_all: List[Detection] = []
    for cls_id, rows in by_cls.items():
        arr = np.asarray(rows, dtype=np.float32)
        if max_per_class > 0 and arr.shape[0] > max_per_class:
            top_idx = np.argpartition(-(arr[:, 4] * arr[:, 5]), max_per_class)[:max_per_class]
            arr = arr[top_idx]
        wscores = arr[:, 4] * arr[:, 5]
        order = np.argsort(-wscores, kind="stable")
        boxes = arr[order, :4]
        ws_sorted = wscores[order]
        rs_sorted = arr[order, 4]
        sid = arr[order, 6].astype(np.int32)
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        ix1 = np.maximum(x1[:, None], x1[None, :])
        iy1 = np.maximum(y1[:, None], y1[None, :])
        ix2 = np.minimum(x2[:, None], x2[None, :])
        iy2 = np.minimum(y2[:, None], y2[None, :])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        iou = inter / np.maximum(areas[:, None] + areas[None, :] - inter, 1e-8)
        valid_pair = (iou >= cfg.seam_iou_thresh) & (sid[:, None] != sid[None, :])
        assigned = np.zeros(len(boxes), dtype=bool)
        for i in range(len(boxes)):
            if assigned[i]:
                continue
            assigned[i] = True
            cands = np.flatnonzero(valid_pair[i] & (~assigned))
            seen = {int(sid[i])}
            members = [i]
            for j in cands:
                sj = int(sid[j])
                if sj not in seen:
                    seen.add(sj)
                    assigned[j] = True
                    members.append(int(j))
            if len(members) == 1:
                b = boxes[i]
                merged_all.append(Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(min(1.0, ws_sorted[i])), cls_id, "s", int(sid[i] - 1)))
            else:
                mw = ws_sorted[members]
                tot = float(mw.sum())
                mb = (boxes[members] * mw[:, None]).sum(axis=0) / max(tot, 1e-8)
                if score_mode == "wbf_boost":
                    # Soft consensus boost: 1 - prod(1 - p_k) capped slightly by 0.5x agreement
                    sc = float(min(1.0, 1.0 - np.prod(1.0 - np.clip(mw, 0.0, 0.99))))
                elif score_mode == "noisy_or_raw":
                    # Use raw score * (1 + 0.1*(len-1)) clamped
                    sc = float(min(1.0, float(rs_sorted[members].max()) * (1.0 + 0.08 * (len(members) - 1))))
                elif score_mode == "avg":
                    sc = float(min(1.0, mw.mean()))
                else:
                    sc = float(min(1.0, mw.max()))
                merged_all.append(Detection(float(mb[0]), float(mb[1]), float(mb[2]), float(mb[3]), sc, cls_id, "fused", -1))
    merged_all.sort(key=lambda d: d.score, reverse=True)
    return merged_all


def main() -> None:
    cfg = load_config(ROOT / "configs" / "visdrone_bitscale.yaml")
    val_imgs = ROOT / "data" / "visdrone" / "images" / "val"
    val_lbls = ROOT / "data" / "visdrone" / "labels" / "val"
    val_paths = sorted(p for p in val_imgs.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    r_e1 = TrtEngineRunner(ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_fp16.engine")
    r_b9 = TrtEngineRunner(ROOT / "engines" / "phase1" / "p1_e2_p2_b9_640_fp16.engine")

    print(f"[cache] Extracting E1@640 + E2(3x3 b=9) detections for {len(val_paths)} dev_val images...")
    cache = []
    idxs = list(range(cfg.grid.rows * cfg.grid.cols))
    conf_eval = 0.01
    for idx, ipath in enumerate(val_paths):
        im = cv2.imread(str(ipath))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        gt = _load_yolo_gt(val_lbls / ipath.relative_to(val_imgs).with_suffix(".txt"), iw, ih)
        tiles = build_tile_grid(ih, iw, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)
        img_t, scout_t, sc1, px1, py1 = _gpu_upload_and_letterbox_scout(im, cfg.grid.scout_size)
        raw1 = r_e1.infer_cuda(scout_t)[0].float().cpu().numpy()
        e1_dets = decode_onnx_outputs_single(raw1[0], (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw), conf_thresh=conf_eval, source="e1", max_det=1000)

        bt, meta = _gpu_crop_letterbox_batch(img_t, tiles, idxs, cfg.grid.tile_size, len(idxs))
        raw2 = r_b9.infer_cuda(bt)[0].float().cpu().numpy()
        pt = decode_batch_raw_to_tile_boxes(raw2, conf_thresh=conf_eval, input_hw=(cfg.grid.tile_size, cfg.grid.tile_size), max_det=500)
        e2_by_tile: Dict[int, List[Detection]] = {}
        for ti, dl, (sc, px, py, valid) in zip(idxs, pt, meta):
            if valid <= 0 or not dl:
                continue
            gb = map_boxes_to_global(np.stack([d[0] for d in dl], axis=0), tiles[ti], sc, px, py)
            e2_by_tile[ti] = [Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), s, c, "e2", ti) for (_, s, c), b in zip(dl, gb)]
        cache.append({"idx": idx, "ih": ih, "iw": iw, "tiles": tiles, "e1_dets": e1_dets, "e2_by_tile": e2_by_tile, "gt": gt})

    rcfg = RouterConfig(
        alpha_density=cfg.router.alpha_density,
        beta_uncertainty=cfg.router.beta_uncertainty,
        gamma_weak=cfg.router.gamma_weak,
        small_area_ratio=cfg.router.small_area_ratio,
        conf_low=cfg.router.conf_low,
        conf_high=cfg.router.conf_high,
        conformal_threshold=cfg.router.conformal_threshold,
        min_score_threshold=cfg.router.min_score_threshold,
        k_max=9,
    )
    base_f = FusionConfig(
        ramp_margin_ratio=cfg.fusion.ramp_margin_ratio,
        min_edge_weight=cfg.fusion.min_edge_weight,
        handoff_px=cfg.fusion.handoff_px,
        seam_iou_thresh=cfg.fusion.seam_iou_thresh,
    )

    exps = [
        ("baseline_K4_cur", 4, False, False, "max", base_f),
        ("K4_oracle_cur", 4, True, False, "max", base_f),
        ("K6_router_cur", 6, False, False, "max", base_f),
        ("K9_E1+All9_cur", 9, False, False, "max", base_f),
        ("K4_no_e2lg_pen", 4, False, False, "max", FusionConfig(0.12, 0.25, 32.0, 0.55, 0.75, 1.00)),
        ("K4_handoff64_1.0", 4, False, False, "max", FusionConfig(0.12, 0.25, 64.0, 0.55, 0.50, 1.00)),
        ("K4_nbr_feather", 4, False, True, "max", FusionConfig(0.12, 0.25, 64.0, 0.55, 0.75, 1.00)),
        ("K4_nbr_min06_noE2p", 4, False, True, "max", FusionConfig(0.12, 0.60, 64.0, 0.55, 0.75, 1.00)),
        ("K4_nbr_nofeath", 4, False, True, "max", FusionConfig(0.01, 1.00, 64.0, 0.55, 0.50, 1.00)),
        ("K4_nbr_wbf_boost", 4, False, True, "wbf_boost", FusionConfig(0.12, 0.50, 64.0, 0.55, 0.75, 1.00)),
        ("K4_nbr_noisy_or", 4, False, True, "noisy_or_raw", FusionConfig(0.12, 0.50, 64.0, 0.55, 0.75, 1.00)),
        ("K4_e1tinypen_0.3", 4, False, True, "noisy_or_raw", FusionConfig(0.12, 0.60, 64.0, 0.55, 0.30, 1.00)),
        ("K6_nbr_noisy_or", 6, False, True, "noisy_or_raw", FusionConfig(0.12, 0.60, 64.0, 0.55, 0.50, 1.00)),
        ("K9_nbr_noisy_or", 9, False, True, "noisy_or_raw", FusionConfig(0.12, 0.60, 64.0, 0.55, 0.50, 1.00)),
        ("K4_oracle_best", 4, True, True, "noisy_or_raw", FusionConfig(0.12, 0.60, 64.0, 0.55, 0.50, 1.00)),
    ]

    results = {}
    print(f"{'exp':20s} | {'mAP50':>7s} | {'mAP50_95':>8s} | {'AP50_vt':>7s} | {'AP50_t':>7s} | {'AP50_s':>7s} | {'AP50_m':>7s}")
    print("-" * 80)
    for name, k, orc, nf, sm, fc in exps:
        m = _eval_cached(cache, cfg.num_classes, rcfg, fc, k, oracle_mode=orc, neighbor_aware_feather=nf, score_mode=sm)
        results[name] = {kk: round(vv, 5) for kk, vv in m.items()}
        print(f"{name:20s} | {m['mAP50']:7.4f} | {m['mAP50_95']:8.4f} | {m['AP50_vt']:7.4f} | {m['AP50_t']:7.4f} | {m['AP50_s']:7.4f} | {m['AP50_m']:7.4f}")

    out_p = ROOT / "outputs" / "phase1" / "fusion_routing_diagnosis.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
