#!/usr/bin/env python3
"""End-to-end BitScale-MoE evaluation (supports Elastic-K trace, degradations, and stage timing)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bitscale_moe.config import load_config
from bitscale_moe.degradations import apply_degradation
from bitscale_moe.detectors import load_ultralytics_model, predict_detections
from bitscale_moe.elastic_k import ElasticKConfig, ElasticKController
from bitscale_moe.fusion import Detection, FusionConfig, coverage_aware_fuse
from bitscale_moe.metrics import evaluate_detection_metrics
from bitscale_moe.profiling import StageTimer
from bitscale_moe.routing import RouterConfig, route_tiles
from bitscale_moe.tiling import build_tile_grid, extract_tile_batch, map_boxes_to_global


def _load_yolo_gt(label_path: Path, img_w: int, img_h: int) -> np.ndarray:
    if not label_path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    for ln in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        cls_id, xc, yc, w, h = int(float(parts[0])), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        x1 = (xc - 0.5 * w) * img_w
        y1 = (yc - 0.5 * h) * img_h
        x2 = (xc + 0.5 * w) * img_w
        y2 = (yc + 0.5 * h) * img_h
        rows.append([x1, y1, x2, y2, float(cls_id)])
    return np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)


def _dets_to_array(dets: List[Detection]) -> np.ndarray:
    if not dets:
        return np.zeros((0, 6), dtype=np.float32)
    return np.asarray([[d.x1, d.y1, d.x2, d.y2, d.score, float(d.cls_id)] for d in dets], dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--e1-weights", type=Path, required=True)
    ap.add_argument("--e2-weights", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--labels-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "eval_e2e")
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--elastic-k", action="store_true")
    ap.add_argument("--fixed-k", type=int, default=None)
    ap.add_argument("--degradation", type=str, default=None)
    ap.add_argument("--severity", type=int, default=1)
    ap.add_argument("--max-images", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    e1 = load_ultralytics_model(str(args.e1_weights))
    e2 = load_ultralytics_model(str(args.e2_weights))

    img_paths = sorted(p for p in args.images_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if args.max_images > 0:
        img_paths = img_paths[: args.max_images]

    rcfg = RouterConfig(
        alpha_density=cfg.router.alpha_density,
        beta_uncertainty=cfg.router.beta_uncertainty,
        gamma_weak=cfg.router.gamma_weak,
        small_area_ratio=cfg.router.small_area_ratio,
        conf_low=cfg.router.conf_low,
        conf_high=cfg.router.conf_high,
        conformal_threshold=cfg.router.conformal_threshold,
        min_score_threshold=cfg.router.min_score_threshold,
        k_max=cfg.router.k_max,
    )
    fcfg = FusionConfig(
        ramp_margin_ratio=cfg.fusion.ramp_margin_ratio,
        min_edge_weight=cfg.fusion.min_edge_weight,
        handoff_px=cfg.fusion.handoff_px,
        seam_iou_thresh=cfg.fusion.seam_iou_thresh,
        e1_tiny_penalty=cfg.fusion.e1_tiny_penalty,
        e2_large_penalty=cfg.fusion.e2_large_penalty,
    )
    ctrl = ElasticKController(
        ElasticKConfig(
            levels=cfg.elastic.levels,
            ema_alpha=cfg.elastic.ema_alpha,
            thresholds=cfg.elastic.thresholds,
            hysteresis=cfg.elastic.hysteresis,
            min_dwell_frames=cfg.elastic.min_dwell_frames,
        )
    )
    timer = StageTimer(cuda_sync=(args.device != "cpu"))
    preds_by_img: Dict[int, np.ndarray] = {}
    gts_by_img: Dict[int, np.ndarray] = {}
    trace_rows: List[dict] = []

    for idx, ipath in enumerate(img_paths):
        img = cv2.imread(str(ipath))
        if img is None:
            continue
        if args.degradation:
            img = apply_degradation(img, args.degradation, severity=args.severity, seed=cfg.seed + idx)
        ih, iw = img.shape[:2]
        tiles = build_tile_grid(ih, iw, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)
        gt = _load_yolo_gt(args.labels_dir / ipath.relative_to(args.images_dir).with_suffix(".txt"), iw, ih)
        gts_by_img[idx] = gt

        with timer.stage("total"):
            with timer.stage("e1_scout"):
                e1_dets = predict_detections(e1, [img], imgsz=cfg.grid.scout_size, conf=cfg.router.conf_low, device=args.device, source="e1")[0]

            with timer.stage("route"):
                boxes = np.asarray([[d.x1, d.y1, d.x2, d.y2] for d in e1_dets], dtype=np.float32) if e1_dets else np.zeros((0, 4), dtype=np.float32)
                scores = np.asarray([d.score for d in e1_dets], dtype=np.float32) if e1_dets else np.zeros((0,), dtype=np.float32)
                k_now = ctrl.current_k if args.elastic_k else (args.fixed_k if args.fixed_k is not None else cfg.router.k_default)
                dec = route_tiles(boxes, scores, tiles, ih, iw, rcfg, k_budget=k_now, top_m_complexity=cfg.elastic.top_m_tiles)
                if args.elastic_k:
                    k_next = ctrl.step(dec.complexity_signal)
                else:
                    k_next = k_now

            e2_dets_global: List[Detection] = []
            if dec.selected_indices:
                with timer.stage("crop_pack"):
                    batch, meta = extract_tile_batch(img, tiles, dec.selected_indices, out_size=cfg.grid.tile_size)
                with timer.stage("e2_tiny"):
                    tile_imgs = [batch[bi] for bi in range(len(dec.selected_indices))]
                    per_tile = predict_detections(
                        e2, tile_imgs, imgsz=cfg.grid.tile_size, conf=cfg.router.conf_low,
                        device=args.device, source="e2", tile_indices=dec.selected_indices,
                    )
                for ti, dets, (sc, px, py, valid) in zip(dec.selected_indices, per_tile, meta):
                    if valid <= 0.0 or not dets:
                        continue
                    raw_b = np.asarray([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=np.float32)
                    gb = map_boxes_to_global(raw_b, tiles[ti], sc, px, py)
                    for d, b in zip(dets, gb):
                        e2_dets_global.append(Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), d.score, d.cls_id, "e2", ti))

            with timer.stage("fuse"):
                fused = coverage_aware_fuse(e1_dets, e2_dets_global, tiles, dec.selected_indices, fcfg)

        preds_by_img[idx] = _dets_to_array(fused)
        trace_rows.append(
            {
                "frame_idx": idx,
                "image": ipath.name,
                "gt_count": int(gt.shape[0]),
                "complexity_signal": round(dec.complexity_signal, 4),
                "k_used": len(dec.selected_indices),
                "k_budget_next": k_next,
                "total_ms": round(timer.records["total"][-1], 3),
            }
        )

    metrics = evaluate_detection_metrics(preds_by_img, gts_by_img, cfg.num_classes)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "config": str(args.config),
        "num_images": len(gts_by_img),
        "elastic_k": args.elastic_k,
        "degradation": args.degradation,
        "severity": args.severity if args.degradation else 0,
        "metrics": metrics,
        "latency_ms": timer.summary(),
    }
    (args.out_dir / "eval_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if trace_rows:
        with (args.out_dir / "elastic_k_trace.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
            w.writeheader()
            w.writerows(trace_rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
