#!/usr/bin/env python3
"""Export standardized per-image prediction + GT .npz caches for paired COCO bootstrap & multi-seed eval.

Outputs <out-npz> compatible with scripts/eval_3seed_bootstrap.py:
  - pred_<idx>: float32 [N, 6] (x1, y1, x2, y2, score, cls_id)
  - gt_<idx>:   float32 [M, 5] (x1, y1, x2, y2, cls_id)

Guards against accidental sealed-test evaluation unless --allow-sealed-test is explicitly set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bitscale_moe.config import load_config
from bitscale_moe.fusion import FusionConfig, coverage_aware_fuse_arrays
from bitscale_moe.metrics import evaluate_detection_metrics
from bitscale_moe.routing import RouterConfig, route_tiles
from bitscale_moe.tiling import build_tile_grid
from bitscale_moe.trt_runtime import (
    TrtEngineRunner,
    decode_batch_raw_to_global_arrays,
    decode_onnx_outputs_array,
)
from eval_3seed_bootstrap import save_pred_cache
from phase0_probe import _gpu_crop_letterbox_batch, _gpu_upload_and_letterbox_scout, _load_yolo_gt


def _assert_not_sealed_test(images_dir: Path, allow_sealed_test: bool) -> None:
    norm = str(images_dir).replace("\\", "/").rstrip("/")
    is_test = norm.endswith("/test") or "/test/" in norm or norm.endswith("/test-dev") or "/test-dev/" in norm
    if is_test and not allow_sealed_test:
        raise RuntimeError(
            f"Refusing to evaluate sealed test split ({images_dir}) without --allow-sealed-test!"
        )


def _list_images(images_dir: Path) -> List[Path]:
    return sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def run_single_engine_preds(
    runner: TrtEngineRunner,
    val_paths: List[Path],
    images_dir: Path,
    labels_dir: Path,
    imgsz: int,
    conf_eval: float = 0.01,
    max_det: int = 1000,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    preds: Dict[int, np.ndarray] = {}
    gts: Dict[int, np.ndarray] = {}
    for idx, ipath in enumerate(val_paths):
        im = cv2.imread(str(ipath))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        gts[idx] = _load_yolo_gt(labels_dir / ipath.relative_to(images_dir).with_suffix(".txt"), iw, ih)
        _, t_in, sc, px, py = _gpu_upload_and_letterbox_scout(im, imgsz)
        raw = runner.infer_cuda(t_in)[0].float().cpu().numpy()
        preds[idx] = decode_onnx_outputs_array(
            raw[0], (imgsz, imgsz), sc, px, py, (ih, iw), conf_thresh=conf_eval, max_det=max_det
        )
    return preds, gts


def run_sahi_preds(
    runner_b9: TrtEngineRunner,
    val_paths: List[Path],
    images_dir: Path,
    labels_dir: Path,
    cfg,
    fcfg: FusionConfig,
    conf_eval: float = 0.01,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    preds: Dict[int, np.ndarray] = {}
    gts: Dict[int, np.ndarray] = {}
    idxs = list(range(cfg.grid.rows * cfg.grid.cols))
    empty_e1 = np.zeros((0, 6), dtype=np.float32)
    for idx, ipath in enumerate(val_paths):
        im = cv2.imread(str(ipath))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        gts[idx] = _load_yolo_gt(labels_dir / ipath.relative_to(images_dir).with_suffix(".txt"), iw, ih)
        tiles = build_tile_grid(ih, iw, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)
        t_u8 = torch.from_numpy(im).cuda(non_blocking=True)
        img_t = t_u8.flip(-1).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32).mul_(1.0 / 255.0)
        bt, meta = _gpu_crop_letterbox_batch(img_t, tiles, idxs, cfg.grid.tile_size, len(idxs))
        raw = runner_b9.infer_cuda(bt)[0].float().cpu().numpy()
        e2_arr, e2_ti = decode_batch_raw_to_global_arrays(
            raw, idxs, tiles, meta, conf_thresh=conf_eval, input_hw=(cfg.grid.tile_size, cfg.grid.tile_size), max_det=500
        )
        preds[idx] = coverage_aware_fuse_arrays(empty_e1, e2_arr, e2_ti, tiles, idxs, fcfg)
    return preds, gts


def run_bitscale_preds(
    r_e1: TrtEngineRunner,
    r_e2: TrtEngineRunner,
    val_paths: List[Path],
    images_dir: Path,
    labels_dir: Path,
    cfg,
    k_budget: int,
    rcfg: RouterConfig,
    fcfg: FusionConfig,
    conf_eval: float = 0.01,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, List[int]]]:
    preds: Dict[int, np.ndarray] = {}
    gts: Dict[int, np.ndarray] = {}
    routed: Dict[int, List[int]] = {}
    empty_e2 = np.zeros((0, 6), dtype=np.float32)
    empty_ti = np.zeros((0,), dtype=np.int32)
    for idx, ipath in enumerate(val_paths):
        im = cv2.imread(str(ipath))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        gts[idx] = _load_yolo_gt(labels_dir / ipath.relative_to(images_dir).with_suffix(".txt"), iw, ih)
        tiles = build_tile_grid(ih, iw, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)
        img_t, scout_t, sc1, px1, py1 = _gpu_upload_and_letterbox_scout(im, cfg.grid.scout_size)
        raw1 = r_e1.infer_cuda(scout_t)[0].float().cpu().numpy()
        e1_arr = decode_onnx_outputs_array(
            raw1[0], (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw),
            conf_thresh=conf_eval, max_det=1000,
        )
        dec = route_tiles(e1_arr[:, :4], e1_arr[:, 4], tiles, ih, iw, rcfg, k_budget=k_budget)
        routed[idx] = list(dec.selected_indices)
        e2_arr, e2_ti = empty_e2, empty_ti
        if dec.selected_indices:
            bt, meta = _gpu_crop_letterbox_batch(img_t, tiles, dec.selected_indices, cfg.grid.tile_size, k_budget)
            raw2 = r_e2.infer_cuda(bt)[0].float().cpu().numpy()
            e2_arr, e2_ti = decode_batch_raw_to_global_arrays(
                raw2, dec.selected_indices, tiles, meta, conf_thresh=conf_eval,
                input_hw=(cfg.grid.tile_size, cfg.grid.tile_size), max_det=500,
            )
        preds[idx] = coverage_aware_fuse_arrays(e1_arr, e2_arr, e2_ti, tiles, dec.selected_indices, fcfg)
    return preds, gts, routed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, choices=("single", "sahi", "bitscale"), required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--labels-dir", type=Path, required=True)
    ap.add_argument("--e1-engine", type=Path, default=None, help="Engine for single mode or BitScale E1.")
    ap.add_argument("--e2-engine", type=Path, default=None, help="Engine for SAHI (B=rows*cols) or BitScale E2 (B=k_budget).")
    ap.add_argument("--imgsz", type=int, default=640, help="Input resolution for single mode.")
    ap.add_argument("--k-budget", type=int, default=4, help="K budget for bitscale mode.")
    ap.add_argument("--conf-eval", type=float, default=0.01)
    ap.add_argument("--out-npz", type=Path, required=True)
    ap.add_argument("--out-metrics-json", type=Path, default=None)
    ap.add_argument("--allow-sealed-test", action="store_true")
    args = ap.parse_args()

    _assert_not_sealed_test(args.images_dir, args.allow_sealed_test)
    cfg = load_config(args.config)
    val_paths = _list_images(args.images_dir)
    if not val_paths:
        raise FileNotFoundError(f"No images found in {args.images_dir}")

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

    extra: dict = {}
    if args.mode == "single":
        if args.e1_engine is None:
            raise ValueError("--e1-engine is required for mode=single")
        r1 = TrtEngineRunner(args.e1_engine)
        preds, gts = run_single_engine_preds(r1, val_paths, args.images_dir, args.labels_dir, args.imgsz, args.conf_eval)
    elif args.mode == "sahi":
        if args.e2_engine is None:
            raise ValueError("--e2-engine (B=rows*cols) is required for mode=sahi")
        r2 = TrtEngineRunner(args.e2_engine)
        preds, gts = run_sahi_preds(r2, val_paths, args.images_dir, args.labels_dir, cfg, fcfg, args.conf_eval)
    else:
        if args.e1_engine is None or args.e2_engine is None:
            raise ValueError("--e1-engine and --e2-engine are required for mode=bitscale")
        r1 = TrtEngineRunner(args.e1_engine)
        r2 = TrtEngineRunner(args.e2_engine)
        preds, gts, routed = run_bitscale_preds(
            r1, r2, val_paths, args.images_dir, args.labels_dir, cfg, args.k_budget, rcfg, fcfg, args.conf_eval
        )
        extra["avg_k_used"] = round(float(np.mean([len(v) for v in routed.values()])), 5) if routed else 0.0

    save_pred_cache(args.out_npz, preds, gts)
    m = evaluate_detection_metrics(preds, gts, cfg.num_classes)
    m_round = {k: round(v, 5) for k, v in m.items()}
    m_round.update(extra)
    print(f"[export_preds_npz] {args.out_npz.name}: mAP50={m_round['mAP50']:.5f} mAP50_95={m_round['mAP50_95']:.5f} AP50_vt={m_round['AP50_vt']:.5f} AP50_t={m_round['AP50_t']:.5f}")
    if args.out_metrics_json is not None:
        args.out_metrics_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": args.mode,
            "images_dir": str(args.images_dir),
            "n_images": len(gts),
            "conf_eval": args.conf_eval,
            "e1_engine": str(args.e1_engine) if args.e1_engine else None,
            "e2_engine": str(args.e2_engine) if args.e2_engine else None,
            "out_npz": str(args.out_npz),
            "metrics": m_round,
        }
        args.out_metrics_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
