#!/usr/bin/env python3
"""Fair, unified Phase 1 evaluation: GPU-preprocess latency + dev_val accuracy for BitScale-MoE & baselines.

Reuses prebuilt TensorRT 10.x engines (FP16 / INT8-Entropy / INT8-MinMax / FgCal-PTQ / MP-INT8).
Uses identical GPU uint8 upload + GPU letterbox preprocess for every pipeline so latency comparisons are 100% fair.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bitscale_moe.config import load_config
from bitscale_moe.fusion import FusionConfig, coverage_aware_fuse_arrays
from bitscale_moe.metrics import evaluate_detection_metrics, summarize_latencies
from bitscale_moe.profiling import StageTimer
from bitscale_moe.routing import RouterConfig, route_tiles
from bitscale_moe.tiling import TileSpec, build_tile_grid
from bitscale_moe.trt_runtime import (
    TrtEngineRunner,
    decode_batch_raw_to_global_arrays,
    decode_onnx_outputs_array,
)
from phase0_probe import _gpu_crop_letterbox_batch, _gpu_upload_and_letterbox_scout, _load_yolo_gt


def _bench_single_gpu(
    runner: TrtEngineRunner,
    sample_imgs: List[np.ndarray],
    imgsz: int,
    conf_thresh: float = 0.01,
    max_det: int = 1000,
    warmup: int = 30,
    iters: int = 200,
) -> dict:
    timer = StageTimer(cuda_sync=True)
    for i in range(warmup + iters):
        im = sample_imgs[i % len(sample_imgs)]
        ih, iw = im.shape[:2]
        if i < warmup:
            _, t_in, _, _, _ = _gpu_upload_and_letterbox_scout(im, imgsz)
            _ = runner.infer_cuda(t_in)
            continue
        with timer.stage("total"):
            with timer.stage("preprocess"):
                _, t_in, sc, px, py = _gpu_upload_and_letterbox_scout(im, imgsz)
            with timer.stage("infer"):
                raw = runner.infer_cuda(t_in)[0].float().cpu().numpy()
            with timer.stage("decode"):
                _ = decode_onnx_outputs_array(raw[0], (imgsz, imgsz), sc, px, py, (ih, iw), conf_thresh=conf_thresh, max_det=max_det)
    return timer.summary()


def _bench_sahi_gpu(
    runner_b9: TrtEngineRunner,
    sample_imgs: List[np.ndarray],
    rows: int,
    cols: int,
    overlap: float,
    tile_size: int,
    fcfg: FusionConfig,
    conf_thresh: float = 0.01,
    max_det_e2: int = 500,
    warmup: int = 20,
    iters: int = 120,
) -> dict:
    timer = StageTimer(cuda_sync=True)
    idxs = list(range(rows * cols))
    empty_e1 = np.zeros((0, 6), dtype=np.float32)
    for i in range(warmup + iters):
        im = sample_imgs[i % len(sample_imgs)]
        ih, iw = im.shape[:2]
        tiles = build_tile_grid(ih, iw, rows, cols, overlap)
        if i < warmup:
            img_t, _, _, _, _ = _gpu_upload_and_letterbox_scout(im, tile_size)
            bt, _ = _gpu_crop_letterbox_batch(img_t, tiles, idxs, tile_size, len(idxs))
            _ = runner_b9.infer_cuda(bt)
            continue
        with timer.stage("total"):
            with timer.stage("preprocess"):
                t_u8 = torch.from_numpy(im).cuda(non_blocking=True)
                img_t = t_u8.flip(-1).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32).mul_(1.0 / 255.0)
            with timer.stage("crop_pack"):
                bt, meta = _gpu_crop_letterbox_batch(img_t, tiles, idxs, tile_size, len(idxs))
            with timer.stage("e2_tiny"):
                raw = runner_b9.infer_cuda(bt)[0].float().cpu().numpy()
            with timer.stage("decode_map"):
                e2_arr, e2_ti = decode_batch_raw_to_global_arrays(
                    raw, idxs, tiles, meta, conf_thresh=conf_thresh, input_hw=(tile_size, tile_size), max_det=max_det_e2
                )
            with timer.stage("fuse"):
                _ = coverage_aware_fuse_arrays(empty_e1, e2_arr, e2_ti, tiles, idxs, fcfg)
    return timer.summary()


def _bench_bitscale_gpu(
    r_e1: TrtEngineRunner,
    r_e2: TrtEngineRunner,
    sample_imgs: List[np.ndarray],
    rows: int,
    cols: int,
    overlap: float,
    tile_size: int,
    scout_size: int,
    k_budget: int,
    rcfg: RouterConfig,
    fcfg: FusionConfig,
    conf_thresh: float = 0.01,
    max_det_e1: int = 1000,
    max_det_e2: int = 500,
    warmup: int = 30,
    iters: int = 200,
) -> dict:
    timer = StageTimer(cuda_sync=True)
    empty_e2 = np.zeros((0, 6), dtype=np.float32)
    empty_ti = np.zeros((0,), dtype=np.int32)
    for i in range(warmup + iters):
        im = sample_imgs[i % len(sample_imgs)]
        ih, iw = im.shape[:2]
        tiles = build_tile_grid(ih, iw, rows, cols, overlap)
        if i < warmup:
            img_t, scout_t, sc1, px1, py1 = _gpu_upload_and_letterbox_scout(im, scout_size)
            _ = r_e1.infer_cuda(scout_t)
            bt, _ = _gpu_crop_letterbox_batch(img_t, tiles, list(range(k_budget)), tile_size, k_budget)
            _ = r_e2.infer_cuda(bt)
            continue
        with timer.stage("total"):
            with timer.stage("preprocess"):
                img_t, scout_t, sc1, px1, py1 = _gpu_upload_and_letterbox_scout(im, scout_size)
            with timer.stage("e1_scout"):
                raw1 = r_e1.infer_cuda(scout_t)[0].float().cpu().numpy()
                e1_arr = decode_onnx_outputs_array(raw1[0], (scout_size, scout_size), sc1, px1, py1, (ih, iw), conf_thresh=conf_thresh, max_det=max_det_e1)
            with timer.stage("route"):
                dec = route_tiles(e1_arr[:, :4], e1_arr[:, 4], tiles, ih, iw, rcfg, k_budget=k_budget)
            e2_arr, e2_ti = empty_e2, empty_ti
            if dec.selected_indices:
                with timer.stage("crop_pack"):
                    bt, meta = _gpu_crop_letterbox_batch(img_t, tiles, dec.selected_indices, tile_size, k_budget)
                with timer.stage("e2_tiny"):
                    raw2 = r_e2.infer_cuda(bt)[0].float().cpu().numpy()
                with timer.stage("decode_map"):
                    e2_arr, e2_ti = decode_batch_raw_to_global_arrays(
                        raw2, dec.selected_indices, tiles, meta, conf_thresh=conf_thresh, input_hw=(tile_size, tile_size), max_det=max_det_e2
                    )
            with timer.stage("fuse"):
                _ = coverage_aware_fuse_arrays(e1_arr, e2_arr, e2_ti, tiles, dec.selected_indices, fcfg)
    return timer.summary()


def eval_single_gpu_accuracy(
    runner: TrtEngineRunner,
    val_paths: List[Path],
    images_dir: Path,
    labels_dir: Path,
    num_classes: int,
    imgsz: int,
    conf_eval: float = 0.01,
    max_det: int = 1000,
) -> dict:
    """Evaluate single-scale engine using the exact same GPU bilinear letterbox as BitScale/SAHI."""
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
        preds[idx] = decode_onnx_outputs_array(raw[0], (imgsz, imgsz), sc, px, py, (ih, iw), conf_thresh=conf_eval, max_det=max_det)
    m = evaluate_detection_metrics(preds, gts, num_classes)
    return {k: round(v, 5) for k, v in m.items()}


def eval_sahi_accuracy(
    runner_b9: TrtEngineRunner,
    val_paths: List[Path],
    images_dir: Path,
    labels_dir: Path,
    cfg,
    fcfg: FusionConfig,
    conf_eval: float = 0.01,
) -> dict:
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
    m = evaluate_detection_metrics(preds, gts, cfg.num_classes)
    return {k: round(v, 5) for k, v in m.items()}


def eval_bitscale_accuracy(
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
) -> dict:
    preds: Dict[int, np.ndarray] = {}
    gts: Dict[int, np.ndarray] = {}
    k_used: List[int] = []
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
        e1_arr = decode_onnx_outputs_array(raw1[0], (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw), conf_thresh=conf_eval, max_det=1000)
        dec = route_tiles(e1_arr[:, :4], e1_arr[:, 4], tiles, ih, iw, rcfg, k_budget=k_budget)
        k_used.append(len(dec.selected_indices))
        e2_arr, e2_ti = empty_e2, empty_ti
        if dec.selected_indices:
            bt, meta = _gpu_crop_letterbox_batch(img_t, tiles, dec.selected_indices, cfg.grid.tile_size, k_budget)
            raw2 = r_e2.infer_cuda(bt)[0].float().cpu().numpy()
            e2_arr, e2_ti = decode_batch_raw_to_global_arrays(
                raw2, dec.selected_indices, tiles, meta, conf_thresh=conf_eval, input_hw=(cfg.grid.tile_size, cfg.grid.tile_size), max_det=500
            )
        preds[idx] = coverage_aware_fuse_arrays(e1_arr, e2_arr, e2_ti, tiles, dec.selected_indices, fcfg)
    m = evaluate_detection_metrics(preds, gts, cfg.num_classes)
    m["avg_k_used"] = float(np.mean(k_used)) if k_used else 0.0
    return {k: round(v, 5) for k, v in m.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--e1-engine", type=Path, required=True)
    ap.add_argument("--e1-label", type=str, default="e1")
    ap.add_argument("--e2-b1-engine", type=Path, default=None)
    ap.add_argument("--e2-b2-engine", type=Path, default=None)
    ap.add_argument("--e2-b4-engine", type=Path, default=None)
    ap.add_argument("--e2-b9-engine", type=Path, default=None)
    ap.add_argument("--e2-1280-engine", type=Path, default=None)
    ap.add_argument("--val-images", type=Path, required=True)
    ap.add_argument("--val-labels", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--conf-eval", type=float, default=0.01)
    ap.add_argument("--bench-conf", type=float, default=None, help="Confidence threshold for latency timing (defaults to --conf-eval for exact parity).")
    ap.add_argument("--eval-baselines", action="store_true", help="Also compute dev_val accuracy for E2@1280 and SAHI.")
    ap.add_argument("--e2-label", type=str, default="fp16", help="Label for E2 expert engines (used in cross-precision runs).")
    ap.add_argument("--e2-1280-label", type=str, default="e2_p2_1280", help="JSON key for the 1280 baseline (e.g. e2_tile_1280 vs e2_p2_1280).")
    args = ap.parse_args()
    bench_conf = args.conf_eval if args.bench_conf is None else args.bench_conf

    cfg = load_config(args.config)
    val_paths = sorted(p for p in args.val_images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    sample_imgs = [cv2.imread(str(p)) for p in val_paths[:60]]
    sample_imgs = [im for im in sample_imgs if im is not None]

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

    r_e1 = TrtEngineRunner(args.e1_engine)
    out: dict = {"e1_label": args.e1_label, "e2_label": args.e2_label, "e1_engine": str(args.e1_engine), "conf_eval": args.conf_eval, "bench_conf": bench_conf, "runs": {}}

    print(f"[eval] Benchmarking fair GPU-preproc E1 ({args.e1_label}, conf_eval={args.conf_eval}, bench_conf={bench_conf})")
    e1_lat = _bench_single_gpu(r_e1, sample_imgs, cfg.grid.scout_size, conf_thresh=bench_conf, max_det=1000)
    out["runs"]["e1_640"] = {"latency_ms": e1_lat}

    if args.e2_1280_engine and args.e2_1280_engine.exists():
        r_1280 = TrtEngineRunner(args.e2_1280_engine)
        e1280_entry: dict = {"latency_ms": _bench_single_gpu(r_1280, sample_imgs, 1280, conf_thresh=bench_conf, max_det=1000)}
        if args.eval_baselines:
            m1280 = eval_single_gpu_accuracy(r_1280, val_paths, args.val_images, args.val_labels, cfg.num_classes, imgsz=1280, conf_eval=args.conf_eval, max_det=1000)
            e1280_entry["metrics"] = m1280
            print(f"  [{args.e2_1280_label}] mAP50={m1280['mAP50']:.4f} mAP50_95={m1280['mAP50_95']:.4f} AP50_vt={m1280['AP50_vt']:.4f} AP50_t={m1280['AP50_t']:.4f} p50={e1280_entry['latency_ms']['total']['p50_ms']:.2f}ms fps={e1280_entry['latency_ms']['total']['fps']:.1f}")
        out["runs"][args.e2_1280_label] = e1280_entry

    if args.e2_b9_engine and args.e2_b9_engine.exists():
        r_b9 = TrtEngineRunner(args.e2_b9_engine)
        n_tiles = cfg.grid.rows * cfg.grid.cols
        sahi_key = f"sahi_{cfg.grid.rows}x{cfg.grid.cols}_b{n_tiles}"
        sahi_entry: dict = {"latency_ms": _bench_sahi_gpu(r_b9, sample_imgs, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap, cfg.grid.tile_size, fcfg, conf_thresh=bench_conf, max_det_e2=500)}
        if args.eval_baselines:
            msahi = eval_sahi_accuracy(r_b9, val_paths, args.val_images, args.val_labels, cfg, fcfg, conf_eval=args.conf_eval)
            sahi_entry["metrics"] = msahi
            print(f"  [SAHI {cfg.grid.rows}x{cfg.grid.cols} b={n_tiles}] mAP50={msahi['mAP50']:.4f} mAP50_95={msahi['mAP50_95']:.4f} AP50_vt={msahi['AP50_vt']:.4f} AP50_t={msahi['AP50_t']:.4f} p50={sahi_entry['latency_ms']['total']['p50_ms']:.2f}ms fps={sahi_entry['latency_ms']['total']['fps']:.1f}")
        out["runs"][sahi_key] = sahi_entry

    for kb, ep in ((1, args.e2_b1_engine), (2, args.e2_b2_engine), (4, args.e2_b4_engine)):
        if ep is None or not ep.exists():
            continue
        r_ek = TrtEngineRunner(ep)
        lat = _bench_bitscale_gpu(r_e1, r_ek, sample_imgs, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap, cfg.grid.tile_size, cfg.grid.scout_size, kb, rcfg, fcfg, conf_thresh=bench_conf, max_det_e1=1000, max_det_e2=500)
        acc = eval_bitscale_accuracy(r_e1, r_ek, val_paths, args.val_images, args.val_labels, cfg, kb, rcfg, fcfg, conf_eval=args.conf_eval)
        out["runs"][f"bitscale_k{kb}"] = {"metrics": acc, "latency_ms": lat}
        print(f"  [BitScale K={kb} | {args.e1_label} x {args.e2_label}] mAP50={acc['mAP50']:.4f} mAP50_95={acc['mAP50_95']:.4f} AP50_vt={acc['AP50_vt']:.4f} AP50_t={acc['AP50_t']:.4f} p50={lat['total']['p50_ms']:.2f}ms fps={lat['total']['fps']:.1f}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {args.out_json}")


if __name__ == "__main__":
    main()
