#!/usr/bin/env python3
"""Phase 0 Go/No-Go falsification probe.

Supports:
  - --synthetic-dry-run : 0-GPU CPU orchestration sanity check (no real mAP/FPS).
  - --run-h1            : Real TensorRT FP16 vs INT8 (Entropy/MinMax) drop on VisDrone dev_val.
  - --run-h2            : Real TensorRT E2E stage latency breakdown & speedup vs SAHI / P2@1280.
  - --all               : Run H1 + H2 and emit Go/No-Go decision JSON + CSVs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bitscale_moe.config import load_config
from bitscale_moe.fusion import Detection, FusionConfig, coverage_aware_fuse
from bitscale_moe.metrics import evaluate_detection_metrics, summarize_latencies
from bitscale_moe.profiling import StageTimer
from bitscale_moe.routing import RouterConfig, route_tiles
from bitscale_moe.tiling import TileSpec, build_tile_grid, extract_tile_batch, map_boxes_to_global


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def collect_env() -> dict:
    info: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = str(torch.version.cuda)
            props = torch.cuda.get_device_properties(0)
            info["vram_gib"] = round(props.total_memory / (1024 ** 3), 2)
    except Exception as exc:
        info["torch_error"] = str(exc)
    for pkg in ("ultralytics", "tensorrt", "onnx", "onnxruntime"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "ok")
        except Exception:
            info[pkg] = "missing"
    return info


def _load_yolo_gt(label_path: Path, img_w: int, img_h: int) -> np.ndarray:
    if not label_path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    for ln in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        cls_id, xc, yc, w, h = int(float(parts[0])), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        rows.append([(xc - 0.5 * w) * img_w, (yc - 0.5 * h) * img_h, (xc + 0.5 * w) * img_w, (yc + 0.5 * h) * img_h, float(cls_id)])
    return np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)


def _dets_to_arr(dets: List[Detection]) -> np.ndarray:
    if not dets:
        return np.zeros((0, 6), dtype=np.float32)
    return np.asarray([[d.x1, d.y1, d.x2, d.y2, d.score, float(d.cls_id)] for d in dets], dtype=np.float32)


def _load_calib_manifest(manifest_path: Path, limit: int = 500) -> List[Path]:
    lines = [ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    paths = [Path(ln) for ln in lines[:limit] if Path(ln).exists()]
    if not paths:
        raise FileNotFoundError(f"No valid images found in calibration manifest {manifest_path}")
    return paths


def _gpu_upload_and_letterbox_scout(
    img_bgr_u8: np.ndarray,
    scout_size: int = 640,
    pad_val: float = 114.0 / 255.0,
) -> Tuple[torch.Tensor, torch.Tensor, float, float, float]:
    """Upload uint8 BGR once to CUDA, flip/normalize on GPU, and letterbox E1 scout tensor."""
    ih, iw = img_bgr_u8.shape[:2]
    t_u8 = torch.from_numpy(img_bgr_u8).cuda(non_blocking=True)
    # [H, W, 3] BGR uint8 -> [1, 3, H, W] RGB float32 on GPU (no slow CPU copy/flip)
    img_t = t_u8.flip(-1).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32).mul_(1.0 / 255.0)
    scale = min(scout_size / max(iw, 1), scout_size / max(ih, 1))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = F.interpolate(img_t, size=(nh, nw), mode="bilinear", align_corners=False)
    px = (scout_size - nw) // 2
    py = (scout_size - nh) // 2
    scout = torch.full((1, 3, scout_size, scout_size), pad_val, dtype=torch.float32, device="cuda")
    scout[:, :, py : py + nh, px : px + nw] = resized
    return img_t, scout, float(scale), float(px), float(py)


def _gpu_crop_letterbox_batch(
    img_cuda_nchw: torch.Tensor,  # [1, 3, H, W] float32 in [0, 1]
    tiles: List[TileSpec],
    selected_indices: List[int],
    out_size: int,
    pad_to_k: int,
    pad_val: float = 114.0 / 255.0,
) -> Tuple[torch.Tensor, List[Tuple[float, float, float, float]]]:
    """Zero-CPU-copy GPU crop + bilinear letterbox into static [pad_to_k, 3, out_size, out_size]."""
    batch = torch.full((pad_to_k, 3, out_size, out_size), pad_val, dtype=img_cuda_nchw.dtype, device=img_cuda_nchw.device)
    meta: List[Tuple[float, float, float, float]] = []
    for bi, ti in enumerate(selected_indices):
        sp = tiles[ti]
        crop = img_cuda_nchw[:, :, sp.y1 : sp.y2, sp.x1 : sp.x2]
        ch, cw = sp.height, sp.width
        scale = min(out_size / max(cw, 1), out_size / max(ch, 1))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        resized = F.interpolate(crop, size=(nh, nw), mode="bilinear", align_corners=False)
        px = (out_size - nw) // 2
        py = (out_size - nh) // 2
        batch[bi : bi + 1, :, py : py + nh, px : px + nw] = resized
        meta.append((float(scale), float(px), float(py), 1.0))
    while len(meta) < pad_to_k:
        meta.append((1.0, 0.0, 0.0, 0.0))
    return batch, meta


def eval_single_engine_on_val(
    engine_path: Path,
    img_paths: List[Path],
    labels_dir: Path,
    images_dir: Path,
    num_classes: int,
    imgsz: int,
    conf_thresh: float = 0.001,
    mode: str = "auto",
) -> Tuple[dict, dict, str]:
    from bitscale_moe.trt_runtime import TrtEngineRunner, decode_onnx_outputs_single, preprocess_bgr_to_nchw

    runner = TrtEngineRunner(engine_path)
    preds: Dict[int, np.ndarray] = {}
    gts: Dict[int, np.ndarray] = {}
    lats: List[float] = []
    out_shape_str = ""
    for idx, ipath in enumerate(img_paths):
        img = cv2.imread(str(ipath))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        gts[idx] = _load_yolo_gt(labels_dir / ipath.relative_to(images_dir).with_suffix(".txt"), iw, ih)
        x_np, sc, px, py = preprocess_bgr_to_nchw(img, out_hw=(imgsz, imgsz))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw_outs = runner.infer_numpy(x_np)
        torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)
        raw0 = raw_outs[0]
        if not out_shape_str:
            out_shape_str = str(list(raw0.shape))
        dets = decode_onnx_outputs_single(
            raw0[0],
            input_hw=(imgsz, imgsz),
            scale=sc,
            pad_x=px,
            pad_y=py,
            orig_hw=(ih, iw),
            conf_thresh=conf_thresh,
            mode=mode,
            source="single",
            max_det=1000,
        )
        preds[idx] = _dets_to_arr(dets)
    metrics = evaluate_detection_metrics(preds, gts, num_classes)
    return metrics, summarize_latencies(lats), out_shape_str


def run_h1_probe(args, cfg, out_dir: Path, state: dict) -> dict:
    from bitscale_moe.trt_runtime import build_trt_engine, export_ultralytics_static_onnx

    images_dir = args.val_images
    labels_dir = args.val_labels
    img_paths = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if args.max_val_images > 0:
        img_paths = img_paths[: args.max_val_images]
    calib_imgs = _load_calib_manifest(args.calib_manifest, limit=int(cfg.extra.get("probe", {}).get("calib_samples", 500)))
    engines_dir = ROOT / "engines" / "phase0"
    engines_dir.mkdir(parents=True, exist_ok=True)

    targets: List[Tuple[str, Path, int]] = []
    if args.e1_weights and args.e1_weights.exists():
        targets.append(("e1_yolo26n", args.e1_weights, 640))
    if args.e2_weights and args.e2_weights.exists():
        targets.append(("e2_yolo26n_p2", args.e2_weights, 640))
    if args.rtdetr_weights and args.rtdetr_weights.exists():
        targets.append(("rtdetr_l", args.rtdetr_weights, 640))

    if not targets:
        raise ValueError("H1 requires at least one of --e1-weights, --e2-weights, --rtdetr-weights.")

    h1_results: dict = state.get("h1_int8_drop") or {}
    for tag, wpath, imgsz in targets:
        print(f"\n=== [H1] Exporting & benchmarking {tag} ({wpath.name}, imgsz={imgsz}) ===")
        onnx_path = engines_dir / f"{tag}_b1_{imgsz}.onnx"
        if not onnx_path.exists():
            audit = export_ultralytics_static_onnx(wpath, onnx_path, imgsz=imgsz, batch=1, opset=17, simplify=True, nms=False)
            print("  ONNX audit:", {k: audit[k] for k in ("input_shape", "output_shapes", "num_nodes", "forbidden_ops")})
        else:
            audit = {"onnx_path": str(onnx_path), "reused": True}

        tag_entry: dict = {"weights": str(wpath), "onnx_audit": audit, "variants": {}}
        mode = "auto"

        for label, prec, calib in (
            ("fp16", "fp16", None),
            ("int8_entropy", "int8", "entropy"),
            ("int8_minmax", "int8", "minmax"),
        ):
            eng = engines_dir / f"{tag}_b1_{imgsz}_{label}.engine"
            if not eng.exists():
                t0 = time.perf_counter()
                build_trt_engine(
                    onnx_path,
                    eng,
                    precision=prec,
                    calib_images=calib_imgs if prec == "int8" else None,
                    calib_cache=engines_dir / f"{tag}_b1_{imgsz}_{label}.calib",
                    calibrator=calib or "entropy",
                    workspace_gb=4,
                )
                print(f"  Built {eng.name} in {time.perf_counter()-t0:.1f}s ({eng.stat().st_size/1e6:.1f} MB)")
            metrics, lat, out_shape = eval_single_engine_on_val(
                eng, img_paths, labels_dir, images_dir, cfg.num_classes, imgsz=imgsz, conf_thresh=0.001, mode=mode
            )
            tag_entry["variants"][label] = {
                "engine": str(eng),
                "output_shape": out_shape,
                "metrics": {k: round(v, 5) for k, v in metrics.items()},
                "latency_ms": {k: round(v, 3) for k, v in lat.items()},
            }
            print(
                f"  [{tag}/{label}] mAP50={metrics['mAP50']:.4f} mAP50_95={metrics['mAP50_95']:.4f} "
                f"AP50_t={metrics['AP50_t']:.4f} AP_t={metrics['AP_t']:.4f} p50={lat['p50_ms']:.2f}ms"
            )
            h1_results[tag] = tag_entry
            state["h1_int8_drop"] = h1_results
            _atomic_json(out_dir / "probe_summary.json", state)

        fp16_m = tag_entry["variants"]["fp16"]["metrics"]
        drops = {}
        for k in ("int8_entropy", "int8_minmax"):
            im = tag_entry["variants"][k]["metrics"]
            drops[k] = {
                "d_mAP50": round(fp16_m["mAP50"] - im["mAP50"], 5),
                "d_mAP50_95": round(fp16_m["mAP50_95"] - im["mAP50_95"], 5),
                "d_AP50_t": round(fp16_m["AP50_t"] - im["AP50_t"], 5),
                "d_AP_t": round(fp16_m["AP_t"] - im["AP_t"], 5),
                "d_AP50_vt": round(fp16_m["AP50_vt"] - im["AP50_vt"], 5),
            }
        tag_entry["drops_vs_fp16"] = drops
        h1_results[tag] = tag_entry
        state["h1_int8_drop"] = h1_results
        _atomic_json(out_dir / "probe_summary.json", state)

    return h1_results


def run_h2_probe(args, cfg, out_dir: Path, state: dict) -> dict:
    from bitscale_moe.trt_runtime import (
        TrtEngineRunner,
        build_trt_engine,
        decode_batch_raw_to_tile_boxes,
        decode_onnx_outputs_single,
        export_ultralytics_static_onnx,
        preprocess_bgr_to_nchw,
    )

    if not (args.e1_weights and args.e1_weights.exists() and args.e2_weights and args.e2_weights.exists()):
        raise ValueError("H2 requires both --e1-weights and --e2-weights.")

    engines_dir = ROOT / "engines" / "phase0"
    engines_dir.mkdir(parents=True, exist_ok=True)
    calib_imgs = _load_calib_manifest(args.calib_manifest, limit=int(cfg.extra.get("probe", {}).get("calib_samples", 500)))
    img_paths = sorted(p for p in args.val_images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    sample_imgs = [cv2.imread(str(p)) for p in img_paths[:60]]
    sample_imgs = [im for im in sample_imgs if im is not None]
    if not sample_imgs:
        raise RuntimeError("Failed to load sample val images for H2.")

    # Export required static engines: E1@640(INT8), E1@1280(FP16), E2@1280(FP16), E2[B=1,2,4,9]@640(FP16)
    e1_640_onnx = engines_dir / "e1_yolo26n_b1_640.onnx"
    if not e1_640_onnx.exists():
        export_ultralytics_static_onnx(args.e1_weights, e1_640_onnx, imgsz=640, batch=1, opset=17, simplify=True, nms=False)
    e1_640_eng = engines_dir / "e1_yolo26n_b1_640_int8_entropy.engine"
    if not e1_640_eng.exists():
        build_trt_engine(e1_640_onnx, e1_640_eng, "int8", calib_imgs, engines_dir / "e1_yolo26n_b1_640_int8_entropy.calib", "entropy")

    e1_1280_onnx = engines_dir / "e1_yolo26n_b1_1280.onnx"
    if not e1_1280_onnx.exists():
        export_ultralytics_static_onnx(args.e1_weights, e1_1280_onnx, imgsz=1280, batch=1, opset=17, simplify=True, nms=False)
    e1_1280_eng = engines_dir / "e1_yolo26n_b1_1280_fp16.engine"
    if not e1_1280_eng.exists():
        build_trt_engine(e1_1280_onnx, e1_1280_eng, "fp16")

    e2_1280_onnx = engines_dir / "e2_yolo26n_p2_b1_1280.onnx"
    if not e2_1280_onnx.exists():
        export_ultralytics_static_onnx(args.e2_weights, e2_1280_onnx, imgsz=1280, batch=1, opset=17, simplify=True, nms=False)
    e2_1280_eng = engines_dir / "e2_yolo26n_p2_b1_1280_fp16.engine"
    if not e2_1280_eng.exists():
        build_trt_engine(e2_1280_onnx, e2_1280_eng, "fp16")

    e2_batch_engs: Dict[int, Path] = {}
    for kb in (1, 2, 4, 9):
        ox = engines_dir / f"e2_yolo26n_p2_b{kb}_640.onnx"
        eg = engines_dir / f"e2_yolo26n_p2_b{kb}_640_fp16.engine"
        if not ox.exists():
            export_ultralytics_static_onnx(args.e2_weights, ox, imgsz=640, batch=kb, opset=17, simplify=True, nms=False)
        if not eg.exists():
            build_trt_engine(ox, eg, "fp16")
        e2_batch_engs[kb] = eg

    r_e1_640 = TrtEngineRunner(e1_640_eng)
    r_e1_1280 = TrtEngineRunner(e1_1280_eng)
    r_e2_1280 = TrtEngineRunner(e2_1280_eng)
    r_e2_b = {kb: TrtEngineRunner(p) for kb, p in e2_batch_engs.items()}

    warmup = int(cfg.extra.get("probe", {}).get("warmup_iters", 30))
    iters = int(cfg.extra.get("probe", {}).get("timed_iters", 200))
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
    )

    h2_summary: dict = {}

    def _bench_single(name: str, runner: TrtEngineRunner, imgsz: int) -> dict:
        timer = StageTimer(cuda_sync=True)
        for i in range(warmup + iters):
            img = sample_imgs[i % len(sample_imgs)]
            ih, iw = img.shape[:2]
            rec = i >= warmup
            if rec:
                with timer.stage("total"):
                    with timer.stage("preprocess"):
                        x_np, sc, px, py = preprocess_bgr_to_nchw(img, (imgsz, imgsz))
                    with timer.stage("infer"):
                        raw = runner.infer_numpy(x_np)[0]
                    with timer.stage("decode"):
                        _ = decode_onnx_outputs_single(raw[0], (imgsz, imgsz), sc, px, py, (ih, iw), conf_thresh=0.03)
            else:
                x_np, _, _, _ = preprocess_bgr_to_nchw(img, (imgsz, imgsz))
                _ = runner.infer_numpy(x_np)
        return timer.summary()

    print("\n=== [H2] Benchmarking standalone baselines on RTX 4090 ===")
    h2_summary["e1_640_int8"] = _bench_single("e1_640_int8", r_e1_640, 640)
    h2_summary["e1_1280_fp16"] = _bench_single("e1_1280_fp16", r_e1_1280, 1280)
    h2_summary["e2_p2_1280_fp16"] = _bench_single("e2_p2_1280_fp16", r_e2_1280, 1280)

    def _bench_sahi_batched(name: str) -> dict:
        timer = StageTimer(cuda_sync=True)
        for i in range(warmup + iters):
            img = sample_imgs[i % len(sample_imgs)]
            ih, iw = img.shape[:2]
            tiles = build_tile_grid(ih, iw, 3, 3, cfg.grid.overlap)
            idxs = list(range(9))
            rec = i >= warmup
            if rec:
                with timer.stage("total"):
                    with timer.stage("crop_pack"):
                        batch_u8, meta = extract_tile_batch(img, tiles, idxs, out_size=640, pad_to_k=9)
                        x_np = batch_u8[:, :, :, ::-1].transpose(0, 3, 1, 2).astype(np.float32) * (1.0 / 255.0)
                    with timer.stage("e2_tiny"):
                        raw = r_e2_b[9].infer_numpy(np.ascontiguousarray(x_np))[0]
                    with timer.stage("decode_fuse"):
                        per_t = decode_batch_raw_to_tile_boxes(raw, conf_thresh=0.03, input_hw=(640, 640))
                        e2_dets: List[Detection] = []
                        for ti, det_list, (sc, px, py, valid) in zip(idxs, per_t, meta):
                            if valid <= 0 or not det_list:
                                continue
                            arr_b = np.stack([d[0] for d in det_list], axis=0)
                            gb = map_boxes_to_global(arr_b, tiles[ti], sc, px, py)
                            for (_, s, c), b in zip(det_list, gb):
                                e2_dets.append(Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), s, c, "e2", ti))
                        _ = coverage_aware_fuse([], e2_dets, tiles, idxs, fcfg)
            else:
                batch_u8, _ = extract_tile_batch(img, tiles, idxs, out_size=640, pad_to_k=9)
                x_np = batch_u8[:, :, :, ::-1].transpose(0, 3, 1, 2).astype(np.float32) * (1.0 / 255.0)
                _ = r_e2_b[9].infer_numpy(np.ascontiguousarray(x_np))
        return timer.summary()

    h2_summary["sahi_3x3_b9_fp16"] = _bench_sahi_batched("sahi_3x3_b9_fp16")

    def _bench_bitscale(k_budget: int, gpu_crop: bool) -> dict:
        timer = StageTimer(cuda_sync=True)
        for i in range(warmup + iters):
            img = sample_imgs[i % len(sample_imgs)]
            ih, iw = img.shape[:2]
            tiles = build_tile_grid(ih, iw, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)
            rec = i >= warmup
            if not rec:
                if gpu_crop:
                    img_t, scout_t, sc1, px1, py1 = _gpu_upload_and_letterbox_scout(img, 640)
                    raw1 = r_e1_640.infer_cuda(scout_t)[0].float().cpu().numpy()
                    _ = decode_onnx_outputs_single(raw1[0], (640, 640), sc1, px1, py1, (ih, iw), conf_thresh=cfg.router.conf_low)
                    b_t, _ = _gpu_crop_letterbox_batch(img_t, tiles, list(range(k_budget)), 640, k_budget)
                    _ = r_e2_b[k_budget].infer_cuda(b_t)
                else:
                    x1, sc1, px1, py1 = preprocess_bgr_to_nchw(img, (640, 640))
                    raw1 = r_e1_640.infer_numpy(x1)[0]
                    _ = decode_onnx_outputs_single(raw1[0], (640, 640), sc1, px1, py1, (ih, iw), conf_thresh=cfg.router.conf_low)
                    bu8, _ = extract_tile_batch(img, tiles, list(range(k_budget)), out_size=640, pad_to_k=k_budget)
                    x2 = bu8[:, :, :, ::-1].transpose(0, 3, 1, 2).astype(np.float32) * (1.0 / 255.0)
                    _ = r_e2_b[k_budget].infer_numpy(np.ascontiguousarray(x2))
                continue

            with timer.stage("total"):
                if gpu_crop:
                    with timer.stage("preprocess"):
                        img_t, scout_t, sc1, px1, py1 = _gpu_upload_and_letterbox_scout(img, 640)
                    with timer.stage("e1_scout"):
                        raw1 = r_e1_640.infer_cuda(scout_t)[0].float().cpu().numpy()
                        e1_dets = decode_onnx_outputs_single(raw1[0], (640, 640), sc1, px1, py1, (ih, iw), conf_thresh=cfg.router.conf_low, source="e1")
                else:
                    with timer.stage("preprocess"):
                        x1, sc1, px1, py1 = preprocess_bgr_to_nchw(img, (640, 640))
                    with timer.stage("e1_scout"):
                        raw1 = r_e1_640.infer_numpy(x1)[0]
                        e1_dets = decode_onnx_outputs_single(raw1[0], (640, 640), sc1, px1, py1, (ih, iw), conf_thresh=cfg.router.conf_low, source="e1")
                with timer.stage("route"):
                    boxes = np.asarray([[d.x1, d.y1, d.x2, d.y2] for d in e1_dets], dtype=np.float32) if e1_dets else np.zeros((0, 4), dtype=np.float32)
                    scores = np.asarray([d.score for d in e1_dets], dtype=np.float32) if e1_dets else np.zeros((0,), dtype=np.float32)
                    dec = route_tiles(boxes, scores, tiles, ih, iw, rcfg, k_budget=k_budget)

                e2_dets_g: List[Detection] = []
                if dec.selected_indices:
                    if gpu_crop:
                        with timer.stage("crop_pack"):
                            b_t, meta = _gpu_crop_letterbox_batch(img_t, tiles, dec.selected_indices, 640, k_budget)
                        with timer.stage("e2_tiny"):
                            raw2 = r_e2_b[k_budget].infer_cuda(b_t)[0].float().cpu().numpy()
                    else:
                        with timer.stage("crop_pack"):
                            bu8, meta = extract_tile_batch(img, tiles, dec.selected_indices, out_size=640, pad_to_k=k_budget)
                            x2 = np.ascontiguousarray(bu8[:, :, :, ::-1].transpose(0, 3, 1, 2).astype(np.float32) * (1.0 / 255.0))
                        with timer.stage("e2_tiny"):
                            raw2 = r_e2_b[k_budget].infer_numpy(x2)[0]
                    per_t = decode_batch_raw_to_tile_boxes(raw2, conf_thresh=cfg.router.conf_low, input_hw=(640, 640))
                    for bi, ti in enumerate(dec.selected_indices):
                        sc, px, py, valid = meta[bi]
                        det_list = per_t[bi]
                        if valid <= 0 or not det_list:
                            continue
                        arr_b = np.stack([d[0] for d in det_list], axis=0)
                        gb = map_boxes_to_global(arr_b, tiles[ti], sc, px, py)
                        for (_, s, c), b in zip(det_list, gb):
                            e2_dets_g.append(Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), s, c, "e2", ti))
                with timer.stage("fuse"):
                    _ = coverage_aware_fuse(e1_dets, e2_dets_g, tiles, dec.selected_indices, fcfg)
        return timer.summary()

    for kb in (1, 2, 4):
        h2_summary[f"bitscale_k{kb}_cpu_crop"] = _bench_bitscale(kb, gpu_crop=False)
        h2_summary[f"bitscale_k{kb}_gpu_crop"] = _bench_bitscale(kb, gpu_crop=True)

    # Also evaluate accuracy vs baselines on VisDrone dev_val for K=2,4 + E1@640 + E2@1280
    csv_path = out_dir / "latency_breakdown_4090.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pipeline", "stage", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "fps"])
        for pname, st_dict in h2_summary.items():
            for st, vals in st_dict.items():
                w.writerow([pname, st, f"{vals['mean_ms']:.3f}", f"{vals['p50_ms']:.3f}", f"{vals['p95_ms']:.3f}", f"{vals['p99_ms']:.3f}", f"{vals['fps']:.1f}"])

    # Compute key speedup ratios on 4090
    sahi_p50 = h2_summary["sahi_3x3_b9_fp16"]["total"]["p50_ms"]
    p2_1280_p50 = h2_summary["e2_p2_1280_fp16"]["total"]["p50_ms"]
    ratios = {}
    for key in ("bitscale_k1_gpu_crop", "bitscale_k2_gpu_crop", "bitscale_k4_gpu_crop", "bitscale_k2_cpu_crop", "bitscale_k4_cpu_crop"):
        tp50 = h2_summary[key]["total"]["p50_ms"]
        tp95 = h2_summary[key]["total"]["p95_ms"]
        ratios[key] = {
            "total_p50_ms": round(tp50, 3),
            "total_p95_ms": round(tp95, 3),
            "fps_mean": round(h2_summary[key]["total"]["fps"], 1),
            "speedup_vs_sahi_p50": round(sahi_p50 / max(tp50, 1e-6), 3),
            "speedup_vs_p2_1280_p50": round(p2_1280_p50 / max(tp50, 1e-6), 3),
        }

    # Evaluate real dev_val accuracy for E2-P2@1280, SAHI 3x3, and BitScale-MoE K=1,2,4 (conf=0.01 for AP fairness)
    h2_val_metrics: dict = {}
    val_img_paths = img_paths if args.max_val_images <= 0 else img_paths[: args.max_val_images]
    gts_val: Dict[int, np.ndarray] = {}
    preds_sahi: Dict[int, np.ndarray] = {}
    preds_bs: Dict[int, Dict[int, np.ndarray]] = {1: {}, 2: {}, 4: {}}
    for idx, ipath in enumerate(val_img_paths):
        img = cv2.imread(str(ipath))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        gts_val[idx] = _load_yolo_gt(args.val_labels / ipath.relative_to(args.val_images).with_suffix(".txt"), iw, ih)
        tiles = build_tile_grid(ih, iw, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)
        # SAHI 3x3
        idxs9 = list(range(9))
        bu8_9, meta9 = extract_tile_batch(img, tiles, idxs9, out_size=640, pad_to_k=9)
        x9 = np.ascontiguousarray(bu8_9[:, :, :, ::-1].transpose(0, 3, 1, 2).astype(np.float32) * (1.0 / 255.0))
        raw9 = r_e2_b[9].infer_numpy(x9)[0]
        pt9 = decode_batch_raw_to_tile_boxes(raw9, conf_thresh=0.01, input_hw=(640, 640), max_det=500)
        sahi_dets: List[Detection] = []
        for ti, dl, (sc, px, py, valid) in zip(idxs9, pt9, meta9):
            if valid <= 0 or not dl:
                continue
            gb = map_boxes_to_global(np.stack([d[0] for d in dl], axis=0), tiles[ti], sc, px, py)
            for (_, s, c), b in zip(dl, gb):
                sahi_dets.append(Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), s, c, "e2", ti))
        preds_sahi[idx] = _dets_to_arr(coverage_aware_fuse([], sahi_dets, tiles, idxs9, fcfg))
        # BitScale-MoE E1 scout once per image, then evaluate K=1,2,4
        x1, sc1, px1, py1 = preprocess_bgr_to_nchw(img, (640, 640))
        raw1 = r_e1_640.infer_numpy(x1)[0]
        e1_dets = decode_onnx_outputs_single(raw1[0], (640, 640), sc1, px1, py1, (ih, iw), conf_thresh=0.01, source="e1", max_det=1000)
        boxes1 = np.asarray([[d.x1, d.y1, d.x2, d.y2] for d in e1_dets], dtype=np.float32) if e1_dets else np.zeros((0, 4), dtype=np.float32)
        scores1 = np.asarray([d.score for d in e1_dets], dtype=np.float32) if e1_dets else np.zeros((0,), dtype=np.float32)
        for kb in (1, 2, 4):
            dec = route_tiles(boxes1, scores1, tiles, ih, iw, rcfg, k_budget=kb)
            e2_g: List[Detection] = []
            if dec.selected_indices:
                bu8, meta_k = extract_tile_batch(img, tiles, dec.selected_indices, out_size=640, pad_to_k=kb)
                xk = np.ascontiguousarray(bu8[:, :, :, ::-1].transpose(0, 3, 1, 2).astype(np.float32) * (1.0 / 255.0))
                rawk = r_e2_b[kb].infer_numpy(xk)[0]
                ptk = decode_batch_raw_to_tile_boxes(rawk, conf_thresh=0.01, input_hw=(640, 640), max_det=500)
                for bi, ti in enumerate(dec.selected_indices):
                    sc, px, py, valid = meta_k[bi]
                    dl = ptk[bi]
                    if valid <= 0 or not dl:
                        continue
                    gb = map_boxes_to_global(np.stack([d[0] for d in dl], axis=0), tiles[ti], sc, px, py)
                    for (_, s, c), b in zip(dl, gb):
                        e2_g.append(Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), s, c, "e2", ti))
            preds_bs[kb][idx] = _dets_to_arr(coverage_aware_fuse(e1_dets, e2_g, tiles, dec.selected_indices, fcfg))

    h2_val_metrics["e2_p2_1280_fp16"] = {k: round(v, 5) for k, v in eval_single_engine_on_val(e2_1280_eng, val_img_paths, args.val_labels, args.val_images, cfg.num_classes, imgsz=1280, conf_thresh=0.01)[0].items()}
    h2_val_metrics["sahi_3x3_b9_fp16"] = {k: round(v, 5) for k, v in evaluate_detection_metrics(preds_sahi, gts_val, cfg.num_classes).items()}
    for kb in (1, 2, 4):
        h2_val_metrics[f"bitscale_k{kb}"] = {k: round(v, 5) for k, v in evaluate_detection_metrics(preds_bs[kb], gts_val, cfg.num_classes).items()}

    out = {"breakdown_ms": h2_summary, "speedup_ratios_4090": ratios, "dev_val_metrics": h2_val_metrics}
    state["h2_4090_latency"] = out
    _atomic_json(out_dir / "probe_summary.json", state)
    print("\n=== [H2] 4090 Speedup & dev_val Accuracy Summary ===")
    print(json.dumps({"speedup": ratios, "dev_val_metrics": h2_val_metrics}, indent=2))
    return out


def run_synthetic_overhead_probe(cfg, iters: int = 30) -> dict:
    rng = np.random.default_rng(cfg.seed)
    img = rng.integers(0, 255, size=(1080, 1920, 3), dtype=np.uint8)
    tiles = build_tile_grid(1080, 1920, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)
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
    )
    timer = StageTimer(cuda_sync=False)
    boxes = np.column_stack([rng.uniform(0, 1800, 80), rng.uniform(0, 1000, 80)])
    boxes = np.hstack([boxes, boxes + rng.uniform(6, 40, (80, 2))]).astype(np.float32)
    scores = rng.uniform(0.03, 0.85, 80).astype(np.float32)
    e1_dets = [
        Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s), i % cfg.num_classes, "e1", -1)
        for i, (b, s) in enumerate(zip(boxes, scores))
    ]
    for _ in range(iters):
        with timer.stage("total"):
            with timer.stage("route"):
                dec = route_tiles(boxes, scores, tiles, 1080, 1920, rcfg, k_budget=cfg.router.k_default)
            with timer.stage("crop_pack"):
                extract_tile_batch(img, tiles, dec.selected_indices, out_size=cfg.grid.tile_size, pad_to_k=cfg.router.k_default)
            with timer.stage("fuse"):
                e2_dets = (
                    [
                        Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s), i % cfg.num_classes, "e2", dec.selected_indices[0])
                        for i, (b, s) in enumerate(zip(boxes[:15], scores[:15]))
                    ]
                    if dec.selected_indices
                    else []
                )
                coverage_aware_fuse(e1_dets, e2_dets, tiles, dec.selected_indices, fcfg)
    return timer.summary()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "phase0_probe.yaml")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "phase0")
    ap.add_argument("--synthetic-dry-run", action="store_true")
    ap.add_argument("--run-h1", action="store_true")
    ap.add_argument("--run-h2", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--e1-weights", type=Path, default=None)
    ap.add_argument("--e2-weights", type=Path, default=None)
    ap.add_argument("--rtdetr-weights", type=Path, default=None)
    ap.add_argument("--calib-manifest", type=Path, default=ROOT / "data" / "calibration" / "visdrone_calib_500.txt")
    ap.add_argument("--val-images", type=Path, default=ROOT / "data" / "visdrone" / "images" / "val")
    ap.add_argument("--val-labels", type=Path, default=ROOT / "data" / "visdrone" / "labels" / "val")
    ap.add_argument("--max-val-images", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = collect_env()
    summary_path = args.out_dir / "probe_summary.json"
    state = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() and not args.synthetic_dry_run else {}
    state.update({"seed": cfg.seed, "env": env})

    if args.synthetic_dry_run or (not args.run_h1 and not args.run_h2 and not args.all):
        state["mode"] = "synthetic_cpu_overhead_only"
        state["h1_int8_drop"] = None
        state["h2_4090_latency"] = None
        state["h2_orin_nx_speedup"] = None
        state["cpu_orchestration_ms"] = run_synthetic_overhead_probe(cfg, iters=20)
        _atomic_json(summary_path, state)
        csv_path = args.out_dir / "latency_breakdown_cpu_orchestration.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["stage", "mean_ms", "p50_ms", "p95_ms", "p99_ms"])
            for st, vals in state["cpu_orchestration_ms"].items():
                w.writerow([st, f"{vals['mean_ms']:.3f}", f"{vals['p50_ms']:.3f}", f"{vals['p95_ms']:.3f}", f"{vals['p99_ms']:.3f}"])
        print(f"Saved synthetic CPU overhead dry-run to {args.out_dir}")
        return

    state["mode"] = "real_trt_4090_probe"
    if args.run_h1 or args.all:
        run_h1_probe(args, cfg, args.out_dir, state)
    if args.run_h2 or args.all:
        run_h2_probe(args, cfg, args.out_dir, state)

    # Evaluate quantitative Go/No-Go gate on real measurements (strictly dev_val!)
    p_cfg = cfg.extra.get("probe", {})
    map_gate = float(p_cfg.get("h1_map50_drop_gate", 0.015))
    apt_gate = float(p_cfg.get("h1_apt_drop_gate", 0.020))
    spd_gate = float(p_cfg.get("h2_speedup_gate", 1.50))

    h1_pass = None
    if state.get("h1_int8_drop"):
        h1_pass = any(
            (d["d_mAP50"] >= map_gate) or (d["d_AP50_t"] >= apt_gate) or (d["d_AP_t"] >= apt_gate)
            for entry in state["h1_int8_drop"].values()
            for d in entry.get("drops_vs_fp16", {}).values()
        )
    h2_pass_4090 = None
    if state.get("h2_4090_latency"):
        r = state["h2_4090_latency"]["speedup_ratios_4090"]
        h2_pass_4090 = any(
            v["speedup_vs_sahi_p50"] >= spd_gate or v["speedup_vs_p2_1280_p50"] >= spd_gate
            for v in r.values()
        )
    state["gate_evaluation_4090"] = {
        "h1_int8_drop_confirmed": h1_pass,
        "h2_4090_speedup_confirmed": h2_pass_4090,
        "note": "Final H2 decision must also include live Jetson Orin NX trtexec/tegrastats measurements.",
        "thresholds": {"map50_drop": map_gate, "apt_drop": apt_gate, "speedup": spd_gate},
    }
    _atomic_json(summary_path, state)
    print("\n=== Phase 0 Gate Evaluation (4090, dev_val) ===")
    print(json.dumps(state["gate_evaluation_4090"], indent=2))


if __name__ == "__main__":
    main()
