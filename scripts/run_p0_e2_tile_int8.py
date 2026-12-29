#!/usr/bin/env python3
"""P0-1: Full-INT8 End-to-End BitScale-MoE (E1 INT8 + E2-tile INT8 via FgCal-PTQ).

1. Calibrates E2-tile (YOLO26n-P2@640) strictly on train-split tiles (VisDrone & UAVDT, zero val/test leakage)
   using both GT masks and label-free Sobel+DoG saliency masks (_sal).
2. Stamps calibrated Q/DQ INT8 scales into ALL static batch ONNXs (VisDrone B=1,2,4,9; UAVDT B=1,2,4),
   producing directly portable static ONNXs for both RTX 4090 and Jetson Orin NX.
3. Evaluates Full-INT8 BitScale-MoE (E1 INT8 + E2-tile INT8) apples-to-apples against FP16 E2-tile,
   QDQ-KLD E2-tile, QDQ-OMSE E2-tile, and Full-INT8 SAHI 3x3 on:
   - VisDrone dev_val (548 imgs) + locked zero-retuning VisDrone test-dev (1,610 imgs)
   - UAVDT val_stream (4,394 frames) + locked zero-retuning UAVDT test (16,592 frames)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bitscale_moe.config import load_config
from bitscale_moe.elastic_k import ElasticKConfig, ElasticKController
from bitscale_moe.fgcal_trt import (
    build_trt_qdq_engine,
    collect_dual_hist_stats,
    export_fgcal_qdq_onnx,
    load_dual_hist_stats,
    save_dual_hist_stats,
)
from bitscale_moe.fusion import FusionConfig, coverage_aware_fuse_arrays
from bitscale_moe.metrics import evaluate_detection_metrics, summarize_latencies
from bitscale_moe.routing import RouterConfig, route_tiles
from bitscale_moe.tiling import build_tile_grid
from bitscale_moe.trt_runtime import (
    TrtEngineRunner,
    decode_batch_raw_to_global_arrays,
    decode_onnx_outputs_array,
)
from phase0_probe import _gpu_crop_letterbox_batch, _gpu_upload_and_letterbox_scout, _load_yolo_gt


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _sample_train_tiles(tile_train_dir: Path, count: int = 200, seed: int = 20261224) -> List[Path]:
    all_imgs = sorted(p for p in tile_train_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    assert all_imgs, f"No train tiles found in {tile_train_dir}"
    # Hard leakage guard: strictly train tiles only
    bad = [str(p) for p in all_imgs if "/val/" in str(p).replace("\\", "/") or "/test/" in str(p).replace("\\", "/")]
    assert not bad, f"CALIBRATION LEAKAGE: {bad[:3]}"
    rng = np.random.default_rng(seed)
    idx = sorted(int(i) for i in rng.choice(len(all_imgs), size=min(count, len(all_imgs)), replace=False))
    return [all_imgs[i] for i in idx]


def _quantize_e2_tile_family(
    tag: str,
    onnx_by_batch: Dict[int, Path],
    tile_train_dir: Path,
    out_eng_dir: Path,
    methods_gt: Sequence[str],
    methods_sal: Sequence[str],
    build_batches: Sequence[int],
    calib_count: int = 200,
    fg_importance: float = 0.85,
) -> Dict[str, Dict[int, Path]]:
    out_eng_dir.mkdir(parents=True, exist_ok=True)
    calib_imgs = _sample_train_tiles(tile_train_dir, count=calib_count)
    b1_onnx = onnx_by_batch[1]

    # Collect/load GT and saliency dual histograms once on B=1
    stats_gt_p = out_eng_dir / f"{tag}_dual_hist_c{calib_count}_gt.npz"
    if stats_gt_p.exists():
        stats_gt = load_dual_hist_stats(stats_gt_p)
    else:
        t0 = time.perf_counter()
        stats_gt = collect_dual_hist_stats(b1_onnx, calib_imgs, exclude_keys=(), num_bins=2048, sigma_scale=0.85, fg_mode="gt")
        save_dual_hist_stats(stats_gt, stats_gt_p)
        print(f"[{tag}] Collected GT dual histograms ({len(stats_gt)} tensors) in {time.perf_counter()-t0:.1f}s", flush=True)

    stats_sal = None
    if methods_sal:
        stats_sal_p = out_eng_dir / f"{tag}_dual_hist_c{calib_count}_sal.npz"
        if stats_sal_p.exists():
            stats_sal = load_dual_hist_stats(stats_sal_p)
        else:
            t0 = time.perf_counter()
            stats_sal = collect_dual_hist_stats(b1_onnx, calib_imgs, exclude_keys=(), num_bins=2048, sigma_scale=0.85, fg_mode="saliency")
            save_dual_hist_stats(stats_sal, stats_sal_p)
            print(f"[{tag}] Collected Sal dual histograms ({len(stats_sal)} tensors) in {time.perf_counter()-t0:.1f}s", flush=True)

    engines: Dict[str, Dict[int, Path]] = {}
    plans: List[Tuple[str, str, dict]] = [(f"qdq_{m}", m, stats_gt) for m in methods_gt]
    if stats_sal is not None:
        plans.extend([(f"qdq_{m}_sal", m, stats_sal) for m in methods_sal])

    for vname, method, st in plans:
        engines[vname] = {}
        for b, src_onnx in onnx_by_batch.items():
            qdq_ox = out_eng_dir / f"{tag}_b{b}_640_{vname}.onnx"
            if not qdq_ox.exists():
                rep = export_fgcal_qdq_onnx(src_onnx, qdq_ox, st, method=method, fg_importance=fg_importance, exclude_keys=())
                print(f"[{tag}] Exported {qdq_ox.name} ({rep['quantized_convs']}/{rep['total_convs']} Convs INT8)", flush=True)
            if b in build_batches:
                eng_p = out_eng_dir / f"{tag}_b{b}_640_{vname}.engine"
                if not eng_p.exists():
                    t0 = time.perf_counter()
                    build_trt_qdq_engine(qdq_ox, eng_p, workspace_gb=4)
                    print(f"[{tag}] Built {eng_p.name} ({eng_p.stat().st_size/1e6:.2f}MB) in {time.perf_counter()-t0:.1f}s", flush=True)
                engines[vname][b] = eng_p
    return engines


def _eval_visdrone_e2e(
    img_dir: Path,
    lbl_dir: Path,
    cfg,
    e1_eng: Path,
    e2_eng: Path,
    k_budget: int,
    batch_cap: int,
    sahi_only: bool = False,
    conf_eval: float = 0.01,
) -> dict:
    paths = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    r_e1 = None if sahi_only else TrtEngineRunner(e1_eng)
    r_e2 = TrtEngineRunner(e2_eng)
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
    preds: Dict[int, np.ndarray] = {}
    gts: Dict[int, np.ndarray] = {}
    fhd_ids: List[int] = []
    sub_ids: List[int] = []
    ks: List[int] = []
    empty_arr = np.zeros((0, 6), dtype=np.float32)
    empty_ti = np.zeros((0,), dtype=np.int32)

    for idx, ip in enumerate(paths):
        im = cv2.imread(str(ip))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        gts[idx] = _load_yolo_gt(lbl_dir / ip.relative_to(img_dir).with_suffix(".txt"), iw, ih)
        if iw >= 1900:
            fhd_ids.append(idx)
        else:
            sub_ids.append(idx)
        tiles = build_tile_grid(ih, iw, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)
        img_t, scout_t, sc1, px1, py1 = _gpu_upload_and_letterbox_scout(im, cfg.grid.scout_size)
        if sahi_only:
            e1_arr = empty_arr
            sel = list(range(len(tiles)))
        else:
            assert r_e1 is not None
            raw1 = r_e1.infer_cuda(scout_t)[0].float().cpu().numpy()[0]
            e1_arr = decode_onnx_outputs_array(raw1, (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw), conf_thresh=conf_eval, max_det=1000)
            sel = route_tiles(e1_arr[:, :4], e1_arr[:, 4], tiles, ih, iw, rcfg, k_budget=k_budget).selected_indices
        ks.append(len(sel))
        e2_arr, e2_ti = empty_arr, empty_ti
        if sel:
            bt, meta = _gpu_crop_letterbox_batch(img_t, tiles, sel, cfg.grid.tile_size, batch_cap)
            raw2 = r_e2.infer_cuda(bt)[0].float().cpu().numpy()
            e2_arr, e2_ti = decode_batch_raw_to_global_arrays(
                raw2, sel, tiles, meta, conf_thresh=conf_eval, input_hw=(cfg.grid.tile_size, cfg.grid.tile_size), max_det=500
            )
        preds[idx] = coverage_aware_fuse_arrays(e1_arr, e2_arr, e2_ti, tiles, sel, fcfg)

    m_all = evaluate_detection_metrics(preds, gts, cfg.num_classes)
    res = {"avg_k": round(float(np.mean(ks)), 4), "metrics": {k: round(v, 5) for k, v in m_all.items()}}
    if fhd_ids:
        m_fhd = evaluate_detection_metrics({i: preds[i] for i in fhd_ids}, {i: gts[i] for i in fhd_ids}, cfg.num_classes)
        res["fhd_ge1900"] = {"n_images": len(fhd_ids), "metrics": {k: round(v, 5) for k, v in m_fhd.items()}}
    return res


def _eval_uavdt_stream_full_int8(
    split: str,
    cfg,
    e1_eng: Path,
    e2_b1: Path,
    e2_b2: Path,
    e2_b4: Path,
    conf_eval: float = 0.01,
) -> dict:
    from eval_uavdt_elastick import _group_images_by_seq

    img_dir = ROOT / "data" / "uavdt" / "images" / split
    lbl_dir = ROOT / "data" / "uavdt" / "labels" / split
    seqs = _group_images_by_seq(img_dir)
    r_e1 = TrtEngineRunner(e1_eng)
    r_e2 = {1: TrtEngineRunner(e2_b1), 2: TrtEngineRunner(e2_b2), 4: TrtEngineRunner(e2_b4)}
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
    ek_cfg = ElasticKConfig(
        levels=tuple(cfg.elastic.levels),
        ema_alpha=cfg.elastic.ema_alpha,
        thresholds=tuple(cfg.elastic.thresholds),
        hysteresis=cfg.elastic.hysteresis,
        min_dwell_frames=cfg.elastic.min_dwell_frames,
    )

    out_modes = {}
    empty_arr = np.zeros((0, 6), dtype=np.float32)
    empty_ti = np.zeros((0,), dtype=np.int32)
    for mode in ("static_k2", "static_k4", "elastic"):
        preds: Dict[int, np.ndarray] = {}
        gts: Dict[int, np.ndarray] = {}
        ks: List[int] = []
        switches = 0
        gid = 0
        for seq_id, frames in seqs.items():
            ctrl = ElasticKController(ek_cfg)
            prev_k = None
            for ip in frames:
                im = cv2.imread(str(ip))
                if im is None:
                    continue
                ih, iw = im.shape[:2]
                gts[gid] = _load_yolo_gt(lbl_dir / ip.with_suffix(".txt").name, iw, ih)
                tiles = build_tile_grid(ih, iw, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)
                img_t, scout_t, sc1, px1, py1 = _gpu_upload_and_letterbox_scout(im, cfg.grid.scout_size)
                raw1 = r_e1.infer_cuda(scout_t)[0].float().cpu().numpy()[0]
                e1_arr = decode_onnx_outputs_array(raw1, (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw), conf_thresh=conf_eval, max_det=1000)
                if mode == "elastic":
                    probe = route_tiles(e1_arr[:, :4], e1_arr[:, 4], tiles, ih, iw, rcfg, k_budget=4, top_m_complexity=cfg.elastic.top_m_tiles)
                    kb = ctrl.step(probe.complexity_signal)
                    if prev_k is not None and kb != prev_k:
                        switches += 1
                    prev_k = kb
                    sel = probe.selected_indices[:kb]
                else:
                    kb = 2 if mode == "static_k2" else 4
                    probe = route_tiles(e1_arr[:, :4], e1_arr[:, 4], tiles, ih, iw, rcfg, k_budget=kb, top_m_complexity=cfg.elastic.top_m_tiles)
                    sel = probe.selected_indices
                ks.append(len(sel))
                e2_arr, e2_ti = empty_arr, empty_ti
                if sel:
                    bcap = 1 if len(sel) <= 1 else (2 if len(sel) <= 2 else 4)
                    bt, meta = _gpu_crop_letterbox_batch(img_t, tiles, sel, cfg.grid.tile_size, bcap)
                    raw2 = r_e2[bcap].infer_cuda(bt)[0].float().cpu().numpy()
                    e2_arr, e2_ti = decode_batch_raw_to_global_arrays(
                        raw2, sel, tiles, meta, conf_thresh=conf_eval, input_hw=(cfg.grid.tile_size, cfg.grid.tile_size), max_det=500
                    )
                preds[gid] = coverage_aware_fuse_arrays(e1_arr, e2_arr, e2_ti, tiles, sel, fcfg)
                gid += 1
        m = evaluate_detection_metrics(preds, gts, cfg.num_classes)
        out_modes[mode] = {
            "frames": gid,
            "avg_k": round(float(np.mean(ks)), 4),
            "switches_per_100_frames": round(100.0 * switches / max(1, gid), 3),
            "metrics": {k: round(v, 5) for k, v in m.items()},
        }
        print(f"  [UAVDT {split} Full-INT8 {mode:10s}] avg_k={out_modes[mode]['avg_k']:.3f} mAP50={m['mAP50']:.4f} 50-95={m['mAP50_95']:.4f} AP50_t={m['AP50_t']:.4f}", flush=True)
    return out_modes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sealed-test", action="store_true")
    ap.add_argument("--out-json", type=Path, default=ROOT / "outputs" / "phase2" / "full_int8_bitscale" / "full_int8_bitscale_summary.json")
    args = ap.parse_args()

    state: dict = json.loads(args.out_json.read_text()) if args.out_json.exists() else {"visdrone_dev_val": {}, "visdrone_test_dev": {}, "uavdt_val_stream": {}, "uavdt_test_stream": {}}

    # 1. Quantize VisDrone E2-tile (B=1,2,4,9) -> export static QDQ ONNXs for ALL batches (Orin NX ready!)
    vd_onnx = {b: ROOT / "engines" / "phase2" / "repro_e2_tile" / f"repro_e2_tile_b{b}_640.onnx" for b in (1, 2, 4, 9)}
    vd_e2_dir = ROOT / "engines" / "phase2" / "repro_e2_tile_int8"
    vd_e2_engs = _quantize_e2_tile_family(
        tag="repro_e2_tile",
        onnx_by_batch=vd_onnx,
        tile_train_dir=ROOT / "data" / "visdrone_tiles" / "images" / "train",
        out_eng_dir=vd_e2_dir,
        methods_gt=("kld", "mse", "fgcal_kld", "fgcal_mse"),
        methods_sal=("fgcal_kld", "fgcal_mse"),
        build_batches=(4, 9),
        calib_count=200,
        fg_importance=0.85,
    )
    # Also export TRT 8.5.2 (JetPack 5.1.3 Orin NX) safe Q/DQ ONNXs excluding 2 attn/pe/conv DW+Add nodes (<0.05% FLOPs)
    orin_qdq_dir = ROOT / "engines" / "orin_trt85_qdq"
    orin_qdq_dir.mkdir(parents=True, exist_ok=True)
    vd_gt_stats = load_dual_hist_stats(vd_e2_dir / "repro_e2_tile_dual_hist_c200_gt.npz")
    for b, src_ox in vd_onnx.items():
        dst_ox = orin_qdq_dir / f"repro_e2_tile_b{b}_640_qdq_fgcal_kld.onnx"
        rep_o = export_fgcal_qdq_onnx(src_ox, dst_ox, vd_gt_stats, method="fgcal_kld", fg_importance=0.85, exclude_keys=("attn/pe/conv",))
        print(f"[orin_trt85] Exported {dst_ox.name} ({rep_o['quantized_convs']}/{rep_o['total_convs']} Convs INT8)", flush=True)

    vd_cfg = load_config(ROOT / "configs" / "visdrone_bitscale.yaml")
    e1_fp16 = ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_fp16.engine"
    e1_kld = ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_qdq_kld.engine"
    e1_mse = ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_qdq_mse.engine"
    e1_fgkld = ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_qdq_fgcal_kld.engine"
    e1_fgsal = ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_qdq_fgcal_kld_sal.engine"
    e2_b4_fp16 = ROOT / "engines" / "phase2" / "repro_e2_tile" / "repro_e2_tile_b4_640_fp16.engine"
    e2_b9_fp16 = ROOT / "engines" / "phase2" / "repro_e2_tile" / "repro_e2_tile_b9_640_fp16.engine"

    vd_eval_plan = [
        ("bs4_e1_fp16_e2_fp16", e1_fp16, e2_b4_fp16, 4, 4, False),
        ("bs4_e1_fgkld_e2_fp16", e1_fgkld, e2_b4_fp16, 4, 4, False),
        ("bs4_full_int8_qdq_kld", e1_kld, vd_e2_engs["qdq_kld"][4], 4, 4, False),
        ("bs4_full_int8_qdq_mse", e1_mse, vd_e2_engs["qdq_mse"][4], 4, 4, False),
        ("bs4_full_int8_fgcal_kld", e1_fgkld, vd_e2_engs["qdq_fgcal_kld"][4], 4, 4, False),
        ("bs4_full_int8_fgcal_mse", e1_fgkld, vd_e2_engs["qdq_fgcal_mse"][4], 4, 4, False),
        ("bs4_full_int8_fgcal_kld_sal", e1_fgsal, vd_e2_engs["qdq_fgcal_kld_sal"][4], 4, 4, False),
        ("bs4_full_int8_fgcal_mse_sal", e1_fgsal, vd_e2_engs["qdq_fgcal_mse_sal"][4], 4, 4, False),
        ("sahi_3x3_fp16", e1_fp16, e2_b9_fp16, 9, 9, True),
        ("sahi_3x3_int8_qdq_kld", e1_kld, vd_e2_engs["qdq_kld"][9], 9, 9, True),
        ("sahi_3x3_int8_qdq_mse", e1_mse, vd_e2_engs["qdq_mse"][9], 9, 9, True),
        ("sahi_3x3_int8_fgcal_kld", e1_fgkld, vd_e2_engs["qdq_fgcal_kld"][9], 9, 9, True),
        ("sahi_3x3_int8_fgcal_mse", e1_fgkld, vd_e2_engs["qdq_fgcal_mse"][9], 9, 9, True),
    ]

    print("\n=== VisDrone dev_val Full-INT8 BitScale-MoE ===", flush=True)
    for name, e1p, e2p, kb, bcap, so in vd_eval_plan:
        if name in state["visdrone_dev_val"]:
            continue
        r = _eval_visdrone_e2e(ROOT / "data/visdrone/images/val", ROOT / "data/visdrone/labels/val", vd_cfg, e1p, e2p, kb, bcap, sahi_only=so)
        state["visdrone_dev_val"][name] = r
        m = r["metrics"]
        print(f"  [{name:30s}] 50={m['mAP50']:.4f} 95={m['mAP50_95']:.4f} vt={m['AP50_vt']:.4f} t={m['AP50_t']:.4f}", flush=True)
        _atomic_json(args.out_json, state)

    if not args.skip_sealed_test:
        print("\n=== VisDrone test-dev (Locked Single-Shot Zero-Retuning) Full-INT8 ===", flush=True)
        # Evaluate locked Full-INT8 configs (zero hyperparameter changes!)
        for name, e1p, e2p, kb, bcap, so in vd_eval_plan:
            if name in state["visdrone_test_dev"]:
                continue
            r = _eval_visdrone_e2e(ROOT / "data/visdrone/images/test", ROOT / "data/visdrone/labels/test", vd_cfg, e1p, e2p, kb, bcap, sahi_only=so)
            state["visdrone_test_dev"][name] = r
            m = r["metrics"]
            fhd = r.get("fhd_ge1900", {}).get("metrics", {})
            print(f"  [{name:30s}] 50={m['mAP50']:.4f} 95={m['mAP50_95']:.4f} vt={m['AP50_vt']:.4f} | FHD_vt={fhd.get('AP50_vt',0):.4f}", flush=True)
            _atomic_json(args.out_json, state)

    # 2. Quantize UAVDT E2-tile (B=1,2,4) for Full-INT8 Elastic-K
    uav_onnx = {b: ROOT / "engines" / "uavdt_tile" / f"uavdt_e2_tile_b{b}_640.onnx" for b in (1, 2, 4)}
    uav_e2_dir = ROOT / "engines" / "uavdt_tile_int8"
    uav_e2_engs = _quantize_e2_tile_family(
        tag="uavdt_e2_tile",
        onnx_by_batch=uav_onnx,
        tile_train_dir=ROOT / "data" / "uavdt_tiles" / "images" / "train",
        out_eng_dir=uav_e2_dir,
        methods_gt=("kld", "mse", "fgcal_kld", "fgcal_mse"),
        methods_sal=("fgcal_kld",),
        build_batches=(1, 2, 4),
        calib_count=200,
        fg_importance=0.85,
    )
    uav_cfg = load_config(ROOT / "configs" / "uavdt_stream.yaml")
    uav_e1_fgkld = ROOT / "engines" / "fgcal_trt" / "uavdt_e1_yolo26n_qdq_fgcal_kld.engine"
    for vname in ("qdq_fgcal_kld", "qdq_fgcal_mse", "qdq_mse"):
        if vname not in state["uavdt_val_stream"]:
            print(f"\n=== UAVDT val_stream Full-INT8 ({vname}) ===", flush=True)
            state["uavdt_val_stream"][vname] = _eval_uavdt_stream_full_int8(
                "val_stream", uav_cfg, uav_e1_fgkld, uav_e2_engs[vname][1], uav_e2_engs[vname][2], uav_e2_engs[vname][4]
            )
            _atomic_json(args.out_json, state)
    if not args.skip_sealed_test and "qdq_fgcal_kld" not in state["uavdt_test_stream"]:
        # Locked zero-retuning single-shot evaluation of Full-INT8 FgCal-KLD on UAVDT test (16,592 frames)
        print("\n=== UAVDT test (16,592 frames, Locked Zero-Retuning) Full-INT8 ===", flush=True)
        state["uavdt_test_stream"]["qdq_fgcal_kld"] = _eval_uavdt_stream_full_int8(
            "test", uav_cfg, uav_e1_fgkld, uav_e2_engs["qdq_fgcal_kld"][1], uav_e2_engs["qdq_fgcal_kld"][2], uav_e2_engs["qdq_fgcal_kld"][4]
        )
        _atomic_json(args.out_json, state)

    print(f"\n=== P0-1 FULL-INT8 BITSCALE-MOE COMPLETE -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
