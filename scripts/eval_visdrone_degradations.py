#!/usr/bin/env python3
"""Physical aerial degradation stress-test on VisDrone dev_val (severity 2 across all 6 degradations).

Evaluates robustness of:
  - E1@640 FP16
  - E1@640 TRT-Implicit-Entropy (INT8)
  - E1@640 QDQ-FgCal-KLD (full-INT8)
  - BitScale K=4 (E1 FP16 x Repro E2-tile FP16)
  - BitScale K=4 (E1 QDQ-FgCal-KLD x Repro E2-tile FP16)
under deterministic physical degradations (motion_blur, haze, low_light, sensor_noise, jpeg, scale_jitter).
Uses bit-exact COCOeval v2 and fast zero-object array fusion.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bitscale_moe.config import load_config
from bitscale_moe.degradations import DEGRADATION_TYPES, apply_degradation
from bitscale_moe.fusion import FusionConfig, coverage_aware_fuse_arrays
from bitscale_moe.metrics import evaluate_detection_metrics
from bitscale_moe.routing import RouterConfig, route_tiles
from bitscale_moe.tiling import build_tile_grid
from bitscale_moe.trt_runtime import (
    TrtEngineRunner,
    decode_batch_raw_to_global_arrays,
    decode_onnx_outputs_array,
)
from phase0_probe import _gpu_crop_letterbox_batch, _gpu_upload_and_letterbox_scout, _load_yolo_gt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "visdrone_bitscale.yaml")
    ap.add_argument("--e1-fp16", type=Path, default=ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_fp16.engine")
    ap.add_argument("--e1-entropy", type=Path, default=ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_trt_implicit_entropy.engine")
    ap.add_argument("--e1-minmax", type=Path, default=ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_qdq_minmax.engine")
    ap.add_argument("--e1-omse", type=Path, default=ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_qdq_mse.engine")
    ap.add_argument("--e1-fgcal", type=Path, default=ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_qdq_fgcal_kld.engine")
    ap.add_argument("--e1-fgcal-sal", type=Path, default=ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_qdq_fgcal_kld_sal.engine")
    ap.add_argument("--e2-b4", type=Path, default=ROOT / "engines" / "phase2" / "repro_e2_tile" / "repro_e2_tile_b4_640_fp16.engine")
    ap.add_argument("--val-images", type=Path, default=ROOT / "data" / "visdrone" / "images" / "val")
    ap.add_argument("--val-labels", type=Path, default=ROOT / "data" / "visdrone" / "labels" / "val")
    ap.add_argument("--severity", type=int, default=2, choices=(1, 2, 3))
    ap.add_argument("--conf-eval", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "phase2" / "degradations")
    args = ap.parse_args()

    cfg = load_config(args.config)
    val_paths = sorted(args.val_images.glob("*.jpg"))
    gts: Dict[int, np.ndarray] = {}
    raw_imgs: List[np.ndarray] = []
    for idx, ip in enumerate(val_paths):
        im = cv2.imread(str(ip))
        assert im is not None, f"Failed to read {ip}"
        ih, iw = im.shape[:2]
        gts[idx] = _load_yolo_gt(args.val_labels / ip.with_suffix(".txt").name, iw, ih)
        raw_imgs.append(im)

    r_fp16 = TrtEngineRunner(args.e1_fp16)
    r_ent = TrtEngineRunner(args.e1_entropy)
    r_mm = TrtEngineRunner(args.e1_minmax)
    r_omse = TrtEngineRunner(args.e1_omse)
    r_fgc = TrtEngineRunner(args.e1_fgcal)
    r_fgsal = TrtEngineRunner(args.e1_fgcal_sal)
    r_e2 = TrtEngineRunner(args.e2_b4)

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

    conditions = ("clean",) + DEGRADATION_TYPES
    results: dict = {"severity": args.severity, "seed": args.seed, "num_images": len(raw_imgs), "conditions": {}}
    empty_e2 = np.zeros((0, 6), dtype=np.float32)
    empty_ti = np.zeros((0,), dtype=np.int32)

    for cond in conditions:
        t0 = time.perf_counter()
        p_e1_fp16: Dict[int, np.ndarray] = {}
        p_e1_ent: Dict[int, np.ndarray] = {}
        p_e1_mm: Dict[int, np.ndarray] = {}
        p_e1_omse: Dict[int, np.ndarray] = {}
        p_e1_fgc: Dict[int, np.ndarray] = {}
        p_e1_fgsal: Dict[int, np.ndarray] = {}
        p_bs_fp16: Dict[int, np.ndarray] = {}
        p_bs_omse: Dict[int, np.ndarray] = {}
        p_bs_fgc: Dict[int, np.ndarray] = {}
        p_bs_fgsal: Dict[int, np.ndarray] = {}

        for idx, im0 in enumerate(raw_imgs):
            im = im0 if cond == "clean" else apply_degradation(im0, cond, severity=args.severity, seed=args.seed + idx)
            ih, iw = im.shape[:2]
            tiles = build_tile_grid(ih, iw, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)
            img_t, scout_t, sc1, px1, py1 = _gpu_upload_and_letterbox_scout(im, cfg.grid.scout_size)

            o_fp16 = decode_onnx_outputs_array(r_fp16.infer_cuda(scout_t)[0].float().cpu().numpy()[0], (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw), conf_thresh=args.conf_eval, max_det=1000)
            o_ent = decode_onnx_outputs_array(r_ent.infer_cuda(scout_t)[0].float().cpu().numpy()[0], (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw), conf_thresh=args.conf_eval, max_det=1000)
            o_mm = decode_onnx_outputs_array(r_mm.infer_cuda(scout_t)[0].float().cpu().numpy()[0], (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw), conf_thresh=args.conf_eval, max_det=1000)
            o_omse = decode_onnx_outputs_array(r_omse.infer_cuda(scout_t)[0].float().cpu().numpy()[0], (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw), conf_thresh=args.conf_eval, max_det=1000)
            o_fgc = decode_onnx_outputs_array(r_fgc.infer_cuda(scout_t)[0].float().cpu().numpy()[0], (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw), conf_thresh=args.conf_eval, max_det=1000)
            o_fgsal = decode_onnx_outputs_array(r_fgsal.infer_cuda(scout_t)[0].float().cpu().numpy()[0], (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw), conf_thresh=args.conf_eval, max_det=1000)

            p_e1_fp16[idx] = o_fp16
            p_e1_ent[idx] = o_ent
            p_e1_mm[idx] = o_mm
            p_e1_omse[idx] = o_omse
            p_e1_fgc[idx] = o_fgc
            p_e1_fgsal[idx] = o_fgsal

            for e1_arr, dst_dict in ((o_fp16, p_bs_fp16), (o_omse, p_bs_omse), (o_fgc, p_bs_fgc), (o_fgsal, p_bs_fgsal)):
                dec = route_tiles(e1_arr[:, :4], e1_arr[:, 4], tiles, ih, iw, rcfg, k_budget=4)
                e2_arr, e2_ti = empty_e2, empty_ti
                if dec.selected_indices:
                    bt, meta = _gpu_crop_letterbox_batch(img_t, tiles, dec.selected_indices, cfg.grid.tile_size, 4)
                    raw2 = r_e2.infer_cuda(bt)[0].float().cpu().numpy()
                    e2_arr, e2_ti = decode_batch_raw_to_global_arrays(
                        raw2, dec.selected_indices, tiles, meta, conf_thresh=args.conf_eval, input_hw=(cfg.grid.tile_size, cfg.grid.tile_size), max_det=500
                    )
                dst_dict[idx] = coverage_aware_fuse_arrays(e1_arr, e2_arr, e2_ti, tiles, dec.selected_indices, fcfg)

        cond_res: dict = {}
        for name, pd in (
            ("e1_fp16", p_e1_fp16),
            ("e1_trt_entropy", p_e1_ent),
            ("e1_qdq_minmax", p_e1_mm),
            ("e1_qdq_mse", p_e1_omse),
            ("e1_qdq_fgcal_kld", p_e1_fgc),
            ("e1_qdq_fgcal_kld_sal", p_e1_fgsal),
            ("bitscale_k4_fp16", p_bs_fp16),
            ("bitscale_k4_qdq_mse", p_bs_omse),
            ("bitscale_k4_fgcal_kld", p_bs_fgc),
            ("bitscale_k4_fgcal_kld_sal", p_bs_fgsal),
        ):
            m = evaluate_detection_metrics(pd, gts, cfg.num_classes)
            cond_res[name] = {k: round(v, 5) for k, v in m.items()}
        results["conditions"][cond] = cond_res
        print(
            f"[{cond:13s}] ({time.perf_counter()-t0:.1f}s) "
            f"FP16={cond_res['e1_fp16']['mAP50']:.4f} "
            f"Ent={cond_res['e1_trt_entropy']['mAP50']:.4f} "
            f"MM={cond_res['e1_qdq_minmax']['mAP50']:.4f} "
            f"OMSE={cond_res['e1_qdq_mse']['mAP50']:.4f} "
            f"FgC={cond_res['e1_qdq_fgcal_kld']['mAP50']:.4f} "
            f"FgSal={cond_res['e1_qdq_fgcal_kld_sal']['mAP50']:.4f} | "
            f"BS4_OMSE={cond_res['bitscale_k4_qdq_mse']['mAP50']:.4f} "
            f"BS4_FgC={cond_res['bitscale_k4_fgcal_kld']['mAP50']:.4f}",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / f"visdrone_degradations_sev{args.severity}.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    out_csv = args.out_dir / f"visdrone_degradations_sev{args.severity}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "method", "mAP50", "mAP50_95", "AP50_vt", "AP50_t", "AP50_s", "AP50_m"])
        for cond, cr in results["conditions"].items():
            for meth, mm in cr.items():
                w.writerow([cond, meth, mm["mAP50"], mm["mAP50_95"], mm["AP50_vt"], mm["AP50_t"], mm["AP50_s"], mm["AP50_m"]])
    print(f"Saved {out_json} and {out_csv}")


if __name__ == "__main__":
    main()
