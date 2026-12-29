#!/usr/bin/env python3
"""P1-2 & P1-3: Elastic-K controller ablations + Router factor ablations on UAVDT val_stream (4,394 frames).

Pre-extracts E1 (QDQ-FgCal-KLD) and all 9 E2-tile detections ONCE on GPU (~40s), then runs exact apples-to-apples
ablations on UAVDT val_stream (6 unseen validation sequences, 4,394 continuous frames):
  A. Elastic-K Controller Ablation & Matched-Budget Baselines:
     - static_k0, static_k1, static_k2, static_k4, sahi_3x3 (9 tiles)
     - raw_threshold (no EMA, no hysteresis, no dwell)
     - ema_only (EMA without hysteresis or dwell)
     - full_elastick (EMA + hysteresis + min_dwell=3)
     - matched_periodic_k (blind deterministic periodic schedule matching exact avg_k of full_elastick!)
     - matched_random_k (blind random schedule matching exact avg_k of full_elastick!)
  B. Router Factor Ablation on Sparse/Altitude-Varying UAVDT Stream (K=2 & K=4):
     - random, fixed_center, density_only, uncertainty_only, weak_only, no_weak, full_router, gt_oracle_tiny
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bitscale_moe.config import load_config
from bitscale_moe.elastic_k import ElasticKConfig, ElasticKController
from bitscale_moe.fusion import FusionConfig, coverage_aware_fuse_arrays
from bitscale_moe.metrics import evaluate_detection_metrics
from bitscale_moe.routing import RouterConfig, route_tiles
from bitscale_moe.tiling import build_tile_grid
from bitscale_moe.trt_runtime import (
    TrtEngineRunner,
    decode_batch_raw_to_global_arrays,
    decode_onnx_outputs_array,
)
from eval_uavdt_elastick import _group_images_by_seq
from phase0_probe import _gpu_crop_letterbox_batch, _gpu_upload_and_letterbox_scout, _load_yolo_gt


def _eval_controller_mode(items: List[dict], num_classes: int, rcfg: RouterConfig, fcfg: FusionConfig, ek_cfg: ElasticKConfig, mode: str, target_avg_k: float = 1.84) -> dict:
    preds: Dict[int, np.ndarray] = {}
    gts: Dict[int, np.ndarray] = {}
    ks: List[int] = []
    switches = 0
    empty_a = np.zeros((0, 6), dtype=np.float32)
    empty_t = np.zeros((0,), dtype=np.int32)
    rng = np.random.default_rng(20261224)

    prev_seq = None
    ctrl = None
    ema = 0.0
    prev_k = None
    frame_in_seq = 0
    # Matched periodic cycle approximating target_avg_k using {0,1,2,4}:
    # Build deterministic 100-frame cycle whose mean equals target_avg_k (using K=1 and K=2/4)
    p_hi = max(0.0, min(1.0, (target_avg_k - 1.0) / 3.0))  # mix of K=4 (prob p_hi) and K=1 (prob 1-p_hi)

    for it in items:
        if it["seq_id"] != prev_seq:
            prev_seq = it["seq_id"]
            ctrl = ElasticKController(ek_cfg)
            ema = 0.0
            prev_k = None
            frame_in_seq = 0
        e1 = it["e1"]
        tiles = it["tiles"]
        ih, iw = it["ih"], it["iw"]
        cpx = it["cpx_full"]

        if mode == "sahi_3x3":
            sel = list(range(len(tiles)))
            e1_use = empty_a
            kb = len(sel)
        else:
            e1_use = e1
            if mode.startswith("static_k"):
                kb = int(mode.split("static_k")[1])
            elif mode == "full_elastick":
                assert ctrl is not None
                kb = ctrl.step(cpx)
            elif mode == "raw_threshold":
                # Exact same thresholds as Elastic-K, zero EMA / zero hysteresis / zero dwell
                th = ek_cfg.thresholds
                lv = ek_cfg.levels
                idx_l = 0
                while idx_l < len(th) and cpx >= th[idx_l]:
                    idx_l += 1
                kb = lv[idx_l]
            elif mode == "ema_only":
                ema = ek_cfg.ema_alpha * cpx + (1.0 - ek_cfg.ema_alpha) * (cpx if frame_in_seq == 0 else ema)
                th = ek_cfg.thresholds
                lv = ek_cfg.levels
                idx_l = 0
                while idx_l < len(th) and ema >= th[idx_l]:
                    idx_l += 1
                kb = lv[idx_l]
            elif mode == "matched_periodic_k":
                # Deterministic Bresenham-style keyframe schedule matching target_avg_k
                kb = 4 if ((frame_in_seq * int(round(p_hi * 1000))) % 1000) < int(round(p_hi * 1000)) else 1
            elif mode == "matched_random_k":
                kb = 4 if rng.random() < p_hi else 1
            else:
                raise ValueError(mode)
            if prev_k is not None and kb != prev_k:
                switches += 1
            prev_k = kb
            sel = it["sel_order"][:kb] if kb > 0 else []

        ks.append(len(sel))
        if sel:
            parts_a = [it["e2_by_tile"][ti] for ti in sel if it["e2_by_tile"][ti].shape[0] > 0]
            parts_t = [np.full(it["e2_by_tile"][ti].shape[0], ti, dtype=np.int32) for ti in sel if it["e2_by_tile"][ti].shape[0] > 0]
            e2_a = np.concatenate(parts_a, axis=0) if parts_a else empty_a
            e2_t = np.concatenate(parts_t, axis=0) if parts_t else empty_t
        else:
            e2_a, e2_t = empty_a, empty_t
        preds[it["gid"]] = coverage_aware_fuse_arrays(e1_use, e2_a, e2_t, tiles, sel, fcfg)
        gts[it["gid"]] = it["gt"]
        frame_in_seq += 1

    m = evaluate_detection_metrics(preds, gts, num_classes)
    return {
        "frames": len(items),
        "avg_k": round(float(np.mean(ks)), 4),
        "switches_per_100_frames": round(100.0 * switches / max(1, len(items)), 3),
        "metrics": {k: round(v, 5) for k, v in m.items()},
    }


def _eval_router_policy_uavdt(items: List[dict], num_classes: int, base_rcfg: RouterConfig, fcfg: FusionConfig, policy: str, k_budget: int) -> dict:
    preds: Dict[int, np.ndarray] = {}
    gts: Dict[int, np.ndarray] = {}
    ks: List[int] = []
    empty_a = np.zeros((0, 6), dtype=np.float32)
    empty_t = np.zeros((0,), dtype=np.int32)
    rng = np.random.default_rng(20261224)

    for it in items:
        tiles = it["tiles"]
        n_tiles = len(tiles)
        e1 = it["e1"]
        if policy == "random":
            sel = sorted(int(x) for x in rng.choice(n_tiles, size=k_budget, replace=False))
        elif policy == "fixed_center":
            sel = [4, 1, 3, 5, 7, 0, 2, 6, 8][:k_budget]
        elif policy == "gt_oracle_tiny":
            gt = it["gt"]
            if gt.shape[0] == 0:
                sel = []
            else:
                bw = np.maximum(0.0, gt[:, 2] - gt[:, 0])
                bh = np.maximum(0.0, gt[:, 3] - gt[:, 1])
                tiny = np.sqrt(bw * bh) < 32.0
                cx = 0.5 * (gt[:, 0] + gt[:, 2])
                cy = 0.5 * (gt[:, 1] + gt[:, 3])
                cnt = np.zeros(n_tiles, dtype=np.float32)
                for ti, s in enumerate(tiles):
                    m = (cx >= s.x1) & (cx <= s.x2) & (cy >= s.y1) & (cy <= s.y2)
                    cnt[ti] = float(np.sum(m & tiny)) * 10.0 + float(np.sum(m))
                order = np.argsort(-cnt, kind="stable")
                sel = [int(i) for i in order if cnt[i] > 0][:k_budget]
        else:
            rcfg = replace(base_rcfg, k_max=max(base_rcfg.k_max, k_budget))
            if policy == "density_only":
                rcfg = replace(rcfg, alpha_density=1.0, beta_uncertainty=0.0, gamma_weak=0.0)
            elif policy == "uncertainty_only":
                rcfg = replace(rcfg, alpha_density=0.0, beta_uncertainty=1.0, gamma_weak=0.0)
            elif policy == "weak_only":
                rcfg = replace(rcfg, alpha_density=0.0, beta_uncertainty=0.0, gamma_weak=1.0)
            elif policy == "no_weak":
                rcfg = replace(rcfg, alpha_density=0.533, beta_uncertainty=0.467, gamma_weak=0.0)
            sel = route_tiles(e1[:, :4], e1[:, 4], tiles, it["ih"], it["iw"], rcfg, k_budget=k_budget).selected_indices
        ks.append(len(sel))
        if sel:
            parts_a = [it["e2_by_tile"][ti] for ti in sel if it["e2_by_tile"][ti].shape[0] > 0]
            parts_t = [np.full(it["e2_by_tile"][ti].shape[0], ti, dtype=np.int32) for ti in sel if it["e2_by_tile"][ti].shape[0] > 0]
            e2_a = np.concatenate(parts_a, axis=0) if parts_a else empty_a
            e2_t = np.concatenate(parts_t, axis=0) if parts_t else empty_t
        else:
            e2_a, e2_t = empty_a, empty_t
        preds[it["gid"]] = coverage_aware_fuse_arrays(e1, e2_a, e2_t, tiles, sel, fcfg)
        gts[it["gid"]] = it["gt"]
    m = evaluate_detection_metrics(preds, gts, num_classes)
    return {"avg_k": round(float(np.mean(ks)), 4), "metrics": {k: round(v, 5) for k, v in m.items()}}


def main() -> None:
    cfg = load_config(ROOT / "configs" / "uavdt_stream.yaml")
    lbl_dir = ROOT / "data/uavdt/labels/val_stream"
    seqs = _group_images_by_seq(ROOT / "data/uavdt/images/val_stream")
    r_e1 = TrtEngineRunner(ROOT / "engines/fgcal_trt/uavdt_e1_yolo26n_qdq_fgcal_kld.engine")
    # Build or reuse B=4 engine in 3 batches (4+4+1) so we don't need a B=9 UAVDT engine!
    r_e2_b4 = TrtEngineRunner(ROOT / "engines/uavdt_tile/uavdt_e2_tile_b4_640_fp16.engine")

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

    items: List[dict] = []
    gid = 0
    t0 = time.perf_counter()
    for seq_id, frames in seqs.items():
        for ip in frames:
            im = cv2.imread(str(ip))
            if im is None:
                continue
            ih, iw = im.shape[:2]
            gt = _load_yolo_gt(lbl_dir / ip.with_suffix(".txt").name, iw, ih)
            tiles = build_tile_grid(ih, iw, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)
            img_t, scout_t, sc1, px1, py1 = _gpu_upload_and_letterbox_scout(im, cfg.grid.scout_size)
            raw1 = r_e1.infer_cuda(scout_t)[0].float().cpu().numpy()[0]
            e1 = decode_onnx_outputs_array(raw1, (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw), conf_thresh=0.01, max_det=1000)
            dec4 = route_tiles(e1[:, :4], e1[:, 4], tiles, ih, iw, rcfg, k_budget=4, top_m_complexity=cfg.elastic.top_m_tiles)
            cpx = float(dec4.complexity_signal)
            e2_by_tile: Dict[int, np.ndarray] = {}
            for chunk in ([0, 1, 2, 3], [4, 5, 6, 7], [8]):
                bt, meta = _gpu_crop_letterbox_batch(img_t, tiles, chunk, cfg.grid.tile_size, 4)
                raw2 = r_e2_b4.infer_cuda(bt)[0].float().cpu().numpy()
                arr_c, ti_c = decode_batch_raw_to_global_arrays(raw2, chunk, tiles, meta, conf_thresh=0.01, input_hw=(cfg.grid.tile_size, cfg.grid.tile_size), max_det=500)
                for ti in chunk:
                    e2_by_tile[ti] = arr_c[ti_c == ti] if arr_c.shape[0] > 0 else np.zeros((0, 6), dtype=np.float32)
            items.append({
                "gid": gid, "seq_id": seq_id, "ih": ih, "iw": iw, "gt": gt, "tiles": tiles,
                "e1": e1, "cpx_full": cpx, "sel_order": dec4.selected_indices, "e2_by_tile": e2_by_tile,
            })
            gid += 1
    print(f"[UAVDT val_stream] Pre-extracted {len(items)} frames (E1 + all 9 E2 tiles) in {time.perf_counter()-t0:.1f}s", flush=True)

    out: dict = {"controller_ablation": {}, "router_ablation_k2": {}, "router_ablation_k4": {}}
    # Run full_elastick first to get exact target_avg_k for matched-budget baselines!
    full_ek = _eval_controller_mode(items, cfg.num_classes, rcfg, fcfg, ek_cfg, "full_elastick")
    out["controller_ablation"]["full_elastick"] = full_ek
    tgt_k = full_ek["avg_k"]
    print(f"  [full_elastick     ] avg_k={full_ek['avg_k']:.3f} sw/100f={full_ek['switches_per_100_frames']:.2f} mAP50={full_ek['metrics']['mAP50']:.4f} 95={full_ek['metrics']['mAP50_95']:.4f} t={full_ek['metrics']['AP50_t']:.4f}", flush=True)

    for mode in ("static_k0", "static_k1", "static_k2", "static_k4", "sahi_3x3", "raw_threshold", "ema_only", "matched_periodic_k", "matched_random_k"):
        res = _eval_controller_mode(items, cfg.num_classes, rcfg, fcfg, ek_cfg, mode, target_avg_k=tgt_k)
        out["controller_ablation"][mode] = res
        print(f"  [{mode:18s}] avg_k={res['avg_k']:.3f} sw/100f={res['switches_per_100_frames']:.2f} mAP50={res['metrics']['mAP50']:.4f} 95={res['metrics']['mAP50_95']:.4f} t={res['metrics']['AP50_t']:.4f}", flush=True)

    for kb, dst in ((2, "router_ablation_k2"), (4, "router_ablation_k4")):
        print(f"\n=== UAVDT val_stream Router Ablation (K={kb}) ===", flush=True)
        for pol in ("random", "fixed_center", "density_only", "uncertainty_only", "weak_only", "no_weak", "full_router", "gt_oracle_tiny"):
            res = _eval_router_policy_uavdt(items, cfg.num_classes, rcfg, fcfg, pol, kb)
            out[dst][pol] = res
            print(f"  [{pol:18s}] avg_k={res['avg_k']:.3f} mAP50={res['metrics']['mAP50']:.4f} 95={res['metrics']['mAP50_95']:.4f} t={res['metrics']['AP50_t']:.4f}", flush=True)

    out_p = ROOT / "outputs" / "uavdt" / "uavdt_val_controller_and_router_ablations.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
