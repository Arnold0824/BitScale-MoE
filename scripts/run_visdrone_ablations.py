#!/usr/bin/env python3
"""Complete Single-Factor Ablation Suite for BitScale-MoE on VisDrone dev_val.

Pre-extracts E1 (FP16 & QDQ-FgCal-KLD) and all 9 E2-tile detections ONCE on GPU (~15s),
then runs exact apples-to-apples single-factor ablations for:
  A. Budget K Pareto curve (K = 0, 1, 2, 3, 4, 6, 9)
  B. Router policy & 3-factor ablations (Random, Fixed-Center, Density-only, Uncertainty-only, Weak-only, Full, GT-Oracle)
  C. Fusion ablations (Full Noisy-OR, Max-score, No-Feathering, No-Scale-Gating, E2-Only, No-Seam-Merge)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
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


def _preextract_cache(
    val_paths: List[Path],
    images_dir: Path,
    labels_dir: Path,
    cfg,
    e1_engines: Dict[str, Path],
    e2_b9_engine: Path,
    conf_eval: float = 0.01,
) -> dict:
    r_e1s = {k: TrtEngineRunner(v) for k, v in e1_engines.items()}
    r_e2 = TrtEngineRunner(e2_b9_engine)
    n_tiles = cfg.grid.rows * cfg.grid.cols
    all_idxs = list(range(n_tiles))

    cache: List[dict] = []
    t0 = time.perf_counter()
    for idx, ipath in enumerate(val_paths):
        im = cv2.imread(str(ipath))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        gt = _load_yolo_gt(labels_dir / ipath.relative_to(images_dir).with_suffix(".txt"), iw, ih)
        tiles = build_tile_grid(ih, iw, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)
        img_t, scout_t, sc1, px1, py1 = _gpu_upload_and_letterbox_scout(im, cfg.grid.scout_size)

        e1_by_prec: Dict[str, List[Detection]] = {}
        for pk, runner in r_e1s.items():
            raw1 = runner.infer_cuda(scout_t)[0].float().cpu().numpy()
            e1_by_prec[pk] = decode_onnx_outputs_single(
                raw1[0], (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw),
                conf_thresh=conf_eval, source="e1", max_det=1000,
            )

        bt, meta = _gpu_crop_letterbox_batch(img_t, tiles, all_idxs, cfg.grid.tile_size, n_tiles)
        raw2 = r_e2.infer_cuda(bt)[0].float().cpu().numpy()
        pt = decode_batch_raw_to_tile_boxes(raw2, conf_thresh=conf_eval, input_hw=(cfg.grid.tile_size, cfg.grid.tile_size), max_det=500)
        e2_by_tile: Dict[int, List[Detection]] = {}
        for ti, dl, (sc, px, py, valid) in zip(all_idxs, pt, meta):
            if valid <= 0 or not dl:
                e2_by_tile[ti] = []
                continue
            gb = map_boxes_to_global(np.stack([d[0] for d in dl], axis=0), tiles[ti], sc, px, py)
            e2_by_tile[ti] = [
                Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), s, c, "e2", ti)
                for (_, s, c), b in zip(dl, gb)
            ]

        cache.append({
            "idx": idx, "ih": ih, "iw": iw, "gt": gt, "tiles": tiles,
            "e1": e1_by_prec, "e2_by_tile": e2_by_tile,
        })
    print(f"[cache] Extracted {len(cache)} val images ({len(e1_engines)} E1 + 9 E2 tiles) in {time.perf_counter()-t0:.1f}s")
    return {"items": cache}


def _select_tiles_policy(
    item: dict,
    e1_dets: List[Detection],
    policy: str,
    k_budget: int,
    base_rcfg: RouterConfig,
    rng: np.random.Generator,
) -> List[int]:
    tiles: List[TileSpec] = item["tiles"]
    n_tiles = len(tiles)
    if k_budget <= 0:
        return []
    if k_budget >= n_tiles:
        return list(range(n_tiles))
    if policy == "random":
        return sorted(int(x) for x in rng.choice(n_tiles, size=k_budget, replace=False))
    if policy == "fixed_center":
        # Center tile + cross neighbors (deterministic spatial prior)
        pref = [4, 1, 3, 5, 7, 0, 2, 6, 8]
        return pref[:k_budget]
    if policy == "gt_oracle_tiny":
        gt = item["gt"]
        if gt.shape[0] == 0:
            return []
        bw = np.maximum(0.0, gt[:, 2] - gt[:, 0])
        bh = np.maximum(0.0, gt[:, 3] - gt[:, 1])
        tiny = np.sqrt(bw * bh) < 32.0
        cx = 0.5 * (gt[:, 0] + gt[:, 2])
        cy = 0.5 * (gt[:, 1] + gt[:, 3])
        counts = np.zeros(n_tiles, dtype=np.float32)
        for ti, s in enumerate(tiles):
            m = (cx >= s.x1) & (cx <= s.x2) & (cy >= s.y1) & (cy <= s.y2)
            # Prioritize tiny objects heavily, break ties with total objects
            counts[ti] = float(np.sum(m & tiny)) * 10.0 + float(np.sum(m))
        order = np.argsort(-counts, kind="stable")
        return [int(i) for i in order if counts[i] > 0][:k_budget]

    b1 = np.asarray([[d.x1, d.y1, d.x2, d.y2] for d in e1_dets], dtype=np.float32) if e1_dets else np.zeros((0, 4), dtype=np.float32)
    s1 = np.asarray([d.score for d in e1_dets], dtype=np.float32) if e1_dets else np.zeros((0,), dtype=np.float32)
    rcfg = replace(base_rcfg, k_max=max(base_rcfg.k_max, k_budget))
    if policy == "density_only":
        rcfg = replace(rcfg, alpha_density=1.0, beta_uncertainty=0.0, gamma_weak=0.0)
    elif policy == "uncertainty_only":
        rcfg = replace(rcfg, alpha_density=0.0, beta_uncertainty=1.0, gamma_weak=0.0)
    elif policy == "weak_only":
        rcfg = replace(rcfg, alpha_density=0.0, beta_uncertainty=0.0, gamma_weak=1.0)
    elif policy == "no_weak":
        rcfg = replace(rcfg, alpha_density=0.533, beta_uncertainty=0.467, gamma_weak=0.0)
    elif policy == "full_router":
        pass
    else:
        raise ValueError(f"Unknown policy: {policy}")
    dec = route_tiles(b1, s1, tiles, item["ih"], item["iw"], rcfg, k_budget=k_budget)
    return dec.selected_indices


def _pairwise_iou_np(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    a1 = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    a2 = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    return inter / np.maximum(a1 + a2 - inter, 1e-9)


def _baseline_fuse(all_dets: List[Detection], mode: str, iou_thr: float = 0.55) -> np.ndarray:
    """Standard NMS, Gaussian Soft-NMS (sigma=0.5), or Solovyev WBF baseline over combined E1+E2 boxes."""
    if not all_dets:
        return np.zeros((0, 6), dtype=np.float32)
    arr = _dets_to_arr(all_dets)
    out_rows: List[np.ndarray] = []
    for cls_id in np.unique(arr[:, 5]):
        sub = arr[arr[:, 5] == cls_id]
        order = np.argsort(-sub[:, 4], kind="stable")
        sub = sub[order]
        if mode == "std_nms":
            keep = []
            rem = sub.copy()
            while rem.shape[0] > 0:
                best = rem[0]
                keep.append(best)
                if rem.shape[0] == 1:
                    break
                ious = _pairwise_iou_np(best[:4], rem[1:, :4])
                rem = rem[1:][ious < iou_thr]
            if keep:
                out_rows.append(np.stack(keep, axis=0))
        elif mode == "soft_nms":
            # Bodla et al. Gaussian Soft-NMS (sigma=0.5)
            rem = sub.copy()
            keep = []
            while rem.shape[0] > 0:
                idx = int(np.argmax(rem[:, 4]))
                best = rem[idx].copy()
                if best[4] < 0.01:
                    break
                keep.append(best)
                rem = np.delete(rem, idx, axis=0)
                if rem.shape[0] == 0:
                    break
                ious = _pairwise_iou_np(best[:4], rem[:, :4])
                rem[:, 4] *= np.exp(-(ious * ious) / 0.5)
                rem = rem[rem[:, 4] >= 0.01]
            if keep:
                out_rows.append(np.stack(keep, axis=0))
        elif mode == "wbf":
            # Solovyev et al. Weighted Boxes Fusion (IoU=0.55, per-cluster score-weighted boxes)
            clusters: List[List[np.ndarray]] = []
            fused_boxes: List[np.ndarray] = []
            fused_wsum: List[float] = []
            for row in sub:
                if not fused_boxes:
                    clusters.append([row])
                    fused_boxes.append(row[:4].copy())
                    fused_wsum.append(float(row[4]))
                    continue
                fb_arr = np.stack(fused_boxes, axis=0)
                ious = _pairwise_iou_np(row[:4], fb_arr)
                best_j = int(np.argmax(ious))
                if ious[best_j] >= iou_thr:
                    clusters[best_j].append(row)
                    w = float(row[4])
                    new_w = fused_wsum[best_j] + w
                    fused_boxes[best_j] = (fused_boxes[best_j] * fused_wsum[best_j] + row[:4] * w) / max(new_w, 1e-9)
                    fused_wsum[best_j] = new_w
                else:
                    clusters.append([row])
                    fused_boxes.append(row[:4].copy())
                    fused_wsum.append(float(row[4]))
            # Standard WBF consensus confidence: mean(scores) * min(len, 2) / 2 (2-expert E1+E2 consensus)
            rows_c = []
            for cl, fb in zip(clusters, fused_boxes):
                sc = sum(float(r[4]) for r in cl) / max(2.0, float(len(cl)))
                rows_c.append(np.array([fb[0], fb[1], fb[2], fb[3], min(1.0, sc), cls_id], dtype=np.float32))
            if rows_c:
                out_rows.append(np.stack(rows_c, axis=0))
        else:
            raise ValueError(f"Unknown baseline fusion mode: {mode}")
    return np.concatenate(out_rows, axis=0) if out_rows else np.zeros((0, 6), dtype=np.float32)


def _eval_baseline_fusion(
    items: List[dict],
    num_classes: int,
    e1_key: str,
    k_budget: int,
    policy: str,
    base_rcfg: RouterConfig,
    mode: str,
    iou_thr: float = 0.55,
    seed: int = 20261224,
) -> dict:
    rng = np.random.default_rng(seed)
    preds: Dict[int, np.ndarray] = {}
    gts: Dict[int, np.ndarray] = {}
    ks: List[int] = []
    for it in items:
        e1_dets = it["e1"][e1_key]
        sel = _select_tiles_policy(it, e1_dets, policy, k_budget, base_rcfg, rng)
        ks.append(len(sel))
        comb = list(e1_dets)
        for ti in sel:
            comb.extend(it["e2_by_tile"][ti])
        preds[it["idx"]] = _baseline_fuse(comb, mode=mode, iou_thr=iou_thr)
        gts[it["idx"]] = it["gt"]
    m = evaluate_detection_metrics(preds, gts, num_classes)
    m["avg_k"] = float(np.mean(ks)) if ks else 0.0
    return {k: round(v, 5) for k, v in m.items()}


def _eval_config(
    items: List[dict],
    num_classes: int,
    e1_key: str,
    k_budget: int,
    policy: str,
    base_rcfg: RouterConfig,
    fcfg: FusionConfig,
    use_e1: bool = True,
    seed: int = 20261224,
) -> dict:
    rng = np.random.default_rng(seed)
    preds: Dict[int, np.ndarray] = {}
    gts: Dict[int, np.ndarray] = {}
    ks: List[int] = []
    for it in items:
        e1_dets = it["e1"][e1_key]
        sel = _select_tiles_policy(it, e1_dets, policy, k_budget, base_rcfg, rng)
        ks.append(len(sel))
        e2_g: List[Detection] = []
        for ti in sel:
            e2_g.extend(it["e2_by_tile"][ti])
        fused = coverage_aware_fuse(e1_dets if use_e1 else [], e2_g, it["tiles"], sel, fcfg)
        preds[it["idx"]] = _dets_to_arr(fused)
        gts[it["idx"]] = it["gt"]
    m = evaluate_detection_metrics(preds, gts, num_classes)
    m["avg_k"] = float(np.mean(ks)) if ks else 0.0
    return {k: round(v, 5) for k, v in m.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "visdrone_bitscale.yaml")
    ap.add_argument("--e1-fp16", type=Path, default=ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_fp16.engine")
    ap.add_argument("--e1-fgcal", type=Path, default=ROOT / "engines" / "fgcal_trt" / "p1_e1_yolo26n_qdq_fgcal_kld.engine")
    ap.add_argument("--e2-b9", type=Path, default=ROOT / "engines" / "phase1" / "p1_e2_tile_b9_640_fp16.engine")
    ap.add_argument("--val-images", type=Path, default=ROOT / "data" / "visdrone" / "images" / "val")
    ap.add_argument("--val-labels", type=Path, default=ROOT / "data" / "visdrone" / "labels" / "val")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "phase2" / "ablations")
    ap.add_argument("--conf-eval", type=float, default=0.01)
    args = ap.parse_args()

    cfg = load_config(args.config)
    val_paths = sorted(p for p in args.val_images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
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
        score_mode="noisy_or",
    )

    cache = _preextract_cache(
        val_paths, args.val_images, args.val_labels, cfg,
        e1_engines={"fp16": args.e1_fp16, "qdq_fgcal_kld": args.e1_fgcal},
        e2_b9_engine=args.e2_b9,
        conf_eval=args.conf_eval,
    )
    items = cache["items"]
    results: dict = {"k_curve": {}, "router_ablation": {}, "fusion_ablation": {}}

    print("\n=== A. Budget K Curve (E2-tile + Noisy-OR) ===")
    for e1k in ("qdq_fgcal_kld", "fp16"):
        results["k_curve"][e1k] = {}
        for kb in (0, 1, 2, 3, 4, 6, 9):
            m = _eval_config(items, cfg.num_classes, e1k, kb, "full_router", rcfg, fcfg, use_e1=True)
            results["k_curve"][e1k][f"k{kb}"] = m
            print(f"  [{e1k:14s} K={kb}] avg_k={m['avg_k']:.2f} mAP50={m['mAP50']:.5f} 50-95={m['mAP50_95']:.5f} vt={m['AP50_vt']:.5f} t={m['AP50_t']:.5f}")

    print("\n=== B. Router Policy & Factor Ablation (K=4, E1=qdq_fgcal_kld) ===")
    for pol in ("random", "fixed_center", "density_only", "uncertainty_only", "weak_only", "no_weak", "full_router", "gt_oracle_tiny"):
        m = _eval_config(items, cfg.num_classes, "qdq_fgcal_kld", 4, pol, rcfg, fcfg, use_e1=True)
        results["router_ablation"][pol] = m
        print(f"  [{pol:18s}] avg_k={m['avg_k']:.2f} mAP50={m['mAP50']:.5f} 50-95={m['mAP50_95']:.5f} vt={m['AP50_vt']:.5f} t={m['AP50_t']:.5f}")

    print("\n=== C. Fusion Component Ablation (K=4, E1=qdq_fgcal_kld) ===")
    fusion_variants = [
        ("full_noisyor", fcfg, True),
        ("score_max", replace(fcfg, score_mode="max"), True),
        ("no_feathering", replace(fcfg, min_edge_weight=1.0), True),
        ("no_scale_gating", replace(fcfg, e1_tiny_penalty=1.0, e2_large_penalty=1.0), True),
        ("no_e1_tiny_pen", replace(fcfg, e1_tiny_penalty=1.0), True),
        ("no_e2_large_pen", replace(fcfg, e2_large_penalty=1.0), True),
        ("no_seam_merge", replace(fcfg, seam_iou_thresh=1.01), True),
        ("e2_only_routed", fcfg, False),
    ]
    for name, fc, ue1 in fusion_variants:
        m = _eval_config(items, cfg.num_classes, "qdq_fgcal_kld", 4, "full_router", rcfg, fc, use_e1=ue1)
        results["fusion_ablation"][name] = m
        print(f"  [{name:18s}] mAP50={m['mAP50']:.5f} 50-95={m['mAP50_95']:.5f} vt={m['AP50_vt']:.5f} t={m['AP50_t']:.5f} s={m['AP50_s']:.5f} m={m['AP50_m']:.5f}")
    for bname, bmode in (("std_nms_055", "std_nms"), ("soft_nms_gauss", "soft_nms"), ("wbf_055", "wbf")):
        m = _eval_baseline_fusion(items, cfg.num_classes, "qdq_fgcal_kld", 4, "full_router", rcfg, mode=bmode, iou_thr=0.55)
        results["fusion_ablation"][bname] = m
        print(f"  [{bname:18s}] mAP50={m['mAP50']:.5f} 50-95={m['mAP50_95']:.5f} vt={m['AP50_vt']:.5f} t={m['AP50_t']:.5f} s={m['AP50_s']:.5f} m={m['AP50_m']:.5f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "visdrone_single_factor_ablations.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Flat CSV summary
    csv_path = args.out_dir / "visdrone_single_factor_ablations.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "variant", "avg_k", "mAP50", "mAP50_95", "AP50_vt", "AP50_t", "AP50_s", "AP50_m"])
        for e1k, kv in results["k_curve"].items():
            for kk, mm in kv.items():
                w.writerow([f"k_curve_{e1k}", kk, mm["avg_k"], mm["mAP50"], mm["mAP50_95"], mm["AP50_vt"], mm["AP50_t"], mm["AP50_s"], mm["AP50_m"]])
        for grp in ("router_ablation", "fusion_ablation"):
            for kk, mm in results[grp].items():
                w.writerow([grp, kk, mm["avg_k"], mm["mAP50"], mm["mAP50_95"], mm["AP50_vt"], mm["AP50_t"], mm["AP50_s"], mm["AP50_m"]])
    print(f"\nSaved {out_json} and {csv_path}")


if __name__ == "__main__":
    main()
