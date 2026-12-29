#!/usr/bin/env python3
"""SINGLE FINAL SEALED-TEST EVALUATOR + PAPER VISUAL CASE LIBRARY (Three-Piece Kit).

HARD GOVERNANCE GATE:
  - Must pass --confirm-audit-passed R2_0_P0_PASS (only run AFTER Independent Blind Audit Round-2 passes with 0 P0!).
  - Refuses to overwrite an existing sealed_test_final_report.json unless explicitly overridden via --force-rerun.
  - Evaluates ONCE across all 3 publicly labeled sealed test splits:
      1. VisDrone2019-DET test-dev (1,610 imgs)
      2. HIT-UAV Thermal IR test (579 imgs)
      3. UAVDT sequence-disjoint continuous stride-1 test (16,592 frames, 20 held-out sequences)
    (AI-TOD-v2 test has no public GT labels; official val 2,804 imgs is reported per community standard.)
  - Saves per-image .npz prediction caches for sealed-test paired COCO bootstrap (B=2000, Holm-Bonferroni).
  - Exports Paper Visual Case Library Three-Piece Kit (outputs/visual_cases/):
      - raw/<case_id>.png              (clean unannotated images, zero burned-in text/borders)
      - sheets/<category>_sheet_*.png  (annotated contact sheets for fast human curation)
      - visual_cases_metadata.{csv,json}
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bitscale_moe.config import load_config
from bitscale_moe.elastic_k import ElasticKConfig, ElasticKController
from bitscale_moe.fusion import FusionConfig, coverage_aware_fuse_arrays
from bitscale_moe.metrics import (
    box_iou_matrix,
    draw_bootstrap_weights,
    eval_coco_bootstrap_samples,
    eval_coco_cache_weighted,
    evaluate_detection_metrics,
    paired_coco_bootstrap,
    precompute_coco_bootstrap_cache,
    summarize_latencies,
    summarize_paired_bootstrap_samples,
)
from bitscale_moe.routing import RouterConfig, route_tiles
from bitscale_moe.tiling import build_tile_grid
from bitscale_moe.trt_runtime import (
    TrtEngineRunner,
    decode_batch_raw_to_global_arrays,
    decode_onnx_outputs_array,
)
from eval_3seed_bootstrap import holm_bonferroni, load_pred_cache, save_pred_cache
from eval_uavdt_elastick import _decode_attr_tags, _group_images_by_seq
from export_preds_npz import _list_images, run_bitscale_preds, run_sahi_preds, run_single_engine_preds
from phase0_probe import _gpu_crop_letterbox_batch, _gpu_upload_and_letterbox_scout, _load_yolo_gt


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _count_tp_fp_fn(
    pred: np.ndarray,
    gt: np.ndarray,
    conf_thr: float = 0.25,
    iou_thr: float = 0.50,
    area_max: Optional[float] = None,
) -> Tuple[int, int, int]:
    """Quick per-image TP/FP/FN counter for visual-case selection (NOT used for COCO mAP)."""
    if gt.size == 0:
        p_keep = pred[pred[:, 4] >= conf_thr] if pred.size else pred
        return 0, int(len(p_keep)), 0
    g_use = gt
    if area_max is not None:
        ga = (gt[:, 2] - gt[:, 0]).clip(min=0) * (gt[:, 3] - gt[:, 1]).clip(min=0)
        g_use = gt[ga < area_max]
    if g_use.size == 0:
        return 0, 0, 0
    if pred.size == 0:
        return 0, 0, int(len(g_use))
    p = pred[pred[:, 4] >= conf_thr]
    if p.size == 0:
        return 0, 0, int(len(g_use))
    order = np.argsort(-p[:, 4])
    p = p[order]
    matched = np.zeros(len(g_use), dtype=bool)
    tp = 0
    fp = 0
    for row in p:
        cls_id = int(row[5])
        cand = np.where((g_use[:, 4].astype(int) == cls_id) & (~matched))[0]
        if cand.size == 0:
            fp += 1
            continue
        ious = box_iou_matrix(row[None, :4], g_use[cand, :4])[0]
        best_j = int(np.argmax(ious))
        if ious[best_j] >= iou_thr:
            matched[cand[best_j]] = True
            tp += 1
        else:
            fp += 1
    fn = int((~matched).sum())
    return tp, fp, fn


def _draw_overlay(
    im_bgr: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    conf_thr: float = 0.25,
    tiles_xyxy: Optional[List[Tuple[int, int, int, int]]] = None,
    title: str = "",
) -> np.ndarray:
    canvas = im_bgr.copy()
    # Draw selected tiles in cyan dashed-style border
    if tiles_xyxy:
        for (x1, y1, x2, y2) in tiles_xyxy:
            cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (255, 220, 0), 2)
    # Draw GT in green
    if gt.size:
        for row in gt:
            x1, y1, x2, y2 = [int(round(v)) for v in row[:4]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 1)
    # Draw predictions in orange-red
    if pred.size:
        p = pred[pred[:, 4] >= conf_thr]
        for row in p:
            x1, y1, x2, y2 = [int(round(v)) for v in row[:4]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 90, 255), 2)
    if title:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (18, 18, 18), -1)
        cv2.putText(canvas, title[:92], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
    return canvas


def _save_contact_sheets(
    panels: List[Tuple[str, np.ndarray]],
    out_dir: Path,
    category: str,
    cols: int = 3,
    rows_per_sheet: int = 4,
    thumb_w: int = 480,
    thumb_h: int = 300,
) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    per_sheet = cols * rows_per_sheet
    for s_idx in range(0, len(panels), per_sheet):
        chunk = panels[s_idx : s_idx + per_sheet]
        n_rows = math.ceil(len(chunk) / cols)
        sheet = np.full((n_rows * thumb_h, cols * thumb_w, 3), 24, dtype=np.uint8)
        for i, (_, img) in enumerate(chunk):
            r, c = divmod(i, cols)
            resized = cv2.resize(img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
            sheet[r * thumb_h : (r + 1) * thumb_h, c * thumb_w : (c + 1) * thumb_w] = resized
        sp = out_dir / f"{category}_sheet_{s_idx // per_sheet + 1:02d}.png"
        cv2.imwrite(str(sp), sheet)
        saved.append(str(sp))
    return saved


def _paired_bootstrap_suite(
    primary_key: str,
    baseline_keys: Sequence[str],
    caches: Dict[str, dict],
    metrics: Tuple[str, ...] = ("mAP50", "mAP50_95", "AP50_vt", "AP50_t"),
    n_boot: int = 2000,
    seed: int = 20261224,
    sample_memo: Optional[Dict[str, Tuple[Dict[str, float], Dict[str, np.ndarray]]]] = None,
) -> dict:
    if primary_key not in caches:
        return {}
    valid_b = [bk for bk in baseline_keys if bk in caches]
    if not valid_b:
        return {}
    n_imgs = len(caches[primary_key]["img_ids"])
    ones = np.ones((n_imgs,), dtype=np.int64)
    weights = draw_bootstrap_weights(n_imgs, n_boot, seed)
    memo = sample_memo if sample_memo is not None else {}

    def _get(k: str) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
        if k not in memo:
            obs_all = eval_coco_cache_weighted(caches[k], ones)
            obs = {m: float(obs_all[m]) for m in metrics}
            samps = eval_coco_bootstrap_samples([caches[k]], weights, metrics=metrics)
            memo[k] = (obs, samps)
        return memo[k]

    obs_a, samps_a = _get(primary_key)
    out: Dict[str, dict] = {}
    raw_p: Dict[str, Dict[str, float]] = {mk: {} for mk in metrics}
    for bk in valid_b:
        obs_b, samps_b = _get(bk)
        res = summarize_paired_bootstrap_samples(obs_a, obs_b, samps_a, samps_b, metrics)
        out[bk] = res
        for mk in metrics:
            raw_p[mk][bk] = res[mk]["p_value"]
    for mk in metrics:
        if raw_p[mk]:
            adj = holm_bonferroni(raw_p[mk])
            for bk in adj:
                out[bk][mk]["holm_p"] = adj[bk]
    return out


def _eval_uavdt_test_stream(
    cfg,
    seq_frames: Dict[str, List[Path]],
    seq_attrs: Dict[str, List[int]],
    labels_dir: Path,
    e1_engine: Path,
    e2_runners: Dict[int, TrtEngineRunner],
    rcfg: RouterConfig,
    fcfg: FusionConfig,
    ecfg: ElasticKConfig,
    conf_eval: float,
    cache_dir: Path,
    tag: str,
) -> Tuple[dict, Dict[str, dict], List[dict]]:
    r_e1 = TrtEngineRunner(e1_engine)
    # Warmup all runners
    first_seq = next(iter(seq_frames.values()), [])
    if first_seq:
        im0 = cv2.imread(str(first_seq[0]))
        if im0 is not None:
            ih0, iw0 = im0.shape[:2]
            t0_tiles = build_tile_grid(ih0, iw0, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)
            for _ in range(20):
                img_t0, scout_t0, _, _, _ = _gpu_upload_and_letterbox_scout(im0, cfg.grid.scout_size)
                _ = r_e1.infer_cuda(scout_t0)
                for bs_w, r_w in e2_runners.items():
                    bt0, _ = _gpu_crop_letterbox_batch(img_t0, t0_tiles, list(range(bs_w)), cfg.grid.tile_size, bs_w)
                    _ = r_w.infer_cuda(bt0)
            torch.cuda.synchronize()

    runs_out: Dict[str, dict] = {}
    boot_caches: Dict[str, dict] = {}
    elastic_frame_meta: List[dict] = []

    modes: List[Tuple[str, Optional[int]]] = [("static", 0), ("static", 1), ("static", 2), ("static", 4), ("elastic", None)]
    for mode, static_k in modes:
        mkey = mode if static_k is None else f"static_k{static_k}"
        ctrl = ElasticKController(ecfg)
        preds_all: Dict[int, np.ndarray] = {}
        gts_all: Dict[int, np.ndarray] = {}
        tag_preds: Dict[str, Dict[int, np.ndarray]] = defaultdict(dict)
        tag_gts: Dict[str, Dict[int, np.ndarray]] = defaultdict(dict)
        tag_k: Dict[str, List[int]] = defaultdict(list)
        lat_ms: List[float] = []
        k_used_all: List[int] = []
        k_hist: Counter = Counter()
        total_switches = 0
        total_frames = 0
        n_gt_vt = 0

        g_idx = 0
        for seq_id, frames in seq_frames.items():
            ctrl.reset()
            prev_k: Optional[int] = None
            tags = _decode_attr_tags(seq_attrs.get(seq_id, []))
            for f_i, ipath in enumerate(frames):
                im = cv2.imread(str(ipath))
                if im is None:
                    continue
                ih, iw = im.shape[:2]
                gt = _load_yolo_gt(labels_dir / ipath.with_suffix(".txt").name, iw, ih)
                if gt.size:
                    ga = (gt[:, 2] - gt[:, 0]).clip(min=0) * (gt[:, 3] - gt[:, 1]).clip(min=0)
                    n_gt_vt += int((ga < 64.0).sum())
                tiles = build_tile_grid(ih, iw, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                img_t, scout_t, sc1, px1, py1 = _gpu_upload_and_letterbox_scout(im, cfg.grid.scout_size)
                raw1 = r_e1.infer_cuda(scout_t)[0].float().cpu().numpy()
                e1_arr = decode_onnx_outputs_array(
                    raw1[0], (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw),
                    conf_thresh=conf_eval, max_det=1000,
                )
                max_k = max(e2_runners.keys())
                if mode == "elastic":
                    probe = route_tiles(e1_arr[:, :4], e1_arr[:, 4], tiles, ih, iw, rcfg, k_budget=max_k, top_m_complexity=cfg.elastic.top_m_tiles)
                    k_t = ctrl.step(probe.complexity_signal)
                    sel = probe.selected_indices[:k_t]
                else:
                    k_t = int(static_k or 0)
                    if k_t > 0:
                        probe = route_tiles(e1_arr[:, :4], e1_arr[:, 4], tiles, ih, iw, rcfg, k_budget=k_t, top_m_complexity=cfg.elastic.top_m_tiles)
                        sel = probe.selected_indices
                    else:
                        sel = []

                if prev_k is not None and k_t != prev_k:
                    total_switches += 1
                prev_k = k_t

                e2_arr = np.zeros((0, 6), dtype=np.float32)
                e2_ti = np.zeros((0,), dtype=np.int32)
                if sel:
                    avail_bs = sorted(b for b in e2_runners if b >= len(sel))
                    bs = avail_bs[0] if avail_bs else max_k
                    sel = sel[:bs]
                    bt, meta = _gpu_crop_letterbox_batch(img_t, tiles, sel, cfg.grid.tile_size, bs)
                    raw2 = e2_runners[bs].infer_cuda(bt)[0].float().cpu().numpy()
                    e2_arr, e2_ti = decode_batch_raw_to_global_arrays(
                        raw2, sel, tiles, meta, conf_thresh=conf_eval,
                        input_hw=(cfg.grid.tile_size, cfg.grid.tile_size), max_det=500,
                    )
                p_arr = coverage_aware_fuse_arrays(e1_arr, e2_arr, e2_ti, tiles, sel, fcfg)
                torch.cuda.synchronize()
                lat_ms.append((time.perf_counter() - t0) * 1000.0)

                preds_all[g_idx] = p_arr
                gts_all[g_idx] = gt
                k_used_all.append(len(sel))
                k_hist[str(len(sel))] += 1
                for tg in tags:
                    tag_preds[tg][g_idx] = p_arr
                    tag_gts[tg][g_idx] = gt
                    tag_k[tg].append(len(sel))
                # Record sampled candidate frames for Elastic-K visual cases (every 200th frame)
                if mode == "elastic" and tag == "qdq_fgcal_kld" and (f_i % 200 == 10):
                    tp, fp, fn = _count_tp_fp_fn(p_arr, gt)
                    elastic_frame_meta.append({
                        "path": str(ipath),
                        "seq_id": seq_id,
                        "tags": tags,
                        "k_t": int(len(sel)),
                        "sel": list(sel),
                        "gt": gt,
                        "pred": p_arr,
                        "tp": tp, "fp": fp, "fn": fn,
                    })
                g_idx += 1
                total_frames += 1

        m_all = evaluate_detection_metrics(preds_all, gts_all, cfg.num_classes)
        m_round = {k: round(v, 5) for k, v in m_all.items()}
        if n_gt_vt == 0:
            m_round["AP50_vt_note"] = "N/A (0 GT boxes with area < 64 px^2)"
        slices = {}
        for tg in sorted(tag_preds.keys()):
            mt = evaluate_detection_metrics(tag_preds[tg], tag_gts[tg], cfg.num_classes)
            slices[tg] = {
                "frames": len(tag_preds[tg]),
                "avg_k": round(float(np.mean(tag_k[tg])), 4) if tag_k[tg] else 0.0,
                "metrics": {k: round(v, 5) for k, v in mt.items()},
            }
        runs_out[mkey] = {
            "mode": mkey,
            "frames": total_frames,
            "n_gt_vt": n_gt_vt,
            "avg_k": round(float(np.mean(k_used_all)), 4) if k_used_all else 0.0,
            "k_hist": dict(sorted(k_hist.items())),
            "switches_per_100_frames": round(100.0 * total_switches / max(total_frames, 1), 3),
            "metrics": m_round,
            "latency_ms": {k: round(v, 3) for k, v in summarize_latencies(lat_ms).items()},
            "slices": slices,
        }
        print(
            f"[UAVDT test | {tag:14s} | {mkey:10s}] avg_k={runs_out[mkey]['avg_k']:.3f} "
            f"sw/100f={runs_out[mkey]['switches_per_100_frames']:.2f} "
            f"mAP50={m_round['mAP50']:.4f} 50-95={m_round['mAP50_95']:.4f} "
            f"AP50_t={m_round['AP50_t']:.4f} p50={runs_out[mkey]['latency_ms']['p50_ms']:.2f}ms"
        )
        # Save key .npz caches (static_k0, static_k2, static_k4, elastic_k) for paired bootstrap
        if mkey in {"static_k0", "static_k2", "static_k4", "elastic"}:
            save_pred_cache(cache_dir / f"uavdt_{tag}_{mkey}.npz", preds_all, gts_all)
            boot_caches[mkey] = precompute_coco_bootstrap_cache(
                preds_all, gts_all, cfg.num_classes, img_ids=sorted(gts_all.keys()), bins=("all", "t")
            )
    return runs_out, boot_caches, elastic_frame_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--confirm-audit-passed",
        type=str,
        required=True,
        help="Hard governance token: must be exact string 'R2_0_P0_PASS' after blind audit approval.",
    )
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "sealed_test")
    ap.add_argument("--visual-dir", type=Path, default=ROOT / "outputs" / "visual_cases")
    ap.add_argument("--conf-eval", type=float, default=0.01)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--force-rerun", action="store_true")
    args = ap.parse_args()

    if args.confirm_audit_passed != "R2_0_P0_PASS":
        raise SystemExit("BLOCKED: --confirm-audit-passed must equal 'R2_0_P0_PASS' (0-P0 Blind Audit gate).")

    report_path = args.out_dir / "sealed_test_final_report.json"
    if report_path.exists() and not args.force_rerun:
        raise SystemExit(f"BLOCKED: {report_path} already exists! Sealed test may only be evaluated once.")

    cache_dir = args.out_dir / "pred_caches"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "audit_token": args.confirm_audit_passed,
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "conf_eval": args.conf_eval,
        "n_boot": args.n_boot,
        "datasets": {},
    }

    # =========================================================================
    # 1. VisDrone2019-DET test-dev (1,610 images)
    # =========================================================================
    print("=================================================================")
    print(" [1/4] SEALED TEST: VisDrone2019-DET test-dev (1,610 images)")
    print("=================================================================")
    vd_cfg = load_config(ROOT / "configs" / "visdrone_bitscale.yaml")
    vd_img_dir = ROOT / "data" / "visdrone" / "images" / "test"
    vd_lbl_dir = ROOT / "data" / "visdrone" / "labels" / "test"
    vd_paths = _list_images(vd_img_dir)
    vd_rcfg = RouterConfig(
        alpha_density=vd_cfg.router.alpha_density,
        beta_uncertainty=vd_cfg.router.beta_uncertainty,
        gamma_weak=vd_cfg.router.gamma_weak,
        small_area_ratio=vd_cfg.router.small_area_ratio,
        conf_low=vd_cfg.router.conf_low,
        conf_high=vd_cfg.router.conf_high,
        conformal_threshold=vd_cfg.router.conformal_threshold,
        min_score_threshold=vd_cfg.router.min_score_threshold,
        k_max=vd_cfg.router.k_max,
    )
    vd_fcfg = FusionConfig(
        ramp_margin_ratio=vd_cfg.fusion.ramp_margin_ratio,
        min_edge_weight=vd_cfg.fusion.min_edge_weight,
        handoff_px=vd_cfg.fusion.handoff_px,
        seam_iou_thresh=vd_cfg.fusion.seam_iou_thresh,
        e1_tiny_penalty=vd_cfg.fusion.e1_tiny_penalty,
        e2_large_penalty=vd_cfg.fusion.e2_large_penalty,
    )

    vd_results: Dict[str, dict] = {}
    vd_preds_store: Dict[str, Dict[int, np.ndarray]] = {}
    vd_gts: Dict[int, np.ndarray] = {}
    vd_routed_k4: Dict[int, List[int]] = {}
    vd_boot_caches: Dict[str, dict] = {}

    vd_single_specs = [
        ("yolo11n_640_fp16", ROOT / "engines/phase2/visdrone_yolo11n_fp16.engine", 640),
        ("yolo26s_640_fp16", ROOT / "engines/fgcal_trt/p2_visdrone_yolo26s_fp16.engine", 640),
        ("e1_640_fp16", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_fp16.engine", 640),
        ("e1_640_trt_entropy", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_trt_implicit_entropy.engine", 640),
        ("e1_640_qdq_kld", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_qdq_kld.engine", 640),
        ("e1_640_qdq_mse", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_qdq_mse.engine", 640),
        ("e1_640_qdq_fgcal_kld", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_qdq_fgcal_kld.engine", 640),
        ("e1_640_qdq_fgcal_kld_sal", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_qdq_fgcal_kld_sal.engine", 640),
        ("e1_640_mp_qdq_fgcal_kld", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_mp_qdq_fgcal_kld.engine", 640),
        ("native_p2_1280_fp16", ROOT / "engines/fgcal_trt/p2_visdrone_native_p2_1280_fp16.engine", 1280),
        ("native_p2_1280_trt_entropy", ROOT / "engines/fgcal_trt/p2_visdrone_native_p2_1280_trt_implicit_entropy.engine", 1280),
        ("native_p2_1280_qdq_kld", ROOT / "engines/fgcal_trt/p2_visdrone_native_p2_1280_qdq_kld.engine", 1280),
        ("native_p2_1280_qdq_mse", ROOT / "engines/fgcal_trt/p2_visdrone_native_p2_1280_qdq_mse.engine", 1280),
        ("native_p2_1280_qdq_fgcal_kld", ROOT / "engines/fgcal_trt/p2_visdrone_native_p2_1280_qdq_fgcal_kld.engine", 1280),
        ("native_p2_1280_qdq_fgcal_kld_sal", ROOT / "engines/fgcal_trt/p2_visdrone_native_p2_1280_qdq_fgcal_kld_sal.engine", 1280),
        ("native_p2_1280_qdq_fgcal_mse_sal", ROOT / "engines/fgcal_trt/p2_visdrone_native_p2_1280_qdq_fgcal_mse_sal.engine", 1280),
        ("native_p2_1280_mp_qdq_fgcal_mse", ROOT / "engines/fgcal_trt/p2_visdrone_native_p2_1280_mp_qdq_fgcal_mse.engine", 1280),
        ("native_p2_1280_mp_qdq_fgcal_mse_sal", ROOT / "engines/fgcal_trt/p2_visdrone_native_p2_1280_mp_qdq_fgcal_mse_sal.engine", 1280),
        ("repro_e2_tile_1280_fp16", ROOT / "engines/phase2/repro_e2_tile/repro_e2_tile_b1_1280_fp16.engine", 1280),
    ]
    for name, ep, sz in vd_single_specs:
        if not ep.exists():
            print(f"  [SKIP missing] {name}: {ep}")
            continue
        npz_p = cache_dir / f"visdrone_test_{name}.npz"
        if npz_p.exists():
            preds, gts = load_pred_cache(npz_p)
        else:
            r = TrtEngineRunner(ep)
            preds, gts = run_single_engine_preds(r, vd_paths, vd_img_dir, vd_lbl_dir, imgsz=sz, conf_eval=args.conf_eval)
            save_pred_cache(npz_p, preds, gts)
        vd_gts = gts
        m = {k: round(v, 5) for k, v in evaluate_detection_metrics(preds, gts, vd_cfg.num_classes).items()}
        vd_results[name] = m
        vd_boot_caches[name] = precompute_coco_bootstrap_cache(preds, gts, vd_cfg.num_classes, img_ids=sorted(gts.keys()))
        if name in {"e1_640_fp16", "e1_640_trt_entropy", "e1_640_qdq_fgcal_kld", "native_p2_1280_fp16"}:
            vd_preds_store[name] = preds
        print(f"  [VisDrone test | {name:32s}] mAP50={m['mAP50']:.4f} 50-95={m['mAP50_95']:.4f} vt={m['AP50_vt']:.4f} t={m['AP50_t']:.4f}")

    # SAHI 3x3
    e2_b9_ep = ROOT / "engines/phase2/repro_e2_tile/repro_e2_tile_b9_640_fp16.engine"
    if e2_b9_ep.exists():
        sahi_npz = cache_dir / "visdrone_test_sahi_3x3_fp16.npz"
        if sahi_npz.exists():
            preds, gts = load_pred_cache(sahi_npz)
        else:
            r_b9 = TrtEngineRunner(e2_b9_ep)
            preds, gts = run_sahi_preds(r_b9, vd_paths, vd_img_dir, vd_lbl_dir, vd_cfg, vd_fcfg, conf_eval=args.conf_eval)
            save_pred_cache(sahi_npz, preds, gts)
        m = {k: round(v, 5) for k, v in evaluate_detection_metrics(preds, gts, vd_cfg.num_classes).items()}
        vd_results["sahi_3x3_fp16"] = m
        vd_boot_caches["sahi_3x3_fp16"] = precompute_coco_bootstrap_cache(preds, gts, vd_cfg.num_classes, img_ids=sorted(gts.keys()))
        print(f"  [VisDrone test | {'sahi_3x3_fp16':32s}] mAP50={m['mAP50']:.4f} 50-95={m['mAP50_95']:.4f} vt={m['AP50_vt']:.4f} t={m['AP50_t']:.4f}")

    # BitScale-MoE K=2 & K=4
    e2_b2_ep = ROOT / "engines/phase2/repro_e2_tile/repro_e2_tile_b2_640_fp16.engine"
    e2_b4_ep = ROOT / "engines/phase2/repro_e2_tile/repro_e2_tile_b4_640_fp16.engine"
    r_e2_b2 = TrtEngineRunner(e2_b2_ep) if e2_b2_ep.exists() else None
    r_e2_b4 = TrtEngineRunner(e2_b4_ep) if e2_b4_ep.exists() else None
    bs_specs = [
        ("bitscale_k4_fp16", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_fp16.engine", 4, r_e2_b4),
        ("bitscale_k4_qdq_kld", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_qdq_kld.engine", 4, r_e2_b4),
        ("bitscale_k4_qdq_mse", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_qdq_mse.engine", 4, r_e2_b4),
        ("bitscale_k4_fgcal_kld", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_qdq_fgcal_kld.engine", 4, r_e2_b4),
        ("bitscale_k4_fgcal_kld_sal", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_qdq_fgcal_kld_sal.engine", 4, r_e2_b4),
        ("bitscale_k2_fp16", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_fp16.engine", 2, r_e2_b2),
        ("bitscale_k2_fgcal_kld", ROOT / "engines/fgcal_trt/p1_e1_yolo26n_qdq_fgcal_kld.engine", 2, r_e2_b2),
    ]
    for name, e1_ep, kb, r_e2 in bs_specs:
        if r_e2 is None or not e1_ep.exists():
            continue
        bs_npz = cache_dir / f"visdrone_test_{name}.npz"
        if bs_npz.exists() and name != "bitscale_k4_fgcal_kld":
            preds, gts = load_pred_cache(bs_npz)
            routed = {}
        else:
            r_e1 = TrtEngineRunner(e1_ep)
            preds, gts, routed = run_bitscale_preds(
                r_e1, r_e2, vd_paths, vd_img_dir, vd_lbl_dir, vd_cfg, kb, vd_rcfg, vd_fcfg, conf_eval=args.conf_eval
            )
            save_pred_cache(bs_npz, preds, gts)
        m = {k: round(v, 5) for k, v in evaluate_detection_metrics(preds, gts, vd_cfg.num_classes).items()}
        if routed:
            m["avg_k_used"] = round(float(np.mean([len(v) for v in routed.values()])), 4)
        vd_results[name] = m
        vd_boot_caches[name] = precompute_coco_bootstrap_cache(preds, gts, vd_cfg.num_classes, img_ids=sorted(gts.keys()))
        if name == "bitscale_k4_fgcal_kld":
            vd_preds_store[name] = preds
            vd_routed_k4 = routed
        print(f"  [VisDrone test | {name:32s}] mAP50={m['mAP50']:.4f} 50-95={m['mAP50_95']:.4f} vt={m['AP50_vt']:.4f} t={m['AP50_t']:.4f} avg_k={m.get('avg_k_used', float('nan')):.2f}")

    print("  [VisDrone test] Running paired COCO bootstrap (B=%d)..." % args.n_boot)
    vd_boot_memo: dict = {}
    report["datasets"]["visdrone_test_dev"] = {
        "n_images": len(vd_gts),
        "metrics": vd_results,
        "bootstrap_e1_ptq": _paired_bootstrap_suite(
            "e1_640_qdq_fgcal_kld",
            ["e1_640_trt_entropy", "e1_640_qdq_kld", "e1_640_qdq_mse", "e1_640_fp16"],
            vd_boot_caches, n_boot=args.n_boot, sample_memo=vd_boot_memo,
        ),
        "bootstrap_native_p2_1280_ptq": _paired_bootstrap_suite(
            "native_p2_1280_qdq_fgcal_kld",
            ["native_p2_1280_trt_entropy", "native_p2_1280_qdq_kld", "native_p2_1280_qdq_mse", "native_p2_1280_fp16"],
            vd_boot_caches, n_boot=args.n_boot, sample_memo=vd_boot_memo,
        ),
        "bootstrap_bitscale_k4": _paired_bootstrap_suite(
            "bitscale_k4_fgcal_kld",
            ["e1_640_fp16", "yolo11n_640_fp16", "yolo26s_640_fp16", "bitscale_k4_qdq_kld", "bitscale_k4_qdq_mse", "sahi_3x3_fp16", "native_p2_1280_fp16", "bitscale_k4_fp16"],
            vd_boot_caches, n_boot=args.n_boot, sample_memo=vd_boot_memo,
        ),
    }
    _atomic_json(report_path, report)

    # =========================================================================
    # 2. HIT-UAV Thermal IR test (579 images)
    # =========================================================================
    print("=================================================================")
    print(" [2/4] SEALED TEST: HIT-UAV Thermal IR test (579 images)")
    print("=================================================================")
    hit_cfg = load_config(ROOT / "configs" / "hituav_bitscale.yaml")
    hit_img_dir = ROOT / "data" / "hituav" / "images" / "test"
    hit_lbl_dir = ROOT / "data" / "hituav" / "labels" / "test"
    hit_paths = _list_images(hit_img_dir)
    hit_results: Dict[str, dict] = {}
    hit_boot_caches: Dict[str, dict] = {}
    hit_preds_store: Dict[str, Dict[int, np.ndarray]] = {}
    hit_gts: Dict[int, np.ndarray] = {}

    for prefix in ("hituav_e1_yolo26n", "hituav_e2_yolo26n_p2"):
        for v in (
            "fp16", "trt_implicit_entropy", "qdq_kld", "qdq_mse",
            "qdq_fgcal_kld", "qdq_fgcal_kld_sal", "qdq_fgcal_mse", "qdq_fgcal_mse_sal",
            "mp_qdq_fgcal_kld", "mp_qdq_fgcal_mse",
        ):
            ep = ROOT / "engines" / "fgcal_trt" / f"{prefix}_{v}.engine"
            if not ep.exists():
                continue
            key = f"{prefix}_{v}"
            r = TrtEngineRunner(ep)
            preds, gts = run_single_engine_preds(r, hit_paths, hit_img_dir, hit_lbl_dir, imgsz=640, conf_eval=args.conf_eval)
            hit_gts = gts
            m = {k: round(v_, 5) for k, v_ in evaluate_detection_metrics(preds, gts, hit_cfg.num_classes).items()}
            hit_results[key] = m
            save_pred_cache(cache_dir / f"hituav_test_{key}.npz", preds, gts)
            hit_boot_caches[key] = precompute_coco_bootstrap_cache(preds, gts, hit_cfg.num_classes, img_ids=sorted(gts.keys()))
            if key in {"hituav_e2_yolo26n_p2_trt_implicit_entropy", "hituav_e2_yolo26n_p2_qdq_fgcal_kld", "hituav_e2_yolo26n_p2_qdq_fgcal_kld_sal"}:
                hit_preds_store[key] = preds
            print(f"  [HIT-UAV test  | {key:42s}] mAP50={m['mAP50']:.4f} 50-95={m['mAP50_95']:.4f} vt={m['AP50_vt']:.4f} t={m['AP50_t']:.4f}")

    report["datasets"]["hituav_test"] = {
        "n_images": len(hit_gts),
        "metrics": hit_results,
        "bootstrap_e1": _paired_bootstrap_suite(
            "hituav_e1_yolo26n_qdq_fgcal_kld",
            ["hituav_e1_yolo26n_trt_implicit_entropy", "hituav_e1_yolo26n_qdq_kld", "hituav_e1_yolo26n_qdq_mse", "hituav_e1_yolo26n_fp16"],
            hit_boot_caches, n_boot=args.n_boot,
        ),
        "bootstrap_e2_p2": _paired_bootstrap_suite(
            "hituav_e2_yolo26n_p2_qdq_fgcal_kld",
            ["hituav_e2_yolo26n_p2_trt_implicit_entropy", "hituav_e2_yolo26n_p2_qdq_kld", "hituav_e2_yolo26n_p2_qdq_mse", "hituav_e2_yolo26n_p2_fp16"],
            hit_boot_caches, n_boot=args.n_boot,
        ),
    }
    _atomic_json(report_path, report)

    # =========================================================================
    # 3. UAVDT test (16,592 stride-1 continuous frames, 20 held-out sequences)
    # =========================================================================
    print("=================================================================")
    print(" [3/4] SEALED TEST: UAVDT test (16,592 stride-1 continuous frames)")
    print("=================================================================")
    uav_cfg = load_config(ROOT / "configs" / "uavdt_stream.yaml")
    uav_root = Path(os.path.abspath(ROOT / uav_cfg.data_root)) if not Path(uav_cfg.data_root).is_absolute() else Path(uav_cfg.data_root)
    uav_audit = json.loads((uav_root / "conversion_audit.json").read_text(encoding="utf-8"))
    uav_seq_attrs = uav_audit.get("seq_attrs", {})
    uav_seq_frames = _group_images_by_seq(uav_root / "images" / "test", max_frames_per_seq=0)
    uav_lbl_dir = uav_root / "labels" / "test"
    uav_rcfg = RouterConfig(
        alpha_density=uav_cfg.router.alpha_density,
        beta_uncertainty=uav_cfg.router.beta_uncertainty,
        gamma_weak=uav_cfg.router.gamma_weak,
        small_area_ratio=uav_cfg.router.small_area_ratio,
        conf_low=uav_cfg.router.conf_low,
        conf_high=uav_cfg.router.conf_high,
        conformal_threshold=uav_cfg.router.conformal_threshold,
        min_score_threshold=uav_cfg.router.min_score_threshold,
        k_max=uav_cfg.router.k_max,
    )
    uav_fcfg = FusionConfig(
        ramp_margin_ratio=uav_cfg.fusion.ramp_margin_ratio,
        min_edge_weight=uav_cfg.fusion.min_edge_weight,
        handoff_px=uav_cfg.fusion.handoff_px,
        seam_iou_thresh=uav_cfg.fusion.seam_iou_thresh,
        e1_tiny_penalty=uav_cfg.fusion.e1_tiny_penalty,
        e2_large_penalty=uav_cfg.fusion.e2_large_penalty,
    )
    uav_ecfg = ElasticKConfig(
        levels=tuple(uav_cfg.elastic.levels),
        ema_alpha=uav_cfg.elastic.ema_alpha,
        thresholds=tuple(uav_cfg.elastic.thresholds),
        hysteresis=uav_cfg.elastic.hysteresis,
        min_dwell_frames=uav_cfg.elastic.min_dwell_frames,
    )
    uav_e2_runners: Dict[int, TrtEngineRunner] = {}
    for bs in (1, 2, 4):
        ep = ROOT / "engines" / "uavdt_tile" / f"uavdt_e2_tile_b{bs}_640_fp16.engine"
        if ep.exists():
            uav_e2_runners[bs] = TrtEngineRunner(ep)

    uav_report: dict = {"num_seqs": len(uav_seq_frames), "precisions": {}}
    uav_elastic_samples: List[dict] = []
    for tag in ("fp16", "qdq_fgcal_kld"):
        e1_ep = ROOT / "engines" / "fgcal_trt" / f"uavdt_e1_yolo26n_{tag}.engine"
        if not e1_ep.exists():
            continue
        runs_out, bc, samples = _eval_uavdt_test_stream(
            uav_cfg, uav_seq_frames, uav_seq_attrs, uav_lbl_dir,
            e1_ep, uav_e2_runners, uav_rcfg, uav_fcfg, uav_ecfg,
            args.conf_eval, cache_dir, tag,
        )
        if samples:
            uav_elastic_samples = samples
        uav_report["precisions"][tag] = {
            "runs": runs_out,
            "bootstrap_elastic_vs_static": _paired_bootstrap_suite(
                "elastic", ["static_k0", "static_k2", "static_k4"], bc,
                metrics=("mAP50", "mAP50_95", "AP50_t"), n_boot=args.n_boot,
            ),
        }
    report["datasets"]["uavdt_test_stream"] = uav_report
    _atomic_json(report_path, report)

    # =========================================================================
    # 4. Paper Visual Case Library Three-Piece Kit (raw/ + sheets/ + metadata)
    # =========================================================================
    print("=================================================================")
    print(" [4/4] Building Paper Visual Case Library (Three-Piece Kit)")
    print("=================================================================")
    raw_dir = args.visual_dir / "raw"
    sheets_dir = args.visual_dir / "sheets"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    meta_rows: List[dict] = []
    category_panels: Dict[str, List[Tuple[str, np.ndarray]]] = defaultdict(list)

    def _add_case(
        case_id: str,
        category: str,
        dataset: str,
        split: str,
        src_path: Path,
        im_bgr: np.ndarray,
        gt: np.ndarray,
        pred_primary: np.ndarray,
        extra_meta: dict,
        tiles_xyxy: Optional[List[Tuple[int, int, int, int]]] = None,
        overlay_title: str = "",
    ) -> None:
        raw_path = raw_dir / f"{case_id}.png"
        cv2.imwrite(str(raw_path), im_bgr)
        ov = _draw_overlay(im_bgr, gt, pred_primary, conf_thr=0.25, tiles_xyxy=tiles_xyxy, title=overlay_title or case_id)
        category_panels[category].append((case_id, ov))
        ih, iw = im_bgr.shape[:2]
        ga = (gt[:, 2] - gt[:, 0]).clip(min=0) * (gt[:, 3] - gt[:, 1]).clip(min=0) if gt.size else np.zeros((0,))
        row = {
            "case_id": case_id,
            "rel_path": f"raw/{case_id}.png",
            "category": category,
            "dataset": dataset,
            "split": split,
            "source_file": src_path.name,
            "width": iw,
            "height": ih,
            "n_gt_all": int(len(gt)),
            "n_gt_vt": int((ga < 64.0).sum()) if ga.size else 0,
            "n_gt_t": int(((ga >= 64.0) & (ga < 256.0)).sum()) if ga.size else 0,
        }
        row.update(extra_meta)
        meta_rows.append(row)

    # 4a. VisDrone test-dev visual cases (~120 cases across 4 categories)
    if all(k in vd_preds_store for k in ("e1_640_fp16", "e1_640_trt_entropy", "e1_640_qdq_fgcal_kld", "bitscale_k4_fgcal_kld", "native_p2_1280_fp16")):
        scored_vd = []
        for idx, ipath in enumerate(vd_paths):
            gt = vd_gts.get(idx)
            if gt is None or len(gt) < 5:
                continue
            tp_e1, fp_e1, fn_e1 = _count_tp_fp_fn(vd_preds_store["e1_640_fp16"][idx], gt)
            tp_ent, _, _ = _count_tp_fp_fn(vd_preds_store["e1_640_trt_entropy"][idx], gt)
            tp_fg, _, _ = _count_tp_fp_fn(vd_preds_store["e1_640_qdq_fgcal_kld"][idx], gt)
            tp_bs, fp_bs, fn_bs = _count_tp_fp_fn(vd_preds_store["bitscale_k4_fgcal_kld"][idx], gt)
            tp_bs_t, _, _ = _count_tp_fp_fn(vd_preds_store["bitscale_k4_fgcal_kld"][idx], gt, area_max=256.0)
            tp_n1280, _, _ = _count_tp_fp_fn(vd_preds_store["native_p2_1280_fp16"][idx], gt)
            tp_n1280_t, _, _ = _count_tp_fp_fn(vd_preds_store["native_p2_1280_fp16"][idx], gt, area_max=256.0)
            scored_vd.append({
                "idx": idx, "path": ipath, "n_gt": len(gt),
                "gain_bs_vs_e1": tp_bs - tp_e1,
                "gain_fg_vs_ent": tp_fg - tp_ent,
                "gain_bs_t_vs_n1280": tp_bs_t - tp_n1280_t,
                "fn_bs_rate": fn_bs / max(len(gt), 1),
                "tp_e1": tp_e1, "tp_ent": tp_ent, "tp_fg": tp_fg, "tp_bs": tp_bs,
                "fp_bs": fp_bs, "fn_bs": fn_bs, "tp_n1280": tp_n1280,
                "tp_bs_t": tp_bs_t, "tp_n1280_t": tp_n1280_t,
            })

        used_vd = set()
        selections = [
            ("visdrone_bitscale_rescue", sorted(scored_vd, key=lambda r: -r["gain_bs_vs_e1"]), 36),
            ("visdrone_fgcal_rescue", sorted(scored_vd, key=lambda r: -r["gain_fg_vs_ent"]), 36),
            ("visdrone_tiny_vs_native1280", sorted(scored_vd, key=lambda r: -r["gain_bs_t_vs_n1280"]), 24),
            ("visdrone_hard_failure", sorted([r for r in scored_vd if r["n_gt"] >= 20], key=lambda r: -r["fn_bs_rate"]), 24),
        ]
        for cat, cand_list, quota in selections:
            taken = 0
            for item in cand_list:
                if taken >= quota:
                    break
                idx = item["idx"]
                if idx in used_vd:
                    continue
                im = cv2.imread(str(item["path"]))
                if im is None:
                    continue
                used_vd.add(idx)
                ih, iw = im.shape[:2]
                tiles = build_tile_grid(ih, iw, vd_cfg.grid.rows, vd_cfg.grid.cols, vd_cfg.grid.overlap)
                sel_idx = vd_routed_k4.get(idx, [])
                tiles_xyxy = [(tiles[t].x1, tiles[t].y1, tiles[t].x2, tiles[t].y2) for t in sel_idx]
                cid = f"vd_{cat.split('_', 1)[1]}_{taken + 1:03d}"
                pred_show = vd_preds_store["e1_640_qdq_fgcal_kld"][idx] if cat == "visdrone_fgcal_rescue" else vd_preds_store["bitscale_k4_fgcal_kld"][idx]
                title = f"{cid} | GT={item['n_gt']} E1={item['tp_e1']} Ent={item['tp_ent']} Fg={item['tp_fg']} BS4={item['tp_bs']} N1280={item['tp_n1280']}"
                _add_case(
                    cid, cat, "visdrone", "test-dev", item["path"], im, vd_gts[idx], pred_show,
                    extra_meta={
                        "tp_e1": item["tp_e1"], "tp_trt_entropy": item["tp_ent"], "tp_fgcal_kld": item["tp_fg"],
                        "tp_bitscale_k4": item["tp_bs"], "fp_bitscale_k4": item["fp_bs"], "fn_bitscale_k4": item["fn_bs"],
                        "tp_native1280": item["tp_n1280"], "tp_bs_tiny": item["tp_bs_t"], "tp_n1280_tiny": item["tp_n1280_t"],
                        "k_used": len(sel_idx), "selected_tiles": ",".join(map(str, sel_idx)),
                        "is_rescued": int(item["gain_bs_vs_e1"] > 0 or item["gain_fg_vs_ent"] > 0),
                    },
                    tiles_xyxy=tiles_xyxy if cat != "visdrone_fgcal_rescue" else None,
                    overlay_title=title,
                )
                taken += 1

    # 4b. HIT-UAV Thermal IR test visual cases (~36 cases)
    if all(k in hit_preds_store for k in ("hituav_e2_yolo26n_p2_trt_implicit_entropy", "hituav_e2_yolo26n_p2_qdq_fgcal_kld")):
        scored_hit = []
        for idx, ipath in enumerate(hit_paths):
            gt = hit_gts.get(idx)
            if gt is None or len(gt) == 0:
                continue
            tp_ent, _, _ = _count_tp_fp_fn(hit_preds_store["hituav_e2_yolo26n_p2_trt_implicit_entropy"][idx], gt)
            tp_fg, fp_fg, fn_fg = _count_tp_fp_fn(hit_preds_store["hituav_e2_yolo26n_p2_qdq_fgcal_kld"][idx], gt)
            scored_hit.append({
                "idx": idx, "path": ipath, "n_gt": len(gt),
                "gain": tp_fg - tp_ent, "tp_ent": tp_ent, "tp_fg": tp_fg, "fp_fg": fp_fg, "fn_fg": fn_fg,
            })
        for rank, item in enumerate(sorted(scored_hit, key=lambda r: (-r["gain"], -r["n_gt"]))[:36]):
            im = cv2.imread(str(item["path"]))
            if im is None:
                continue
            cid = f"hituav_ir_{rank + 1:03d}"
            title = f"{cid} | GT={item['n_gt']} Ent={item['tp_ent']} FgCal={item['tp_fg']}"
            _add_case(
                cid, "hituav_thermal_fgcal", "hit_uav", "test", item["path"], im, hit_gts[item["idx"]],
                hit_preds_store["hituav_e2_yolo26n_p2_qdq_fgcal_kld"][item["idx"]],
                extra_meta={
                    "tp_trt_entropy": item["tp_ent"], "tp_fgcal_kld": item["tp_fg"],
                    "fp_fgcal_kld": item["fp_fg"], "fn_fgcal_kld": item["fn_fg"],
                    "is_rescued": int(item["gain"] > 0),
                },
                overlay_title=title,
            )

    # 4c. UAVDT test Elastic-K streaming visual cases (~36 cases spanning K=0/1/2/4 & night/fog/day)
    if uav_elastic_samples:
        by_k: Dict[int, List[dict]] = defaultdict(list)
        for s in uav_elastic_samples:
            by_k[s["k_t"]].append(s)
        chosen_uav: List[dict] = []
        for k_val in (0, 1, 2, 4):
            chosen_uav.extend(by_k.get(k_val, [])[:9])
        for rank, item in enumerate(chosen_uav[:36]):
            src_p = Path(item["path"])
            im = cv2.imread(str(src_p))
            if im is None:
                continue
            ih, iw = im.shape[:2]
            tiles = build_tile_grid(ih, iw, uav_cfg.grid.rows, uav_cfg.grid.cols, uav_cfg.grid.overlap)
            tiles_xyxy = [(tiles[t].x1, tiles[t].y1, tiles[t].x2, tiles[t].y2) for t in item["sel"]]
            cid = f"uavdt_ek_{rank + 1:03d}"
            tags_s = "+".join(item["tags"]) if item["tags"] else "na"
            title = f"{cid} | {item['seq_id']} [{tags_s}] K={item['k_t']} TP={item['tp']} FN={item['fn']}"
            _add_case(
                cid, "uavdt_elastick_adaptive", "uavdt", "test", src_p, im, item["gt"], item["pred"],
                extra_meta={
                    "seq_id": item["seq_id"], "env_tags": tags_s,
                    "k_used": item["k_t"], "selected_tiles": ",".join(map(str, item["sel"])),
                    "tp_elastick": item["tp"], "fp_elastick": item["fp"], "fn_elastick": item["fn"],
                },
                tiles_xyxy=tiles_xyxy,
                overlay_title=title,
            )

    sheet_manifest: Dict[str, List[str]] = {}
    for cat, panels in sorted(category_panels.items()):
        sheet_manifest[cat] = _save_contact_sheets(panels, sheets_dir, cat)

    # Write visual_cases_metadata.json & .csv
    meta_json_path = args.visual_dir / "visual_cases_metadata.json"
    _atomic_json(meta_json_path, {"total_cases": len(meta_rows), "sheets": sheet_manifest, "cases": meta_rows})
    if meta_rows:
        all_cols: List[str] = []
        for r in meta_rows:
            for k in r.keys():
                if k not in all_cols:
                    all_cols.append(k)
        meta_csv_path = args.visual_dir / "visual_cases_metadata.csv"
        with meta_csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=all_cols)
            w.writeheader()
            for r in meta_rows:
                w.writerow({k: r.get(k, "") for k in all_cols})

    report["visual_cases"] = {
        "total_cases": len(meta_rows),
        "categories": {cat: len(p) for cat, p in sorted(category_panels.items())},
        "metadata_json": str(meta_json_path),
        "sheets": sheet_manifest,
    }
    _atomic_json(report_path, report)
    print(f"=== SEALED TEST EVALUATION + VISUAL CASES ({len(meta_rows)} cases) COMPLETE ===")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
