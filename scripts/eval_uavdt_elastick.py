#!/usr/bin/env python3
"""Sequence-disjoint streaming evaluator for UAVDT Test-Time Elastic-K (EMA + hysteresis).

Compares static K in {0, 1, 2, 4} vs online Elastic-K on identical TensorRT 10.x E1/E2 engines,
grouping strictly by video sequence ID and resetting controller state between sequences.
Defaults to --split val so test stays sealed during method development.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bitscale_moe.config import load_config
from bitscale_moe.elastic_k import ElasticKConfig, ElasticKController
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

WEATHER_NAMES = {0: "daylight", 1: "night", 2: "fog"}
ALT_NAMES = {0: "low_alt", 1: "med_alt", 2: "high_alt"}


def _decode_attr_tags(attrs: List[int]) -> List[str]:
    tags: List[str] = []
    if len(attrs) >= 3 and 1 in attrs[:3]:
        tags.append(WEATHER_NAMES[attrs[:3].index(1)])
    if len(attrs) >= 6 and 1 in attrs[3:6]:
        tags.append(ALT_NAMES[attrs[3:6].index(1)])
    return tags


def _group_images_by_seq(images_dir: Path, max_frames_per_seq: int = 0) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = defaultdict(list)
    for p in sorted(images_dir.glob("*.jpg")):
        seq_id = p.stem.split("_", 1)[0]
        groups[seq_id].append(p)
    out: Dict[str, List[Path]] = {}
    for seq_id in sorted(groups.keys()):
        frames = sorted(groups[seq_id])
        if max_frames_per_seq > 0:
            frames = frames[:max_frames_per_seq]
        out[seq_id] = frames
    return out


def _run_stream_mode(
    mode: str,
    seq_frames: Dict[str, List[Path]],
    seq_attrs: Dict[str, List[int]],
    labels_dir: Path,
    cfg,
    r_e1: TrtEngineRunner,
    e2_runners: Dict[int, TrtEngineRunner],
    rcfg: RouterConfig,
    fcfg: FusionConfig,
    ecfg: ElasticKConfig,
    conf_eval: float = 0.01,
    static_k: Optional[int] = None,
) -> dict:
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

    # GPU warmup before timing (never scored or recorded)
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

    g_idx = 0
    for seq_id, frames in seq_frames.items():
        ctrl.reset()
        prev_k: Optional[int] = None
        tags = _decode_attr_tags(seq_attrs.get(seq_id, []))
        for ipath in frames:
            im = cv2.imread(str(ipath))
            if im is None:
                continue
            ih, iw = im.shape[:2]
            gt = _load_yolo_gt(labels_dir / ipath.with_suffix(".txt").name, iw, ih)
            tiles = build_tile_grid(ih, iw, cfg.grid.rows, cfg.grid.cols, cfg.grid.overlap)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            img_t, scout_t, sc1, px1, py1 = _gpu_upload_and_letterbox_scout(im, cfg.grid.scout_size)
            raw1 = r_e1.infer_cuda(scout_t)[0].float().cpu().numpy()
            e1_arr = decode_onnx_outputs_array(
                raw1[0], (cfg.grid.scout_size, cfg.grid.scout_size), sc1, px1, py1, (ih, iw),
                conf_thresh=conf_eval, max_det=1000,
            )

            # Use a single route_tiles call with max budget to extract both complexity signal & ranked tiles
            max_k = max(e2_runners.keys()) if e2_runners else 0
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
                # Pick smallest available static batch engine >= len(sel)
                avail_bs = sorted(b for b in e2_runners if b >= len(sel))
                if not avail_bs:
                    sel = sel[:max_k]
                    bs = max_k
                else:
                    bs = avail_bs[0]
                bt, meta = _gpu_crop_letterbox_batch(img_t, tiles, sel, cfg.grid.tile_size, bs)
                raw2 = e2_runners[bs].infer_cuda(bt)[0].float().cpu().numpy()
                e2_arr, e2_ti = decode_batch_raw_to_global_arrays(
                    raw2, sel, tiles, meta, conf_thresh=conf_eval, input_hw=(cfg.grid.tile_size, cfg.grid.tile_size), max_det=500
                )

            p_arr = coverage_aware_fuse_arrays(e1_arr, e2_arr, e2_ti, tiles, sel, fcfg)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            lat_ms.append(dt_ms)

            preds_all[g_idx] = p_arr
            gts_all[g_idx] = gt
            k_used_all.append(len(sel))
            k_hist[str(len(sel))] += 1
            for tg in tags:
                tag_preds[tg][g_idx] = p_arr
                tag_gts[tg][g_idx] = gt
                tag_k[tg].append(len(sel))
            g_idx += 1
            total_frames += 1

    m_all = evaluate_detection_metrics(preds_all, gts_all, cfg.num_classes)
    slices: Dict[str, dict] = {}
    for tg in sorted(tag_preds.keys()):
        mt = evaluate_detection_metrics(tag_preds[tg], tag_gts[tg], cfg.num_classes)
        slices[tg] = {
            "frames": len(tag_preds[tg]),
            "avg_k": round(float(np.mean(tag_k[tg])), 4) if tag_k[tg] else 0.0,
            "metrics": {k: round(v, 5) for k, v in mt.items()},
        }
    return {
        "mode": mode if static_k is None else f"static_k{static_k}",
        "frames": total_frames,
        "avg_k": round(float(np.mean(k_used_all)), 4) if k_used_all else 0.0,
        "k_hist": dict(sorted(k_hist.items())),
        "switches_per_100_frames": round(100.0 * total_switches / max(total_frames, 1), 3),
        "metrics": {k: round(v, 5) for k, v in m_all.items()},
        "latency_ms": {k: round(v, 3) for k, v in summarize_latencies(lat_ms).items()},
        "slices": slices,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "uavdt_stream.yaml")
    ap.add_argument("--split", type=str, choices=("val", "val_stream", "test"), default="val")
    ap.add_argument("--e1-engine", type=Path, required=True)
    ap.add_argument("--e2-b1-engine", type=Path, default=None)
    ap.add_argument("--e2-b2-engine", type=Path, default=None)
    ap.add_argument("--e2-b4-engine", type=Path, required=True)
    ap.add_argument("--static-ks", type=str, default="0,1,2,4")
    ap.add_argument("--max-frames-per-seq", type=int, default=0, help="0 = all frames in each sequence.")
    ap.add_argument("--conf-eval", type=float, default=0.01)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    data_root = Path(cfg.data_root)
    audit = json.loads((data_root / "conversion_audit.json").read_text(encoding="utf-8"))
    seq_attrs = audit.get("seq_attrs", {})
    seq_frames = _group_images_by_seq(data_root / "images" / args.split, max_frames_per_seq=args.max_frames_per_seq)
    labels_dir = data_root / "labels" / args.split
    if not seq_frames:
        raise FileNotFoundError(f"No images found in {data_root / 'images' / args.split}")

    r_e1 = TrtEngineRunner(args.e1_engine)
    e2_runners: Dict[int, TrtEngineRunner] = {}
    for bs, ep in ((1, args.e2_b1_engine), (2, args.e2_b2_engine), (4, args.e2_b4_engine)):
        if ep is not None and ep.exists():
            e2_runners[bs] = TrtEngineRunner(ep)
    if not e2_runners:
        raise RuntimeError("At least one E2 batch engine is required")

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
    ecfg = ElasticKConfig(
        levels=tuple(cfg.elastic.levels),
        ema_alpha=cfg.elastic.ema_alpha,
        thresholds=tuple(cfg.elastic.thresholds),
        hysteresis=cfg.elastic.hysteresis,
        min_dwell_frames=cfg.elastic.min_dwell_frames,
    )

    out: dict = {
        "split": args.split,
        "num_seqs": len(seq_frames),
        "e1_engine": str(args.e1_engine),
        "e2_engines": {str(k): str(v.engine_path) if hasattr(v, "engine_path") else "loaded" for k, v in e2_runners.items()},
        "elastic_cfg": {
            "levels": list(ecfg.levels),
            "ema_alpha": ecfg.ema_alpha,
            "thresholds": list(ecfg.thresholds),
            "hysteresis": ecfg.hysteresis,
            "min_dwell_frames": ecfg.min_dwell_frames,
        },
        "runs": {},
    }

    for sk in [int(x.strip()) for x in args.static_ks.split(",") if x.strip()]:
        res = _run_stream_mode("static", seq_frames, seq_attrs, labels_dir, cfg, r_e1, e2_runners, rcfg, fcfg, ecfg, args.conf_eval, static_k=sk)
        out["runs"][res["mode"]] = res
        m = res["metrics"]
        print(f"[{res['mode']:10s}] avg_k={res['avg_k']:.3f} mAP50={m['mAP50']:.4f} mAP50_95={m['mAP50_95']:.4f} AP50_vt={m['AP50_vt']:.4f} AP50_t={m['AP50_t']:.4f} p50={res['latency_ms']['p50_ms']:.2f}ms")

    res_el = _run_stream_mode("elastic", seq_frames, seq_attrs, labels_dir, cfg, r_e1, e2_runners, rcfg, fcfg, ecfg, args.conf_eval)
    out["runs"]["elastic_k"] = res_el
    m = res_el["metrics"]
    print(f"[elastic_k ] avg_k={res_el['avg_k']:.3f} sw/100f={res_el['switches_per_100_frames']:.2f} mAP50={m['mAP50']:.4f} mAP50_95={m['mAP50_95']:.4f} AP50_vt={m['AP50_vt']:.4f} AP50_t={m['AP50_t']:.4f} p50={res_el['latency_ms']['p50_ms']:.2f}ms")
    for tg, sd in res_el["slices"].items():
        sm = sd["metrics"]
        print(f"   slice {tg:10s} (n={sd['frames']:4d}, avg_k={sd['avg_k']:.2f}): mAP50={sm['mAP50']:.4f} AP50_t={sm['AP50_t']:.4f}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {args.out_json}")


if __name__ == "__main__":
    main()
