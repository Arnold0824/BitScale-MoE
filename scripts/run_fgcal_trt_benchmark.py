#!/usr/bin/env python3
"""Apples-to-apples TensorRT 10.x Q/DQ benchmark: MinMax/Percentile/KLD/OMSE vs FgCal-PTQ (+ MP-INT8).

Strictly uses train split calibration images + train GT boxes (zero val/test leakage).
Evaluates on dev_val ONLY during method development.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bitscale_moe.fgcal_trt import DualHistStats, build_trt_qdq_engine, collect_dual_hist_stats, export_fgcal_qdq_onnx
from bitscale_moe.trt_runtime import build_trt_engine, export_ultralytics_static_onnx
from phase0_probe import eval_single_engine_on_val


def _save_stats_cache(path: Path, stats: Dict[str, DualHistStats]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    keys = sorted(stats.keys())
    arrays["__keys__"] = np.array(keys, dtype=object)
    for i, k in enumerate(keys):
        st = stats[k]
        st.ensure_hists()
        arrays[f"vmax_{i}"] = np.array([st.vmax], dtype=np.float64)
        arrays[f"hfg_{i}"] = np.asarray(st.hist_fg, dtype=np.float64)
        arrays[f"hbg_{i}"] = np.asarray(st.hist_bg, dtype=np.float64)
        arrays[f"meta_{i}"] = np.array([st.num_bins, st.n_fg_weight, st.n_bg_weight], dtype=np.float64)
    np.savez_compressed(path, **arrays)


def _load_stats_cache(path: Path) -> Dict[str, DualHistStats]:
    data = np.load(path, allow_pickle=True)
    keys = list(data["__keys__"])
    out: Dict[str, DualHistStats] = {}
    for i, k in enumerate(keys):
        meta = data[f"meta_{i}"]
        out[str(k)] = DualHistStats(
            num_bins=int(meta[0]),
            vmax=float(data[f"vmax_{i}"][0]),
            hist_fg=np.asarray(data[f"hfg_{i}"], dtype=np.float64),
            hist_bg=np.asarray(data[f"hbg_{i}"], dtype=np.float64),
            n_fg_weight=float(meta[1]),
            n_bg_weight=float(meta[2]),
        )
    return out


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--num-classes", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--calib-manifest", type=Path, default=ROOT / "data" / "calibration" / "visdrone_calib_500.txt")
    ap.add_argument("--calib-count", type=int, default=200)
    ap.add_argument("--fg-importance", type=float, default=0.85)
    ap.add_argument("--fg-mode", type=str, choices=("gt", "saliency"), default="gt", help="Foreground mask source: train GT boxes or label-free Sobel+DoG saliency.")
    ap.add_argument("--val-images", type=Path, default=ROOT / "data" / "visdrone" / "images" / "val")
    ap.add_argument("--val-labels", type=Path, default=ROOT / "data" / "visdrone" / "labels" / "val")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "fgcal_trt")
    ap.add_argument("--engines-dir", type=Path, default=ROOT / "engines" / "fgcal_trt")
    ap.add_argument(
        "--mp-exclude",
        type=str,
        default="model.0/,model.10/,model.23/",
        help="Comma-separated ONNX node name substrings kept in FP16 for MP-INT8 variant.",
    )
    ap.add_argument("--methods", type=str, default="minmax,percentile,kld,mse,fgcal_mse,fgcal_kld")
    ap.add_argument("--variant-suffix", type=str, default="", help="Optional suffix appended to Q/DQ variant labels (e.g. _w050).")
    ap.add_argument("--skip-mp", action="store_true", help="Skip MP-INT8 variants (useful for fast full-INT8 omega sweeps).")
    ap.add_argument("--stats-cache", type=Path, default=None, help="Optional .npz cache path for DualHistStats.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.engines_dir.mkdir(parents=True, exist_ok=True)
    calib_imgs = [Path(ln.strip()) for ln in args.calib_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()][: args.calib_count]
    calib_imgs = [p for p in calib_imgs if p.exists()]
    if not calib_imgs:
        raise FileNotFoundError(f"No valid calibration images in {args.calib_manifest}")

    # Hard leakage assertion: calibration images must come strictly from train split!
    bad_calib = [str(p) for p in calib_imgs if "/val/" in str(p).replace("\\", "/") or "/test/" in str(p).replace("\\", "/")]
    if bad_calib:
        raise RuntimeError(f"CALIBRATION LEAKAGE DETECTED! Found non-train images: {bad_calib[:3]}")

    val_paths = sorted(p for p in args.val_images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    base_onnx = args.engines_dir / f"{args.tag}_b1_{args.imgsz}.onnx"
    if not base_onnx.exists():
        print(f"[export] Exporting {args.weights} -> {base_onnx}")
        export_ultralytics_static_onnx(args.weights, base_onnx, imgsz=args.imgsz, batch=1, opset=17, simplify=True, nms=False)

    summary_path = args.out_dir / f"{args.tag}_summary.json"
    state = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    state.update(
        {
            "tag": args.tag,
            "weights": str(args.weights),
            "calib_count": len(calib_imgs),
            "fg_importance": args.fg_importance,
            "mp_exclude": [k.strip() for k in args.mp_exclude.split(",") if k.strip()],
            "variants": state.get("variants", {}),
        }
    )

    # 1. FP16 anchor + TRT implicit Entropy/MinMax baselines
    for label, prec, cal_kind in (("fp16", "fp16", None), ("trt_implicit_entropy", "int8", "entropy"), ("trt_implicit_minmax", "int8", "minmax")):
        if label in state["variants"]:
            print(f"[skip] {label} already measured")
            continue
        eng = args.engines_dir / f"{args.tag}_{label}.engine"
        if not eng.exists():
            t0 = time.perf_counter()
            build_trt_engine(
                base_onnx, eng, precision=prec,
                calib_images=calib_imgs if prec == "int8" else None,
                calib_cache=args.engines_dir / f"{args.tag}_{label}.calib",
                calibrator=cal_kind or "entropy",
            )
            print(f"[build] {eng.name} in {time.perf_counter()-t0:.1f}s")
        m, lat, sh = eval_single_engine_on_val(eng, val_paths, args.val_labels, args.val_images, args.num_classes, imgsz=args.imgsz, conf_thresh=0.001, mode="auto")
        state["variants"][label] = {
            "engine": str(eng),
            "engine_mb": round(eng.stat().st_size / 1e6, 2),
            "output_shape": sh,
            "metrics": {k: round(v, 5) for k, v in m.items()},
            "latency_ms": {k: round(v, 3) for k, v in lat.items()},
        }
        print(f"  [{label:22s}] mAP50={m['mAP50']:.4f} mAP50_95={m['mAP50_95']:.4f} AP50_vt={m['AP50_vt']:.4f} AP50_t={m['AP50_t']:.4f} p50={lat['p50_ms']:.2f}ms")
        _atomic_json(summary_path, state)

    # 2. Collect (or load cached) constant-RAM FG/BG dual histograms ONCE over all Conv inputs
    mode_tag = "" if args.fg_mode == "gt" else f"_{args.fg_mode}"
    cache_path = args.stats_cache or (args.engines_dir / f"{args.tag}_dual_hist_c{len(calib_imgs)}{mode_tag}.npz")
    if cache_path.exists():
        print(f"[fgcal] Loading cached dual FG/BG histograms from {cache_path}")
        stats = _load_stats_cache(cache_path)
        print(f"[fgcal] Loaded {len(stats)} activation histograms")
    else:
        print(f"[fgcal] Collecting dual FG/BG histograms (mode={args.fg_mode}) over {len(calib_imgs)} train images...")
        t0 = time.perf_counter()
        stats = collect_dual_hist_stats(base_onnx, calib_imgs, exclude_keys=(), num_bins=2048, sigma_scale=0.85, fg_mode=args.fg_mode)
        print(f"[fgcal] Collected {len(stats)} activation histograms in {time.perf_counter()-t0:.1f}s")
        _save_stats_cache(cache_path, stats)
        print(f"[fgcal] Cached histograms -> {cache_path}")

    mp_keys = [k.strip() for k in args.mp_exclude.split(",") if k.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    sfx = args.variant_suffix
    plan: List[tuple[str, str, Sequence[str]]] = [(f"qdq_{m}{sfx}", m, ()) for m in methods]
    # Add MP-INT8 variants for our proposed FgCal methods + strong controls (minmax/kld/mse)
    if not args.skip_mp:
        for m in ("kld", "minmax", "mse", "fgcal_mse", "fgcal_kld"):
            if m in methods:
                plan.append((f"mp_qdq_{m}{sfx}", m, mp_keys))

    for label, method, excl in plan:
        if label in state["variants"]:
            print(f"[skip] {label} already measured")
            continue
        qdq_ox = args.engines_dir / f"{args.tag}_{label}.onnx"
        eng = args.engines_dir / f"{args.tag}_{label}.engine"
        rep = export_fgcal_qdq_onnx(base_onnx, qdq_ox, stats, method=method, fg_importance=args.fg_importance, exclude_keys=excl)
        if not eng.exists():
            t0 = time.perf_counter()
            build_trt_qdq_engine(qdq_ox, eng, workspace_gb=4)
            print(f"[build] {eng.name} ({rep['quantized_convs']}/{rep['total_convs']} Convs INT8) in {time.perf_counter()-t0:.1f}s")
        m, lat, sh = eval_single_engine_on_val(eng, val_paths, args.val_labels, args.val_images, args.num_classes, imgsz=args.imgsz, conf_thresh=0.001, mode="auto")
        state["variants"][label] = {
            "engine": str(eng),
            "engine_mb": round(eng.stat().st_size / 1e6, 2),
            "quantized_convs": rep["quantized_convs"],
            "total_convs": rep["total_convs"],
            "fg_importance": args.fg_importance if method.startswith("fgcal_") else None,
            "fg_mode": args.fg_mode if method.startswith("fgcal_") else None,
            "output_shape": sh,
            "metrics": {k: round(v, 5) for k, v in m.items()},
            "latency_ms": {k: round(v, 3) for k, v in lat.items()},
        }
        print(f"  [{label:22s}] ({rep['quantized_convs']:3d}/{rep['total_convs']:3d}) mAP50={m['mAP50']:.4f} mAP50_95={m['mAP50_95']:.4f} AP50_vt={m['AP50_vt']:.4f} AP50_t={m['AP50_t']:.4f} p50={lat['p50_ms']:.2f}ms")
        _atomic_json(summary_path, state)

    # Write flat CSV table for paper/analysis
    csv_path = args.out_dir / f"{args.tag}_quantization_table.csv"
    fp16_m = state["variants"]["fp16"]["metrics"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "engine_mb", "q_convs", "mAP50", "d_mAP50", "mAP50_95", "AP50_vt", "AP50_t", "AP50_s", "AP50_m", "p50_ms", "fps"])
        for k, v in state["variants"].items():
            mm = v["metrics"]
            w.writerow([
                k, v["engine_mb"], v.get("quantized_convs", "implicit"),
                f"{mm['mAP50']:.5f}", f"{mm['mAP50']-fp16_m['mAP50']:+.5f}",
                f"{mm['mAP50_95']:.5f}", f"{mm['AP50_vt']:.5f}", f"{mm['AP50_t']:.5f}",
                f"{mm['AP50_s']:.5f}", f"{mm['AP50_m']:.5f}",
                f"{v['latency_ms']['p50_ms']:.3f}", f"{v['latency_ms']['fps']:.1f}",
            ])
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
