#!/usr/bin/env python3
"""Rebuild ONLY KLD-based Q/DQ engines across all 8 YOLO PTQ suites after the R2-P0-2 Migacz zero-bin fix.

Reuses already-cached DualHistStats .npz files (zero histogram re-collection!) and atomically updates
outputs/fgcal_trt_coco_v2/*_summary.json and *_quantization_table.csv under bit-exact COCOeval v2.
Non-KLD variants (fp16, implicit, minmax, percentile, mse, fgcal_mse) are mathematically unaffected and kept intact.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bitscale_moe.fgcal_trt import build_trt_qdq_engine, export_fgcal_qdq_onnx, load_dual_hist_stats
from phase0_probe import eval_single_engine_on_val

SUITES: Dict[str, Tuple[Path, Path, int, int]] = {
    "p1_e1_yolo26n": (ROOT / "data/visdrone/images/val", ROOT / "data/visdrone/labels/val", 10, 640),
    "p1_e2_yolo26n_p2": (ROOT / "data/visdrone/images/val", ROOT / "data/visdrone/labels/val", 10, 640),
    "p2_visdrone_yolo26s": (ROOT / "data/visdrone/images/val", ROOT / "data/visdrone/labels/val", 10, 640),
    "aitodv2_e1_yolo26n": (ROOT / "data/aitodv2/images/val", ROOT / "data/aitodv2/labels/val", 8, 640),
    "aitodv2_e2_yolo26n_p2": (ROOT / "data/aitodv2/images/val", ROOT / "data/aitodv2/labels/val", 8, 640),
    "hituav_e1_yolo26n": (ROOT / "data/hituav/images/val", ROOT / "data/hituav/labels/val", 4, 640),
    "hituav_e2_yolo26n_p2": (ROOT / "data/hituav/images/val", ROOT / "data/hituav/labels/val", 4, 640),
    "uavdt_e1_yolo26n": (ROOT / "data/uavdt/images/val", ROOT / "data/uavdt/labels/val", 3, 640),
}


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _infer_method_and_omega(label: str, entry: dict, default_omega: float) -> Tuple[str, float, bool]:
    is_mp = label.startswith("mp_")
    core = label[3:] if is_mp else label
    assert core.startswith("qdq_"), f"Unexpected KLD label: {label}"
    rest = core[4:]
    if rest.endswith("_sal"):
        rest = rest[:-4]
    omega = entry.get("fg_importance")
    if "_w" in rest:
        base, wpart = rest.rsplit("_w", 1)
        rest = base
        if omega is None:
            omega = int(wpart) / 100.0
    if omega is None:
        omega = default_omega
    return rest, float(omega), is_mp


def main() -> None:
    out_dir = ROOT / "outputs" / "fgcal_trt_coco_v2"
    eng_dir = ROOT / "engines" / "fgcal_trt"

    for tag, (val_img_dir, val_lbl_dir, nc, imgsz) in SUITES.items():
        sp = out_dir / f"{tag}_summary.json"
        if not sp.exists():
            print(f"[skip] {sp} not found")
            continue
        state = json.loads(sp.read_text(encoding="utf-8"))
        base_onnx = eng_dir / f"{tag}_b1_{imgsz}.onnx"
        gt_cache = eng_dir / f"{tag}_dual_hist_c{state.get('calib_count', 200)}.npz"
        sal_cache = eng_dir / f"{tag}_dual_hist_c{state.get('calib_count', 200)}_saliency.npz"
        stats_gt = load_dual_hist_stats(gt_cache)
        stats_sal = load_dual_hist_stats(sal_cache) if sal_cache.exists() else None

        val_paths = sorted(p for p in val_img_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        mp_keys = state.get("mp_exclude", ["model.0/", "model.10/", "model.23/"])
        default_omega = float(state.get("fg_importance", 0.85))
        variants = state.get("variants", {})

        kld_labels = [k for k in variants.keys() if "kld" in k]
        print(f"\n=== Rebuilding {len(kld_labels)} KLD variants for {tag} ({len(val_paths)} val imgs) ===", flush=True)
        for label in kld_labels:
            entry = variants[label]
            method, omega, is_mp = _infer_method_and_omega(label, entry, default_omega)
            is_sal = label.endswith("_sal")
            stats = stats_sal if is_sal else stats_gt
            if stats is None:
                raise FileNotFoundError(f"Missing saliency cache {sal_cache} for {tag}:{label}")
            excl: Sequence[str] = mp_keys if is_mp else ()

            qdq_ox = eng_dir / f"{tag}_{label}.onnx"
            eng = eng_dir / f"{tag}_{label}.engine"
            t0 = time.perf_counter()
            rep = export_fgcal_qdq_onnx(base_onnx, qdq_ox, stats, method=method, fg_importance=omega, exclude_keys=excl)
            build_trt_qdq_engine(qdq_ox, eng, workspace_gb=4)
            m, lat, sh = eval_single_engine_on_val(
                eng, val_paths, val_lbl_dir, val_img_dir, nc, imgsz=imgsz, conf_thresh=0.001, mode="auto"
            )
            old_m50 = entry.get("metrics", {}).get("mAP50", 0.0)
            entry.update(
                {
                    "engine": str(eng),
                    "engine_mb": round(eng.stat().st_size / 1e6, 2),
                    "quantized_convs": rep["quantized_convs"],
                    "total_convs": rep["total_convs"],
                    "fg_importance": omega if method.startswith("fgcal_") else None,
                    "fg_mode": ("saliency" if is_sal else "gt") if method.startswith("fgcal_") else None,
                    "output_shape": sh,
                    "kld_fix_version": "migacz_nz_exact_r2",
                    "metrics": {k: round(v, 5) for k, v in m.items()},
                    "latency_ms": {k: round(v, 3) for k, v in lat.items()},
                }
            )
            variants[label] = entry
            state["kld_fix_version"] = "migacz_nz_exact_r2"
            _atomic_json(sp, state)
            print(
                f"  [{label:22s}] ({time.perf_counter()-t0:4.1f}s) "
                f"mAP50={m['mAP50']:.5f} (old={old_m50:.5f}, d={m['mAP50']-old_m50:+.5f}) "
                f"50-95={m['mAP50_95']:.5f} vt={m['AP50_vt']:.4f} t={m['AP50_t']:.4f}",
                flush=True,
            )

        # Rewrite flat CSV table
        csv_path = out_dir / f"{tag}_quantization_table.csv"
        fp16_m = variants["fp16"]["metrics"]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["variant", "engine_mb", "q_convs", "mAP50", "d_mAP50", "mAP50_95", "AP50_vt", "AP50_t", "AP50_s", "AP50_m", "p50_ms", "fps"])
            for k, v in variants.items():
                mm = v["metrics"]
                w.writerow([
                    k, v["engine_mb"], v.get("quantized_convs", "implicit"),
                    f"{mm['mAP50']:.5f}", f"{mm['mAP50']-fp16_m['mAP50']:+.5f}",
                    f"{mm['mAP50_95']:.5f}", f"{mm['AP50_vt']:.5f}", f"{mm['AP50_t']:.5f}",
                    f"{mm['AP50_s']:.5f}", f"{mm['AP50_m']:.5f}",
                    f"{v['latency_ms']['p50_ms']:.3f}", f"{v['latency_ms']['fps']:.1f}",
                ])
        print(f"Updated {sp.name} and {csv_path.name}", flush=True)


if __name__ == "__main__":
    main()
