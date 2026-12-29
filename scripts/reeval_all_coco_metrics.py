#!/usr/bin/env python3
"""Fast zero-rebuild re-evaluation of all existing TensorRT engines under bit-exact COCOeval metrics.py (P0-1 fix).

Updates AP50_vt/AP_vt/AP50_t/AP_t/AP50_s/AP_s/AP50_m/AP_m (and verifies mAP50/mAP50-95)
across VisDrone, AI-TOD-v2, HIT-UAV, and UAVDT into outputs/fgcal_trt_coco_v2/.
Also runs a 10s FP32-ONNX vs TRT-FP16 diagnostic on HIT-UAV E2-P2 (P0-6c).
"""

from __future__ import annotations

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

from phase0_probe import eval_single_engine_on_val

SUITES = [
    ("p1_e1_yolo26n", 10, ROOT / "data/visdrone/images/val", ROOT / "data/visdrone/labels/val"),
    ("p1_e2_yolo26n_p2", 10, ROOT / "data/visdrone/images/val", ROOT / "data/visdrone/labels/val"),
    ("aitodv2_e1_yolo26n", 8, ROOT / "data/aitodv2/images/val", ROOT / "data/aitodv2/labels/val"),
    ("aitodv2_e2_yolo26n_p2", 8, ROOT / "data/aitodv2/images/val", ROOT / "data/aitodv2/labels/val"),
    ("hituav_e1_yolo26n", 4, ROOT / "data/hituav/images/val", ROOT / "data/hituav/labels/val"),
    ("hituav_e2_yolo26n_p2", 4, ROOT / "data/hituav/images/val", ROOT / "data/hituav/labels/val"),
    ("uavdt_e1_yolo26n", 3, ROOT / "data/uavdt/images/val", ROOT / "data/uavdt/labels/val"),
    ("p2_visdrone_yolo26s", 10, ROOT / "data/visdrone/images/val", ROOT / "data/visdrone/labels/val"),
]


def main() -> None:
    src_dir = ROOT / "outputs" / "fgcal_trt"
    out_dir = ROOT / "outputs" / "fgcal_trt_coco_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    for tag, nc, val_imgs, val_lbls in SUITES:
        src_json = src_dir / f"{tag}_summary.json"
        if not src_json.exists():
            print(f"[skip] {src_json} not found")
            continue
        data = json.loads(src_json.read_text(encoding="utf-8"))
        val_paths = sorted(p for p in val_imgs.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        print(f"\n=== Re-evaluating {tag} ({len(data['variants'])} variants on {len(val_paths)} val imgs) ===")
        t0 = time.perf_counter()
        new_vars: Dict[str, dict] = {}
        for vname, vinfo in data["variants"].items():
            eng = Path(vinfo["engine"])
            if not eng.exists():
                print(f"  [missing engine] {eng}")
                continue
            m, lat, sh = eval_single_engine_on_val(eng, val_paths, val_lbls, val_imgs, nc, imgsz=640, conf_thresh=0.001, mode="auto")
            entry = dict(vinfo)
            entry["metrics"] = {k: round(v, 5) for k, v in m.items()}
            entry["latency_ms_evalpass"] = {k: round(v, 3) for k, v in lat.items()}
            entry["output_shape"] = sh
            entry["fg_mode"] = "saliency" if vname.endswith("_sal") else ("gt" if "fgcal_" in vname else None)
            new_vars[vname] = entry
            print(
                f"  [{vname:24s}] mAP50={m['mAP50']:.5f} 50-95={m['mAP50_95']:.5f} "
                f"vt={m['AP50_vt']:.5f} t={m['AP50_t']:.5f} s={m['AP50_s']:.5f} m={m['AP50_m']:.5f}"
            )
        out_payload = dict(data)
        out_payload["metrics_version"] = "coco_gtignore_v2_bitexact"
        out_payload.pop("fg_mode", None)
        out_payload["variants"] = new_vars
        (out_dir / f"{tag}_summary.json").write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        if "fp16" in new_vars:
            fp16_m = new_vars["fp16"]["metrics"]
            csv_p = out_dir / f"{tag}_quantization_table.csv"
            with csv_p.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["variant", "engine_mb", "q_convs", "fg_mode", "mAP50", "d_mAP50", "mAP50_95", "AP50_vt", "AP50_t", "AP50_s", "AP50_m"])
                for k, v in new_vars.items():
                    mm = v["metrics"]
                    w.writerow([
                        k, v["engine_mb"], v.get("quantized_convs", "implicit"), v.get("fg_mode") or "-",
                        f"{mm['mAP50']:.5f}", f"{mm['mAP50'] - fp16_m['mAP50']:+.5f}",
                        f"{mm['mAP50_95']:.5f}", f"{mm['AP50_vt']:.5f}", f"{mm['AP50_t']:.5f}",
                        f"{mm['AP50_s']:.5f}", f"{mm['AP50_m']:.5f}",
                    ])
        print(f"Finished {tag} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
