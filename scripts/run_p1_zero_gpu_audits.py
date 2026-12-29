#!/usr/bin/env python3
"""P1-0 (Zero-GPU): Exact protocol/stratified/per-class tables directly from locked sealed_test .npz caches.

Computes with ZERO re-training and ZERO hyperparameter changes:
  1. VisDrone test-dev (1,610 imgs) maxDets sensitivity: {100, 300, 500 (VisDrone official), uncapped}.
  2. VisDrone test-dev resolution-stratified comparison: W < 1900 (1,423 imgs) vs Full-HD W >= 1900 (187 imgs),
     including paired COCO bootstrap (B=2000) for BitScale K=4 vs Native P2@1280 on FHD AP50_vt & AP50_t.
  3. Per-class AP50 / AP50-95 breakdown for VisDrone test-dev (10 classes) and HIT-UAV test (4 classes).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bitscale_moe.metrics import (
    evaluate_detection_metrics,
    paired_coco_bootstrap,
    precompute_coco_bootstrap_cache,
)
from eval_3seed_bootstrap import load_pred_cache

VISDRONE_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]
HITUAV_CLASSES = ["Person", "Car", "Bicycle", "OtherVehicle"]


def _cap_dets(preds: Dict[int, np.ndarray], max_dets: int | None) -> Dict[int, np.ndarray]:
    if max_dets is None:
        return preds
    out: Dict[int, np.ndarray] = {}
    for k, arr in preds.items():
        if arr.shape[0] <= max_dets:
            out[k] = arr
        else:
            order = np.argsort(-arr[:, 4], kind="stable")[:max_dets]
            out[k] = arr[order]
    return out


def _per_class_ap(preds: Dict[int, np.ndarray], gts: Dict[int, np.ndarray], class_names: List[str]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for cid, cname in enumerate(class_names):
        p_c = {k: (v[np.round(v[:, 5]).astype(int) == cid].copy() if v.size else np.zeros((0, 6), np.float32)) for k, v in preds.items()}
        g_c = {k: (v[np.round(v[:, 4]).astype(int) == cid].copy() if v.size else np.zeros((0, 5), np.float32)) for k, v in gts.items()}
        for k in p_c:
            if p_c[k].size:
                p_c[k][:, 5] = 0.0
            if g_c[k].size:
                g_c[k][:, 4] = 0.0
        n_gt = int(sum(v.shape[0] for v in g_c.values()))
        if n_gt == 0:
            out[cname] = {"n_gt": 0, "AP50": None, "AP50_95": None}
            continue
        m = evaluate_detection_metrics(p_c, g_c, num_classes=1)
        out[cname] = {"n_gt": n_gt, "AP50": round(m["mAP50"], 5), "AP50_95": round(m["mAP50_95"], 5), "AP50_vt": round(m["AP50_vt"], 5), "AP50_t": round(m["AP50_t"], 5)}
    return out


def main() -> None:
    cdir = ROOT / "outputs" / "sealed_test" / "pred_caches"
    out: dict = {"visdrone_maxdets": {}, "visdrone_resolution_stratified": {}, "visdrone_per_class": {}, "hituav_per_class": {}}

    # Load VisDrone test-dev image widths
    vd_paths = sorted(p for p in (ROOT / "data/visdrone/images/test").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    widths = []
    for p in vd_paths:
        im = cv2.imread(str(p))
        widths.append(im.shape[1] if im is not None else 0)
    fhd_ids = [i for i, w in enumerate(widths) if w >= 1900]
    sub_ids = [i for i, w in enumerate(widths) if w < 1900]
    print(f"[VisDrone test-dev] total={len(vd_paths)} sub1900={len(sub_ids)} fhd_ge1900={len(fhd_ids)}", flush=True)

    vd_models = [
        "e1_640_fp16",
        "e1_640_trt_entropy",
        "e1_640_qdq_kld",
        "e1_640_qdq_mse",
        "e1_640_qdq_fgcal_kld",
        "native_p2_1280_fp16",
        "native_p2_1280_qdq_fgcal_kld",
        "sahi_3x3_fp16",
        "bitscale_k4_fp16",
        "bitscale_k4_qdq_kld",
        "bitscale_k4_qdq_mse",
        "bitscale_k4_fgcal_kld",
        "bitscale_k4_fgcal_kld_sal",
    ]
    loaded_vd: Dict[str, Dict[int, np.ndarray]] = {}
    gts_vd: Dict[int, np.ndarray] = {}
    for m in vd_models:
        p, g = load_pred_cache(cdir / f"visdrone_test_{m}.npz")
        loaded_vd[m] = p
        if not gts_vd:
            gts_vd = g

    # 1. maxDets sensitivity
    for md_label, md in (("maxDets_100", 100), ("maxDets_300", 300), ("maxDets_500", 500), ("uncapped", None)):
        out["visdrone_maxdets"][md_label] = {}
        for m in ("native_p2_1280_fp16", "native_p2_1280_qdq_fgcal_kld", "sahi_3x3_fp16", "bitscale_k4_fp16", "bitscale_k4_qdq_mse", "bitscale_k4_fgcal_kld", "bitscale_k4_fgcal_kld_sal"):
            met = evaluate_detection_metrics(_cap_dets(loaded_vd[m], md), gts_vd, 10)
            out["visdrone_maxdets"][md_label][m] = {k: round(met[k], 5) for k in ("mAP50", "mAP50_95", "AP50_vt", "AP50_t")}
        print(f"  [{md_label}] BS4_FgCal={out['visdrone_maxdets'][md_label]['bitscale_k4_fgcal_kld']} | SAHI={out['visdrone_maxdets'][md_label]['sahi_3x3_fp16']}", flush=True)

    # 2. Resolution stratified (sub-1900 vs FHD >=1900) + paired bootstrap on FHD!
    for sname, ids in (("sub1900", sub_ids), ("fhd_ge1900", fhd_ids)):
        g_sub = {i: gts_vd[i] for i in ids}
        out["visdrone_resolution_stratified"][sname] = {"n_images": len(ids), "models": {}}
        for m in ("e1_640_fp16", "native_p2_1280_fp16", "native_p2_1280_qdq_fgcal_kld", "sahi_3x3_fp16", "bitscale_k4_fp16", "bitscale_k4_fgcal_kld", "bitscale_k4_fgcal_kld_sal"):
            p_sub = {i: loaded_vd[m][i] for i in ids}
            met = evaluate_detection_metrics(p_sub, g_sub, 10)
            out["visdrone_resolution_stratified"][sname]["models"][m] = {k: round(met[k], 5) for k in ("mAP50", "mAP50_95", "AP50_vt", "AP50_t")}
    # Paired bootstrap on FHD (187 imgs): BitScale K=4 FgCal vs Native P2@1280 INT8 & FP16
    g_fhd = {i: gts_vd[i] for i in fhd_ids}
    c_bs4 = precompute_coco_bootstrap_cache({i: loaded_vd["bitscale_k4_fgcal_kld"][i] for i in fhd_ids}, g_fhd, 10, img_ids=fhd_ids, bins=("all", "vt", "t"))
    c_nat_int8 = precompute_coco_bootstrap_cache({i: loaded_vd["native_p2_1280_qdq_fgcal_kld"][i] for i in fhd_ids}, g_fhd, 10, img_ids=fhd_ids, bins=("all", "vt", "t"))
    c_nat_fp16 = precompute_coco_bootstrap_cache({i: loaded_vd["native_p2_1280_fp16"][i] for i in fhd_ids}, g_fhd, 10, img_ids=fhd_ids, bins=("all", "vt", "t"))
    out["visdrone_resolution_stratified"]["fhd_bootstrap_bs4_vs_native1280"] = {
        "vs_native_p2_1280_qdq_fgcal_kld": paired_coco_bootstrap([c_bs4], [c_nat_int8], metrics=("mAP50", "mAP50_95", "AP50_vt", "AP50_t"), n_boot=2000, seed=20261224, n_workers=8),
        "vs_native_p2_1280_fp16": paired_coco_bootstrap([c_bs4], [c_nat_fp16], metrics=("mAP50", "mAP50_95", "AP50_vt", "AP50_t"), n_boot=2000, seed=20261224, n_workers=8),
    }
    print("[FHD Bootstrap BS4_FgCal vs Native1280_FgCal]:", out["visdrone_resolution_stratified"]["fhd_bootstrap_bs4_vs_native1280"]["vs_native_p2_1280_qdq_fgcal_kld"], flush=True)

    # 3. Per-class VisDrone test-dev
    for m in ("e1_640_fp16", "e1_640_qdq_kld", "e1_640_qdq_fgcal_kld", "sahi_3x3_fp16", "bitscale_k4_fgcal_kld", "native_p2_1280_qdq_fgcal_kld"):
        out["visdrone_per_class"][m] = _per_class_ap(loaded_vd[m], gts_vd, VISDRONE_CLASSES)

    # 4. Per-class HIT-UAV test
    for m in ("hituav_e1_yolo26n_fp16", "hituav_e1_yolo26n_qdq_kld", "hituav_e1_yolo26n_qdq_mse", "hituav_e1_yolo26n_qdq_fgcal_kld", "hituav_e1_yolo26n_qdq_fgcal_mse_sal", "hituav_e2_yolo26n_p2_fp16", "hituav_e2_yolo26n_p2_qdq_kld", "hituav_e2_yolo26n_p2_qdq_fgcal_mse_sal"):
        p, g = load_pred_cache(cdir / f"hituav_test_{m}.npz")
        out["hituav_per_class"][m] = _per_class_ap(p, g, HITUAV_CLASSES)

    out_p = ROOT / "outputs" / "sealed_test" / "sealed_test_stratified_and_maxdets_audit.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
