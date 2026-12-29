#!/usr/bin/env python3
"""True dataset-level paired image-resampled COCO bootstrap (95% CI) + Holm-Bonferroni across multi-seed .npz caches.

Expected .npz format per (method, seed):
  - `pred_<idx>`: [N, 6] float32 (x1, y1, x2, y2, score, cls_id)
  - `gt_<idx>`:   [M, 5] float32 (x1, y1, x2, y2, cls_id)

Strictly verifies identical sorted image IDs and GT arrays across all methods & seeds.
Computes:
  1. Per-seed and multi-seed mean +/- std across exact dataset COCO metrics (mAP50, mAP50_95, AP50_vt, AP50_t, ...).
  2. True dataset-level paired image-resampled COCO bootstrap (B=2000, penalizing all FPs including absent classes)
     both per-seed and pooled across seeds, with Phipson-Smyth finite-sample p-values and Holm-Bonferroni correction.
  3. Explicitly distinguishes image-sampling uncertainty (bootstrap CI) from training-seed variance (3-seed std).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bitscale_moe.metrics import (
    evaluate_detection_metrics,
    paired_coco_bootstrap,
    precompute_coco_bootstrap_cache,
)


def load_pred_cache(npz_path: Path) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    data = np.load(npz_path, allow_pickle=False)
    preds: Dict[int, np.ndarray] = {}
    gts: Dict[int, np.ndarray] = {}
    for k in data.files:
        if k.startswith("pred_"):
            preds[int(k[5:])] = data[k].astype(np.float32)
        elif k.startswith("gt_"):
            gts[int(k[3:])] = data[k].astype(np.float32)
    return preds, gts


def save_pred_cache(npz_path: Path, preds: Dict[int, np.ndarray], gts: Dict[int, np.ndarray]) -> None:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, np.ndarray] = {}
    for k, v in preds.items():
        payload[f"pred_{k}"] = np.asarray(v, dtype=np.float32).reshape(-1, 6)
    for k, v in gts.items():
        payload[f"gt_{k}"] = np.asarray(v, dtype=np.float32).reshape(-1, 5)
    np.savez_compressed(npz_path, **payload)


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def _assert_gt_alignment(ref_ids: List[int], ref_gts: Dict[int, np.ndarray], cur_gts: Dict[int, np.ndarray], label: str) -> None:
    cur_ids = sorted(cur_gts.keys())
    if cur_ids != ref_ids:
        raise ValueError(f"Image ID mismatch in {label}: expected {len(ref_ids)} IDs, got {len(cur_ids)}")
    for img_id in ref_ids:
        a, b = ref_gts[img_id], cur_gts[img_id]
        if a.shape != b.shape or (a.size > 0 and not np.allclose(a, b, atol=1e-5)):
            raise ValueError(f"GT mismatch for img_id={img_id} in {label}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True, help="Dir containing <method>_s<seed>.npz files.")
    ap.add_argument("--primary", type=str, required=True, help="Primary method prefix (e.g. bitscale_k4_fgcal_kld).")
    ap.add_argument("--baselines", type=str, required=True, help="Comma-separated baseline method prefixes.")
    ap.add_argument("--seeds", type=str, default="20261224,20261225,20261226")
    ap.add_argument("--num-classes", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    methods = [args.primary] + [b.strip() for b in args.baselines.split(",") if b.strip()]
    boot_metrics = ("mAP50", "mAP50_95", "AP50_vt", "AP50_t")

    seed_metrics: Dict[str, Dict[str, dict]] = {m: {} for m in methods}
    boot_caches: Dict[str, List[dict]] = {m: [] for m in methods}
    ref_ids: List[int] | None = None
    ref_gts: Dict[int, np.ndarray] | None = None

    for m in methods:
        for sd in seeds:
            p = args.cache_dir / f"{m}_s{sd}.npz"
            if not p.exists():
                raise FileNotFoundError(f"Missing prediction cache: {p}")
            preds, gts = load_pred_cache(p)
            if ref_ids is None:
                ref_ids = sorted(gts.keys())
                ref_gts = gts
            else:
                assert ref_gts is not None
                _assert_gt_alignment(ref_ids, ref_gts, gts, f"{m}_s{sd}")
            full_m = evaluate_detection_metrics(preds, gts, args.num_classes)
            seed_metrics[m][str(sd)] = {k: round(v, 5) for k, v in full_m.items()}
            boot_caches[m].append(
                precompute_coco_bootstrap_cache(preds, gts, args.num_classes, img_ids=ref_ids, bins=("all", "vt", "t"))
            )

    summary: Dict[str, dict] = {}
    for m in methods:
        summary[m] = {"per_seed": seed_metrics[m], "mean_std": {}}
        keys = list(next(iter(seed_metrics[m].values())).keys())
        for k in keys:
            arr = np.asarray([seed_metrics[m][str(sd)][k] for sd in seeds], dtype=np.float64)
            summary[m]["mean_std"][k] = {
                "mean": round(float(arr.mean()), 5),
                "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 5),
            }

    comparisons: Dict[str, dict] = {}
    raw_p_by_metric: Dict[str, Dict[str, float]] = {mk: {} for mk in boot_metrics}

    for b in methods[1:]:
        pooled = paired_coco_bootstrap(
            boot_caches[args.primary], boot_caches[b], metrics=boot_metrics, n_boot=args.n_boot, seed=seeds[0]
        )
        per_seed_boot: Dict[str, dict] = {}
        for si, sd in enumerate(seeds):
            per_seed_boot[str(sd)] = paired_coco_bootstrap(
                [boot_caches[args.primary][si]], [boot_caches[b][si]], metrics=boot_metrics, n_boot=args.n_boot, seed=sd
            )
        for mk in boot_metrics:
            raw_p_by_metric[mk][b] = pooled[mk]["p_value"]
        comparisons[b] = {
            "n_images": len(ref_ids or []),
            "pooled_dataset_bootstrap": pooled,
            "per_seed_dataset_bootstrap": per_seed_boot,
        }

    for mk in boot_metrics:
        holm = holm_bonferroni(raw_p_by_metric[mk])
        for b in comparisons:
            comparisons[b]["pooled_dataset_bootstrap"][mk]["holm_p"] = holm[b]

    report = {
        "primary": args.primary,
        "seeds": seeds,
        "n_boot": args.n_boot,
        "variance_note": (
            "mean_std reflects across-seed training variance (ddof=1); "
            "pooled_dataset_bootstrap 95% CI reflects paired image-resampling uncertainty on the evaluation split."
        ),
        "methods": summary,
        "comparisons": comparisons,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({b: c["pooled_dataset_bootstrap"] for b, c in comparisons.items()}, indent=2, ensure_ascii=False))
    print(f"Saved {args.out_json}")


if __name__ == "__main__":
    main()
