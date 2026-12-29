#!/usr/bin/env python3
"""Compare MinMax, Percentile, KLD, MSE, FgCal-MSE, and FgCal-KLD activation calibrators."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bitscale_moe.fgcal import build_foreground_mask, calibrate_activation

METHODS = ("minmax", "percentile", "kld", "mse", "fgcal_mse", "fgcal_kld")


def run_calibration_benchmark(activations: np.ndarray, fg_weights: np.ndarray, fg_importance: float) -> list[dict]:
    rows = []
    for m in METHODS:
        res = calibrate_activation(
            activations,
            method=m,
            fg_weights=fg_weights,
            fg_importance=fg_importance,
        )
        rows.append(
            {
                "method": res.method,
                "clip_threshold": round(res.clip_threshold, 6),
                "scale": round(res.scale, 8),
                "fg_mse": round(res.fg_mse, 8),
                "bg_mse": round(res.bg_mse, 8),
                "weighted_mse": round(res.weighted_mse, 8),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--activations-npz", type=Path, default=None, help="NPZ with arrays 'act' and 'fg_mask'.")
    ap.add_argument("--fg-importance", type=float, default=0.80)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "fgcal")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--dry-run", action="store_true", help="Run calibrator math sanity check on synthetic sparse-tiny activations.")
    args = ap.parse_args()

    if args.dry_run:
        rng = np.random.default_rng(args.seed)
        # Background heavy-tailed clutter + sparse tiny foreground peaks
        act = rng.normal(0.0, 1.0, size=(1, 16, 80, 80)).astype(np.float32)
        fg_mask = build_foreground_mask(80, 80, [(0.20, 0.22, 0.23, 0.25), (0.71, 0.64, 0.74, 0.67)])
        act[:, :, fg_mask > 0.2] *= 0.6
        act[0, 0, 0, 0] = 24.0  # Extreme background specular outlier
        fg_w = np.broadcast_to(fg_mask[None, None, :, :], act.shape).copy()
    elif args.activations_npz and args.activations_npz.exists():
        data = np.load(args.activations_npz)
        act = data["act"].astype(np.float32)
        fg_w = data["fg_mask"].astype(np.float32)
    else:
        raise ValueError("Provide --activations-npz or pass --dry-run.")

    rows = run_calibration_benchmark(act, fg_w, args.fg_importance)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / ("fgcal_dryrun_compare.csv" if args.dry_run else "fgcal_compare.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (args.out_dir / "fgcal_summary.json").write_text(
        json.dumps({"dry_run": args.dry_run, "fg_importance": args.fg_importance, "results": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved calibration comparison to {csv_path}")
    for r in rows:
        print(f"  {r['method']:10s} | alpha={r['clip_threshold']:8.4f} | fg_mse={r['fg_mse']:.6f} | bg_mse={r['bg_mse']:.6f}")


if __name__ == "__main__":
    main()
