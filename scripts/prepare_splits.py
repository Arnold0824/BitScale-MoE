#!/usr/bin/env python3
"""Verify dataset splits, prevent leakage, and build stratified INT8 calibration manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Set

import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)


def _quick_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _label_box_count(img_path: Path, labels_root: Path, images_root: Path) -> int:
    rel = img_path.relative_to(images_root).with_suffix(".txt")
    lbl = labels_root / rel
    if not lbl.exists():
        return 0
    return sum(1 for ln in lbl.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())


def audit_and_build_calibration(
    dataset_dir: Path,
    calib_out: Path,
    calib_samples: int,
    seed: int,
    audit_only: bool = False,
) -> Dict[str, object]:
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    splits: Dict[str, List[Path]] = {}
    hashes: Dict[str, Set[str]] = {}
    for sp in ("train", "val", "test"):
        imgs = _list_images(images_dir / sp)
        splits[sp] = imgs
        hashes[sp] = {_quick_md5(p) for p in imgs}

    overlaps = {
        "train_val": len(hashes["train"] & hashes["val"]),
        "train_test": len(hashes["train"] & hashes["test"]),
        "val_test": len(hashes["val"] & hashes["test"]),
    }

    # Stratified sampling of train images by object count quantiles (strictly zero val/test leakage)
    rng = np.random.default_rng(seed)
    train_imgs = splits["train"]
    selected: List[str] = []
    if train_imgs:
        counts = np.array([_label_box_count(p, labels_dir / "train", images_dir / "train") for p in train_imgs])
        q_bins = np.quantile(counts, [0.0, 0.25, 0.5, 0.75, 1.0]) if len(counts) >= 4 else np.array([0, 1])
        bin_ids = np.digitize(counts, q_bins[1:-1], right=True)
        n_target = min(calib_samples, len(train_imgs))
        per_bin = max(1, n_target // (int(bin_ids.max()) + 1))
        chosen_idx: List[int] = []
        for b in range(int(bin_ids.max()) + 1):
            members = np.where(bin_ids == b)[0]
            if members.size == 0:
                continue
            take = min(per_bin, members.size)
            chosen_idx.extend(rng.choice(members, size=take, replace=False).tolist())
        # Fill remainder deterministically
        remaining = list(set(range(len(train_imgs))) - set(chosen_idx))
        if len(chosen_idx) < n_target and remaining:
            extra = rng.choice(remaining, size=min(n_target - len(chosen_idx), len(remaining)), replace=False)
            chosen_idx.extend(extra.tolist())
        chosen_idx = sorted(chosen_idx[:n_target])
        # Preserve symlink path inside data/<ds>/images/train/ (NEVER .resolve() into raw dirs!)
        selected = [os.path.abspath(train_imgs[i]) for i in chosen_idx]

    if not audit_only:
        calib_out.parent.mkdir(parents=True, exist_ok=True)
        calib_out.write_text("\n".join(selected) + ("\n" if selected else ""), encoding="utf-8")

    return {
        "dataset": dataset_dir.name,
        "counts": {k: len(v) for k, v in splits.items()},
        "md5_overlaps": overlaps,
        "calibration_selected": len(selected),
        "calibration_manifest": str(calib_out),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("./data"))
    ap.add_argument("--calib-samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--audit-only", action="store_true", help="Compute split/MD5 audit without overwriting existing calibration manifests.")
    args = ap.parse_args()

    report: Dict[str, object] = {"seed": args.seed, "datasets": {}}
    for ds in ("visdrone", "aitodv2", "hituav", "uavdt"):
        dpath = args.data_root / ds
        if not dpath.exists():
            continue
        out_txt = args.data_root / "calibration" / f"{ds}_calib_{args.calib_samples}.txt"
        report["datasets"][ds] = audit_and_build_calibration(dpath, out_txt, args.calib_samples, args.seed, audit_only=args.audit_only)  # type: ignore[index]

    rpath = args.data_root / "calibration" / "split_audit_report.json"
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote split & leakage audit report to {rpath}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
