#!/usr/bin/env python3
"""Convert UAVDT-Benchmark-M to YOLO format with STRICT Sequence-ID-disjoint train/val/test splits.

Official test sequences (20) stay sealed as `test`.
From official train sequences (30), we hold out 6 stratified whole sequences as `val`
so ZERO frames from the same video sequence ever cross train / val / test.
Also writes sequence_attrs.json (daylight/night/fog, alt, view) for Elastic-K streaming evaluation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "uavdt_raw"
OUT_DIR = ROOT / "data" / "uavdt"

# Official UAVDT object categories in *_gt_whole.txt col 9 (1-indexed): 1=car, 2=truck, 3=bus
CLASS_MAP = {1: 0, 2: 1, 3: 2}
CLASS_NAMES = ["car", "truck", "bus"]


def _parse_seq_attrs(attr_dir: Path) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for p in sorted(attr_dir.glob("*.txt")):
        # Strip trailing spaces like 'M0701 _attr.txt'
        seq_id = p.stem.replace("_attr", "").strip()
        txt = p.read_text(encoding="utf-8", errors="ignore").strip()
        if not txt:
            continue
        vals = [int(x) for x in txt.replace("\r", "").replace(",", " ").split() if x.isdigit()]
        out[seq_id] = vals
    return out


def _pick_stratified_val_seqs(train_seqs: List[str], attrs: Dict[str, List[int]], n_val: int = 6) -> Set[str]:
    """Deterministically pick n_val whole sequences covering weather (day/night/fog) & altitude."""
    # Attr indices (per readme): 0=daylight,1=night,2=fog, 3=low,4=med,5=high
    buckets: Dict[Tuple[int, int], List[str]] = {}
    for s in sorted(train_seqs):
        a = attrs.get(s, [])
        weather = a.index(1) if len(a) >= 3 and 1 in a[:3] else 0
        alt = (a[3:6].index(1)) if len(a) >= 6 and 1 in a[3:6] else 1
        buckets.setdefault((weather, alt), []).append(s)

    picked: List[str] = []
    # Round-robin from each bucket taking the last sorted sequence
    for key in sorted(buckets.keys()):
        if len(picked) >= n_val:
            break
        picked.append(buckets[key][-1])
    for s in sorted(train_seqs, reverse=True):
        if len(picked) >= n_val:
            break
        if s not in picked:
            picked.append(s)
    return set(picked)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--frame-stride", type=int, default=5, help="Keep 1 of every N frames for YOLO train/val sets (test keeps stride for Elastic-K or full).")
    ap.add_argument("--test-stride", type=int, default=1, help="Test streaming stride (1 = full video sequence for Elastic-K).")
    ap.add_argument("--n-val-seqs", type=int, default=6)
    args = ap.parse_args()

    meta_dir = args.raw_dir / "meta"
    if not (meta_dir / "M_attr").exists():
        meta_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.raw_dir / "M_attr.zip", "r") as zf:
            zf.extractall(meta_dir)
    if not (meta_dir / "UAV-benchmark-MOTD_v1.0" / "GT").exists():
        with zipfile.ZipFile(args.raw_dir / "UAV-benchmark-MOTD_v1.0.zip", "r") as zf:
            zf.extractall(meta_dir)

    img_extract = args.raw_dir / "extracted_M"
    if not img_extract.exists():
        print(f"[extract] Extracting {args.raw_dir / 'UAV-benchmark-M.zip'} -> {img_extract} ...")
        img_extract.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.raw_dir / "UAV-benchmark-M.zip", "r") as zf:
            zf.extractall(img_extract)

    # Locate sequence directories containing M*.jpg
    seq_dirs: Dict[str, Path] = {}
    for p in img_extract.rglob("M[0-9][0-9][0-9][0-9]"):
        if p.is_dir():
            seq_dirs[p.name.strip()] = p
    print(f"[seqs] Found {len(seq_dirs)} extracted sequence dirs")

    train_attrs = _parse_seq_attrs(meta_dir / "M_attr" / "train")
    test_attrs = _parse_seq_attrs(meta_dir / "M_attr" / "test")
    official_train = sorted(s for s in train_attrs if s in seq_dirs)
    official_test = sorted(s for s in test_attrs if s in seq_dirs)
    assert len(set(official_train) & set(official_test)) == 0, "Official train/test sequence leak!"

    val_seqs = _pick_stratified_val_seqs(official_train, train_attrs, n_val=args.n_val_seqs)
    train_seqs = [s for s in official_train if s not in val_seqs]
    split_map = {
        "train": train_seqs,
        "val": sorted(val_seqs),
        "val_stream": sorted(val_seqs),
        "test": official_test,
    }
    assert len(set(split_map["train"]) & set(split_map["val"])) == 0
    assert len(set(split_map["train"]) & set(split_map["test"])) == 0
    assert len(set(split_map["val"]) & set(split_map["test"])) == 0

    gt_root = meta_dir / "UAV-benchmark-MOTD_v1.0" / "GT"
    audit = {
        "classes": CLASS_NAMES,
        "frame_stride_train_val": args.frame_stride,
        "frame_stride_test": args.test_stride,
        "sequences": split_map,
        "seq_overlap": {"train&val": 0, "train&test": 0, "val&test": 0},
        "splits": {},
        "seq_attrs": {**train_attrs, **test_attrs},
    }

    for split, seqs in split_map.items():
        stride = args.test_stride if split in ("test", "val_stream") else args.frame_stride
        out_imgs = args.out_dir / "images" / split
        out_lbls = args.out_dir / "labels" / split
        out_imgs.mkdir(parents=True, exist_ok=True)
        out_lbls.mkdir(parents=True, exist_ok=True)

        cls_counts: Counter = Counter()
        n_frames = 0
        n_boxes = 0
        n_ignored = 0

        for seq in seqs:
            sdir = seq_dirs[seq]
            gt_file = gt_root / f"{seq}_gt_whole.txt"
            if not gt_file.exists():
                gt_file = gt_root / f"{seq}_gt.txt"
            if not gt_file.exists():
                print(f"[warn] Missing GT for {seq}, skipping")
                continue

            by_frame: Dict[int, List[Tuple[int, float, float, float, float]]] = {}
            for ln in gt_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                cols = [c.strip() for c in ln.split(",")]
                if len(cols) < 9:
                    continue
                fi = int(cols[0])
                left, top, w, h = float(cols[2]), float(cols[3]), float(cols[4]), float(cols[5])
                cls_raw = int(cols[8])
                if cls_raw not in CLASS_MAP:
                    n_ignored += 1
                    continue
                by_frame.setdefault(fi, []).append((CLASS_MAP[cls_raw], left, top, w, h))

            jpgs = sorted(sdir.glob("*.jpg"))
            if not jpgs:
                continue
            sample = cv2.imread(str(jpgs[0]))
            if sample is None:
                continue
            ih, iw = float(sample.shape[0]), float(sample.shape[1])

            for idx_f, jp in enumerate(jpgs):
                if idx_f % stride != 0:
                    continue
                # Extract 1-indexed frame number from e.g. img000001.jpg
                digits = "".join(ch for ch in jp.stem if ch.isdigit())
                if not digits:
                    continue
                fi = int(digits)
                dst_img = out_imgs / f"{seq}_{jp.name}"
                if not dst_img.exists():
                    # Symlink saves 6+ GB duplication on ext4 while keeping absolute paths fast
                    dst_img.symlink_to(jp.resolve())
                lines: List[str] = []
                for ci, left, top, w, h in by_frame.get(fi, []):
                    x1, y1 = max(0.0, left), max(0.0, top)
                    x2, y2 = min(iw, left + w), min(ih, top + h)
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 2.0 or bh < 2.0:
                        continue
                    lines.append(f"{ci} {(x1 + 0.5 * bw) / iw:.6f} {(y1 + 0.5 * bh) / ih:.6f} {bw / iw:.6f} {bh / ih:.6f}")
                    cls_counts[CLASS_NAMES[ci]] += 1
                    n_boxes += 1
                (out_lbls / f"{seq}_{jp.stem}.txt").write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
                n_frames += 1

        audit["splits"][split] = {
            "num_seqs": len(seqs),
            "frames": n_frames,
            "boxes": n_boxes,
            "ignored_or_unknown_cls": n_ignored,
            "class_counts": dict(cls_counts),
        }

    yaml_text = f"""path: {args.out_dir.resolve()}
train: images/train
val: images/val
test: images/test
nc: 3
names:
  0: car
  1: truck
  2: bus
"""
    (args.out_dir / "uavdt.yaml").write_text(yaml_text, encoding="utf-8")
    (args.out_dir / "conversion_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "seq_attrs"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
