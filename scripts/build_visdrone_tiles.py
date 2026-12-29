#!/usr/bin/env python3
"""Build leak-free VisDrone 3x3 tile-scale dataset strictly matching BitScale-MoE inference grid.

Zero split leakage: train tiles come ONLY from images/train; val tiles come ONLY from images/val.
Test split is NOT touched (sealed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bitscale_moe.tiling import build_tile_grid


def _load_norm_labels(lbl_path: Path) -> np.ndarray:
    if not lbl_path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows: List[List[float]] = []
    for ln in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        cols = ln.strip().split()
        if len(cols) >= 5:
            rows.append([float(x) for x in cols[:5]])
    return np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)


def _crop_boxes_to_tile(
    labels_norm: np.ndarray,
    iw: int,
    ih: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    min_vis_ratio: float = 0.35,
    min_box_px: float = 2.0,
) -> List[Tuple[int, float, float, float, float]]:
    if labels_norm.size == 0:
        return []
    tw = float(max(x2 - x1, 1))
    th = float(max(y2 - y1, 1))
    cls = labels_norm[:, 0].astype(np.int32)
    cx = labels_norm[:, 1] * iw
    cy = labels_norm[:, 2] * ih
    bw = labels_norm[:, 3] * iw
    bh = labels_norm[:, 4] * ih
    bx1 = cx - 0.5 * bw
    by1 = cy - 0.5 * bh
    bx2 = cx + 0.5 * bw
    by2 = cy + 0.5 * bh
    orig_area = np.maximum(bw * bh, 1e-6)

    cx1 = np.clip(bx1, x1, x2)
    cy1 = np.clip(by1, y1, y2)
    cx2 = np.clip(bx2, x1, x2)
    cy2 = np.clip(by2, y1, y2)
    cw = np.maximum(0.0, cx2 - cx1)
    ch = np.maximum(0.0, cy2 - cy1)
    vis = (cw * ch) / orig_area

    out: List[Tuple[int, float, float, float, float]] = []
    for k in range(len(cls)):
        if vis[k] < min_vis_ratio or cw[k] < min_box_px or ch[k] < min_box_px:
            continue
        nxc = ((0.5 * (cx1[k] + cx2[k])) - x1) / tw
        nyc = ((0.5 * (cy1[k] + cy2[k])) - y1) / th
        nw = cw[k] / tw
        nh = ch[k] / th
        out.append((int(cls[k]), float(nxc), float(nyc), float(nw), float(nh)))
    return out


def process_split(
    split: str,
    src_root: Path,
    dst_root: Path,
    rows: int,
    cols: int,
    overlap: float,
    max_tiles_per_img: int,
    seed: int,
    include_full_anchor: bool,
) -> dict:
    img_dir = src_root / "images" / split
    lbl_dir = src_root / "labels" / split
    out_img_dir = dst_root / "images" / split
    out_lbl_dir = dst_root / "labels" / split
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    paths = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    total_tiles = 0
    total_boxes = 0
    anchors_added = 0

    for ip in paths:
        im = cv2.imread(str(ip))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        lbl_p = lbl_dir / ip.relative_to(img_dir).with_suffix(".txt")
        labels_norm = _load_norm_labels(lbl_p)
        tiles = build_tile_grid(ih, iw, rows, cols, overlap)

        candidates = []
        for ti, sp in enumerate(tiles):
            boxes = _crop_boxes_to_tile(labels_norm, iw, ih, sp.x1, sp.y1, sp.x2, sp.y2)
            if not boxes:
                continue
            # Count tiny/small boxes to ensure high-density tiny-object tiles are always covered
            n_small = sum(1 for b in boxes if (b[3] * b[4]) <= 0.01)
            candidates.append((ti, sp, boxes, n_small + 0.25 * len(boxes)))

        if not candidates:
            continue

        if max_tiles_per_img > 0 and len(candidates) > max_tiles_per_img:
            # Always keep the densest tiny-object tile + random occupied tile(s) for diversity
            candidates.sort(key=lambda x: x[3], reverse=True)
            chosen = [candidates[0]]
            rest = candidates[1:]
            pick_n = max_tiles_per_img - 1
            if pick_n > 0 and rest:
                ridx = rng.choice(len(rest), size=min(pick_n, len(rest)), replace=False)
                for ri in ridx:
                    chosen.append(rest[int(ri)])
        else:
            chosen = candidates

        stem = ip.stem
        for ti, sp, boxes, _ in chosen:
            crop = im[sp.y1 : sp.y2, sp.x1 : sp.x2]
            out_ip = out_img_dir / f"{stem}_t{ti}.jpg"
            out_lp = out_lbl_dir / f"{stem}_t{ti}.txt"
            cv2.imwrite(str(out_ip), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            out_lp.write_text("\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes) + "\n", encoding="utf-8")
            total_tiles += 1
            total_boxes += len(boxes)

        # Keep a small fraction of full-image anchors so E2-tile does not forget full-frame context
        if include_full_anchor and rng.random() < 0.20 and lbl_p.exists():
            out_ip = out_img_dir / f"{stem}_full.jpg"
            out_lp = out_lbl_dir / f"{stem}_full.txt"
            if not out_ip.exists():
                out_ip.symlink_to(ip.resolve())
            if not out_lp.exists():
                out_lp.symlink_to(lbl_p.resolve())
            anchors_added += 1

    return {"split": split, "source_imgs": len(paths), "tiles_written": total_tiles, "full_anchors": anchors_added, "total_boxes": total_boxes}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "data" / "visdrone")
    ap.add_argument("--dst", type=Path, default=ROOT / "data" / "visdrone_tiles")
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--overlap", type=float, default=0.15)
    ap.add_argument("--max-train-tiles", type=int, default=2)
    ap.add_argument("--max-val-tiles", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    # Ensure zero test touch (sealed!)
    rep = {
        "seed": args.seed,
        "grid": {"rows": args.rows, "cols": args.cols, "overlap": args.overlap},
        "train": process_split("train", args.src, args.dst, args.rows, args.cols, args.overlap, args.max_train_tiles, args.seed, include_full_anchor=True),
        "val": process_split("val", args.src, args.dst, args.rows, args.cols, args.overlap, args.max_val_tiles, args.seed + 1, include_full_anchor=False),
    }

    yaml_text = f"""path: {args.dst.resolve()}
train: images/train
val: images/val
nc: 10
names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
"""
    (args.dst / "visdrone_tiles.yaml").write_text(yaml_text, encoding="utf-8")
    (args.dst / "tile_audit.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
