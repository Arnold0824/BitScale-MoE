#!/usr/bin/env python3
"""Assemble, verify, and convert AI-TOD-v2 (train+val official JSON v2) to YOLO format + MD5 audit.

Strictly uses annotations_v2.zip (aitod_train_v2.json, aitod_val_v2.json).
Never touches test split until test.zip.part1-4 finishes and v1/v2 label alignment is audited.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "aitodv2_raw"
META_ZIP = ROOT / "data" / "aitodv2_meta" / "annotations_v2.zip"
OUT_DIR = ROOT / "data" / "aitodv2"


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assemble_parts(parts: List[Path], out_zip: Path) -> None:
    if out_zip.exists() and out_zip.stat().st_size == sum(p.stat().st_size for p in parts):
        print(f"[skip] {out_zip.name} already assembled ({out_zip.stat().st_size / 1e9:.2f} GB)")
        return
    print(f"[concat] Assembling {len(parts)} parts -> {out_zip.name}")
    with out_zip.open("wb") as dst:
        for p in parts:
            with p.open("rb") as src:
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)


def main() -> None:
    val_zip = RAW_DIR / "val.zip"
    train_parts = [RAW_DIR / f"train.zip.part{i}" for i in (1, 2, 3, 4)]
    for p in [val_zip, *train_parts]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")

    train_zip = RAW_DIR / "train.zip"
    assemble_parts(train_parts, train_zip)

    extract_root = RAW_DIR / "extracted"
    for sp, zp in (("train", train_zip), ("val", val_zip)):
        marker = extract_root / f".done_{sp}"
        if marker.exists():
            print(f"[skip] {sp} already extracted")
            continue
        print(f"[extract] {zp.name} -> {extract_root / sp}")
        dst = extract_root / sp
        dst.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(dst)
        marker.write_text("ok\n", encoding="utf-8")

    # Index extracted image paths by filename
    split_md5s: Dict[str, set] = {}
    audit: Dict[str, dict] = {"splits": {}, "md5_overlaps": {}}
    class_names: List[str] = []

    with zipfile.ZipFile(META_ZIP, "r") as zf:
        for sp, jname in (("train", "annotations/aitod_train_v2.json"), ("val", "annotations/aitod_val_v2.json")):
            meta = json.loads(zf.read(jname))
            cats = sorted(meta["categories"], key=lambda c: c["id"])
            cat_map = {c["id"]: i for i, c in enumerate(cats)}
            class_names = [c["name"] for c in cats]

            # Build file lookup for this split
            src_map = {p.name: p for p in (extract_root / sp).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
            print(f"[index] {sp}: found {len(src_map)} extracted images (JSON expects {len(meta['images'])})")

            anns_by_img: Dict[int, List[dict]] = {}
            for a in meta["annotations"]:
                if a.get("iscrowd", 0):
                    continue
                anns_by_img.setdefault(a["image_id"], []).append(a)

            out_img_dir = OUT_DIR / "images" / sp
            out_lbl_dir = OUT_DIR / "labels" / sp
            out_img_dir.mkdir(parents=True, exist_ok=True)
            out_lbl_dir.mkdir(parents=True, exist_ok=True)

            n_imgs = 0
            n_missing = 0
            n_boxes = 0
            n_dropped = 0
            cls_counts: Counter = Counter()
            size_hist = Counter()
            md5s = set()

            for im_info in meta["images"]:
                fname = im_info["file_name"]
                sp_img = src_map.get(fname)
                if sp_img is None:
                    n_missing += 1
                    continue
                iw, ih = float(im_info["width"]), float(im_info["height"])
                dp = out_img_dir / fname
                if not dp.exists():
                    dp.symlink_to(sp_img.resolve())
                md5s.add(md5_file(sp_img))

                lines: List[str] = []
                for a in anns_by_img.get(im_info["id"], []):
                    x, y, w, h = map(float, a["bbox"])
                    x1, y1 = max(0.0, x), max(0.0, y)
                    x2, y2 = min(iw, x + w), min(ih, y + h)
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 1.0 or bh < 1.0 or a["category_id"] not in cat_map:
                        n_dropped += 1
                        continue
                    ci = cat_map[a["category_id"]]
                    lines.append(f"{ci} {(x1 + 0.5 * bw) / iw:.6f} {(y1 + 0.5 * bh) / ih:.6f} {bw / iw:.6f} {bh / ih:.6f}")
                    cls_counts[class_names[ci]] += 1
                    sg = (bw * bh) ** 0.5
                    if sg < 8:
                        size_hist["vt(<8px)"] += 1
                    elif sg < 16:
                        size_hist["t(8-16px)"] += 1
                    elif sg < 32:
                        size_hist["s(16-32px)"] += 1
                    else:
                        size_hist["m+(>=32px)"] += 1
                    n_boxes += 1

                (out_lbl_dir / Path(fname).with_suffix(".txt")).write_text(
                    ("\n".join(lines) + "\n") if lines else "", encoding="utf-8"
                )
                n_imgs += 1

            split_md5s[sp] = md5s
            audit["splits"][sp] = {
                "images": n_imgs,
                "missing": n_missing,
                "boxes": n_boxes,
                "dropped": n_dropped,
                "class_counts": dict(cls_counts),
                "size_hist": dict(size_hist),
            }

    audit["classes"] = class_names
    audit["md5_overlaps"]["train&val"] = len(split_md5s["train"] & split_md5s["val"])

    yaml_lines = [
        f"path: {OUT_DIR.resolve()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for i, nm in enumerate(class_names):
        yaml_lines.append(f"  {i}: {nm}")
    (OUT_DIR / "aitodv2.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    (OUT_DIR / "conversion_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
