#!/usr/bin/env python3
"""Extract and convert VisDrone2019-DET archives into verified YOLO layout + YAML."""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm


VISDRONE_CLASSES = [
    "pedestrian",       # raw 1 -> 0
    "people",           # raw 2 -> 1
    "bicycle",          # raw 3 -> 2
    "car",              # raw 4 -> 3
    "van",              # raw 5 -> 4
    "truck",            # raw 6 -> 5
    "tricycle",         # raw 7 -> 6
    "awning-tricycle",  # raw 8 -> 7
    "bus",              # raw 9 -> 8
    "motor",            # raw 10 -> 9
]

SPLIT_MAP = {
    "VisDrone2019-DET-train": "train",
    "VisDrone2019-DET-val": "val",
    "VisDrone2019-DET-test-dev": "test",
}


def extract_zip(zip_path: Path, extract_root: Path, expected_dir: str) -> Path:
    target = extract_root / expected_dir
    if (target / "images").exists() and (target / "annotations").exists():
        return target
    print(f"Extracting {zip_path.name} -> {extract_root} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_root)
    if not target.exists():
        # Handle nested wrappers or flat images/annotations archives (e.g. test-dev.zip)
        matches = list(extract_root.rglob(expected_dir))
        if matches:
            target = matches[0]
        elif (extract_root / "images").exists() and (extract_root / "annotations").exists():
            target.mkdir(parents=True, exist_ok=True)
            shutil.move(str(extract_root / "images"), str(target / "images"))
            shutil.move(str(extract_root / "annotations"), str(target / "annotations"))
        else:
            raise FileNotFoundError(f"Expected directory {expected_dir} not found after extracting {zip_path}")
    return target


def convert_split(source_dir: Path, out_root: Path, split: str) -> dict:
    src_imgs = source_dir / "images"
    src_anns = source_dir / "annotations"
    dst_imgs = out_root / "images" / split
    dst_lbls = out_root / "labels" / split
    dst_imgs.mkdir(parents=True, exist_ok=True)
    dst_lbls.mkdir(parents=True, exist_ok=True)

    img_files = sorted(p for p in src_imgs.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    stats = {
        "images": 0,
        "valid_boxes": 0,
        "skipped_ignored_score0": 0,
        "skipped_other_cls": 0,
        "skipped_degenerate": 0,
        "clipped_boxes": 0,
        "missing_ann_files": 0,
        "empty_label_images": 0,
        "class_counts": Counter(),
        "image_sizes_sample": [],
    }

    for img_path in tqdm(img_files, desc=f"VisDrone->{split}", ncols=90):
        dst_img = dst_imgs / img_path.name
        if not dst_img.exists():
            shutil.copy2(img_path, dst_img)
        with Image.open(dst_img) as im:
            iw, ih = im.size
        if len(stats["image_sizes_sample"]) < 5:
            stats["image_sizes_sample"].append([iw, ih])

        ann_path = src_anns / img_path.with_suffix(".txt").name
        lines: list[str] = []
        if not ann_path.exists():
            stats["missing_ann_files"] += 1
        else:
            raw_text = ann_path.read_text(encoding="utf-8", errors="ignore").strip()
            for ln in raw_text.splitlines():
                parts = [p.strip() for p in ln.split(",") if p.strip() != ""]
                if len(parts) < 6:
                    continue
                x, y, w, h = map(float, parts[:4])
                score_flag = int(float(parts[4]))
                raw_cls = int(float(parts[5]))
                if score_flag == 0 or raw_cls == 0:
                    stats["skipped_ignored_score0"] += 1
                    continue
                if raw_cls < 1 or raw_cls > 10:
                    stats["skipped_other_cls"] += 1
                    continue

                x1, y1, x2, y2 = x, y, x + w, y + h
                cx1 = max(0.0, min(float(iw), x1))
                cy1 = max(0.0, min(float(ih), y1))
                cx2 = max(0.0, min(float(iw), x2))
                cy2 = max(0.0, min(float(ih), y2))
                if (cx1 != x1) or (cy1 != y1) or (cx2 != x2) or (cy2 != y2):
                    stats["clipped_boxes"] += 1
                cw, ch = cx2 - cx1, cy2 - cy1
                if cw <= 0.5 or ch <= 0.5:
                    stats["skipped_degenerate"] += 1
                    continue

                cls_id = raw_cls - 1
                xc = (cx1 + 0.5 * cw) / iw
                yc = (cy1 + 0.5 * ch) / ih
                wn = cw / iw
                hn = ch / ih
                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")
                stats["valid_boxes"] += 1
                stats["class_counts"][str(cls_id)] += 1

        if not lines:
            stats["empty_label_images"] += 1
        (dst_lbls / img_path.with_suffix(".txt").name).write_text("".join(lines), encoding="utf-8")
        stats["images"] += 1

    stats["class_counts"] = dict(sorted(stats["class_counts"].items(), key=lambda kv: int(kv[0])))
    return stats


def write_yaml(out_root: Path) -> Path:
    yaml_path = out_root / "visdrone.yaml"
    lines = [
        f"path: {out_root.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(VISDRONE_CLASSES)}",
        "names:",
    ]
    for i, name in enumerate(VISDRONE_CLASSES):
        lines.append(f"  {i}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("./data/visdrone_raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("./data/visdrone"))
    ap.add_argument("--cleanup-extracted", action="store_true")
    args = ap.parse_args()

    extract_root = args.out_dir / "_extracted"
    extract_root.mkdir(parents=True, exist_ok=True)
    audit: dict = {"splits": {}}

    for folder_name, split in SPLIT_MAP.items():
        zpath = args.raw_dir / f"{folder_name}.zip"
        if not zpath.exists():
            print(f"[SKIP] {zpath} not found")
            continue
        src = extract_zip(zpath, extract_root, folder_name)
        audit["splits"][split] = convert_split(src, args.out_dir, split)

    yaml_path = write_yaml(args.out_dir)
    audit["yaml_path"] = str(yaml_path.resolve())
    audit_path = args.out_dir / "conversion_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.cleanup_extracted and extract_root.exists():
        shutil.rmtree(extract_root)
    print(f"Wrote {yaml_path} and {audit_path}")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
