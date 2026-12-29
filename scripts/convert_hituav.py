#!/usr/bin/env python3
"""Convert HIT-UAV v1.2.1 official COCO JSON annotations to YOLO format + MD5 leakage audit."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
RAW_ZIP = ROOT / "data" / "hituav_raw" / "HIT-UAV-Infrared-Thermal-Dataset-v1.2.1.zip"
EXTRACT_DIR = ROOT / "data" / "hituav_raw" / "extracted"
OUT_DIR = ROOT / "data" / "hituav"


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if not EXTRACT_DIR.exists():
        print(f"[extract] Extracting {RAW_ZIP} -> {EXTRACT_DIR}")
        EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(RAW_ZIP, "r") as zf:
            zf.extractall(EXTRACT_DIR)

    normal_root = next(EXTRACT_DIR.rglob("normal_json"))
    ann_dir = normal_root / "annotations"

    # Build contiguous class mapping sorted by official COCO category_id
    train_meta = json.loads((ann_dir / "train.json").read_text(encoding="utf-8"))
    # Exclude DontCare (ignore region) so evaluation & training stay strictly on 4 real classes
    cats = sorted([c for c in train_meta["categories"] if c["name"].lower() != "dontcare"], key=lambda c: c["id"])
    cat_id_to_idx = {c["id"]: i for i, c in enumerate(cats)}
    class_names = [c["name"] for c in cats]
    print(f"[classes] ({len(cats)}): {list(enumerate(class_names))}")

    audit: Dict[str, dict] = {"classes": class_names, "splits": {}, "md5_overlaps": {}}
    split_md5s: Dict[str, set] = {}

    for split in ("train", "val", "test"):
        meta = json.loads((ann_dir / f"{split}.json").read_text(encoding="utf-8"))
        src_imgs = normal_root / split
        out_imgs = OUT_DIR / "images" / split
        out_lbls = OUT_DIR / "labels" / split
        out_imgs.mkdir(parents=True, exist_ok=True)
        out_lbls.mkdir(parents=True, exist_ok=True)

        anns_by_img: Dict[int, List[dict]] = {}
        for a in meta.get("annotation", meta.get("annotations", [])):
            if a.get("iscrowd", 0):
                continue
            anns_by_img.setdefault(a["image_id"], []).append(a)

        cls_counts: Counter = Counter()
        md5s = set()
        n_imgs = 0
        n_boxes = 0
        n_dropped = 0
        n_missing = 0

        for im_info in meta["images"]:
            fname = im_info.get("filename", im_info.get("file_name"))
            sp = src_imgs / fname
            if not sp.exists():
                n_missing += 1
                continue
            iw, ih = float(im_info["width"]), float(im_info["height"])
            dp = out_imgs / fname
            if not dp.exists():
                shutil.copy2(sp, dp)
            md5s.add(md5_file(dp))

            lines: List[str] = []
            for a in anns_by_img.get(im_info["id"], []):
                x, y, w, h = map(float, a["bbox"])
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(iw, x + w), min(ih, y + h)
                bw, bh = x2 - x1, y2 - y1
                if bw < 1.0 or bh < 1.0 or a["category_id"] not in cat_id_to_idx:
                    n_dropped += 1
                    continue
                ci = cat_id_to_idx[a["category_id"]]
                xc = (x1 + 0.5 * bw) / iw
                yc = (y1 + 0.5 * bh) / ih
                lines.append(f"{ci} {xc:.6f} {yc:.6f} {bw / iw:.6f} {bh / ih:.6f}")
                cls_counts[class_names[ci]] += 1
                n_boxes += 1

            (out_lbls / Path(fname).with_suffix(".txt")).write_text(
                ("\n".join(lines) + "\n") if lines else "", encoding="utf-8"
            )
            n_imgs += 1

        split_md5s[split] = md5s
        audit["splits"][split] = {
            "images": n_imgs,
            "missing": n_missing,
            "boxes": n_boxes,
            "dropped": n_dropped,
            "class_counts": dict(cls_counts),
        }

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        audit["md5_overlaps"][f"{a}&{b}"] = len(split_md5s[a] & split_md5s[b])

    yaml_lines = [
        f"path: {OUT_DIR.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for i, nm in enumerate(class_names):
        yaml_lines.append(f"  {i}: {nm}")
    (OUT_DIR / "hituav.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    (OUT_DIR / "conversion_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
