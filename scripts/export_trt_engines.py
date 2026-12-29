#!/usr/bin/env python3
"""Export static-shape ONNX graphs for E1 [1,3,h,h] and E2 [K,3,h,h] and emit trtexec commands."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bitscale_moe.detectors import export_static_onnx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--role", choices=["e1", "e2"], required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--k-buckets", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--nms", action="store_true", help="Default False for NMS-free YOLO26 / RT-DETR.")
    ap.add_argument("--out-cmds", type=Path, default=ROOT / "engines" / "trtexec_build_commands.sh")
    args = ap.parse_args()

    batches = [1] if args.role == "e1" else args.k_buckets
    args.out_cmds.parent.mkdir(parents=True, exist_ok=True)
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", "# Generated static TensorRT build commands for Jetson Orin NX / RTX 4090"]

    for b in batches:
        onnx_path = export_static_onnx(args.weights, imgsz=args.imgsz, batch=b, opset=args.opset, nms=args.nms)
        stem = f"{args.role}_b{b}_{args.imgsz}"
        lines.append(
            f"trtexec --onnx={onnx_path} --saveEngine=./engines/{stem}_fp16.engine --fp16 --memPoolSize=workspace:2048"
        )
        lines.append(
            f"trtexec --onnx={onnx_path} --saveEngine=./engines/{stem}_int8.engine --fp16 --int8 --memPoolSize=workspace:2048"
        )

    with args.out_cmds.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n")
    print(f"Appended TensorRT build commands to {args.out_cmds}")


if __name__ == "__main__":
    main()
