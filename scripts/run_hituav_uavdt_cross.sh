#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_ALLOC_CONF=expandable_segments:True

PY="${PYTHON:-python3}"
mkdir -p outputs/hituav outputs/uavdt outputs/fgcal_trt engines/fgcal_trt engines/uavdt

echo "================================================================="
echo " [1/6] HIT-UAV Thermal IR: Train E1 (YOLO26n, 60ep, B=32)"
echo "================================================================="
if [ ! -f runs/hituav/hituav_e1_yolo26n_60ep_s20261224/weights/best.pt ]; then
  "$PY" scripts/train_experts.py \
    --config configs/hituav_bitscale.yaml \
    --role e1 \
    --model yolo26n.pt \
    --data-yaml data/hituav/hituav.yaml \
    --epochs 60 --batch 32 --imgsz 640 --cache ram --workers 8 --patience 60 \
    --seed 20261224 \
    --project runs/hituav \
    --name hituav_e1_yolo26n_60ep_s20261224 \
    2>&1 | tee outputs/hituav/e1_60ep.log
fi

echo "================================================================="
echo " [2/6] HIT-UAV Thermal IR: Train E2-P2 (YOLO26n-P2, 60ep, B=32)"
echo "================================================================="
if [ ! -f runs/hituav/hituav_e2_yolo26n_p2_60ep_s20261224/weights/best.pt ]; then
  "$PY" scripts/train_experts.py \
    --config configs/hituav_bitscale.yaml \
    --role e2 \
    --model yolo26n-p2.yaml \
    --pretrained yolo26n.pt \
    --data-yaml data/hituav/hituav.yaml \
    --epochs 60 --batch 32 --imgsz 640 --cache ram --workers 8 --patience 60 \
    --adaptive-tal --tal-elem-threshold 80000000 \
    --seed 20261224 \
    --project runs/hituav \
    --name hituav_e2_yolo26n_p2_60ep_s20261224 \
    2>&1 | tee outputs/hituav/e2_60ep.log
fi

echo "================================================================="
echo " [3/6] HIT-UAV Thermal IR: E1 + E2-P2 TRT10 PTQ (GT + Label-Free Saliency)"
echo "================================================================="
"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/hituav/hituav_e1_yolo26n_60ep_s20261224/weights/best.pt \
  --tag hituav_e1_yolo26n \
  --num-classes 4 \
  --calib-manifest data/calibration/hituav_calib_500.txt \
  --calib-count 200 --fg-importance 0.85 --fg-mode gt \
  --mp-exclude "model.0/,model.10/,model.23/" \
  --val-images data/hituav/images/val \
  --val-labels data/hituav/labels/val \
  --methods "minmax,percentile,kld,mse,fgcal_mse,fgcal_kld" \
  2>&1 | tee outputs/fgcal_trt/hituav_e1.log

"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/hituav/hituav_e1_yolo26n_60ep_s20261224/weights/best.pt \
  --tag hituav_e1_yolo26n \
  --num-classes 4 \
  --calib-manifest data/calibration/hituav_calib_500.txt \
  --calib-count 200 --fg-importance 0.85 --fg-mode saliency \
  --mp-exclude "model.0/,model.10/,model.23/" \
  --val-images data/hituav/images/val \
  --val-labels data/hituav/labels/val \
  --methods "fgcal_mse,fgcal_kld" --variant-suffix "_sal" \
  2>&1 | tee -a outputs/fgcal_trt/hituav_e1.log

"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/hituav/hituav_e2_yolo26n_p2_60ep_s20261224/weights/best.pt \
  --tag hituav_e2_yolo26n_p2 \
  --num-classes 4 \
  --calib-manifest data/calibration/hituav_calib_500.txt \
  --calib-count 200 --fg-importance 0.85 --fg-mode gt \
  --mp-exclude "model.0/,model.10/,model.19/,model.29/" \
  --val-images data/hituav/images/val \
  --val-labels data/hituav/labels/val \
  --methods "minmax,percentile,kld,mse,fgcal_mse,fgcal_kld" \
  2>&1 | tee outputs/fgcal_trt/hituav_e2.log

"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/hituav/hituav_e2_yolo26n_p2_60ep_s20261224/weights/best.pt \
  --tag hituav_e2_yolo26n_p2 \
  --num-classes 4 \
  --calib-manifest data/calibration/hituav_calib_500.txt \
  --calib-count 200 --fg-importance 0.85 --fg-mode saliency \
  --mp-exclude "model.0/,model.10/,model.19/,model.29/" \
  --val-images data/hituav/images/val \
  --val-labels data/hituav/labels/val \
  --methods "fgcal_mse,fgcal_kld" --variant-suffix "_sal" \
  2>&1 | tee -a outputs/fgcal_trt/hituav_e2.log

echo "================================================================="
echo " [4/6] UAVDT Seq-Disjoint: Train E1 & E2-P2 (40ep, B=32)"
echo "================================================================="
if [ ! -f runs/uavdt/uavdt_e1_yolo26n_40ep_s20261224/weights/best.pt ]; then
  "$PY" scripts/train_experts.py \
    --config configs/uavdt_stream.yaml \
    --role e1 \
    --model yolo26n.pt \
    --data-yaml data/uavdt/uavdt.yaml \
    --epochs 40 --batch 32 --imgsz 640 --cache ram --workers 8 --patience 40 \
    --seed 20261224 \
    --project runs/uavdt \
    --name uavdt_e1_yolo26n_40ep_s20261224 \
    2>&1 | tee outputs/uavdt/e1_40ep.log
fi

if [ ! -f runs/uavdt/uavdt_e2_yolo26n_p2_40ep_s20261224/weights/best.pt ]; then
  "$PY" scripts/train_experts.py \
    --config configs/uavdt_stream.yaml \
    --role e2 \
    --model yolo26n-p2.yaml \
    --pretrained yolo26n.pt \
    --data-yaml data/uavdt/uavdt.yaml \
    --epochs 40 --batch 32 --imgsz 640 --cache ram --workers 8 --patience 40 \
    --adaptive-tal --tal-elem-threshold 80000000 \
    --seed 20261224 \
    --project runs/uavdt \
    --name uavdt_e2_yolo26n_p2_40ep_s20261224 \
    2>&1 | tee outputs/uavdt/e2_40ep.log
fi

echo "================================================================="
echo " [5/6] UAVDT Seq-Disjoint: E1 TRT10 PTQ + E2-P2 static b={1,2,4} FP16"
echo "================================================================="
"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/uavdt/uavdt_e1_yolo26n_40ep_s20261224/weights/best.pt \
  --tag uavdt_e1_yolo26n \
  --num-classes 3 \
  --calib-manifest data/calibration/uavdt_calib_500.txt \
  --calib-count 200 --fg-importance 0.85 --fg-mode gt \
  --mp-exclude "model.0/,model.10/,model.23/" \
  --val-images data/uavdt/images/val \
  --val-labels data/uavdt/labels/val \
  --methods "minmax,kld,mse,fgcal_kld" \
  2>&1 | tee outputs/fgcal_trt/uavdt_e1.log

"$PY" - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "src")
from bitscale_moe.trt_runtime import build_trt_engine, export_ultralytics_static_onnx
w = Path("runs/uavdt/uavdt_e2_yolo26n_p2_40ep_s20261224/weights/best.pt")
out = Path("engines/uavdt")
out.mkdir(parents=True, exist_ok=True)
for b in (1, 2, 4):
    ox = out / f"uavdt_e2_b{b}_640.onnx"
    eng = out / f"uavdt_e2_b{b}_640_fp16.engine"
    if not eng.exists():
        if not ox.exists():
            export_ultralytics_static_onnx(w, ox, imgsz=640, batch=b, opset=17, simplify=True, nms=False)
        build_trt_engine(ox, eng, precision="fp16")
        print(f"Built {eng} ({eng.stat().st_size/1e6:.2f}M)")
PY

echo "================================================================="
echo " [6/6] UAVDT Test-Time Elastic-K Streaming Eval on dev_val (6 seqs)"
echo "================================================================="
"$PY" scripts/eval_uavdt_elastick.py \
  --config configs/uavdt_stream.yaml \
  --split val \
  --e1-engine engines/fgcal_trt/uavdt_e1_yolo26n_fp16.engine \
  --e2-b1-engine engines/uavdt/uavdt_e2_b1_640_fp16.engine \
  --e2-b2-engine engines/uavdt/uavdt_e2_b2_640_fp16.engine \
  --e2-b4-engine engines/uavdt/uavdt_e2_b4_640_fp16.engine \
  --out-json outputs/uavdt/elastick_val_e1_fp16.json \
  2>&1 | tee outputs/uavdt/elastick_val_e1_fp16.log

"$PY" scripts/eval_uavdt_elastick.py \
  --config configs/uavdt_stream.yaml \
  --split val \
  --e1-engine engines/fgcal_trt/uavdt_e1_yolo26n_qdq_fgcal_kld.engine \
  --e2-b1-engine engines/uavdt/uavdt_e2_b1_640_fp16.engine \
  --e2-b2-engine engines/uavdt/uavdt_e2_b2_640_fp16.engine \
  --e2-b4-engine engines/uavdt/uavdt_e2_b4_640_fp16.engine \
  --out-json outputs/uavdt/elastick_val_e1_qdq_fgcal_kld.json \
  2>&1 | tee outputs/uavdt/elastick_val_e1_qdq_fgcal_kld.log

echo "=== HIT-UAV + UAVDT CROSS-DATASET PIPELINE DONE ==="
