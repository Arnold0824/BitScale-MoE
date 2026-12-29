#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_ALLOC_CONF=expandable_segments:True

PY="${PYTHON:-python3}"
mkdir -p outputs/fgcal_trt outputs/phase2/silent_bench

echo "================================================================="
echo " [1/3] VisDrone E1: Label-Free Saliency FgCal (_sal)"
echo "================================================================="
"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/phase1/visdrone_p1_e1_yolo26n_120ep_s20261224/weights/best.pt \
  --tag p1_e1_yolo26n \
  --num-classes 10 \
  --calib-manifest data/calibration/visdrone_calib_500.txt \
  --calib-count 200 --fg-importance 0.85 --fg-mode saliency \
  --mp-exclude "model.0/,model.10/,model.23/" \
  --val-images data/visdrone/images/val \
  --val-labels data/visdrone/labels/val \
  --methods "fgcal_mse,fgcal_kld" --variant-suffix "_sal" \
  2>&1 | tee outputs/fgcal_trt/p1_e1_saliency.log

echo "================================================================="
echo " [2/3] VisDrone E2-P2: Label-Free Saliency FgCal (_sal)"
echo "================================================================="
"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/phase1/visdrone_p1_e2_yolo26n_p2_120ep_s20261224/weights/best.pt \
  --tag p1_e2_yolo26n_p2 \
  --num-classes 10 \
  --calib-manifest data/calibration/visdrone_calib_500.txt \
  --calib-count 200 --fg-importance 0.85 --fg-mode saliency \
  --mp-exclude "model.0/,model.10/,model.19/,model.29/" \
  --val-images data/visdrone/images/val \
  --val-labels data/visdrone/labels/val \
  --methods "fgcal_mse,fgcal_kld" --variant-suffix "_sal" \
  2>&1 | tee outputs/fgcal_trt/p1_e2_saliency.log

echo "================================================================="
echo " [3/3] VisDrone Silent Single-Process E2E Benchmark (K=1,2,4 + Baselines)"
echo "================================================================="
# First run includes E2-tile@1280 and SAHI 3x3 (b=9) baselines
"$PY" scripts/eval_bitscale_full.py \
  --config configs/visdrone_bitscale.yaml \
  --e1-engine engines/fgcal_trt/p1_e1_yolo26n_fp16.engine \
  --e1-label fp16 \
  --e2-label e2_tile_fp16 \
  --e2-b1-engine engines/phase1/p1_e2_tile_b1_640_fp16.engine \
  --e2-b2-engine engines/phase1/p1_e2_tile_b2_640_fp16.engine \
  --e2-b4-engine engines/phase1/p1_e2_tile_b4_640_fp16.engine \
  --e2-b9-engine engines/phase1/p1_e2_tile_b9_640_fp16.engine \
  --e2-1280-engine engines/phase1/p1_e2_tile_b1_1280_fp16.engine \
  --val-images data/visdrone/images/val \
  --val-labels data/visdrone/labels/val \
  --conf-eval 0.01 \
  --eval-baselines \
  --out-json outputs/phase2/silent_bench/visdrone_e2tile_e1_fp16.json \
  2>&1 | tee outputs/phase2/silent_bench/visdrone_e2tile_e1_fp16.log

for E1_TAG in trt_implicit_entropy qdq_mse qdq_fgcal_kld qdq_fgcal_kld_sal mp_qdq_mse mp_qdq_fgcal_kld; do
  "$PY" scripts/eval_bitscale_full.py \
    --config configs/visdrone_bitscale.yaml \
    --e1-engine "engines/fgcal_trt/p1_e1_yolo26n_${E1_TAG}.engine" \
    --e1-label "$E1_TAG" \
    --e2-label e2_tile_fp16 \
    --e2-b1-engine engines/phase1/p1_e2_tile_b1_640_fp16.engine \
    --e2-b2-engine engines/phase1/p1_e2_tile_b2_640_fp16.engine \
    --e2-b4-engine engines/phase1/p1_e2_tile_b4_640_fp16.engine \
    --val-images data/visdrone/images/val \
    --val-labels data/visdrone/labels/val \
    --conf-eval 0.01 \
    --out-json "outputs/phase2/silent_bench/visdrone_e2tile_e1_${E1_TAG}.json" \
    2>&1 | tee "outputs/phase2/silent_bench/visdrone_e2tile_e1_${E1_TAG}.log"
done

echo "=== VISDRONE PHASE 2 POLISH + SILENT BENCH DONE ==="
