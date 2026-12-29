#!/usr/bin/env bash
# Close Round-2 Blind-Audit P0-2 completely before final 0-P0 sign-off & 3-seed / sealed-test runs:
#   [1/4] Complete Native VisDrone P2@1280 FgCal-PTQ (GT from cached .npz + 0-label Saliency) with fixed Migacz KLD
#   [2/4] Rebuild ONLY KLD-based Q/DQ engines across all 8 YOLO PTQ suites from cached .npz histograms
#   [3/4] Re-run affected end-to-end evals (VisDrone repro E2-tile, ablations_v2, degradations, UAVDT E2-tile val_stream)
#   [4/4] Re-run RT-DETR-L explicit Q/DQ including fgcal_mse + fixed KLD
set -euo pipefail
export PYTORCH_ALLOC_CONF=expandable_segments:True

PY="${PYTHON:-python3}"
mkdir -p outputs/phase2/r2_audit_closure outputs/fgcal_trt_coco_v2

echo "================================================================="
echo " [1/4] Native VisDrone P2@1280 FgCal-PTQ (Fixed Migacz KLD)"
echo "================================================================="
rm -f engines/fgcal_trt/p2_visdrone_native_p2_1280_qdq_*.onnx engines/fgcal_trt/p2_visdrone_native_p2_1280_qdq_*.engine engines/fgcal_trt/p2_visdrone_native_p2_1280_mp_qdq_*.onnx engines/fgcal_trt/p2_visdrone_native_p2_1280_mp_qdq_*.engine
"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/phase2/visdrone_native_p2_1280_120ep_s20261224/weights/best.pt \
  --tag p2_visdrone_native_p2_1280 --num-classes 10 --imgsz 1280 \
  --calib-manifest data/calibration/visdrone_calib_500.txt --calib-count 100 \
  --fg-mode gt --methods kld,mse,fgcal_kld,fgcal_mse \
  --mp-exclude "model.0/,model.10/,model.29/" \
  --out-dir outputs/fgcal_trt_coco_v2 --engines-dir engines/fgcal_trt \
  --stats-cache engines/fgcal_trt/p2_visdrone_native_p2_1280_stats_gt.npz \
  2>&1 | tee outputs/fgcal_trt_coco_v2/p2_visdrone_native_p2_1280_gt_r2.log

"$PY" scripts/run_fgcal_trt_benchmark.py \
  --weights runs/phase2/visdrone_native_p2_1280_120ep_s20261224/weights/best.pt \
  --tag p2_visdrone_native_p2_1280 --num-classes 10 --imgsz 1280 \
  --calib-manifest data/calibration/visdrone_calib_500.txt --calib-count 100 \
  --fg-mode saliency --methods fgcal_kld,fgcal_mse --variant-suffix _sal \
  --mp-exclude "model.0/,model.10/,model.29/" \
  --out-dir outputs/fgcal_trt_coco_v2 --engines-dir engines/fgcal_trt \
  --stats-cache engines/fgcal_trt/p2_visdrone_native_p2_1280_stats_sal.npz \
  2>&1 | tee outputs/fgcal_trt_coco_v2/p2_visdrone_native_p2_1280_sal_r2.log

echo "================================================================="
echo " [2/4] Rebuild ALL KLD Variants Across 8 YOLO Suites (Cached .npz)"
echo "================================================================="
"$PY" scripts/rebuild_kld_fixed_engines.py 2>&1 | tee outputs/phase2/r2_audit_closure/rebuild_kld_8suites.log

echo "================================================================="
echo " [3/4] Refresh Affected E2E Benchmarks Using Fixed KLD E1 Engines"
echo "================================================================="
for E1_TAG in qdq_fgcal_kld qdq_fgcal_kld_sal; do
  "$PY" scripts/eval_bitscale_full.py \
    --config configs/visdrone_bitscale.yaml \
    --e1-engine "engines/fgcal_trt/p1_e1_yolo26n_${E1_TAG}.engine" \
    --e1-label "$E1_TAG" --e2-label repro_e2_tile_fp16 \
    --e2-b1-engine engines/phase2/repro_e2_tile/repro_e2_tile_b1_640_fp16.engine \
    --e2-b2-engine engines/phase2/repro_e2_tile/repro_e2_tile_b2_640_fp16.engine \
    --e2-b4-engine engines/phase2/repro_e2_tile/repro_e2_tile_b4_640_fp16.engine \
    --val-images data/visdrone/images/val --val-labels data/visdrone/labels/val \
    --conf-eval 0.01 --bench-conf 0.01 \
    --out-json "outputs/phase2/repro_e2_tile/visdrone_repro_e2tile_e1_${E1_TAG}_fastfuse.json" \
    2>&1 | tee "outputs/phase2/repro_e2_tile/visdrone_repro_e2tile_e1_${E1_TAG}_fastfuse_r2.log"
done

"$PY" scripts/run_visdrone_ablations.py \
  --e2-b9 engines/phase2/repro_e2_tile/repro_e2_tile_b9_640_fp16.engine \
  --out-dir outputs/phase2/ablations_v2 \
  2>&1 | tee outputs/phase2/r2_audit_closure/ablations_v2_r2.log

"$PY" scripts/eval_visdrone_degradations.py --severity 2 \
  2>&1 | tee outputs/phase2/degradations/visdrone_degradations_sev2_r2.log

"$PY" scripts/eval_uavdt_elastick.py \
  --config configs/uavdt_stream.yaml \
  --split val_stream \
  --e1-engine engines/fgcal_trt/uavdt_e1_yolo26n_qdq_fgcal_kld.engine \
  --e2-b1-engine engines/uavdt_tile/uavdt_e2_tile_b1_640_fp16.engine \
  --e2-b2-engine engines/uavdt_tile/uavdt_e2_tile_b2_640_fp16.engine \
  --e2-b4-engine engines/uavdt_tile/uavdt_e2_tile_b4_640_fp16.engine \
  --out-json outputs/uavdt/elastick_val_stream_e2tile_e1_qdq_fgcal_kld.json \
  2>&1 | tee outputs/uavdt/elastick_val_stream_e2tile_e1_qdq_fgcal_kld_r2.log

echo "================================================================="
echo " [4/4] RT-DETR-L Explicit Q/DQ (Fixed KLD + FgCal-MSE)"
echo "================================================================="
"$PY" scripts/run_rtdetr_ptq_check.py 2>&1 | tee outputs/phase2/r2_audit_closure/rtdetr_l_qdq_r2.log

echo "=== ALL ROUND-2 BLIND AUDIT P0 CLOSURE RUNS DONE ==="
