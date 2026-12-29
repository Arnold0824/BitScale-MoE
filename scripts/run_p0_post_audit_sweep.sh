#!/usr/bin/env bash
# Resolve all remaining GPU-side P0 blind-audit items in ~25-30 min (zero training):
#   1. Re-evaluate all existing TRT engines across all 4 datasets under bit-exact COCOeval metrics.py (P0-1)
#   2. Diagnose HIT-UAV E2-P2 PyTorch vs TRT FP16 gap via ONNX FP32 vs TRT FP16 (P0-6c)
#   3. Re-run VisDrone silent E2E benchmark with P0-2 matched conf/decode_map/GPU-preproc + bit-exact scale bins
#   4. Re-run UAVDT Elastic-K on stride-1 val_stream with warmup+sync (P0-4)
#   5. Complete RT-DETR-L explicit Q/DQ + FgCal comparison (P0-6b)
set -euo pipefail
export PYTORCH_ALLOC_CONF=expandable_segments:True

PY="${PYTHON:-python3}"
mkdir -p outputs/phase2/post_audit outputs/uavdt

echo "================================================================="
echo " [1/5] P0-1: Bit-Exact COCOeval Re-Eval Across All 4 Datasets"
echo "================================================================="
"$PY" scripts/reeval_all_coco_metrics.py 2>&1 | tee outputs/phase2/post_audit/reeval_coco_v2.log

echo "================================================================="
echo " [2/5] P0-6c: Diagnose HIT-UAV E2-P2 PyTorch vs ONNX-FP32 vs TRT-FP16"
echo "================================================================="
"$PY" - <<'PY' 2>&1 | tee outputs/phase2/post_audit/hituav_e2_fp16_diag.log
import sys
from pathlib import Path
import cv2, numpy as np, onnxruntime as ort
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from bitscale_moe.metrics import evaluate_detection_metrics
from bitscale_moe.trt_runtime import TrtEngineRunner, decode_onnx_outputs_single, letterbox_bgr
from phase0_probe import _dets_to_arr, _load_yolo_gt

ox = Path("engines/fgcal_trt/hituav_e2_yolo26n_p2_b1_640.onnx")
eng = Path("engines/fgcal_trt/hituav_e2_yolo26n_p2_fp16.engine")
val_dir = Path("data/hituav/images/val"); lbl_dir = Path("data/hituav/labels/val")
val_paths = sorted(p for p in val_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

sess = ort.InferenceSession(str(ox), providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name
runner = TrtEngineRunner(eng)

gts, p_fp32, p_fp16 = {}, {}, {}
max_abs_diff = 0.0
for idx, ip in enumerate(val_paths):
    im = cv2.imread(str(ip))
    ih, iw = im.shape[:2]
    gts[idx] = _load_yolo_gt(lbl_dir / ip.relative_to(val_dir).with_suffix(".txt"), iw, ih)
    canvas, sc, px, py = letterbox_bgr(im, out_hw=(640, 640))
    x = (cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0))[None]
    o32 = sess.run(None, {in_name: x})[0]
    o16 = runner.infer_numpy(x)[0]
    max_abs_diff = max(max_abs_diff, float(np.max(np.abs(o32 - o16))))
    p_fp32[idx] = _dets_to_arr(decode_onnx_outputs_single(o32[0], (640, 640), sc, px, py, (ih, iw), conf_thresh=0.001, max_det=1000))
    p_fp16[idx] = _dets_to_arr(decode_onnx_outputs_single(o16[0], (640, 640), sc, px, py, (ih, iw), conf_thresh=0.001, max_det=1000))

m32 = evaluate_detection_metrics(p_fp32, gts, 4)
m16 = evaluate_detection_metrics(p_fp16, gts, 4)
print(f"max_abs_diff(ONNX_FP32 vs TRT_FP16) = {max_abs_diff:.5f}")
print("ONNX_FP32 (COCOeval v2):", {k: round(v, 5) for k, v in m32.items()})
print("TRT_FP16  (COCOeval v2):", {k: round(v, 5) for k, v in m16.items()})
PY

echo "================================================================="
echo " [3/5] P0-2: VisDrone Matched-Conf Silent Bench + Bit-Exact COCOeval"
echo "================================================================="
"$PY" scripts/eval_bitscale_full.py \
  --config configs/visdrone_bitscale.yaml \
  --e1-engine engines/fgcal_trt/p1_e1_yolo26n_fp16.engine \
  --e1-label fp16 --e2-label e2_tile_fp16 --e2-1280-label e2_tile_1280 \
  --e2-b1-engine engines/phase1/p1_e2_tile_b1_640_fp16.engine \
  --e2-b2-engine engines/phase1/p1_e2_tile_b2_640_fp16.engine \
  --e2-b4-engine engines/phase1/p1_e2_tile_b4_640_fp16.engine \
  --e2-b9-engine engines/phase1/p1_e2_tile_b9_640_fp16.engine \
  --e2-1280-engine engines/phase1/p1_e2_tile_b1_1280_fp16.engine \
  --val-images data/visdrone/images/val --val-labels data/visdrone/labels/val \
  --conf-eval 0.01 --bench-conf 0.01 --eval-baselines \
  --out-json outputs/phase2/post_audit/visdrone_e2tile_e1_fp16_v2.json \
  2>&1 | tee outputs/phase2/post_audit/visdrone_e2tile_e1_fp16_v2.log

for E1_TAG in trt_implicit_entropy qdq_mse qdq_fgcal_kld qdq_fgcal_kld_sal mp_qdq_mse mp_qdq_fgcal_kld; do
  "$PY" scripts/eval_bitscale_full.py \
    --config configs/visdrone_bitscale.yaml \
    --e1-engine "engines/fgcal_trt/p1_e1_yolo26n_${E1_TAG}.engine" \
    --e1-label "$E1_TAG" --e2-label e2_tile_fp16 \
    --e2-b1-engine engines/phase1/p1_e2_tile_b1_640_fp16.engine \
    --e2-b2-engine engines/phase1/p1_e2_tile_b2_640_fp16.engine \
    --e2-b4-engine engines/phase1/p1_e2_tile_b4_640_fp16.engine \
    --val-images data/visdrone/images/val --val-labels data/visdrone/labels/val \
    --conf-eval 0.01 --bench-conf 0.01 \
    --out-json "outputs/phase2/post_audit/visdrone_e2tile_e1_${E1_TAG}_v2.json" \
    2>&1 | tee "outputs/phase2/post_audit/visdrone_e2tile_e1_${E1_TAG}_v2.log"
done

echo "================================================================="
echo " [4/5] P0-4: UAVDT Elastic-K on Stride-1 val_stream (Warmup + Sync)"
echo "================================================================="
"$PY" scripts/eval_uavdt_elastick.py \
  --config configs/uavdt_stream.yaml \
  --split val_stream \
  --e1-engine engines/fgcal_trt/uavdt_e1_yolo26n_qdq_fgcal_kld.engine \
  --e2-b1-engine engines/uavdt/uavdt_e2_b1_640_fp16.engine \
  --e2-b2-engine engines/uavdt/uavdt_e2_b2_640_fp16.engine \
  --e2-b4-engine engines/uavdt/uavdt_e2_b4_640_fp16.engine \
  --out-json outputs/uavdt/elastick_val_stream_e1_qdq_fgcal_kld_v2.json \
  2>&1 | tee outputs/uavdt/elastick_val_stream_v2.log

echo "================================================================="
echo " [5/5] P0-6b: Complete RT-DETR-L Explicit Q/DQ + FgCal Comparison"
echo "================================================================="
"$PY" scripts/run_rtdetr_ptq_check.py 2>&1 | tee outputs/phase2/post_audit/rtdetr_l_qdq_v2.log

echo "=== ALL POST-AUDIT P0 SWEEP ITEMS DONE ==="
