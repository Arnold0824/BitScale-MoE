#!/usr/bin/env bash
# Phase 2 closing queue (runs cleanly after VisDrone E2-tile 20ep reproducible training completes):
#   [1/4] Export repro VisDrone E2-tile TRT engines + verify P0-5 parity & fast array-fusion latency
#   [2/4] Re-run VisDrone single-factor ablations under bit-exact COCOeval v2
#   [3/4] Train UAVDT E2-tile (20ep, train-only sequences, 0 leakage) + TRT export + stride-1 val_stream Elastic-K
#   [4/4] Train Native VisDrone YOLO26n-P2@1280 (120ep, B=8, --adaptive-tal) + TRT FP16 eval (closes P1-1)
set -euo pipefail
export PYTORCH_ALLOC_CONF=expandable_segments:True

PY="${PYTHON:-python3}"
mkdir -p engines/phase2/repro_e2_tile engines/uavdt_tile outputs/phase2/repro_e2_tile outputs/phase2/ablations outputs/uavdt

echo "================================================================="
echo " [1/4] P0-5 Repro E2-tile TRT Export + Fast Fusion Verification"
echo "================================================================="
REPRO_PT="runs/phase2/visdrone_e2_tile_repro_20ep_b16_s20261224/weights/best.pt"
"$PY" - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "src")
from bitscale_moe.trt_runtime import build_trt_engine, export_ultralytics_static_onnx

pt = Path("runs/phase2/visdrone_e2_tile_repro_20ep_b16_s20261224/weights/best.pt")
out_dir = Path("engines/phase2/repro_e2_tile")
out_dir.mkdir(parents=True, exist_ok=True)

for bs, sz in ((1, 640), (2, 640), (4, 640), (9, 640), (1, 1280)):
    ox = out_dir / f"repro_e2_tile_b{bs}_{sz}.onnx"
    eg = out_dir / f"repro_e2_tile_b{bs}_{sz}_fp16.engine"
    if not ox.exists():
        export_ultralytics_static_onnx(pt, ox, imgsz=sz, batch=bs)
    if not eg.exists():
        build_trt_engine(ox, eg, precision="fp16", workspace_gb=4)
    print(f"Ready: {eg} ({eg.stat().st_size/1e6:.2f} MB)")
PY

for E1_TAG in fp16 qdq_fgcal_kld qdq_fgcal_kld_sal qdq_mse; do
  EXTRA=""
  if [ "$E1_TAG" = "fp16" ]; then
    EXTRA="--e2-b9-engine engines/phase2/repro_e2_tile/repro_e2_tile_b9_640_fp16.engine --e2-1280-engine engines/phase2/repro_e2_tile/repro_e2_tile_b1_1280_fp16.engine --e2-1280-label repro_e2_tile_1280 --eval-baselines"
  fi
  "$PY" scripts/eval_bitscale_full.py \
    --config configs/visdrone_bitscale.yaml \
    --e1-engine "engines/fgcal_trt/p1_e1_yolo26n_${E1_TAG}.engine" \
    --e1-label "$E1_TAG" --e2-label repro_e2_tile_fp16 \
    --e2-b1-engine engines/phase2/repro_e2_tile/repro_e2_tile_b1_640_fp16.engine \
    --e2-b2-engine engines/phase2/repro_e2_tile/repro_e2_tile_b2_640_fp16.engine \
    --e2-b4-engine engines/phase2/repro_e2_tile/repro_e2_tile_b4_640_fp16.engine \
    $EXTRA \
    --val-images data/visdrone/images/val --val-labels data/visdrone/labels/val \
    --conf-eval 0.01 --bench-conf 0.01 \
    --out-json "outputs/phase2/repro_e2_tile/visdrone_repro_e2tile_e1_${E1_TAG}_fastfuse.json" \
    2>&1 | tee "outputs/phase2/repro_e2_tile/visdrone_repro_e2tile_e1_${E1_TAG}_fastfuse.log"
done

echo "================================================================="
echo " [2/4] VisDrone Single-Factor Ablations (COCOeval v2 + Repro E2)"
echo "================================================================="
"$PY" scripts/run_visdrone_ablations.py \
  --e2-b9 engines/phase2/repro_e2_tile/repro_e2_tile_b9_640_fp16.engine \
  --out-dir outputs/phase2/ablations_v2 \
  2>&1 | tee outputs/phase2/ablations_v2_run.log

echo "================================================================="
echo " [3/4] UAVDT E2-tile (20ep, Seq-Disjoint) + Stride-1 val_stream"
echo "================================================================="
"$PY" scripts/train_experts.py \
  --config configs/uavdt_stream.yaml \
  --role e2 \
  --model runs/uavdt/uavdt_e2_yolo26n_p2_40ep_s20261224/weights/best.pt \
  --data-yaml data/uavdt_tiles/uavdt_tiles.yaml \
  --epochs 20 --batch 16 --imgsz 640 --cache ram --workers 8 --patience 20 \
  --optimizer AdamW --lr0 0.0005 --lrf 0.05 --cos-lr \
  --mosaic 0.5 --close-mosaic 4 \
  --adaptive-tal --tal-elem-threshold 80000000 \
  --seed 20261224 \
  --project runs/uavdt \
  --name uavdt_e2_tile_20ep_b16_s20261224 \
  2>&1 | tee outputs/uavdt/e2_tile_20ep.log

"$PY" - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "src")
from bitscale_moe.trt_runtime import build_trt_engine, export_ultralytics_static_onnx

pt = Path("runs/uavdt/uavdt_e2_tile_20ep_b16_s20261224/weights/best.pt")
out_dir = Path("engines/uavdt_tile")
out_dir.mkdir(parents=True, exist_ok=True)
for bs in (1, 2, 4):
    ox = out_dir / f"uavdt_e2_tile_b{bs}_640.onnx"
    eg = out_dir / f"uavdt_e2_tile_b{bs}_640_fp16.engine"
    if not ox.exists():
        export_ultralytics_static_onnx(pt, ox, imgsz=640, batch=bs)
    if not eg.exists():
        build_trt_engine(ox, eg, precision="fp16", workspace_gb=4)
    print(f"Ready: {eg} ({eg.stat().st_size/1e6:.2f} MB)")
PY

for E1_TAG in fp16 qdq_fgcal_kld; do
  "$PY" scripts/eval_uavdt_elastick.py \
    --config configs/uavdt_stream.yaml \
    --split val_stream \
    --e1-engine "engines/fgcal_trt/uavdt_e1_yolo26n_${E1_TAG}.engine" \
    --e2-b1-engine engines/uavdt_tile/uavdt_e2_tile_b1_640_fp16.engine \
    --e2-b2-engine engines/uavdt_tile/uavdt_e2_tile_b2_640_fp16.engine \
    --e2-b4-engine engines/uavdt_tile/uavdt_e2_tile_b4_640_fp16.engine \
    --out-json "outputs/uavdt/elastick_val_stream_e2tile_e1_${E1_TAG}.json" \
    2>&1 | tee "outputs/uavdt/elastick_val_stream_e2tile_e1_${E1_TAG}.log"
done

echo "================================================================="
echo " [4/4] Native VisDrone YOLO26n-P2@1280 (120ep Fair Baseline, P1-1)"
echo "================================================================="
"$PY" scripts/train_experts.py \
  --config configs/visdrone_bitscale.yaml \
  --role e2 \
  --model yolo26n-p2.yaml \
  --pretrained yolo26n.pt \
  --data-yaml data/visdrone/visdrone.yaml \
  --epochs 120 --batch 8 --imgsz 1280 --cache false --workers 8 --patience 40 \
  --optimizer auto --close-mosaic 10 \
  --adaptive-tal --tal-elem-threshold 60000000 \
  --seed 20261224 \
  --project runs/phase2 \
  --name visdrone_native_p2_1280_120ep_s20261224 \
  2>&1 | tee outputs/phase2/visdrone_native_p2_1280_120ep.log

"$PY" - <<'PY'
import json, sys
from pathlib import Path
import cv2
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from bitscale_moe.trt_runtime import TrtEngineRunner, build_trt_engine, export_ultralytics_static_onnx
from eval_bitscale_full import _bench_single_gpu, eval_single_gpu_accuracy

pt = Path("runs/phase2/visdrone_native_p2_1280_120ep_s20261224/weights/best.pt")
ox = Path("engines/phase2/visdrone_native_p2_b1_1280.onnx")
eg = Path("engines/phase2/visdrone_native_p2_b1_1280_fp16.engine")
export_ultralytics_static_onnx(pt, ox, imgsz=1280, batch=1)
build_trt_engine(ox, eg, precision="fp16", workspace_gb=4)

val_dir = Path("data/visdrone/images/val"); lbl_dir = Path("data/visdrone/labels/val")
val_paths = sorted(val_dir.glob("*.jpg"))
samples = [cv2.imread(str(p)) for p in val_paths[:60]]
r = TrtEngineRunner(eg)
lat = _bench_single_gpu(r, samples, imgsz=1280, conf_thresh=0.01, max_det=1000)
acc = eval_single_gpu_accuracy(r, val_paths, val_dir, lbl_dir, num_classes=10, imgsz=1280, conf_eval=0.01, max_det=1000)
res = {"engine": str(eg), "engine_mb": round(eg.stat().st_size / 1e6, 2), "metrics": acc, "latency_ms": lat}
out_p = Path("outputs/phase2/baselines/visdrone_native_p2_1280_fp16.json")
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print("Native P2@1280 FP16:", res["metrics"], "p50=", res["latency_ms"]["total"]["p50_ms"])
PY

echo "=== PHASE 2 CLOSING QUEUE DONE ==="
