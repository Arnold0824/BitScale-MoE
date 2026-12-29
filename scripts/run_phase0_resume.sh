#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python3}"
LOG_DIR="$ROOT/outputs/phase0"
RUNS_ROOT="$ROOT/runs/phase0"
mkdir -p "$LOG_DIR" "$RUNS_ROOT"
STATUS_JSON="$LOG_DIR/autonomous_status.json"

set_status() {
  local stage="$1"
  local msg="$2"
  "$PY" -c "
import json, os, time
p = '$STATUS_JSON'
d = {'stage': '$stage', 'message': '$msg', 'updated_at': time.strftime('%Y-%m-%d %H:%M:%S')}
tmp = p + '.tmp'
open(tmp, 'w', encoding='utf-8').write(json.dumps(d, indent=2, ensure_ascii=False))
os.replace(tmp, p)
"
  echo "[$(date '+%F %T')] [$stage] $msg"
}

E1_BEST="$RUNS_ROOT/visdrone_p0_e1_yolo26n_s20261224/weights/best.pt"
E2_BEST="$RUNS_ROOT/visdrone_p0_e2_yolo26n_p2_s20261224/weights/best.pt"
RT_BEST="$RUNS_ROOT/visdrone_p0_rtdetr_l_s20261224/weights/best.pt"

if [ ! -f "$E1_BEST" ]; then
  set_status "error" "Missing completed E1 checkpoint: $E1_BEST"
  exit 1
fi
echo "[resume] Reusing completed E1: $E1_BEST"

# E2 (YOLO26n-P2) spilled into WSL2 shared memory (38.7G!) at batch=48.
# batch=16 keeps peak VRAM safely <16G with zero PCIe paging (~10x faster wall-clock!).
if [ ! -f "$RUNS_ROOT/visdrone_p0_e2_yolo26n_p2_s20261224/run_manifest.json" ]; then
  set_status "train_e2" "Training Phase 0 E2 (yolo26n-p2.yaml <- yolo26n.pt, 30 epochs, batch=16, cache=ram)..."
  rm -rf "$RUNS_ROOT/visdrone_p0_e2_yolo26n_p2_s20261224"
  "$PY" scripts/train_experts.py \
    --config configs/phase0_probe.yaml \
    --role e2 \
    --epochs 30 --batch 16 --imgsz 640 --cache ram --workers 8 --seed 20261224 \
    --project "$RUNS_ROOT" --name visdrone_p0_e2_yolo26n_p2_s20261224
else
  echo "[resume] Reusing completed E2: $E2_BEST"
fi

RTDETR_PT="${RTDETR_PT:-weights/rtdetr-l.pt}"
if [ ! -f "$RTDETR_PT" ]; then
  RTDETR_PT="rtdetr-l.pt"
fi
if [ ! -f "$RUNS_ROOT/visdrone_p0_rtdetr_l_s20261224/run_manifest.json" ]; then
  set_status "train_rtdetr" "Training Phase 0 second-family baseline (rtdetr-l.pt, 30 epochs, batch=12, cache=ram)..."
  "$PY" scripts/train_experts.py \
    --config configs/phase0_probe.yaml \
    --role baseline --model "$RTDETR_PT" \
    --epochs 30 --batch 12 --imgsz 640 --cache ram --workers 8 --seed 20261224 \
    --project "$RUNS_ROOT" --name visdrone_p0_rtdetr_l_s20261224
else
  echo "[resume] Reusing completed RT-DETR-L: $RT_BEST"
fi

set_status "probe_h1_h2" "Running real TensorRT 10.x H1 INT8 drop + H2 latency breakdown on dev_val..."
"$PY" scripts/phase0_probe.py \
  --config configs/phase0_probe.yaml \
  --all \
  --e1-weights "$E1_BEST" \
  --e2-weights "$E2_BEST" \
  --rtdetr-weights "$RT_BEST" \
  --calib-manifest ./data/calibration/visdrone_calib_500.txt \
  --val-images ./data/visdrone/images/val \
  --val-labels ./data/visdrone/labels/val

set_status "done" "Phase 0 completed successfully! Inspect outputs/phase0/probe_summary.json"
