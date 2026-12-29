#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python3}"
LOG_DIR="$ROOT/outputs/phase1"
RUNS_ROOT="$ROOT/runs/phase1"
mkdir -p "$LOG_DIR" "$RUNS_ROOT"
STATUS_JSON="$LOG_DIR/status.json"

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

# Phase 1: Single-seed (20261224) full VisDrone2019-DET breakthrough training (strictly dev_val selection).
# Zero ablations and zero multi-seed until we definitively beat fair baselines + FgCal-PTQ beats Entropy/MinMax!
E1_DIR="$RUNS_ROOT/visdrone_p1_e1_yolo26n_120ep_s20261224"
E2_DIR="$RUNS_ROOT/visdrone_p1_e2_yolo26n_p2_120ep_s20261224"

if [ ! -f "$E1_DIR/run_manifest.json" ]; then
  set_status "train_e1_120ep" "Phase 1 E1 (yolo26n.pt, 120 ep, B=64, cache=ram, seed=20261224)..."
  "$PY" scripts/train_experts.py \
    --config configs/visdrone_bitscale.yaml \
    --role e1 \
    --epochs 120 --batch 64 --imgsz 640 --cache ram --workers 8 --patience 40 --seed 20261224 \
    --project "$RUNS_ROOT" --name visdrone_p1_e1_yolo26n_120ep_s20261224
else
  echo "[phase1] Reusing completed E1: $E1_DIR"
fi

if [ ! -f "$E2_DIR/run_manifest.json" ]; then
  set_status "train_e2_120ep" "Phase 1 E2 (yolo26n-p2.yaml <- yolo26n.pt, 120 ep, B=16, cache=ram, seed=20261224)..."
  "$PY" scripts/train_experts.py \
    --config configs/visdrone_bitscale.yaml \
    --role e2 \
    --epochs 120 --batch 16 --imgsz 640 --cache ram --workers 8 --patience 40 --seed 20261224 \
    --project "$RUNS_ROOT" --name visdrone_p1_e2_yolo26n_p2_120ep_s20261224
else
  echo "[phase1] Reusing completed E2: $E2_DIR"
fi

set_status "phase1_done" "Phase 1 VisDrone E1+E2 (120 ep, seed 20261224) finished!"
