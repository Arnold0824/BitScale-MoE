#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python3}"
LOG_DIR="$ROOT/outputs/phase0"
mkdir -p "$LOG_DIR"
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

set_status "waiting_download" "Checking VisDrone2019-DET archives..."
for f in VisDrone2019-DET-val.zip VisDrone2019-DET-test-dev.zip VisDrone2019-DET-train.zip; do
  if [ ! -f "data/visdrone_raw/$f" ] || [ -f "data/visdrone_raw/${f}.aria2" ]; then
    set_status "error" "Missing or incomplete archive: data/visdrone_raw/$f"
    exit 1
  fi
  unzip -tq "data/visdrone_raw/$f" > /dev/null
done

set_status "converting" "Converting VisDrone2019-DET to YOLO format + leakage audit..."
"$PY" scripts/convert_visdrone.py --raw-dir ./data/visdrone_raw --out-dir ./data/visdrone --cleanup-extracted
"$PY" scripts/prepare_splits.py --data-root ./data --calib-samples 500 --seed 20261224

# Assert zero MD5 overlap between splits before any GPU training!
"$PY" -c "
import json
r = json.load(open('data/calibration/split_audit_report.json'))
ov = r['datasets']['visdrone']['md5_overlaps']
print('VisDrone MD5 overlaps:', ov)
assert ov['train_val'] == 0 and ov['train_test'] == 0 and ov['val_test'] == 0, f'Leakage detected: {ov}'
"

RUNS_ROOT="$ROOT/runs/phase0"
mkdir -p "$RUNS_ROOT"

set_status "train_e1" "Training Phase 0 E1 (yolo26n.pt, 30 epochs, batch=64, cache=ram)..."
"$PY" scripts/train_experts.py \
  --config configs/phase0_probe.yaml \
  --role e1 \
  --epochs 30 --batch 64 --imgsz 640 --cache ram --workers 8 --seed 20261224 \
  --project "$RUNS_ROOT" --name visdrone_p0_e1_yolo26n_s20261224

set_status "train_e2" "Training Phase 0 E2 (yolo26n-p2.yaml <- yolo26n.pt, 30 epochs, batch=48, cache=ram)..."
"$PY" scripts/train_experts.py \
  --config configs/phase0_probe.yaml \
  --role e2 \
  --epochs 30 --batch 48 --imgsz 640 --cache ram --workers 8 --seed 20261224 \
  --project "$RUNS_ROOT" --name visdrone_p0_e2_yolo26n_p2_s20261224

RTDETR_PT="${RTDETR_PT:-weights/rtdetr-l.pt}"
if [ ! -f "$RTDETR_PT" ]; then
  RTDETR_PT="rtdetr-l.pt"
fi
set_status "train_rtdetr" "Training Phase 0 second-family baseline (rtdetr-l.pt, 30 epochs, batch=16, cache=ram)..."
"$PY" scripts/train_experts.py \
  --config configs/phase0_probe.yaml \
  --role baseline --model "$RTDETR_PT" \
  --epochs 30 --batch 16 --imgsz 640 --cache ram --workers 8 --seed 20261224 \
  --project "$RUNS_ROOT" --name visdrone_p0_rtdetr_l_s20261224

E1_BEST="$RUNS_ROOT/visdrone_p0_e1_yolo26n_s20261224/weights/best.pt"
E2_BEST="$RUNS_ROOT/visdrone_p0_e2_yolo26n_p2_s20261224/weights/best.pt"
RT_BEST="$RUNS_ROOT/visdrone_p0_rtdetr_l_s20261224/weights/best.pt"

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
