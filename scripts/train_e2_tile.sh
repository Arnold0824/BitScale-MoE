#!/usr/bin/env bash
# Single-stage, 100% reproducible VisDrone E2-tile fine-tuning script (P0-5 fix).
# Usage: bash scripts/train_e2_tile.sh <SEED> <BASE_E2_PT> [RUN_NAME]
set -euo pipefail
export PYTORCH_ALLOC_CONF=expandable_segments:True

SEED="${1:-20261224}"
BASE_PT="${2:-runs/phase1/visdrone_p1_e2_yolo26n_p2_120ep_s20261224/weights/best.pt}"
RUN_NAME="${3:-visdrone_e2_tile_repro_20ep_b16_s${SEED}}"
PY="${PYTHON:-python3}"

mkdir -p outputs/phase2/repro_e2_tile

"$PY" scripts/train_experts.py \
  --config configs/visdrone_bitscale.yaml \
  --role e2 \
  --model "$BASE_PT" \
  --data-yaml data/visdrone_tiles/visdrone_tiles.yaml \
  --epochs 20 --batch 16 --imgsz 640 --cache ram --workers 8 --patience 20 \
  --optimizer AdamW --lr0 0.0005 --lrf 0.05 --cos-lr \
  --mosaic 0.5 --close-mosaic 4 \
  --adaptive-tal --tal-elem-threshold 80000000 \
  --seed "$SEED" \
  --project runs/phase2 \
  --name "$RUN_NAME" \
  2>&1 | tee "outputs/phase2/repro_e2_tile/${RUN_NAME}.log"
