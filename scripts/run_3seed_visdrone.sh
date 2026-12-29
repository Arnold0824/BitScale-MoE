#!/usr/bin/env bash
# Phase 3: Full 3-Seed Statistical Significance Pipeline on VisDrone2019-DET dev_val (STRICTLY NO test PEEKING).
# Seeds: 20261224 (reuses verified Phase 1/2 weights & engines), 20261225, 20261226.
# Saves per-image .npz prediction caches across ALL 3 seeds for every compared method,
# then computes across-seed mean+/-std AND true dataset-level paired COCO bootstrap 95% CI + Holm-Bonferroni.
#
# Run ONLY AFTER Independent Blind Audit Round-2 issues PASS (0 P0)!
set -euo pipefail
export PYTORCH_ALLOC_CONF=expandable_segments:True

PY="${PYTHON:-python3}"
CACHE_DIR="outputs/phase3_3seed/pred_caches"
OUT_DIR="outputs/phase3_3seed"
ENG_ROOT="engines/phase3_3seed"
mkdir -p "$CACHE_DIR" "$OUT_DIR" "$ENG_ROOT"

export_seed_caches() {
  local SD="$1"
  local E1_PREFIX="$2"
  local E2_B4="$3"
  local E2_B9="$4"

  echo "--- Exporting 12 prediction .npz caches for seed=${SD} ---"
  # 6 E1@640 PTQ variants (Contribution 1: FgCal-PTQ)
  local -a E1_MAP=(
    "e1_fp16:fp16"
    "e1_trt_entropy:trt_implicit_entropy"
    "e1_qdq_kld:qdq_kld"
    "e1_qdq_mse:qdq_mse"
    "e1_qdq_fgcal_kld:qdq_fgcal_kld"
    "e1_qdq_fgcal_kld_sal:qdq_fgcal_kld_sal"
  )
  for pair in "${E1_MAP[@]}"; do
    local name="${pair%%:*}"
    local suffix="${pair##*:}"
    local npz="${CACHE_DIR}/${name}_s${SD}.npz"
    if [ ! -f "$npz" ]; then
      "$PY" scripts/export_preds_npz.py \
        --mode single --config configs/visdrone_bitscale.yaml \
        --images-dir data/visdrone/images/val --labels-dir data/visdrone/labels/val \
        --e1-engine "${E1_PREFIX}_${suffix}.engine" --imgsz 640 --conf-eval 0.01 \
        --out-npz "$npz" --out-metrics-json "${CACHE_DIR}/${name}_s${SD}.json"
    fi
  done

  # SAHI 3x3 baseline
  if [ ! -f "${CACHE_DIR}/sahi_3x3_s${SD}.npz" ]; then
    "$PY" scripts/export_preds_npz.py \
      --mode sahi --config configs/visdrone_bitscale.yaml \
      --images-dir data/visdrone/images/val --labels-dir data/visdrone/labels/val \
      --e2-engine "$E2_B9" --conf-eval 0.01 \
      --out-npz "${CACHE_DIR}/sahi_3x3_s${SD}.npz" --out-metrics-json "${CACHE_DIR}/sahi_3x3_s${SD}.json"
  fi

  # 5 BitScale-MoE K=4 variants (Contribution 2: BitScale-MoE x FgCal-PTQ)
  local -a BS_MAP=(
    "bitscale_k4_fp16:fp16"
    "bitscale_k4_qdq_kld:qdq_kld"
    "bitscale_k4_qdq_mse:qdq_mse"
    "bitscale_k4_fgcal_kld:qdq_fgcal_kld"
    "bitscale_k4_fgcal_kld_sal:qdq_fgcal_kld_sal"
  )
  for pair in "${BS_MAP[@]}"; do
    local name="${pair%%:*}"
    local suffix="${pair##*:}"
    local npz="${CACHE_DIR}/${name}_s${SD}.npz"
    if [ ! -f "$npz" ]; then
      "$PY" scripts/export_preds_npz.py \
        --mode bitscale --config configs/visdrone_bitscale.yaml \
        --images-dir data/visdrone/images/val --labels-dir data/visdrone/labels/val \
        --e1-engine "${E1_PREFIX}_${suffix}.engine" --e2-engine "$E2_B4" \
        --k-budget 4 --conf-eval 0.01 \
        --out-npz "$npz" --out-metrics-json "${CACHE_DIR}/${name}_s${SD}.json"
    fi
  done
}

echo "================================================================="
echo " [1/4] Seed 20261224: Export .npz caches from verified engines"
echo "================================================================="
export_seed_caches 20261224 \
  "engines/fgcal_trt/p1_e1_yolo26n" \
  "engines/phase2/repro_e2_tile/repro_e2_tile_b4_640_fp16.engine" \
  "engines/phase2/repro_e2_tile/repro_e2_tile_b9_640_fp16.engine"

for SD in 20261225 20261226; do
  echo "================================================================="
  echo " Seed ${SD}: Train E1 -> E2-P2 -> E2-tile -> PTQ -> Export .npz"
  echo "================================================================="
  E1_DIR="runs/phase3_3seed/visdrone_e1_yolo26n_120ep_s${SD}"
  E2_P2_DIR="runs/phase3_3seed/visdrone_e2_yolo26n_p2_120ep_s${SD}"
  E2_TILE_DIR="runs/phase2/visdrone_e2_tile_repro_20ep_b16_s${SD}"

  if [ ! -f "${E1_DIR}/weights/best.pt" ] || [ ! -f "${E1_DIR}/run_manifest.json" ]; then
    "$PY" scripts/train_experts.py \
      --config configs/visdrone_bitscale.yaml --role e1 \
      --epochs 120 --batch 64 --imgsz 640 --cache ram --workers 8 --patience 40 \
      --adaptive-tal --tal-elem-threshold 80000000 \
      --seed "$SD" --project runs/phase3_3seed --name "visdrone_e1_yolo26n_120ep_s${SD}" \
      2>&1 | tee "${OUT_DIR}/train_e1_s${SD}.log"
  fi

  if [ ! -f "${E2_P2_DIR}/weights/best.pt" ] || [ ! -f "${E2_P2_DIR}/run_manifest.json" ]; then
    "$PY" scripts/train_experts.py \
      --config configs/visdrone_bitscale.yaml --role e2 \
      --epochs 120 --batch 16 --imgsz 640 --cache ram --workers 8 --patience 40 \
      --adaptive-tal --tal-elem-threshold 80000000 \
      --seed "$SD" --project runs/phase3_3seed --name "visdrone_e2_yolo26n_p2_120ep_s${SD}" \
      2>&1 | tee "${OUT_DIR}/train_e2_p2_s${SD}.log"
  fi

  if [ ! -f "${E2_TILE_DIR}/weights/best.pt" ] || [ ! -f "${E2_TILE_DIR}/run_manifest.json" ]; then
    bash scripts/train_e2_tile.sh "$SD" "${E2_P2_DIR}/weights/best.pt" "visdrone_e2_tile_repro_20ep_b16_s${SD}"
  fi

  # E1 FgCal-PTQ (GT + 0-label saliency) with exact same calib split (200 train imgs)
  E1_TAG="visdrone_e1_s${SD}"
  if [ ! -f "${ENG_ROOT}/${E1_TAG}_qdq_fgcal_kld.engine" ]; then
    "$PY" scripts/run_fgcal_trt_benchmark.py \
      --weights "${E1_DIR}/weights/best.pt" \
      --tag "$E1_TAG" --num-classes 10 --imgsz 640 \
      --calib-manifest data/calibration/visdrone_calib_500.txt --calib-count 200 \
      --fg-mode gt --methods kld,mse,fgcal_kld --skip-mp \
      --out-dir "${OUT_DIR}/ptq" --engines-dir "$ENG_ROOT" \
      --stats-cache "${ENG_ROOT}/${E1_TAG}_stats_gt.npz" \
      2>&1 | tee "${OUT_DIR}/ptq_e1_gt_s${SD}.log"
  fi
  if [ ! -f "${ENG_ROOT}/${E1_TAG}_qdq_fgcal_kld_sal.engine" ]; then
    "$PY" scripts/run_fgcal_trt_benchmark.py \
      --weights "${E1_DIR}/weights/best.pt" \
      --tag "$E1_TAG" --num-classes 10 --imgsz 640 \
      --calib-manifest data/calibration/visdrone_calib_500.txt --calib-count 200 \
      --fg-mode saliency --methods fgcal_kld --variant-suffix _sal --skip-mp \
      --out-dir "${OUT_DIR}/ptq" --engines-dir "$ENG_ROOT" \
      --stats-cache "${ENG_ROOT}/${E1_TAG}_stats_sal.npz" \
      2>&1 | tee "${OUT_DIR}/ptq_e1_sal_s${SD}.log"
  fi

  # E2-tile FP16 TRT engines (B=4 for BitScale K=4, B=9 for SAHI 3x3)
  "$PY" - "$SD" "$E2_TILE_DIR" "$ENG_ROOT" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "src")
from bitscale_moe.trt_runtime import build_trt_engine, export_ultralytics_static_onnx

sd, tile_dir, eng_root = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
pt = tile_dir / "weights" / "best.pt"
for bs in (4, 9):
    ox = eng_root / f"visdrone_e2_tile_s{sd}_b{bs}_640.onnx"
    eg = eng_root / f"visdrone_e2_tile_s{sd}_b{bs}_640_fp16.engine"
    if not ox.exists():
        export_ultralytics_static_onnx(pt, ox, imgsz=640, batch=bs)
    if not eg.exists():
        build_trt_engine(ox, eg, precision="fp16", workspace_gb=4)
    print(f"Ready: {eg}")
PY

  export_seed_caches "$SD" \
    "${ENG_ROOT}/${E1_TAG}" \
    "${ENG_ROOT}/visdrone_e2_tile_s${SD}_b4_640_fp16.engine" \
    "${ENG_ROOT}/visdrone_e2_tile_s${SD}_b9_640_fp16.engine"
done

echo "================================================================="
echo " [4/4] True Dataset-Level Paired COCO Bootstrap (3 Seeds, B=2000)"
echo "================================================================="
"$PY" scripts/eval_3seed_bootstrap.py \
  --cache-dir "$CACHE_DIR" \
  --primary e1_qdq_fgcal_kld \
  --baselines e1_trt_entropy,e1_qdq_kld,e1_qdq_mse,e1_fp16 \
  --seeds 20261224,20261225,20261226 --num-classes 10 --n-boot 2000 \
  --out-json "${OUT_DIR}/bootstrap_fgcal_ptq_e1.json"

"$PY" scripts/eval_3seed_bootstrap.py \
  --cache-dir "$CACHE_DIR" \
  --primary e1_qdq_fgcal_kld_sal \
  --baselines e1_trt_entropy,e1_qdq_kld,e1_qdq_mse \
  --seeds 20261224,20261225,20261226 --num-classes 10 --n-boot 2000 \
  --out-json "${OUT_DIR}/bootstrap_fgcal_ptq_e1_sal.json"

"$PY" scripts/eval_3seed_bootstrap.py \
  --cache-dir "$CACHE_DIR" \
  --primary bitscale_k4_fgcal_kld \
  --baselines e1_fp16,e1_qdq_fgcal_kld,bitscale_k4_qdq_kld,bitscale_k4_qdq_mse,sahi_3x3,bitscale_k4_fp16 \
  --seeds 20261224,20261225,20261226 --num-classes 10 --n-boot 2000 \
  --out-json "${OUT_DIR}/bootstrap_bitscale_e2e.json"

"$PY" scripts/eval_3seed_bootstrap.py \
  --cache-dir "$CACHE_DIR" \
  --primary bitscale_k4_fgcal_kld_sal \
  --baselines e1_fp16,bitscale_k4_qdq_kld,bitscale_k4_qdq_mse,sahi_3x3,bitscale_k4_fp16 \
  --seeds 20261224,20261225,20261226 --num-classes 10 --n-boot 2000 \
  --out-json "${OUT_DIR}/bootstrap_bitscale_e2e_sal.json"

echo "=== PHASE 3 (3-SEED SIGNIFICANCE ON VISDRONE DEV_VAL) COMPLETE ==="
