#!/usr/bin/env bash
set -euo pipefail

# Download public aerial datasets via official / China-reachable mirrors.
# Never hardcodes unverified private cloud links.
DATA_ROOT="${1:-./data}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

mkdir -p "${DATA_ROOT}/visdrone" "${DATA_ROOT}/aitodv2" "${DATA_ROOT}/hit_uav" "${DATA_ROOT}/uavdt" "${DATA_ROOT}/calibration"

echo "[1/4] VisDrone2019-DET (~2 GB) via Ultralytics official config / ghfast mirror..."
if [ ! -f "${DATA_ROOT}/visdrone/VisDrone.yaml" ]; then
  curl -fsSL "https://ghfast.top/https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/datasets/VisDrone.yaml" \
    -o "${DATA_ROOT}/visdrone/VisDrone.yaml" || \
  curl -fsSL "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/datasets/VisDrone.yaml" \
    -o "${DATA_ROOT}/visdrone/VisDrone.yaml"
fi
echo "  Saved VisDrone.yaml (Ultralytics auto-downloads on first check, or use HF mirror Voxel51/VisDrone2019-DET)."

echo "[2/4] AI-TOD-v2 annotations via HF mirror (chenlulili/AI-TOD or shijli/aitod-v2)..."
echo "  Manual/CLI fetch command:"
echo "    HF_ENDPOINT=${HF_ENDPOINT} huggingface-cli download --repo-type dataset shijli/aitod-v2 --local-dir ${DATA_ROOT}/aitodv2"
echo "    (Verify whether aitodv2_test.json includes GT annotations before running test evaluation.)"

echo "[3/4] HIT-UAV (~815 MB) official Zenodo / GitHub..."
echo "    Official repo: https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset"
echo "    Zenodo v1.2:   https://zenodo.org/record/7634253"

echo "[4/4] UAVDT-DET..."
echo "    Fetch via OpenDataLab (https://opendatalab.com/ search 'UAVDT') into ${DATA_ROOT}/uavdt/"
echo "    IMPORTANT: Keep sequence IDs intact so scripts/prepare_splits.py enforces sequence-disjoint splits."

echo "Done creating dataset layout under ${DATA_ROOT}."
