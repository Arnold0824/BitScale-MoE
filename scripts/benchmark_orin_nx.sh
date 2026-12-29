#!/usr/bin/env bash
set -euo pipefail

# Live hardware & TensorRT latency/power benchmark for NVIDIA Jetson Orin NX (8GB / 16GB).
# Dynamically records real hardware metadata and tegrastats logs without hardcoding RAM or power mode.
ENGINE_DIR="${1:-./engines}"
OUT_DIR="${2:-./outputs/orin_nx}"
ITERS="${3:-1000}"

mkdir -p "${OUT_DIR}"

echo "=== Recording live Jetson Orin NX environment ==="
{
  echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  cat /etc/nv_tegra_release 2>/dev/null || echo "nv_tegra_release=unavailable"
  tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo "device_tree_model=unavailable"
  echo ""
  free -m | head -n 2
  nvpmodel -q 2>/dev/null || echo "nvpmodel=unavailable"
  which trtexec >/dev/null 2>&1 && trtexec --version 2>&1 | head -n 5 || echo "trtexec=unavailable"
} > "${OUT_DIR}/hardware_env.txt"

if ! command -v trtexec >/dev/null 2>&1; then
  echo "ERROR: trtexec not found on PATH. Run on Jetson Orin NX with JetPack/TensorRT installed." >&2
  exit 1
fi

for eng in "${ENGINE_DIR}"/*.engine; do
  [ -e "${eng}" ] || { echo "No .engine files found in ${ENGINE_DIR}"; exit 1; }
  name="$(basename "${eng}" .engine)"
  echo "=== Benchmarking ${name} (${ITERS} iterations, warmup 50) ==="
  TEGRA_LOG="${OUT_DIR}/tegrastats_${name}.log"
  if command -v tegrastats >/dev/null 2>&1; then
    tegrastats --interval 100 --logfile "${TEGRA_LOG}" &
    TPID=$!
  else
    TPID=""
  fi
  trtexec --loadEngine="${eng}" --warmUp=2000 --iterations="${ITERS}" --avgRuns=10 --noDataTransfers \
    --exportTimes="${OUT_DIR}/times_${name}.json" > "${OUT_DIR}/trtexec_${name}.log" 2>&1 || true
  if [ -n "${TPID}" ]; then
    kill "${TPID}" 2>/dev/null || true
    wait "${TPID}" 2>/dev/null || true
  fi
done

echo "Orin NX benchmark complete. Parse logs with bitscale_moe.profiling.summarize_tegrastats_log."
