# BitScale-MoE Reproducibility Guide

This guide documents the end-to-end reproduction workflow for **BitScale-MoE** across four public aerial benchmarks (`VisDrone2019-DET`, `AI-TOD-v2`, `HIT-UAV`, `UAVDT-DET`), multi-seed statistical uncertainty testing, and live **NVIDIA Jetson Orin NX 8 GB (20 W)** profiling.

> **Note:** Pretrained model weights, TensorRT `.engine` binaries, and raw benchmark datasets are intentionally omitted from this repository. All shell scripts honor the `PYTHON` environment variable (defaulting to `python3`).

---

## 1. Verified Reference Environments

- **Training, PTQ Calibration & Evaluation Workstation:** `1× NVIDIA RTX 4090 (24 GB)`, `CUDA 12.6`, `PyTorch 2.9.1`, `TensorRT 10.16.1`, `Ultralytics 8.4.229`, `pycocotools`, `onnx`.
- **Embedded Edge Testbench:** `NVIDIA Jetson Orin NX 8 GB Developer Kit`, `20 W` power mode (`nvpmodel`), `JetPack 5.1.3` (`L4T R35.5.0`), `TensorRT 8.5.2.2`, `tegrastats`.
- **Random Seeds:** `20261224` (primary), `20261225`, `20261226` (three-seed repeatability suite).
- **Evaluation Protocols:**
  - Single-model PTQ validation sweeps (10 suites): unified `COCOeval` (`101`-pt AP, `0.50:0.05:0.95`, `conf_thresh = 0.001`), Migacz non-zero-bin KLD calibration.
  - End-to-end tiled, ablations, physical degradations, multi-seed, and held-out test evaluations: unified `COCOeval` at `conf_eval = 0.01`, uncapped `maxDets` (invariance verified across `maxDets ∈ {100, 300, 500, uncapped}`).
  - Statistical uncertainty: paired image-resampled COCO bootstrap (`B = 2,000`), two-sided Phipson–Smyth finite-sample $p$-values with Holm–Bonferroni correction.

---

## 2. Step-by-Step Reproduction

### 2.1 Public Dataset Preparation & Zero-Leakage Partitioning
Download the four public datasets into `./data/` (`scripts/download_datasets_cn.sh` lists official sources and mirrors), then convert annotations and build sequence-disjoint splits:

```bash
python3 scripts/convert_visdrone.py && python3 scripts/build_visdrone_tiles.py
python3 scripts/convert_aitodv2.py
python3 scripts/convert_hituav.py
python3 scripts/convert_uavdt.py && python3 scripts/build_uavdt_tiles.py
python3 scripts/prepare_splits.py --data-root ./data --seed 20261224
```

### 2.2 Expert Training (`E1@640`, `E2-P2`, `E2-tile`, Baselines & 3-Seed Suite)
```bash
python3 scripts/train_experts.py --config configs/visdrone_bitscale.yaml --role e1 --seed 20261224
bash scripts/train_e2_tile.sh
bash scripts/run_phase2_fair_baselines.sh
bash scripts/run_hituav_uavdt_cross.sh
bash scripts/run_3seed_visdrone.sh
```

### 2.3 `FgCal-PTQ` Calibration, Tail-Sparsity Index ($\kappa$), & Cross-Architecture Suites
```bash
python3 scripts/run_fgcal_trt_benchmark.py --help        # FgCal-KLD / FgCal-MSE / label-free saliency / MP-QDQ
bash scripts/run_r2_p0_closure_sweep.sh                  # Full COCOeval PTQ suites
bash scripts/run_p1_missing_ptq.sh                       # 10-suite PTQ matrix & foreground-weight sweep
python3 scripts/run_rtdetr_ptq_check.py                  # RT-DETR-L CNN-Transformer hybrid PTQ
```

### 2.4 Full-INT8 `BitScale-MoE`, Ablations, Physical Degradations & Held-Out Test Suite
```bash
python3 scripts/run_p0_e2_tile_int8.py                   # 100% Full-INT8 (E1+E2 INT8) VisDrone & UAVDT
python3 scripts/run_visdrone_ablations.py                # K-curve, 3-cue router, fusion (vs NMS/Soft-NMS/WBF)
python3 scripts/eval_visdrone_degradations.py            # 6 physical imaging degradations (severity 2)
python3 scripts/run_p1_uavdt_ablations.py                # UAVDT closed-loop controller & router ablations
python3 scripts/eval_3seed_bootstrap.py                  # 3-seed paired COCO bootstrap (B=2,000)
python3 scripts/run_sealed_test_final.py                 # Single-shot held-out test (VisDrone/HIT-UAV/UAVDT)
python3 scripts/run_p1_zero_gpu_audits.py                # maxDets invariance & FHD 1080p stratified audits
```

### 2.5 Live Embedded Profiling on Jetson Orin NX 8 GB (20 W, TensorRT 8.5.2)
After exporting your trained static ONNX models and copying sample FHD 1080p / UAVDT frames to the Jetson board:

```bash
python3 scripts/run_orin_nx_suite.py --phase all --iters 300 --duration 10
```

---

## 3. Unit Tests

```bash
pytest -q tests/
```
