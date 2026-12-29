# BitScale-MoE

**BitScale-MoE: Foreground-Calibrated INT8 Quantization and Adaptive Spatial Sampling for Real-Time Embedded UAV Optical and Thermal Visual Measurement**

*Runlin Li, Mingxu Yin, and Rui Liu\**  
School of Intelligent Technology, Geely University of China, Chengdu, China

> **Release Note (Code Only — No Weights):** This repository provides the clean, reproducible PyTorch and TensorRT codebase, experiment configurations, unit tests, and embedded Jetson Orin NX benchmarking scripts. Pretrained model checkpoints (`.pt` / `.onnx`), compiled TensorRT `.engine` binaries, and raw third-party benchmark datasets are **not** hosted in this repository; full scripts to download public datasets, train experts from scratch, run `FgCal-PTQ` calibration, and export static TensorRT engines are provided below.

---

## 1. Overview & Key Contributions

`BitScale-MoE` is a zero-custom-kernel visual measurement framework designed for power- and memory-constrained embedded UAV platforms (verified on a 20 W **NVIDIA Jetson Orin NX 8 GB** running JetPack 5.1.3 / TensorRT 8.5.2):

1. **Foreground-Calibrated INT8 PTQ (`FgCal-PTQ`) & Calibration-Only Tail-Sparsity Law ($\kappa = 1$)**:
   - Builds dual foreground–background activation histograms from training boxes or a **label-free Sobel + Difference-of-Gaussians (DoG)** spatial contrast map inside explicit ONNX `QuantizeLinear`/`DequantizeLinear` (Q/DQ) graphs.
   - Uses a zero-peeking calibration-only tail-sparsity index $\kappa = \max(\mathrm{kurt}_{p90}/20,\ \mathrm{kurt}_{\max}/300,\ r_{\mathrm{fg/bg}}/1.20)$ to select KLD ($\kappa \le 1$) vs. MSE ($\kappa > 1$) across CNNs (`YOLO26n`, `YOLO26n-P2`, `YOLO26s`) and hybrid Transformers (`RT-DETR-L`).
   - Recovers **`+22.71 pp`** `mAP50` over standard TensorRT Entropy on VisDrone `P2@1280` (`p_Holm = 0.004`), leads all Full-INT8 methods on **HIT-UAV thermal IR** without target labels (`FgCal-MSE-Sal` `84.08%` on `E1`, `81.31%` on `E2-P2` with `AP50_vt = 73.29% > FP16`), and achieves `2.29×` higher Poisson–Gaussian sensor-noise resilience than TRT-Entropy.
2. **Deterministic Static Batch Bucketing & Feathered Noisy-OR Fusion**:
   - Pairs a compact global INT8 scout (`E1@640`) with statically bucketed stride-4 regional TensorRT engines (`E2-P2`, fixed static batch shapes `B ∈ {1, 2, 4}`), a non-parametric 3-cue priority router, and coverage-aware feathered Noisy-OR fusion.
   - On **Full-HD `1920×1080`** aerial frames, delivers **`1.97×` higher very-tiny AP** (`2–8 px`) than single-pass `Native P2@1280 INT8`, **`1.50×–2.81×` real end-to-end speedup** on Jetson Orin NX over 9-tile `SAHI 3×3`, and real-time **4K UHD** execution (`7.2–8.8 FPS` Full-INT8) where single-pass `Native P2@2560` exhausts 8 GB unified memory.
3. **Altimeter-Free Closed-Loop `Elastic-K` Streaming Control**:
   - Regulates per-frame tile budgets online via EMA smoothing, symmetric hysteresis deadbands, and dwell locking (`< 0.05 ms` CPU).
   - Across **16,592 unseen UAVDT test frames**, cuts tile invocations by **`-24.4%`** vs. static `K=4` (`99.1%` accuracy retention, `1.78` switches/100 frames, `10.0×` lower jitter than raw thresholding) and scales monotonically with flight altitude (`1.70 → 3.21 → 3.73`) without an altimeter.

---

## 2. Repository Structure

| Path | Description |
| :--- | :--- |
| `src/bitscale_moe/` | Core library: `tiling.py`, `routing.py`, `fusion.py`, `elastic_k.py`, `fgcal.py`, `fgcal_trt.py`, `trt_runtime.py`, `degradations.py`, `metrics.py`, `profiling.py`, `detectors.py`, `config.py` *(Note: `distillation.py` is an optional unexecuted module not used in reported paper results)* |
| `scripts/` | End-to-end reproducible pipelines: dataset preparation, expert training, `FgCal-PTQ` calibration, Full-INT8 `BitScale-MoE`, ablations, 6-degradation stress tests, 3-seed bootstrap, held-out test evaluation, and live Jetson Orin NX benchmarking |
| `configs/` | YAML experiment configurations for `VisDrone2019-DET`, `AI-TOD-v2`, `HIT-UAV`, and `UAVDT-DET` |
| `tests/` | Deterministic zero-GPU unit tests verifying tiling, routing, feathered Noisy-OR fusion, `Elastic-K`, `FgCal-PTQ`, and metrics |
| `REPRODUCIBILITY.md` | Step-by-step reproduction guide from public dataset download to live Jetson Orin NX profiling |

---

## 3. Installation & Quick Start

```bash
# 1. Create a Python 3.10/3.11 environment and install PyTorch matching your CUDA / JetPack version
pip install -r requirements.txt

# 2. Run deterministic unit tests (CPU / zero-GPU)
pytest -q tests/
```

For full dataset preparation, training, `FgCal-PTQ` calibration, evaluation, and live Jetson Orin NX deployment commands, see **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)**.

---

## 4. Citation

```bibtex
@article{li2026bitscalemoe,
  title   = {BitScale-MoE: Foreground-Calibrated INT8 Quantization and Adaptive Spatial Sampling for Real-Time Embedded UAV Optical and Thermal Visual Measurement},
  author  = {Li, Runlin and Yin, Mingxu and Liu, Rui},
  year    = {2026},
  note    = {Manuscript under review}
}
```

## 5. License

This project is released under the [MIT License](LICENSE).
