#!/usr/bin/env python3
"""Live NVIDIA Jetson Orin NX (JetPack 5.1.3 / TensorRT 8.5.2) Hardware Benchmark Suite.

Runs natively on Orin NX (`~/venvs/cv00-jetson-jp513/bin/python`, Python 3.8+, PyTorch CUDA, TRT 8.5.2):
  - Phase 1 (`--phase kernels`):
      Compiles static FP16 and explicit Q/DQ INT8 ONNXs on-device with shared timing cache
      (workspace=1024M for 8GB RAM safety) and profiles pure TensorRT kernels via `trtexec`
      + live `tegrastats` (100ms polling, steady-state thermal/RAM/GR3D/power logging).
  - Phase 2 (`--phase e2e`):
      Measures true end-to-end stage-by-stage wall-clock latency (`preprocess / e1_scout / route /
      crop_pack / e2_tiny / decode / fuse / total`) and live `tegrastats` on REAL VisDrone FHD
      (1920x1080), UAVDT streaming (1024x540), and synthetic/upscaled 4K UHD (3840x2160) frames
      for BOTH `conf=0.01` (mAP parity) and `conf=0.20` (real deployment), comparing:
        E1 INT8 (K=0), Native P2@1280 (FP16/INT8), SAHI 3x3 (FP16/INT8),
        BitScale K={1,2,4} (E2-FP16 & Full-INT8 E1+E2), and Elastic-K (Full-INT8).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import tensorrt as trt

TRTEXEC = "/usr/src/tensorrt/bin/trtexec"

_VDD_IN_RE = re.compile(r"\bVDD_IN\s+(\d+)mW(?:/(\d+)mW)?")
_VDD_GPU_RE = re.compile(r"\bVDD_CPU_GPU_CV\s+(\d+)mW(?:/(\d+)mW)?")
_VDD_SOC_RE = re.compile(r"\bVDD_SOC\s+(\d+)mW(?:/(\d+)mW)?")
_RAM_RE = re.compile(r"\bRAM\s+(\d+)/(\d+)MB")
_GR3D_RE = re.compile(r"\bGR3D_FREQ\s+(\d+)%")
_GPU_TEMP_RE = re.compile(r"\bGPU@([0-9.]+)C|\bgpu@([0-9.]+)C", re.I)
_TJ_TEMP_RE = re.compile(r"\btj@([0-9.]+)C", re.I)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def summarize_latencies(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"n": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "fps": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "n": int(arr.size),
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def parse_tegrastats(text: str) -> Dict[str, float]:
    rows: List[Dict[str, float]] = []
    for ln in text.splitlines():
        r: Dict[str, float] = {}
        m = _VDD_IN_RE.search(ln)
        if m:
            r["vdd_in_w"] = int(m.group(1)) / 1000.0
        m = _VDD_GPU_RE.search(ln)
        if m:
            r["vdd_cpu_gpu_cv_w"] = int(m.group(1)) / 1000.0
        m = _VDD_SOC_RE.search(ln)
        if m:
            r["vdd_soc_w"] = int(m.group(1)) / 1000.0
        m = _RAM_RE.search(ln)
        if m:
            r["ram_used_mb"] = float(m.group(1))
            r["ram_total_mb"] = float(m.group(2))
        m = _GR3D_RE.search(ln)
        if m:
            r["gpu_util_pct"] = float(m.group(1))
        m = _GPU_TEMP_RE.search(ln)
        if m:
            r["gpu_temp_c"] = float(m.group(1) or m.group(2))
        m = _TJ_TEMP_RE.search(ln)
        if m:
            r["tj_temp_c"] = float(m.group(1))
        if r:
            rows.append(r)
    if not rows:
        return {"samples": 0}
    out: Dict[str, float] = {"samples": int(len(rows))}
    keys = sorted(set().union(*[r.keys() for r in rows]))
    for k in keys:
        arr = np.asarray([r[k] for r in rows if k in r], dtype=np.float64)
        out[f"{k}_mean"] = round(float(np.mean(arr)), 3)
        out[f"{k}_max"] = round(float(np.max(arr)), 3)
    return out


class TegrastatsMonitor:
    def __init__(self, log_path: Path, interval_ms: int = 100) -> None:
        self.log_path = log_path
        self.interval_ms = interval_ms
        self.proc: Optional[subprocess.Popen] = None

    def __enter__(self) -> "TegrastatsMonitor":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.log_path.exists():
            self.log_path.unlink()
        try:
            self.proc = subprocess.Popen(
                ["tegrastats", "--interval", str(self.interval_ms), "--logfile", str(self.log_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            self.proc = None
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()

    def summary(self) -> Dict[str, float]:
        if not self.log_path.exists():
            return {"samples": 0}
        return parse_tegrastats(self.log_path.read_text(encoding="utf-8", errors="ignore"))


def record_hardware_env(out_dir: Path) -> Dict[str, Any]:
    def _run(cmd: str) -> str:
        try:
            return subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True, timeout=5).strip()
        except Exception as e:
            return f"err:{e}"

    power_mode_raw = _run("nvpmodel -q 2>&1")
    power_mode = "unknown"
    nominal_tdp_w = None
    m = re.search(r"NV Power Mode:\s*([^\n\r]+)", power_mode_raw)
    if m:
        power_mode = m.group(1).strip()
        mw = re.search(r"(\d+)\s*W", power_mode)
        if mw:
            nominal_tdp_w = float(mw.group(1))

    idle_log = out_dir / "tegrastats_idle.log"
    with TegrastatsMonitor(idle_log, interval_ms=200) as tm:
        time.sleep(3.0)
    idle_stats = tm.summary()

    env = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device_model": _run("tr -d '\\0' < /proc/device-tree/model"),
        "nv_tegra_release": _run("cat /etc/nv_tegra_release"),
        "power_mode": power_mode,
        "nominal_tdp_w": nominal_tdp_w,
        "power_sensor_note": (
            "live_ina3221_vdd_in"
            if "vdd_in_w_mean" in idle_stats
            else f"non_root_tegrastats_no_ina3221_rails (nominal TDP envelope={nominal_tdp_w}W; exact GPU/RAM/thermal live)"
        ),
        "ram_free_output": _run("free -m"),
        "tensorrt_version": trt.__version__,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "idle_tegrastats": idle_stats,
    }
    atomic_json(out_dir / "hardware_env.json", env)
    return env


def run_trtexec_kernel_suite(onnx_dir: Path, eng_dir: Path, out_dir: Path, iters: int = 300, duration_s: int = 12) -> Dict[str, Any]:
    eng_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tcache = eng_dir / "trt85_timing.cache"
    summary_p = out_dir / "orin_kernels_summary.json"
    state: Dict[str, Any] = json.loads(summary_p.read_text()) if summary_p.exists() else {"env": record_hardware_env(out_dir), "kernels": {}}

    # Ordered list of (label, onnx_filename, is_int8)
    specs: List[Tuple[str, str, bool]] = [
        ("e1_640_fp16", "p1_e1_yolo26n_b1_640.onnx", False),
        ("e1_640_qdq_fgcal_kld", "p1_e1_yolo26n_qdq_fgcal_kld.onnx", True),
        ("e1_640_mp_qdq_fgcal_kld", "p1_e1_yolo26n_mp_qdq_fgcal_kld.onnx", True),
        ("e2_tile_b1_fp16", "repro_e2_tile_b1_640.onnx", False),
        ("e2_tile_b2_fp16", "repro_e2_tile_b2_640.onnx", False),
        ("e2_tile_b4_fp16", "repro_e2_tile_b4_640.onnx", False),
        ("e2_tile_b9_fp16", "repro_e2_tile_b9_640.onnx", False),
        ("e2_tile_b1_qdq_fgcal_kld", "repro_e2_tile_b1_640_qdq_fgcal_kld.onnx", True),
        ("e2_tile_b2_qdq_fgcal_kld", "repro_e2_tile_b2_640_qdq_fgcal_kld.onnx", True),
        ("e2_tile_b4_qdq_fgcal_kld", "repro_e2_tile_b4_640_qdq_fgcal_kld.onnx", True),
        ("e2_tile_b9_qdq_fgcal_kld", "repro_e2_tile_b9_640_qdq_fgcal_kld.onnx", True),
        ("native_p2_1280_fp16", "p2_visdrone_native_p2_1280_b1_1280.onnx", False),
        ("native_p2_1280_qdq_fgcal_kld", "p2_visdrone_native_p2_1280_qdq_fgcal_kld.onnx", True),
        ("yolo26s_640_fp16", "p2_visdrone_yolo26s_b1_640.onnx", False),
        ("yolo26s_640_qdq_fgcal_kld", "p2_visdrone_yolo26s_qdq_fgcal_kld.onnx", True),
        ("yolo11n_640_fp16", "visdrone_yolo11n_b1_640.onnx", False),
        ("native_p2_2560_fp16", "visdrone_native_p2_b1_2560.onnx", False),
    ]

    for label, ox_name, is_int8 in specs:
        ox_path = onnx_dir / ox_name
        if not ox_path.exists():
            print(f"[kernels] SKIP missing ONNX: {ox_name}", flush=True)
            continue
        if label in state["kernels"] and state["kernels"][label].get("status") == "ok":
            print(f"[kernels] SKIP already benchmarked: {label}", flush=True)
            continue

        eng_path = eng_dir / f"{label}.engine"
        build_s = 0.0
        if not eng_path.exists():
            t0 = time.perf_counter()
            build_cmd = [
                TRTEXEC,
                f"--onnx={ox_path}",
                "--fp16",
                f"--saveEngine={eng_path}",
                f"--timingCacheFile={tcache}",
                "--memPoolSize=workspace:1024",
                "--avgTiming=1",
                "--warmUp=0",
                "--iterations=1",
                "--duration=0",
            ]
            if is_int8:
                build_cmd.append("--int8")
            print(f"[build] {label} <- {ox_name} (int8={is_int8})...", flush=True)
            res = subprocess.run(build_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (out_dir / f"build_{label}.log").write_text(res.stdout, encoding="utf-8")
            build_s = round(time.perf_counter() - t0, 1)
            if res.returncode != 0 or not eng_path.exists():
                state["kernels"][label] = {"status": "build_failed", "rc": res.returncode, "build_s": build_s, "tail": res.stdout[-500:]}
                atomic_json(summary_p, state)
                print(f"[build] FAILED {label} (rc={res.returncode}, {build_s}s)", flush=True)
                continue
            print(f"[build] OK {label} ({eng_path.stat().st_size/1e6:.2f} MB in {build_s}s)", flush=True)

        times_json = out_dir / f"times_{label}.json"
        tegra_log = out_dir / f"tegrastats_{label}.log"
        bench_cmd = [
            TRTEXEC,
            f"--loadEngine={eng_path}",
            "--warmUp=2000",
            f"--duration={duration_s}",
            f"--iterations={iters}",
            "--avgRuns=10",
            "--noDataTransfers",
            f"--exportTimes={times_json}",
        ]
        with TegrastatsMonitor(tegra_log, interval_ms=100) as tm:
            res = subprocess.run(bench_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out_dir / f"trtexec_{label}.log").write_text(res.stdout, encoding="utf-8")
        tstats = tm.summary()

        if res.returncode != 0 or not times_json.exists():
            state["kernels"][label] = {"status": "bench_failed", "rc": res.returncode, "tegrastats": tstats, "tail": res.stdout[-500:]}
            atomic_json(summary_p, state)
            print(f"[bench] FAILED {label} (rc={res.returncode})", flush=True)
            continue

        raw_times = json.loads(times_json.read_text(encoding="utf-8"))
        comp_ms = [float(x["computeMs"]) for x in raw_times if "computeMs" in x]
        lat_ms = [float(x["latencyMs"]) for x in raw_times if "latencyMs" in x]
        comp_sum = summarize_latencies(comp_ms)
        lat_sum = summarize_latencies(lat_ms)

        # Energy calculation: live VDD_IN if available, else TDP-envelope upper bound clearly marked
        vdd_w = tstats.get("vdd_in_w_mean")
        tdp_w = state["env"].get("nominal_tdp_w") or 20.0
        row = {
            "status": "ok",
            "onnx": ox_name,
            "precision": "int8_qdq" if is_int8 else "fp16",
            "engine_mb": round(eng_path.stat().st_size / 1e6, 2),
            "build_s": build_s,
            "compute_ms": comp_sum,
            "latency_ms": lat_sum,
            "tegrastats": tstats,
            "live_mj_per_infer": round(vdd_w * comp_sum["mean_ms"], 2) if vdd_w is not None else None,
            "tdp_envelope_mj_per_infer": round(tdp_w * comp_sum["mean_ms"], 2),
        }
        state["kernels"][label] = row
        atomic_json(summary_p, state)
        print(
            f"[bench] {label:30s} compute_p50={comp_sum['p50_ms']:6.2f}ms mean={comp_sum['mean_ms']:6.2f}ms "
            f"fps={comp_sum['fps']:6.1f} ram_max={tstats.get('ram_used_mb_max',0):.0f}MB "
            f"gpu={tstats.get('gpu_util_pct_mean',0):.0f}% temp={tstats.get('gpu_temp_c_max',0):.1f}C",
            flush=True,
        )
    return state


class Trt85Runner:
    """Zero-copy TensorRT 8.5.2 runner backed by PyTorch CUDA tensors."""

    def __init__(self, engine_path: Path) -> None:
        self.engine_path = Path(engine_path)
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        assert self.engine is not None, f"Failed to deserialize {engine_path}"
        self.context = self.engine.create_execution_context()
        self.input_idx = None
        self.output_idxs: List[int] = []
        self.shapes: Dict[int, Tuple[int, ...]] = {}
        self.dtypes: Dict[int, torch.dtype] = {}
        for i in range(self.engine.num_bindings):
            sh = tuple(self.engine.get_binding_shape(i))
            dt = self.engine.get_binding_dtype(i)
            tdt = torch.float32 if dt == trt.DataType.FLOAT else (torch.float16 if dt == trt.DataType.HALF else torch.int32)
            self.shapes[i] = sh
            self.dtypes[i] = tdt
            if self.engine.binding_is_input(i):
                self.input_idx = i
            else:
                self.output_idxs.append(i)
        assert self.input_idx is not None
        self.in_buf = torch.empty(self.shapes[self.input_idx], dtype=self.dtypes[self.input_idx], device="cuda")
        self.out_bufs = {i: torch.empty(self.shapes[i], dtype=self.dtypes[i], device="cuda") for i in self.output_idxs}
        self.bindings = [0] * self.engine.num_bindings
        self.bindings[self.input_idx] = int(self.in_buf.data_ptr())
        for i, buf in self.out_bufs.items():
            self.bindings[i] = int(buf.data_ptr())

    def infer_cuda(self, x: torch.Tensor) -> List[torch.Tensor]:
        if x.dtype != self.in_buf.dtype:
            x = x.to(self.in_buf.dtype)
        self.in_buf.copy_(x.contiguous())
        stream = torch.cuda.current_stream().cuda_stream
        ok = self.context.execute_async_v2(self.bindings, stream)
        if not ok:
            raise RuntimeError(f"TRT 8.5 execute_async_v2 failed for {self.engine_path.name}")
        return [self.out_bufs[i] for i in self.output_idxs]


def _build_grid(ih: int, iw: int, rows: int = 3, cols: int = 3, overlap: float = 0.15) -> List[Tuple[int, int, int, int]]:
    tw = int(round(iw / (cols - overlap * (cols - 1))))
    th = int(round(ih / (rows - overlap * (rows - 1))))
    sx = int(round(tw * (1.0 - overlap))) if cols > 1 else 0
    sy = int(round(th * (1.0 - overlap))) if rows > 1 else 0
    tiles = []
    for r in range(rows):
        y1 = min(r * sy, max(0, ih - th)) if r < rows - 1 else max(0, ih - th)
        y2 = min(ih, y1 + th)
        for c in range(cols):
            x1 = min(c * sx, max(0, iw - tw)) if c < cols - 1 else max(0, iw - tw)
            x2 = min(iw, x1 + tw)
            tiles.append((x1, y1, x2, y2))
    return tiles


def _gpu_upload_and_letterbox(im_bgr: np.ndarray, size: int) -> Tuple[torch.Tensor, torch.Tensor, float, float, float]:
    ih, iw = im_bgr.shape[:2]
    rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
    img_t = torch.from_numpy(rgb).to(device="cuda", dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) * (1.0 / 255.0)
    sc = min(size / float(ih), size / float(iw))
    nh, nw = int(round(ih * sc)), int(round(iw * sc))
    py = (size - nh) // 2
    px = (size - nw) // 2
    rs = torch.nn.functional.interpolate(img_t, size=(nh, nw), mode="bilinear", align_corners=False)
    canvas = torch.full((1, 3, size, size), 114.0 / 255.0, dtype=torch.float32, device="cuda")
    canvas[:, :, py : py + nh, px : px + nw] = rs
    return img_t, canvas, sc, float(px), float(py)


def _gpu_crop_pack(img_t: torch.Tensor, tiles: List[Tuple[int, int, int, int]], sel: List[int], tile_size: int, batch_cap: int) -> Tuple[torch.Tensor, List[Tuple[float, float, float, int]]]:
    bt = torch.full((batch_cap, 3, tile_size, tile_size), 114.0 / 255.0, dtype=torch.float32, device="cuda")
    meta: List[Tuple[float, float, float, int]] = []
    for bi, ti in enumerate(sel[:batch_cap]):
        x1, y1, x2, y2 = tiles[ti]
        crop = img_t[:, :, y1:y2, x1:x2]
        ch, cw = y2 - y1, x2 - x1
        sc = min(tile_size / float(ch), tile_size / float(cw))
        nh, nw = int(round(ch * sc)), int(round(cw * sc))
        py = (tile_size - nh) // 2
        px = (tile_size - nw) // 2
        bt[bi : bi + 1, :, py : py + nh, px : px + nw] = torch.nn.functional.interpolate(crop, size=(nh, nw), mode="bilinear", align_corners=False)
        meta.append((sc, float(px), float(py), 1))
    return bt, meta


def _decode_raw(raw: np.ndarray, sc: float, px: float, py: float, ih: int, iw: int, conf: float) -> np.ndarray:
    # YOLO26 end2end output: [N, 6] (x1, y1, x2, y2, score, cls)
    if raw.ndim == 3:
        raw = raw[0]
    m = raw[:, 4] >= conf
    if not np.any(m):
        return np.zeros((0, 6), dtype=np.float32)
    sub = raw[m].copy()
    sub[:, [0, 2]] = np.clip((sub[:, [0, 2]] - px) / sc, 0.0, float(iw))
    sub[:, [1, 3]] = np.clip((sub[:, [1, 3]] - py) / sc, 0.0, float(ih))
    return sub.astype(np.float32)


def _route_fast(e1_arr: np.ndarray, tiles: List[Tuple[int, int, int, int]], ih: int, iw: int, k_budget: int) -> Tuple[List[int], float]:
    n_tiles = len(tiles)
    if k_budget <= 0 or e1_arr.shape[0] == 0:
        return [], 0.0
    cx = 0.5 * (e1_arr[:, 0] + e1_arr[:, 2])
    cy = 0.5 * (e1_arr[:, 1] + e1_arr[:, 3])
    area_r = np.maximum(0.0, e1_arr[:, 2] - e1_arr[:, 0]) * np.maximum(0.0, e1_arr[:, 3] - e1_arr[:, 1]) / max(float(ih * iw), 1.0)
    sc = e1_arr[:, 4]
    is_small = (area_r < 0.008).astype(np.float32)
    is_unc = ((sc >= 0.08) & (sc <= 0.45)).astype(np.float32)
    is_weak = ((sc >= 0.02) & (sc < 0.25)).astype(np.float32)
    scores = np.zeros(n_tiles, dtype=np.float32)
    for ti, (x1, y1, x2, y2) in enumerate(tiles):
        in_t = (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
        if not np.any(in_t):
            continue
        d_s = float(np.sum(is_small[in_t])) / 6.0
        u_s = float(np.sum(is_unc[in_t])) / 6.0
        w_s = float(np.sum(is_weak[in_t])) / 8.0
        scores[ti] = 0.40 * min(d_s, 2.0) + 0.35 * min(u_s, 2.0) + 0.25 * min(w_s, 2.0)
    cpx = float(np.sum(np.sort(scores)[-4:]))
    order = np.argsort(-scores, kind="stable")
    sel = [int(i) for i in order if scores[i] >= 0.05][:k_budget]
    return sel, cpx


def _fast_fuse_cpu(e1_arr: np.ndarray, e2_arr: np.ndarray, tiles: List[Tuple[int, int, int, int]], sel: List[int], iou_thr: float = 0.55) -> np.ndarray:
    """Vectorized coverage-aware Noisy-OR fusion matching BitScale-MoE semantics (also runs cross-tile NMS when e1_arr is empty, e.g. SAHI)."""
    if e2_arr.shape[0] == 0:
        return e1_arr
    if e1_arr.shape[0] > 0:
        # Scale gating: down-weight tiny E1 boxes inside covered tiles
        e1 = e1_arr.copy()
        cx = 0.5 * (e1[:, 0] + e1[:, 2])
        cy = 0.5 * (e1[:, 1] + e1[:, 3])
        sz = np.sqrt(np.maximum(0.0, e1[:, 2] - e1[:, 0]) * np.maximum(0.0, e1[:, 3] - e1[:, 1]))
        covered = np.zeros(e1.shape[0], dtype=bool)
        for ti in sel:
            x1, y1, x2, y2 = tiles[ti]
            covered |= (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
        e1[covered & (sz < 28.0), 4] *= 0.65
        comb = np.concatenate([e2_arr, e1], axis=0)
    else:
        comb = e2_arr
    out = []
    for cid in np.unique(comb[:, 5]):
        sub = comb[comb[:, 5] == cid]
        order = np.argsort(-sub[:, 4], kind="stable")
        sub = sub[order]
        keep = []
        used = np.zeros(sub.shape[0], dtype=bool)
        x1, y1, x2, y2 = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        for i in range(sub.shape[0]):
            if used[i]:
                continue
            used[i] = True
            rem_idx = np.nonzero(~used)[0]
            if rem_idx.size > 0:
                ix1 = np.maximum(x1[i], x1[rem_idx])
                iy1 = np.maximum(y1[i], y1[rem_idx])
                ix2 = np.minimum(x2[i], x2[rem_idx])
                iy2 = np.minimum(y2[i], y2[rem_idx])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                iou = inter / np.maximum(areas[i] + areas[rem_idx] - inter, 1e-9)
                m_idx = rem_idx[iou >= iou_thr]
                if m_idx.size > 0:
                    used[m_idx] = True
                    # Noisy-OR score update
                    p_miss = (1.0 - float(sub[i, 4])) * float(np.prod(1.0 - sub[m_idx, 4]))
                    row = sub[i].copy()
                    row[4] = min(1.0, 1.0 - p_miss)
                    keep.append(row)
                    continue
            keep.append(sub[i])
        if keep:
            out.append(np.stack(keep, axis=0))
    return np.concatenate(out, axis=0) if out else np.zeros((0, 6), dtype=np.float32)


def run_e2e_suite(eng_dir: Path, sample_dir: Path, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_p = out_dir / "orin_e2e_summary.json"
    env = record_hardware_env(out_dir)
    tdp_w = env.get("nominal_tdp_w") or 20.0
    state: Dict[str, Any] = {"env": env, "visdrone_fhd_1080p": {}, "uavdt_stream_540p": {}, "uhd_4k_2160p": {}}

    fhd_paths = sorted((sample_dir / "visdrone_fhd").glob("*.jpg"))
    uav_paths = sorted((sample_dir / "uavdt_seq").glob("*.jpg"))
    fhd_imgs = [cv2.imread(str(p)) for p in fhd_paths]
    fhd_imgs = [im for im in fhd_imgs if im is not None]
    uav_imgs = [cv2.imread(str(p)) for p in uav_paths]
    uav_imgs = [im for im in uav_imgs if im is not None]
    # Real FHD frames upscaled to 3840x2160 for 4K UHD system-overhead stress test
    uhd_imgs = [cv2.resize(im, (3840, 2160), interpolation=cv2.INTER_LINEAR) for im in fhd_imgs[:20]]
    print(f"[e2e] Loaded {len(fhd_imgs)} VisDrone FHD (1080p), {len(uav_imgs)} UAVDT (540p), {len(uhd_imgs)} 4K UHD (2160p) frames", flush=True)

    def _load(name: str) -> Optional[Trt85Runner]:
        p = eng_dir / f"{name}.engine"
        return Trt85Runner(p) if p.exists() else None

    def _bench_single(imgs: List[np.ndarray], runner: Trt85Runner, sz: int, conf: float, tag: str, repeats: int = 3) -> dict:
        stages = {k: [] for k in ("preprocess", "infer", "decode", "total")}
        tegra_log = out_dir / f"tegrastats_e2e_{tag}.log"
        # Warmup
        for im in imgs[:5]:
            _, x, sc, px, py = _gpu_upload_and_letterbox(im, sz)
            _ = runner.infer_cuda(x)
        torch.cuda.synchronize()
        with TegrastatsMonitor(tegra_log, interval_ms=100) as tm:
            for _ in range(repeats):
                for im in imgs:
                    ih, iw = im.shape[:2]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    _, x, sc, px, py = _gpu_upload_and_letterbox(im, sz)
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    o = runner.infer_cuda(x)[0]
                    torch.cuda.synchronize()
                    t2 = time.perf_counter()
                    _ = _decode_raw(o.float().cpu().numpy(), sc, px, py, ih, iw, conf)
                    t3 = time.perf_counter()
                    stages["preprocess"].append((t1 - t0) * 1000.0)
                    stages["infer"].append((t2 - t1) * 1000.0)
                    stages["decode"].append((t3 - t2) * 1000.0)
                    stages["total"].append((t3 - t0) * 1000.0)
        ts = tm.summary()
        tot = summarize_latencies(stages["total"])
        vdd_w = ts.get("vdd_in_w_mean")
        return {
            "conf": conf,
            "stages_ms": {k: summarize_latencies(v) for k, v in stages.items()},
            "tegrastats": ts,
            "live_mj_per_frame": round(vdd_w * tot["mean_ms"], 2) if vdd_w is not None else None,
            "tdp_envelope_mj_per_frame": round(tdp_w * tot["mean_ms"], 2),
        }

    def _bench_tiled(
        imgs: List[np.ndarray],
        r_e1: Optional[Trt85Runner],
        r_e2_map: Dict[int, Trt85Runner],
        k_mode: str,
        conf: float,
        tag: str,
        repeats: int = 2,
    ) -> dict:
        stages = {k: [] for k in ("preprocess", "e1_scout", "route", "crop_pack", "e2_tiny", "decode", "fuse", "total")}
        ks: List[int] = []
        tegra_log = out_dir / f"tegrastats_e2e_{tag}.log"
        # Warmup
        for im in imgs[:3]:
            ih, iw = im.shape[:2]
            tiles = _build_grid(ih, iw)
            img_t, x1, sc1, px1, py1 = _gpu_upload_and_letterbox(im, 640)
            if r_e1 is not None:
                _ = r_e1.infer_cuda(x1)
            bcap = max(r_e2_map.keys())
            bt, _ = _gpu_crop_pack(img_t, tiles, list(range(min(bcap, 9))), 640, bcap)
            _ = r_e2_map[bcap].infer_cuda(bt)
        torch.cuda.synchronize()

        with TegrastatsMonitor(tegra_log, interval_ms=100) as tm:
            for _ in range(repeats):
                ema = 0.0
                cur_k = 0
                dwell = 0
                for im in imgs:
                    ih, iw = im.shape[:2]
                    tiles = _build_grid(ih, iw)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    img_t, x1, sc1, px1, py1 = _gpu_upload_and_letterbox(im, 640)
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()

                    if k_mode == "sahi":
                        e1_arr = np.zeros((0, 6), dtype=np.float32)
                        t2 = t1
                        sel = list(range(9))
                        t3 = t2
                    else:
                        assert r_e1 is not None
                        raw1 = r_e1.infer_cuda(x1)[0]
                        torch.cuda.synchronize()
                        t2 = time.perf_counter()
                        e1_arr = _decode_raw(raw1.float().cpu().numpy(), sc1, px1, py1, ih, iw, conf)
                        if k_mode == "elastic":
                            sel4, cpx = _route_fast(e1_arr, tiles, ih, iw, 4)
                            ema = 0.35 * cpx + 0.65 * ema
                            dwell += 1
                            if dwell >= 3:
                                nk = cur_k
                                if cur_k == 0 and ema >= 0.45:
                                    nk = 1
                                elif cur_k == 1:
                                    if ema >= 0.90:
                                        nk = 2
                                    elif ema < 0.25:
                                        nk = 0
                                elif cur_k == 2:
                                    if ema >= 1.50:
                                        nk = 4
                                    elif ema < 0.60:
                                        nk = 1
                                elif cur_k == 4 and ema < 1.15:
                                    nk = 2
                                if nk != cur_k:
                                    cur_k = nk
                                    dwell = 0
                            sel = sel4[:cur_k]
                        else:
                            kb = int(k_mode[1:])
                            sel, _ = _route_fast(e1_arr, tiles, ih, iw, kb)
                        t3 = time.perf_counter()

                    ks.append(len(sel))
                    if sel:
                        bcap = 9 if k_mode == "sahi" else (1 if len(sel) <= 1 and 1 in r_e2_map else (2 if len(sel) <= 2 and 2 in r_e2_map else max(r_e2_map.keys())))
                        bt, meta = _gpu_crop_pack(img_t, tiles, sel, 640, bcap)
                        torch.cuda.synchronize()
                        t4 = time.perf_counter()
                        raw2 = r_e2_map[bcap].infer_cuda(bt)[0]
                        torch.cuda.synchronize()
                        t5 = time.perf_counter()
                        r2_np = raw2.float().cpu().numpy()
                        e2_parts = []
                        for bi, ti in enumerate(sel):
                            sc, px, py, _ = meta[bi]
                            tx1, ty1, tx2, ty2 = tiles[ti]
                            d = _decode_raw(r2_np[bi], sc, px, py, ty2 - ty1, tx2 - tx1, conf)
                            if d.shape[0] > 0:
                                d[:, [0, 2]] += tx1
                                d[:, [1, 3]] += ty1
                                e2_parts.append(d)
                        e2_arr = np.concatenate(e2_parts, axis=0) if e2_parts else np.zeros((0, 6), dtype=np.float32)
                        t6 = time.perf_counter()
                    else:
                        t4 = t5 = t6 = t3
                        e2_arr = np.zeros((0, 6), dtype=np.float32)

                    _ = _fast_fuse_cpu(e1_arr, e2_arr, tiles, sel)
                    t7 = time.perf_counter()

                    stages["preprocess"].append((t1 - t0) * 1000.0)
                    stages["e1_scout"].append((t2 - t1) * 1000.0)
                    stages["route"].append((t3 - t2) * 1000.0)
                    stages["crop_pack"].append((t4 - t3) * 1000.0)
                    stages["e2_tiny"].append((t5 - t4) * 1000.0)
                    stages["decode"].append((t6 - t5) * 1000.0)
                    stages["fuse"].append((t7 - t6) * 1000.0)
                    stages["total"].append((t7 - t0) * 1000.0)

        ts = tm.summary()
        tot = summarize_latencies(stages["total"])
        vdd_w = ts.get("vdd_in_w_mean")
        return {
            "conf": conf,
            "avg_k": round(float(np.mean(ks)), 3),
            "stages_ms": {k: summarize_latencies(v) for k, v in stages.items()},
            "tegrastats": ts,
            "live_mj_per_frame": round(vdd_w * tot["mean_ms"], 2) if vdd_w is not None else None,
            "tdp_envelope_mj_per_frame": round(tdp_w * tot["mean_ms"], 2),
        }

    # Load runners sequentially in small groups so 8GB Orin NX RAM stays super clean!
    r_e1_int8 = _load("e1_640_qdq_fgcal_kld")
    r_nat_fp16 = _load("native_p2_1280_fp16")
    r_nat_int8 = _load("native_p2_1280_qdq_fgcal_kld")

    if fhd_imgs and r_e1_int8:
        state["visdrone_fhd_1080p"]["e1_640_int8_k0_c020"] = _bench_single(fhd_imgs, r_e1_int8, 640, 0.20, "fhd_e1_int8")
        print(f"[e2e FHD] e1_int8: {state['visdrone_fhd_1080p']['e1_640_int8_k0_c020']['stages_ms']['total']}", flush=True)
    if fhd_imgs and r_nat_fp16:
        state["visdrone_fhd_1080p"]["native_p2_1280_fp16_c020"] = _bench_single(fhd_imgs, r_nat_fp16, 1280, 0.20, "fhd_nat1280_fp16")
        print(f"[e2e FHD] nat1280_fp16: {state['visdrone_fhd_1080p']['native_p2_1280_fp16_c020']['stages_ms']['total']}", flush=True)
    if fhd_imgs and r_nat_int8:
        state["visdrone_fhd_1080p"]["native_p2_1280_int8_c020"] = _bench_single(fhd_imgs, r_nat_int8, 1280, 0.20, "fhd_nat1280_int8")
        print(f"[e2e FHD] nat1280_int8: {state['visdrone_fhd_1080p']['native_p2_1280_int8_c020']['stages_ms']['total']}", flush=True)
    del r_nat_fp16, r_nat_int8
    torch.cuda.empty_cache()
    atomic_json(summary_p, state)

    # Tiled FP16 E2 vs Full-INT8 E2 on VisDrone FHD 1080p & 4K UHD 2160p
    for prec_tag, suffix in (("e2fp16", "fp16"), ("full_int8", "qdq_fgcal_kld")):
        e2_b1 = _load(f"e2_tile_b1_{suffix}")
        e2_b2 = _load(f"e2_tile_b2_{suffix}")
        e2_b4 = _load(f"e2_tile_b4_{suffix}")
        e2_b9 = _load(f"e2_tile_b9_{suffix}")
        if fhd_imgs and r_e1_int8 and e2_b4:
            for k_mode, rmap in (("k1", {1: e2_b1} if e2_b1 else {4: e2_b4}), ("k2", {2: e2_b2} if e2_b2 else {4: e2_b4}), ("k4", {4: e2_b4})):
                for conf in ((0.20, 0.01) if k_mode == "k4" else (0.20,)):
                    lbl = f"bitscale_{k_mode}_{prec_tag}_c{int(conf*100):03d}"
                    state["visdrone_fhd_1080p"][lbl] = _bench_tiled(fhd_imgs, r_e1_int8, rmap, k_mode, conf, f"fhd_{lbl}")
                    print(f"[e2e FHD] {lbl:32s}: total={state['visdrone_fhd_1080p'][lbl]['stages_ms']['total']} fuse={state['visdrone_fhd_1080p'][lbl]['stages_ms']['fuse']['p50_ms']}ms", flush=True)
                    atomic_json(summary_p, state)
        if fhd_imgs and e2_b9:
            for conf in (0.20, 0.01):
                lbl = f"sahi_3x3_{prec_tag}_c{int(conf*100):03d}"
                state["visdrone_fhd_1080p"][lbl] = _bench_tiled(fhd_imgs, None, {9: e2_b9}, "sahi", conf, f"fhd_{lbl}")
                print(f"[e2e FHD] {lbl:32s}: total={state['visdrone_fhd_1080p'][lbl]['stages_ms']['total']} fuse={state['visdrone_fhd_1080p'][lbl]['stages_ms']['fuse']['p50_ms']}ms", flush=True)
                atomic_json(summary_p, state)

        # UAVDT 540p Elastic-K streaming
        if uav_imgs and r_e1_int8 and e2_b1 and e2_b2 and e2_b4:
            for k_mode in ("k2", "k4", "elastic"):
                lbl = f"uavdt_{k_mode}_{prec_tag}_c020"
                state["uavdt_stream_540p"][lbl] = _bench_tiled(uav_imgs, r_e1_int8, {1: e2_b1, 2: e2_b2, 4: e2_b4}, k_mode, 0.20, lbl, repeats=1)
                print(f"[e2e UAVDT] {lbl:30s}: avg_k={state['uavdt_stream_540p'][lbl]['avg_k']} total={state['uavdt_stream_540p'][lbl]['stages_ms']['total']}", flush=True)
                atomic_json(summary_p, state)

        # 4K UHD 2160p scaling stress test
        if uhd_imgs and r_e1_int8 and e2_b4 and e2_b9 and prec_tag == "full_int8":
            for lbl, r1, rmap, km in (
                ("uhd_bitscale_k2_full_int8", r_e1_int8, {2: e2_b2} if e2_b2 else {4: e2_b4}, "k2"),
                ("uhd_bitscale_k4_full_int8", r_e1_int8, {4: e2_b4}, "k4"),
                ("uhd_sahi_3x3_full_int8", None, {9: e2_b9}, "sahi"),
            ):
                state["uhd_4k_2160p"][lbl] = _bench_tiled(uhd_imgs, r1, rmap, km, 0.20, lbl, repeats=2)
                print(f"[e2e 4K] {lbl:30s}: total={state['uhd_4k_2160p'][lbl]['stages_ms']['total']}", flush=True)
                atomic_json(summary_p, state)

        del e2_b1, e2_b2, e2_b4, e2_b9
        torch.cuda.empty_cache()

    # 4K UHD Native P2@2560 FP16 single-pass apples-to-apples E2E reference
    del r_e1_int8
    torch.cuda.empty_cache()
    r_nat_2560 = _load("native_p2_2560_fp16")
    if uhd_imgs and r_nat_2560:
        state["uhd_4k_2160p"]["uhd_native_p2_2560_fp16"] = _bench_single(uhd_imgs, r_nat_2560, 2560, 0.20, "uhd_nat2560_fp16", repeats=2)
        print(f"[e2e 4K] uhd_native_p2_2560_fp16        : total={state['uhd_4k_2160p']['uhd_native_p2_2560_fp16']['stages_ms']['total']}", flush=True)
        atomic_json(summary_p, state)
    del r_nat_2560
    torch.cuda.empty_cache()

    print(f"=== ORIN NX E2E SUITE COMPLETE -> {summary_p} ===", flush=True)
    return state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("kernels", "e2e", "all"), default="all")
    ap.add_argument("--onnx-dir", type=Path, default=Path.home() / "bitscale_orin_bench" / "onnx")
    ap.add_argument("--eng-dir", type=Path, default=Path.home() / "bitscale_orin_bench" / "engines")
    ap.add_argument("--sample-dir", type=Path, default=Path.home() / "bitscale_orin_bench" / "samples")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "bitscale_orin_bench" / "outputs")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--duration", type=int, default=12)
    args = ap.parse_args()

    if args.phase in ("kernels", "all"):
        run_trtexec_kernel_suite(args.onnx_dir, args.eng_dir, args.out_dir, iters=args.iters, duration_s=args.duration)
    if args.phase in ("e2e", "all"):
        run_e2e_suite(args.eng_dir, args.sample_dir, args.out_dir)


if __name__ == "__main__":
    main()
