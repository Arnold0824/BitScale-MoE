#!/usr/bin/env python3
"""Second-family Transformer (RT-DETR-L) H1 + FgCal-PTQ TensorRT 10.x benchmark.

Uses exact Ultralytics RT-DETR stretch resize (640x640) for BOTH calibration and dev_val eval
so TRT FP16 matches PyTorch best.pt (0.4633 vs 0.4622 mAP50).
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bitscale_moe.fgcal import build_foreground_mask
from bitscale_moe.fgcal_trt import DualHistStats, _eligible_conv_nodes, build_trt_qdq_engine, export_fgcal_qdq_onnx
from bitscale_moe.metrics import evaluate_detection_metrics, summarize_latencies
from bitscale_moe.trt_runtime import TrtEngineRunner
from phase0_probe import _load_yolo_gt


def _stretch_nchw(im: np.ndarray, imgsz: int = 640) -> np.ndarray:
    rs = cv2.resize(im, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(rs, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) * (1.0 / 255.0)


def _eval_rtdetr_stretch(eng: Path, val_paths: List[Path], lbl_dir: Path, imgsz: int = 640) -> Tuple[dict, dict]:
    r = TrtEngineRunner(eng)
    preds: Dict[int, np.ndarray] = {}
    gts: Dict[int, np.ndarray] = {}
    lats: List[float] = []
    for i, p in enumerate(val_paths):
        im = cv2.imread(str(p))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        gts[i] = _load_yolo_gt(lbl_dir / p.with_suffix(".txt").name, iw, ih)
        x = _stretch_nchw(im, imgsz)
        tx = torch.from_numpy(x).cuda()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o = r.infer_cuda(tx)[0]
        torch.cuda.synchronize()
        if i >= 20:
            lats.append((time.perf_counter() - t0) * 1000.0)
        arr = o.float().cpu().numpy()[0]
        cx, cy, w, h, sc, cid = arr[:, 0] * iw, arr[:, 1] * ih, arr[:, 2] * iw, arr[:, 3] * ih, arr[:, 4], np.round(arr[:, 5])
        x1 = np.clip(cx - 0.5 * w, 0.0, float(iw))
        y1 = np.clip(cy - 0.5 * h, 0.0, float(ih))
        x2 = np.clip(cx + 0.5 * w, 0.0, float(iw))
        y2 = np.clip(cy + 0.5 * h, 0.0, float(ih))
        preds[i] = np.stack([x1, y1, x2, y2, sc, cid], axis=1).astype(np.float32)
    m = evaluate_detection_metrics(preds, gts, 10)
    return {k: round(v, 5) for k, v in m.items()}, {k: round(v, 3) for k, v in summarize_latencies(lats).items()}


def _build_implicit_stretch(onnx_path: Path, eng_path: Path, calib_imgs: Sequence[Path], calib_cache: Path, kind: str, imgsz: int = 640) -> None:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise RuntimeError(f"TRT parse failed: {parser.get_error(0)}")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if builder.platform_has_fast_fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_flag(trt.BuilderFlag.INT8)

    base_cls = trt.IInt8EntropyCalibrator2 if kind == "entropy" else trt.IInt8MinMaxCalibrator

    class _StretchCal(base_cls):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            super().__init__()
            self.paths = list(calib_imgs)
            self.idx = 0
            self.buf = torch.empty((1, 3, imgsz, imgsz), dtype=torch.float32, device="cuda")

        def get_batch_size(self) -> int:
            return 1

        def get_batch(self, names):
            while self.idx < len(self.paths):
                im = cv2.imread(str(self.paths[self.idx]))
                self.idx += 1
                if im is not None:
                    self.buf.copy_(torch.from_numpy(_stretch_nchw(im, imgsz)))
                    torch.cuda.synchronize()
                    return [int(self.buf.data_ptr())]
            return None

        def read_calibration_cache(self):
            return calib_cache.read_bytes() if calib_cache.exists() else None

        def write_calibration_cache(self, cache):
            calib_cache.write_bytes(cache)

    cfg.int8_calibrator = _StretchCal()
    ser = builder.build_serialized_network(network, cfg)
    if ser is None:
        raise RuntimeError(f"TRT implicit INT8 build failed for {kind}")
    eng_path.write_bytes(ser)


def _collect_stretch_dual_hist(onnx_path: Path, calib_imgs: Sequence[Path], imgsz: int = 640) -> Dict[str, DualHistStats]:
    import onnxruntime as ort

    base = onnx.load(str(onnx_path))
    conv_nodes = _eligible_conv_nodes(base, exclude_keys=())
    act_names = sorted({n.input[0] for n in conv_nodes})
    inst = copy.deepcopy(base)
    existing = {o.name for o in inst.graph.output}
    for an in act_names:
        if an not in existing:
            inst.graph.output.append(helper.make_tensor_value_info(an, TensorProto.FLOAT, None))
    in_name = base.graph.input[0].name
    avail = ort.get_available_providers()
    ep = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(inst.SerializeToString(), providers=ep)
    stats = {an: DualHistStats(num_bins=2048) for an in act_names}

    def _load_boxes_stretch(ip: Path) -> List[Tuple[float, float, float, float]]:
        parts = list(ip.parts)
        idx = len(parts) - 1 - parts[::-1].index("images")
        lp = Path(*parts[:idx], "labels", *parts[idx + 1 :]).with_suffix(".txt")
        if not lp.exists():
            return []
        boxes = []
        for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            cols = ln.strip().split()
            if len(cols) >= 5:
                _, xc, yc, w, h = map(float, cols[:5])
                x1, x2 = max(0.0, xc - 0.5 * w), min(1.0, xc + 0.5 * w)
                y1, y2 = max(0.0, yc - 0.5 * h), min(1.0, yc + 0.5 * h)
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2, y2))
        return boxes

    for ip in calib_imgs:
        im = cv2.imread(str(ip))
        if im is None:
            continue
        outs = sess.run(act_names, {in_name: _stretch_nchw(im, imgsz)})
        for an, arr in zip(act_names, outs):
            stats[an].observe_max(float(np.max(np.abs(arr))))

    for ip in calib_imgs:
        im = cv2.imread(str(ip))
        if im is None:
            continue
        boxes = _load_boxes_stretch(ip)
        outs = sess.run(act_names, {in_name: _stretch_nchw(im, imgsz)})
        mcache: Dict[Tuple[int, int], np.ndarray] = {}
        for an, arr in zip(act_names, outs):
            if arr.ndim == 4:
                key = (arr.shape[-2], arr.shape[-1])
                mask = mcache.get(key)
                if mask is None:
                    mask = build_foreground_mask(key[0], key[1], boxes, sigma_scale=0.85)
                    mcache[key] = mask
                stats[an].accumulate(arr, mask)
    total_fg = sum(float(st.hist_fg.sum()) for st in stats.values() if st.hist_fg is not None)
    if total_fg <= 0.0:
        raise RuntimeError(
            "FgCal collected zero foreground weight across all RT-DETR-L calibration images — check label paths!"
        )
    return stats


def _save_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    eng_dir = ROOT / "engines" / "fgcal_trt"
    out_p = ROOT / "outputs" / "fgcal_trt" / "p1_rtdetr_l_stretch_summary.json"
    base_onnx = eng_dir / "p1_rtdetr_l_b1_640.onnx"
    fp16_eng = eng_dir / "p1_rtdetr_l_fp16.engine"
    calib_imgs = [Path(ln.strip()) for ln in (ROOT / "data" / "calibration" / "visdrone_calib_500.txt").read_text().splitlines() if ln.strip()][:200]
    assert all("/val/" not in str(p) and "/test/" not in str(p) for p in calib_imgs), "CALIB LEAKAGE!"
    val_paths = sorted((ROOT / "data" / "visdrone" / "images" / "val").glob("*.jpg"))
    lbl_dir = ROOT / "data" / "visdrone" / "labels" / "val"

    state: dict = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    state.update({"tag": "p1_rtdetr_l_stretch", "calib_count": len(calib_imgs), "preprocess": "stretch_640", "variants": state.get("variants", {})})

    # 1. FP16 anchor
    m, lat = _eval_rtdetr_stretch(fp16_eng, val_paths, lbl_dir)
    state["variants"]["fp16"] = {"engine_mb": round(fp16_eng.stat().st_size / 1e6, 2), "metrics": m, "latency_ms": lat}
    print(f"  [fp16                 ] mAP50={m['mAP50']:.4f} mAP50_95={m['mAP50_95']:.4f} AP50_vt={m['AP50_vt']:.4f} AP50_t={m['AP50_t']:.4f} p50={lat['p50_ms']:.2f}ms")
    _save_json(out_p, state)

    # 2. Implicit INT8 Entropy & MinMax (exact stretch calibration)
    for kind in ("entropy", "minmax"):
        lbl = f"trt_implicit_{kind}"
        eg = eng_dir / f"p1_rtdetr_l_str_{lbl}.engine"
        cal = eng_dir / f"p1_rtdetr_l_str_{lbl}.calib"
        t0 = time.perf_counter()
        if not eg.exists():
            _build_implicit_stretch(base_onnx, eg, calib_imgs, cal, kind)
        m, lat = _eval_rtdetr_stretch(eg, val_paths, lbl_dir)
        state["variants"][lbl] = {"engine_mb": round(eg.stat().st_size / 1e6, 2), "build_s": round(time.perf_counter() - t0, 1), "metrics": m, "latency_ms": lat}
        print(f"  [{lbl:21s}] mAP50={m['mAP50']:.4f} mAP50_95={m['mAP50_95']:.4f} AP50_vt={m['AP50_vt']:.4f} AP50_t={m['AP50_t']:.4f} p50={lat['p50_ms']:.2f}ms")
        _save_json(out_p, state)

    # 3. Explicit Q/DQ Conv-level calibration comparison (keeps Attention MatMuls in FP16 automatically!)
    from bitscale_moe.fgcal_trt import load_dual_hist_stats, save_dual_hist_stats

    stats_cache = eng_dir / "p1_rtdetr_l_stretch_dual_hist_200.npz"
    if stats_cache.exists():
        stats = load_dual_hist_stats(stats_cache)
        print(f"[fgcal] Loaded cached RT-DETR-L stretch dual histograms ({len(stats)} tensors) from {stats_cache}")
    else:
        print(f"[fgcal] Collecting stretch dual histograms for RT-DETR-L over {len(calib_imgs)} train images...")
        t0 = time.perf_counter()
        stats = _collect_stretch_dual_hist(base_onnx, calib_imgs)
        save_dual_hist_stats(stats, stats_cache)
        print(f"[fgcal] Collected & cached {len(stats)} activation histograms in {time.perf_counter() - t0:.1f}s")

    for method in ("minmax", "kld", "mse", "fgcal_kld", "fgcal_mse"):
        lbl = f"qdq_{method}"
        ox = eng_dir / f"p1_rtdetr_l_str_{lbl}.onnx"
        eg = eng_dir / f"p1_rtdetr_l_str_{lbl}.engine"
        rep = export_fgcal_qdq_onnx(base_onnx, ox, stats, method=method, fg_importance=0.85, exclude_keys=())
        t0 = time.perf_counter()
        build_trt_qdq_engine(ox, eg, workspace_gb=4)
        m, lat = _eval_rtdetr_stretch(eg, val_paths, lbl_dir)
        state["variants"][lbl] = {"engine_mb": round(eg.stat().st_size / 1e6, 2), "q_convs": rep["quantized_convs"], "total_convs": rep["total_convs"], "metrics": m, "latency_ms": lat}
        print(f"  [{lbl:21s}] ({rep['quantized_convs']:3d}/{rep['total_convs']:3d}) mAP50={m['mAP50']:.4f} mAP50_95={m['mAP50_95']:.4f} AP50_vt={m['AP50_vt']:.4f} AP50_t={m['AP50_t']:.4f} p50={lat['p50_ms']:.2f}ms")
        _save_json(out_p, state)

    print(f"=== RT-DETR-L STRETCH PTQ BENCHMARK DONE -> {out_p} ===")


if __name__ == "__main__":
    main()
