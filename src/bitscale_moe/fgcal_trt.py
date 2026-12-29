"""Real TensorRT 10.x Explicit Q/DQ ONNX builder powered by FgCal-PTQ & MP-INT8.

Zero custom CUDA plugins; zero val/test leakage (uses strictly train calibration images + train GT boxes).
Supports apples-to-apples histogram calibration across:
  - minmax, percentile, kld, mse, fgcal_mse, fgcal_kld
and selective mixed-precision FP16 protection (`mp_exclude_keys`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .fgcal import build_foreground_mask, build_saliency_foreground_mask
from .trt_runtime import letterbox_bgr


@dataclass
class DualHistStats:
    """Streaming constant-RAM foreground/background activation histogram."""

    num_bins: int = 2048
    vmax: float = 0.0
    hist_fg: np.ndarray | None = None
    hist_bg: np.ndarray | None = None
    n_fg_weight: float = 0.0
    n_bg_weight: float = 0.0

    def observe_max(self, abs_max: float) -> None:
        if abs_max > self.vmax:
            self.vmax = float(abs_max)

    def ensure_hists(self) -> None:
        if self.vmax <= 1e-8:
            self.vmax = 1e-6
        if self.hist_fg is None:
            self.hist_fg = np.zeros(self.num_bins, dtype=np.float64)
            self.hist_bg = np.zeros(self.num_bins, dtype=np.float64)

    def accumulate(self, arr_nchw: np.ndarray, fg_mask_hw: np.ndarray) -> None:
        self.ensure_hists()
        assert self.hist_fg is not None and self.hist_bg is not None
        x = np.abs(arr_nchw.astype(np.float32))
        if x.ndim == 4:
            # Broadcast [H, W] -> [N, C, H, W]
            fh, fw = x.shape[-2], x.shape[-1]
            if fg_mask_hw.shape != (fh, fw):
                m = cv2.resize(fg_mask_hw, (fw, fh), interpolation=cv2.INTER_LINEAR)
            else:
                m = fg_mask_hw
            w_fg = np.broadcast_to(m[None, None, :, :], x.shape).reshape(-1)
        else:
            w_fg = np.zeros(x.size, dtype=np.float32)
        vals = x.reshape(-1)
        w_fg = np.clip(w_fg, 0.0, 1.0)
        w_bg = 1.0 - w_fg
        h_fg, _ = np.histogram(vals, bins=self.num_bins, range=(0.0, self.vmax), weights=w_fg)
        h_bg, _ = np.histogram(vals, bins=self.num_bins, range=(0.0, self.vmax), weights=w_bg)
        self.hist_fg += h_fg
        self.hist_bg += h_bg
        self.n_fg_weight += float(w_fg.sum())
        self.n_bg_weight += float(w_bg.sum())


def _hist_kl_threshold(hist: np.ndarray, vmax: float, target_bins: int = 128) -> float:
    total = float(hist.sum())
    if total <= 0.0 or vmax <= 1e-8:
        return max(vmax, 1e-6)
    bins = hist.size
    edges = np.linspace(0.0, vmax, bins + 1)
    best_div = float("inf")
    best_alpha = vmax
    step = max(1, (bins - target_bins) // 64)
    for t in range(target_bins, bins + 1, step):
        # Reference distribution P includes clipped outlier mass at bin t-1
        ref = hist[:t].copy()
        ref[-1] += hist[t:].sum()
        rs = ref.sum()
        if rs <= 0.0:
            continue
        p = ref / rs
        # Quantized candidate Q is formed strictly from unclipped hist[:t] (so clipping hurts KL!)
        src_t = hist[:t]
        eidx = np.linspace(0, t, target_bins + 1)
        q_dist = np.zeros_like(ref)
        for bi in range(target_bins):
            s = int(np.floor(eidx[bi]))
            e = int(np.floor(eidx[bi + 1]))
            if e <= s:
                e = min(t, s + 1)
            seg = src_t[s:e]
            nz_mask = seg > 0
            nz = int(np.count_nonzero(nz_mask))
            if nz > 0:
                q_dist[s:e][nz_mask] = seg.sum() / nz
        # Small floor avoids log(0) and penalizes missing clipped tail mass honestly
        q_sum = q_dist.sum()
        if q_sum <= 0.0:
            continue
        q = q_dist / q_sum
        q = np.maximum(q, 1e-12)
        q /= q.sum()
        valid = p > 0.0
        div = float(np.sum(p[valid] * np.log(p[valid] / q[valid])))
        if div < best_div:
            best_div = div
            best_alpha = float(edges[t])
    return max(best_alpha, 1e-6)


def _hist_expected_mse(hist: np.ndarray, centers: np.ndarray, alpha: float) -> float:
    total = float(hist.sum())
    if total <= 0.0:
        return 0.0
    scale = max(alpha, 1e-8) / 127.0
    q = np.clip(np.round(centers / scale), 0.0, 127.0) * scale
    err = (centers - q) ** 2
    return float(np.sum(hist * err) / total)


def solve_alpha_from_dual_hist(
    st: DualHistStats,
    method: str,
    fg_importance: float = 0.85,
    percentile: float = 99.9,
    num_candidates: int = 48,
) -> float:
    """Solve symmetric INT8 clipping threshold alpha from accumulated FG/BG histograms."""
    vmax = max(st.vmax, 1e-6)
    m = method.lower()
    if m == "minmax" or st.hist_fg is None or st.hist_bg is None:
        return vmax
    h_all = st.hist_fg + st.hist_bg
    total = float(h_all.sum())
    if total <= 0.0:
        return vmax
    edges = np.linspace(0.0, vmax, st.num_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    if m == "percentile":
        cdf = np.cumsum(h_all) / total
        idx = int(np.searchsorted(cdf, percentile / 100.0))
        idx = min(max(idx, 1), st.num_bins)
        return max(float(edges[idx]), 1e-6)
    if m == "kld":
        return _hist_kl_threshold(h_all, vmax)
    if m == "fgcal_kld":
        fg_sum = float(st.hist_fg.sum())
        bg_sum = float(st.hist_bg.sum())
        if fg_sum <= 1e-6 or bg_sum <= 1e-6:
            return _hist_kl_threshold(h_all, vmax)
        # Re-balance FG vs BG probability mass so tiny foreground controls tail clipping
        h_mix = fg_importance * (st.hist_fg / fg_sum) + (1.0 - fg_importance) * (st.hist_bg / bg_sum)
        return _hist_kl_threshold(h_mix, vmax)
    if m in ("mse", "fgcal_mse"):
        fg_sum = float(st.hist_fg.sum())
        bg_sum = float(st.hist_bg.sum())
        best_obj = float("inf")
        best_alpha = vmax
        for cand in np.linspace(0.15 * vmax, vmax, num_candidates):
            if m == "mse" or fg_sum <= 1e-6 or bg_sum <= 1e-6:
                obj = _hist_expected_mse(h_all, centers, float(cand))
            else:
                e_fg = _hist_expected_mse(st.hist_fg, centers, float(cand))
                e_bg = _hist_expected_mse(st.hist_bg, centers, float(cand))
                obj = fg_importance * e_fg + (1.0 - fg_importance) * e_bg
            if obj < best_obj:
                best_obj = obj
                best_alpha = float(cand)
        return max(best_alpha, 1e-6)
    raise ValueError(f"Unknown FgCal method: {method}")


def _load_yolo_boxes_letterboxed(
    img_path: Path,
    orig_hw: Tuple[int, int],
    scale: float,
    pad_x: float,
    pad_y: float,
    out_hw: Tuple[int, int],
) -> List[Tuple[float, float, float, float]]:
    """Map YOLO train GT boxes into normalized letterboxed coordinates [0, 1] for FG mask."""
    parts = list(img_path.parts)
    try:
        idx = len(parts) - 1 - parts[::-1].index("images")
        lbl_path = Path(*parts[:idx], "labels", *parts[idx + 1 :]).with_suffix(".txt")
    except ValueError:
        return []
    if not lbl_path.exists():
        return []
    ih, iw = orig_hw
    th, tw = out_hw
    boxes: List[Tuple[float, float, float, float]] = []
    for ln in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        cols = ln.strip().split()
        if len(cols) < 5:
            continue
        _, xc, yc, w, h = map(float, cols[:5])
        x1 = ((xc - 0.5 * w) * iw * scale + pad_x) / tw
        y1 = ((yc - 0.5 * h) * ih * scale + pad_y) / th
        x2 = ((xc + 0.5 * w) * iw * scale + pad_x) / tw
        y2 = ((yc + 0.5 * h) * ih * scale + pad_y) / th
        x1, x2 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))
        y1, y2 = max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes


def _eligible_conv_nodes(model: onnx.ModelProto, exclude_keys: Sequence[str]) -> List[onnx.NodeProto]:
    init_names = {init.name for init in model.graph.initializer}
    keys = tuple(k.lower() for k in exclude_keys)
    nodes: List[onnx.NodeProto] = []
    for n in model.graph.node:
        if n.op_type != "Conv":
            continue
        if len(n.input) < 2 or n.input[1] not in init_names:
            continue
        nm = (n.name or "").lower()
        if keys and any(k in nm for k in keys):
            continue
        nodes.append(n)
    return nodes


def collect_dual_hist_stats(
    onnx_path: Path,
    calib_images: Sequence[Path],
    exclude_keys: Sequence[str] = (),
    num_bins: int = 2048,
    sigma_scale: float = 0.85,
    fg_mode: str = "gt",
    providers: Optional[Sequence[str]] = None,
) -> Dict[str, DualHistStats]:
    """Two-pass constant-RAM activation collector over real train calibration images.

    fg_mode:
      - "gt": soft Gaussian mask from train-split GT boxes (default).
      - "saliency": label-free Sobel+DoG tiny-structure saliency mask (zero labels required).
    """
    import onnxruntime as ort

    if fg_mode not in ("gt", "saliency"):
        raise ValueError(f"Unsupported fg_mode={fg_mode!r}; expected 'gt' or 'saliency'")

    base = onnx.load(str(onnx_path))
    conv_nodes = _eligible_conv_nodes(base, exclude_keys=exclude_keys)
    act_names = sorted({n.input[0] for n in conv_nodes})
    if not act_names:
        return {}

    inst = copy.deepcopy(base)
    existing_outs = {o.name for o in inst.graph.output}
    for an in act_names:
        if an not in existing_outs:
            inst.graph.output.append(helper.make_tensor_value_info(an, TensorProto.FLOAT, None))

    in_dims = [d.dim_value for d in base.graph.input[0].type.tensor_type.shape.dim]
    _, _, th, tw = in_dims
    in_name = base.graph.input[0].name

    avail = ort.get_available_providers()
    ep = list(providers) if providers else (["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"])
    sess = ort.InferenceSession(inst.SerializeToString(), providers=ep)

    stats: Dict[str, DualHistStats] = {an: DualHistStats(num_bins=num_bins) for an in act_names}

    # Stream lazily across 2 passes so even 1000 images stay constant low RAM.
    def _iter_inputs():
        for ip in calib_images:
            im = cv2.imread(str(ip))
            if im is None:
                continue
            ih, iw = im.shape[:2]
            canvas, sc, px, py = letterbox_bgr(im, out_hw=(th, tw))
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
            if fg_mode == "gt":
                boxes = _load_yolo_boxes_letterboxed(ip, (ih, iw), sc, px, py, (th, tw))
                yield rgb[None], boxes, None
            else:
                vx1, vy1 = int(round(px)), int(round(py))
                vx2, vy2 = int(round(px + iw * sc)), int(round(py + ih * sc))
                yield rgb[None], (canvas, (vx1, vy1, vx2, vy2)), "saliency"

    # Pass 1: exact abs_max per activation tensor
    for x, _, _ in _iter_inputs():
        outs = sess.run(act_names, {in_name: x})
        for an, arr in zip(act_names, outs):
            stats[an].observe_max(float(np.max(np.abs(arr))))

    # Pass 2: streaming FG/BG dual histograms
    fg_cache: Dict[Tuple[int, int, int], np.ndarray] = {}
    for img_idx, (x, fg_src, kind) in enumerate(_iter_inputs()):
        outs = sess.run(act_names, {in_name: x})
        for an, arr in zip(act_names, outs):
            if arr.ndim == 4:
                fh, fw = arr.shape[-2], arr.shape[-1]
                key = (img_idx, fh, fw)
                mask = fg_cache.get(key)
                if mask is None:
                    if kind == "saliency":
                        canvas_bgr, vrect = fg_src
                        mask = build_saliency_foreground_mask(canvas_bgr, fh, fw, valid_rect_xyxy=vrect)
                    else:
                        mask = build_foreground_mask(fh, fw, fg_src, sigma_scale=sigma_scale)
                    if len(fg_cache) < 256:
                        fg_cache[key] = mask
                stats[an].accumulate(arr, mask)
        fg_cache.clear()
    total_fg = sum(st.n_fg_weight for st in stats.values())
    if total_fg <= 0.0:
        raise RuntimeError(
            f"FgCal collected ZERO foreground weight (fg_mode={fg_mode}) across {len(calib_images)} calibration images! "
            "Check that calibration image paths preserve data/<ds>/images/train/ (do not .resolve() symlinks into raw dirs)."
        )
    return stats


def _insert_qdq_for_node_input(
    graph: onnx.GraphProto,
    node: onnx.NodeProto,
    input_idx: int,
    scale_arr: np.ndarray,
    axis: Optional[int],
    tag: str,
) -> None:
    orig_name = node.input[input_idx]
    q_scale_name = f"{tag}_scale"
    q_zp_name = f"{tag}_zp"
    q_out_name = f"{tag}_q"
    dq_out_name = f"{tag}_dq"

    sc_f32 = np.asarray(scale_arr, dtype=np.float32)
    sc_f32 = np.maximum(sc_f32, 1e-8)
    zp_i8 = np.zeros(sc_f32.shape, dtype=np.int8)

    graph.initializer.append(numpy_helper.from_array(sc_f32, name=q_scale_name))
    graph.initializer.append(numpy_helper.from_array(zp_i8, name=q_zp_name))

    attrs = {"axis": int(axis)} if axis is not None else {}
    q_node = helper.make_node("QuantizeLinear", [orig_name, q_scale_name, q_zp_name], [q_out_name], name=f"{tag}_Q", **attrs)
    dq_node = helper.make_node("DequantizeLinear", [q_out_name, q_scale_name, q_zp_name], [dq_out_name], name=f"{tag}_DQ", **attrs)

    node.input[input_idx] = dq_out_name
    # Insert Q -> DQ immediately before the consumer node in topological order
    idx = list(graph.node).index(node)
    graph.node.insert(idx, dq_node)
    graph.node.insert(idx, q_node)


def export_fgcal_qdq_onnx(
    base_onnx_path: Path,
    qdq_onnx_out: Path,
    stats: Dict[str, DualHistStats],
    method: str = "fgcal_mse",
    fg_importance: float = 0.85,
    exclude_keys: Sequence[str] = (),
    percentile: float = 99.9,
) -> Dict[str, object]:
    """Insert explicit symmetric INT8 Q/DQ pairs with solved FG-aware activation scales + per-channel weight scales."""
    model = onnx.load(str(base_onnx_path))
    init_map = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    conv_nodes = _eligible_conv_nodes(model, exclude_keys=exclude_keys)
    alphas: Dict[str, float] = {}

    for an, st in stats.items():
        alphas[an] = solve_alpha_from_dual_hist(st, method=method, fg_importance=fg_importance, percentile=percentile)

    quantized_convs = 0
    for ci, node in enumerate(conv_nodes):
        act_name = node.input[0]
        w_name = node.input[1]
        if act_name not in alphas or w_name not in init_map:
            continue
        w_arr = init_map[w_name].astype(np.float32)
        if w_arr.ndim != 4:
            continue
        act_scale = np.array(alphas[act_name] / 127.0, dtype=np.float32)
        # Per-channel symmetric weight quantization along output channels (axis=0)
        w_max = np.max(np.abs(w_arr), axis=(1, 2, 3))
        w_scale = np.maximum(w_max / 127.0, 1e-8).astype(np.float32)

        tag_base = f"fgcal_{ci}"
        _insert_qdq_for_node_input(model.graph, node, 0, act_scale, axis=None, tag=f"{tag_base}_act")
        _insert_qdq_for_node_input(model.graph, node, 1, w_scale, axis=0, tag=f"{tag_base}_w")
        quantized_convs += 1

    onnx.checker.check_model(model)
    qdq_onnx_out = Path(qdq_onnx_out)
    qdq_onnx_out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(qdq_onnx_out))
    return {
        "method": method,
        "fg_importance": fg_importance,
        "quantized_convs": quantized_convs,
        "total_convs": sum(1 for n in model.graph.node if n.op_type == "Conv"),
        "exclude_keys": list(exclude_keys),
        "qdq_onnx_path": str(qdq_onnx_out),
        "sample_alphas": {k: round(v, 5) for k, v in list(alphas.items())[:8]},
    }


def build_trt_qdq_engine(
    qdq_onnx_path: Path,
    engine_path: Path,
    workspace_gb: int = 4,
) -> Path:
    """Compile Explicit Q/DQ ONNX into TensorRT 10.x INT8+FP16 fused engine."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(qdq_onnx_path).read_bytes()):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TRT Q/DQ parse failed for {qdq_onnx_path}:\n{errs}")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    if builder.platform_has_fast_fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_flag(trt.BuilderFlag.INT8)
    ser = builder.build_serialized_network(network, cfg)
    if ser is None:
        raise RuntimeError(f"TensorRT failed to build Q/DQ engine for {qdq_onnx_path}")
    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(ser)
    return engine_path


def save_dual_hist_stats(stats: Dict[str, DualHistStats], path: Path) -> None:
    """Persist DualHistStats mapping to a compact compressed .npz cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    keys = sorted(stats.keys())
    arrays["__keys__"] = np.array(keys, dtype=object)
    for i, k in enumerate(keys):
        st = stats[k]
        st.ensure_hists()
        arrays[f"vmax_{i}"] = np.array([st.vmax], dtype=np.float64)
        arrays[f"hfg_{i}"] = np.asarray(st.hist_fg, dtype=np.float64)
        arrays[f"hbg_{i}"] = np.asarray(st.hist_bg, dtype=np.float64)
        arrays[f"meta_{i}"] = np.array([st.num_bins, st.n_fg_weight, st.n_bg_weight], dtype=np.float64)
    np.savez_compressed(path, **arrays)


def load_dual_hist_stats(path: Path) -> Dict[str, DualHistStats]:
    """Load DualHistStats mapping from a compressed .npz cache."""
    data = np.load(path, allow_pickle=True)
    keys = list(data["__keys__"])
    out: Dict[str, DualHistStats] = {}
    for i, k in enumerate(keys):
        meta = data[f"meta_{i}"]
        out[str(k)] = DualHistStats(
            num_bins=int(meta[0]),
            vmax=float(data[f"vmax_{i}"][0]),
            hist_fg=np.asarray(data[f"hfg_{i}"], dtype=np.float64),
            hist_bg=np.asarray(data[f"hbg_{i}"], dtype=np.float64),
            n_fg_weight=float(meta[1]),
            n_bg_weight=float(meta[2]),
        )
    return out
