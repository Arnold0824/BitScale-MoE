"""Self-contained static ONNX verification and TensorRT 10.x FP16/INT8 builder & runner."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from .fusion import Detection


FORBIDDEN_ONNX_OPS = {
    "DFT", "RFFT", "IRFFT", "FFT", "IFFT", "STFT",
    "DeformConv", "ModulatedDeformConv", "DCNv2", "DCNv3", "DCNv4",
    "AdaptiveAveragePool", "AdaptiveMaxPool",
}


def letterbox_bgr(
    image_bgr: np.ndarray,
    out_hw: Tuple[int, int] = (640, 640),
    pad_value: int = 114,
) -> Tuple[np.ndarray, float, float, float]:
    """Aspect-preserving YOLO-style letterbox. Returns (padded_bgr, scale, pad_x, pad_y)."""
    ih, iw = image_bgr.shape[:2]
    th, tw = out_hw
    scale = min(tw / max(iw, 1), th / max(ih, 1))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    px = (tw - nw) // 2
    py = (th - nh) // 2
    canvas = np.full((th, tw, 3), pad_value, dtype=np.uint8)
    canvas[py : py + nh, px : px + nw] = resized
    return canvas, float(scale), float(px), float(py)


def preprocess_bgr_to_nchw(
    image_bgr: np.ndarray,
    out_hw: Tuple[int, int] = (640, 640),
    pad_value: int = 114,
) -> Tuple[np.ndarray, float, float, float]:
    """Letterbox BGR image and return float32 RGB [1, 3, H, W] in [0, 1]."""
    canvas, sc, px, py = letterbox_bgr(image_bgr, out_hw=out_hw, pad_value=pad_value)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
    return rgb[None], sc, px, py


def export_ultralytics_static_onnx(
    weights_path: str | Path,
    onnx_out: Path,
    imgsz: int = 640,
    batch: int = 1,
    opset: int = 17,
    simplify: bool = True,
    nms: bool = False,
) -> dict:
    """Export a static-shape ONNX graph via Ultralytics and audit ops + shapes."""
    from .detectors import load_ultralytics_model

    onnx_out = Path(onnx_out)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    model = load_ultralytics_model(str(weights_path))
    exported = Path(
        str(
            model.export(
                format="onnx",
                imgsz=imgsz,
                batch=batch,
                opset=opset,
                dynamic=False,
                simplify=simplify,
                nms=nms,
            )
        )
    )
    if exported.resolve() != onnx_out.resolve():
        onnx_out.write_bytes(exported.read_bytes())
        try:
            exported.unlink()
        except OSError:
            pass

    om = onnx.load(str(onnx_out))
    onnx.checker.check_model(om)
    ops = {n.op_type for n in om.graph.node}
    bad = sorted(ops & FORBIDDEN_ONNX_OPS)
    if bad:
        raise RuntimeError(f"Forbidden TensorRT INT8 ops detected in {onnx_out}: {bad}")

    in_dims = [d.dim_value for d in om.graph.input[0].type.tensor_type.shape.dim]
    expected = [batch, 3, imgsz, imgsz]
    if in_dims != expected:
        raise RuntimeError(f"Expected static input {expected}, got {in_dims}")

    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy = np.random.default_rng(20261224).random(expected, dtype=np.float32)
    ort_outs = sess.run(None, {in_name: dummy})

    return {
        "onnx_path": str(onnx_out),
        "input_name": in_name,
        "input_shape": expected,
        "output_names": [o.name for o in om.graph.output],
        "output_shapes": [list(o.shape) for o in ort_outs],
        "num_nodes": len(om.graph.node),
        "forbidden_ops": bad,
        "unique_ops": sorted(ops),
    }


def _make_trt_calibrator(
    calibrator_kind: str,
    calib_images: Sequence[Path],
    in_shape: Tuple[int, int, int, int],
    cache_path: Path,
):
    import tensorrt as trt

    batch_size, _, h, w = in_shape
    kind = calibrator_kind.lower()
    if kind == "entropy":
        base_cls = trt.IInt8EntropyCalibrator2
    elif kind == "minmax":
        base_cls = trt.IInt8MinMaxCalibrator
    else:
        raise ValueError(f"Unsupported TRT calibrator kind: {calibrator_kind}")

    class _TorchCalibrator(base_cls):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            super().__init__()
            self.paths = list(calib_images)
            self.idx = 0
            self.buf = torch.empty((batch_size, 3, h, w), dtype=torch.float32, device="cuda")

        def get_batch_size(self) -> int:
            return batch_size

        def get_batch(self, names):
            if self.idx >= len(self.paths):
                return None
            batch_np = np.zeros((batch_size, 3, h, w), dtype=np.float32)
            filled = 0
            while filled < batch_size and self.idx < len(self.paths):
                img = cv2.imread(str(self.paths[self.idx]))
                self.idx += 1
                if img is None:
                    continue
                x, _, _, _ = preprocess_bgr_to_nchw(img, out_hw=(h, w))
                batch_np[filled] = x[0]
                filled += 1
            if filled == 0:
                return None
            # Pad partial tail batch deterministically with the last valid sample
            for fi in range(filled, batch_size):
                batch_np[fi] = batch_np[filled - 1]
            self.buf.copy_(torch.from_numpy(batch_np))
            torch.cuda.synchronize()
            return [int(self.buf.data_ptr())]

        def read_calibration_cache(self):
            return cache_path.read_bytes() if cache_path.exists() else None

        def write_calibration_cache(self, cache):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(cache)

    return _TorchCalibrator()


def build_trt_engine(
    onnx_path: Path,
    engine_path: Path,
    precision: str = "fp16",
    calib_images: Optional[Sequence[Path]] = None,
    calib_cache: Optional[Path] = None,
    calibrator: str = "entropy",
    workspace_gb: int = 4,
    fp16_name_keys: Optional[Sequence[str]] = None,
) -> Path:
    """Build TensorRT 10.x static engine (fp32 / fp16 / int8)."""
    import tensorrt as trt

    onnx_path = Path(onnx_path)
    engine_path = Path(engine_path)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    if not parser.parse(onnx_path.read_bytes()):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TRT ONNX parse failed for {onnx_path}:\n{errs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)

    prec = precision.lower()
    if prec in ("fp16", "int8") and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    if prec == "int8":
        if not builder.platform_has_fast_int8:
            raise RuntimeError("GPU does not report fast INT8 support.")
        if not calib_images:
            raise ValueError("INT8 build requires calib_images.")
        config.set_flag(trt.BuilderFlag.INT8)
        in_shape = tuple(int(d) for d in network.get_input(0).shape)
        cache_path = Path(calib_cache) if calib_cache else engine_path.with_suffix(f".{calibrator}.calib")
        config.int8_calibrator = _make_trt_calibrator(calibrator, calib_images, in_shape, cache_path)

        if fp16_name_keys:
            config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
            keys = tuple(k.lower() for k in fp16_name_keys)
            for li in range(network.num_layers):
                layer = network.get_layer(li)
                lname = (layer.name or "").lower()
                if any(k in lname for k in keys):
                    if layer.type in (
                        trt.LayerType.CONVOLUTION,
                        trt.LayerType.DECONVOLUTION,
                        trt.LayerType.MATRIX_MULTIPLY,
                        trt.LayerType.ELEMENTWISE,
                        trt.LayerType.POOLING,
                    ):
                        layer.precision = trt.DataType.HALF
                        for oi in range(layer.num_outputs):
                            if layer.get_output_type(oi) in (trt.DataType.FLOAT, trt.DataType.HALF, trt.DataType.INT8):
                                layer.set_output_type(oi, trt.DataType.HALF)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build {prec} engine for {onnx_path}")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(serialized)
    return engine_path


class TrtEngineRunner:
    """Zero-pycuda TensorRT 10.x runner backed by pre-allocated PyTorch CUDA tensors."""

    def __init__(self, engine_path: str | Path) -> None:
        import tensorrt as trt

        self.engine_path = Path(engine_path)
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        self.engine = self._runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TRT engine: {self.engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.input_name = ""
        self.output_names: List[str] = []
        self.tensors: dict[str, torch.Tensor] = {}

        for idx in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(idx)
            shape = tuple(int(d) for d in self.engine.get_tensor_shape(name))
            trt_dt = self.engine.get_tensor_dtype(name)
            dt = torch.float16 if trt_dt == trt.DataType.HALF else (
                torch.int32 if trt_dt == trt.DataType.INT32 else torch.float32
            )
            buf = torch.zeros(shape, dtype=dt, device="cuda")
            self.tensors[name] = buf
            self.context.set_tensor_address(name, int(buf.data_ptr()))
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_names.append(name)

        self.input_shape = tuple(self.tensors[self.input_name].shape)

    def infer_cuda(self, x_cuda: torch.Tensor) -> List[torch.Tensor]:
        in_buf = self.tensors[self.input_name]
        if tuple(x_cuda.shape) != tuple(in_buf.shape):
            raise ValueError(f"Expected input {tuple(in_buf.shape)}, got {tuple(x_cuda.shape)}")
        # Synchronize against caller's CUDA stream to avoid cross-stream read-before-write races
        caller_stream = torch.cuda.current_stream(x_cuda.device)
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(caller_stream)
            in_buf.copy_(x_cuda.to(dtype=in_buf.dtype, non_blocking=True))
            ok = self.context.execute_async_v3(self.stream.cuda_stream)
            if not ok:
                raise RuntimeError(f"TRT execute_async_v3 failed for {self.engine_path}")
        self.stream.synchronize()
        return [self.tensors[n] for n in self.output_names]

    def infer_numpy(self, x_np: np.ndarray) -> List[np.ndarray]:
        t = torch.from_numpy(x_np).cuda(non_blocking=False)
        outs = self.infer_cuda(t)
        return [o.float().cpu().numpy() for o in outs]


def _numpy_nms(boxes: np.ndarray, scores: np.ndarray, cls_ids: np.ndarray, iou_thresh: float = 0.70, max_det: int = 300) -> np.ndarray:
    """Class-aware greedy NMS returning indices."""
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    offsets = cls_ids.astype(np.float32) * 4096.0
    shifted = boxes + offsets[:, None]
    order = np.argsort(-scores)
    keep: List[int] = []
    areas = np.maximum(0.0, shifted[:, 2] - shifted[:, 0]) * np.maximum(0.0, shifted[:, 3] - shifted[:, 1])
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(shifted[i, 0], shifted[rest, 0])
        yy1 = np.maximum(shifted[i, 1], shifted[rest, 1])
        xx2 = np.minimum(shifted[i, 2], shifted[rest, 2])
        yy2 = np.minimum(shifted[i, 3], shifted[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-8)
        order = rest[iou <= iou_thresh]
    return np.asarray(keep, dtype=np.int64)


def decode_onnx_outputs_array(
    raw_out: np.ndarray,
    input_hw: Tuple[int, int],
    scale: float,
    pad_x: float,
    pad_y: float,
    orig_hw: Tuple[int, int],
    conf_thresh: float = 0.03,
    mode: str = "auto",
    nms_iou: float = 0.70,
    max_det: int = 300,
) -> np.ndarray:
    """Zero-object array decoder returning [N, 6] float32 (x1, y1, x2, y2, score, cls_id)."""
    arr = np.asarray(raw_out, dtype=np.float32)
    ih, iw = orig_hw
    th, tw = input_hw
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D per-image output, got shape {arr.shape}")

    if mode == "auto":
        if arr.shape[1] == 6:
            mode = "end2end"
        elif arr.shape[0] < arr.shape[1]:
            mode = "yolo_ch_first"
        else:
            mode = "rtdetr"

    if mode == "end2end":
        keep = arr[:, 4] >= conf_thresh
        sel = arr[keep]
        if sel.shape[0] == 0:
            return np.zeros((0, 6), dtype=np.float32)
        box4 = sel[:, :4].copy()
        if float(np.max(np.abs(box4))) <= 1.5 and bool(np.any(box4[:, 2] < box4[:, 0])):
            cx, cy, w, h = box4[:, 0] * tw, box4[:, 1] * th, box4[:, 2] * tw, box4[:, 3] * th
            xyxy = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=1)
        else:
            xyxy = box4
        scores = sel[:, 4]
        cls_ids = np.rint(sel[:, 5]).astype(np.float32)
    elif mode == "rtdetr":
        cx, cy, w, h = arr[:, 0] * tw, arr[:, 1] * th, arr[:, 2] * tw, arr[:, 3] * th
        cls_scores = arr[:, 4:]
        if cls_scores.max() > 1.0 or cls_scores.min() < 0.0:
            cls_scores = 1.0 / (1.0 + np.exp(-np.clip(cls_scores, -40.0, 40.0)))
        cls_i = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(cls_scores.shape[0]), cls_i]
        keep = scores >= conf_thresh
        if not bool(np.any(keep)):
            return np.zeros((0, 6), dtype=np.float32)
        cx, cy, w, h = cx[keep], cy[keep], w[keep], h[keep]
        scores, cls_ids = scores[keep], cls_i[keep].astype(np.float32)
        xyxy = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=1)
    elif mode == "yolo_ch_first":
        mat = arr.T
        cls_scores = mat[:, 4:]
        cls_i = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(cls_scores.shape[0]), cls_i]
        keep = scores >= conf_thresh
        if not bool(np.any(keep)):
            return np.zeros((0, 6), dtype=np.float32)
        cx, cy, w, h = mat[keep, 0], mat[keep, 1], mat[keep, 2], mat[keep, 3]
        scores, cls_i = scores[keep], cls_i[keep]
        xyxy = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=1)
        keep_idx = _numpy_nms(xyxy, scores, cls_i, iou_thresh=nms_iou, max_det=max_det)
        xyxy, scores, cls_ids = xyxy[keep_idx], scores[keep_idx], cls_i[keep_idx].astype(np.float32)
    else:
        raise ValueError(f"Unknown decode mode: {mode}")

    inv = 1.0 / max(scale, 1e-6)
    xyxy[:, [0, 2]] = np.clip((xyxy[:, [0, 2]] - pad_x) * inv, 0.0, float(iw))
    xyxy[:, [1, 3]] = np.clip((xyxy[:, [1, 3]] - pad_y) * inv, 0.0, float(ih))

    order = np.argsort(-scores)[:max_det]
    out = np.empty((order.shape[0], 6), dtype=np.float32)
    out[:, :4] = xyxy[order]
    out[:, 4] = scores[order]
    out[:, 5] = cls_ids[order]
    return out


def decode_batch_raw_to_global_arrays(
    raw_batch: np.ndarray,
    tile_indices: Sequence[int],
    tiles,
    meta: Sequence[Tuple[float, float, float, float]],
    conf_thresh: float = 0.03,
    mode: str = "auto",
    input_hw: Tuple[int, int] = (640, 640),
    max_det: int = 300,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode a tile batch [B, ...] directly into global [N2, 6] boxes and [N2] tile indices."""
    arr_chunks: List[np.ndarray] = []
    ti_chunks: List[np.ndarray] = []
    th, tw = input_hw
    for bi, ti in enumerate(tile_indices):
        sc, px, py, valid = meta[bi]
        if valid <= 0:
            continue
        loc = decode_onnx_outputs_array(
            raw_batch[bi],
            input_hw=input_hw,
            scale=1.0,
            pad_x=0.0,
            pad_y=0.0,
            orig_hw=(th, tw),
            conf_thresh=conf_thresh,
            mode=mode,
            max_det=max_det,
        )
        if loc.shape[0] == 0:
            continue
        spec = tiles[ti]
        inv = 1.0 / max(sc, 1e-6)
        loc[:, [0, 2]] = np.clip((loc[:, [0, 2]] - px) * inv + spec.x1, spec.x1, spec.x2)
        loc[:, [1, 3]] = np.clip((loc[:, [1, 3]] - py) * inv + spec.y1, spec.y1, spec.y2)
        arr_chunks.append(loc)
        ti_chunks.append(np.full((loc.shape[0],), int(ti), dtype=np.int32))
    if not arr_chunks:
        return np.zeros((0, 6), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    if len(arr_chunks) == 1:
        return arr_chunks[0], ti_chunks[0]
    return np.concatenate(arr_chunks, axis=0), np.concatenate(ti_chunks, axis=0)


def decode_onnx_outputs_single(
    raw_out: np.ndarray,
    input_hw: Tuple[int, int],
    scale: float,
    pad_x: float,
    pad_y: float,
    orig_hw: Tuple[int, int],
    conf_thresh: float = 0.03,
    mode: str = "auto",
    source: str = "e1",
    tile_index: int = -1,
    nms_iou: float = 0.70,
    max_det: int = 300,
) -> List[Detection]:
    """Decode one image output [..., ...] from YOLO26 end2end / standard YOLO / RT-DETR into global Detections."""
    arr = decode_onnx_outputs_array(
        raw_out,
        input_hw=input_hw,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        orig_hw=orig_hw,
        conf_thresh=conf_thresh,
        mode=mode,
        nms_iou=nms_iou,
        max_det=max_det,
    )
    return [
        Detection(
            x1=float(arr[i, 0]),
            y1=float(arr[i, 1]),
            x2=float(arr[i, 2]),
            y2=float(arr[i, 3]),
            score=float(arr[i, 4]),
            cls_id=int(arr[i, 5]),
            source=source,
            tile_index=tile_index,
        )
        for i in range(arr.shape[0])
    ]


def decode_batch_raw_to_tile_boxes(
    raw_batch: np.ndarray,
    conf_thresh: float = 0.03,
    mode: str = "auto",
    input_hw: Tuple[int, int] = (640, 640),
    max_det: int = 300,
) -> List[List[Tuple[np.ndarray, float, int]]]:
    """Decode a batch [B, ...] into per-item list of (xyxy_in_tile_px, score, cls_id)."""
    results: List[List[Tuple[np.ndarray, float, int]]] = []
    th, tw = input_hw
    for bi in range(raw_batch.shape[0]):
        dets = decode_onnx_outputs_single(
            raw_batch[bi],
            input_hw=input_hw,
            scale=1.0,
            pad_x=0.0,
            pad_y=0.0,
            orig_hw=(th, tw),
            conf_thresh=conf_thresh,
            mode=mode,
            max_det=max_det,
        )
        results.append([(np.array([d.x1, d.y1, d.x2, d.y2], dtype=np.float32), d.score, d.cls_id) for d in dets])
    return results
