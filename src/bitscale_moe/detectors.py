"""Unified Ultralytics YOLO26 / YOLO11 / YOLOv12 / RT-DETR adapter and ONNX export helper."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .fusion import Detection


def load_ultralytics_model(model_spec: str):
    """Load either YOLO (including yolo26n/s, yolo26n-p2, yolo11n, yolo12n) or RT-DETR."""
    name = Path(model_spec).name.lower()
    if "rtdetr" in name:
        from ultralytics import RTDETR

        return RTDETR(model_spec)
    from ultralytics import YOLO

    return YOLO(model_spec)


def predict_detections(
    model,
    images: np.ndarray | List[np.ndarray],
    imgsz: int = 640,
    conf: float = 0.03,
    device: str | int = 0,
    source: str = "e1",
    tile_indices: Optional[List[int]] = None,
    nms_free: bool = True,
) -> List[List[Detection]]:
    """Run batched inference and return standardized per-image Detection lists."""
    kwargs = dict(imgsz=imgsz, conf=conf, device=device, verbose=False)
    if nms_free:
        # YOLO26 native end-to-end head disables external NMS
        kwargs["end2end"] = True
    try:
        results = model.predict(images, **kwargs)
    except TypeError:
        kwargs.pop("end2end", None)
        results = model.predict(images, **kwargs)

    out: List[List[Detection]] = []
    for idx, res in enumerate(results):
        t_idx = tile_indices[idx] if tile_indices is not None else -1
        dets: List[Detection] = []
        boxes = getattr(res, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            clss = boxes.cls.detach().cpu().numpy().astype(int)
            for b, sc, cid in zip(xyxy, confs, clss):
                dets.append(
                    Detection(
                        x1=float(b[0]),
                        y1=float(b[1]),
                        x2=float(b[2]),
                        y2=float(b[3]),
                        score=float(sc),
                        cls_id=int(cid),
                        source=source,
                        tile_index=t_idx,
                    )
                )
        out.append(dets)
    return out


def export_static_onnx(
    weights_path: str | Path,
    imgsz: int = 640,
    batch: int = 1,
    opset: int = 17,
    nms: bool = False,
    simplify: bool = True,
) -> Path:
    """Export a fixed-shape ONNX graph suitable for TensorRT static engine compilation."""
    model = load_ultralytics_model(str(weights_path))
    out = model.export(
        format="onnx",
        imgsz=imgsz,
        batch=batch,
        opset=opset,
        dynamic=False,
        simplify=simplify,
        nms=nms,
    )
    return Path(str(out))
