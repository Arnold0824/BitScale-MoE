"""Coarse spatial tile grid generation, static-batch packing, and inverse coordinate mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class TileSpec:
    index: int
    row: int
    col: int
    x1: int
    y1: int
    x2: int
    y2: int
    img_w: int
    img_h: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def on_left_border(self) -> bool:
        return self.x1 <= 0

    @property
    def on_top_border(self) -> bool:
        return self.y1 <= 0

    @property
    def on_right_border(self) -> bool:
        return self.x2 >= self.img_w

    @property
    def on_bottom_border(self) -> bool:
        return self.y2 >= self.img_h


def _axis_spans(length: int, count: int, overlap: float) -> List[Tuple[int, int]]:
    if count <= 0:
        raise ValueError(f"Grid count must be >= 1, got {count}")
    if not (0.0 <= overlap < 0.5):
        raise ValueError(f"Overlap must be in [0, 0.5), got {overlap}")
    if count == 1:
        return [(0, length)]
    # Solve: span * (count - (count - 1) * overlap) = length
    span = int(round(length / (count - (count - 1) * overlap)))
    span = max(1, min(span, length))
    if span == length:
        return [(0, length)] * count
    step = (length - span) / float(count - 1)
    spans: List[Tuple[int, int]] = []
    for i in range(count):
        start = int(round(i * step))
        end = start + span
        if i == count - 1 or end > length:
            end = length
            start = length - span
        spans.append((start, end))
    return spans


def build_tile_grid(
    img_h: int,
    img_w: int,
    rows: int = 3,
    cols: int = 3,
    overlap: float = 0.15,
) -> List[TileSpec]:
    """Build an overlapping coarse grid that strictly covers [0, img_w] x [0, img_h]."""
    ys = _axis_spans(img_h, rows, overlap)
    xs = _axis_spans(img_w, cols, overlap)
    tiles: List[TileSpec] = []
    idx = 0
    for r, (y1, y2) in enumerate(ys):
        for c, (x1, x2) in enumerate(xs):
            tiles.append(TileSpec(idx, r, c, x1, y1, x2, y2, img_w=img_w, img_h=img_h))
            idx += 1
    return tiles


def extract_tile_batch(
    image: np.ndarray,
    tiles: Sequence[TileSpec],
    tile_indices: Sequence[int],
    out_size: int = 640,
    pad_to_k: int | None = None,
    pad_value: int = 114,
) -> Tuple[np.ndarray, List[Tuple[float, float, float, float]]]:
    """Crop selected tiles, letterbox to square out_size, and optionally pad to fixed batch K.

    Returns:
      batch: float/uint8 array [B, out_size, out_size, C] matching input dtype.
      meta: list of (scale, pad_x, pad_y, valid_flag) for exact inverse mapping.
    """
    selected = list(tile_indices)
    batch_k = pad_to_k if pad_to_k is not None else len(selected)
    if batch_k < len(selected):
        raise ValueError(f"pad_to_k={batch_k} < len(selected)={len(selected)}")
    c = image.shape[2] if image.ndim == 3 else 1
    shape = (batch_k, out_size, out_size, c) if image.ndim == 3 else (batch_k, out_size, out_size)
    batch = np.full(shape, pad_value, dtype=image.dtype)
    meta: List[Tuple[float, float, float, float]] = []

    for bi, ti in enumerate(selected):
        spec = tiles[ti]
        crop = image[spec.y1 : spec.y2, spec.x1 : spec.x2]
        ch, cw = crop.shape[:2]
        scale = min(out_size / max(cw, 1), out_size / max(ch, 1))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        px = (out_size - nw) // 2
        py = (out_size - nh) // 2
        batch[bi, py : py + nh, px : px + nw] = resized
        meta.append((scale, float(px), float(py), 1.0))

    while len(meta) < batch_k:
        meta.append((1.0, 0.0, 0.0, 0.0))
    return batch, meta


def map_boxes_to_global(
    boxes_xyxy: np.ndarray,
    spec: TileSpec,
    scale: float,
    pad_x: float,
    pad_y: float,
) -> np.ndarray:
    """Map predicted tile-letterboxed boxes [N, 4] back to global image coordinates."""
    if boxes_xyxy.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    out = boxes_xyxy.astype(np.float32).copy()
    inv = 1.0 / max(scale, 1e-6)
    out[:, [0, 2]] = (out[:, [0, 2]] - pad_x) * inv + spec.x1
    out[:, [1, 3]] = (out[:, [1, 3]] - pad_y) * inv + spec.y1
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], spec.x1, spec.x2)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], spec.y1, spec.y2)
    return out


def interior_edge_distance(box_xyxy: Sequence[float], spec: TileSpec) -> float:
    """Distance from box center to nearest non-image-border edge of its source tile."""
    cx = 0.5 * (box_xyxy[0] + box_xyxy[2])
    cy = 0.5 * (box_xyxy[1] + box_xyxy[3])
    dists: List[float] = []
    if not spec.on_left_border:
        dists.append(cx - spec.x1)
    if not spec.on_right_border:
        dists.append(spec.x2 - cx)
    if not spec.on_top_border:
        dists.append(cy - spec.y1)
    if not spec.on_bottom_border:
        dists.append(spec.y2 - cy)
    if not dists:
        return float(max(spec.width, spec.height))
    return float(max(0.0, min(dists)))
