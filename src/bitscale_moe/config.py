"""Dataclass configuration schema and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


@dataclass
class GridConfig:
    rows: int = 3
    cols: int = 3
    overlap: float = 0.15
    tile_size: int = 640
    scout_size: int = 640


@dataclass
class RouterCfg:
    alpha_density: float = 0.40
    beta_uncertainty: float = 0.35
    gamma_weak: float = 0.25
    small_area_ratio: float = 0.0025  # (~32x32 on 640x640 or scaled by frame area)
    conf_low: float = 0.03
    conf_high: float = 0.45
    conformal_threshold: float = 0.35
    min_score_threshold: float = 0.05
    k_max: int = 4
    k_default: int = 2


@dataclass
class ElasticCfg:
    levels: Tuple[int, ...] = (0, 1, 2, 4)
    ema_alpha: float = 0.30
    thresholds: Tuple[float, ...] = (0.12, 0.30, 0.55)
    hysteresis: float = 0.04
    min_dwell_frames: int = 5
    top_m_tiles: int = 2


@dataclass
class FusionCfg:
    ramp_margin_ratio: float = 0.12
    min_edge_weight: float = 0.25
    handoff_px: float = 32.0
    seam_iou_thresh: float = 0.55
    e1_tiny_penalty: float = 0.75
    e2_large_penalty: float = 0.80


@dataclass
class BitScaleConfig:
    project_name: str = "BitScale_MoE_TinyDet"
    seed: int = 20261224
    dataset_name: str = "visdrone"
    data_root: str = "./data/visdrone"
    e1_model: str = "yolo26n.yaml"
    e2_model: str = "yolo26n-p2.yaml"
    e1_precision: str = "int8"
    e2_precision: str = "fp16"
    num_classes: int = 10
    grid: GridConfig = field(default_factory=GridConfig)
    router: RouterCfg = field(default_factory=RouterCfg)
    elastic: ElasticCfg = field(default_factory=ElasticCfg)
    fusion: FusionCfg = field(default_factory=FusionCfg)
    extra: Dict[str, Any] = field(default_factory=dict)


def _merge_dataclass(cls: type, data: Dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid = {f.name: f for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    kwargs: Dict[str, Any] = {}
    for k, v in data.items():
        if k in valid:
            if isinstance(v, list) and "Tuple" in str(valid[k].type):
                kwargs[k] = tuple(v)
            else:
                kwargs[k] = v
    return cls(**kwargs)


def load_config(path: str | Path) -> BitScaleConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    known = {
        "project_name",
        "seed",
        "dataset_name",
        "data_root",
        "e1_model",
        "e2_model",
        "e1_precision",
        "e2_precision",
        "num_classes",
    }
    base_kwargs = {k: raw[k] for k in known if k in raw}
    extra = {k: v for k, v in raw.items() if k not in known | {"grid", "router", "elastic", "fusion"}}
    return BitScaleConfig(
        **base_kwargs,
        grid=_merge_dataclass(GridConfig, raw.get("grid")),
        router=_merge_dataclass(RouterCfg, raw.get("router")),
        elastic=_merge_dataclass(ElasticCfg, raw.get("elastic")),
        fusion=_merge_dataclass(FusionCfg, raw.get("fusion")),
        extra=extra,
    )
