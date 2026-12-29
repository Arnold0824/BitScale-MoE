"""BitScale-MoE: Budgeted Precision-and-Resolution Heterogeneous MoE for Real-Time Aerial Tiny-Object Detection."""

from .config import BitScaleConfig, load_config
from .elastic_k import ElasticKConfig, ElasticKController
from .fgcal import CalibrationResult, calibrate_activation, select_mixed_precision_layers
from .fusion import Detection, FusionConfig, coverage_aware_fuse, coverage_aware_fuse_arrays
from .routing import RouterConfig, calibrate_conformal_threshold, route_tiles
from .tiling import TileSpec, build_tile_grid, extract_tile_batch, map_boxes_to_global

__all__ = [
    "BitScaleConfig",
    "load_config",
    "TileSpec",
    "build_tile_grid",
    "extract_tile_batch",
    "map_boxes_to_global",
    "RouterConfig",
    "calibrate_conformal_threshold",
    "route_tiles",
    "ElasticKConfig",
    "ElasticKController",
    "Detection",
    "FusionConfig",
    "coverage_aware_fuse",
    "CalibrationResult",
    "calibrate_activation",
    "select_mixed_precision_layers",
]
