"""End-to-end per-stage timing profiler and Jetson Orin NX tegrastats parser."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional

import numpy as np

from .metrics import summarize_latencies


PIPELINE_STAGES = ("preprocess", "e1_scout", "route", "crop_pack", "e2_tiny", "fuse", "total")


class StageTimer:
    """Collect real wall-clock timings (ms) per pipeline stage, with optional CUDA sync."""

    def __init__(self, cuda_sync: bool = False) -> None:
        self.cuda_sync = cuda_sync
        self.records: Dict[str, List[float]] = defaultdict(list)

    def _sync(self) -> None:
        if self.cuda_sync:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                pass

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        self._sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.records[name].append(dt_ms)

    def summary(self) -> Dict[str, Dict[str, float]]:
        return {k: summarize_latencies(v) for k, v in self.records.items()}


_VDD_IN_RE = re.compile(r"\bVDD_IN\s+(\d+)mW(?:/(\d+)mW)?")
_VDD_GPU_RE = re.compile(r"\bVDD_CPU_GPU_CV\s+(\d+)mW(?:/(\d+)mW)?")
_VDD_SOC_RE = re.compile(r"\bVDD_SOC\s+(\d+)mW(?:/(\d+)mW)?")
_RAM_RE = re.compile(r"\bRAM\s+(\d+)/(\d+)MB")
_GR3D_RE = re.compile(r"\bGR3D_FREQ\s+(\d+)%")
_GPU_TEMP_RE = re.compile(r"\bGPU@([0-9.]+)C|\bgpu@([0-9.]+)C", re.I)


def parse_tegrastats_line(line: str) -> Optional[Dict[str, float]]:
    """Parse one Jetson Orin NX `tegrastats` line into watts, utilization, RAM, and temp."""
    row: Dict[str, float] = {}
    if m := _VDD_IN_RE.search(line):
        row["vdd_in_w"] = int(m.group(1)) / 1000.0
    if m := _VDD_GPU_RE.search(line):
        row["vdd_cpu_gpu_cv_w"] = int(m.group(1)) / 1000.0
    if m := _VDD_SOC_RE.search(line):
        row["vdd_soc_w"] = int(m.group(1)) / 1000.0
    if m := _RAM_RE.search(line):
        row["ram_used_mb"] = float(m.group(1))
        row["ram_total_mb"] = float(m.group(2))
    if m := _GR3D_RE.search(line):
        row["gpu_util_pct"] = float(m.group(1))
    if m := _GPU_TEMP_RE.search(line):
        val = m.group(1) or m.group(2)
        row["gpu_temp_c"] = float(val)
    return row if row else None


def summarize_tegrastats_log(text: str) -> Dict[str, float]:
    rows = [r for ln in text.splitlines() if (r := parse_tegrastats_line(ln)) is not None]
    if not rows:
        return {"samples": 0}
    out: Dict[str, float] = {"samples": float(len(rows))}
    keys = set().union(*[r.keys() for r in rows])
    for k in sorted(keys):
        vals = np.array([r[k] for r in rows if k in r], dtype=np.float64)
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_max"] = float(np.max(vals))
    return out
