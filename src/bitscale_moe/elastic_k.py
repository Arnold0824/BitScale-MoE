"""Test-Time Elastic-K online budget controller (zero-backprop EMA + hysteresis)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class ElasticKConfig:
    levels: Tuple[int, ...] = (0, 1, 2, 4)
    ema_alpha: float = 0.30
    thresholds: Tuple[float, ...] = (0.12, 0.30, 0.55)
    hysteresis: float = 0.04
    min_dwell_frames: int = 5

    def __post_init__(self) -> None:
        if len(self.levels) != len(self.thresholds) + 1:
            raise ValueError(
                f"Expected len(levels) == len(thresholds) + 1, got {len(self.levels)} vs {len(self.thresholds)}"
            )
        if list(self.levels) != sorted(self.levels):
            raise ValueError("levels must be sorted ascending")
        if list(self.thresholds) != sorted(self.thresholds):
            raise ValueError("thresholds must be sorted ascending")


class ElasticKController:
    """Stateful EMA + hysteresis scheduler mapping per-frame complexity in [0, 1] to K_t."""

    def __init__(self, cfg: ElasticKConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._ema: float | None = None
        self._level_idx: int = min(1, len(self.cfg.levels) - 1)
        self._dwell: int = 0

    @property
    def current_k(self) -> int:
        return self.cfg.levels[self._level_idx]

    @property
    def ema_signal(self) -> float:
        return 0.0 if self._ema is None else self._ema

    def step(self, complexity_signal: float) -> int:
        s = float(max(0.0, min(1.0, complexity_signal)))
        if self._ema is None:
            self._ema = s
        else:
            a = self.cfg.ema_alpha
            self._ema = (1.0 - a) * self._ema + a * s

        self._dwell += 1
        if self._dwell < self.cfg.min_dwell_frames:
            return self.current_k

        # Upgrade requires crossing threshold + hysteresis/2; downgrade below threshold - hysteresis/2
        half = 0.5 * self.cfg.hysteresis
        idx = self._level_idx
        while idx < len(self.cfg.thresholds) and self._ema >= self.cfg.thresholds[idx] + half:
            idx += 1
        while idx > 0 and self._ema < self.cfg.thresholds[idx - 1] - half:
            idx -= 1

        if idx != self._level_idx:
            self._level_idx = idx
            self._dwell = 0
        return self.current_k
