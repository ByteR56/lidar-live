"""Фильтрация скана лидара YDLIDAR T-mini Pro.

Пайплайн (все шаги переключаются):
  1. отсечение по дальности + маски секторов;
  2. медианный фильтр по соседям в угловом порядке;
  3. удаление выбросов методом k ближайших соседей (k-NN);
  4. временное накопление: медиана по последним N кадрам в угловых бинах.

Результат — точки (angle_deg, range_m), отсортированные по углу.
"""

from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class FilterConfig:
    range_min: float = 0.05
    range_max: float = 12.0

    use_median: bool = True
    median_window: int = 5

    use_knn: bool = True
    knn_k: int = 3
    knn_radius: float = 0.25

    use_temporal: bool = True
    temporal_frames: int = 5
    angular_bins: int = 360

    # [ [от, до], ... ] в градусах, сектора, которые игнорируются (стойки, рама)
    mask_sectors: list[list[float]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "FilterConfig":
        cfg = cls()
        for key, value in (data or {}).items():
            if not hasattr(cfg, key):
                continue
            current = getattr(cfg, key)
            try:
                if isinstance(current, bool):
                    setattr(cfg, key, bool(value))
                elif isinstance(current, int):
                    setattr(cfg, key, int(round(float(value))))
                elif isinstance(current, float):
                    setattr(cfg, key, float(value))
                elif key == "mask_sectors":
                    setattr(cfg, key, _normalize_sectors(value))
            except (TypeError, ValueError):
                pass
        # приводим к разумным пределам
        cfg.median_window = max(3, min(21, cfg.median_window | 1))
        cfg.knn_k = max(1, min(12, cfg.knn_k))
        cfg.knn_radius = max(0.02, min(2.0, cfg.knn_radius))
        cfg.temporal_frames = max(1, min(30, cfg.temporal_frames))
        cfg.angular_bins = max(90, min(1440, cfg.angular_bins))
        cfg.range_min = max(0.0, min(5.0, cfg.range_min))
        cfg.range_max = max(cfg.range_min + 0.5, min(30.0, cfg.range_max))
        return cfg

    def as_dict(self) -> dict:
        return {
            "range_min": self.range_min,
            "range_max": self.range_max,
            "use_median": self.use_median,
            "median_window": self.median_window,
            "use_knn": self.use_knn,
            "knn_k": self.knn_k,
            "knn_radius": self.knn_radius,
            "use_temporal": self.use_temporal,
            "temporal_frames": self.temporal_frames,
            "angular_bins": self.angular_bins,
            "mask_sectors": self.mask_sectors,
        }


def _normalize_sectors(value) -> list[list[float]]:
    out: list[list[float]] = []
    if not isinstance(value, (list, tuple)):
        return out
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        lo, hi = float(item[0]) % 360.0, float(item[1]) % 360.0
        out.append([lo, hi])
    return out


def _in_sectors(angles: np.ndarray, sectors: list[list[float]]) -> np.ndarray:
    hit = np.zeros(angles.shape, dtype=bool)
    for lo, hi in sectors:
        if lo <= hi:
            hit |= (angles >= lo) & (angles <= hi)
        else:  # сектор через 0
            hit |= (angles >= lo) | (angles <= hi)
    return hit


def _median_filter(ranges: np.ndarray, window: int) -> np.ndarray:
    """Медиана по соседям в порядке сортировки по углу (точки идут подряд)."""
    n = len(ranges)
    if n < 3 or window < 3:
        return ranges
    half = window // 2
    padded = np.pad(ranges, half, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.median(windows, axis=1)


def _knn_keep(points: np.ndarray, k: int, radius: float) -> np.ndarray:
    """Оставляем точки, у которых хотя бы k соседей ближе radius."""
    n = len(points)
    if n <= k:
        return np.ones(n, dtype=bool)
    sq = np.einsum("ij,ij->i", points, points)
    dist2 = sq[:, None] + sq[None, :] - 2.0 * (points @ points.T)
    np.fill_diagonal(dist2, np.inf)
    return (dist2 < radius * radius).sum(axis=1) >= k


class ScanFilter:
    def __init__(self, cfg: FilterConfig):
        self.cfg = cfg
        self._history: deque[np.ndarray] = deque(maxlen=max(1, cfg.temporal_frames))

    def inherit_history(self, other: "ScanFilter") -> None:
        """Не сбрасывать накопление при смене настроек (если сетка та же)."""
        if self.cfg.angular_bins == other.cfg.angular_bins:
            self._history = deque(other._history, maxlen=self._history.maxlen)

    def apply(self, angles: np.ndarray, ranges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        angles = np.mod(np.asarray(angles, dtype=float), 360.0)
        ranges = np.asarray(ranges, dtype=float)

        valid = np.isfinite(ranges) & (ranges >= cfg.range_min) & (ranges <= cfg.range_max)
        if cfg.mask_sectors:
            valid &= ~_in_sectors(angles, cfg.mask_sectors)

        a = angles[valid]
        r = ranges[valid]

        order = np.argsort(a)
        a, r = a[order], r[order]

        if cfg.use_median and len(r) >= 3:
            r = _median_filter(r, cfg.median_window)

        if cfg.use_knn and len(r) > cfg.knn_k:
            xy = np.column_stack((r * np.cos(np.radians(a)), r * np.sin(np.radians(a))))
            keep = _knn_keep(xy, cfg.knn_k, cfg.knn_radius)
            a, r = a[keep], r[keep]

        if cfg.use_temporal:
            self._history.append(self._to_bins(a, r))
            a, r = self._temporal()

        return a, r

    # ---------- временное накопление ----------

    def _to_bins(self, angles: np.ndarray, ranges: np.ndarray) -> np.ndarray:
        bins = self.cfg.angular_bins
        arr = np.full(bins, np.nan, dtype=float)
        if len(angles) == 0:
            return arr
        idx = np.floor(np.mod(angles, 360.0) / (360.0 / bins)).astype(int) % bins
        count = np.bincount(idx, minlength=bins)
        total = np.bincount(idx, weights=ranges, minlength=bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            arr = np.where(count > 0, total / np.maximum(count, 1), np.nan)
        return arr

    def _temporal(self) -> tuple[np.ndarray, np.ndarray]:
        bins = self.cfg.angular_bins
        stack = np.vstack(self._history)
        count = np.isfinite(stack).sum(axis=0)

        needed = 1 if self.cfg.temporal_frames == 1 else 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(stack, axis=0) if len(stack) > 1 else stack[0]

        mask = (count >= needed) & np.isfinite(med)
        step = 360.0 / bins
        angles = (np.arange(bins) + 0.5) * step
        return angles[mask], med[mask]
