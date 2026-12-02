"""Симулятор лидара для отладки без железа.

Комната 14 x 10 м, коробка, наклонная стена и «человек», который ходит.
Шум, пропуски и выбросы — как у реального ToF-лидара.
"""

from __future__ import annotations

import time

import numpy as np


def _ray_segments(ux: np.ndarray, uy: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Пересечение лучей из начала координат с отрезком a-b. Возвращает t (или inf)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    denom = ux * dy - uy * dx
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (a[0] * dy - a[1] * dx) / denom
        s = ((t * ux - a[0]) * dx + (t * uy - a[1]) * dy) / (dx * dx + dy * dy)
    ok = (np.abs(denom) > 1e-9) & (t > 0) & (s >= 0.0) & (s <= 1.0)
    return np.where(ok, t, np.inf)


def _ray_circle(ux: np.ndarray, uy: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    proj = ux * cx + uy * cy
    disc = proj * proj - (cx * cx + cy * cy) + r * r
    with np.errstate(invalid="ignore"):
        t = proj - np.sqrt(disc)
    ok = (disc >= 0) & (t > 0)
    return np.where(ok, t, np.inf)


class SimLidar:
    def __init__(self, points_per_scan: int = 400, seed: int = 7):
        self.n = points_per_scan
        self.rng = np.random.default_rng(seed)
        self.t0 = time.perf_counter()

    def _scene(self, t: float):
        # комната: прямоугольник от (-7,-5) до (7,5)
        x0, y0, x1, y1 = -7.0, -5.0, 7.0, 5.0
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        segs = [(corners[i], corners[(i + 1) % 4]) for i in range(4)]

        # коробка
        box = [(1.4, -1.6), (2.7, -1.6), (2.7, 0.2), (1.4, 0.2)]
        segs += [(box[i], box[(i + 1) % 4]) for i in range(4)]

        # наклонная перегородка
        segs.append(((-4.2, -2.4), (-1.6, 2.2)))

        circles = []
        # «человек» ходит по восьмёрке
        px = 2.6 * np.cos(0.35 * t)
        py = 1.9 * np.sin(0.7 * t)
        circles.append((px, py, 0.28))
        return segs, circles

    def scan(self, t: float | None = None):
        if t is None:
            t = time.perf_counter() - self.t0
        step = 2.0 * np.pi / self.n
        angles = np.arange(self.n) * step + self.rng.normal(0.0, step * 0.12, self.n)
        ux, uy = np.cos(angles), np.sin(angles)

        dist = np.full(self.n, np.inf)
        segs, circles = self._scene(t)
        for a, b in segs:
            dist = np.minimum(dist, _ray_segments(ux, uy, np.array(a), np.array(b)))
        for cx, cy, r in circles:
            dist = np.minimum(dist, _ray_circle(ux, uy, cx, cy, r))

        # габарит и шум
        dist[dist > 12.0] = np.nan
        good = np.isfinite(dist)
        dist = dist * (1.0 + self.rng.normal(0.0, 0.004, self.n)) + self.rng.normal(0.0, 0.012, self.n)

        # пропуски (тёмные/блестящие поверхности)
        dist[self.rng.random(self.n) < 0.015] = np.nan
        # редкие выбросы
        spikes = self.rng.random(self.n) < 0.012
        dist[spikes] = self.rng.uniform(0.4, 11.5, spikes.sum())

        dist[~np.isfinite(dist) | (dist < 0.02)] = np.nan
        return np.degrees(angles) % 360.0, dist
