"""terrain.py — генератор процедурной местности.

"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TerrainConfig:
    rows: int = 60
    cols: int = 60
    max_elevation_m: float = 30.0
    forest_density: float = 0.15


class TerrainGrid:
    def __init__(self, rng: random.Random, cfg: TerrainConfig | None = None):
        self.cfg = cfg or TerrainConfig()
        self.rows = self.cfg.rows
        self.cols = self.cfg.cols

        self.elevation = np.zeros((self.rows, self.cols), dtype=float)
        self.cover = np.zeros((self.rows, self.cols), dtype=float)
        self.concealment = np.zeros((self.rows, self.cols), dtype=float)
        self.trafficability = np.ones((self.rows, self.cols), dtype=float)

        self._generate(rng)

    def _generate(self, rng: random.Random):
        # 1. Высоты: шум + сглаживание 3×3, масштаб → [0, max_elevation_m]
        raw_noise = np.array(
            [[rng.random() for _ in range(self.cols)] for _ in range(self.rows)]
        )
        smoothed = np.zeros_like(raw_noise)
        for r in range(self.rows):
            for c in range(self.cols):
                r_min, r_max = max(0, r - 1), min(self.rows, r + 2)
                c_min, c_max = max(0, c - 1), min(self.cols, c + 2)
                smoothed[r, c] = np.mean(raw_noise[r_min:r_max, c_min:c_max])
        self.elevation = smoothed * self.cfg.max_elevation_m

        # 2. Леса: пятна-круги радиусом 2–5, вероятность клетки 0.8
        num_forests = int(self.rows * self.cols * self.cfg.forest_density / 10)
        for _ in range(num_forests):
            cr = rng.randint(2, self.rows - 3)
            cc = rng.randint(2, self.cols - 3)
            radius = rng.randint(2, 5)
            for r in range(max(0, cr - radius), min(self.rows, cr + radius + 1)):
                for c in range(max(0, cc - radius), min(self.cols, cc + radius + 1)):
                    if (r - cr) ** 2 + (c - cc) ** 2 <= radius ** 2:
                        if rng.random() < 0.8:
                            self.cover[r, c] = 0.5
                            self.concealment[r, c] = 0.8
                            self.trafficability[r, c] = 0.5

    def get_cover(self, pos: tuple[int, int]) -> float:
        return float(self.cover[pos[0], pos[1]])

    def get_concealment(self, pos: tuple[int, int]) -> float:
        return float(self.concealment[pos[0], pos[1]])