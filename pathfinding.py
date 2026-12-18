"""pathfinding.py — A* с параметризуемыми cost-функциями и метриками."""
from __future__ import annotations

import heapq
import math

# Штраф за въезд в лес — как в основном проекте.
FOREST_PENALTY = 2.0

# 8 направлений (диагонали — стоимость 1.0, как в main).
DIRECTIONS_8 = [(-1, 0), (1, 0), (0, -1), (0, 1),
                (-1, -1), (-1, 1), (1, -1), (1, 1)]


# ── Эвристики ──────────────────────────────────────────────────────
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


HEURISTICS = {
    "manhattan": manhattan,
    "chebyshev": lambda a, b: max(abs(a[0] - b[0]), abs(a[1] - b[1])),
    "euclidean": lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1]),
}


# ── Профили штрафа за высоту ───────────────────────────────────────
# Функция получает Δh (в метрах, > 0 — вверх, < 0 — вниз),
# возвращает добавку к базовой стоимости шага (1.0).
# Штраф за лес применяется отдельно, ко всем профилям одинаково.
PROFILES = {
    "P0_no_height":       lambda dh: 0.0,
    "P1_sym_linear_1.0":  lambda dh: 1.0 * abs(dh),
    "P2_sym_linear_0.5":  lambda dh: 0.5 * abs(dh),
    "P3_asym_linear":     lambda dh: (1.0 if dh > 0 else 0.3) * abs(dh),
    "P4_asym_quad":       lambda dh: (1.5 if dh > 0 else 0.8) * (dh * dh),
}


def make_cost_fn(height_penalty_fn, forest_penalty=FOREST_PENALTY):
    """Собрать cost_fn: 1.0 + height_penalty(Δh) + (forest_penalty if лес)."""
    def cost_fn(terrain, r, c, nr, nc):
        dh = terrain.elevation[nr, nc] - terrain.elevation[r, c]
        cost = 1.0 + height_penalty_fn(dh)
        if terrain.cover[nr, nc] > 0:
            cost += forest_penalty
        return cost
    return cost_fn


# ── A* ─────────────────────────────────────────────────────────────
def a_star(terrain, start, goal, cost_fn, heuristic="manhattan"):
    """
    Возвращает (path, expanded, total_cost).
      path     — список клеток ПОСЛЕ start, включая goal;
                 пустой список, если start == goal; None, если путь не найден.
      expanded — сколько узлов достали из очереди.
      total_cost — суммарная стоимость найденного пути.
    """
    rows, cols = terrain.rows, terrain.cols
    h_fn = HEURISTICS[heuristic] if isinstance(heuristic, str) else heuristic

    open_set = [(h_fn(start, goal), 0.0, start)]
    g_score = {start: 0.0}
    came_from = {}
    expanded = 0

    while open_set:
        _, g, current = heapq.heappop(open_set)
        # устаревшая запись — пропускаем
        if g > g_score.get(current, float("inf")):
            continue
        expanded += 1

        if current == goal:
            return _reconstruct(came_from, current), expanded, g_score[goal]

        r, c = current
        for dr, dc in DIRECTIONS_8:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            step = cost_fn(terrain, r, c, nr, nc)
            tentative = g + step
            if tentative < g_score.get((nr, nc), float("inf")):
                g_score[(nr, nc)] = tentative
                came_from[(nr, nc)] = current
                f = tentative + h_fn((nr, nc), goal)
                heapq.heappush(open_set, (f, tentative, (nr, nc)))

    return None, expanded, float("inf")


def _reconstruct(came_from, current):
    path = []
    while current in came_from:
        path.append(current)
        current = came_from[current]
    path.reverse()
    return path


# ── Метрики ────────────────────────────────────────────────────────
def compute_metrics(terrain, start, path, cost_fn):
    full = [start] + path
    length = len(path)
    gain = 0.0
    loss = 0.0
    max_slope = 0.0
    forest = 0
    total_cost = 0.0

    for i in range(1, len(full)):
        r0, c0 = full[i - 1]
        r1, c1 = full[i]
        dh = terrain.elevation[r1, c1] - terrain.elevation[r0, c0]
        if dh > 0:
            gain += dh
        else:
            loss += abs(dh)
        max_slope = max(max_slope, abs(dh))
        if terrain.cover[r1, c1] > 0:
            forest += 1
        total_cost += cost_fn(terrain, r0, c0, r1, c1)

    return {
        "length_cells": length,
        "elev_gain_m": gain,
        "elev_loss_m": loss,
        "max_slope_m": max_slope,
        "forest_cells": forest,
        "own_cost": total_cost,
    }

PROFILE_LABELS_RU = {
    "P0_no_height":      "P0: без штрафа",
    "P1_sym_linear_1.0": "P1: симм.лин 1.0",
    "P2_sym_linear_0.5": "P2: симм.лин 0.5",
    "P3_asym_linear":    "P3: асимм.лин",
    "P4_asym_quad":      "P4: асимм.квадр",
}

def profile_label(name: str) -> str:
    return PROFILE_LABELS_RU.get(name, name)