"""experiment.py — стенд A*: интерактивное меню + CLI."""
from __future__ import annotations

import argparse
import os
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from terrain import TerrainConfig, TerrainGrid
from pathfinding import PROFILES, make_cost_fn, a_star, compute_metrics


# ── Параметры (меняются из меню) ───────────────────────────────────
PARAMS = {
    "rows": 60,
    "cols": 60,
    "max_elevation": 30.0,
    "forest_density": 0.15,
    "start": (10, 5),
    "goal": (50, 55),
    "base_seed": 1000,
    "n_seeds": 10,
    "exaggeration": 15,
    "path_lift_frac": 0.05,
    "smooth_passes": 2,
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


# ── Утилиты ────────────────────────────────────────────────────────
def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def pause():
    input("\nНажмите Enter для продолжения...")


# ── Ядро: прогон профиля ───────────────────────────────────────────
def run_profile(terrain, start, goal, profile_name, height_fn):
    cost_fn = make_cost_fn(height_fn)
    path, expanded, _ = a_star(terrain, start, goal, cost_fn,
                                heuristic="manhattan")
    if path is None:
        return None
    metrics = compute_metrics(terrain, start, path, cost_fn)
    metrics["expanded"] = expanded
    return {"name": profile_name, "path": path, "metrics": metrics}


def _make_terrain(seed: int) -> TerrainGrid:
    rng = random.Random(seed)
    cfg = TerrainConfig(
        rows=PARAMS["rows"],
        cols=PARAMS["cols"],
        max_elevation_m=PARAMS["max_elevation"],
        forest_density=PARAMS["forest_density"],
    )
    return TerrainGrid(rng, cfg)


# ── Одиночный прогон ───────────────────────────────────────────────
def run_single(seed: int | None = None, save_plot: bool = True,
               out_dir: Path | None = None):
    if seed is None:
        seed = PARAMS["base_seed"]
    if out_dir is None:
        out_dir = Path(".")
    out_dir.mkdir(parents=True, exist_ok=True)

    terrain = _make_terrain(seed)
    start = PARAMS["start"]
    goal = PARAMS["goal"]

    results = []
    for name, hfn in PROFILES.items():
        res = run_profile(terrain, start, goal, name, hfn)
        if res is None:
            print(f"  ⚠ {name}: путь не найден")
            continue
        results.append(res)

    print(f"\n=== Одиночный прогон, сид={seed} ===")
    print(f"Старт={start}  Цель={goal}  "
          f"Сетка={PARAMS['rows']}×{PARAMS['cols']}\n")
    print(f"{'Профиль':<24} {'Длина':>6} {'Вверх(м)':>10} {'Вниз(м)':>10} "
          f"{'МаксΔh(м)':>10} {'Лес':>5} {'Раскр.':>7} {'Цена':>10}")
    print("-" * 89)
    for res in results:
        m = res["metrics"]
        print(f"{profile_label(res['name']):<24} "
              f"{m['length_cells']:>6} "
              f"{m['elev_gain_m']:>10.1f} "
              f"{m['elev_loss_m']:>10.1f} "
              f"{m['max_slope_m']:>10.2f} "
              f"{m['forest_cells']:>5} "
              f"{m['expanded']:>7} "
              f"{m['own_cost']:>10.2f}")

    if save_plot and results:
        plot_paths_3d(terrain, results, start, goal,
                      out_dir / f"paths_seed_{seed}.png")


# ── Серия прогонов ─────────────────────────────────────────────────
def run_series(n_seeds: int | None = None, base_seed: int | None = None):
    if n_seeds is None:
        n_seeds = PARAMS["n_seeds"]
    if base_seed is None:
        base_seed = PARAMS["base_seed"]

    print(f"\n=== Серия: {n_seeds} сидов "
          f"({base_seed}..{base_seed + n_seeds - 1}) ===\n")

    per_seed = []
    for i in range(n_seeds):
        seed = base_seed + i
        print(f"  сид {seed}...", end=" ", flush=True)
        terrain = _make_terrain(seed)
        start = PARAMS["start"]
        goal = PARAMS["goal"]
        for name, hfn in PROFILES.items():
            res = run_profile(terrain, start, goal, name, hfn)
            if res is None:
                continue
            row = {"seed": seed, "profile": name}
            row.update(res["metrics"])
            per_seed.append(row)
        print("ок")

    if not per_seed:
        print("\n⚠ Нет успешных прогонов.")
        return

    print(f"\n{'Сид':>5} {'Профиль':<24} {'Длина':>6} {'Вверх(м)':>10} "
          f"{'Вниз(м)':>10} {'МаксΔh(м)':>10} {'Лес':>5}")
    print("-" * 76)
    for row in per_seed:
        print(f"{row['seed']:>5} "
              f"{profile_label(row['profile']):<24} "
              f"{row['length_cells']:>6} "
              f"{row['elev_gain_m']:>10.1f} "
              f"{row['elev_loss_m']:>10.1f} "
              f"{row['max_slope_m']:>10.2f} "
              f"{row['forest_cells']:>5}")

    print(f"\n=== Сводка (среднее по {n_seeds} сидам) ===\n")
    print(f"{'Профиль':<24} {'Длина':>6} {'Вверх(м)':>10} "
          f"{'Вниз(м)':>10} {'МаксΔh(м)':>10} {'Лес':>5}")
    print("-" * 76)
    for name in PROFILES:
        rows = [r for r in per_seed if r["profile"] == name]
        if not rows:
            continue
        print(f"{profile_label(name):<24} "
              f"{statistics.mean(r['length_cells'] for r in rows):>6.1f} "
              f"{statistics.mean(r['elev_gain_m'] for r in rows):>10.1f} "
              f"{statistics.mean(r['elev_loss_m'] for r in rows):>10.1f} "
              f"{statistics.mean(r['max_slope_m'] for r in rows):>10.2f} "
              f"{statistics.mean(r['forest_cells'] for r in rows):>5.1f}")


# ── 3D-визуализация ────────────────────────────────────────────────
def plot_paths_3d(terrain, results, start, goal, save_path):
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection="3d")

    x = np.arange(0, terrain.cols)
    y = np.arange(0, terrain.rows)
    X, Y = np.meshgrid(x, y)
    Z = terrain.elevation

    Z_draw = Z.copy()
    for _ in range(PARAMS["smooth_passes"]):
        Z_draw = (Z_draw
                  + np.roll(Z_draw, 1, 0) + np.roll(Z_draw, -1, 0)
                  + np.roll(Z_draw, 1, 1) + np.roll(Z_draw, -1, 1)) / 5.0

    max_z = terrain.cfg.max_elevation_m
    cell_m = 50.0
    z_ratio = (max_z * PARAMS["exaggeration"]) / (terrain.cols * cell_m)

    ax.plot_surface(
        X, Y, Z_draw,
        cmap="terrain", alpha=0.55,
        linewidth=0, antialiased=True,
        rcount=30, ccount=30,
        zorder=1,
    )

    forest_mask = terrain.cover > 0
    if forest_mask.any():
        fr, fc = np.where(forest_mask)
        fz = Z[fr, fc]
        ax.scatter(fc, fr, fz, c="darkgreen", marker="s", s=12,
                   alpha=0.45, label="Лес", zorder=2)

    path_lift = max_z * PARAMS["path_lift_frac"]
    colors = ["gray", "blue", "cyan", "orange", "red"]
    for res, color in zip(results, colors):
        full = [start] + res["path"]
        rows = [p[0] for p in full]
        cols = [p[1] for p in full]
        zs = [terrain.elevation[r, c] + path_lift for r, c in full]
        ax.plot(cols, rows, zs, color=color, linewidth=2.5,
                label=profile_label(res["name"]), zorder=10)

    sr, sc = start
    gr, gc = goal
    ax.scatter([sc], [sr], [terrain.elevation[sr, sc] + path_lift * 2],
               c="black", marker="o", s=120, label="Старт", zorder=11)
    ax.scatter([gc], [gr], [terrain.elevation[gr, gc] + path_lift * 2],
               c="yellow", marker="*", s=250,
               edgecolors="black", label="Цель", zorder=11)

    ax.set_zlim(0, max_z)
    ax.set_box_aspect((1, 1, z_ratio))

    ax.set_xlabel("X (клетки)")
    ax.set_ylabel("Y (клетки)")
    ax.set_zlabel("Высота (м)")
    ax.legend(loc="upper left", fontsize=9)
    ax.view_init(elev=35, azim=-60)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    print(f"\n📸 График сохранён: {save_path}")
    plt.close(fig)


# ── Меню: показать параметры ───────────────────────────────────────
def menu_show_params():
    clear_screen()
    print("=" * 54)
    print("⚙️  ТЕКУЩИЕ ПАРАМЕТРЫ СТЕНДА".center(54))
    print("=" * 54)
    print(f"Сетка:              {PARAMS['rows']} × {PARAMS['cols']} клеток")
    print(f"Макс. высота:       {PARAMS['max_elevation']} м")
    print(f"Плотность леса:     {PARAMS['forest_density']}")
    print(f"Старт:              {PARAMS['start']}")
    print(f"Цель:               {PARAMS['goal']}")
    print("-" * 54)
    print(f"Базовый сид:        {PARAMS['base_seed']}")
    print(f"Число сидов (серия):{PARAMS['n_seeds']}")
    print("-" * 54)
    print(f"Верт. преувеличение:{PARAMS['exaggeration']}")
    print(f"Подъём линии пути:  {PARAMS['path_lift_frac']}")
    print(f"Сглаживание Z:      {PARAMS['smooth_passes']} проходов")
    print("=" * 54)
    pause()


# ── Меню: изменить параметры ───────────────────────────────────────
def menu_change_params():
    while True:
        clear_screen()
        print("=" * 54)
        print("✏️  ИЗМЕНЕНИЕ ПАРАМЕТРОВ".center(54))
        print("=" * 54)
        print("1.  Размер сетки (rows × cols)")
        print("2.  Макс. высота (м)")
        print("3.  Плотность леса (0.0–1.0)")
        print("4.  Старт (row, col)")
        print("5.  Цель (row, col)")
        print("6.  Базовый сид")
        print("7.  Число сидов (серия)")
        print("8.  Верт. преувеличение (3D)")
        print("9.  Подъём линии пути (3D)")
        print("10. Сглаживание Z (проходы)")
        print("0.  Назад в главное меню")
        print("=" * 54)

        choice = input("Выберите пункт: ").strip()

        if choice == "0":
            break

        try:
            if choice == "1":
                r = int(input("rows (например 60): "))
                c = int(input("cols (например 60): "))
                if r < 5 or c < 5:
                    print("Слишком маленькая сетка (мин. 5×5).")
                else:
                    PARAMS["rows"] = r
                    PARAMS["cols"] = c
            elif choice == "2":
                v = float(input("Макс. высота, м: "))
                PARAMS["max_elevation"] = v
            elif choice == "3":
                v = float(input("Плотность леса (0..1): "))
                if 0.0 <= v <= 1.0:
                    PARAMS["forest_density"] = v
                else:
                    print("Вне диапазона [0; 1].")
            elif choice == "4":
                r = int(input("Старт row: "))
                c = int(input("Старт col: "))
                PARAMS["start"] = (r, c)
            elif choice == "5":
                r = int(input("Цель row: "))
                c = int(input("Цель col: "))
                PARAMS["goal"] = (r, c)
            elif choice == "6":
                PARAMS["base_seed"] = int(input("Базовый сид: "))
            elif choice == "7":
                v = int(input("Число сидов: "))
                if v >= 1:
                    PARAMS["n_seeds"] = v
                else:
                    print("Минимум 1.")
            elif choice == "8":
                PARAMS["exaggeration"] = float(input("Верт. преувеличение: "))
            elif choice == "9":
                PARAMS["path_lift_frac"] = float(input("Подъём линии (доля): "))
            elif choice == "10":
                PARAMS["smooth_passes"] = int(input("Проходов сглаживания: "))
            else:
                print("Неверный выбор.")
                pause()
                continue
        except ValueError:
            print("Ошибка: введите число.")
            pause()
            continue

        print("✓ Изменено.")
        pause()


# ── Меню: одиночный прогон ─────────────────────────────────────────
def menu_run_single():
    clear_screen()
    print("=" * 54)
    print("ОДИНОЧНЫЙ ПРОГОН".center(54))
    print("=" * 54)
    seed_str = input(f"Сид (Enter — {PARAMS['base_seed']}): ").strip()
    seed = int(seed_str) if seed_str else PARAMS["base_seed"]

    print(f"\nЗапуск: seed={seed}, "
          f"сетка {PARAMS['rows']}×{PARAMS['cols']}, "
          f"старт {PARAMS['start']}, цель {PARAMS['goal']}\n")
    run_single(seed=seed, save_plot=True)
    pause()


# ── Меню: серия ────────────────────────────────────────────────────
def menu_run_series():
    clear_screen()
    print("=" * 54)
    print("СЕРИЯ ПРОГОНОВ".center(54))
    print("=" * 54)
    n_str = input(f"Число сидов (Enter — {PARAMS['n_seeds']}): ").strip()
    n = int(n_str) if n_str else PARAMS["n_seeds"]
    b_str = input(f"Базовый сид (Enter — {PARAMS['base_seed']}): ").strip()
    b = int(b_str) if b_str else PARAMS["base_seed"]

    print(f"\nЗапуск: {n} сидов, base={b}, "
          f"сетка {PARAMS['rows']}×{PARAMS['cols']}\n")
    run_series(n_seeds=n, base_seed=b)
    pause()


# ── Главное меню ───────────────────────────────────────────────────
def menu_main():
    while True:
        clear_screen()
        print("╔" + "═" * 52 + "╗")
        print("║" + "СТЕНД A*: ИССЛЕДОВАНИЕ ПРОФИЛЕЙ".center(52) + "║")
        print("╠" + "═" * 52 + "╣")
        print("║ 1. Показать текущие параметры                      ║")
        print("║ 2. Изменить параметры                              ║")
        print("║ 3. Одиночный прогон (таблица + 3D-график)          ║")
        print("║ 4. Серия прогонов (таблица + сводка)               ║")
        print("║ 0. Выход                                           ║")
        print("╚" + "═" * 52 + "╝")

        choice = input("\nВыберите действие: ").strip()

        if choice == "1":
            menu_show_params()
        elif choice == "2":
            menu_change_params()
        elif choice == "3":
            menu_run_single()
        elif choice == "4":
            menu_run_series()
        elif choice == "0":
            print("Выход.")
            sys.exit(0)
        else:
            print("Неверный ввод.")
            pause()


# ── CLI (опционально, если запускать с аргументами) ────────────────
def _cli_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single", "series"],
                        default="single")
    parser.add_argument("--seed", type=int, default=PARAMS["base_seed"])
    parser.add_argument("--seeds", type=int, default=PARAMS["n_seeds"])
    parser.add_argument("--out", default=".")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    if args.mode == "single":
        run_single(seed=args.seed, save_plot=not args.no_plot,
                   out_dir=Path(args.out))
    else:
        run_series(n_seeds=args.seeds, base_seed=PARAMS["base_seed"])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        _cli_main()
    else:
        menu_main()