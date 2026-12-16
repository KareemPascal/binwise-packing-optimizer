"""Compare every solver on standard instance classes: python benchmark.py

* uniform: integer sizes in 20..100, capacity 150 (Falkenauer's "u" class).
* triplets: sizes built so the optimum is exactly three items per completely
  full bin, capacity 1000 (Falkenauer's "t" class). Hard for greedy methods.

Writes results/benchmark.json and results/benchmark.png.
"""
from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from binwise import (GeneticConfig, best_fit_decreasing, first_fit_decreasing, lower_bound,
                     solve_exact, solve_genetic, validate)
from binwise.original import original_backtracking, original_genetic
from binwise.plot import draw

RESULTS = Path(__file__).parent / "results"
INSTANCES = 10
EXACT_LIMIT = 10.0


def uniform(n: int, rng: random.Random) -> tuple[list[int], int]:
    return [rng.randint(20, 100) for _ in range(n)], 150


def triplets(n: int, rng: random.Random) -> tuple[list[int], int]:
    items = []
    for _ in range(n // 3):
        a = rng.randint(380, 490)
        b = rng.randint(250, (1000 - a) // 2)
        items += [a, b, 1000 - a - b]
    rng.shuffle(items)
    return items, 1000


def timed(solver):
    start = time.perf_counter()
    result = solver()
    return result, time.perf_counter() - start


def main() -> None:
    classes = [("uniform", uniform, n) for n in (30, 60, 120)] + [("triplets", triplets, n) for n in (30, 60, 120)]
    table = []
    for name, make, n in classes:
        runs: dict[str, list[tuple[int, float]]] = {}
        proven = 0
        for k in range(INSTANCES):
            items, capacity = make(n, random.Random(f"{name}-{n}-{k}"))
            bound = lower_bound(items, capacity)
            exact = solve_exact(items, capacity, EXACT_LIMIT)
            proven += exact.optimal
            solvers = {
                # More generations cannot change this result (see the tests), only slow it down.
                "original GA": lambda: original_genetic(items, capacity, seed=k, generations=1),
                "FFD": lambda: first_fit_decreasing(items, capacity),
                "BFD": lambda: best_fit_decreasing(items, capacity),
                "grouping GA": lambda: solve_genetic(items, capacity, GeneticConfig(seed=k)).packing,
            }
            runs.setdefault("exact", []).append((len(exact.packing) - bound, exact.seconds))
            assert validate(exact.packing, items, capacity)
            for label, solver in solvers.items():
                packing, seconds = timed(solver)
                assert validate(packing, items, capacity), label
                runs.setdefault(label, []).append((len(packing) - bound, seconds))
        row = {"class": name, "items": n, "exact_proven_optimal": f"{proven}/{INSTANCES}"}
        for label, values in runs.items():
            row[label] = {
                "mean_extra_bins": statistics.mean(v for v, _ in values),
                "at_lower_bound": sum(v == 0 for v, _ in values),
                "mean_seconds": round(statistics.mean(s for _, s in values), 4),
            }
        del row["original GA"]["mean_seconds"]      # shortened run, so not comparable
        table.append(row)
        print(json.dumps(row), flush=True)

    # How far does the original, unpruned backtracking get in a minute?
    scaling = []
    for n in (8, 10, 12, 14, 16):
        items, capacity = uniform(n, random.Random(n))
        (_, finished), old = timed(lambda: original_backtracking(items, capacity, 60))
        new = solve_exact(items, capacity)
        scaling.append({"items": n, "original_seconds": round(old, 4), "original_finished": finished,
                        "exact_seconds": round(new.seconds, 5), "nodes": new.nodes})
        print(json.dumps(scaling[-1]))

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "benchmark.json").write_text(json.dumps(
        {"instances_per_class": INSTANCES, "exact_time_limit_s": EXACT_LIMIT,
         "classes": table, "backtracking_scaling": scaling}, indent=2) + "\n")
    plot(table)


def plot(table) -> None:
    labels = ["original GA", "FFD", "grouping GA", "exact"]
    colors = ["#b8bcc4", "#7fa7c9", "#e07b39", "#2f5d8a"]
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    width = 0.2
    for j, (label, color) in enumerate(zip(labels, colors)):
        values = [row[label]["mean_extra_bins"] for row in table]
        bars = ax.bar([i + (j - 1.5) * width for i in range(len(table))], values, width, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(range(len(table)), [f"{r['class']}\nn={r['items']}" for r in table])
    ax.set_ylabel("Mean bins above the lower bound")
    ax.set_title("Lower is better; 0 means every packing was proven optimal", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(RESULTS / "benchmark.png", dpi=150)

    items, capacity = triplets(24, random.Random(5))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    old, new = original_genetic(items, capacity, 0, generations=1), solve_genetic(items, capacity, GeneticConfig(seed=0)).packing
    draw(axes[0], old, capacity, f"Original GA: {len(old)} bins")
    draw(axes[1], new, capacity, f"Grouping GA: {len(new)} bins")
    fig.savefig(RESULTS / "packing.png", dpi=150)


if __name__ == "__main__":
    main()
