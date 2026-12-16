"""The first version of both algorithms, kept only as a benchmark baseline.

``original_genetic`` has a bug worth measuring: its crossover pools the items
of both parents, so every child contains each item twice and needs about twice
as many bins. Children can never win, and the result is simply the best of the
random packings it started with.
"""
from __future__ import annotations

import random
import time

from .core import Packing, first_fit


def original_backtracking(items: list[int], capacity: int, time_limit: float) -> tuple[Packing | None, bool]:
    """Plain backtracking without any pruning. Returns (packing, finished)."""
    deadline = time.perf_counter() + time_limit
    best: Packing | None = None
    calls = 0

    def go(bins: Packing, i: int) -> None:
        nonlocal best, calls
        calls += 1
        if calls % 1024 == 0 and time.perf_counter() > deadline:
            raise TimeoutError
        if i == len(items):
            if best is None or len(bins) < len(best):
                best = [list(b) for b in bins]
            return
        for b in bins:
            if sum(b) + items[i] <= capacity:
                b.append(items[i])
                go(bins, i + 1)
                b.pop()
        bins.append([items[i]])
        go(bins, i + 1)
        bins.pop()

    try:
        go([], 0)
        return best, True
    except TimeoutError:
        return best, False


def original_crossover(a: Packing, b: Packing, capacity: int, rng: random.Random) -> Packing:
    pooled = [item for group in a + b for item in group]
    rng.shuffle(pooled)
    return first_fit(pooled, capacity)


def original_genetic(items: list[int], capacity: int, seed: int,
                     population_size: int = 100, generations: int = 200) -> Packing:
    rng = random.Random(seed)

    def shuffled() -> Packing:
        order = list(items)
        rng.shuffle(order)
        return first_fit(order, capacity)

    population = [shuffled() for _ in range(population_size)]
    for _ in range(generations):
        population.sort(key=len)
        following = population[:10]
        while len(following) < population_size:
            following.append(original_crossover(*rng.sample(population[:50], 2), capacity, rng))
        population = following
    return min(population, key=len)
