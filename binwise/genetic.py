"""Grouping genetic algorithm (after Falkenauer, 1996).

The unit of inheritance is a whole bin. A child takes well-filled bins from
one parent, inserts them into the other, and re-packs only the items that were
displaced. Good bins therefore survive from one generation to the next.
"""
from __future__ import annotations

import random
import time
from collections import Counter
from dataclasses import dataclass, field

from .core import Packing, check_instance, first_fit, lower_bound


@dataclass
class GeneticConfig:
    population: int = 60
    generations: int = 200
    elite: int = 4
    tournament: int = 3
    mutation_rate: float = 0.3
    seed: int | None = None


@dataclass
class GeneticResult:
    packing: Packing
    optimal: bool           # True if the result matches the lower bound
    generations: int        # generations actually run
    seconds: float
    history: list[int] = field(default_factory=list)   # fewest bins, per generation


def fitness(packing: Packing, capacity: int) -> float:
    """Mean squared bin fill, in (0, 1]. Higher is better.

    Counting bins alone gives the same score to nearly every packing, which
    leaves selection nothing to work with. Squaring the fill rewards one full
    and one nearly empty bin over two half-full ones, and the nearly empty bin
    is the one the next generation can eliminate.
    """
    return sum((sum(b) / capacity) ** 2 for b in packing) / len(packing)


def crossover(a: Packing, b: Packing, capacity: int, rng: random.Random) -> Packing:
    """Copy some of b's fuller bins into a, then repair what that displaced."""
    ranked = sorted(b, key=sum, reverse=True)
    pool = ranked[: max(1, len(ranked) // 2)]
    donated = [list(x) for x in rng.sample(pool, rng.randint(1, len(pool)))]

    duplicates = Counter(item for x in donated for item in x)
    kept: Packing = []
    displaced: list[int] = []
    for group in a:
        if any(duplicates[item] for item in group):
            for item in group:
                if duplicates[item]:
                    duplicates[item] -= 1      # already present in a donated bin
                else:
                    displaced.append(item)
        else:
            kept.append(list(group))
    return _repair(donated + kept, displaced, capacity)


def mutate(packing: Packing, capacity: int, rng: random.Random) -> Packing:
    """Dissolve the emptiest bin and a few random ones, then re-pack their items."""
    bins = sorted((list(b) for b in packing), key=sum)
    freed = bins.pop(0)
    for _ in range(min(len(bins), rng.randint(1, 3))):
        freed += bins.pop(rng.randrange(len(bins)))
    rng.shuffle(bins)
    return _repair(bins, freed, capacity)


def _repair(bins: Packing, loose: list[int], capacity: int) -> Packing:
    """Re-insert loose items, first trying to swap each for smaller packed ones.

    Replacing one or two packed items by a single larger one fills the bin
    further and leaves smaller, easier items to place.
    """
    loose = sorted(loose, reverse=True)
    for group in bins:
        space = capacity - sum(group)
        swap = _best_swap(group, loose, space)
        if swap:
            out, incoming = swap
            for item in out:
                group.remove(item)
            loose.remove(incoming)
            group.append(incoming)
            loose.extend(out)
    return first_fit(sorted(loose, reverse=True), capacity, bins)


def _best_swap(group: list[int], loose: list[int], space: int):
    """The (items out, item in) exchange that fills the group the most, if any."""
    best, best_gain = None, 0
    candidates = [(x,) for x in group]
    candidates += [(x, y) for i, x in enumerate(group) for y in group[i + 1:]]
    for out in candidates:
        size = sum(out)
        for incoming in loose:
            gain = incoming - size
            if best_gain < gain <= space:
                best, best_gain = (out, incoming), gain
    return best


def solve_genetic(items: list[int], capacity: int, config: GeneticConfig | None = None) -> GeneticResult:
    check_instance(items, capacity)
    cfg = config or GeneticConfig()
    start = time.perf_counter()
    if not items:
        return GeneticResult([], True, 0, 0.0, [])
    rng = random.Random(cfg.seed)
    bound = lower_bound(items, capacity)

    def random_packing() -> Packing:
        order = list(items)
        rng.shuffle(order)
        return first_fit(order, capacity)

    def score(p: Packing) -> tuple[int, float]:
        return (-len(p), fitness(p, capacity))     # fewer bins first, then fuller bins

    def pick() -> Packing:
        return max(rng.sample(population, min(cfg.tournament, len(population))), key=score)

    population = sorted((random_packing() for _ in range(cfg.population)), key=score, reverse=True)
    history = [len(population[0])]
    generation = 0
    while generation < cfg.generations and len(population[0]) > bound:
        generation += 1
        children = [[list(b) for b in p] for p in population[: cfg.elite]]
        while len(children) < cfg.population:
            child = crossover(pick(), pick(), capacity, rng)
            if rng.random() < cfg.mutation_rate:
                child = mutate(child, capacity, rng)
            children.append(child)
        population = sorted(children, key=score, reverse=True)
        history.append(len(population[0]))

    best = population[0]
    return GeneticResult(best, len(best) == bound, generation, time.perf_counter() - start, history)
