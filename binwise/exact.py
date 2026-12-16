"""Exact solver: backtracking over whole bins ("bin completion").

The first version placed one item at a time and tried every bin for it. This
one fills one bin at a time. The largest remaining item has to go somewhere,
so each step picks the set of items that shares its bin, and backtracks if the
remaining items then cannot be packed.
"""
from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from .core import Packing, best_fit_decreasing, check_instance, first_fit_decreasing, lower_bound


@dataclass
class ExactResult:
    packing: Packing
    optimal: bool       # True only if the packing is proven to use the fewest bins
    nodes: int          # candidate bins examined
    seconds: float


class _OutOfTime(Exception):
    pass


def solve_exact(items: list[int], capacity: int, time_limit: float = 10.0) -> ExactResult:
    """Pack ``items`` into the fewest bins.

    Tries to pack into k bins for k = lower bound, lower bound + 1, ... The
    first k that works is optimal, because every smaller k was ruled out. If
    k reaches the size of the best greedy packing, that packing is optimal.

    If ``time_limit`` runs out, the greedy packing is returned with
    ``optimal=False`` rather than being presented as the optimum.
    """
    check_instance(items, capacity)
    start = time.perf_counter()
    if not items:
        return ExactResult([], True, 0, 0.0)
    best = min(first_fit_decreasing(items, capacity), best_fit_decreasing(items, capacity), key=len)
    search = _Search(items, capacity, start + time_limit)
    optimal = True
    try:
        for k in range(lower_bound(items, capacity), len(best)):
            packing = search.pack_into(k)
            if packing is not None:
                best = packing
                break
    except _OutOfTime:
        optimal = False
    return ExactResult(best, optimal, search.nodes, time.perf_counter() - start)


class _Search:
    def __init__(self, items: list[int], capacity: int, deadline: float) -> None:
        counts = Counter(items)
        self.sizes = sorted(counts, reverse=True)
        self.left = [counts[size] for size in self.sizes]   # unpacked items of each size
        self.total = sum(items)
        self.capacity = capacity
        self.deadline = deadline
        self.nodes = 0

    def pack_into(self, k: int) -> Packing | None:
        """A packing into at most k bins, or None if there is none."""
        bins: Packing = []
        # Sets of leftover items already shown not to fit in the remaining bins.
        dead: set[tuple[int, ...]] = set()

        def search(waste: int) -> bool:
            """``waste`` is how much empty space the remaining bins may contain."""
            first = next((j for j, n in enumerate(self.left) if n), None)
            if first is None:
                return True
            state = tuple(self.left)
            if state in dead:
                return False
            self.left[first] -= 1
            bins.append([self.sizes[first]])
            for space in self._completions(bins[-1], first, self.capacity - self.sizes[first], waste):
                if search(waste - space):
                    return True
            bins.pop()
            self.left[first] += 1
            dead.add(state)
            return False

        return bins if search(k * self.capacity - self.total) else None

    def _completions(self, group: list[int], j: int, space: int, waste: int) -> Iterator[int]:
        """Extend ``group`` in every useful way, yielding the space left each time.

        Sets that leave room for another unpacked item are skipped: adding that
        item to this bin can never make the rest harder to pack.
        """
        self.nodes += 1
        if self.nodes % 1024 == 0 and time.perf_counter() > self.deadline:
            raise _OutOfTime
        if space <= waste and not any(n and size <= space for size, n in zip(self.sizes, self.left)):
            yield space
            return
        for i in range(j, len(self.sizes)):
            size = self.sizes[i]
            if self.left[i] and size <= space:
                self.left[i] -= 1
                group.append(size)
                yield from self._completions(group, i, space - size, waste)
                group.pop()
                self.left[i] += 1
