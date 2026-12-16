"""Shared building blocks: input checks, lower bounds and greedy heuristics.

A *packing* is a list of bins and a bin is a list of integer item sizes.
"""
from __future__ import annotations

from collections import Counter

Packing = list[list[int]]


def check_instance(items: list[int], capacity: int) -> None:
    """Raise ValueError if the instance cannot be packed at all."""
    if capacity <= 0:
        raise ValueError("Bin capacity must be a positive integer.")
    for item in items:
        if item <= 0:
            raise ValueError(f"Item sizes must be positive integers (got {item}).")
        if item > capacity:
            raise ValueError(f"Item size {item} is larger than the bin capacity {capacity}.")


def validate(packing: Packing, items: list[int], capacity: int) -> bool:
    """True if every item is packed exactly once and no bin is empty or overfull."""
    packed = Counter(item for b in packing for item in b)
    return packed == Counter(items) and all(0 < sum(b) <= capacity for b in packing)


def lower_bound(items: list[int], capacity: int) -> int:
    """Martello and Toth's L2 bound: no packing can use fewer bins than this.

    For each threshold k, items larger than capacity - k need a bin each, and
    so do items larger than capacity / 2. Items of at least k that do not fit
    in the space those leave over need additional bins.
    """
    if not items:
        return 0
    best = -(-sum(items) // capacity)
    for k in sorted({0, *(i for i in items if 2 * i <= capacity)}):
        large = [i for i in items if i > capacity - k]
        medium = [i for i in items if capacity - k >= i and 2 * i > capacity]
        small = [i for i in items if 2 * i <= capacity and i >= k]
        spare = len(medium) * capacity - sum(medium)
        extra = max(0, -(-(sum(small) - spare) // capacity))
        best = max(best, len(large) + len(medium) + extra)
    return best


def first_fit(items: list[int], capacity: int, packing: Packing | None = None) -> Packing:
    """Put each item into the first bin with room, starting from ``packing``."""
    bins = [list(b) for b in packing or []]
    loads = [sum(b) for b in bins]
    for item in items:
        for i, load in enumerate(loads):
            if load + item <= capacity:
                bins[i].append(item)
                loads[i] += item
                break
        else:
            bins.append([item])
            loads.append(item)
    return bins


def first_fit_decreasing(items: list[int], capacity: int) -> Packing:
    check_instance(items, capacity)
    return first_fit(sorted(items, reverse=True), capacity)


def best_fit_decreasing(items: list[int], capacity: int) -> Packing:
    """Put each item, largest first, into the fullest bin that still has room."""
    check_instance(items, capacity)
    bins: Packing = []
    loads: list[int] = []
    for item in sorted(items, reverse=True):
        fitting = [i for i, load in enumerate(loads) if load + item <= capacity]
        if fitting:
            i = max(fitting, key=loads.__getitem__)
            bins[i].append(item)
            loads[i] += item
        else:
            bins.append([item])
            loads.append(item)
    return bins
