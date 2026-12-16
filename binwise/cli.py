"""Command line: python -m binwise 10 4 8 1 4 2 1 --method both"""
from __future__ import annotations

import argparse

from .core import lower_bound
from .exact import solve_exact
from .genetic import GeneticConfig, solve_genetic


def describe(name: str, packing, capacity: int, note: str, seconds: float) -> str:
    lines = [f"{name}: {len(packing)} bins ({note}, {seconds:.3f} s)"]
    lines += [f"  Bin {i}: {sorted(b, reverse=True)}  {sum(b)}/{capacity}" for i, b in enumerate(packing, 1)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="binwise", description="Pack items into as few bins as possible.")
    parser.add_argument("capacity", type=int)
    parser.add_argument("items", type=int, nargs="+")
    parser.add_argument("--method", choices=["exact", "genetic", "both"], default="both")
    parser.add_argument("--time-limit", type=float, default=10.0, help="seconds for the exact solver")
    parser.add_argument("--seed", type=int, default=None, help="seed for the genetic solver")
    args = parser.parse_args(argv)
    try:
        if args.method in ("exact", "both"):
            r = solve_exact(args.items, args.capacity, args.time_limit)
            print(describe("Exact", r.packing, args.capacity,
                           "proven optimal" if r.optimal else "time limit reached, not proven", r.seconds))
        if args.method in ("genetic", "both"):
            g = solve_genetic(args.items, args.capacity, GeneticConfig(seed=args.seed))
            print(describe("Genetic", g.packing, args.capacity,
                           "matches the lower bound" if g.optimal else "not proven optimal", g.seconds))
        print(f"Lower bound: {lower_bound(args.items, args.capacity)} bins")
    except ValueError as error:
        parser.error(str(error))
    return 0
