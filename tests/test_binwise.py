import itertools
import random

import pytest

from binwise import (GeneticConfig, best_fit_decreasing, first_fit_decreasing, lower_bound,
                     solve_exact, solve_genetic, validate)
from binwise.cli import main
from binwise.genetic import crossover, mutate
from binwise.core import first_fit
from binwise.original import original_backtracking, original_crossover, original_genetic


def random_instance(rng, n, capacity=50):
    return [rng.randint(1, capacity) for _ in range(n)], capacity


def brute_force(items, capacity):
    """First fit over every ordering always includes an optimal packing."""
    return min(len(first_fit(list(p), capacity)) for p in set(itertools.permutations(items)))


def test_exact_matches_brute_force():
    rng = random.Random(0)
    for _ in range(150):
        items, capacity = random_instance(rng, rng.randint(1, 7), 20)
        result = solve_exact(items, capacity)
        assert result.optimal and validate(result.packing, items, capacity)
        assert len(result.packing) == brute_force(items, capacity)


def test_exact_matches_unpruned_backtracking_on_larger_instances():
    rng = random.Random(1)
    for _ in range(60):
        items = [rng.randint(8, 30) for _ in range(9)]
        reference, finished = original_backtracking(items, 50, time_limit=60)
        assert finished
        assert len(solve_exact(items, 50).packing) == len(reference)


def test_exact_improves_on_greedy():
    # FFD and BFD both need 3 bins here; the optimum is 2.
    items, capacity = [4, 4, 5, 5, 6, 6], 15
    assert len(first_fit_decreasing(items, capacity)) == 3
    assert len(best_fit_decreasing(items, capacity)) == 3
    assert len(solve_exact(items, capacity).packing) == 2


def test_lower_bound_never_exceeds_the_optimum():
    rng = random.Random(2)
    for _ in range(300):
        items, capacity = random_instance(rng, rng.randint(1, 12))
        assert lower_bound(items, capacity) <= len(solve_exact(items, capacity).packing)


def test_time_limit_is_reported_not_hidden():
    rng = random.Random(3)
    hard = [rng.randint(200, 350) * 2 for _ in range(90)]
    result = solve_exact(hard, 1001, time_limit=0.05)
    assert validate(result.packing, hard, 1001)
    if not result.optimal:
        assert len(result.packing) > lower_bound(hard, 1001)


@pytest.mark.parametrize("seed", range(20))
def test_genetic_operators_keep_every_item_exactly_once(seed):
    rng = random.Random(seed)
    items, capacity = random_instance(rng, 40)
    a, b = (first_fit(rng.sample(items, len(items)), capacity) for _ in range(2))
    child = crossover(a, b, capacity, rng)
    assert validate(child, items, capacity)
    assert validate(mutate(child, capacity, rng), items, capacity)


def test_original_crossover_duplicated_items():
    """Documents the bug that the grouping crossover replaces."""
    items, capacity = [5, 4, 3, 2], 10
    parent = first_fit(items, capacity)
    child = original_crossover(parent, parent, capacity, random.Random(0))
    assert sorted(x for b in child for x in b) == sorted(items * 2)


def test_original_genetic_never_improved_on_its_random_start():
    items, capacity = random_instance(random.Random(5), 24)
    assert (original_genetic(items, capacity, seed=1, generations=0)
            == original_genetic(items, capacity, seed=1, generations=30))


def test_genetic_is_valid_reproducible_and_never_gets_worse():
    items, capacity = random_instance(random.Random(4), 60)
    first, second = (solve_genetic(items, capacity, GeneticConfig(seed=7, generations=40)) for _ in range(2))
    assert first.packing == second.packing
    assert validate(first.packing, items, capacity)
    assert first.history == sorted(first.history, reverse=True)


@pytest.mark.parametrize("items, capacity", [([5, 11], 10), ([0], 10), ([-1], 10), ([1], 0)])
def test_invalid_input_is_rejected(items, capacity):
    for solver in (solve_exact, solve_genetic):
        with pytest.raises(ValueError):
            solver(items, capacity)


def test_empty_and_single_item():
    assert solve_exact([], 10).packing == solve_genetic([], 10).packing == []
    assert solve_exact([10], 10).packing == solve_genetic([10], 10).packing == [[10]]


def test_cli(capsys):
    assert main(["10", "4", "8", "1", "4", "2", "1"]) == 0
    out = capsys.readouterr().out
    assert "Exact: 2 bins (proven optimal" in out and "Genetic: 2 bins" in out
    with pytest.raises(SystemExit):
        main(["10", "11"])
