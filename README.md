# BinWise: Exact vs Evolutionary Bin Packing

Packs items of different sizes into as few fixed-capacity bins as possible,
an NP-hard problem, with two very different algorithms, and measures when each
one is the right choice. Includes a desktop GUI and a command line.

![Original and current genetic algorithm on the same 24 items](results/packing.png)

## Results

Mean number of bins **above the theoretical lower bound** over 10 random
instances per row (0 is best). "Proven" counts the instances where the exact
solver proved its answer optimal within 10 seconds.

| Instances | Items | First-fit decreasing | Original GA | **Grouping GA** | **Exact** | Proven |
|---|---:|---:|---:|---:|---:|---:|
| Uniform sizes | 30 | 0.5 | 0.6 | 0.2 | **0.2** | 10/10 |
| Uniform sizes | 60 | 0.6 | 1.0 | 0.1 | **0.0** | 10/10 |
| Uniform sizes | 120 | 1.0 | 2.2 | **0.0** | 0.1 | 9/10 |
| Triplets | 30 | 2.0 | 1.0 | 0.3 | **0.0** | 10/10 |
| Triplets | 60 | 4.0 | 2.0 | 1.0 | **0.0** | 10/10 |
| Triplets | 120 | 7.0 | 3.9 | **1.0** | 6.3 | 1/10 |

Triplets are built so that a perfect packing exists with exactly three items
in every bin, which makes them hard for greedy methods.

**Takeaway:** use the exact solver up to about 60 items. Beyond that its search
can run out of time and fall back to a greedy packing, and the genetic
algorithm is the better tool. On the hardest class it still ends one bin short
of perfect.

## What was wrong with the first version

- **The genetic algorithm never evolved.** Its crossover pooled the items of
  both parents, so every child held each item *twice* and needed about twice
  the bins. Elitism hid this: the answer was just the best of the 100 random
  packings it started with. A test shows that 0 and 30 generations give the
  same result.
- **Backtracking had no pruning.** It took over a second on 14 items and did
  not finish 16 items within a minute.

Both are kept in [`binwise/original.py`](binwise/original.py) as a baseline.

## How it works now

**Exact** ([`exact.py`](binwise/exact.py)): backtracking over whole bins. It
tries to fit everything into *k* bins, starting from the Martello-Toth lower
bound, so the first *k* that works is optimal. The total wasted space allowed
for *k* bins is a budget that cuts most branches early, and leftover item sets
already shown to fail are not searched again. If time runs out, the result is
labelled as not proven.

**Grouping genetic algorithm** ([`genetic.py`](binwise/genetic.py), after
Falkenauer): children inherit whole *bins*, not single items, so good bins
survive. Displaced items are re-packed with swaps that fill bins further.
Fitness is the mean *squared* bin fill. Counting bins alone scores nearly
every packing the same and gives selection nothing to work with.

## Run it

```bash
pip install -r requirements.txt
python -m binwise.gui                          # desktop app
python -m binwise 10  4 8 1 4 2 1              # capacity, then item sizes
pytest -q                                      # 34 tests
python benchmark.py                            # rebuilds results/ (a few minutes)
```

The exact solver is checked against brute force on 150 small random instances.

## Licence

© Kareem Pascal, All Rights Reserved (see [LICENSE](LICENSE)).
