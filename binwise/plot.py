"""Draw a packing as stacked bars, one row per bin."""
from __future__ import annotations

from .core import Packing


def draw(ax, packing: Packing, capacity: int, title: str) -> None:
    from matplotlib import colormaps
    cmap = colormaps["viridis"]
    for row, group in enumerate(packing):
        left = 0
        for item in sorted(group, reverse=True):
            shade = item / capacity
            ax.barh(row, item, left=left, height=0.8, color=cmap(0.15 + 0.75 * shade), edgecolor="white")
            if item >= 0.05 * capacity:
                ax.text(left + item / 2, row, str(item), ha="center", va="center", fontsize=8,
                        color="black" if shade > 0.55 else "white")
            left += item
    ax.axvline(capacity, color="#444", linestyle="--", linewidth=1)
    ax.set_xlim(0, capacity * 1.02)
    ax.set_yticks(range(len(packing)), [f"Bin {i + 1}" for i in range(len(packing))])
    ax.invert_yaxis()
    ax.set_xlabel("Capacity used")
    ax.set_title(title)
