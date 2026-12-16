"""Desktop front-end: python -m binwise.gui"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .core import check_instance, lower_bound
from .exact import solve_exact
from .genetic import solve_genetic
from .plot import draw

METHODS = {"Compare both": ("exact", "genetic"), "Exact": ("exact",), "Genetic": ("genetic",)}


def parse_items(text: str) -> list[int]:
    try:
        items = [int(part) for part in text.replace(",", " ").split()]
    except ValueError:
        raise ValueError("Item sizes must be whole numbers separated by spaces or commas.") from None
    if not items:
        raise ValueError("Enter at least one item size.")
    return items


def solve(items: list[int], capacity: int, methods: tuple[str, ...]):
    """Run the chosen solvers. Returns [(title, packing), ...]."""
    results = []
    if "exact" in methods:
        r = solve_exact(items, capacity)
        status = "optimal" if r.optimal else "time limit, not proven"
        results.append((f"Exact: {len(r.packing)} bins, {status}, {r.seconds:.2f} s", r.packing))
    if "genetic" in methods:
        g = solve_genetic(items, capacity)
        results.append((f"Genetic: {len(g.packing)} bins, {g.seconds:.2f} s", g.packing))
    return results


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("BinWise")
        self.geometry("1000x620")
        self._results: queue.Queue = queue.Queue()

        form = ttk.Frame(self, padding=12)
        form.pack(fill="x")
        ttk.Label(form, text="Bin capacity").grid(row=0, column=0, sticky="w")
        self.capacity = ttk.Entry(form, width=10)
        self.capacity.insert(0, "100")
        self.capacity.grid(row=0, column=1, sticky="w", padx=8)
        ttk.Label(form, text="Item sizes").grid(row=1, column=0, sticky="w")
        self.items = ttk.Entry(form)
        self.items.insert(0, "49 41 34 33 29 26 26 22 20 20 19 17 16 15 13 11 9")
        self.items.grid(row=1, column=1, columnspan=3, sticky="ew", padx=8, pady=6)
        self.method = ttk.Combobox(form, values=list(METHODS), state="readonly", width=16)
        self.method.current(0)
        self.method.grid(row=0, column=2, sticky="e", padx=8)
        self.button = ttk.Button(form, text="Solve", command=self.on_solve)
        self.button.grid(row=0, column=3, sticky="e")
        form.columnconfigure(1, weight=1)

        self.status = ttk.Label(self, padding=(12, 0))
        self.status.pack(fill="x")
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=12)
        self.bind("<Return>", lambda _event: self.on_solve())

    def on_solve(self) -> None:
        if self.button.instate(["disabled"]):
            return
        try:
            items = parse_items(self.items.get())
            try:
                capacity = int(self.capacity.get())
            except ValueError:
                raise ValueError("Bin capacity must be a whole number.") from None
            check_instance(items, capacity)
        except ValueError as error:
            self.status.config(text=str(error), foreground="#b00020")
            return
        self.button.state(["disabled"])
        self.status.config(text="Solving...", foreground="")
        methods = METHODS[self.method.get()]
        # Solve off the UI thread so the window stays responsive.
        threading.Thread(target=lambda: self._results.put(solve(items, capacity, methods)), daemon=True).start()
        self.after(50, self._poll, items, capacity)

    def _poll(self, items: list[int], capacity: int) -> None:
        try:
            results = self._results.get_nowait()
        except queue.Empty:
            self.after(50, self._poll, items, capacity)
            return
        self.figure.clear()
        for ax, (title, packing) in zip(self.figure.subplots(1, len(results), squeeze=False)[0], results):
            draw(ax, packing, capacity, title)
        self.canvas.draw_idle()
        self.status.config(text=f"Lower bound: {lower_bound(items, capacity)} bins")
        self.button.state(["!disabled"])


if __name__ == "__main__":
    App().mainloop()
