"""Mutation rate sweep across seeds (Full Plan Section 9).

Every rate runs on the same seeds, so differences in the results come from the rate, not luck.
"""

import csv
import dataclasses
import time
from collections.abc import Callable
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

from sla_ga.catalog import Catalog
from sla_ga.checks import is_int, is_number
from sla_ga.config import GAConfig
from sla_ga.engine import GAEngine
from sla_ga.scoring import Scoring
from sla_ga.types import SweepRow

OUTPUT_DIR = Path("output")  # relative to the repo root, like the run folders
SWEEP_CSV = OUTPUT_DIR / "mutation_sweep.csv"
SWEEP_CHART = OUTPUT_DIR / "mutation_sweep.png"
CSV_COLUMNS = ("rate", "seed", "final_best", "final_average", "generations", "seconds")  # SweepRow order

POINT_COLOR = "#257de0"  # same blue as the GUI's Best line
RANGE_COLOR = "#6b6b6b"  # gray whisker: worst to best seed

type RateSummary = tuple[float, float, float, float]  # rate, mean final best, lowest, highest


def run_sweep(rates: list[float], seeds: list[int], config: GAConfig,
              on_row: Callable[[SweepRow], None] | None = None) -> list[SweepRow]:
    """Run the GA for every rate and seed, with every other setting taken from config.

    Writes output/mutation_sweep.csv (rate, seed, final best, final average,
    generations, seconds) and a chart of mean final best against the rate.
    The CSV gets one row per finished run, so an interrupted sweep keeps what it finished.
    on_row, if given, is called with each row as it finishes (the CLI prints progress with it).

    Raises:
        TypeError: config is not a GAConfig, or on_row is not callable.
        ValueError: rates or seeds is empty, a rate is not in (0, 1], a seed is not an
            int >= 0, config.auto_halve is on, or a run's settings fail GAConfig.validate.
    """
    _check_inputs(rates, seeds, config, on_row)
    catalog = Catalog.load(Path(config.catalog_path))
    scoring = Scoring.load(Path(config.scoring_path), catalog)
    # Build and check every run's config before the first run, so a bad rate fails in seconds.
    configs = [dataclasses.replace(config, mutation_rate=rate, seed=seed) for rate in rates for seed in seeds]
    for run_config in configs:
        run_config.validate()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[SweepRow] = []
    with open(SWEEP_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)
        for run_config in configs:
            row = _run_once(run_config, catalog, scoring)
            writer.writerow(row)
            file.flush()  # keep finished runs on disk if the sweep is stopped
            rows.append(row)
            if on_row is not None:
                on_row(row)

    draw_sweep_chart(summarize(rows), SWEEP_CHART)
    return rows


def summarize(rows: list[SweepRow]) -> list[RateSummary]:
    """(rate, mean final best, lowest, highest) for each rate, in the order the rates first appear."""
    best_by_rate: dict[float, list[float]] = {}
    for rate, _seed, final_best, *_ in rows:
        best_by_rate.setdefault(rate, []).append(final_best)
    return [(rate, sum(bests) / len(bests), min(bests), max(bests)) for rate, bests in best_by_rate.items()]


def draw_sweep_chart(summary: list[RateSummary], path: Path) -> None:
    """Save a chart of mean final best fitness against the mutation rate.

    One point per rate at the mean, with a whisker from the worst seed to the best, so the
    spread across seeds is visible. The rate axis is logarithmic: each halving is the same step.
    """
    figure = Figure(figsize=(7, 4.5), layout="constrained")
    ax = figure.add_subplot()
    rates = [rate for rate, *_ in summary]
    means = [mean for _, mean, _, _ in summary]
    below = [mean - low for _, mean, low, _ in summary]
    above = [high - mean for _, mean, _, high in summary]

    ax.errorbar(rates, means, yerr=[below, above], fmt="o", markersize=8, color=POINT_COLOR,
                ecolor=RANGE_COLOR, elinewidth=1.5, capsize=4,
                label="Mean across seeds (whisker: worst to best seed)")
    for rate, mean in zip(rates, means):
        ax.annotate(f"{mean:.2f}", (rate, mean), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize="small")

    ax.set_xscale("log")
    ax.set_xticks(rates, [f"{rate:g}" for rate in rates])  # tick exactly at the tested rates
    ax.xaxis.set_minor_locator(NullLocator())              # no extra log-scale ticks between them
    ax.set_title("Mean Final Best Fitness by Mutation Rate", loc="left")
    ax.set_xlabel("Mutation Rate (log scale)")
    ax.set_ylabel("Final Best Fitness")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best", frameon=False, fontsize="small")  # a saved chart, so "best" placement is fine
    figure.savefig(path, dpi=120)


def _run_once(config: GAConfig, catalog: Catalog, scoring: Scoring) -> SweepRow:
    """One GA run; returns (rate, seed, final best, final average, generations, seconds)."""
    start = time.perf_counter()
    result = GAEngine(config, catalog, scoring).run()
    seconds = time.perf_counter() - start
    return (config.mutation_rate, result.seed, result.best_fitness,
            result.history[-1].average, result.generations, round(seconds, 3))


def _check_inputs(rates: object, seeds: object, config: object, on_row: object) -> None:
    """Reject bad sweep arguments before anything runs (each run's full config is checked later)."""
    if not isinstance(config, GAConfig):
        raise TypeError(f"config must be a GAConfig, got {type(config).__name__}")
    if on_row is not None and not callable(on_row):
        raise TypeError(f"on_row must be callable or None, got {type(on_row).__name__}")
    if not isinstance(rates, list) or not rates:
        raise ValueError("rates must be a non-empty list")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("seeds must be a non-empty list")
    for rate in rates:
        if not (is_number(rate) and 0 < rate <= 1):
            raise ValueError(f"each rate must be a number in (0, 1], got {rate!r}")
    for seed in seeds:
        if not (is_int(seed) and seed >= 0):
            raise ValueError(f"each seed must be an int >= 0, got {seed!r}")
    if config.auto_halve:
        raise ValueError("turn auto-halve off for a sweep: it changes the rate mid-run, "
                         "so the runs would no longer compare one rate each")
