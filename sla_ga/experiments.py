"""Experiments run across many seeds: the mutation rate sweep (Full Plan Section 9, task 4.7)
and the base rubric vs optional rules comparison (task 4.8).

Every setting runs on the same seeds, so differences in the results come from the setting, not luck.
"""

import csv
import dataclasses
import time
from collections.abc import Callable
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

from sla_ga import optional_rules
from sla_ga.catalog import Catalog
from sla_ga.checks import is_int, is_number
from sla_ga.config import GAConfig
from sla_ga.engine import GAEngine
from sla_ga.fitness import FitnessEvaluator
from sla_ga.scoring import Scoring
from sla_ga.types import SweepRow

OUTPUT_DIR = Path("output")  # relative to the repo root, like the run folders
SWEEP_CSV = OUTPUT_DIR / "mutation_sweep.csv"
SWEEP_CHART = OUTPUT_DIR / "mutation_sweep.png"
CSV_COLUMNS = ("rate", "seed", "final_best", "final_average", "generations", "seconds")  # SweepRow order

POINT_COLOR = "#257de0"  # same blue as the GUI's Best line
RANGE_COLOR = "#6b6b6b"  # gray whisker: worst to best seed


@dataclasses.dataclass(frozen=True)
class RateSummary:
    """One rate's results across all its seeds (one row of Full Plan Section 9's table).

    seeds_better / seeds_worse compare each seed's final best with the same seed at the
    previous rate in the sweep (the rate before it in the --rates list); ties count as
    neither. They are None for the first rate, which has nothing to compare with.
    """
    rate: float
    mean_best: float
    lowest_best: float
    highest_best: float
    mean_average: float
    mean_generations: float
    seeds_better: int | None
    seeds_worse: int | None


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
    """One RateSummary per rate, in the order the rates first appear in rows.

    List the rates from high to low (as halving does) and each rate's seeds_better /
    seeds_worse compare it with the rate before it: the question "did halving help?".
    """
    rows_by_rate: dict[float, list[SweepRow]] = {}
    for row in rows:
        rows_by_rate.setdefault(row[0], []).append(row)

    summaries: list[RateSummary] = []
    previous_best_by_seed: dict[int, float] | None = None
    for rate, rate_rows in rows_by_rate.items():
        best_by_seed = {seed: final_best for _, seed, final_best, *_ in rate_rows}
        bests = list(best_by_seed.values())
        better = worse = None
        if previous_best_by_seed is not None:
            shared = best_by_seed.keys() & previous_best_by_seed.keys()  # compare seed with same seed
            better = sum(best_by_seed[s] > previous_best_by_seed[s] for s in shared)
            worse = sum(best_by_seed[s] < previous_best_by_seed[s] for s in shared)
        summaries.append(RateSummary(
            rate=rate,
            mean_best=_mean(bests), lowest_best=min(bests), highest_best=max(bests),
            mean_average=_mean([row[3] for row in rate_rows]),
            mean_generations=_mean([row[4] for row in rate_rows]),
            seeds_better=better, seeds_worse=worse,
        ))
        previous_best_by_seed = best_by_seed
    return summaries


def draw_sweep_chart(summary: list[RateSummary], path: Path) -> None:
    """Save a chart of mean final best fitness against the mutation rate.

    One point per rate at the mean, with a whisker from the worst seed to the best, so the
    spread across seeds is visible. The rate axis is logarithmic: each halving is the same step.
    """
    figure = Figure(figsize=(7, 4.5), layout="constrained")
    ax = figure.add_subplot()
    rates = [s.rate for s in summary]
    means = [s.mean_best for s in summary]
    below = [s.mean_best - s.lowest_best for s in summary]
    above = [s.highest_best - s.mean_best for s in summary]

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


# Base rubric vs optional rules (task 4.8, video question iv)

COMPARISON_CSV = OUTPUT_DIR / "rule_comparison.csv"

# Each variant turns on these GAConfig switches; everything else comes from the config passed in.
# "Base + Auto-Halve" uses the base rules, so its fitness compares directly with "Base Rubric".
RULE_VARIANTS: dict[str, dict[str, bool]] = {
    "Base Rubric": {},
    "+ Room Size Scaling": {"room_size_scaling": True},
    "+ Time Preferences": {"time_preferences": True},
    "+ Equipment": {"equipment": True},
    "All Optional Rules": {"room_size_scaling": True, "time_preferences": True, "equipment": True},
    "Base + Auto-Halve": {"auto_halve": True},
}


@dataclasses.dataclass(frozen=True)
class ComparisonRow:
    """One run's final best schedule, measured with the same yardsticks for every variant.

    Each rule set scores on its own scale (bonus points from optional rules raise it), so
    own_fitness is not comparable across variants. base_score re-scores the same schedule
    with the base rubric, which is.
    """
    variant: str
    seed: int
    own_fitness: float          # the variant's own best fitness
    base_score: float           # the same schedule scored with the base rubric
    base_violations: int        # all 8 base violation counts added up
    room_size_violations: int   # room_too_small + room_too_big (base rules)
    room_fill_pct: float        # mean enrollment / capacity, in percent (O1's goal)
    time_pref_points: float     # sum of O2's points: facilitators at times they like
    equipment_misses: int       # activities whose equipment needs aren't fully met (O3)
    generations: int
    seconds: float


# ComparisonRow fields averaged in the summary, with their column labels.
COMPARISON_MEASURES: dict[str, str] = {
    "base_score": "Base Score",
    "base_violations": "Violations",
    "room_size_violations": "Room-Size Viol.",
    "room_fill_pct": "Room Fill %",
    "time_pref_points": "Time Pref.",
    "equipment_misses": "Equip. Misses",
    "own_fitness": "Own Fitness",
    "generations": "Generations",
}


def run_comparison(seeds: list[int], config: GAConfig,
                   on_row: Callable[[ComparisonRow], None] | None = None) -> list[ComparisonRow]:
    """Run every RULE_VARIANTS entry on the same seeds and measure each final best schedule.

    Every other setting comes from config. Writes output/rule_comparison.csv one row per
    finished run, so an interrupted comparison keeps what it finished. on_row, if given, is
    called with each row as it finishes.

    Raises:
        TypeError: config is not a GAConfig, or on_row is not callable.
        ValueError: seeds is empty or has a seed that is not an int >= 0, config already has an
            optional rule or auto-halve on (each variant sets those itself), or a run's
            settings fail GAConfig.validate.
    """
    _check_common(seeds, config, on_row)
    switches_on = [name for name in ("room_size_scaling", "time_preferences", "equipment", "auto_halve")
                   if getattr(config, name)]
    if switches_on:
        raise ValueError(f"leave optional rules and auto-halve off for a comparison; each variant "
                         f"sets them itself (on now: {', '.join(switches_on)})")

    catalog = Catalog.load(Path(config.catalog_path))
    scoring = Scoring.load(Path(config.scoring_path), catalog)
    base_evaluator = FitnessEvaluator(catalog, scoring, config)  # config has every switch off
    runs = [(label, dataclasses.replace(config, seed=seed, **switches))
            for label, switches in RULE_VARIANTS.items() for seed in seeds]
    for _, run_config in runs:  # fail in seconds, not after half the runs
        run_config.validate()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[ComparisonRow] = []
    with open(COMPARISON_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(field.name for field in dataclasses.fields(ComparisonRow))
        for label, run_config in runs:
            row = _compare_once(label, run_config, catalog, scoring, base_evaluator)
            writer.writerow(dataclasses.astuple(row))
            file.flush()  # keep finished runs on disk if the comparison is stopped
            rows.append(row)
            if on_row is not None:
                on_row(row)
    return rows


def summarize_comparison(rows: list[ComparisonRow]) -> dict[str, dict[str, float]]:
    """Variant label -> {measure: mean over its seeds} for every COMPARISON_MEASURES field,
    in the order the variants first appear in rows."""
    rows_by_variant: dict[str, list[ComparisonRow]] = {}
    for row in rows:
        rows_by_variant.setdefault(row.variant, []).append(row)
    return {variant: {measure: _mean([getattr(row, measure) for row in variant_rows])
                      for measure in COMPARISON_MEASURES}
            for variant, variant_rows in rows_by_variant.items()}


def _compare_once(label: str, config: GAConfig, catalog: Catalog, scoring: Scoring,
                  base_evaluator: FitnessEvaluator) -> ComparisonRow:
    """One GA run for a variant, then its best schedule measured with the shared yardsticks."""
    start = time.perf_counter()
    result = GAEngine(config, catalog, scoring).run()
    seconds = time.perf_counter() - start

    best = result.best_schedule
    violations = base_evaluator.violations(best)
    fill = [catalog.enrollment[a] / catalog.capacity[best[a, 0]] for a in range(len(best))]  # column 0: room
    # The optional rules' own functions, called directly, so every variant is measured on them
    # whether or not it was optimizing for them.
    time_entries = optional_rules.time_preference_rows(best, catalog, scoring)
    equipment_entries = optional_rules.equipment_rows(best, catalog, scoring)
    return ComparisonRow(
        variant=label,
        seed=result.seed,
        own_fitness=result.best_fitness,
        base_score=base_evaluator.score(best),
        base_violations=sum(violations.values()),
        room_size_violations=violations["room_too_small"] + violations["room_too_big"],
        room_fill_pct=round(100 * _mean(fill), 2),
        time_pref_points=round(sum(points for *_, points in time_entries), 2),
        equipment_misses=sum(points < 0 for *_, points in equipment_entries),
        generations=result.generations,
        seconds=round(seconds, 3),
    )


# Helpers

def _mean(values: list[float] | list[int]) -> float:
    return sum(values) / len(values)


def _run_once(config: GAConfig, catalog: Catalog, scoring: Scoring) -> SweepRow:
    """One GA run; returns (rate, seed, final best, final average, generations, seconds)."""
    start = time.perf_counter()
    result = GAEngine(config, catalog, scoring).run()
    seconds = time.perf_counter() - start
    return (config.mutation_rate, result.seed, result.best_fitness,
            result.history[-1].average, result.generations, round(seconds, 3))


def _check_inputs(rates: object, seeds: object, config: GAConfig, on_row: object) -> None:
    """Reject bad sweep arguments before anything runs (each run's full config is checked later)."""
    _check_common(seeds, config, on_row)
    if not isinstance(rates, list) or not rates:
        raise ValueError("rates must be a non-empty list")
    for rate in rates:
        if not (is_number(rate) and 0 < rate <= 1):
            raise ValueError(f"each rate must be a number in (0, 1], got {rate!r}")
    if config.auto_halve:
        raise ValueError("turn auto-halve off for a sweep: it changes the rate mid-run, "
                         "so the runs would no longer compare one rate each")


def _check_common(seeds: object, config: object, on_row: object) -> None:
    """Checks shared by the sweep and the comparison: config type, on_row, and the seed list."""
    if not isinstance(config, GAConfig):
        raise TypeError(f"config must be a GAConfig, got {type(config).__name__}")
    if on_row is not None and not callable(on_row):
        raise TypeError(f"on_row must be callable or None, got {type(on_row).__name__}")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("seeds must be a non-empty list")
    for seed in seeds:
        if not (is_int(seed) and seed >= 0):
            raise ValueError(f"each seed must be an int >= 0, got {seed!r}")
