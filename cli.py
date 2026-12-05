"""Command-line entry point.

    python cli.py [--seed 42] [--pop 252] ...      run the GA ("run" is the default command)
    python cli.py sweep --rates ... --seeds ...    mutation rate sweep
"""

import argparse
import dataclasses
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import plotext as plt

from sla_ga.catalog import Catalog
from sla_ga.config import CROSSOVERS, PAIRINGS, GAConfig
from sla_ga.engine import GAEngine, GenerationStats
from sla_ga.experiments import SWEEP_CHART, SWEEP_CSV, run_sweep, summarize
from sla_ga.report import GROUP_OPTIONS, SHOW_OPTIONS, SORT_OPTIONS, Reporter
from sla_ga.scoring import Scoring
from sla_ga.types import SweepRow

COMMANDS = ("run", "sweep")
OUTPUT_DIR = Path("output")  # relative to the repo root, where the README says to run from

# Same colors as the GUI's fitness chart (plotext takes RGB tuples).
LINE_COLORS = {"Best": (37, 125, 224), "Average": (244, 114, 48), "Worst": (0, 184, 148)}

# --rules name -> GAConfig switch it turns on
RULE_FLAGS = {
    "scaling": "room_size_scaling",
    "timepref": "time_preferences",
    "equipment": "equipment",
}


def _comma_list[T](item_type: Callable[[str], T]) -> Callable[[str], list[T]]:
    """Make an argparse type that turns "a,b,c" into a non-empty list of item_type."""

    def parse(text: str) -> list[T]:
        parts = [part.strip() for part in text.split(",") if part.strip()]
        if not parts:
            raise argparse.ArgumentTypeError("expected a comma-separated list, got nothing")
        try:
            return [item_type(part) for part in parts]
        except ValueError as error:
            raise argparse.ArgumentTypeError(str(error)) from None

    return parse


def _rule_name(text: str) -> str:
    """argparse item type for --rules: accept only the names in RULE_FLAGS."""
    if text not in RULE_FLAGS:
        raise ValueError(f"unknown rule {text!r}; choose from {', '.join(RULE_FLAGS)}")
    return text


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line flags (README "Running").

    Returns a Namespace whose names match GAConfig fields where they overlap:
        command          "run" or "sweep"
        population_size, temperature, pairing, crossover, max_generations, auto_halve
        rules            list of RULE_FLAGS names (empty when none)
        run only:   seed, mutation_rate, show, sort_by, group_by
        sweep only: rates (list[float]), seeds (list[int])

    Only checks that values parse and come from their allowed set. Ranges
    (population >= 250, rate in (0, 1], ...) are checked by make_config via GAConfig.validate.

    Raises:
        SystemExit: a flag is unknown or a value cannot be parsed (argparse prints the reason).
    """
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or args_list[0] not in COMMANDS:
        args_list.insert(0, "run")  # "python cli.py --seed 1" means "run --seed 1"

    defaults = GAConfig()

    # GA settings shared by both commands
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--pop", dest="population_size", type=int, default=defaults.population_size,
                        help="population size, at least 250 and a multiple of 4 (default %(default)s)")
    shared.add_argument("--temperature", type=float, default=defaults.temperature,
                        help="softmax temperature, greater than 0 (default %(default)s)")
    shared.add_argument("--pairing", choices=PAIRINGS, default=defaults.pairing,
                        help="how parents are paired (default %(default)s)")
    shared.add_argument("--crossover", choices=CROSSOVERS, default=defaults.crossover,
                        help="crossover method (default %(default)s)")
    shared.add_argument("--max-gen", dest="max_generations", type=int, default=defaults.max_generations,
                        help="generation cap, at least 100 (default %(default)s)")
    shared.add_argument("--auto-halve", action="store_true",
                        help="halve the mutation rate instead of stopping")
    shared.add_argument("--rules", type=_comma_list(_rule_name), default=[],
                        help=f"optional rules, comma-separated: {', '.join(RULE_FLAGS)}")

    parser = argparse.ArgumentParser(prog="cli.py", description="SLA activity scheduler (genetic algorithm).")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", parents=[shared], help="run the GA once (default)")
    run.add_argument("--seed", type=int, default=defaults.seed,
                     help="random seed, 0 or more (default: random, printed and saved)")
    run.add_argument("--mutation", dest="mutation_rate", type=float, default=defaults.mutation_rate,
                     help="mutation rate, greater than 0 and at most 1 (default %(default)s)")
    run.add_argument("--show", choices=SHOW_OPTIONS, default="first6",
                     help="activities to print (default %(default)s)")
    run.add_argument("--sort", dest="sort_by", choices=SORT_OPTIONS, default="time",
                     help="schedule order (default %(default)s)")
    run.add_argument("--group", dest="group_by", choices=GROUP_OPTIONS, default="none",
                     help="schedule grouping (default %(default)s)")

    sweep = commands.add_parser("sweep", parents=[shared], help="mutation rate sweep across seeds")
    sweep.add_argument("--rates", type=_comma_list(float), required=True,
                       help="mutation rates, comma-separated, e.g. 0.01,0.005,0.0025")
    sweep.add_argument("--seeds", type=_comma_list(int), required=True,
                       help="seeds, comma-separated, e.g. 1,2,3,4,5")

    return parser.parse_args(args_list)


def make_config(args: argparse.Namespace) -> GAConfig:
    """Build a GAConfig from the parsed flags and validate it.

    Copy the Namespace names that match GAConfig fields; seed and mutation_rate
    only exist for "run", so a sweep keeps the GAConfig defaults for them.
    Turn on the GAConfig switch named in RULE_FLAGS for each entry in args.rules.

    Raises:
        TypeError: args is not an argparse.Namespace.
        ValueError: a setting is outside its allowed range (from GAConfig.validate).
    """
    if not isinstance(args, argparse.Namespace):
        raise TypeError(f"args must be an argparse.Namespace, got {type(args).__name__}")

    # parse_args names its flags after GAConfig fields, so matching names copy straight across.
    settings = {field.name: getattr(args, field.name)
                for field in dataclasses.fields(GAConfig) if hasattr(args, field.name)}
    for rule in getattr(args, "rules", []):
        settings[RULE_FLAGS[rule]] = True

    config = GAConfig(**settings)
    config.validate()
    return config


def print_generation(stats: GenerationStats) -> None:
    """Listener: print one line - generation, best, average, worst, improvement %, mutation rate.

    Raises:
        TypeError: stats is not a GenerationStats.
    """
    if not isinstance(stats, GenerationStats):
        raise TypeError(f"stats must be a GenerationStats, got {type(stats).__name__}")
    improvement = "-" if stats.improvement_pct is None else f"{stats.improvement_pct:.3f}%"  # none at generation 0
    print(f"Gen {stats.generation:>4}  Best {stats.best:7.2f}  Avg {stats.average:7.2f}  "
          f"Worst {stats.worst:7.2f}  Improve {improvement:>9}  Rate {stats.mutation_rate:g}")


def plot_history(history: list[GenerationStats]) -> None:
    """plotext line chart of best, average and worst fitness over generations (required chart).

    Uses the plotext 5.x module-level API; plotext 6 removed it (requirements.txt keeps < 6).

    Raises:
        TypeError: history is not a list of GenerationStats.
        ValueError: history is empty.
    """
    if not isinstance(history, list) or not all(isinstance(s, GenerationStats) for s in history):
        raise TypeError("history must be a list of GenerationStats")
    if not history:
        raise ValueError("history is empty; there is nothing to plot")

    generations = [stats.generation for stats in history]
    lines = {
        "Best": [stats.best for stats in history],
        "Average": [stats.average for stats in history],
        "Worst": [stats.worst for stats in history],
    }
    plt.clear_figure()  # plotext keeps one global figure; start clean every time
    plt.theme("clear")  # the terminal's own background, so it reads in light and dark terminals
    for label, values in lines.items():
        plt.plot(generations, values, label=label, color=LINE_COLORS[label])
    plt.title("Fitness Over Generations")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.plotsize(min(plt.terminal_width() or 100, 100), 25)  # readable in a wide or a narrow terminal
    plt.show()


def main() -> None:
    """Parse args; run the sweep, or load the catalog and scoring, build the engine and
    Reporter (Shared Definitions 6), add listeners, run, print the schedule and the chart.

    Problems the user can fix (a bad setting, a missing data file, Ctrl+C) end with a
    one-line message instead of a traceback.
    """
    args = parse_args()
    if args.command == "sweep":
        _sweep(args)
        return
    # Check before the run, not at the chart: otherwise a whole run finishes before the crash.
    if not hasattr(plt, "plot"):
        sys.exit("This plotext version has no plot() function (plotext 6 removed it). "
                 "Run: pip install -r requirements.txt  (it installs plotext 5.x)")

    try:
        config = make_config(args)
        catalog = Catalog.load(Path(config.catalog_path))
        scoring = Scoring.load(Path(config.scoring_path), catalog)
    except (ValueError, OSError) as error:  # bad setting, or a data file missing or malformed
        sys.exit(f"Cannot start the run: {error}")

    engine = GAEngine(config, catalog, scoring)
    run_dir = _new_run_dir(engine.seed)
    reporter = Reporter(run_dir, catalog, config)
    engine.add_listener(reporter.on_generation)
    engine.add_listener(print_generation)
    print(f"Seed {engine.seed}; writing output to {run_dir}")

    try:
        result = engine.run()
        best_path = reporter.write_best(result)
    except KeyboardInterrupt:  # Ctrl+C: the CSV and log were flushed every generation
        sys.exit(f"\nRun interrupted. The history so far is in {run_dir}")
    finally:
        reporter.close()

    print(f"\nStopped: {result.stop_reason}")
    print(f"Best fitness {result.best_fitness:.4f} after {result.generations} generations (seed {result.seed})\n")
    plot_history(result.history)
    print(f"\nBest Schedule (--show {args.show} --sort {args.sort_by} --group {args.group_by})")
    print(reporter.format_schedule(result.best_schedule, args.show, args.sort_by, args.group_by))
    print(f"\nBest schedule, settings and violation counts: {best_path}")
    print(f"Fitness history and log: {run_dir}")


def _sweep(args: argparse.Namespace) -> None:
    """The sweep command: run every rate on every seed, print each run and a summary per rate."""
    try:
        config = make_config(args)  # every setting except the rate and seed, which the sweep sets
    except ValueError as error:
        sys.exit(f"Cannot start the sweep: {error}")

    print(f"Sweeping {len(args.rates)} rates x {len(args.seeds)} seeds = {len(args.rates) * len(args.seeds)} runs")
    try:
        rows = run_sweep(args.rates, args.seeds, config, on_row=_print_sweep_row)
    except (ValueError, OSError) as error:  # a bad rate or seed, auto-halve on, or a missing data file
        sys.exit(f"Cannot run the sweep: {error}")
    except KeyboardInterrupt:  # the CSV gets each finished run as it ends
        sys.exit(f"\nSweep interrupted. Finished runs are in {SWEEP_CSV}")

    print(f"\nFinal fitness per rate, over the same {len(args.seeds)} seeds for every rate")
    print(f"{'Rate':>10}  {'Best: Mean':>10}  {'Lowest':>7}  {'Highest':>7}  {'Avg: Mean':>9}  "
          f"{'Generations':>11}  vs. Previous Rate (Seeds Better / Worse)")
    for s in summarize(rows):
        versus = "-" if s.seeds_better is None else f"{s.seeds_better} / {s.seeds_worse}"
        print(f"{s.rate:>10g}  {s.mean_best:10.2f}  {s.lowest_best:7.2f}  {s.highest_best:7.2f}  "
              f"{s.mean_average:9.2f}  {s.mean_generations:11.1f}  {versus}")
    print(f"\nResults: {SWEEP_CSV}\nChart:   {SWEEP_CHART}")


def _print_sweep_row(row: SweepRow) -> None:
    """One progress line per finished run."""
    rate, seed, final_best, final_average, generations, seconds = row
    print(f"Rate {rate:<9g} Seed {seed:<4} Best {final_best:7.2f}  Avg {final_average:7.2f}  "
          f"{generations:>4} generations  {seconds:5.1f} s")


def _new_run_dir(seed: int) -> Path:
    """output/run_<YYYYMMDD-HHMMSS>_seed<seed>, with _2, _3, ... added if that folder exists
    (two runs with the same seed in the same second). Same naming as the GUI."""
    name = f"run_{datetime.now():%Y%m%d-%H%M%S}_seed{seed}"
    run_dir, n = OUTPUT_DIR / name, 2
    while run_dir.exists():
        run_dir, n = OUTPUT_DIR / f"{name}_{n}", n + 1
    return run_dir


if __name__ == "__main__":
    main()


