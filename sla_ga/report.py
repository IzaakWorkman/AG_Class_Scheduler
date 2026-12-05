"""Writes every output file for one run into output/run_<YYYYMMDD-HHMMSS>_seed<seed>/."""

import csv
import dataclasses
from pathlib import Path
from typing import TextIO

from sla_ga.catalog import Catalog
from sla_ga.config import GAConfig
from sla_ga.engine import GenerationStats, RunResult
from sla_ga.fitness import VIOLATION_KEYS
from sla_ga.schedule import ActivityRow, ScheduleView
from sla_ga.types import Schedule

CSV_NAME = "fitness_history.csv"
LOG_NAME = "run.log"
BEST_NAME = "best_schedule.txt"

# One CSV row per generation (Shared Definitions 5).
CSV_COLUMNS: tuple[str, ...] = (
    "generation", "timestamp", "best", "average", "worst",
    "improvement_pct", "mutation_rate", *VIOLATION_KEYS,
)

# Allowed format_schedule arguments (Shared Definitions 3).
SHOW_OPTIONS = ("first6", "all")
SORT_OPTIONS = ("time", "activity")
GROUP_OPTIONS = ("none", "building", "facilitator")

FIRST_N = 6  # rows kept by show="first6"
TABLE_HEADER = ("Activity", "Time", "Room", "Building", "Facilitator", "Enrollment / Capacity")


class Reporter:
    """Listener that writes the CSV, the log and best_schedule.txt for one run.

    format_schedule only reads the catalog, never the files, so it still works after
    close(): the GUI's Schedule tab keeps calling it once the run has ended.
    """

    def __init__(self, run_dir: Path, catalog: Catalog, config: GAConfig | None = None) -> None:
        """Create run_dir, open the CSV (write the header) and the log file.

        config is optional: with it, best_schedule.txt records every setting of the run;
        without it, only what the RunResult holds (seed, mutation rates, stop reason).

        Raises:
            TypeError: run_dir is not a Path, catalog is not a Catalog, or config is
                neither None nor a GAConfig.
            FileExistsError: run_dir already exists (each run gets a new folder, so an
                existing one means two runs would share files).
        """
        if not isinstance(run_dir, Path):
            raise TypeError(f"run_dir must be a Path, got {type(run_dir).__name__}")
        if not isinstance(catalog, Catalog):
            raise TypeError(f"catalog must be a Catalog, got {type(catalog).__name__}")
        if config is not None and not isinstance(config, GAConfig):
            raise TypeError(f"config must be a GAConfig or None, got {type(config).__name__}")

        self._run_dir: Path = run_dir
        self._catalog: Catalog = catalog
        self._config: GAConfig | None = config
        self._last_rate: float | None = None  # previous generation's mutation rate, to log changes

        run_dir.mkdir(parents=True)
        self._csv_file: TextIO = open(run_dir / CSV_NAME, "w", newline="", encoding="utf-8")
        try:
            self._log_file: TextIO = open(run_dir / LOG_NAME, "w", encoding="utf-8")
        except OSError:
            self._csv_file.close()  # don't leave the CSV open if the log can't be created
            raise
        self._csv = csv.writer(self._csv_file)
        self._csv.writerow(CSV_COLUMNS)
        self._csv_file.flush()

    # Per-generation output

    def on_generation(self, stats: GenerationStats) -> None:
        """Append one CSV row (improvement_pct blank at generation 0) and one
        timestamped log line with the best schedule; flush both. When the mutation
        rate differs from the previous generation's, log that change on its own line first.

        Raises:
            TypeError: stats is not a GenerationStats.
            ValueError: the Reporter is already closed.
        """
        if not isinstance(stats, GenerationStats):
            raise TypeError(f"stats must be a GenerationStats, got {type(stats).__name__}")
        if self._csv_file.closed or self._log_file.closed:
            raise ValueError("Reporter is closed; on_generation was called after close()")

        when = _timestamp_text(stats)
        improvement = "" if stats.improvement_pct is None else stats.improvement_pct
        self._csv.writerow([
            stats.generation, when,
            stats.best, stats.average, stats.worst,
            improvement, stats.mutation_rate,
            *(stats.violations[key] for key in VIOLATION_KEYS),
        ])

        # A rate change gets its own line, so CLI runs (no GUI tracker list) still record it.
        # The Reporter can't tell auto-halve from a manual change, so no reason is written.
        if self._last_rate is not None and stats.mutation_rate != self._last_rate:
            self._log_file.write(f"{when}  generation {stats.generation:>4}  "
                                 f"mutation rate {self._last_rate:g} -> {stats.mutation_rate:g}\n")
        self._last_rate = stats.mutation_rate

        # One line per generation keeps the log easy to scan; each schedule row is [room, time, facilitator].
        schedule = stats.best_schedule.tolist()
        self._log_file.write(f"{when}  generation {stats.generation:>4}  best {stats.best:.4f}  schedule {schedule}\n")

        # Flush every generation, so a crash or Stop still leaves the data on disk.
        self._csv_file.flush()
        self._log_file.flush()

    # Schedule printing

    def format_schedule(self, schedule: Schedule, show: str, sort_by: str, group_by: str) -> str:
        """Text table of the schedule, built from a ScheduleView.

        Columns: Activity, Time, Room, Building, Facilitator, Enrollment / Capacity.
        Order of steps: sort -> keep the first 6 rows if show == "first6" -> group.
        Groups are listed by their earliest time slot, whatever the row sort.

        Raises:
            ValueError: show, sort_by or group_by is not one of its allowed options, or
                (from ScheduleView) the schedule is not an (11, 3) array with every value in range.
        """
        _check_option("show", show, SHOW_OPTIONS)
        _check_option("sort_by", sort_by, SORT_OPTIONS)
        _check_option("group_by", group_by, GROUP_OPTIONS)

        rows = self._sorted_rows(ScheduleView(schedule, self._catalog), sort_by)
        if show == "first6":
            rows = rows[:FIRST_N]
        if group_by == "none":
            return self._table(rows)
        return self._grouped(rows, group_by)

    def _time_index(self, row: ActivityRow) -> int:
        """Position of the row's time slot, so 10 AM sorts before 1 PM (as text, "1 PM" comes first)."""
        return self._catalog.time_names.index(row.time)

    def _sorted_rows(self, view: ScheduleView, sort_by: str) -> list[ActivityRow]:
        """The view's rows by time or by activity. rows() is already in catalog order, and
        Python's sort is stable, so activities in the same time slot stay in catalog order."""
        rows = view.rows()
        if sort_by == "time":
            rows.sort(key=self._time_index)
        return rows

    def _table(self, rows: list[ActivityRow], width_rows: list[ActivityRow] | None = None) -> str:
        """Header, a dashed rule, then one line per row; each column as wide as its longest cell
        in width_rows (default: rows), so grouped tables can share one set of column widths."""
        body = [_row_cells(row) for row in rows]
        sized = [_row_cells(row) for row in width_rows or rows]
        widths = [max(len(cells[col]) for cells in [TABLE_HEADER, *sized]) for col in range(len(TABLE_HEADER))]
        rule = tuple("-" * width for width in widths)

        def line(cells: tuple[str, ...]) -> str:
            return "  ".join(cell.ljust(width) for cell, width in zip(cells, widths)).rstrip()

        return "\n".join(line(cells) for cells in [TABLE_HEADER, rule, *body])

    def _grouped(self, rows: list[ActivityRow], group_by: str) -> str:
        """One titled table per building or facilitator present in rows.

        Groups are ordered by their earliest time slot; rows inside a group keep the
        chosen sort. Groups that tie on time keep the order they first appear in rows
        (sorted() is stable). group_by is "building" or "facilitator", which are
        exactly ActivityRow field names, so getattr reads the group key.
        """
        groups: dict[str, list[ActivityRow]] = {}
        for row in rows:
            groups.setdefault(getattr(row, group_by), []).append(row)

        def earliest_time(group: tuple[str, list[ActivityRow]]) -> int:
            return min(self._time_index(row) for row in group[1])

        sections = [f"{group_by.title()}: {name}\n{self._table(group_rows, rows)}"   # e.g. "Building: Loft"
                    for name, group_rows in sorted(groups.items(), key=earliest_time)]
        return "\n\n".join(sections)

    # End of run

    def write_best(self, result: RunResult) -> Path:
        """Write best_schedule.txt: best fitness, seed, settings, stop reason,
        the full schedule sorted by time and its violation counts. Return its path.

        Violation counts come from the last GenerationStats, because the Reporter has no
        evaluator. With elitism the last generation's best is the run's best schedule.

        Raises:
            TypeError: result is not a RunResult.
            ValueError: result.history is empty.
        """
        if not isinstance(result, RunResult):
            raise TypeError(f"result must be a RunResult, got {type(result).__name__}")
        if not result.history:
            raise ValueError("result.history is empty; there are no stats to report")

        first, last = result.history[0], result.history[-1]
        summary = [
            ("Best Fitness", f"{result.best_fitness:.4f}"),
            ("Seed", str(result.seed)),
            ("Generations", str(result.generations)),
            ("Stop Reason", result.stop_reason),
        ]
        violations = [(key, str(last.violations[key])) for key in VIOLATION_KEYS]
        violations.append(("total", str(sum(last.violations[key] for key in VIOLATION_KEYS))))

        parts = [
            _section("Best Schedule", _pairs(summary)),
            _section("Settings", self._settings_text(first, last)),
            _section("Schedule (All Activities, Sorted By Time)",
                     self.format_schedule(result.best_schedule, "all", "time", "none")),
            _section("Violations (Best Schedule)", _pairs(violations)),
        ]
        path = self._run_dir / BEST_NAME
        with open(path, "w", encoding="utf-8") as file:
            file.write("\n\n".join(parts) + "\n")
        return path

    def _settings_text(self, first: GenerationStats, last: GenerationStats) -> str:
        """Every GAConfig field when a config was given; otherwise the starting mutation rate only.
        Both end with final_mutation_rate, which differs if auto-halve or the GUI changed the rate.

        Labels are the GAConfig field names, so a run can be repeated by copying them.
        The seed alone doesn't repeat a run; the same seed with the same settings does.
        """
        if self._config is None:
            fields = [("mutation_rate", repr(first.mutation_rate))]
        else:
            fields = [(name, repr(value)) for name, value in dataclasses.asdict(self._config).items()]
        fields.append(("final_mutation_rate", repr(last.mutation_rate)))

        text = _pairs(fields)
        if self._config is None:
            text += "\n(No GAConfig was given to the Reporter, so only these settings are known.)"
        return text

    def close(self) -> None:
        """Flush and close the CSV and log files. Safe to call twice."""
        for file in (self._csv_file, self._log_file):
            if not file.closed:
                file.flush()
                file.close()


# Small text helpers (module-level: they don't need the Reporter's state)

def _timestamp_text(stats: GenerationStats) -> str:
    """The generation's time to the millisecond, e.g. "2026-11-30 00:03:12.457" (same in CSV and log)."""
    return stats.timestamp.isoformat(sep=" ", timespec="milliseconds")


def _row_cells(row: ActivityRow) -> tuple[str, ...]:
    """One schedule row as text cells, in TABLE_HEADER order."""
    return (row.activity, row.time, row.room, row.building, row.facilitator,
            f"{row.enrollment:>3} / {row.capacity:>3}")  # right-aligned so the slashes line up


def _check_option(name: str, value: str, allowed: tuple[str, ...]) -> None:
    """Raise ValueError unless value is one of allowed."""
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


def _pairs(items: list[tuple[str, str]]) -> str:
    """'label: value' lines with the values lined up in one column."""
    width = max(len(label) for label, _ in items) + 1
    return "\n".join(f"{label + ':':<{width}} {value}" for label, value in items)


def _section(title: str, body: str) -> str:
    """A title, an underline the same length, then the body."""
    return f"{title}\n{'=' * len(title)}\n{body}"
