"""Drawing functions for the GUI tabs. Each one draws on the Matplotlib axis it is given, nothing else.

The GUI clears the figure and calls these again on every redraw during a run, so the layout must
stay the same from one redraw to the next: every facilitator, room and violation type always
gets a bar (0 included), in a fixed order, so bars never jump around.

Bad input raises early with a clear message; the GUI shows that message in the tab.
"""

from collections.abc import Sequence
from typing import Literal

import matplotlib.axes
import numpy as np
from matplotlib.ticker import MaxNLocator

from sla_ga.catalog import Catalog
from sla_ga.checks import is_int, is_number
from sla_ga.engine import GenerationStats
from sla_ga.fitness import VIOLATION_KEYS
from sla_ga.schedule import check_schedule
from sla_ga.types import Axes, RateChange, Schedule, ViolationCounts

# Line colors for the fitness chart, checked for colorblind safety. Best, Average and Worst are
# also named in the legend (and listed in the Fitness Matrix tab), so color is never the only cue.
BEST_COLOR = "#257de0"     # blue
AVERAGE_COLOR = "#f47230"  # orange
WORST_COLOR = "#00b894"    # aqua
BAR_COLOR = "#257de0"      # every bar chart has one series, so one color
MARK_COLOR = "#6b6b6b"     # gray for reference lines, rate-change marks and their labels
GRID_COLOR = "#e5e5e5"     # light, so the grid stays behind the data
RATE_LABEL_BAND = 0.2      # extra height above the fitness lines for rate labels, as a share of the y range

# Course-load limits. They match facilitator_load in data/scoring.json; draw_course_load gets
# no Scoring (its signature is fixed by the GUI), so the values are repeated here.
LOAD_MIN = 3
LOAD_MAX = 4

# Title Case names for the violation bars, one per VIOLATION_KEYS entry (the GUI labels in
# Shared Definitions 5).
VIOLATION_LABELS: dict[str, str] = {
    "room_conflicts": "Room Conflicts",
    "facilitator_double_booked": "Facilitator Double Booked",
    "facilitator_overloaded": "Facilitator Overloaded",
    "facilitator_underloaded": "Facilitator Underloaded",
    "room_too_small": "Room Too Small",
    "room_too_big": "Room Too Big",
    "non_listed_facilitator": "Non-Listed Facilitator",
    "special_rule": "Special Rule Violations",
}
if set(VIOLATION_LABELS) != set(VIOLATION_KEYS):  # fail at import if fitness.py gains or renames a key
    raise RuntimeError("VIOLATION_LABELS must have exactly one label per fitness.VIOLATION_KEYS entry")


# The four charts

def draw_fitness(ax: Axes, history: list[GenerationStats], rates: list[RateChange]) -> None:
    """Best, average and worst fitness lines over generations.

    Each mutation rate change in rates gets a dotted vertical line labeled with the new rate,
    and the current rate is shown at the top right. There is no second y-axis: the rate has a
    different scale, and two scales on one chart would make the lines look related.

    Raises:
        TypeError: ax is not a Matplotlib Axes, history is not a list of GenerationStats,
            or rates is not a list.
        ValueError: a rates entry is not (generation, old rate, new rate, reason).
    """
    _check_axes(ax)
    _check_history(history)
    _check_rates(rates)

    ax.set_title("Fitness Over Generations", loc="left")
    if not history:
        _message(ax, "No Generations Yet")
        return
    ax.set_title(f"Mutation Rate: {history[-1].mutation_rate:g}", loc="right", fontsize="small", color=MARK_COLOR)

    generations = [stats.generation for stats in history]
    for label, color, values in (
        ("Best", BEST_COLOR, [stats.best for stats in history]),
        ("Average", AVERAGE_COLOR, [stats.average for stats in history]),
        ("Worst", WORST_COLOR, [stats.worst for stats in history]),
    ):
        ax.plot(generations, values, label=label, color=color, linewidth=2)
    _mark_rate_changes(ax, rates)  # after the lines, so the label band sits above them

    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    # One row under the chart: any spot inside the plot covers a line at some point in a run.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False)
    _style(ax, grid_axis="y")


def draw_course_load(ax: Axes, schedule: Schedule, catalog: Catalog) -> None:
    """Horizontal bar chart of activities per facilitator, with dashed lines at the 3 and 4 limits.

    Every facilitator gets a bar, in catalog order. The 3 line is the general minimum; Tyler's
    lower limit (scoring.json min_activities_exceptions) isn't drawn.

    Raises:
        TypeError: ax is not a Matplotlib Axes, or catalog is not a Catalog.
        ValueError: schedule is not an (11, 3) array with every value in range.
    """
    _check_axes(ax)
    _check_schedule_and_catalog(schedule, catalog)

    names = catalog.facilitator_names
    counts = np.bincount(schedule[:, 2], minlength=len(names))
    _bar_chart(ax, names, counts, "Course Load (Best Schedule)", "Activities", x_at_least=LOAD_MAX)

    # An empty row above the first bar holds the limit labels, so they never sit on a bar.
    label_row = -1
    ax.set_ylim(len(names) - 0.5, label_row - 0.5)
    for limit, text, side in ((LOAD_MIN, f"Min {LOAD_MIN} ", "right"), (LOAD_MAX, f" Max {LOAD_MAX}", "left")):
        ax.axvline(limit, color=MARK_COLOR, linestyle="--", linewidth=1)
        ax.text(limit, label_row, text, ha=side, va="center", fontsize="small", color=MARK_COLOR)


def draw_room_utilization(ax: Axes, schedule: Schedule, catalog: Catalog) -> None:
    """Horizontal bar chart of activities per room. Every room gets a bar, in catalog order,
    so an unused room shows as 0 instead of disappearing.

    Raises:
        TypeError: ax is not a Matplotlib Axes, or catalog is not a Catalog.
        ValueError: schedule is not an (11, 3) array with every value in range.
    """
    _check_axes(ax)
    _check_schedule_and_catalog(schedule, catalog)

    names = catalog.room_names
    counts = np.bincount(schedule[:, 0], minlength=len(names))
    _bar_chart(ax, names, counts, "Room Utilization (Best Schedule)", "Activities")


def draw_violations(ax: Axes, counts: ViolationCounts) -> None:
    """Horizontal bar chart of constraint violations by type, in VIOLATION_KEYS order.
    Shows "No Violations" instead of empty bars when every count is 0.

    Raises:
        TypeError: ax is not a Matplotlib Axes, or counts is not a dict.
        ValueError: counts doesn't have exactly the VIOLATION_KEYS, or a count is not a
            whole number >= 0.
    """
    _check_axes(ax)
    if not isinstance(counts, dict):
        raise TypeError(f"counts must be a dict, got {type(counts).__name__}")
    missing, extra = set(VIOLATION_KEYS) - set(counts), set(counts) - set(VIOLATION_KEYS)
    if missing or extra:
        raise ValueError(f"counts must have exactly the VIOLATION_KEYS; "
                         f"missing {sorted(missing)}, unexpected {sorted(extra)}")
    for key in VIOLATION_KEYS:
        if not (is_int(counts[key]) and counts[key] >= 0):
            raise ValueError(f"counts[{key!r}] must be a whole number >= 0, got {counts[key]!r}")

    title = "Constraint Violations (Best Schedule)"
    if sum(counts.values()) == 0:
        ax.set_title(title, loc="left")
        _message(ax, "No Violations")
        return
    labels = [VIOLATION_LABELS[key] for key in VIOLATION_KEYS]
    _bar_chart(ax, labels, [counts[key] for key in VIOLATION_KEYS], title, "Count")


# Shared drawing helpers

def _mark_rate_changes(ax: Axes, rates: list[RateChange]) -> None:
    """A dotted vertical line at each rate change, labeled with the new rate."""
    if not rates:
        return
    # Fitness lines flatten out near the top, so add an empty band there for the labels.
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + RATE_LABEL_BAND * (high - low))
    for i, (generation, _old, new, _reason) in enumerate(rates):
        ax.axvline(generation, color=MARK_COLOR, linestyle=":", linewidth=1,
                   label="Rate Change" if i == 0 else None)  # one legend entry for all the marks
        # Vertical text beside the line, so close-together changes don't overlap.
        ax.annotate(f"{new:g}", xy=(generation, 1), xycoords=("data", "axes fraction"),
                    xytext=(2, -4), textcoords="offset points", rotation=90,
                    ha="left", va="top", fontsize="x-small", color=MARK_COLOR)


def _bar_chart(ax: Axes, names: list[str], counts: Sequence[int] | np.ndarray, title: str, xlabel: str,
               x_at_least: int = 0) -> None:
    """Horizontal bars, first name at the top, with each count written beside its bar.

    The x-axis runs to at least x_at_least (so a reference line there is always in view),
    plus one step of room for the count labels.
    """
    rows = range(len(names))
    bars = ax.barh(rows, counts, color=BAR_COLOR, height=0.6)
    ax.bar_label(bars, padding=3, fontsize="small")
    ax.set_yticks(rows, names)
    ax.invert_yaxis()  # barh puts the first name at the bottom; catalog order reads top-down
    ax.set_xlim(0, max(max(counts), x_at_least) + 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # counts are whole numbers
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    _style(ax, grid_axis="x")


def _style(ax: Axes, grid_axis: Literal["x", "y"]) -> None:
    """Light grid behind the data along the value axis; no top or right border."""
    ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _message(ax: Axes, text: str) -> None:
    """Centered text on an empty chart, with the axes hidden (the title stays)."""
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize="large", color=MARK_COLOR,
            transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


# Input checks

def _check_axes(ax: object) -> None:
    """Raise TypeError unless ax is a Matplotlib Axes."""
    if not isinstance(ax, matplotlib.axes.Axes):
        raise TypeError(f"ax must be a Matplotlib Axes, got {type(ax).__name__}")


# Each check tests isinstance(..., list) itself rather than through a shared helper: the type
# checker only knows the value is a list (and so can be looped over) when the test is in view.

def _check_history(history: object) -> None:
    """Raise TypeError unless history is a list of GenerationStats (an empty list is fine)."""
    if not isinstance(history, list):
        raise TypeError(f"history must be a list, got {type(history).__name__}")
    for stats in history:
        if not isinstance(stats, GenerationStats):
            raise TypeError(f"history must hold GenerationStats, found {type(stats).__name__}")


def _check_rates(rates: object) -> None:
    """Raise unless rates is a list of (generation, old rate, new rate, reason) tuples."""
    if not isinstance(rates, list):
        raise TypeError(f"rates must be a list, got {type(rates).__name__}")
    for entry in rates:
        ok = (isinstance(entry, tuple) and len(entry) == 4 and is_int(entry[0]) and entry[0] >= 0
              and is_number(entry[1]) and is_number(entry[2]) and isinstance(entry[3], str))
        if not ok:
            raise ValueError(f"each rates entry must be (generation, old rate, new rate, reason), got {entry!r}")


def _check_schedule_and_catalog(schedule: Schedule, catalog: Catalog) -> None:
    """Raise unless catalog is a Catalog and schedule is a valid (11, 3) schedule."""
    if not isinstance(catalog, Catalog):
        raise TypeError(f"catalog must be a Catalog, got {type(catalog).__name__}")
    check_schedule(schedule)
