"""Random populations, range checks and a readable view of one schedule.

A schedule is an (11, 3) int8 array: one row per activity, columns [room, time, facilitator].
"""

from dataclasses import dataclass
from typing import Final

import numpy as np

from sla_ga.catalog import Catalog
from sla_ga.types import DOMAIN_SIZES, N_ACTIVITIES, Generator, Population, Schedule

COLUMN_NAMES: Final = ("room", "time", "facilitator")  # one per DOMAIN_SIZES entry
N_COLUMNS: Final = len(DOMAIN_SIZES)


def _require(ok: bool, message: str) -> None:
    """Raise ValueError(message) unless ok."""
    if not ok:
        raise ValueError(message)


def random_population(rng: Generator, size: int) -> Population:
    """Return a (size, 11, 3) int8 array with every room, time and facilitator
    picked at random within DOMAIN_SIZES.

    Raises:
        ValueError: size is not an int, or size < 1.
    """
    _require(isinstance(size, (int, np.integer)) and not isinstance(size, bool) and size >= 1,
             f"size must be an int >= 1, got {size!r}")
    # high is exclusive and broadcasts over the last axis: rooms < 9, times < 6, facilitators < 10.
    return rng.integers(0, DOMAIN_SIZES, size=(int(size), N_ACTIVITIES, N_COLUMNS), dtype=np.int8)


def check_population(pop: Population) -> None:
    """Raise ValueError if pop is not (N, 11, 3) or any value is outside its range
    in DOMAIN_SIZES (rooms 0-8, times 0-5, facilitators 0-9).

    Checks run in order, so each one can rely on the ones before it:
    array -> integer dtype -> shape -> value ranges.
    """
    _require(isinstance(pop, np.ndarray),
             f"population must be a NumPy array, got {type(pop).__name__}")
    _require(np.issubdtype(pop.dtype, np.integer),
             f"population must hold integers, got dtype {pop.dtype}")
    expected = (N_ACTIVITIES, N_COLUMNS)
    _require(pop.ndim == 3 and pop.shape[1:] == expected,
             f"population must have shape (N, {N_ACTIVITIES}, {N_COLUMNS}), got {pop.shape}")
    _require(pop.shape[0] >= 1, "population is empty (N = 0)")

    for column, (name, limit) in enumerate(zip(COLUMN_NAMES, DOMAIN_SIZES)):
        values = pop[..., column]  # every schedule, every activity, this column
        bad = (values < 0) | (values >= limit)
        if bad.any():
            schedule, activity = np.argwhere(bad)[0]
            raise ValueError(
                f"{name} values must be 0-{limit - 1}; schedule {schedule}, activity {activity} "
                f"has {values[schedule, activity]}"
            )


def check_schedule(schedule: Schedule) -> None:
    """Raise ValueError if schedule is not one (11, 3) integer array with every value in range.

    Same checks as check_population, run on a population of one.
    """
    if not isinstance(schedule, np.ndarray):
        raise ValueError(f"schedule must be a NumPy array, got {type(schedule).__name__}")
    try:
        check_population(schedule[np.newaxis])
    except ValueError as error:
        raise ValueError(f"bad schedule: {error}") from None


@dataclass(frozen=True)
class ActivityRow:
    """One activity of a schedule, with names instead of indices."""

    activity: str
    time: str
    room: str
    building: str
    facilitator: str
    enrollment: int
    capacity: int


class ScheduleView:
    """Read-only wrapper around one finished schedule, for printing and the GUI."""

    def __init__(self, schedule: Schedule, catalog: Catalog) -> None:
        """Store a copy of the schedule and the catalog.

        The copy is read-only, and the 11 rows are built once here, so later changes
        to the original array never show up in the view.

        Raises:
            TypeError: catalog is not a Catalog.
            ValueError: schedule is not (11, 3) or a value is out of range.
        """
        if not isinstance(catalog, Catalog):
            raise TypeError(f"catalog must be a Catalog, got {type(catalog).__name__}")
        check_schedule(schedule)

        self._schedule: Schedule = schedule.copy()
        self._schedule.flags.writeable = False
        self._catalog: Catalog = catalog

        rows: list[ActivityRow] = []
        for a, (room, time, facilitator) in enumerate(self._schedule.tolist()):
            rows.append(ActivityRow(
                activity=catalog.activity_names[a],
                time=catalog.time_names[time],
                room=catalog.room_names[room],
                building=catalog.building[room],
                facilitator=catalog.facilitator_names[facilitator],
                enrollment=catalog.enrollment[a],
                capacity=catalog.capacity[room],
            ))
        self._rows: tuple[ActivityRow, ...] = tuple(rows)
        self._by_name: dict[str, ActivityRow] = {row.activity: row for row in rows}

    def rows(self) -> list[ActivityRow]:
        """One ActivityRow per activity, in catalog order.

        A new list each call, so the caller can sort or slice it freely.
        """
        return list(self._rows)

    def activity(self, name: str) -> ActivityRow:
        """The row for one activity, e.g. view.activity("SLA101A").room.

        Raises:
            KeyError: name is not an activity in the catalog.
        """
        if name not in self._by_name:
            raise KeyError(f"unknown activity {name!r}; choose from {', '.join(self._by_name)}")
        return self._by_name[name]