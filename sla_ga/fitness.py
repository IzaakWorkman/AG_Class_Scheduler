"""Appendix A fitness rules. Every point value comes from Scoring.

Each rule method returns (rule, who, points) entries, non-zero points only.
Rule ids are from Full Plan Section 7. "who" is one activity name, or two names
joined by "+" in catalog order for pair rules ("SLA101A+SLA191B").
"""

from collections import Counter

import numpy as np

from sla_ga.catalog import Catalog
from sla_ga.config import GAConfig
from sla_ga.schedule import check_population
from sla_ga.scoring import Scoring
from sla_ga.types import N_ACTIVITIES, Entry, FitnessArray, Population, Schedule, ViolationCounts

# violations() returns these keys, in this order (Shared Definitions 5).
VIOLATION_KEYS: tuple[str, ...] = (
    "room_conflicts",
    "facilitator_double_booked",
    "facilitator_overloaded",
    "facilitator_underloaded",
    "room_too_small",
    "room_too_big",
    "non_listed_facilitator",
    "special_rule",
)



def _add(entries: list[Entry], rule: str, who: str, points: float) -> None:
    """Append (rule, who, points) unless points is 0 (possible in a changed scoring file)."""
    if points:
        entries.append((rule, who, points))


def _columns(s: Schedule) -> tuple[list[int], list[int], list[int]]:
    """The schedule's rooms, times and facilitators as three lists of 11 plain ints."""
    rooms, times, facs = s.T.tolist()  # s.T is (3, 11); tolist() turns np.int8 into int
    return rooms, times, facs


class FitnessEvaluator:
    """Scores schedules with the Appendix A rubric, plus the optional rules that are switched on."""

    def __init__(self, catalog: Catalog, scoring: Scoring, config: GAConfig) -> None:
        """Store the catalog, the scoring values and the config (for the optional rule switches).

        Raises:
            TypeError: an argument is not a Catalog, Scoring or GAConfig.
        """
        for name, value, kind in (("catalog", catalog, Catalog), ("scoring", scoring, Scoring),
                                  ("config", config, GAConfig)):
            if not isinstance(value, kind):
                raise TypeError(f"{name} must be a {kind.__name__}, got {type(value).__name__}")
        self._catalog = catalog
        self._scoring = scoring
        self._config = config

    def breakdown(self, schedule: Schedule) -> list[Entry]:
        """Call every rule method and return all their entries in one list.

        Raises:
            ValueError: schedule is not an (11, 3) integer array with every value in range.
        """
        # reuse check_population by treating one schedule as a population of 1
        try:
            check_population(schedule[np.newaxis] if isinstance(schedule, np.ndarray) else schedule)
        except ValueError as error:
            raise ValueError(f"bad schedule: {error}") from None
        entries: list[Entry] = []
        entries += self._room_conflicts(schedule)
        entries += self._room_size(schedule)
        # Tasks 2.2-2.4: add the other rule methods here as they are finished.
        return entries

    def score(self, schedule: Schedule) -> float:
        """Total fitness: the sum of the points in breakdown(schedule)."""
        return float(sum(points for _, _, points in self.breakdown(schedule)))

    def score_all(self, population: Population) -> FitnessArray:
        """score() for every schedule; returns an array of N floats.

        Raises:
            ValueError: population is not an (N, 11, 3) integer array with every value in range.
        """
        check_population(population)
        return np.array([self.score(s) for s in population], dtype=np.float64)

    def violations(self, schedule: Schedule) -> ViolationCounts:
        """Count penalty entries from breakdown. Always all VIOLATION_KEYS, 0 when none.

        room_conflicts: F1 | facilitator_double_booked: F4 at -0.2 | facilitator_overloaded: F5a
        facilitator_underloaded: F5b | room_too_small: F2a | room_too_big: F2b, F2c
        non_listed_facilitator: F3 at -0.1 | special_rule: P2, P4, P6 at -0.25, every -0.4 mismatch
        """
        raise NotImplementedError

    # Rule methods, one per rule group

    def _room_conflicts(self, s: Schedule) -> list[Entry]:
        """F1: -0.5 once for each activity sharing a room and time with another."""
        rooms, times, _ = _columns(s)
        slot_use = Counter(zip(rooms, times))  # (room, time) -> number of activities there
        entries: list[Entry] = []
        for a in range(N_ACTIVITIES):
            if slot_use[rooms[a], times[a]] > 1:
                _add(entries, "F1", self._catalog.activity_names[a], self._scoring.room_conflict)
        return entries

    def _room_size(self, s: Schedule) -> list[Entry]:
        """F2: capacity < enrollment -0.5, > 3x -0.4, > 1.5x -0.2, else +0.3 (strict, in that order).
        Skipped when config.room_size_scaling is on (O1 replaces it)."""
        if self._config.room_size_scaling:
            return []
        rooms, _, _ = _columns(s)
        size = self._scoring.room_size
        entries: list[Entry] = []
        for a in range(N_ACTIVITIES):
            cap = self._catalog.capacity[rooms[a]]
            enr = self._catalog.enrollment[a]
            # very big (3x) before big (1.5x): every room over 3x is also over 1.5x
            if cap < enr:
                rule, key = "F2a", "too_small"
            elif cap > size["very_big_ratio"] * enr:
                rule, key = "F2b", "very_big"
            elif cap > size["big_ratio"] * enr:
                rule, key = "F2c", "big"
            else:
                rule, key = "F2d", "good_fit"
            _add(entries, rule, self._catalog.activity_names[a], size[key])
        return entries

    def _facilitator_preference(self, s: Schedule) -> list[Entry]:
        """F3: preferred +0.5, other +0.2, unlisted -0.1, via catalog.facilitator_category."""
        raise NotImplementedError

    def _facilitator_same_slot(self, s: Schedule) -> list[Entry]:
        """F4: +0.2 if the facilitator has only this activity at this time, -0.2 if more."""
        raise NotImplementedError

    def _facilitator_total_load(self, s: Schedule) -> list[Entry]:
        """F5a: -0.5 per activity if the facilitator has more than 4.
        F5b: -0.4 per activity when scoring.is_underloaded(f, count)."""
        raise NotImplementedError

    def _facilitator_consecutive(self, s: Schedule) -> list[Entry]:
        """F6: +0.5 per pair of a facilitator's activities in back-to-back slots,
        then a separate -0.4 entry if exactly one of the two rooms is Roman or Beach."""
        raise NotImplementedError

    def _sla_section_pairs(self, s: Schedule) -> list[Entry]:
        """P1-P4: SLA101 A/B and SLA191 A/B. More than 4 hours apart +0.5, same slot -0.5."""
        raise NotImplementedError

    def _sla_cross_pairs(self, s: Schedule) -> list[Entry]:
        """P5, P6 on all 4 (SLA101, SLA191) pairs: 1 hour apart +0.5 (then a separate -0.4
        Roman/Beach entry), 2 hours apart +0.25, same slot -0.25."""
        raise NotImplementedError

    def _optional_rules(self, s: Schedule) -> list[Entry]:
        """Call the optional_rules.py functions whose config switch is on."""
        raise NotImplementedError