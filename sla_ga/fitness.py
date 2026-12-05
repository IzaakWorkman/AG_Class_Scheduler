"""Appendix A fitness rules. Every point value comes from Scoring.

Each rule method returns (rule, who, points) entries, non-zero points only.
Rule ids are from Full Plan Section 7. "who" is one activity name, or two names
joined by "+" in catalog order for pair rules ("SLA101A+SLA191B").
"""

from collections import Counter
from itertools import combinations

import numpy as np

from sla_ga import optional_rules
from sla_ga.catalog import Catalog
from sla_ga.config import GAConfig
from sla_ga.schedule import check_population, check_schedule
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

# Rule id -> violation key. violations() counts an entry when its rule is here AND its points
# are negative. That one sign check covers "F4 at -0.2", "F3 at -0.1", "P6 at -0.25" and the
# -0.4 Roman/Beach entries of F6 and P5, because those rules only go negative in those cases.
# Optional rule entries (O1-O3) are not violations, except O1's penalties: O1 replaces F2 when
# room-size scaling is on, so violations() counts them as room_too_small / room_too_big.
_VIOLATION_OF: dict[str, str] = {
    "F1": "room_conflicts",
    "F2a": "room_too_small",
    "F2b": "room_too_big",
    "F2c": "room_too_big",
    "F3": "non_listed_facilitator",
    "F4": "facilitator_double_booked",
    "F5a": "facilitator_overloaded",
    "F5b": "facilitator_underloaded",
    "F6": "special_rule",
    "P2": "special_rule",
    "P4": "special_rule",
    "P5": "special_rule",
    "P6": "special_rule",
}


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
        for name, value, kind in (("catalog", catalog, Catalog),
                                  ("scoring", scoring, Scoring),
                                  ("config", config, GAConfig)):
            if not isinstance(value, kind):
                raise TypeError(f"{name} must be a {kind.__name__}, got {type(value).__name__}")
        self._catalog: Catalog = catalog
        self._scoring: Scoring = scoring
        self._config: GAConfig = config
        # room index -> True if the room is in a far building (Roman, Beach); used by F6 and P5
        self._far_room: list[bool] = [scoring.is_far_building(b) for b in catalog.building]

    def breakdown(self, schedule: Schedule) -> list[Entry]:
        """Call every rule method and return all their entries in one list.

        Raises:
            ValueError: schedule is not an (11, 3) integer array with every value in range.
        """
        check_schedule(schedule)
        entries: list[Entry] = []
        entries += self._room_conflicts(schedule)
        entries += self._room_size(schedule)
        entries += self._facilitator_preference(schedule)
        entries += self._facilitator_same_slot(schedule)
        entries += self._facilitator_total_load(schedule)
        entries += self._facilitator_consecutive(schedule)
        entries += self._sla_section_pairs(schedule)
        entries += self._sla_cross_pairs(schedule)
        entries += self._optional_rules(schedule)  # O1-O3, only the ones switched on in GAConfig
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
        With room-size scaling on, O1's penalties replace F2a-F2c (see _o1_violation).

        Raises:
            ValueError: schedule is not a valid (11, 3) schedule (from breakdown).
        """
        counts: ViolationCounts = dict.fromkeys(VIOLATION_KEYS, 0)
        for rule, who, points in self.breakdown(schedule):
            key = self._o1_violation(schedule, who) if rule == "O1" else _VIOLATION_OF.get(rule)
            if key is not None and points < 0:
                counts[key] += 1
        return counts

    def _o1_violation(self, schedule: Schedule, activity_name: str) -> str:
        """Which room-size violation an O1 penalty is. O1 uses one rule id for two cases,
        so split them the way F2 does: over capacity is room_too_small (F2a's test),
        an under-filled room is room_too_big. Positive O1 entries never reach here as
        violations, because violations() only counts negative points.
        """
        activity = self._catalog.activity_names.index(activity_name)  # O1 names it from the catalog
        rooms, _, _ = _columns(schedule)
        too_small = self._catalog.capacity[rooms[activity]] < self._catalog.enrollment[activity]
        return "room_too_small" if too_small else "room_too_big"

    # Helpers shared by the pair rules (F6, P1-P6)

    def _pair_name(self, a: int, b: int) -> str:
        """Two activity names joined by "+", in catalog order: "SLA101A+SLA191B"."""
        first, second = sorted((a, b))
        return f"{self._catalog.activity_names[first]}+{self._catalog.activity_names[second]}"

    def _hour_gap(self, times: list[int], a: int, b: int) -> int:
        """Hours between activities a and b (0 = same slot, 1 = back-to-back)."""
        hours = self._catalog.hours
        return abs(hours[times[a]] - hours[times[b]])

    def _far_mismatch(self, rooms: list[int], a: int, b: int) -> bool:
        """True if exactly one of the two activities is in a far building (Roman, Beach)."""
        return self._far_room[rooms[a]] != self._far_room[rooms[b]]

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
        """F2: capacity < enrollment -0.5, > 3x -0.4, > 1.5x -0.2, else +0.3.
        Strict comparisons, checked in that order. Skipped when config.room_size_scaling
        is on (O1 replaces it)."""
        if self._config.room_size_scaling:
            return []
        rooms, _, _ = _columns(s)
        size = self._scoring.room_size
        entries: list[Entry] = []
        for a in range(N_ACTIVITIES):
            capacity = self._catalog.capacity[rooms[a]]
            enrollment = self._catalog.enrollment[a]
            # very big (3x) before big (1.5x): every room over 3x is also over 1.5x
            if capacity < enrollment:
                rule, key = "F2a", "too_small"
            elif capacity > size["very_big_ratio"] * enrollment:
                rule, key = "F2b", "very_big"
            elif capacity > size["big_ratio"] * enrollment:
                rule, key = "F2c", "big"
            else:
                rule, key = "F2d", "good_fit"
            _add(entries, rule, self._catalog.activity_names[a], size[key])
        return entries

    def _facilitator_preference(self, s: Schedule) -> list[Entry]:
        """F3: preferred +0.5, other +0.2, unlisted -0.1, via catalog.facilitator_category."""
        _, _, facs = _columns(s)
        preference = self._scoring.facilitator_preference
        entries: list[Entry] = []
        for a in range(N_ACTIVITIES):
            category = self._catalog.facilitator_category(a, facs[a])  # preferred/other/unlisted
            _add(entries, "F3", self._catalog.activity_names[a], preference[category])
        return entries

    def _facilitator_same_slot(self, s: Schedule) -> list[Entry]:
        """F4: +0.2 if the facilitator has only this activity at this time, -0.2 if more."""
        _, times, facs = _columns(s)
        busy = Counter(zip(facs, times))  # (facilitator, time) -> activities they oversee then
        same_slot = self._scoring.facilitator_same_slot
        entries: list[Entry] = []
        for a in range(N_ACTIVITIES):
            # the count includes activity a itself, so 1 means "only this one"
            key = "only_one" if busy[facs[a], times[a]] == 1 else "double_booked"
            _add(entries, "F4", self._catalog.activity_names[a], same_slot[key])
        return entries

    def _facilitator_total_load(self, s: Schedule) -> list[Entry]:
        """F5a: -0.5 per activity if the facilitator has more than 4.
        F5b: -0.4 per activity when scoring.is_underloaded(fac, count)."""
        _, _, facs = _columns(s)
        total = Counter(facs)  # facilitator -> number of activities they oversee
        load = self._scoring.facilitator_load
        entries: list[Entry] = []
        for a in range(N_ACTIVITIES):
            fac, name = facs[a], self._catalog.activity_names[a]
            if total[fac] > load["max_activities"]:
                _add(entries, "F5a", name, load["over_max"])
            elif self._scoring.is_underloaded(fac, total[fac]):  # handles Tyler's exception
                _add(entries, "F5b", name, load["under_min"])
        return entries

    def _facilitator_consecutive(self, s: Schedule) -> list[Entry]:
        """F6: +0.5 per pair of a facilitator's activities in back-to-back slots,
        then a separate -0.4 entry if exactly one of the two rooms is Roman or Beach."""
        rooms, times, facs = _columns(s)
        consecutive = self._scoring.consecutive_slots
        entries: list[Entry] = []
        for a, b in combinations(range(N_ACTIVITIES), 2):  # each pair once, a < b
            if facs[a] != facs[b] or self._hour_gap(times, a, b) != 1:
                continue
            who = self._pair_name(a, b)
            _add(entries, "F6", who, consecutive["bonus"])
            if self._far_mismatch(rooms, a, b):
                _add(entries, "F6", who, consecutive["far_building_mismatch"])
        return entries

    def _sla_section_pairs(self, s: Schedule) -> list[Entry]:
        """P1-P4: SLA101 A/B and SLA191 A/B. More than 4 hours apart +0.5, same slot -0.5."""
        _, times, _ = _columns(s)
        section = self._scoring.section_pairs
        entries: list[Entry] = []
        for far_id, same_id, (a, b) in (("P1", "P2", self._catalog.sla101),
                                        ("P3", "P4", self._catalog.sla191)):
            gap = self._hour_gap(times, a, b)
            who = self._pair_name(a, b)
            if gap > section["far_apart_more_than_hours"]:  # strict: only 10 AM + 3 PM
                _add(entries, far_id, who, section["far_apart"])
            elif gap == 0:
                _add(entries, same_id, who, section["same_slot"])
        return entries

    def _sla_cross_pairs(self, s: Schedule) -> list[Entry]:
        """P5, P6 on all 4 (SLA101, SLA191) pairs: 1 hour apart +0.5 (then a separate -0.4
        Roman/Beach entry), 2 hours apart +0.25, same slot -0.25."""
        rooms, times, _ = _columns(s)
        cross = self._scoring.cross_pairs
        entries: list[Entry] = []
        for a in self._catalog.sla101:
            for b in self._catalog.sla191:  # 2 x 2 = 4 pairs, each scored once
                gap = self._hour_gap(times, a, b)
                who = self._pair_name(a, b)
                if gap == 1:
                    _add(entries, "P5", who, cross["consecutive"])
                    if self._far_mismatch(rooms, a, b):
                        _add(entries, "P5", who, cross["far_building_mismatch"])
                elif gap == 2:
                    _add(entries, "P6", who, cross["one_hour_gap"])
                elif gap == 0:
                    _add(entries, "P6", who, cross["same_slot"])
        return entries

    def _optional_rules(self, s: Schedule) -> list[Entry]:
        """Call the optional_rules.py functions whose config switch is on.

        With every switch off this adds nothing, so the score is the base rubric.
        O1 replaces F2: _room_size already returns no entries when room_size_scaling is on.
        """
        catalog, scoring, config = self._catalog, self._scoring, self._config
        entries: list[Entry] = []
        if config.room_size_scaling:
            entries += optional_rules.room_size_scaling_rows(s, catalog, scoring)   # O1
        if config.time_preferences:
            entries += optional_rules.time_preference_rows(s, catalog, scoring)     # O2
        if config.equipment:
            entries += optional_rules.equipment_rows(s, catalog, scoring)           # O3
        return entries
