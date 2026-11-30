"""Every point value and threshold from scoring.json."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from sla_ga.catalog import Catalog
from sla_ga.checks import is_int, is_number, require
from sla_ga.types import DOMAIN_SIZES, Band, LoadExceptions, ScoreTable, TimePreferences

# The keys each table section must have: no more, no fewer (catches typos like "very_bigg").
TABLE_KEYS: Final = {
    "room_size": {"too_small", "big_ratio", "big", "very_big_ratio", "very_big", "good_fit"},
    "facilitator_preference": {"preferred", "other", "unlisted"},
    "facilitator_same_slot": {"only_one", "double_booked"},
    "facilitator_load": {"max_activities", "over_max", "min_activities", "under_min"},
    "consecutive_slots": {"bonus", "far_building_mismatch"},
    "section_pairs": {"far_apart_more_than_hours", "far_apart", "same_slot"},
    "cross_pairs": {"consecutive", "far_building_mismatch", "one_hour_gap", "same_slot"},
    "equipment": {"all_met", "some_met", "none_met"},
}

_, N_TIMES, N_FACILITATORS = DOMAIN_SIZES


def _check_index(kind: str, value: int, size: int) -> None:
    """Raise IndexError unless 0 <= value < size, e.g. a facilitator index 0-9."""
    if not 0 <= value < size:
        raise IndexError(f"{kind} index must be 0-{size - 1}, got {value}")


@dataclass(frozen=True)
class Scoring:
    """Point values for the fitness rules. Loaded once, never changes during a run.

    Example: scoring.room_size["big"] is -0.2.
    """

    room_conflict: float                 # F1
    room_size: ScoreTable                # F2a-F2d
    facilitator_preference: ScoreTable   # F3
    facilitator_same_slot: ScoreTable    # F4
    facilitator_load: ScoreTable         # F5a, F5b
    consecutive_slots: ScoreTable        # F6
    section_pairs: ScoreTable            # P1-P4
    cross_pairs: ScoreTable              # P5, P6
    far_buildings: set[str]              # Roman, Beach

    # From "optional"
    room_size_bands: list[Band]          # O1, highest minimum rate first
    room_size_too_small: float           # O1
    equipment: ScoreTable                # O3

    _min_activities_exceptions: LoadExceptions   # facilitator index -> exempt below this count
    _time_preferences: TimePreferences           # facilitator index -> time index -> points (O2)

    @classmethod
    def load(cls, path: Path, catalog: Catalog) -> Scoring:
        """Read the JSON, turn facilitator and time names into indices, build a Scoring,
        call validate(catalog) and return it.

        Raises:
            FileNotFoundError: the file does not exist.
            ValueError: the file is not valid JSON, a key is missing, or a facilitator
                or time name is not in the catalog.
        """
        path = Path(path)  # also accept a str, e.g. config.scoring_path
        if not path.is_file():
            raise FileNotFoundError(f"Scoring file not found: {path}")

        # read json and ensure file closes safely
        try:
            with path.open(encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}: not valid JSON ({error})") from None

        # name -> index lookups from the catalog, so the JSON can use names
        fac_index = {name: i for i, name in enumerate(catalog.facilitator_names)}
        time_index = {name: i for i, name in enumerate(catalog.time_names)}

        try:
            optional = data["optional"]
            size_bands = optional["room_size_bands"]

            # "Tyler": 2 -> {7: 2}
            exceptions: LoadExceptions = {}
            for name, below in data["min_activities_exceptions"].items():
                require(name in fac_index,
                        f"{path}: min_activities_exceptions: unknown facilitator {name!r}")
                exceptions[fac_index[name]] = below

            # "Glen": {"10 AM": 0.1} -> {1: {0: 0.1}}
            time_prefs: TimePreferences = {}
            for name, by_time in optional["time_preferences"].items():
                require(name in fac_index,
                        f"{path}: optional.time_preferences: unknown facilitator {name!r}")
                points_at: dict[int, float] = {}
                for time_name, points in by_time.items():
                    require(time_name in time_index,
                            f"{path}: optional.time_preferences.{name}: "
                            f"unknown time {time_name!r}; "
                            f"choose from {', '.join(catalog.time_names)}")
                    points_at[time_index[time_name]] = points
                time_prefs[fac_index[name]] = points_at

            # [[0.83, 0.8], ...] -> [(0.83, 0.8), ...]; a pair that isn't 2 long fails in validate
            bands: list[Band] = [tuple(band) for band in size_bands["bands"]]

            # build the Scoring, one keyword argument per field
            scoring = cls(
                room_conflict=data["room_conflict"],
                room_size=dict(data["room_size"]),
                facilitator_preference=dict(data["facilitator_preference"]),
                facilitator_same_slot=dict(data["facilitator_same_slot"]),
                facilitator_load=dict(data["facilitator_load"]),
                consecutive_slots=dict(data["consecutive_slots"]),
                section_pairs=dict(data["section_pairs"]),
                cross_pairs=dict(data["cross_pairs"]),
                far_buildings=set(data["far_buildings"]),
                room_size_bands=bands,
                room_size_too_small=size_bands["too_small"],
                equipment=dict(optional["equipment"]),
                _min_activities_exceptions=exceptions,
                _time_preferences=time_prefs,
            )
        except KeyError as error:
            raise ValueError(f"{path}: missing key {error}") from None
        except (AttributeError, TypeError) as error:
            # e.g. a section that should be {...} is a number or a list
            raise ValueError(f"{path}: a section has the wrong shape ({error})") from None

        # prefix validate's messages with the file, so the user knows which copy is wrong
        try:
            scoring.validate(catalog)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from None
        return scoring

    def validate(self, catalog: Catalog) -> None:
        """Raise ValueError if a value is not a number, a far building is not in the catalog,
        or room_size_bands are not in descending order of minimum rate.

        Runs the checks below in order; each _check_ method's docstring lists what it checks.
        Point signs are not checked, so a copied file can try a different fitness function.
        """
        self._check_tables()
        self._check_thresholds()
        self._check_far_buildings(catalog)
        self._check_bands()
        self._check_exceptions(catalog)
        self._check_time_preferences(catalog)

    # validate() steps

    def _check_tables(self) -> None:
        """Every table has exactly its TABLE_KEYS; every value (and the two single values)
        is a finite number."""
        require(is_number(self.room_conflict),
                f"room_conflict must be a number, got {self.room_conflict!r}")
        require(is_number(self.room_size_too_small),
                f"optional.room_size_bands.too_small must be a number, "
                f"got {self.room_size_too_small!r}")
        for section, expected in TABLE_KEYS.items():
            table = getattr(self, section)
            missing = expected - table.keys()
            unknown = table.keys() - expected
            require(not missing, f"{section}: missing {', '.join(sorted(missing))}")
            require(not unknown, f"{section}: unknown key {', '.join(sorted(unknown))}")
            for key, value in table.items():
                require(is_number(value), f"{section}.{key} must be a number, got {value!r}")

    def _check_thresholds(self) -> None:
        """The numbers the rules compare against make sense:
        1 <= min_activities <= max_activities (whole numbers), 1 < big_ratio < very_big_ratio
        (F2 checks very big before big), and far_apart_more_than_hours >= 0."""
        load = self.facilitator_load
        for key in ("max_activities", "min_activities"):
            require(is_int(load[key]) and load[key] >= 1,
                    f"facilitator_load.{key} must be a whole number >= 1, got {load[key]!r}")
        require(load["min_activities"] <= load["max_activities"],
                f"facilitator_load.min_activities ({load['min_activities']}) must be "
                f"<= max_activities ({load['max_activities']})")

        size = self.room_size
        require(1 < size["big_ratio"] < size["very_big_ratio"],
                f"room_size needs 1 < big_ratio < very_big_ratio, "
                f"got {size['big_ratio']} and {size['very_big_ratio']}")

        far_apart = self.section_pairs["far_apart_more_than_hours"]
        require(far_apart >= 0,
                f"section_pairs.far_apart_more_than_hours must be >= 0, got {far_apart}")

    def _check_far_buildings(self, catalog: Catalog) -> None:
        """Every far building is a building in the catalog (or F6/P5 penalties could never fire)."""
        known = set(catalog.building)
        for name in self.far_buildings:
            require(name in known,
                    f"far_buildings: unknown building {name!r}; "
                    f"choose from {', '.join(sorted(known))}")

    def _check_bands(self) -> None:
        """Room size bands (O1): [min rate, points] pairs, rates in [0, 1], strictly
        descending, and the last starts at 0.0 so every rate <= 1.0 finds a band."""
        require(len(self.room_size_bands) >= 1, "optional.room_size_bands.bands is empty")
        for band in self.room_size_bands:
            require(len(band) == 2 and all(is_number(v) for v in band),
                    f"each room size band must be [min rate, points], got {list(band)!r}")
            require(0 <= band[0] <= 1, f"room size band min rate must be 0-1, got {band[0]}")
        rates = [min_rate for min_rate, _ in self.room_size_bands]
        require(all(higher > lower for higher, lower in zip(rates, rates[1:])),
                f"room size bands must be in strictly descending order of min rate, got {rates}")
        require(rates[-1] == 0,
                f"the last room size band must start at 0.0 so every rate finds a band, "
                f"got {rates[-1]}")

    def _check_exceptions(self, catalog: Catalog) -> None:
        """Underload exceptions (Tyler: 2): facilitator index in range,
        value a whole number >= 1."""
        for facilitator, below in self._min_activities_exceptions.items():
            require(0 <= facilitator < N_FACILITATORS,
                    f"min_activities_exceptions: facilitator index {facilitator} out of range")
            require(is_int(below) and below >= 1,
                    f"min_activities_exceptions for {catalog.facilitator_names[facilitator]} "
                    f"must be a whole number >= 1, got {below!r}")

    def _check_time_preferences(self, catalog: Catalog) -> None:
        """Time preferences (O2): facilitator and time indices in range, points are numbers."""
        for facilitator, by_time in self._time_preferences.items():
            require(0 <= facilitator < N_FACILITATORS,
                    f"time_preferences: facilitator index {facilitator} out of range")
            name = catalog.facilitator_names[facilitator]
            for time, points in by_time.items():
                require(0 <= time < N_TIMES,
                        f"time_preferences.{name}: time index {time} out of range")
                require(is_number(points),
                        f"time_preferences.{name}.{catalog.time_names[time]} must be a number, "
                        f"got {points!r}")

    # Lookups the fitness rules use

    def is_underloaded(self, facilitator: int, count: int) -> bool:
        """True when the -0.4 underload penalty applies.

        count < facilitator_load["min_activities"] (3), unless count is below the
        facilitator's exception value (Tyler: no penalty at 1, penalty at 2).

        Raises:
            IndexError: facilitator is not 0-9.
            ValueError: count < 1.
        """
        _check_index("facilitator", facilitator, N_FACILITATORS)
        if count < 1:
            raise ValueError(
                f"count must be >= 1 (only facilitators with activities are checked), got {count}")

        exempt_below = self._min_activities_exceptions.get(int(facilitator))
        if exempt_below is not None and count < exempt_below:
            return False
        return count < self.facilitator_load["min_activities"]

    def is_far_building(self, building: str) -> bool:
        """True if building is in far_buildings (Roman, Beach)."""
        return building in self.far_buildings

    def time_preference(self, facilitator: int, time: int) -> float:
        """Points for this facilitator at this time slot; 0.0 if none listed (optional rule O2).

        Raises:
            IndexError: facilitator is not 0-9 or time is not 0-5.
        """
        _check_index("facilitator", facilitator, N_FACILITATORS)
        _check_index("time", time, N_TIMES)
        return self._time_preferences.get(int(facilitator), {}).get(int(time), 0.0)
