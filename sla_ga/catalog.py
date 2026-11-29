"""Fixed problem data: activities, rooms, times and facilitators."""

from dataclasses import dataclass
from pathlib import Path
import json

import warnings
from sla_ga.types import DOMAIN_SIZES,N_ACTIVITIES


@dataclass(frozen=True)
class Catalog:
    """All facts from sla_catalog.json, as lists in index order. Never changes after loading."""

    # Activities (index 0-10)
    activity_names: list[str]
    enrollment: list[int]
    activity_equipment: list[set[str]]
    sla101: list[int]                 # activity indices of SLA101A, SLA101B
    sla191: list[int]                 # activity indices of SLA191A, SLA191B

    # Rooms (index 0-8)
    room_names: list[str]
    capacity: list[int]
    building: list[str]
    room_equipment: list[set[str]]

    # Times (index 0-5)
    hours: list[int]                  # 10-15, so a slot gap is a subtraction
    time_names: list[str]

    # Facilitators (index 0-9)
    facilitator_names: list[str]

    # Per activity: facilitator indices from its "preferred" and "other" lists
    _preferred: list[set[int]]
    _other: list[set[int]]

    @classmethod
    def load(cls, path: Path) -> Catalog:
        """Read the JSON, turn names into index lists, build a Catalog, call validate() and return it.

        Raises:
            FileNotFoundError: the file does not exist.
            ValueError: a key is missing or a name in a preferred/other/sla list is unknown.
        """
        if not path.is_file():
            raise FileNotFoundError(f"Catalog file not found: {path}")

        # read json and ensure file closes safely
        with path.open(encoding="utf-8") as f:
            data = json.load(f)

        try:
            # build lookup tables mapping names to index

            # facilitators: data["facilitators"] is a list of names
            fac_index = {name: i for i, name in enumerate(data["facilitators"])}

            # activities: data["activities"] is a list of dicts, so take each one's name
            act_index = {activity["name"]: i for i, activity in enumerate(data["activities"])}

            # lists for specific room information
            room_names: list[str] = []
            building: list[str] = []
            capacity: list[int] = []
            room_equipment: list[set[str]] = []

            # loop through rooms and fill the lists
            for room in data["rooms"]:
                room_names.append(room["name"])
                building.append(room["building"])
                capacity.append(room["capacity"])
                room_equipment.append(set(room["equipment"]))

            # lists for specific activity requirements
            activity_names: list[str] = []
            enrollment: list[int] = []
            activity_equipment: list[set[str]] = []
            preferred: list[set[int]] = []
            other: list[set[int]] = []

            # loop through activities and fill the lists
            for activity in data["activities"]:
                activity_names.append(activity["name"])
                enrollment.append(activity["enrollment"])
                activity_equipment.append(set(activity["equipment"]))
                preferred.append({fac_index[name] for name in activity["preferred"]})
                other.append({fac_index[name] for name in activity["other"]})

            # SLA101 and SLA191 sections: activity names -> activity indices
            sla101 = [act_index[name] for name in data["sla101"]]
            sla191 = [act_index[name] for name in data["sla191"]]

            # build the Catalog, one keyword argument per field
            catalog = cls(
                activity_names=activity_names,
                enrollment=enrollment,
                activity_equipment=activity_equipment,
                sla101=sla101,
                sla191=sla191,
                room_names=room_names,
                capacity=capacity,
                building=building,
                room_equipment=room_equipment,
                hours=data["hours"],
                time_names=data["times"],
                facilitator_names=data["facilitators"],
                _preferred=preferred,
                _other=other,
            )
        except KeyError as error:
            raise ValueError(f"{path}: missing key or unknown name {error}") from None

        catalog.validate()
        return catalog


    def validate(self) -> None:
        """Raise ValueError on bad data; warn (warnings.warn) on a facilitator in both lists.

        - counts match DOMAIN_SIZES and N_ACTIVITIES
        - every capacity and enrollment is a positive whole number
        - no duplicate room, activity or facilitator names
        - hours are in strictly ascending order
        - sla101 and sla191 each list 2 different activities, none shared
        - SLA449 lists Zeldin as preferred and other: warn, don't raise
        """

        #check item counts
        n_rooms, n_times, n_facilitators = DOMAIN_SIZES

        counts = [
            ("rooms", n_rooms, len(self.room_names)),
            ("room buildings", n_rooms, len(self.building)),
            ("room capacities", n_rooms, len(self.capacity)),
            ("room equipment lists", n_rooms, len(self.room_equipment)),
            ("times", n_times, len(self.time_names)),
            ("hours", n_times, len(self.hours)),
            ("facilitators", n_facilitators, len(self.facilitator_names)),
            ("activities", N_ACTIVITIES, len(self.activity_names)),
            ("enrollments", N_ACTIVITIES, len(self.enrollment)),
            ("activity equipment lists", N_ACTIVITIES, len(self.activity_equipment)),
            ("preferred lists", N_ACTIVITIES, len(self._preferred)),
            ("other lists", N_ACTIVITIES, len(self._other)),
        ]
        for what, expected, actual in counts:
            if actual != expected:
                raise ValueError(f"expected {expected} {what}, got {actual}")

        #capacities and enrollments are positive whole numbers
        for name, seats in zip(self.room_names, self.capacity):
            if not isinstance(seats, int) or seats <= 0:
                raise ValueError(f"room {name}: capacity must be a positive whole number, got {seats!r}")

        for name, students in zip(self.activity_names, self.enrollment):
            if not isinstance(students, int) or students <= 0:
                raise ValueError(f"activity {name}: enrollment must be a positive whole number, got {students!r}")

        #Check for duplicate names
        name_lists = [
            ("room", self.room_names),
            ("activity", self.activity_names),
            ("facilitator", self.facilitator_names),
        ]
        for what, names in name_lists:
            if len(set(names)) != len(names):
                repeats = sorted({name for name in names if names.count(name) > 1})
                raise ValueError(f"duplicate {what} names: {', '.join(repeats)}")

        #hours must be strictly ascending (rules find time gaps by subtracting hours)
        for earlier, later in zip(self.hours, self.hours[1:]):
            if not earlier < later:
                raise ValueError(f"hours must be strictly ascending, got {self.hours}")

        #Check to verify SLA101 and SLA191 each have exactly 2 different activities, none shared
        sections = [("sla101", self.sla101), ("sla191", self.sla191)]
        for what, indices in sections:
            if len(indices) != 2 or len(set(indices)) != 2:
                raise ValueError(f"{what} must list 2 different activities, got {indices}")

        if set(self.sla101) & set(self.sla191):
            raise ValueError("an activity cannot be in both sla101 and sla191")

        #check for when a facilitator is in both preferred and other: warn only (preferred is checked first)
        for a, (pref, oth) in enumerate(zip(self._preferred, self._other)):
            both = pref & oth
            if both:
                names = sorted(self.facilitator_names[f] for f in both)
                warnings.warn(
                    f"{self.activity_names[a]}: {', '.join(names)} listed as preferred and other; preferred wins",
                    stacklevel=2,
                )

    def facilitator_category(self, activity: int, facilitator: int) -> str:
        """Return "preferred", "other" or "unlisted" (preferred checked first).

        Raises:
            IndexError: activity or facilitator is out of range.
        """
        if not 0 <= activity < len(self.activity_names):
            raise IndexError(f"activity index must be 0-{len(self.activity_names) - 1}, got {activity}")
        if not 0 <= facilitator < len(self.facilitator_names):
            raise IndexError(f"facilitator index must be 0-{len(self.facilitator_names) - 1}, got {facilitator}")

        # preferred is checked first, so a facilitator in both lists (Zeldin on SLA449) counts as preferred
        if facilitator in self._preferred[activity]:
            return "preferred"
        if facilitator in self._other[activity]:
            return "other"
        return "unlisted"
