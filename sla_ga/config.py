"""Every GA setting in one validated object."""

from dataclasses import dataclass
from typing import Final

PAIRINGS: Final = ("softmax", "tournament", "random")
CROSSOVERS: Final = ("single_point", "uniform")
MIN_POPULATION: Final = 250
MIN_GENERATIONS: Final = 100


def _require(ok: bool, message: str) -> None:
    """Raise ValueError(message) unless ok."""
    if not ok:
        raise ValueError(message)


def _is_int(value: object) -> bool:
    """True for an int that is not a bool (bool is a subclass of int)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    """True for an int or float that is not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass
class GAConfig:
    """All run settings. Allowed values are in Shared Definitions 2."""

    catalog_path: str = "data/sla_catalog.json"
    scoring_path: str = "data/scoring.json"
    population_size: int = 252
    seed: int | None = None
    mutation_rate: float = 0.01
    temperature: float = 1.0
    pairing: str = "softmax"              # "softmax" | "tournament" | "random"
    crossover: str = "single_point"       # "single_point" | "uniform"
    max_generations: int = 1000
    min_generations: int = 100
    improvement_threshold: float = 1.0    # percent
    auto_halve: bool = False
    min_mutation_rate: float = 0.0003125  # 0.01 / 32
    halve_wait: int = 20

    # Optional fitness rules
    room_size_scaling: bool = False
    time_preferences: bool = False
    equipment: bool = False

    def validate(self) -> None:
        """Raise ValueError if any setting is outside its allowed range.

        - population_size >= 250 and a multiple of 4
        - 0 < mutation_rate <= 1 and 0 < min_mutation_rate <= mutation_rate
        - temperature > 0
        - min_generations >= 100 and max_generations >= min_generations
        - improvement_threshold > 0, halve_wait >= 1
        - pairing and crossover are one of the allowed strings
        - seed is None or an int >= 0 (NumPy's PCG64DXSM rejects negative seeds)
        - catalog_path and scoring_path are non-empty strings
        - auto_halve and the three optional rule switches are bools

        Checks run in order and the first failure is raised. Every message names
        the field and shows the bad value with !r, so "252" (text) and 252 differ.
        """
        # Paths: whether the files exist is checked by Catalog.load and Scoring.load.
        for name in ("catalog_path", "scoring_path"):
            value = getattr(self, name)
            _require(isinstance(value, str) and value.strip() != "",
                     f"{name} must be a non-empty string, got {value!r}")

        _require(_is_int(self.population_size) and self.population_size >= MIN_POPULATION,
                 f"population_size must be an int >= {MIN_POPULATION}, got {self.population_size!r}")
        _require(self.population_size % 4 == 0,
                 f"population_size must be a multiple of 4, got {self.population_size}")

        _require(self.seed is None or (_is_int(self.seed) and self.seed >= 0),
                 f"seed must be None or an int >= 0, got {self.seed!r}")

        # 0 < x <= 1 is False for NaN, so NaN is rejected here too.
        _require(_is_number(self.mutation_rate) and 0 < self.mutation_rate <= 1,
                 f"mutation_rate must be a number in (0, 1], got {self.mutation_rate!r}")
        _require(_is_number(self.min_mutation_rate) and self.min_mutation_rate > 0,
                 f"min_mutation_rate must be a number > 0, got {self.min_mutation_rate!r}")
        _require(self.min_mutation_rate <= self.mutation_rate,
                 f"mutation_rate must be >= min_mutation_rate ({self.min_mutation_rate:g}), "
                 f"got {self.mutation_rate:g}")

        _require(_is_number(self.temperature) and self.temperature > 0,
                 f"temperature must be a number > 0, got {self.temperature!r}")

        _require(_is_int(self.min_generations) and self.min_generations >= MIN_GENERATIONS,
                 f"min_generations must be an int >= {MIN_GENERATIONS}, got {self.min_generations!r}")
        _require(_is_int(self.max_generations) and self.max_generations >= self.min_generations,
                 f"max_generations must be an int >= min_generations ({self.min_generations}), "
                 f"got {self.max_generations!r}")

        _require(_is_number(self.improvement_threshold) and self.improvement_threshold > 0,
                 f"improvement_threshold must be a percent > 0, got {self.improvement_threshold!r}")
        _require(_is_int(self.halve_wait) and self.halve_wait >= 1,
                 f"halve_wait must be an int >= 1, got {self.halve_wait!r}")

        _require(self.pairing in PAIRINGS,
                 f"pairing must be one of {', '.join(PAIRINGS)}; got {self.pairing!r}")
        _require(self.crossover in CROSSOVERS,
                 f"crossover must be one of {', '.join(CROSSOVERS)}; got {self.crossover!r}")

        for name in ("auto_halve", "room_size_scaling", "time_preferences", "equipment"):
            value = getattr(self, name)
            _require(isinstance(value, bool), f"{name} must be True or False, got {value!r}")