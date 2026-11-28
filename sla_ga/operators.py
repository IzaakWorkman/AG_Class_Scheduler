"""GA parts the engine plugs together: pairing, crossover and mutation.

None of these change the parent array; they only read it.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
from scipy.special import softmax

from sla_ga.config import GAConfig
from sla_ga.types import (
    DOMAIN_SIZES, N_ACTIVITIES, ChildPair, FitnessArray, Generator, IndexPair, Population,
    RateChange, Schedule,
)

REDRAW_TRIES = 10


def _check_pair_args(fitness: FitnessArray, n_pairs: int) -> None:
    """Shared Pairing.pair argument check."""
    if n_pairs < 1:
        raise ValueError(f"n_pairs must be at least 1, got {n_pairs}")
    if len(fitness) < 2:
        raise ValueError(f"need at least 2 parents to pair, got {len(fitness)}")


def _distinct_pairs(draw: Callable[[int], np.ndarray], n: int, n_pairs: int, rng: Generator) -> list[IndexPair]:
    """Draw n_pairs (i, j) with draw(size) -> parent indices; redraw j where i == j.

    After REDRAW_TRIES the few pairs still matching get a uniformly random different j,
    so a parent that wins nearly every draw can't loop forever.
    """
    first = draw(n_pairs)
    second = draw(n_pairs)
    for _ in range(REDRAW_TRIES):
        same = first == second
        if not same.any():
            break
        second[same] = draw(int(same.sum()))
    same = first == second
    second[same] = (second[same] + rng.integers(1, n, int(same.sum()))) % n
    return list(zip(first.tolist(), second.tolist()))


# Pairing: chooses which best-half parents breed together

class Pairing(ABC):
    """Base class. Every pairing method returns index pairs into the best-half parents."""

    @abstractmethod
    def pair(self, fitness: FitnessArray, n_pairs: int, rng: Generator) -> list[IndexPair]:
        """Return n_pairs (i, j) pairs with i != j.

        Raises:
            ValueError: n_pairs < 1 or fitness has fewer than 2 entries.
        """
        ...


class SoftmaxPairing(Pairing):
    """Default (required). Softmax over fitness gives each parent's chance; redraw j if i == j."""

    def __init__(self, temperature: float) -> None:
        """Store the temperature.

        Raises:
            ValueError: temperature <= 0.
        """
        if not temperature > 0:
            raise ValueError(f"temperature must be greater than 0, got {temperature}")
        self._temperature: float = temperature

    def pair(self, fitness: FitnessArray, n_pairs: int, rng: Generator) -> list[IndexPair]:
        """Draw pairs with probabilities scipy.special.softmax(fitness / temperature);
        if both picks match, redraw the second (up to 10 tries)."""
        _check_pair_args(fitness, n_pairs)
        n = len(fitness)
        probs = softmax(np.asarray(fitness, dtype=np.float64) / self._temperature)
        return _distinct_pairs(lambda size: rng.choice(n, size=size, p=probs), n, n_pairs, rng)


class TournamentPairing(Pairing):
    """Comparison run: each parent is the best of k random picks."""

    def __init__(self, k: int = 3) -> None:
        """Store k.

        Raises:
            ValueError: k < 1.
        """
        if k < 1:
            raise ValueError(f"tournament size k must be at least 1, got {k}")
        self._k: int = k

    def pair(self, fitness: FitnessArray, n_pairs: int, rng: Generator) -> list[IndexPair]:
        """Each pick: k random indices, keep the fittest. Pairs with i != j."""
        _check_pair_args(fitness, n_pairs)
        n = len(fitness)
        fitness = np.asarray(fitness)

        def draw(size: int) -> np.ndarray:
            entrants = rng.integers(0, n, (size, self._k))
            return entrants[np.arange(size), np.argmax(fitness[entrants], axis=1)]

        return _distinct_pairs(draw, n, n_pairs, rng)


class RandomPairing(Pairing):
    """Comparison run: every parent equally likely."""

    def pair(self, fitness: FitnessArray, n_pairs: int, rng: Generator) -> list[IndexPair]:
        """Uniform random pairs with i != j; fitness is only used for its length."""
        _check_pair_args(fitness, n_pairs)
        n = len(fitness)
        return _distinct_pairs(lambda size: rng.integers(0, n, size), n, n_pairs, rng)


# Crossover: builds two children from two parents

def _check_parents(parent_a: Schedule, parent_b: Schedule) -> None:
    """Shared Crossover.cross argument check."""
    shape = (N_ACTIVITIES, len(DOMAIN_SIZES))
    if parent_a.shape != shape or parent_b.shape != shape:
        raise ValueError(f"parents must both have shape {shape}, got {parent_a.shape} and {parent_b.shape}")


class Crossover(ABC):
    """Base class. Every crossover method returns two new arrays; the parents are never changed."""

    @abstractmethod
    def cross(self, parent_a: Schedule, parent_b: Schedule, rng: Generator) -> ChildPair:
        """Return (child_1, child_2) as new arrays.

        Raises:
            ValueError: the parents are not both shape (11, 3).
        """
        ...


class SinglePointCrossover(Crossover):
    """Default. Cut row c drawn from 1-10: child 1 = A[:c] + B[c:], child 2 = B[:c] + A[c:]."""

    def cross(self, parent_a: Schedule, parent_b: Schedule, rng: Generator) -> ChildPair:
        """Single-point crossover at an activity boundary."""
        _check_parents(parent_a, parent_b)
        cut = int(rng.integers(1, N_ACTIVITIES))  # 1-10
        child_1 = np.concatenate((parent_a[:cut], parent_b[cut:]))
        child_2 = np.concatenate((parent_b[:cut], parent_a[cut:]))
        return child_1, child_2


class UniformCrossover(Crossover):
    """Each activity row comes from A or B at 50/50; child 2 gets the other parent's row."""

    def cross(self, parent_a: Schedule, parent_b: Schedule, rng: Generator) -> ChildPair:
        """Uniform crossover, one coin flip per activity row."""
        _check_parents(parent_a, parent_b)
        from_a = (rng.random(N_ACTIVITIES) < 0.5)[:, None]
        return np.where(from_a, parent_a, parent_b), np.where(from_a, parent_b, parent_a)


def make_pairing(config: GAConfig) -> Pairing:
    """Build the pairing class named by config.pairing ("softmax", "tournament", "random").

    Raises:
        ValueError: unknown name.
    """
    match config.pairing:
        case "softmax":
            return SoftmaxPairing(config.temperature)
        case "tournament":
            return TournamentPairing()
        case "random":
            return RandomPairing()
    raise ValueError(f"unknown pairing {config.pairing!r}; choose softmax, tournament or random")


def make_crossover(config: GAConfig) -> Crossover:
    """Build the crossover class named by config.crossover ("single_point", "uniform").

    Raises:
        ValueError: unknown name.
    """
    match config.crossover:
        case "single_point":
            return SinglePointCrossover()
        case "uniform":
            return UniformCrossover()
    raise ValueError(f"unknown crossover {config.crossover!r}; choose single_point or uniform")


# Mutation

def _check_rate(rate: float) -> None:
    """Raise ValueError unless 0 < rate <= 1 (NaN fails too)."""
    if not 0 < rate <= 1:
        raise ValueError(f"mutation rate must be greater than 0 and at most 1, got {rate}")


class Mutator:
    """Holds the current mutation rate and mutates children in place."""

    def __init__(self, rate: float) -> None:
        """Store the rate.

        Raises:
            ValueError: rate not in (0, 1].
        """
        _check_rate(rate)
        self._rate: float = rate

    def mutate(self, children: Population, rng: Generator) -> int:
        """For every room, time and facilitator in every child: with chance rate, replace it
        with a different random value from its range in DOMAIN_SIZES:
        new = (old + rng.integers(1, size)) % size. Changes children in place;
        returns how many genes changed."""
        rate = self._rate  # read once, so a GUI change mid-call can't mix two rates
        sizes = np.array(DOMAIN_SIZES)
        hit = rng.random(children.shape) < rate
        offsets = rng.integers(1, sizes, size=children.shape)
        children[hit] = ((children.astype(np.int64) + offsets) % sizes)[hit]
        return int(hit.sum())

    def set_rate(self, rate: float) -> None:
        """Change the rate.

        Raises:
            ValueError: rate not in (0, 1].
        """
        _check_rate(rate)
        self._rate = rate

    def get_rate(self) -> float:
        """The current rate."""
        return self._rate


class MutationRateTracker:
    """Remembers every mutation rate change, for the log, CSV and GUI chart."""

    def __init__(self) -> None:
        """Start with no entries."""
        self._entries: list[RateChange] = []

    def record(self, generation: int, old: float, new: float, reason: str) -> None:
        """Add one (generation, old rate, new rate, reason) entry."""
        self._entries.append((generation, old, new, reason))

    def history(self) -> list[RateChange]:
        """A copy of every entry, oldest first."""
        return list(self._entries)
