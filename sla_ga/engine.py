"""The generation loop. The engine prints nothing; it sends a GenerationStats to its listeners."""

import threading
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from sla_ga.catalog import Catalog
from sla_ga.config import GAConfig
from sla_ga.fake_evaluator import FakeEvaluator
from sla_ga.fitness import FitnessEvaluator
from sla_ga.operators import (
    Crossover, MutationRateTracker, Mutator, Pairing, make_crossover, make_pairing,
)
from sla_ga.schedule import random_population
from sla_ga.scoring import Scoring
from sla_ga.types import (
    FitnessArray, Generator, IndexPair, Listener, ParentSet, Population, Schedule,
    StopCheck, ViolationCounts,
)

PAUSE_POLL_SECONDS = 0.05


@dataclass(frozen=True)
class GenerationStats:
    """One record per generation, sent to every listener."""

    generation: int
    best: float
    average: float
    worst: float
    improvement_pct: float | None   # None at generation 0
    mutation_rate: float
    best_schedule: Schedule         # a copy, shape (11, 3)
    violations: ViolationCounts     # of the best schedule
    timestamp: datetime


@dataclass(frozen=True)
class RunResult:
    """What run() returns when the run ends."""

    best_schedule: Schedule
    best_fitness: float
    generations: int
    stop_reason: str
    history: list[GenerationStats]
    seed: int


class GAEngine:
    """Owns the population and runs the GA loop.

    Next population = best half (unchanged) + mutated children, so its size never changes.
    """

    def __init__(self, config: GAConfig, catalog: Catalog, scoring: Scoring) -> None:
        """Validate the config; pick a seed if none was given
        (np.random.SeedSequence().entropy % 2**32); make the generator
        (np.random.Generator(np.random.PCG64DXSM(seed))); build the evaluator, pairing,
        crossover, mutator and tracker; create and score generation 0.
        Generation 0's stats are sent by run(), because listeners are added after __init__.

        Raises:
            ValueError: the config is invalid (from config.validate).
        """
        config.validate()
        self._config: GAConfig = config
        self._catalog: Catalog = catalog
        self._scoring: Scoring = scoring
        self.seed: int = config.seed if config.seed is not None else int(np.random.SeedSequence().entropy % 2**32)
        self._rng: Generator = np.random.Generator(np.random.PCG64DXSM(self.seed))
        # Task 3.2: swap FakeEvaluator for FitnessEvaluator here.
        self._evaluator: FitnessEvaluator = FakeEvaluator(catalog, scoring, config)
        self._pairing: Pairing = make_pairing(config)
        self._crossover: Crossover = make_crossover(config)
        self._mutator: Mutator = Mutator(config.mutation_rate)
        self._tracker: MutationRateTracker = MutationRateTracker()
        self._population: Population = random_population(self._rng, config.population_size)
        self._fitness: FitnessArray = self._evaluator.score_all(self._population)
        self._generation: int = 0
        self._listeners: list[Listener] = []
        self._paused: threading.Event = threading.Event()   # set = paused
        self._stopped: threading.Event = threading.Event()  # set = stop requested
        self._history: list[GenerationStats] = []
        self._last_halve_generation: int | None = None
        self._step_lock: threading.Lock = threading.Lock()

    def add_listener(self, func: Listener) -> None:
        """Register a function to call with each GenerationStats.

        Raises:
            TypeError: func is not callable.
        """
        if not callable(func):
            raise TypeError(f"listener must be callable, got {type(func).__name__}")
        self._listeners.append(func)

    def step(self) -> GenerationStats:
        """Run one generation, in this order: _keep_best_half -> pair -> _make_children ->
        mutate children -> score children -> combine -> build GenerationStats and send it
        to every listener. Returns the stats."""
        with self._step_lock:  # the GUI's Step button and run() may both call this
            self._send_generation_zero()
            prev_average = self._history[-1].average

            parents, parent_fitness = self._keep_best_half()
            pairs = self._pairing.pair(parent_fitness, len(parents) // 2, self._rng)
            children = self._make_children(parents, pairs)
            self._mutator.mutate(children, self._rng)
            child_fitness = self._evaluator.score_all(children)

            self._population = np.concatenate((parents, children))
            self._fitness = np.concatenate((parent_fitness, child_fitness))
            self._generation += 1

            average = float(self._fitness.mean())
            return self._send(self._improvement_pct(prev_average, average))

    def run(self) -> RunResult:
        """Send generation 0's stats to the listeners, then call step() until _should_stop()
        is true (or stop() was called). Waits while paused, checking the flags between
        generations. Returns a RunResult."""
        with self._step_lock:
            self._send_generation_zero()
        while True:
            while self._paused.is_set():
                self._stopped.wait(PAUSE_POLL_SECONDS)  # stop() clears the pause, ending this wait
            if self._stopped.is_set():
                reason = f"stopped by user at generation {self._generation}"
                break
            done, reason = self._should_stop()
            if done:
                break
            self.step()

        best = int(np.argmax(self._fitness))
        return RunResult(
            best_schedule=self._population[best].copy(),
            best_fitness=float(self._fitness[best]),
            generations=self._generation,
            stop_reason=reason,
            history=list(self._history),
            seed=self.seed,
        )

    def set_mutation_rate(self, rate: float) -> None:
        """Called by the GUI: applies from the next generation and is recorded in the tracker.

        Raises:
            ValueError: rate not in (0, 1].
        """
        old = self._mutator.get_rate()
        self._mutator.set_rate(rate)
        self._tracker.record(self._generation, old, rate, "manual")

    def pause(self) -> None:
        """Ask run() to wait before the next generation."""
        self._paused.set()

    def resume(self) -> None:
        """Let a paused run() continue."""
        self._paused.clear()

    def stop(self) -> None:
        """Ask run() to finish after the current generation (also releases a pause)."""
        self._stopped.set()
        self._paused.clear()

    def _keep_best_half(self) -> ParentSet:
        """Sort by fitness; return copies of the top N/2 schedules and their scores."""
        order = np.argsort(-self._fitness, kind="stable")[: len(self._fitness) // 2]
        return self._population[order], self._fitness[order]  # fancy indexing copies

    def _make_children(self, parents: Population, pairs: list[IndexPair]) -> Population:
        """crossover.cross on every pair; stack both children into one new (N/2, 11, 3) array."""
        return np.stack([child for i, j in pairs for child in self._crossover.cross(parents[i], parents[j], self._rng)])

    def _improvement_pct(self, prev_avg: float, avg: float) -> float:
        """(avg - prev_avg) / max(abs(prev_avg), 0.000001) * 100."""
        return (avg - prev_avg) / max(abs(prev_avg), 0.000001) * 100

    def _should_stop(self) -> StopCheck:
        """(True, reason) when generation >= min_generations and improvement <
        improvement_threshold, or at max_generations. Calls _maybe_halve first, which
        can keep the run going."""
        config = self._config
        if self._generation >= config.max_generations:
            return True, f"reached the generation cap ({config.max_generations})"
        improvement = self._history[-1].improvement_pct
        if (self._generation >= config.min_generations and improvement is not None
                and improvement < config.improvement_threshold):
            if self._maybe_halve():
                return False, ""
            return True, (f"average fitness improved {improvement:.3f}% (under "
                          f"{config.improvement_threshold}%) at generation {self._generation}")
        return False, ""

    def _maybe_halve(self) -> bool:
        """If auto_halve is on and the run would stop, halve the rate instead (not below
        min_mutation_rate, at most once per halve_wait generations), record it in the
        tracker and return True."""
        config = self._config
        if not config.auto_halve:
            return False
        last = self._last_halve_generation
        if last is not None and self._generation - last < config.halve_wait:
            return True  # give the last halving time to work before judging the plateau
        old = self._mutator.get_rate()
        new = max(old / 2, config.min_mutation_rate)
        if new >= old:
            return False  # already at the floor: let the run stop
        self._mutator.set_rate(new)
        self._tracker.record(self._generation, old, new, "auto-halve")
        self._last_halve_generation = self._generation
        return True

    def _send_generation_zero(self) -> None:
        """Send generation 0's stats once, before the first step (GUI may step before run)."""
        if not self._history:
            self._send(None)

    def _send(self, improvement_pct: float | None) -> GenerationStats:
        """Build this generation's stats, keep them in the history and send them to every listener."""
        best = int(np.argmax(self._fitness))
        best_schedule = self._population[best].copy()
        stats = GenerationStats(
            generation=self._generation,
            best=float(self._fitness[best]),
            average=float(self._fitness.mean()),
            worst=float(self._fitness.min()),
            improvement_pct=improvement_pct,
            mutation_rate=self._mutator.get_rate(),
            best_schedule=best_schedule,
            violations=self._evaluator.violations(best_schedule),
            timestamp=datetime.now(),
        )
        self._history.append(stats)
        for listener in self._listeners:
            listener(stats)
        return stats
