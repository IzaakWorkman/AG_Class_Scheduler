"""Tkinter GUI (optional, +5). Run from the repo root with: python -m gui.app

The engine runs on a background thread and puts each GenerationStats on a queue;
the window reads the queue on a timer, so it never freezes. The engine thread waits until the
window has taken each generation, so every generation is shown and Pause / Stop act at once.
"""

import shutil
import threading
import time
import tkinter as tk
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from cli import CROSSOVERS, PAIRINGS
from gui import charts
from sla_ga.catalog import Catalog
from sla_ga.config import GAConfig
from sla_ga.engine import GAEngine, GenerationStats, RunResult
from sla_ga.report import BEST_NAME, CSV_NAME, GROUP_OPTIONS, SHOW_OPTIONS, SORT_OPTIONS, Reporter
from sla_ga.scoring import Scoring
from sla_ga.types import RateChange

POLL_MS = 30   # also the run's pace: one generation per poll
CHART_SECONDS = 0.2
OUTPUT_DIR = Path("output")
OK_BG, BAD_BG = "white", "#f6c6c6"

CHART_TABS = ("Fitness Over Generations", "Constraint Violations", "Course Load", "Room Utilization")
MATRIX_COLUMNS = ("Generation", "Best", "Average", "Worst", "Improvement %", "Mutation Rate")
STATUS_FIELDS = ("Generation", "Best Fitness", "Improvement", "Stop Reason")
# Schedule tab dropdowns: Title Case labels (Shared Definitions 3) -> Reporter option values.
SCHEDULE_CHOICES: dict[str, dict[str, str]] = {
    "Show": dict(zip(("Show First 6", "Show All"), SHOW_OPTIONS, strict=True)),
    "Sort By": dict(zip(("Sort By Time", "Sort By Activity"), SORT_OPTIONS, strict=True)),
    "Group By": dict(zip(("No Grouping", "Group By Building", "Group By Facilitator"), GROUP_OPTIONS, strict=True)),
}
SCHEDULE_DEFAULTS = {"Show": "all", "Sort By": "time", "Group By": "none"}


def _is_int(text: str) -> bool:
    try:
        int(text)
    except ValueError:
        return False
    return True


# Field label -> check on its text (validate_inputs). A check may raise ValueError, which counts as bad.
CHECKS: dict[str, Callable[[str], bool]] = {
    "Population Size": lambda v: int(v) >= 250 and int(v) % 4 == 0,
    "Random Seed": lambda v: v.strip() == "" or (_is_int(v) and int(v) >= 0),
    "Max Generations": lambda v: int(v) >= 100,
    "Softmax Temperature": lambda v: float(v) > 0,
    "Mutation Rate": lambda v: 0 < float(v) <= 1,
}

# state -> buttons enabled in it (Start and Step in "idle" also need valid inputs)
BUTTON_STATES = {
    "Start": {"idle"},
    "Pause / Resume": {"running", "paused"},
    "Step One Generation": {"idle", "paused"},
    "Stop": {"running", "paused"},
    "Reset": {"running", "paused", "finished"},
    "Export Fitness CSV": {"running", "paused", "finished"},
    "Save Best Schedule": {"finished"},
}


class App:
    """The main window: control panels on one side, result tabs on the other."""

    def __init__(self, root: tk.Tk) -> None:
        """Store the root window, build the controls and tabs, start poll_queue."""
        self._root: tk.Tk = root
        self._engine: GAEngine | None = None
        self._stats_queue: Queue[GenerationStats] = Queue()
        self._reporter: Reporter | None = None

        self._state = "idle"                        # idle | running | paused | finished
        self._catalog: Catalog | None = None
        self._thread: threading.Thread | None = None
        self._result: RunResult | None = None
        self._error: Exception | None = None
        self._run_dir: Path | None = None
        self._history: list[GenerationStats] = []
        self._rate_changes: list[RateChange] = []
        self._manual_rate: float | None = None      # last rate set from the window, to label tracker entries
        self._charts_dirty = False
        self._last_chart = 0.0
        self._closing = False                       # set by _end_thread so a waiting _enqueue lets go

        self._vars: dict[str, tk.Variable] = {}
        self._entries: dict[str, tk.Entry] = {}
        self._locked: list[tk.Widget] = []          # disabled while a run exists
        self._buttons: dict[str, ttk.Button] = {}

        root.title("SLA Activity Scheduler")
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)
        self.build_controls()
        self.build_tabs()
        self._set_state("idle")
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.after(POLL_MS, self.poll_queue)

    # Layout

    def build_controls(self) -> None:
        """Panels with title-case labels:
        Run Settings (Population Size, Random Seed, Max Generations, Pairing Method,
            Crossover Method, Softmax Temperature)
        Mutation (Mutation Rate, Halve Rate, Auto Halve, Mutation Rate Tracker)
        Optional Rules (Room Size Scaling, Time Preferences, Equipment Requirements)
        Run Controls (Start, Pause / Resume, Step One Generation, Stop, Reset)"""
        defaults = GAConfig()
        side = ttk.Frame(self._root, padding=8)
        side.grid(row=0, column=0, sticky="ns")

        run = ttk.LabelFrame(side, text="Run Settings", padding=6)
        run.pack(fill="x", pady=(0, 6))
        self._field(run, "Population Size", str(defaults.population_size))
        self._field(run, "Random Seed", "" if defaults.seed is None else str(defaults.seed))
        self._field(run, "Max Generations", str(defaults.max_generations))
        self._choice(run, "Pairing Method", PAIRINGS, defaults.pairing)
        self._choice(run, "Crossover Method", CROSSOVERS, defaults.crossover)
        self._field(run, "Softmax Temperature", str(defaults.temperature))

        mutation = ttk.LabelFrame(side, text="Mutation", padding=6)
        mutation.pack(fill="x", pady=(0, 6))
        rate = self._field(mutation, "Mutation Rate", str(defaults.mutation_rate), locked=False)
        rate.bind("<Return>", lambda _event: self._apply_rate())
        ttk.Button(mutation, text="Halve Rate", command=self._halve_rate).grid(row=1, column=0, sticky="w", pady=2)
        self._check(mutation, "Auto Halve", defaults.auto_halve, row=1, column=1)
        ttk.Label(mutation, text="Mutation Rate Tracker").grid(row=2, column=0, columnspan=2, sticky="w")
        self._tracker_list = tk.Listbox(mutation, height=6, width=46)
        self._tracker_list.grid(row=3, column=0, columnspan=2, sticky="ew")

        rules = ttk.LabelFrame(side, text="Optional Rules", padding=6)
        rules.pack(fill="x", pady=(0, 6))
        for label, on in (("Room Size Scaling", defaults.room_size_scaling),
                          ("Time Preferences", defaults.time_preferences),
                          ("Equipment Requirements", defaults.equipment)):
            self._check(rules, label, on)

        controls = ttk.LabelFrame(side, text="Run Controls", padding=6)
        controls.pack(fill="x")
        commands = {
            "Start": self.start_run,
            "Pause / Resume": self._toggle_pause,
            "Step One Generation": self._step_one,
            "Stop": self._stop,
            "Reset": self._reset,
            "Export Fitness CSV": lambda: self._save_copy(CSV_NAME, ".csv"),
            "Save Best Schedule": lambda: self._save_copy(BEST_NAME, ".txt"),
        }
        for i, (label, command) in enumerate(commands.items()):
            button = ttk.Button(controls, text=label, command=command)
            button.grid(row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
            self._buttons[label] = button

    def build_tabs(self) -> None:
        """Tabs: Fitness Over Generations, Fitness Matrix, Schedule, Constraint Violations,
        Course Load, Room Utilization; plus the status bar (Generation, Best Fitness,
        Improvement, Stop Reason)."""
        notebook = self._notebook = ttk.Notebook(self._root)
        notebook.grid(row=0, column=1, sticky="nsew", padx=(0, 8), pady=8)
        notebook.bind("<<NotebookTabChanged>>", lambda _event: self._redraw())
        self._figures: dict[str, tuple[Figure, FigureCanvasTkAgg]] = {}

        def chart_tab(title: str) -> None:
            frame = ttk.Frame(notebook)
            notebook.add(frame, text=title)
            figure = Figure(figsize=(7, 4.5), layout="constrained")
            canvas = FigureCanvasTkAgg(figure, master=frame)
            canvas.get_tk_widget().pack(fill="both", expand=True)
            self._figures[title] = (figure, canvas)

        chart_tab("Fitness Over Generations")

        matrix = ttk.Frame(notebook)
        notebook.add(matrix, text="Fitness Matrix")
        self._matrix = ttk.Treeview(matrix, columns=MATRIX_COLUMNS, show="headings")
        for column in MATRIX_COLUMNS:
            self._matrix.heading(column, text=column)
            self._matrix.column(column, width=100, anchor="e")
        scroll = ttk.Scrollbar(matrix, orient="vertical", command=self._matrix.yview)
        self._matrix.configure(yscrollcommand=scroll.set)
        self._matrix.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        schedule = ttk.Frame(notebook, padding=4)
        notebook.add(schedule, text="Schedule")
        options = ttk.Frame(schedule)
        options.pack(fill="x")
        for label, choices in SCHEDULE_CHOICES.items():
            ttk.Label(options, text=label).pack(side="left", padx=(0, 4))
            var = tk.StringVar(value=next(k for k, v in choices.items() if v == SCHEDULE_DEFAULTS[label]))
            box = ttk.Combobox(options, textvariable=var, values=list(choices), state="readonly", width=20)
            box.pack(side="left", padx=(0, 12))
            box.bind("<<ComboboxSelected>>", lambda _event: self._show_schedule())
            self._vars[label] = var
        self._schedule_text = tk.Text(schedule, font=("Consolas", 10), wrap="none", state="disabled")
        self._schedule_text.pack(fill="both", expand=True, pady=(4, 0))

        for title in CHART_TABS[1:]:
            chart_tab(title)

        bar = ttk.Frame(self._root, padding=(8, 0, 8, 6))
        bar.grid(row=1, column=0, columnspan=2, sticky="ew")
        self._status: dict[str, tk.StringVar] = {}
        for name in STATUS_FIELDS:
            ttk.Label(bar, text=f"{name}:").pack(side="left")
            self._status[name] = tk.StringVar(value="-")
            ttk.Label(bar, textvariable=self._status[name], width=60 if name == "Stop Reason" else 10).pack(
                side="left", padx=(2, 12))

    def _field(self, parent: ttk.Frame, label: str, value: str, locked: bool = True) -> tk.Entry:
        """Label + text entry on the next grid row; re-validates on every keystroke."""
        row = parent.grid_size()[1]
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=1)
        var = tk.StringVar(value=value)
        entry = tk.Entry(parent, textvariable=var, width=14, bg=OK_BG)
        entry.grid(row=row, column=1, sticky="ew", pady=1)
        var.trace_add("write", lambda *_: self.validate_inputs())
        self._vars[label], self._entries[label] = var, entry
        if locked:
            self._locked.append(entry)
        return entry

    def _choice(self, parent: ttk.Frame, label: str, values: tuple[str, ...], value: str) -> None:
        """Label + read-only dropdown on the next grid row."""
        row = parent.grid_size()[1]
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=1)
        var = tk.StringVar(value=value)
        box = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=12)
        box.grid(row=row, column=1, sticky="ew", pady=1)
        self._vars[label] = var
        self._locked.append(box)

    def _check(self, parent: ttk.Frame, label: str, value: bool, row: int | None = None, column: int = 0) -> None:
        """Checkbox, on the next grid row unless a position is given."""
        var = tk.BooleanVar(value=value)
        box = ttk.Checkbutton(parent, text=label, variable=var)
        box.grid(row=parent.grid_size()[1] if row is None else row, column=column, sticky="w")
        self._vars[label] = var
        self._locked.append(box)

    # Inputs and state

    def validate_inputs(self) -> bool:
        """Highlight bad fields and keep Start disabled until all pass:
        Population Size >= 250 and a multiple of 4, 0 < Mutation Rate <= 1,
        Softmax Temperature > 0, Max Generations >= 100. Returns True if all pass."""
        all_ok = True
        for label, check in CHECKS.items():
            try:
                ok = bool(check(self._vars[label].get()))
            except ValueError:
                ok = False
            self._entries[label].configure(bg=OK_BG if ok else BAD_BG)
            all_ok = all_ok and ok
        if self._state == "idle" and self._buttons:
            for label in ("Start", "Step One Generation"):
                self._buttons[label].state(["!disabled"] if all_ok else ["disabled"])
        return all_ok

    def _make_config(self) -> GAConfig:
        """GAConfig from the (already validated) fields."""
        v = {label: var.get() for label, var in self._vars.items()}
        return GAConfig(
            population_size=int(v["Population Size"]),
            seed=int(v["Random Seed"]) if v["Random Seed"].strip() else None,
            mutation_rate=float(v["Mutation Rate"]),
            temperature=float(v["Softmax Temperature"]),
            pairing=v["Pairing Method"],
            crossover=v["Crossover Method"],
            max_generations=int(v["Max Generations"]),
            auto_halve=v["Auto Halve"],
            room_size_scaling=v["Room Size Scaling"],
            time_preferences=v["Time Preferences"],
            equipment=v["Equipment Requirements"],
        )

    def _set_state(self, state: str) -> None:
        """Enable the buttons and fields that make sense in this state."""
        self._state = state
        for label, button in self._buttons.items():
            usable = state in BUTTON_STATES[label]
            if label == "Save Best Schedule":
                usable = usable and self._result is not None
            button.state(["!disabled"] if usable else ["disabled"])
        for widget in self._locked:
            if isinstance(widget, ttk.Combobox):
                widget.configure(state="readonly" if state == "idle" else "disabled")
            elif isinstance(widget, ttk.Checkbutton):
                widget.state(["!disabled"] if state == "idle" else ["disabled"])
            else:
                widget.configure(state="normal" if state == "idle" else "disabled")
        if state == "idle":
            self.validate_inputs()
        self._status["Stop Reason"].set({"running": "Running", "paused": "Paused"}.get(state, self._status["Stop Reason"].get()))

    # Running

    def start_run(self, paused: bool = False) -> None:
        """Build the GAEngine and its Reporter (Shared Definitions 6), add a listener that
        puts each GenerationStats on the queue, and run the engine on a background thread.
        When the run ends, call write_best and close."""
        if self._state != "idle" or not self.validate_inputs():
            return
        try:
            config = self._make_config()
            catalog = Catalog.load(Path(config.catalog_path))
            scoring = Scoring.load(Path(config.scoring_path), catalog)
            engine = GAEngine(config, catalog, scoring)
            name = f"run_{datetime.now():%Y%m%d-%H%M%S}_seed{engine.seed}"
            run_dir, n = OUTPUT_DIR / name, 2
            while run_dir.exists():  # Reset + Start within a second with the same seed: never overwrite a run
                run_dir, n = OUTPUT_DIR / f"{name}_{n}", n + 1
            reporter = Reporter(run_dir, catalog, config)
        except Exception as error:  # show any setup failure instead of a silent traceback
            messagebox.showerror("Cannot Start Run", f"{type(error).__name__}: {error}")
            return

        engine.add_listener(reporter.on_generation)
        engine.add_listener(self._enqueue)
        if paused:
            engine.pause()
        self._engine, self._reporter, self._catalog, self._run_dir = engine, reporter, catalog, run_dir
        self._result = self._error = None
        self._vars["Random Seed"].set(str(engine.seed))  # show the seed so the run can be repeated
        self._thread = threading.Thread(target=self._run_engine, daemon=True)
        self._thread.start()
        self._set_state("paused" if paused else "running")

    def _run_engine(self) -> None:
        """Background thread: run to the end, then write best_schedule.txt. Never touches Tk."""
        try:
            result = self._engine.run()
            self._reporter.write_best(result)
            self._result = result
        except Exception as error:  # handed to the window by poll_queue
            self._error = error
        finally:
            self._reporter.close()

    def _enqueue(self, stats: GenerationStats) -> None:
        """Engine listener. On the run thread, wait until the window has taken the stats, so the
        engine can't race ahead of the display (a generation takes ~5 ms, a redraw far longer).
        Step One Generation calls it on the Tk thread, which must never wait on itself."""
        self._stats_queue.put(stats)
        while (threading.current_thread() is self._thread and not self._stats_queue.empty()
               and not self._closing):
            time.sleep(0.002)

    def poll_queue(self) -> None:
        """Every ~100 ms: take new stats from the queue and update labels, tables and charts
        (charts redraw at most every 200 ms)."""
        try:
            thread_done = self._thread is not None and not self._thread.is_alive()  # check before draining
            new = self._drain_queue()
            for stats in new:
                self._add_generation(stats)
            if new:
                self._charts_dirty = True
            if self._charts_dirty and (thread_done or time.monotonic() - self._last_chart >= CHART_SECONDS):
                self._redraw()
            if thread_done and self._state in ("running", "paused"):
                self._finish()
        finally:
            self._root.after(POLL_MS, self.poll_queue)

    def _drain_queue(self) -> list[GenerationStats]:
        new = []
        while True:
            try:
                new.append(self._stats_queue.get_nowait())
            except Empty:
                return new

    def _add_generation(self, stats: GenerationStats) -> None:
        """Record one generation: history, Fitness Matrix row, tracker entry, status bar."""
        if self._history and stats.mutation_rate != self._history[-1].mutation_rate:
            old, new = self._history[-1].mutation_rate, stats.mutation_rate
            reason = "manual" if new == self._manual_rate else "auto-halve"
            self._rate_changes.append((stats.generation, old, new, reason))
            self._tracker_list.insert("end", f"Gen {stats.generation}: {old:g} -> {new:g} ({reason})")
            self._tracker_list.see("end")
            self._vars["Mutation Rate"].set(f"{new:g}")
        self._history.append(stats)

        improvement = "" if stats.improvement_pct is None else f"{stats.improvement_pct:.3f}"
        row = self._matrix.insert("", "end", values=(
            stats.generation, f"{stats.best:.2f}", f"{stats.average:.2f}", f"{stats.worst:.2f}",
            improvement, f"{stats.mutation_rate:g}"))
        self._matrix.see(row)

        self._status["Generation"].set(str(stats.generation))
        self._status["Best Fitness"].set(f"{stats.best:.2f}")
        self._status["Improvement"].set("-" if stats.improvement_pct is None else f"{stats.improvement_pct:.2f}%")

    def _redraw(self) -> None:
        """Redraw the chart on the visible tab and the schedule text from the latest stats.
        Hidden charts are drawn when their tab is selected (each draw takes ~40 ms)."""
        self._charts_dirty, self._last_chart = False, time.monotonic()
        if not self._history:
            return
        latest = self._history[-1]
        draws = {
            "Fitness Over Generations": lambda ax: charts.draw_fitness(ax, self._history, self._rate_changes),
            "Constraint Violations": lambda ax: charts.draw_violations(ax, latest.violations),
            "Course Load": lambda ax: charts.draw_course_load(ax, latest.best_schedule, self._catalog),
            "Room Utilization": lambda ax: charts.draw_room_utilization(ax, latest.best_schedule, self._catalog),
        }
        visible = self._notebook.tab(self._notebook.select(), "text")
        for title, draw in draws.items():
            if title != visible:
                continue
            figure, canvas = self._figures[title]
            figure.clear()  # also drops twin axes a chart function added
            ax = figure.add_subplot()
            try:
                draw(ax)
            except Exception as error:  # one broken chart must not stop the run's display
                ax.text(0.5, 0.5, f"Chart error:\n{type(error).__name__}: {error}",
                        ha="center", va="center", transform=ax.transAxes, wrap=True)
            canvas.draw_idle()
        self._show_schedule()

    def _show_schedule(self) -> None:
        """Schedule tab: the latest best schedule in the chosen show / sort / group."""
        if not self._history or self._reporter is None:
            return
        try:
            show, sort_by, group_by = (SCHEDULE_CHOICES[k][self._vars[k].get()] for k in SCHEDULE_CHOICES)
            text = self._reporter.format_schedule(self._history[-1].best_schedule, show, sort_by, group_by)
        except Exception as error:
            text = f"Cannot show the schedule: {type(error).__name__}: {error}"
        self._schedule_text.configure(state="normal")
        self._schedule_text.delete("1.0", "end")
        self._schedule_text.insert("1.0", text)
        self._schedule_text.configure(state="disabled")

    def _finish(self) -> None:
        """The run thread ended: show why, and allow saving."""
        if self._error is not None:
            self._status["Stop Reason"].set("Run failed")
            self._set_state("finished")
            messagebox.showerror("Run Failed", f"{type(self._error).__name__}: {self._error}")
            return
        self._status["Stop Reason"].set(self._result.stop_reason)
        self._set_state("finished")

    # Buttons

    def _toggle_pause(self) -> None:
        if self._state == "running":
            self._engine.pause()
            self._set_state("paused")
        elif self._state == "paused":
            self._engine.resume()
            self._set_state("running")

    def _step_one(self) -> None:
        """Idle: start a paused run (shows generation 0). Paused: run one generation."""
        if self._state == "idle":
            self.start_run(paused=True)
        elif self._state == "paused" and self._history:  # generation 0 already sent by run()
            try:
                self._engine.step()
            except Exception as error:
                messagebox.showerror("Step Failed", f"{type(error).__name__}: {error}")

    def _stop(self) -> None:
        if self._engine is not None:
            self._engine.stop()

    def _reset(self) -> None:
        """Stop any run and clear every result, back to idle."""
        self._end_thread()
        self._drain_queue()
        self._engine = self._reporter = self._thread = self._result = self._error = self._run_dir = None
        self._history.clear()
        self._rate_changes.clear()
        self._manual_rate = None
        self._tracker_list.delete(0, "end")
        self._matrix.delete(*self._matrix.get_children())
        self._schedule_text.configure(state="normal")
        self._schedule_text.delete("1.0", "end")
        self._schedule_text.configure(state="disabled")
        for figure, canvas in self._figures.values():
            figure.clear()
            canvas.draw_idle()
        for var in self._status.values():
            var.set("-")
        self._restore_defaults()
        self._set_state("idle")

    def _restore_defaults(self) -> None:
        """Put every setting back to its GAConfig default (Reset). Auto-halve and manual rate
        changes write the current rate into Mutation Rate, so it must not carry over."""
        d = GAConfig()
        for label, value in {
            "Population Size": d.population_size, "Random Seed": "" if d.seed is None else d.seed,
            "Max Generations": d.max_generations, "Pairing Method": d.pairing,
            "Crossover Method": d.crossover, "Softmax Temperature": d.temperature,
            "Mutation Rate": d.mutation_rate, "Auto Halve": d.auto_halve,
            "Room Size Scaling": d.room_size_scaling, "Time Preferences": d.time_preferences,
            "Equipment Requirements": d.equipment,
        }.items():
            self._vars[label].set(value if isinstance(value, bool) else str(value))
        for label, choices in SCHEDULE_CHOICES.items():
            self._vars[label].set(next(k for k, v in choices.items() if v == SCHEDULE_DEFAULTS[label]))

    def _apply_rate(self) -> None:
        """Enter in Mutation Rate (or Halve Rate) during a run: use the new rate from the next generation."""
        if self._engine is None or self._state not in ("running", "paused"):
            return
        try:
            rate = float(self._vars["Mutation Rate"].get())
            self._manual_rate = rate
            self._engine.set_mutation_rate(rate)
        except ValueError as error:
            messagebox.showerror("Bad Mutation Rate", str(error))

    def _halve_rate(self) -> None:
        try:
            rate = float(self._vars["Mutation Rate"].get()) / 2
        except ValueError:
            return
        self._vars["Mutation Rate"].set(f"{rate:g}")
        self._apply_rate()

    def _save_copy(self, name: str, extension: str) -> None:
        """Copy one of this run's output files to a place the user picks."""
        if self._run_dir is None:
            return
        target = filedialog.asksaveasfilename(parent=self._root, initialfile=name, defaultextension=extension)
        if not target:
            return
        try:
            shutil.copyfile(self._run_dir / name, target)
        except OSError as error:
            messagebox.showerror("Save Failed", str(error))

    def _end_thread(self) -> None:
        """Stop the run and wait for its thread (it finishes the current generation first)."""
        if self._thread is not None and self._thread.is_alive():
            self._engine.stop()
            self._closing = True
            self._thread.join(timeout=10)
        self._closing = False

    def _on_close(self) -> None:
        self._end_thread()
        self._root.destroy()


def main() -> None:
    """Open the window and run the Tkinter event loop."""
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
