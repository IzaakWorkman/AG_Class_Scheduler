# SLA Activity Scheduler: Genetic Algorithm

CS 461 Program 2. A genetic algorithm that builds an activity schedule for the
Seminar Learning Association (SLA). Each of the 11 activities is assigned a room,
a time slot and a facilitator. Schedules are scored with the Appendix A fitness
rubric and improved over generations.

## How It Works

- A schedule is an 11 × 3 NumPy integer array: one row per activity, holding
  `[room, time, facilitator]` as index numbers. A population is N × 11 × 3
  (default N = 252).
- Generation 0 is random. Each generation keeps the best half as parents, pairs
  them by softmax probability and builds two children per pair with crossover.
  Only the children are mutated, each room, time and facilitator separately at
  the mutation rate. The next population is the best half plus the children.
- A run lasts at least 100 generations. After that it stops once average fitness
  improves by less than 1% from one generation to the next.
- All facts (rooms, activities, facilitators) are in `data/sla_catalog.json`. All
  point values and thresholds are in `data/scoring.json`.

## Requirements

- Python 3.14.8
- The packages in `requirements.txt`: numpy, scipy, matplotlib and plotext 5.x
  (plotext 6.0 replaced the API the CLI chart uses, so `requirements.txt` keeps it below 6)
- Tkinter for the GUI (included with the standard Python installers)

## Setup

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

### Command Line

```bash
python cli.py --seed 42
```

Each generation prints one line: generation, best, average and worst fitness,
improvement % and mutation rate. At the end the program prints the best schedule
and a chart of best, average and worst fitness over the generations.

`--seed`, `--mutation`, `--show`, `--sort` and `--group` apply to a single run only;
the other flags also work with `sweep` and `compare`. `python cli.py --help` lists them all.

| Flag | Values | Default |
| --- | --- | --- |
| `--pop` | Population size: at least 250 and a multiple of 4 | 252 |
| `--seed` | An integer, 0 or more | Random (printed and saved) |
| `--mutation` | Mutation rate, greater than 0 and at most 1 | 0.01 |
| `--temperature` | Softmax temperature, greater than 0 | 1.0 |
| `--pairing` | `softmax`, `tournament`, `random` | `softmax` |
| `--crossover` | `single_point`, `uniform` | `single_point` |
| `--max-gen` | Generation cap, at least 100 | 1000 |
| `--auto-halve` | Halve the mutation rate instead of stopping | Off |
| `--show` | `first6`, `all` | `first6` |
| `--sort` | `time`, `activity` | `time` |
| `--group` | `none`, `building`, `facilitator` | `none` |
| `--rules` | Optional rules, comma-separated: `scaling`, `timepref`, `equipment` | None |

### Mutation Rate Sweep

Runs the GA for every rate on the same seeds and prints each run. At the end it prints
a summary per rate: mean, lowest and highest final best, mean final average, mean
generations, and on how many seeds the rate did better or worse than the rate before it
(list the rates from high to low, as halving does). It writes `output/mutation_sweep.csv`
(one row per run) and `output/mutation_sweep.png` (mean final best per rate, with the
worst-to-best seed range). This is the sweep that chose the default rate (about 1.5 minutes):

```bash
python cli.py sweep --rates 0.04,0.02,0.01,0.005,0.0025,0.00125,0.000625 --seeds 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20
```

**Result:** 0.01 stays the default. Halving to 0.005 made no real difference, and each
halving after that made results clearly worse. Rates above 0.01 were only slightly better,
not clearly. The results and chart are saved in `notes/sweep/`, and Section 9 of the plan
has the full table.

`--auto-halve` isn't allowed here: it changes the rate mid-run. Each sweep replaces the
previous sweep's files.

### Rule Comparison

Runs the GA with the base rubric, each optional rule on its own, all three optional rules,
and the base rubric with auto-halve, all on the same seeds (about 1.5 minutes for 20 seeds):

```bash
python cli.py compare --seeds 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20
```

Each rule set scores on its own scale, so every variant's best schedule is also scored with
the base rubric and measured on each optional rule's goal: room fill %, time-preference
points and equipment misses. It prints the mean of each measure per variant and writes
`output/rule_comparison.csv` (one row per run). Leave `--rules` and `--auto-halve` off;
each variant sets them itself. The results from the 20-seed run are in `notes/comparison/`.

### GUI

```bash
python -m gui.app
```

The window has controls for run settings, mutation rate and optional rules, and
live tabs for fitness, the schedule, constraint violations, course load and
room utilization.

## Output

Every run writes to its own folder, `output/run_<YYYYMMDD-HHMMSS>_seed<seed>/`:

| File | Contents |
| --- | --- |
| `best_schedule.txt` | Best fitness, seed, settings, stop reason, the best schedule and its violation counts |
| `fitness_history.csv` | One row per generation: timestamp, best, average, worst, improvement %, mutation rate and violation counts |
| `run.log` | A timestamped line per generation with the best fitness and schedule, plus a line for each mutation rate change |

To repeat a run exactly, use the seed from its folder name.

## Project Layout

```
data/
  sla_catalog.json    rooms, times, facilitators and activities (facts only)
  scoring.json        every point value and threshold
sla_ga/
  types.py            shared type aliases and constants
  catalog.py          Catalog: loads and checks sla_catalog.json
  scoring.py          Scoring: loads and checks scoring.json
  config.py           GAConfig: every run setting
  checks.py           shared input checks (require, is_int, is_number)
  schedule.py         random populations, schedule checks and a readable view of a schedule
  fitness.py          FitnessEvaluator: the Appendix A rules
  fake_evaluator.py   stand-in scorer from before task 3.2; no longer used
  optional_rules.py   room-size scaling, time preferences, equipment
  operators.py        pairing, crossover and mutation
  engine.py           GAEngine: the generation loop
  report.py           Reporter: output files and schedule text
  experiments.py      mutation rate sweep and the rule comparison
gui/
  app.py              Tkinter window
  charts.py           Matplotlib chart functions
cli.py                command-line entry point
notes/
  video_log_p1.md     Person 1's notes for the video
  video_log_p2.md     Person 2's notes for the video
  sweep/              results and chart of the mutation rate sweep that chose 0.01
  comparison/         results of the base rubric vs optional rules comparison
```

## Changing the Fitness Function

To try different point values, copy `data/scoring.json`, change the numbers and
point `GAConfig.scoring_path` at the copy. The rule logic stays in `fitness.py`.