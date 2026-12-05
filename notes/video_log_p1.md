# Video Log (Person 1)

Notes, bugs and screenshots for the video. Question i asks for a challenge we overcame;
question ii asks for anything odd about the problem or the final schedule; iii asks how to get
past periods of little improvement; v asks how the mutation rate affected performance.

## 2026-11-18: reviewing the plan before writing code

- **The Tyler exception was backwards.** The plan stored Tyler's limit as a "minimum activities"
  of 2 and penalized him when count < 2. That penalizes him at 1 activity and lets 2 through,
  the opposite of the assignment ("no penalty if he's only required to oversee < 2 activities").
  One number can't express "exempt below 2, but still penalized below 3". Fix: replaced
  min_activities_for with Scoring.is_underloaded(facilitator, count). Caught before any code
  depended on it. (Question i)
- **Generation 0 never reached the output files.** The engine scored generation 0 in __init__,
  but listeners (the CSV writer, the GUI) are added after the engine is built, so they never
  saw it. Fix: run() sends generation 0's stats first. (Question i)
- **Circular import.** types.py needed GenerationStats from engine.py, which imports types.py.
  Fix: Python's `type` statement is evaluated lazily, so types.py imports engine.py only for
  type checking. (Question i)
- **Exactly 3× capacity is still "too big by 1.5×", not "by 3×".** The rules are strict
  comparisons (> 3× gets -0.4), so a room exactly 3× the enrollment gets -0.2. Our first task
  check said otherwise; no room in the data hits it exactly.

## 2026-11-28: Catalog (task 1.1)

- **Odd data: Zeldin is listed as both preferred and "other" for SLA449.** The assignment's own
  data does this. Decision: preferred is checked first, so he scores +0.5; Catalog.validate
  warns instead of rejecting the file. (Question ii)
- **Odd data: the assignment says "7 Rooms" but lists 9.** We use all 9. (Question ii)
- **Bugs fixed in Catalog.load:**
  - The activity lookup table used whole activity dicts as keys
    (TypeError: unhashable type 'dict'); it needed activity["name"].
  - Two JSON key names were wrong ("activity_names", "activity_equipment" instead of
    "name", "equipment").
  - Preferred facilitators were looked up as fac_index["preferred"] (a facilitator named
    "preferred") instead of converting each name in the list.
- **Bugs fixed in Catalog.validate:**
  - The count check used `or` where it needed `and`, so it only failed when every count
    was wrong.
  - A leftover `raise NotImplementedError` from the skeleton made every load fail.
  - The hours check was indented inside another loop.
- **Bad data now fails with clear messages,** e.g. "expected 9 rooms, got 8",
  "room Beach 201: capacity must be a positive whole number, got 0", and a misspelled
  facilitator gives "missing key or unknown name 'Glenn'". Screenshot these for the video.

## 2026-11-28: integration check

- My partner's engine reached the maximum fake score (33) by about generation 30, but it can't
  start in the repo yet: GAEngine.__init__ calls my GAConfig.validate and random_population,
  which are still stubs. Those come next (tasks 1.2, 1.3).

## 2026-11-29: GAConfig, populations, Scoring, fitness rules, ScheduleView (tasks 1.2-1.4, 1.8, 2.1-2.5)

- **Validation helpers drifted apart and caused two bugs.** config.py, schedule.py and
  scoring.py each had a private copy of the same small type checks, and a review found the
  copies no longer agreed:
  - GAConfig rejected NumPy ints (seed=np.int64(7)) that random_population accepted. The
    mutation sweep (4.6) would have hit this if its seeds came from a NumPy array.
  - GAConfig accepted infinity for temperature and improvement_threshold, which Scoring
    rejected, so typing "inf" in the GUI would have got through.

  Fix: one shared module, sla_ga/checks.py (require, is_int, is_number). It uses
  numbers.Integral / numbers.Real so NumPy values pass, and excludes bool by hand, because
  Python treats True as an int. I recorded 116 behaviors before the change; afterwards only the
  4 intended ones had changed. (Question i)
- **Negative seeds crash NumPy late.** PCG64DXSM(-1) raises "expected non-negative integer"
  inside GAEngine.__init__, a confusing place for it. Fix: GAConfig.validate rejects negative
  seeds up front with a clear message. (Question i)
- **Testing the strict room-size boundary (follow-up to the 2026-11-18 note).** No real
  room/activity pair lands exactly on 1.5× or 3×, so I made a test copy of the frozen Catalog
  with dataclasses.replace(catalog, enrollment=[32, ...]). In Loft 310 (48 seats), exactly 1.5×
  gets +0.3 and exactly 3× (enrollment 16) gets -0.2, as planned. (Question i)
- **A scoring file that would crash the optional room-size rule.** The O1 rule picks the first
  band whose minimum rate the activity reaches, using next(...) with no default. If the last band
  didn't start at 0.0, a low rate would find no band and crash mid-run. Fix: Scoring.validate
  rejects that file at load time. (Question i)
- **Counting violations without hard-coding point values.** Shared Definitions 5 defines some
  counts by value ("F4 at -0.2", "F3 at -0.1", "P6 at -0.25", every -0.4 mismatch). Fix: count
  an entry when its rule id is in the violation table and its points are negative. Each of those
  rules only goes negative in exactly the counted case, so the counts stay right in a copied
  scoring.json with different numbers (question iv). Checked against a word-for-word version of
  the table on 2,000 random schedules: they matched every time. (Question i)
- **Times don't sort as text.** sorted() puts "1 PM" before "10 AM". Sort by
  catalog.time_names.index(row.time) instead (needed for Reporter, task 3.1).
- **A wrong test expectation, caught by checking the data.** I expected Richards on SLA451 to be
  "other" (+0.2), but the code said "unlisted" (-0.1). The assignment showed the code was right:
  that list was SLA394's. All 11 activities' facilitator lists in the catalog match the
  assignment. (Question i)
- **Python 3.14 is required.** catalog.py uses `-> Catalog` inside the Catalog class, which only
  works with 3.14's lazy annotations; on 3.13 it fails with "name 'Catalog' is not defined".
- **Earlier decisions confirmed in code:** Tyler gets no underload penalty with 1 activity and
  -0.4 with 2 (Scoring.is_underloaded); Zeldin on SLA449 scores as preferred (+0.5); F6 and P5
  give the +0.5 and the -0.4 Roman/Beach penalty as separate entries.

## 2026-11-29: first runs with the real fitness rules (seed 42, evaluator swapped in only in memory)

- **Score growth as rules were added.** With only F1 and F2 counted, the GA reached the best
  possible 3.3 (11 × 0.3). With F1-F4 it reached the best possible 11.0. With every base rule
  (F1-F6, P1-P6) it reached 13.30; the best possible for the full rules isn't known.
- **Full-rule run, default settings** (252 schedules, rate 0.01, softmax, single-point): stopped
  with "average fitness improved 0.858% (under 1.0%) at generation 100" after about 0.9 s.
  - gen 0: best 2.15, average -2.44, worst -8.25
  - gen 10: best 10.60, average 9.08, worst 6.10
  - gen 20: best 11.90, average 11.04, worst 7.40
  - gen 50: best 13.30, average 13.07, worst 9.10
  - gen 100: best 13.30, average 13.11, worst 9.60
- **Plateau.** The best fitness last improved at generation 40; the run went on to 100 only
  because of the minimum. Average improvement went negative at generation 50 (-0.26%), because
  new children can be worse than the parents they replace. (Question iii)
- **Violations of the best schedule: 21 at generation 0, 4 at the end.** No room conflicts,
  double bookings or room-size problems are left. The 4 remaining are:
  - Richards on SLA449 (a non-listed facilitator)
  - Zeldin with only SLA303 (underloaded)
  - two Roman/Beach mismatches: Singer's SLA101A + SLA201, and the cross pair SLA101B + SLA191A
- **Final schedule** (question ii: what looks odd?):

  | Time | Activity | Room | Facilitator | Enrollment / Capacity |
  |---|---|---|---|---|
  | 10 AM | SLA291 | Loft 206 | Lock | 50/55 |
  | 10 AM | SLA303 | Slater 003 | Zeldin | 25/32 |
  | 10 AM | SLA394 | Beach 201 | Singer | 15/18 |
  | 11 AM | SLA191B | Loft 206 | Lock | 40/55 |
  | 11 AM | SLA201 | Roman 216 | Singer | 60/80 |
  | 12 PM | SLA101A | Loft 206 | Singer | 40/55 |
  | 12 PM | SLA304 | Beach 301 | Richards | 20/25 |
  | 12 PM | SLA451 | Frank 119 | Lock | 90/95 |
  | 1 PM | SLA191A | Loft 206 | Lock | 45/55 |
  | 1 PM | SLA449 | Roman 201 | Richards | 30/40 |
  | 2 PM | SLA101B | Roman 201 | Richards | 35/40 |

  - Nothing is scheduled at 3 PM.
  - Lock has 4 activities (the most allowed without a penalty), three of them in Loft 206.
  - The SLA101 sections (12 PM, 2 PM) and SLA191 sections (11 AM, 1 PM) are 2 hours apart, so
    neither pair gets the +0.5 for "more than 4 hours apart" (only 10 AM + 3 PM qualifies).
  (Question ii)
- This is a single run at the default rate; the mutation sweep (4.7) will give the numbers for
  question v.
- The 2026-11-28 integration note is resolved: with 1.2 and 1.3 written, GAEngine builds and
  runs. Only my partner's 3.2 swap is left before the real rules run in the repo.

## 2026-11-30: Reporter, charts, CLI, optional rules, sweep (tasks 3.1, 4.3, 3.3, 3.4, 4.6)

- **plotext 6 silently removed the API the CLI uses.** My editor's environment had plotext 6,
  so Pylance flagged 9 "not a known attribute" errors (plot, title, show, ...). Worse, running
  `python cli.py` would have done the whole GA run and only then crashed at the chart. Fix:
  `pip install -r requirements.txt` (it keeps plotext below 6), and cli.py now checks for
  plotext's plot() before the run starts and says exactly what to install. (Question i)
- **Chart problems only showed up once the charts were drawn and looked at.** The code was
  correct and every check passed, but:
  - the fitness legend in the top-left covered the Best line early in every run
  - the rate-change labels sat on top of the fitness lines once they flattened out
  - the sweep chart's footnote overlapped the x-axis label

  Fix: legend in one row under the chart, an empty band at the top for the rate labels, and
  the footnote turned into a legend entry. Lesson: render a chart and look at it before calling
  it done. (Question i)
- **Design decisions for the GUI charts** (worth one sentence in the video):
  - No second y-axis for the mutation rate. Two scales on one chart make unrelated lines look
    related, so rate changes are dotted lines labeled with the new rate.
  - Bars instead of the assignment's suggested pies. The counts are small and close together
    (1, 2, 1, 4), and pie slices disappear and recolor between live redraws; bars keep every
    room and violation type in a fixed place.
- **Type checker vs. a helper function.** Pylance reported "object is not iterable" after a
  shared `_require_list()` helper had already checked the value was a list. Type checkers only
  narrow a type when the isinstance test is in the same function. Fix: each check does its own
  isinstance. (Question i)
- **Room-size scaling left a gap before 3.4.** Turning scaling on switches off the normal
  room-size rule (F2), but its replacement (O1) wasn't hooked up yet, so a seed-3 run put
  SLA191A's 45 students in Slater 003's 32 seats with no penalty. After 3.4 every activity fits
  (tightly: 45/48, 30/32). (Question i)
- **Room-size violations vanish when scaling is on.** F2 is off and optional-rule entries don't
  count as violations, so room_too_small and room_too_big always show 0, even for a room that
  really is too small. That would make the base vs. optional comparison (4.8) wrong. Proposed
  fix: split O1 into O1a (too small) and O1b (size bands) so they map to the same violation
  types F2 does. Waiting on my partner, since optional_rules.py is their file. (Questions i, iv)
- **First mutation sweep (preview, not the official 4.7 run).** Same 5 seeds for every rate;
  real fitness rules, with the evaluator swapped in only in memory because 3.2 isn't on main yet.
  25 runs took 15 s.

  | Rate | Mean final best | Lowest | Highest |
  |---|---|---|---|
  | 0.01 | 14.49 | 13.80 | 15.25 |
  | 0.005 | 14.10 | 12.90 | 14.90 |
  | 0.0025 | 13.42 | 12.45 | 14.50 |
  | 0.00125 | 12.75 | 11.70 | 13.70 |
  | 0.000625 | 11.34 | 9.50 | 12.90 |

  - Every halving made the mean final best worse, so the plan's rule ("keep halving while it
    improves") keeps 0.01. (Question v)
  - Lower rates lose variety: at 0.000625 the final average is almost the final best (seed 1:
    12.00 vs. 11.95), while at 0.01 there's still a gap (15.25 vs. 15.02). With too little
    mutation the population converges early and stops finding better schedules.
    (Questions iii, v)
  - 0.01 is the highest rate tested and also the best, so 4.7 should try rates above it too
    (0.02, 0.04) to see where it peaks.
  - Open question for 4.7/4.8: auto-halve lowers the rate at a plateau, but this sweep says
    lower rates do worse here. Worth checking whether auto-halve actually helps.
    (Question iii)

## 2026-12-04: Room-size violations fixed; official mutation sweep (task 4.7)

- **Room-size violations with scaling on: fixed in fitness.py (option B).** My partner hadn't
  answered about splitting O1 into O1a/O1b, so violations() now tells O1's two cases apart
  itself: an over-full room counts as room_too_small (F2a's test), an under-filled one as
  room_too_big. Over 2,000 random schedules the totals match F2 exactly (7,727 too small,
  9,761 too big), scores are unchanged, and with scaling off nothing changed. It's its own
  commit (e098316), so we can swap to O1a/O1b if my partner agrees. (Questions i, iv)
- **Official sweep: 7 rates x the same 20 seeds = 140 runs, 82 s, real rules on main.**
  Results and chart: notes/sweep/. "vs. previous" compares each seed with the same seed at
  the rate above it.

  | Rate | Mean final best | Lowest | Highest | Mean final average | vs. previous (seeds better / worse) |
  |---|---|---|---|---|---|
  | 0.04 (extra) | 14.52 | 13.00 | 16.00 | 13.63 | - |
  | 0.02 (extra) | 14.44 | 12.90 | 15.70 | 13.98 | 8 / 10 |
  | **0.01** | **14.10** | 12.35 | 15.40 | 13.89 | 7 / 12 |
  | 0.005 | 14.01 | 12.80 | 15.50 | 13.87 | 9 / 10 |
  | 0.0025 | 13.59 | 12.30 | 15.25 | 13.51 | 2 / 15 |
  | 0.00125 | 12.86 | 10.10 | 14.80 | 12.78 | 5 / 14 |
  | 0.000625 | 11.72 | 9.50 | 13.05 | 11.62 | 4 / 15 |

  - **Result: 0.01 stays.** Following the assignment's rule, halving to 0.005 was no better
    (-0.10; better on 9 seeds, worse on 10; a gap that small happens by chance 73% of the
    time), so we stop and keep 0.01. Each halving after that was clearly worse (chance 3% or
    less). (Question v)
  - Beyond the assignment's rule, 0.02 and 0.04 scored a little higher (+0.34, +0.41), but not
    clearly (chance 17% and 10%). So 0.01 sits on a flat stretch from about 0.005 to 0.04,
    and results drop off below 0.005. (Question v)
  - **5 seeds weren't enough.** The 5-seed preview had 0.01 at 14.49 and a 0.39 lead over
    0.005; over 20 seeds it's 14.10 and a 0.10 lead that's just noise. Seeds 1-5 happened to
    be good ones at 0.01. Good example of why we compare on the same seeds and use more of
    them. (Questions i, v)
  - **Mutation keeps variety.** The gap between final best and final average grows with the
    rate: 0.10 at 0.000625, 0.21 at 0.01, 0.89 at 0.04. Low rates let the whole population
    collapse onto one schedule; higher rates keep exploring. (Questions iii, v)
  - **Every run stops at the minimum.** 132 of 140 runs stopped at exactly generation 100 (the
    rest by 103): by then the average is already improving by under 1% per generation. The
    plateau comes before the minimum run length. (Question iii)
  - Still open for 4.8 / question iii: does auto-halve help? This sweep says lower rates do
    worse, which suggests halving at a plateau may not.

## 2026-12-04: Base rubric vs optional rules, and auto-halve (task 4.8)

- **Problem: fitness from different rule sets can't be compared.** All three optional rules on
  scored 19.18 vs 14.10 for the base rubric, mostly from the optional rules' bonus points, not
  better schedules. Fix: score every variant's final best schedule with the base rubric too, and
  measure each optional rule's goal directly (room fill %, time-preference points, equipment
  misses). (Questions i, iv)
- **Results: 6 variants x the same 20 seeds = 120 runs, 85 s** (`python cli.py compare`).
  Results in notes/comparison/.

  | Variant | Base score | Base violations | Room fill % | Time-pref. points | Equipment misses |
  |---|---|---|---|---|---|
  | Base rubric | 14.10 | 3.10 | 82.3 | -0.06 | 2.25 |
  | + Room size scaling | 14.06 | 2.95 | **88.0** | -0.12 | 1.65 |
  | + Time preferences | 13.87 | 3.45 | 83.1 | **+0.19** | 2.15 |
  | + Equipment | 13.62 | **4.35** | 81.1 | -0.14 | **0.35** |
  | All three | 13.62 | 3.75 | 87.2 | +0.15 | 1.15 |
  | Base + auto-halve | 14.12 | 3.05 | 82.2 | -0.06 | 2.25 |

  - **Every rule reached its own goal** (clearly, on the same seeds): room fill 82% -> 88% (19 of
    20 seeds), time-preference points up on 16 of 20, equipment misses down on 18 of 20.
    (Question iv)
  - **Room size scaling is the free win.** It cost nothing measurable on the base rubric
    (-0.04; better on 9 seeds, worse on 9), cut room-size violations from 0.45 to 0, and even
    lowered equipment misses (2.25 -> 1.65), since a right-sized room often has the equipment.
    Strong candidate for "one rule I'd change": replace F2's coarse too-small / 1.5x / 3x
    checks with O1's fill bands. (Question iv)
  - **Equipment is a real trade-off.** Misses fell from 2.25 to 0.35, but base violations rose
    by 1.25 (clearly) and the base score by -0.48. Fewer rooms qualify for each activity, so
    the GA gives up other rules to fit them. (Question iv)
  - **The rules compete.** With all three on, equipment misses only fell to 1.15 (vs 0.35 alone)
    and the base score dropped 0.48 (borderline). More goals means each gets less. (Question iv)
  - **Auto-halve doesn't help.** Same best schedule as without it on 19 of 20 seeds (14.12 vs
    14.10), but twice the generations. At the plateau the population has already converged, so
    a lower rate just explores less; the sweep showed lower rates do worse. The fix for a
    plateau is more variety (a higher rate or more pairing randomness), not less mutation.
    (Question iii)

## 2026-12-05: Auto-halve from a high start, and softmax temperature

- **Setup:** seeds 1-20 for every setting, compared seed by seed with the default (rate 0.01,
  temperature 1.0, auto-halve off). Any run reproduces with
  `python cli.py --seed N --mutation R --auto-halve --temperature T`.
- **Auto-halve works when it starts high.** From 0.01 it changes nothing (same result on 19 of
  20 seeds, task 4.8). Starting at 0.1 or 1.0, it explores widely first, then halves the rate at
  each plateau until it is fine-tuning at the floor (from 1.0: about 12 halvings, about 345 generations).
  This is annealing: big jumps early, small steps late. (Questions iii, v)

  | Setting | Mean best | Worst | Hit 16.5 | Generations | vs default |
  |---|---|---|---|---|---|
  | 0.01 (default) | 14.10 | 12.35 | 0 / 20 | 100 | |
  | 0.01 + auto-halve | 14.12 | 12.35 | 0 / 20 | 200 | same on 19 seeds |
  | 0.1 + auto-halve | 15.12 | 13.80 | 2 / 20 | 280 | +1.02, better on 14 of 20 |
  | 1.0 + auto-halve | 14.97 | 14.20 | 0 / 20 | 343 | +0.87, better on 15 of 20 |
  | 1.0 + auto-halve, temperature 1.5 | 15.45 | 14.15 | 1 / 20 | 344 | +1.35, better on 17 of 20 |
  | **1.0 + auto-halve, temperature 3** | **15.74** | **14.90** | **5 / 20** | 345 | **+1.64, better on 19 of 20** |

  - Every high start beats the default clearly (a gap that big happens by chance under 0.5% of
    the time). 0.1 vs 1.0 at temperature 1.0 is a tie (0.1 better on 11 seeds, worse on 9).
  - **It's not just the extra generations.** 0.01 + auto-halve also runs longer (200
    generations) and gains nothing. And for the same 2.6 seconds, the best of 4 default runs
    with different seeds averages 14.83, still below 15.74. (Question iii)
- **Softmax temperature matters once the rate starts high.** Higher temperature flattens the
  pairing probabilities, so weaker schedules get picked as parents more often and the population
  stays varied longer. With 1.0 + auto-halve (vs temperature 1.0):

  | Temperature | 0.25 | 0.5 | 1.0 | 1.5 | 2 | **3** | 5 | 10 |
  |---|---|---|---|---|---|---|---|---|
  | Mean best | 14.59 | 15.00 | 14.97 | 15.45 | 15.47 | **15.74** | 15.49 | 15.69 |
  | Hit 16.5 | 1 | 0 | 0 | 1 | 1 | **5** | 2 | 4 |

  - Temperature 3 beats 1.0 clearly (18 of 20 seeds; chance 0.03%). Low temperatures are no better:
    0.5 ties with 1.0, and 0.25 looks worse (-0.38) but not clearly.
  - **Anything from 1.5 to 10 is about equally good.** 3 is ahead of 1.5, 2 and 5 on 14 of 20
    seeds, but a gap that size happens by chance about 10-13% of the time, and 10 ties with 3. With
    8 temperatures tested, the top one also gets some luck in its favor. (Question iv)
  - **With the fixed 0.01 rate, temperature barely matters:** temperature 3 scored 14.37 vs
    14.10 (better on 9 seeds, worse on 8; chance 32%). Our guess (not tested): at 0.01 there
    is too little new variety for a more even choice of parents to make use of.
- **Lesson: this GA needs variety.** A high starting rate, a higher temperature and (see the
  population entry) a bigger population all help; lowering the rate early hurts. The defaults
  stay as the assignment asks (0.01, temperature 1.0, auto-halve off); this is what we'd change.
  (Questions iii, iv, v)

## 2026-12-05: Population size (is there a better size than 252?)

- **Setup:** populations 252, 500, 1000, 2000, 4000, 8000 on seeds 1-20, at the default settings
  (rate 0.01, temperature 1.0) and the best settings found (rate 1.0 + auto-halve, temperature
  3). Plus 640 extra runs at 252 (seeds 1001-1640) for a same-time comparison. Any run reproduces with `python cli.py --seed N --pop P ...`.

  | Population | Default: mean / hit 16.5 | Best settings: mean / hit 16.5 | Seconds (default / best) |
  |---|---|---|---|
  | 252 | 14.10 / 0 | 15.74 / 5 | 0.7 / 2.4 |
  | 500 | 14.10 / 0 | 16.07 / 7 | 1.4 / 4.7 |
  | 1000 | 14.54 / 0 | 15.99 / 6 | 2.8 / 9.4 |
  | 2000 | 14.81 / 0 | 16.20 / 11 | 5.5 / 18.5 |
  | 4000 | 14.99 / 0 | 16.32 / 13 | 11.0 / 36.6 |
  | 8000 | 15.37 / 2 | **16.48 / 19** | 21.4 / 76.1 |

  - **Per run, bigger is better at both settings.** Clearly from 2000 up: at the defaults,
    8000 beat 252 on 18 of 20 seeds (+1.27); at the best settings, 8000 was never worse
    (better on 15, tied on 5; +0.73) and reached the 16.5 maximum on 19 of 20 seeds, worst 16.00.
    Each single doubling is a small step that 20 seeds can't confirm alone; the trend over the
    six sizes is what's clear. Still rising at 8000 with the defaults. (Questions iii, iv)
  - **Per second, a big population doesn't pay.** Same time spent on several runs at 252
    (each with its own seed, keeping the best): at the defaults, the best of 16 short runs
    scored 15.50 vs 14.99 for one run at 4000 (clearly better), and 15.70 vs 15.37 at 8000.
    At the best settings it's a tie (16.43 vs 16.32 at 4000; 16.48 each at 8000). Fresh random
    starts are a cheaper source of variety than a bigger population. (Question iii)
  - **Settings matter more than size.** The best settings at 252 (2.4 s, 15.74) beat the
    defaults at 8000 (21 s, 15.37). Same lesson as before: this GA needs variety, and mutation
    and temperature supply it more cheaply than population. (Questions iii, iv)
  - **The default stays 252** (the assignment's N >= 250). For the best single run: best
    settings with population 8000 (about 75 s). For the best use of time: best settings at 252,
    repeated with new seeds (about 11% of these runs reach 16.5, so about 9 runs on average).
