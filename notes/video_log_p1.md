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
