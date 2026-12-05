# Video Log (Person 2)

Notes, bugs and screenshots for the video. Question i asks for a challenge we overcame.

## 2026-11-28: operators, engine, optional rules, GUI

- **Softmax pairing could loop forever.** When one parent's fitness is far above the rest,
  softmax gives it almost all the probability, so redrawing the second parent "until it's
  different" may never end. Fix: redraw up to 10 times, then pick a different parent at random.
- **Two generations at once.** The GUI's Step One Generation button runs a generation on the
  window's thread while run() lives on a background thread. Pause only takes effect between
  generations, so a fast Pause + Step could run two steps on the same population together.
  Fix: a lock around GAEngine.step().
- **Run folders could collide.** Reset then Start with the same seed inside one second gives the
  same output/run_<time>_seed<seed> name, which would overwrite the earlier run's files.
  Fix: the GUI adds _2, _3, ... when the folder already exists.
- **Auto-halve plateau rule.** After halving, the run gets 20 generations (halve_wait) before the
  plateau is judged again; at the 0.01 / 32 floor it stops. With the fake scorer this gave
  5 halvings, at generations 100, 120, 140, 160 and 180.
- Fake-scorer sanity run (seed 42): best fitness 9 -> 33 (the maximum) by generation ~30;
  stopped at generation 100 with 0.19% improvement.

## 2026-12-05: GUI froze during a run (reported by Izaak)

- **Symptom.** The window froze during a run, the charts jumped many generations between
  redraws, and Pause / Stop seemed to do nothing.
- **Cause.** With the real scorer a generation takes ~5 ms, so the engine thread finished a
  whole run in about a second, while one redraw of all four charts held the window for ~200 ms.
  Both threads fought over Python's GIL; by the time a Pause click was handled the run was over.
- **Fix.** The engine thread now waits until the window has taken each generation off the queue
  (one generation per 30 ms poll), and only the visible chart tab is redrawn (~40 ms instead of
  ~200 ms). Every generation is now shown, the window never goes more than ~100 ms without
  responding, and Pause holds the engine on the exact generation it was pressed.
- **Also fixed.** The schedule's Enrollment / Capacity column didn't line up ("40 / 110" vs
  "25 / 40"), and grouped tables each had their own column widths.

## Video question ii: what we think of the final schedule (20 pts)

Evidence: 20 runs (seeds 1-20, default settings) and the seed 1 schedule (`python cli.py --seed 1`, best 15.25).

**What looks right**
- Best fitness averaged 14.10 (12.35 to 15.40) with about 3 rule violations per schedule.
- Rooms fit well: classes fill about 82% of their room on average; only 2 of 220 classes used under half a room.
- No room is double-booked and no facilitator is in two places at once.

**What still looks odd**
- **Three people teach everything.** Seed 1: Glen 4, Banks 4, Singer 3; the other 7 facilitators teach nothing.
  Legal under the rubric, because the "fewer than 3 activities" penalty only counts facilitators who teach.
- **No lunch break.** Glen teaches 10 AM, 11 AM, 12 PM and 1 PM back to back (SLA101B, SLA191A, SLA101A, SLA303).
  Teaching straight through 11-12 and 12-1 leaves no realistic lunch, and someone else could cover a block:
  Lock is a *preferred* facilitator for SLA101A (12 PM) and teaches nothing in this schedule.
- **Back-to-back across campus.** Banks has SLA201 then SLA451 in far-apart buildings (-0.4), kept anyway because
  the consecutive bonus (+0.5) outweighs it.
- **Facilitators not on the class's list**, about 1.25 per schedule (e.g. SLA449 with Singer). The assignment also
  lists Zeldin as both preferred and other for SLA449; we treat Zeldin as preferred.
- **Equipment ignored.** The base rubric doesn't check projectors or labs: 2.25 classes per best schedule are in a
  room without the equipment they need.
- **Uneven times.** Seed 1 has 3 classes each at 11 AM, 12 PM and 1 PM and nothing at 3 PM.

**Screenshots**
1. GUI Schedule tab, seed 1, Show All, Group By Facilitator (Glen's four straight hours; only 3 people teaching):
   ![Schedule by facilitator](screenshots_p2/q2_schedule_by_facilitator_seed1.png)
2. Course Load chart for the same run (7 of 10 facilitators at 0):
   ![Course load](screenshots_p2/q2_course_load_seed1.png)

## Video question iv: improving the program and the fitness function (15 pts)

Main point: a schedule can score well and still be bad, because the GA optimizes exactly what we score.

**Proof the rubric works against the sensible fix:** in the seed 1 schedule, giving Glen a lunch break by moving
SLA101A (12 PM) to Lock, a preferred facilitator, drops fitness from **15.25 to 13.85**:
- Lock now teaches only 1 activity: -0.4
- Glen loses two consecutive-hour bonuses (SLA101A+SLA191A, SLA101A+SLA303): -0.5 each

**Fitness function changes**
- **Spread the load:** penalize facilitators who teach nothing, or reward an even spread.
- **Protect lunch:** penalize teaching through both 11-12 and 12-1, or cap the consecutive bonus at 2 hours in a row.
- **Far buildings:** make the far-building penalty larger than the consecutive bonus (e.g. -0.6 vs +0.5).
- **Optional rules on:** our comparison (`notes/comparison/summary.txt`, 20 seeds) shows the equipment rule cuts
  equipment misses from 2.25 to 0.35 and room-size scaling raises room fill from 82% to 88%.
- **Hard constraints:** treat double-booked rooms and wrong equipment as invalid, not as small penalties.
- All point values live in `data/scoring.json`, so most of this is a data change, not new code.

**Program changes**
- Best fitness levels off around 14 by generation 100: restarts or a burst of extra mutation when progress stalls.
- A repair step that fixes obvious conflicts instead of waiting for random mutation to find the fix.
- Already built toward this: the GUI, live mutation rate control, auto-halve and the sweep / compare tools.

**Screenshot:** the rule comparison table in `notes/comparison/summary.txt`:
![Rule comparison](screenshots_p2/q4_rule_comparison.png)
