# Video Log (Person 1)

Short answers to the video questions, to compare with Person 2's findings. Everything else
is shown in the video as screenshots and runs.

- **i. A challenge we overcame: the GUI freeze.** A generation took about 5 ms, but redrawing
  all four charts took about 200 ms, so the GA thread raced ahead of the window: the display
  skipped from generation 0 to 101, and Pause arrived after the run had ended. Fix: the engine
  waits until the window takes each generation, and only the visible chart redraws (about
  40 ms). Now every generation shows, the window never stalls more than about 0.1 s, and Pause
  stops the run within one generation. Cost: a GUI run takes about 5 s instead of 1.
- **ii. The schedule.** Seed 42 scores 13.30, 81% of the proven maximum of 16.5; the 20-seed
  average is 14.10 (85%).
  - Clean: no room conflicts, no double-booking, every room fits its class.
  - Left over: 4 violations (a facilitator on an activity he isn't listed for, an underloaded
    facilitator, 2 Roman/Beach mismatches).
  - Odd: Lock teaches four hours straight. Nothing is scheduled at 3 PM, so neither SLA101 nor
    SLA191 earns the "more than 4 hours apart" bonus.
  - Even the perfect 16.5 schedule is odd: it uses only 3 of the 10 facilitators, two of them
    teaching four hours straight.
  - The assignment's data: Zeldin is both preferred and other for SLA449; it says 7 rooms but
    lists 9.
- **iii. Periods of little improvement.** Runs plateau early because the population converges
  (seed 42's best stops improving at generation 40). Lowering the rate at a plateau didn't help
  (the same best schedule on 19 of 20 seeds). More variety does: starting at rate 1.0 and
  halving down (annealing) reached the 16.5 maximum. Next to try: raise the rate again at each
  plateau, then let it fall.
- **iv. Improvements.**
  - Fitness function: replace the base room-size rule with room size scaling (rooms 82% to 88%
    full, no cost to the base score: 14.06 vs 14.10); cap the back-to-back bonus at two slots
    in a row; give an idle facilitator a small penalty, smaller than the underload penalty.
  - Program: make high-start auto-halve with temperature 3 the default (average 14.10 to 15.74,
    5 of 20 seeds reach 16.5). Reheating the rate at plateaus is the next thing to test.
- **v. Mutation rate.** The halving rule kept 0.01: 0.005 was no better, and every halving after
  that was clearly worse (down to 11.72). 0.02 and 0.04 averaged slightly higher, but within
  noise. The surprise: starting at 1.0 with auto-halve averaged 14.97, and 15.74 with
  temperature 3, beating every fixed rate. The defaults stay as the assignment asks; this is
  reported as a finding.
