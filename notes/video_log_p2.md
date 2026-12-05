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
