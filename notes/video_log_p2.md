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
