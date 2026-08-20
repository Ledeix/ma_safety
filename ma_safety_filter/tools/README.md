# Diagnostics

Standalone scripts that produced the numbers in `RESULTS.md` and the reports.
Each one loads a trained run and measures one property of the *certificate*,
which is cheaper and far more diagnostic than a deployment sweep.

Run them from anywhere except the repository root (the cwd shadows the installed
`gcbfplus` package -- see `CLAUDE.md`).

| script | question it answers | finding it produced |
| --- | --- | --- |
| `vstats.py` | what range does `V` actually occupy? | the "safe plateau" is ~0.93, not 1.0 -- so eps is a quantile, not a fraction of Vmax. Also how a collapsed critic is spotted (constant to 1e-4) |
| `roc.py` | is `V` a useful collision predictor, and does it beat a hand-written braking margin? | `V` ~ an analytic braking margin below 0.3 s; the braking margin fixed the zero-warning rate (60% -> 0%) |
| `roc_h.py` | does a longer lookahead buy warning time at equal cost? | H=10 raises TPR at threshold 0 from 13.8% to 42.3% at *lower* FPR -- the finding that made eps~0 usable |
| `charge.py` | how big is the braking term in the states that actually occur? | zero in 90-95% of them, mean 0.004-0.012 -- two orders below eps* |
| `handoff.py` | is the critic wrong specifically where the filter takes over? | no: it is right while the policy keeps driving (bias -0.17) and optimistic once control is handed back (+0.21/+0.41) |

Usage is the same shape for all five::

    python roc_h.py --ppo-path <run dir> -n 32 --epi 5
