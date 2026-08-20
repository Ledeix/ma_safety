# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

A self-contained reproduction package comparing a learned safety filter (**SafetyPPO**) against
**GCBF+** for multi-agent collision avoidance. It bundles three components:

- **`ma_safety_filter/`** — the actual project (code + tests). Everything else exists to make this
  importable and reproducible.
- **`gcbfplus/`** — vendored, unmodified copy of `MIT-REALM/gcbfplus` @ `fb44990`. Supplies the
  environments (`DoubleIntegrator`, etc.), the nominal LQR controller, GCBF+ itself, and the
  CBF-QP baselines. Ships pretrained DoubleIntegrator GCBF+ weights under `pretrained/`.
- **`safety-stable-baselines/`** — vendored, unmodified copy of `SafeRoboticsLab/safety-stable-baselines`
  @ `c574ff3` (v0.4.0 API). Supplies `safety_sb3.SafetyPPO1P`, the single-agent HJ-safety learner.
- **`runs/`** — 14 completed training runs (weights, `scenario.json`, TensorBoard, checkpoints,
  eval CSVs/logs). See `ma_safety_filter/RESULTS.md` §10 for the full run ↔ config ↔ result mapping.

Only `ma_safety_filter/` is meant to be edited. `gcbfplus/` and `safety-stable-baselines/` are
third-party dependencies kept in-tree because they are not on PyPI — treat them as read-only unless
a task specifically asks you to patch upstream code.

`ma_safety_filter/RESULTS.md` (Chinese) is the experiment log and the authority on what each run
means; `README.md` at the root is the reproduction guide.

## Local environment (this machine)

The environment is already installed. Use it — do not create a new one:

```bash
source /home/ledeix/workspace/miniconda3/etc/profile.d/conda.sh
conda activate masafety          # python 3.12, jax 0.4.38 (CPU), torch 2.8.0 (CUDA)
```

The separate `gcbfplus` conda env on this box is unrelated (python 3.10, jax 0.6.2, points at a
different gcbfplus checkout) and will **not** run this project — jax must stay at 0.4.38.

If the env ever has to be rebuilt, two traps on this box:

- `conda create` against the default channels fails on the Anaconda ToS gate. Use
  `conda create -y -n masafety -c conda-forge --override-channels python=3.12`.
- that command does **not** install pip into the env, so a bare `pip` silently resolves to the
  system pip (python 3.10) and the requirement resolution fails on `>=3.11` pins
  (`jaxtyping==0.3.11` is the first casualty). Install pip into the env and always call
  `python -m pip` with the env's interpreter.

Then, as in the root README:

```bash
python -m pip install -r ma_safety_filter/requirements.txt
python -m pip install --no-deps -e gcbfplus -e safety-stable-baselines -e ma_safety_filter
```

`--no-deps` is deliberate: `gcbfplus` does not pin an upper bound on `jax`, so letting pip resolve
dependencies normally will upgrade jax and break it.

### Hardware limits here

RTX 4060 Laptop, **8 GB VRAM**; 16 GB RAM; 32 cores. Consequences:

- Training and the n≤32 sweeps fit comfortably (training uses ~0.4 GB VRAM and is CPU-bound).
- `safety_ppo` at n=1024 needs ~0.6 GB VRAM — fine.
- The **`gcbf+` baseline at n=1024 needs ~17 GB VRAM** — it does not fit. Fall back to
  `--jax-platform cpu` (~12.4 GB RAM, tight against 16 GB) or quote the numbers already in
  `RESULTS.md`. `gcbf+_qp` and `dec_share_cbf` are infeasible at n=1024 on any hardware here.
- `jax[cuda12]==0.4.38` is only needed for `--jax-platform gpu`; the installed jax is CPU-only.
  PyTorch uses the GPU regardless of `--jax-platform`.
- More cores is not faster: XLA's CPU thread pool sizes itself to visible cores and oversubscribes.
  Wall-clock comes from `--jobs N` (independent processes per (method, team size) pair).

### Working-tree quirks

- The repo lives on `/mnt/c` (NTFS through WSL). File IO is slow, and every tracked file has CRLF
  in the working tree against LF in the index, so `git status` reports all ~251 files as modified
  and `git diff` shows whole-file rewrites. **That diff is noise, not changes** — do not commit it,
  and use `git diff -w` / `git diff --stat` to sanity-check before believing a diff. Real edits are
  easiest to see with `git diff --stat` on the specific file.
- **Never run commands from this repo root** (or any directory containing a `gcbfplus/`
  subdirectory). The cwd is prepended to `sys.path`, which shadows the *installed* `gcbfplus`
  package with an empty namespace package, surfacing as `default_gcbf_path()` raising `TypeError`.
  Run from elsewhere and pass absolute paths (e.g. `--ppo-path`).

## Commands

```bash
# Test suite for the main project (the invariants that keep the comparison honest)
cd ma_safety_filter && JAX_PLATFORMS=cpu python -m pytest tests/ -q         # 21 tests, ~38s, CPU only

# A single test
cd ma_safety_filter && JAX_PLATFORMS=cpu python -m pytest \
    tests/test_consistency.py::test_margin_zero_level_set_matches_gcbfplus_collision_mask -q

# Train the ★ best-known config (~50 min on an RTX 3090; longer here)
python -m ma_safety_filter.train \
    --env DoubleIntegrator -n 8 --n-ego 4 --n-worlds 32 \
    --area-size 2.0 --obs 8 --n-rays 32 --max-step 256 \
    --k-neighbors 7 --k-lidar 8 --margin-cap 0.1 \
    --residual-action --residual-gain 2.0 \
    --steps 16384000 --lr 3e-4 --n-steps 64 --batch-size 1024 --n-epochs 10 \
    --net-arch 256 256 --background nominal --device cuda --jax-platform cpu \
    --eval-freq 2000000 --eval-agents 16 --save-freq 2000000 --seed 0 \
    --logdir runs/retrain

# Evaluate/deploy a trained filter against GCBF+ and the CBF-QP baselines, any team size
python -m ma_safety_filter.evaluate \
    --ppo-path runs/safety_ppo_a20_cap01_res_g2 \
    --methods nominal gcbf+ gcbf+_qp dec_share_cbf safety_ppo \
    -n 8 16 32 --area-size 4 --obs 8 --epi 10 --max-step 256 \
    --eps-engage 0.2 0.4 0.6 0.8 --eps-release auto \
    --device cpu --jax-platform cpu --jobs 12 --out out_small.csv
```

Any run directory under `runs/` can be evaluated directly; intermediate checkpoints work via
`--ppo-path <dir>/checkpoints/safety_ppo_<N>_steps.zip` (`scenario.json` is found in the parent).
Add `--video` to `evaluate` to render one episode per method. The vendored
`safety-stable-baselines` has its own suite (`cd safety-stable-baselines && python -m pytest tests/ -q`).

## Architecture

### The comparison being made

Every method shares one nominal controller (GCBF+'s LQR, `u_ref(graph)`, bit-identical across
methods); only the *safety mechanism* layered on top differs:

```
nominal            gcbf+              gcbf+_qp              safety_ppo
(no filter)        u = 2πθ + u_ref    CBF-QP on learned      V(s) < ε ? π_safe : u_ref
                                      graph CBF
```

Metrics (from gcbfplus' `test.py`, over `--epi` episodes): **safe rate**, **finish rate**,
**success rate**, and **intervention rate** (fraction of (agent, step) pairs the filter overrode).

### `ma_safety_filter/` module map

| file | role |
| --- | --- |
| `scenario.py` | `Scenario` / `EgoObsConfig` — the observation contract, serialized as `scenario.json` next to the model. Evaluation cannot reconstruct the filter without this file. |
| `observations.py` | ego observation construction, safety margin `g(s)`, one-step observation predictor, nominal control law |
| `world.py` | `MultiWorld` — `n_worlds` gcbfplus worlds under one `jax.vmap`, with per-agent respawn on collision |
| `vec_env.py` | `MultiAgentSafetyVecEnv` — an SB3 `VecEnv` with **one sub-env per ego agent** (`num_envs = n_worlds × n_ego`) |
| `filters.py` | the deployable controllers: nominal, GCBF+ policy, GCBF+ CBF-QP, hand-written decentralized CBF-QPs, and the SafetyPPO value filter |
| `train.py` | training entry point (`ma-safety-train` console script) |
| `evaluate.py` | deployment/comparison entry point (`ma-safety-eval`); resolves the GCBF+ pretrained path from the installed `gcbfplus` package automatically |
| `callbacks.py` | env diagnostics + periodic filter evaluation during training |
| `_platform.py` | JAX device selection, and the measurements behind the CPU-for-JAX / GPU-for-PyTorch default |
| `tests/test_consistency.py` | the invariants that make the comparison meaningful (see below) |

Importing `ma_safety_filter` deliberately does not import JAX — the entry points pick the backend
via `select_jax_platform()` before the first `import jax`, and a late call is silently ignored.

### Why the design is this way

- **One SB3 sub-env per agent, not per world.** `SafetyPPO1P` is a single-agent learner, which
  matches what a *decentralized* filter needs to certify: one ego's ability to stay safe. A
  collision ends only that agent's episode and respawns it; its neighbours continue.
- **Only `n_ego` of the 8 agents per world are learners** (default 4); the rest run GCBF+'s nominal
  controller as traffic. If every agent ran the safety policy they would all flee and no conflicts
  requiring a filter would arise. `--background filter` switches traffic to self-play instead.
- **The observation is size-invariant** (61 dims: ego velocity + 7 nearest-neighbour slots +
  8 LiDAR slots, each with a validity bit), so a model trained with 8 agents deploys unchanged at
  1024 — enforced by `test_observation_size_is_independent_of_team_size`.
- **The margin `g(s)`**'s zero level set is identical to gcbfplus' `collision_mask`
  (`test_margin_zero_level_set_matches_gcbfplus_collision_mask`), so "unsafe" means the same thing
  to the learner and to the evaluation metric. Per the `safety_sb3` contract, `step()` returns
  `g(s_{t+1})` on the reward channel and terminates when it goes negative.
- **The filter rule** at each step: predict the next observation exactly under the nominal action,
  score it with `min(g(s'), V(s'))`, engage the safety actor below `--eps-engage`, hold it until
  the score recovers past `--eps-release` (hysteresis avoids chattering at the boundary).
  `--filter-mode value` ablates this down to bare `V(s)` at the current state.
- **JAX on CPU, PyTorch on GPU by default** (`--jax-platform cpu`, `--device cuda`): the JAX side
  (simulator, GCBF+ nets, CBF-QP) is latency-bound (many tiny kernels per step), while PPO updates
  are throughput-bound. The exception is the CBF-QP baseline at large team sizes, where
  `--jax-platform gpu` wins.

### Known gotchas (already handled in code — do not "fix" again)

- `gcbfplus`'s `get_node_goal_rng` rejection-samples positions inside an unbounded `lax.while_loop`;
  an arena too small for the requested agent/obstacle count **hangs forever** rather than erroring.
  `world.check_density` converts this into a readable error (calibrated heuristic, not a guarantee).
- `gcbfplus.make_env` mutates a class-level `PARAMS` dict shared by all envs → `make_env_isolated`
  copies it after construction.
- `JAX_PLATFORMS=gpu` makes JAX try rocm first and crash → `_platform` maps `gpu` → `cuda`.
- Eval workers pin themselves with `sched_setaffinity` (XLA's CPU pool otherwise blows past the
  cgroup thread limit), and per-job exceptions are caught so one OOM does not kill a whole sweep.

## Reproducibility caveat (read before claiming any result)

Safety rate at n=1024 does **not** reproduce across seeds: three seeds of the ★ config score
98.7 / 96.1 / 69.1% safe at `--eps-engage 0.8`, while success does reproduce (61.8 / 57.9 / 59.1%).
The variance is in *training*, not evaluation (12-episode re-runs move each seed by <0.4 pts), and
training-time metrics do not predict which model is bad — seed 2 has the best `ep_rew_mean`,
`min_margin` and in-training safe rate, and the worst deployed safety. Any claim about safety at
large team sizes needs `--seed 0 1 2`, and single-seed ablation gaps smaller than ~10 points
(e.g. RESULTS.md §4.7) are not trustworthy. See `ma_safety_filter/RESULTS.md` §1, §4.6, §7.1, §7.8.
