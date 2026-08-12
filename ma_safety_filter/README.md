# SafetyPPO safety filters for multi-agent GCBF+ scenarios

Train a **decentralized HJ-safety value function** with
[`safety_sb3.SafetyPPO1P`](../safety-stable-baselines) on a team of **8**
[GCBF+](../gcbfplus) `DoubleIntegrator` agents, deploy it as a **least-restrictive
safety filter** on teams of **any size**, and compare it against GCBF+ under an
**identical nominal controller**.

```
                 ┌──────────────── shared by every method ────────────────┐
                 │  nominal controller  u_ref(graph)   (GCBF+ LQR)        │
                 └───────────────────────────┬────────────────────────────┘
                                             │
    ┌────────────────────┬───────────────────┼────────────────────┬─────────────────┐
    │ nominal            │ gcbf+             │ gcbf+_qp           │ safety_ppo      │
    │ (no filter)        │ u = 2πθ + u_ref   │ CBF-QP on learned  │ V(s) < ε ?      │
    │                    │                   │ graph CBF          │ π_safe : u_ref  │
    └────────────────────┴───────────────────┴────────────────────┴─────────────────┘
```

Only the **safety mechanism** differs — same environment, same dynamics, same
nominal controller, same metrics (gcbfplus' `safe / finish / success` rates).

## What is where

| file | role |
| --- | --- |
| `scenario.py` | `Scenario` / `EgoObsConfig` — the observation contract, serialized next to the model |
| `observations.py` | ego observation, safety margin `g(s)`, one-step observation predictor, nominal control law |
| `world.py` | `MultiWorld` — `n_worlds` gcbfplus worlds under one `jax.vmap`, with per-agent respawn |
| `vec_env.py` | `MultiAgentSafetyVecEnv` — SB3 `VecEnv` with **one sub-env per ego agent** |
| `filters.py` | the deployable controllers (nominal, GCBF+ policy, GCBF+ CBF-QP, hand CBF-QPs, SafetyPPO value filter) |
| `train.py` | training entry point (train → save) |
| `evaluate.py` | deployment entry point (load → roll out → metrics → csv/video) |
| `callbacks.py` | env diagnostics + a periodic *filter* evaluation during training |
| `_platform.py` | which device JAX runs on, and the measurements behind the default |
| `tests/` | the invariants that keep this honest (margin ≡ gcbfplus collision, nominal ≡ `u_ref`, predictor exactness, SB3 contract) |

## Install

```bash
pip install "jax[cpu]==0.4.38" flax==0.10.2 optax==0.2.4 jraph==0.0.6.dev0 \
            jaxtyping einops tensorflow-probability==0.25.0 \
            stable-baselines3 gymnasium tensorboard matplotlib opencv-python-headless \
            tqdm loguru attrs rich pyyaml seaborn colour control scipy
pip install git+https://github.com/oswinso/jaxproxqp.git
pip install -e ../gcbfplus -e ../safety-stable-baselines
export PYTHONPATH=/workspace/ma_safety_filter:$PYTHONPATH
```

`jax[cuda12]==0.4.38` instead of `jax[cpu]` if you want `--jax-platform gpu`
(only worth it for the CBF-QP baseline — see below); PyTorch uses the GPU either
way.

## Which device runs what

PyTorch runs PPO on the **GPU** (`--device cuda`, the default) — its updates are
throughput-bound and belong there. JAX runs the simulator, the GCBF+ networks
and the CBF-QP on the **CPU** (`--jax-platform cpu`, the default), because that
side is *latency*-bound: one world is a few thousand floats and a step is dozens
of tiny kernels, so a GPU spends its time launching them. Measured on this box:

| | JAX on CPU | JAX on GPU |
| --- | --- | --- |
| training throughput (128 sub-envs) | **5600 fps** | 1500 fps |
| eval step, GCBF+ policy, n=32 | **52 ms** | 94 ms |
| eval step, GCBF+ CBF-QP, n=32 | 428 ms | **113 ms** |
| eval step, SafetyPPO filter, n=32 | **36 ms** | 93 ms |

The one exception is the CBF-QP at large team sizes — `--jax-platform gpu` is
there for that. For a full sweep, what actually shortens the wall clock is
`--jobs N`: every (method, team size) pair is an independent process.

## Train (8 agents)

```bash
python -m ma_safety_filter.train \
    --steps 16384000 --n-worlds 32 --n-ego 4 \
    --area-size 4.0 --obs 8 --max-step 256 \
    --eval-freq 2000000 --eval-agents 16 \
    --device cuda --jax-platform cpu \
    --logdir runs/safety_ppo_di8
```

Those are the defaults, and they are **matched to GCBF+'s own training spec**
(`gcbfplus/settings.yaml`, `train.py` defaults, `env/__init__.py`):

| | GCBF+ | this |
| --- | --- | --- |
| agents | 8 | 8 |
| arena | `--area-size 4` | 4.0 |
| episode length | `DEFAULT_MAX_STEP = 256` | 256 |
| obstacles / LiDAR rays | 8 / 32 (`PARAMS`) | 8 / 32 |
| dt | 0.03 | 0.03 |
| interaction budget | 1000 steps x 16 envs x 256 = **4.096M world-steps** | 16.384M ego transitions = **4.096M world-steps** |

The budget is matched in *world-steps*, which is the quantity both methods
actually consume: with `n_ego = 4` learners per 8-agent world, 4.096M world-steps
yield 16.384M single-agent transitions for PPO. Optimizer settings do not
transfer between the two (different algorithm class), so PPO keeps its own
(`lr 3e-4` + KL-adaptive, `256x256`, gamma annealed 0.99 -> 0.9999).

Writes `model.zip`, `scenario.json`, `train_args.json`, TensorBoard logs and
periodic checkpoints into `--logdir`. Roughly 50 min on one RTX 3090
(~5.6k transitions/s).

## Evaluate / deploy (any team size)

```bash
python -m ma_safety_filter.evaluate \
    --ppo-path runs/safety_ppo_di8 \
    --methods nominal gcbf+ gcbf+_qp dec_share_cbf safety_ppo \
    -n 8 16 32 64 --area-size 4 --obs 8 --epi 10 --max-step 256 \
    --eps-engage 0.0 0.1 0.2 --eps-release 0.4 --jobs 12 \
    --out runs/safety_ppo_di8/results.csv
```

Passing several `--eps-engage` values evaluates one filter per threshold in the
same run. Add `--video` to render one episode per method
(`<out dir>/videos/*.mp4`).
`--gcbf-path` defaults to the repo's pretrained DoubleIntegrator GCBF+ model;
point it at a `logs/.../seed*_*` directory to use your own.

## The design, and why

### One SB3 sub-env per agent

`SafetyPPO1P` is a *single-agent* learner, and that is exactly what a
decentralized filter needs: the thing being certified is one ego's ability to
stay safe. So `MultiAgentSafetyVecEnv` exposes **one SB3 environment per ego
agent** (`num_envs = n_worlds × n_ego`). Episodes are per agent: a collision ends
*that* agent's episode and respawns it in a free spot while its seven neighbours
carry on. The learner never sees a joint state and never emits a joint action.

### The observation is size-invariant, so 8 → 64 agents needs no retraining

```
[ ego velocity (2) ]
[ 7 × ( rel_pos (2), rel_vel (2), valid (1) ) ]   ← the 7 nearest neighbours
[ 8 × ( rel_pos (2),               valid (1) ) ]   ← the 8 nearest LiDAR returns
                                                     = 61 dims, always
```

Positions are scaled by the sensing radius, velocities by the speed limit.
Training with 8 agents means each ego sees *all* seven others; deploying with 64
means it sees its seven nearest. Nothing in the network changes — this is checked
by `test_observation_size_is_independent_of_team_size`.

LiDAR returns come from gcbfplus' own `get_lidar` (32 rays, sorted by range), so
the ego sees exactly the obstacle information a GCBF+ agent sees.

### The margin `g(s)`

```
g(s) = min( min_j ‖p_i − p_j‖ − 2r ,  dist(p_i, obstacles) − r )   clipped to 0.5 m, / 0.5
```

Its zero level set is *identical* to gcbfplus' `collision_mask` — verified in
`test_margin_zero_level_set_matches_gcbfplus_collision_mask` — so "unsafe" means
the same thing to the learner and to the evaluation metric. Clipping at the
sensing radius keeps `g` a function of what the ego can actually see.

Following the `safety_sb3` contract, `step()` returns `g(s_{t+1})` on the reward
channel and terminates when it goes negative, so the avoid backup's terminal
target is the *negative* margin of the collision state.

### Traffic: who drives the other agents

Only `n_ego` (default 4) of the 8 agents in a world are learners; the rest run the
**shared GCBF+ nominal controller**. That is deliberate — if every agent ran the
safety policy they would all simply flee and the goal-directed conflicts a filter
exists to resolve would never occur. `--background filter` switches the traffic to
the current filter instead (self-play), which matches deployment even more
closely at the cost of a policy forward pass per step.

The arena defaults to GCBF+'s own `--area-size 4.0` so the comparison is made on
the distribution GCBF+ was trained for. `--area-size 2.0` is the useful ablation:
four times the conflict density per unit of experience, at the cost of training
off-distribution.

### The filter rule

At every step, for every ego, independently:

1. predict the observation one step ahead **under the nominal action** —
   exactly, using only the observation itself (the ego is a double integrator,
   neighbours are assumed to hold velocity, LiDAR returns are static points);
2. score it with `min( g(s′), V(s′) )`. Under the avoid backup `V(s)` is the
   discounted worst *future* margin from the next state on, so the `min` with
   `g(s′)` supplies precisely the term `V` omits;
3. if the score drops below `--eps-engage`, hand the agent to the safety actor;
4. hold it there until the score recovers past `--eps-release` (hysteresis —
   an un-latched filter chatters at the boundary).

`--filter-mode value` ablates step 1-2 down to `V(s)` at the current state.
Raising `--eps-engage` (e.g. `0.1`) buys safety at the price of a higher
intervention rate; that trade-off is what the `intervention_rate` column reports.

## Metrics

Same as gcbfplus `test.py`, over `--epi` episodes:

* **safe rate** — fraction of agents that never collided;
* **finish rate** — fraction that ever reached their goal;
* **success rate** — fraction that did both;
* **intervention rate** — fraction of (agent, step) pairs where the filter
  overrode the nominal. The nominal scores 0 by definition; a filter that saves
  everyone by freezing everyone scores 1 and a terrible finish rate.

Use `--max-step 256` (gcbfplus' default) or more when the arena is large:
with `dt = 0.03` and a speed limit of 0.5 m/s, 64 steps only covers ~1 m and the
finish rate will be near zero for *every* method.

## Gotchas worth knowing

* **Over-dense worlds hang gcbfplus.** `get_node_goal_rng` rejection-samples
  inside an unbounded `lax.while_loop`, so an arena too small for the requested
  agents + obstacles never returns. `world.check_density` turns that into a
  readable error; the threshold is a calibrated heuristic, not a guarantee.
* **`safety_ppo` needs `scenario.json`.** The model alone is not enough — the
  observation scaling has to match training exactly. Both are written to
  `--logdir`.
* **The GCBF+ networks are graph nets**, so the pretrained 8-agent weights load
  unchanged at any team size (`evaluate.load_gcbf_algo` rebuilds the learner at
  the current `n` and loads the same `.pkl`s), which is how GCBF+ itself is
  evaluated.

## Results

**[RESULTS.md](RESULTS.md)** — the full experiment log: the ablation chain
(`d_safe` scale, arena density, residual gain, neighbour gating), all four team
sizes against GCBF+ and both CBF-QP baselines, and what each design variable was
worth. Headline, over **three seeds** at **n=1024** and `--eps-engage 0.8`:
**59.6% success (range 3.9 pts) / 88.0% safe (range 29.6 pts)** against GCBF+'s
62.2% / 99.9%, while both CBF-QP baselines cannot run at that size at all.

Read the safety number carefully: the three seeds scored 98.7 / 96.1 / **69.1%**
safe, so **safety at n=1024 does not reproduce across seeds** even though success
does. An earlier single-seed run reported 61.8% success / 98.7% safe here, and a
denser sweep found 71.6% at `--eps-engage 0.7`; neither survived the extra seeds
(0.7 gives 71.6 / 59.7 / 50.4). See RESULTS.md sections 1, 4.6 and 7.1.

## Tests

```bash
cd ma_safety_filter && python -m pytest tests/ -q     # ~35 s, CPU only
```
