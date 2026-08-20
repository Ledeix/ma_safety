"""Deploy and compare safety filters on teams of any size.

Every method shares the GCBF+ nominal controller and is scored with gcbfplus'
own metrics (``test.py``)::

    safe rate     fraction of agents that never collided
    finish rate   fraction of agents that ever reached their goal
    success rate  fraction that did both

plus the *intervention rate* -- how often the filter overrode the nominal --
which is the price paid for that safety.

Every (method, team size) pair is independent, so ``--jobs`` runs them in
parallel processes; that, not the JAX backend, is where the wall-clock is (see
:mod:`ma_safety_filter._platform`).

CLI::

    python -m ma_safety_filter.evaluate --ppo-path runs/safety_ppo_di8 \\
        -n 8 16 32 --area-size 4 --obs 8 --epi 10 --jobs 12
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib

# NOTE: no module-level jax / gcbfplus imports.  ``main`` picks the JAX backend
# from the command line, and that only takes effect before JAX is first
# imported -- so the heavy imports live inside the functions that need them.

METHODS = ("nominal", "gcbf+", "gcbf+_qp", "dec_share_cbf", "centralized_cbf",
           "safety_ppo")

#: width of the release band above eps_engage when --eps-release is "auto"
AUTO_RELEASE_BAND = 0.05


# --------------------------------------------------------------------- rollouts
def evaluate_controller(env, controller, n_episodes: int = 5, max_step: int = 256,
                        seed: int = 1234, keep_rollouts: bool = False):
    """Roll ``controller`` out on ``env`` and return gcbfplus' test metrics."""
    import functools as ft

    import jax
    import jax.random as jr
    import numpy as np

    step_fn = jax.jit(ft.partial(env.step, get_eval_info=False))
    reset_fn = jax.jit(env.reset)
    # one jitted call for both masks -- they are read every step of every episode
    masks_fn = jax.jit(lambda g: (env.collision_mask(g), env.finish_mask(g)))

    keys = jr.split(jr.PRNGKey(seed), 1000)[:n_episodes]
    safe, finish, success, rewards, costs, interventions = [], [], [], [], [], []
    rollouts = []

    for i_epi in range(n_episodes):
        controller.reset(env.num_agents)
        controller.reset_stats()
        graph = reset_fn(keys[i_epi])

        collided, reached = masks_fn(graph)
        unsafe_t, finish_t = [np.asarray(collided)], [np.asarray(reached)]
        graphs, actions, rews, cos = [graph], [], [], []

        for _ in range(max_step):
            action = controller(graph)
            graph, reward, cost, _, _ = step_fn(graph, action)
            collided, reached = masks_fn(graph)
            unsafe_t.append(np.asarray(collided))
            finish_t.append(np.asarray(reached))
            rews.append(float(reward))
            cos.append(float(cost))
            if keep_rollouts:
                graphs.append(graph)
                actions.append(np.asarray(action))

        unsafe = np.stack(unsafe_t).max(axis=0)        # (n_agents,) ever unsafe
        finished = np.stack(finish_t).max(axis=0)      # (n_agents,) ever finished
        safe.append(1.0 - unsafe.mean())
        finish.append(finished.mean())
        success.append(((1 - unsafe) * finished).mean())
        rewards.append(float(np.sum(rews)))
        costs.append(float(np.sum(cos)))
        interventions.append(controller.intervention_rate)
        if keep_rollouts:
            rollouts.append((graphs, np.stack(actions), np.stack(unsafe_t),
                             np.asarray(rews, np.float32), np.asarray(cos, np.float32)))

    out = {
        "safe_rate": float(np.mean(safe)),
        "safe_rate_std": float(np.std(safe)),
        "finish_rate": float(np.mean(finish)),
        "finish_rate_std": float(np.std(finish)),
        "success_rate": float(np.mean(success)),
        "success_rate_std": float(np.std(success)),
        "reward": float(np.mean(rewards)),
        "cost": float(np.mean(costs)),
        "intervention_rate": float(np.mean(interventions)),
        "n_episodes": n_episodes,
    }
    if keep_rollouts:
        out["rollouts"] = rollouts
    return out


def render(env, rollout_data, video_path: pathlib.Path, dpi: int = 100) -> None:
    """Write an mp4 for one episode collected with ``keep_rollouts=True``."""
    import jax.numpy as jnp
    import numpy as np
    from gcbfplus.env.base import RolloutResult
    from gcbfplus.utils.utils import tree_stack

    graphs, actions, unsafe_t, rews, costs = rollout_data
    Tp1_graph = tree_stack(graphs)
    result = RolloutResult(Tp1_graph, jnp.asarray(actions), rews, costs,
                           np.zeros(len(actions), dtype=bool), {})
    video_path.parent.mkdir(parents=True, exist_ok=True)
    # Ta_is_unsafe is indexed per frame, so it stays (T+1, n_agents)
    env.render_video(result, video_path, unsafe_t, {}, dpi=dpi)


# ------------------------------------------------------------------ controllers
def default_gcbf_path(env_id: str = "DoubleIntegrator") -> str:
    """Locate the pretrained GCBF+ weights that ship with gcbfplus itself.

    Resolved from the installed package rather than hardcoded, so the bundle
    relocates.  ``GCBFPLUS_PRETRAINED`` overrides it.
    """
    override = os.environ.get("GCBFPLUS_PRETRAINED")
    if override:
        return str(pathlib.Path(override) / env_id / "gcbf+")
    import gcbfplus
    root = pathlib.Path(gcbfplus.__file__).resolve().parent.parent
    return str(root / "pretrained" / env_id / "gcbf+")


def load_gcbf_algo(env, path: str, step: int | None = None):
    """Rebuild a GCBF+ learner at *this* team size and load trained weights.

    GCBF+ is a graph net, so weights trained on 8 agents apply unchanged at any
    team size -- this is how gcbfplus' own ``test.py`` scales up, and why no
    GCBF+ retraining is needed here.
    """
    import yaml
    from gcbfplus.algo import make_algo

    with open(os.path.join(path, "config.yaml"), "r") as f:
        config = yaml.load(f, Loader=yaml.UnsafeLoader)
    model_path = os.path.join(path, "models")
    if step is None:
        step = max(int(m) for m in os.listdir(model_path) if m.isdigit())
    algo = make_algo(
        algo=config.algo, env=env, node_dim=env.node_dim, edge_dim=env.edge_dim,
        state_dim=env.state_dim, action_dim=env.action_dim, n_agents=env.num_agents,
        gnn_layers=config.gnn_layers, batch_size=config.batch_size,
        buffer_size=config.buffer_size, horizon=config.horizon,
        lr_actor=config.lr_actor, lr_cbf=config.lr_cbf, alpha=config.alpha,
        eps=0.02, inner_epoch=8, loss_action_coef=config.loss_action_coef,
        loss_unsafe_coef=config.loss_unsafe_coef, loss_safe_coef=config.loss_safe_coef,
        loss_h_dot_coef=config.loss_h_dot_coef, max_grad_norm=2.0, seed=config.seed)
    algo.load(model_path, step)
    return algo, step


def load_safety_ppo(ppo_path: str, device: str = "auto"):
    """Load a trained ``SafetyPPO1P`` plus the scenario it was trained under."""
    import numpy as np
    from .scenario import Scenario

    ppo_path = pathlib.Path(ppo_path)
    is_zip = ppo_path.suffix == ".zip"
    root = ppo_path.parent if is_zip else ppo_path
    # Checkpoints live one level below the run directory (``checkpoints/*.zip``)
    # but share its scenario, so walk up until the contract turns up.
    scen_dir = next((d for d in (root, *root.parents)
                     if (d / "scenario.json").exists()), None)
    if scen_dir is None:
        raise FileNotFoundError(
            f"no scenario.json at or above {root} -- the model alone does not "
            "pin the observation scaling, so the filter cannot be rebuilt.")
    scenario = Scenario.from_json(scen_dir / "scenario.json")
    model_file = ppo_path if is_zip else ppo_path / "model.zip"
    try:
        if int(np.__version__.split(".")[0]) < 2:
            raise ModuleNotFoundError(
                "checkpoint metadata was serialized with NumPy 2")
        from safety_sb3 import ReachAvoidPPO1P, SafetyPPO1P
        Learner = ReachAvoidPPO1P if scenario.reach_avoid else SafetyPPO1P
        model = Learner.load(str(model_file), device=device)
    except (ModuleNotFoundError, SystemError) as exc:
        # Portable inference fallback. SB3's JSON metadata contains cloudpickle
        # objects tied to the training Python/NumPy build; the actual policy
        # state_dict is portable and sufficient for evaluation.
        import io
        import zipfile
        import torch as th
        from gymnasium import spaces
        from stable_baselines3.common.policies import ActorCriticPolicy

        args_file = scen_dir / "train_args.json"
        train_args = json.loads(args_file.read_text()) if args_file.exists() else {}
        arch = list(train_args.get("net_arch", [256, 256]))
        dev = th.device("cpu" if device == "auto" else device)
        policy = ActorCriticPolicy(
            spaces.Box(-np.inf, np.inf, shape=(scenario.obs_cfg.dim,), dtype=np.float32),
            spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
            lr_schedule=lambda _: 0.0,
            net_arch=dict(pi=arch, vf=arch),
        ).to(dev)
        with zipfile.ZipFile(model_file) as archive:
            state = th.load(io.BytesIO(archive.read("policy.pth")), map_location=dev)
        policy.load_state_dict(state, strict=True)
        policy.set_training_mode(False)

        class _PolicyOnlyModel:
            def __init__(self, p):
                self.policy = p
                self.device = dev

            def predict(self, observation, deterministic=True):
                return self.policy.predict(observation, deterministic=deterministic)

        model = _PolicyOnlyModel(policy)
        print(f"portable policy-only load ({type(exc).__name__}: {exc})", flush=True)
    obs_rms = None
    vecnorm = scen_dir / "vecnormalize.pkl"
    if vecnorm.exists():
        import pickle
        with open(vecnorm, "rb") as f:
            obs_rms = pickle.load(f).obs_rms
    return model, scenario, obs_rms


def controller_specs(methods, eps_list) -> list:
    """Expand the requested methods into individual controllers.

    ``safety_ppo`` expands once per ``--eps-engage`` value: that threshold *is*
    the safety/permissiveness trade-off, so sweeping it is a first-class use.
    """
    specs = []
    for m in methods:
        if m == "safety_ppo":
            specs.extend((m, float(e)) for e in eps_list)
        else:
            specs.append((m, None))
    return specs


def build_controller(spec, env, args, ppo_bundle=None, algo_cache=None):
    """One :class:`~ma_safety_filter.filters.Controller` for one spec."""
    from .filters import (GCBFPlusPolicy, GCBFPlusQPFilter, HandCBFQPFilter,
                          NominalController, SafetyPPOValueFilter)

    method, eps = spec
    if method == "nominal":
        return NominalController(env)
    if method in ("gcbf+", "gcbf+_qp"):
        cache = algo_cache if algo_cache is not None else {}
        if "gcbf" not in cache:  # the policy and the QP share one set of weights
            path = args.gcbf_path or default_gcbf_path(args.env)
            cache["gcbf"] = load_gcbf_algo(env, path, args.gcbf_step)
        algo, _ = cache["gcbf"]
        return GCBFPlusPolicy(algo) if method == "gcbf+" else GCBFPlusQPFilter(algo, env)
    if method in ("dec_share_cbf", "centralized_cbf"):
        from gcbfplus.algo import make_algo
        algo = make_algo(algo=method, env=env, node_dim=env.node_dim,
                         edge_dim=env.edge_dim, state_dim=env.state_dim,
                         action_dim=env.action_dim, n_agents=env.num_agents,
                         alpha=args.alpha)
        return HandCBFQPFilter(algo, env, name=method)
    if method == "safety_ppo":
        model, scenario, obs_rms = ppo_bundle
        # "auto" keeps the hysteresis band the same *width* at every point of
        # an eps sweep; a fixed value would silently collapse the band once
        # eps_engage passes it (the filter clamps release >= engage).
        release = (eps + AUTO_RELEASE_BAND if args.eps_release == "auto"
                   else float(args.eps_release))
        horizon = int(getattr(args, "filter_horizon", 1))
        f = SafetyPPOValueFilter(model, env, scenario.obs_cfg, env.num_agents,
                                 eps_engage=eps, eps_release=release,
                                 mode=args.filter_mode,
                                 residual=scenario.residual_action,
                                 residual_gain=scenario.residual_gain,
                                 neighbor_selection=args.neighbor_selection,
                                 neighbor_risk_horizon=args.neighbor_risk_horizon,
                                 horizon=horizon)
        f.obs_rms = obs_rms
        if len(args.eps_engage) > 1 or horizon != 1:
            tag = f"eps={eps:g}" + (f",H={horizon}" if horizon != 1 else "")
            f.name = f"safety_ppo({tag})"
        return f
    raise ValueError(f"unknown method {method!r}")


# ------------------------------------------------------------------------- jobs
def run_job(payload: dict) -> dict:
    """Evaluate one (method, eps, team size) combination.  Runs in a worker."""
    # Before importing jax: XLA sizes its CPU thread pools from the number of
    # *visible* cores, so on a 256-core box every worker would spawn hundreds of
    # threads and the pool dies on the cgroup thread limit ("Thread tf_XLAEigen
    # creation via pthread_create() failed").  Pinning each worker to a slice
    # both caps the pools and keeps the workers off each other's cores.
    cpus = payload.get("cpus")
    if cpus:
        try:
            os.sched_setaffinity(0, set(cpus))
        except (AttributeError, OSError):
            pass

    from .world import make_env_isolated

    args = argparse.Namespace(**payload["args"])
    spec, n = tuple(payload["spec"]), payload["n"]

    env = make_env_isolated(env_id=args.env, num_agents=n, area_size=args.area_size,
                            max_step=args.max_step, num_obs=args.obs,
                            n_rays=args.n_rays)
    ppo_bundle = None
    if spec[0] == "safety_ppo":
        ppo_bundle = load_safety_ppo(args.ppo_path, args.device)
    controller = build_controller(spec, env, args, ppo_bundle)

    res = evaluate_controller(env, controller, n_episodes=args.epi,
                              max_step=args.max_step, seed=args.seed,
                              keep_rollouts=args.video)
    rollouts = res.pop("rollouts", None)
    if rollouts:
        render(env, rollouts[0],
               pathlib.Path(payload["video_dir"]) / f"{controller.name}_n{n}.mp4",
               dpi=args.dpi)
    return {"method": controller.name, "num_agents": n, "area_size": args.area_size,
            "n_obs": args.obs, **res}


def _format(row: dict) -> str:
    return (f"[n={row['num_agents']:3d}] {row['method']:>20s}  "
            f"safe {row['safe_rate']*100:6.2f}%  "
            f"finish {row['finish_rate']*100:6.2f}%  "
            f"success {row['success_rate']*100:6.2f}%  "
            f"intervene {row['intervention_rate']*100:6.2f}%  "
            f"cost {row['cost']:.3f}")


def write_results(rows: list, out: str) -> None:
    path = pathlib.Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".json":
        path.write_text(json.dumps(rows, indent=2))
    else:
        import csv
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {path}")


# ------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ppo-path", type=str, default=None,
                   help="directory holding model.zip + scenario.json")
    p.add_argument("--gcbf-path", type=str, default=None,
                   help="a pretrained GCBF+ directory (config.yaml + models/); "
                        "defaults to the one shipped with the installed gcbfplus")
    p.add_argument("--gcbf-step", type=int, default=None)
    p.add_argument("--env", type=str, default="DoubleIntegrator")
    p.add_argument("--methods", type=str, nargs="+", choices=list(METHODS),
                   default=["nominal", "gcbf+", "gcbf+_qp", "safety_ppo"])
    p.add_argument("-n", "--num-agents", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--area-size", type=float, default=4.0)
    p.add_argument("--obs", type=int, default=8, help="number of obstacles")
    p.add_argument("--n-rays", type=int, default=32)
    p.add_argument("--max-step", type=int, default=256)
    p.add_argument("--epi", type=int, default=10)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--alpha", type=float, default=1.0,
                   help="alpha of the hand-designed CBF-QP baselines")
    p.add_argument("--eps-engage", type=float, nargs="+", default=[0.0],
                   help="hand over to the safety actor below this score; pass "
                        "several values to sweep the safety/permissiveness trade-off")
    p.add_argument("--eps-release", default="auto",
                   help=f"release threshold (hysteresis).  'auto' (default) uses "
                        f"eps_engage + {AUTO_RELEASE_BAND}, keeping the band the "
                        f"same width across an eps sweep; a number fixes it")
    p.add_argument("--filter-horizon", type=int, default=1,
                   help="steps the lookahead rolls forward under the held "
                        "nominal action; the filter engages on "
                        "min(min_h g(s_h), V(s_H)). 1 = the original one-step "
                        "rule. Longer buys warning time at the price of "
                        "constant-velocity extrapolation error on neighbours")
    p.add_argument("--filter-mode", type=str, default="lookahead",
                   choices=["lookahead", "value"])
    p.add_argument("--neighbor-selection", type=str, default="nearest",
                   choices=["nearest", "pairwise_cpa"],
                   help="deployment-only ordering of in-range neighbours; "
                        "pairwise_cpa ranks by lowest constant-velocity "
                        "closest-approach safety margin")
    p.add_argument("--neighbor-risk-horizon", type=float, default=1.0,
                   help="seconds of constant-relative-velocity lookahead used "
                        "by --neighbor-selection pairwise_cpa")
    p.add_argument("--out", type=str, default=None, help="write results as csv/json")
    p.add_argument("--video", action="store_true", help="render one episode per method")
    p.add_argument("--dpi", type=int, default=100)
    p.add_argument("--device", type=str, default="cuda",
                   help="torch device for the SafetyPPO networks")
    p.add_argument("--jax-platform", type=str, default="cpu",
                   choices=["cpu", "gpu", "auto"],
                   help="device for the simulator, GCBF+ nets and the CBF-QP; cpu "
                        "is faster for all of them except the QP at large team "
                        "sizes (see ma_safety_filter._platform)")
    p.add_argument("--jobs", type=int, default=1,
                   help="evaluate this many (method, team size) pairs in parallel")
    return p


def main():
    args = build_parser().parse_args()

    # must happen before anything imports jax
    from ._platform import select_jax_platform
    select_jax_platform(args.jax_platform)

    specs = controller_specs(args.methods, args.eps_engage)
    if any(s[0] == "safety_ppo" for s in specs) and args.ppo_path is None:
        raise SystemExit("--ppo-path is required when evaluating safety_ppo")

    out_dir = pathlib.Path(args.out).parent if args.out else pathlib.Path(".")
    payloads = [{"spec": spec, "n": n, "args": vars(args),
                 "video_dir": str(out_dir / "videos")}
                for n in args.num_agents for spec in specs]

    if args.jobs > 1:  # hand every worker its own slice of cores (see run_job)
        avail = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") \
            else list(range(os.cpu_count() or 1))
        per_job = max(1, min(8, len(avail) // args.jobs))
        for i, payload in enumerate(payloads):
            start = (i % args.jobs) * per_job
            payload["cpus"] = avail[start:start + per_job] or avail[:per_job]

    rows = []
    if args.jobs > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed

        # Keep each worker near-single-threaded: these are many small kernels,
        # and the parallelism that pays here is job-level, not intra-op.
        # XLA's CPU backend sizes its Eigen pool by *core count* (256 here), so
        # without this a dozen workers blow past the cgroup thread limit and the
        # pool dies with "Thread tf_XLAEigen creation via pthread_create() failed".
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        os.environ.setdefault(
            "XLA_FLAGS",
            "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
        print(f"evaluating {len(payloads)} jobs on {args.jobs} workers "
              f"(jax={args.jax_platform}, torch={args.device})", flush=True)
        with ProcessPoolExecutor(max_workers=args.jobs,
                                 mp_context=mp.get_context("spawn")) as ex:
            futures = {ex.submit(run_job, p): p for p in payloads}
            for fut in as_completed(futures):
                # One method blowing up (the centralized CBF-QP runs out of GPU
                # memory somewhere past a few hundred agents) must not throw away
                # every other result in the sweep.
                try:
                    row = fut.result()
                except Exception as exc:  # noqa: BLE001 - report and carry on
                    p = futures[fut]
                    print(f"[n={p['n']:4d}] {p['spec'][0]:>20s}  FAILED: "
                          f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}",
                          flush=True)
                    continue
                rows.append(row)
                print(_format(row), flush=True)
        rows.sort(key=lambda r: (r["num_agents"], r["method"]))
    else:
        for payload in payloads:
            try:
                rows.append(run_job(payload))
            except Exception as exc:  # noqa: BLE001
                print(f"[n={payload['n']:4d}] {payload['spec'][0]:>20s}  FAILED: "
                      f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}",
                      flush=True)
                continue
            print(_format(rows[-1]), flush=True)

    if args.out and rows:
        write_results(rows, args.out)


if __name__ == "__main__":
    main()
