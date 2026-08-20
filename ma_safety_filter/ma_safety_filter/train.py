"""Train a decentralized safety filter with ``SafetyPPO1P`` on 8 agents.

The learner is a single-agent HJ-safety PPO: the reward channel carries the
physical margin ``g(s)`` of the ego, episodes end when ``g < 0``, and the critic
it converges to is the certificate the filter gates on.  What makes it
*multi-agent* is only the environment (:mod:`ma_safety_filter.vec_env`): one SB3
sub-env per ego agent, seven neighbours in the observation, and traffic driven
by the shared GCBF+ nominal controller.

CLI::

    python -m ma_safety_filter.train --steps 3000000 --logdir logs/safety_ppo/di_8
"""
from __future__ import annotations

import argparse
import json
import pathlib

# NOTE: jax is imported lazily (inside main), so --jax-platform can still
# choose the backend -- JAX reads it only at its first import.
from .scenario import Scenario, obs_cfg_from_env


def build_scenario(args) -> Scenario:
    from .world import make_env_isolated

    probe = make_env_isolated(env_id=args.env, num_agents=args.num_agents,
                              area_size=args.area_size, max_step=args.max_step,
                              num_obs=args.obs, n_rays=args.n_rays)
    obs_cfg = obs_cfg_from_env(probe, k_neighbors=args.k_neighbors,
                               k_lidar=args.k_lidar, margin_cap=args.margin_cap,
                               observe_all_neighbors=args.observe_all_neighbors,
                               neighbor_clip=args.neighbor_clip,
                               pad_mode=args.pad_mode,
                               sense_radius=args.sense_radius,
                               brake_margin=args.brake_margin,
                               brake_accel=args.brake_accel)
    if args.k_neighbors + 1 != args.num_agents:
        print(f"note: training with {args.num_agents} agents but k_neighbors="
              f"{args.k_neighbors}; each ego sees its {args.k_neighbors} nearest.")
    return Scenario(env_id=args.env, num_agents=args.num_agents, n_ego=args.n_ego,
                    n_worlds=args.n_worlds, area_size=args.area_size,
                    n_obs=args.obs, max_step=args.max_step, dt=float(probe.dt),
                    residual_action=args.residual_action,
                    residual_gain=args.residual_gain,
                    reach_avoid=args.reach_avoid, reach_scale=args.reach_scale,
                    obs_cfg=obs_cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    # --- scenario
    p.add_argument("--env", type=str, default="DoubleIntegrator")
    p.add_argument("-n", "--num-agents", type=int, default=8)
    p.add_argument("--n-ego", type=int, default=4,
                   help="learners per world; the rest are nominal-driven traffic")
    p.add_argument("--n-worlds", type=int, default=32)
    p.add_argument("--area-size", type=float, default=4.0,
                   help="4.0 matches what GCBF+ trains DoubleIntegrator on "
                        "(settings.yaml); shrink it to ~2.0 to trade fidelity "
                        "for a denser stream of conflicts")
    p.add_argument("--obs", type=int, default=8, help="number of obstacles")
    p.add_argument("--n-rays", type=int, default=32)
    p.add_argument("--max-step", type=int, default=256,
                   help="per-agent episode length; 256 is gcbfplus' DEFAULT_MAX_STEP")
    p.add_argument("--k-neighbors", type=int, default=7)
    p.add_argument("--k-lidar", type=int, default=8)
    p.add_argument("--margin-cap", type=float, default=None)
    p.add_argument("--observe-all-neighbors", action="store_true",
                   help="report the k nearest neighbours regardless of range "
                        "instead of masking past comm_radius (see EgoObsConfig)")
    p.add_argument("--neighbor-clip", type=float, default=4.0,
                   help="with --observe-all-neighbors, cap |rel_pos|/comm_radius here")
    p.add_argument("--sense-radius", type=float, default=None,
                   help="ego sensing radius (neighbour gating, position scale, "
                        "LiDAR range). Defaults to the env's comm_radius (0.5). "
                        "NOTE: this does NOT touch comm_radius itself, which the "
                        "shared nominal controller clips its goal error at and "
                        "which must stay equal to the env's value")
    p.add_argument("--pad-mode", type=str, default="constant",
                   choices=("constant", "receding_ego"),
                   help="what an empty neighbour slot looks like: 'constant' "
                        "puts every one at (pad_far, pad_far) at rest; "
                        "'receding_ego' spreads them around the ego and has "
                        "them recede at v_max (see EgoObsConfig)")
    p.add_argument("--reach-avoid", action="store_true",
                   help="train the reach-avoid value instead of the avoid one: "
                        "V = (1-g)*min(l,g) + g*min(g, max(l, V')). Adds the "
                        "target margin l(s) (>=0 at the goal) on info['l_x'] and "
                        "makes reaching the goal a terminal success. The avoid "
                        "objective has no goal term at all, so its optimal policy "
                        "is to flee")
    p.add_argument("--reach-scale", type=float, default=None,
                   help="metres l is normalized by before clipping to [-1, 1]; "
                        "default = --area-size. Must NOT be margin_cap: the goal "
                        "is metres away while a collision happens at 0.1 m, so "
                        "sharing a normalizer pins l at the clip in ~97%% of "
                        "states and collapses the critic to a constant")
    p.add_argument("--brake-margin", action="store_true",
                   help="charge every clearance its braking distance: "
                        "g = d - 2r - v_close^2/(2a) instead of g = d - 2r, so "
                        "g < 0 means 'cannot stop in time' rather than "
                        "'already touching'. The zero level set is then a strict "
                        "superset of gcbfplus' collision_mask (the metrics are "
                        "unaffected -- they read collision_mask directly)")
    p.add_argument("--brake-accel", type=float, default=None,
                   help="deceleration assumed by --brake-margin, m/s^2; "
                        "default u_max/mass = 10")
    p.add_argument("--residual-gain", type=float, default=1.0,
                   help="u = clip(u_ref + gain * a); GCBF+ uses 2")
    p.add_argument("--residual-action", action="store_true",
                   help="learn a correction on the shared nominal "
                        "(u = clip(u_ref + a)) instead of replacing it -- the "
                        "structure GCBF+ uses; keeps goal-seeking drive in the "
                        "loop while the filter is engaged")
    # --- learner
    p.add_argument("--steps", type=int, default=16_384_000,
                   help="ego transitions.  The default matches GCBF+'s own "
                        "interaction budget: 1000 training steps x 16 envs x 256 "
                        "env steps = 4.096M world-steps, which at n_ego=4 "
                        "learners per world is 16.384M ego transitions")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-steps", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--net-arch", type=int, nargs="+", default=[256, 256])
    p.add_argument("--no-gamma-anneal", action="store_true")
    p.add_argument("--no-adaptive-lr", action="store_true")
    p.add_argument("--normalize-obs", action="store_true")
    p.add_argument("--background", type=str, default="nominal",
                   choices=["nominal", "filter"],
                   help="'filter' makes the non-learner agents run the current "
                        "value filter too (self-play)")
    # --- bookkeeping
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda",
                   help="torch device for PPO (its updates are the part that "
                        "belongs on a GPU)")
    p.add_argument("--jax-platform", type=str, default="cpu",
                   choices=["cpu", "gpu", "auto"],
                   help="device for the simulator; cpu measured ~3.7x faster "
                        "here (see ma_safety_filter._platform)")
    p.add_argument("--logdir", type=str, default="logs/safety_ppo/di_8")
    p.add_argument("--save-freq", type=int, default=2_000_000)
    p.add_argument("--eval-freq", type=int, default=2_000_000,
                   help="deploy the filter on a full team this often (0 disables)")
    p.add_argument("--eval-agents", type=int, default=8)
    p.add_argument("--eval-area-size", type=float, default=4.0)
    p.add_argument("--eval-obs", type=int, default=8)
    p.add_argument("--eval-epi", type=int, default=3)
    p.add_argument("--eval-max-step", type=int, default=256)
    args = p.parse_args()

    # must happen before anything imports jax
    from ._platform import select_jax_platform
    select_jax_platform(args.jax_platform)

    import numpy as np
    from stable_baselines3.common.callbacks import CheckpointCallback
    from safety_sb3 import ReachAvoidPPO1P, SafetyPPO1P

    from .callbacks import FilterEvalCallback, TrainStatsCallback
    from .vec_env import MultiAgentSafetyVecEnv
    from .world import make_env_isolated

    logdir = pathlib.Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    scenario = build_scenario(args)
    scenario.to_json(logdir / "scenario.json")
    (logdir / "train_args.json").write_text(json.dumps(vars(args), indent=2))

    venv = MultiAgentSafetyVecEnv(scenario, seed=args.seed)
    print(f"training env: {venv.num_envs} ego sub-envs "
          f"({scenario.n_worlds} worlds x {scenario.n_ego} learners, "
          f"{scenario.num_agents} agents each), obs dim {scenario.obs_cfg.dim}")

    # the two learners differ by one line -- the Bellman backup -- which is the
    # whole point of the library's Mode x Players split
    Learner = ReachAvoidPPO1P if scenario.reach_avoid else SafetyPPO1P
    print(f"learner: {Learner.__name__}"
          + (f"  (l_x from the env, terminal_type='all')" if scenario.reach_avoid else ""))
    model = Learner(
        "MlpPolicy", venv,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
        policy_kwargs=dict(net_arch=dict(pi=list(args.net_arch),
                                         vf=list(args.net_arch))),
        adaptive_lr=not args.no_adaptive_lr,
        gamma_anneal=not args.no_gamma_anneal,
        normalize_obs=args.normalize_obs,
        seed=args.seed,
        device=args.device,
        verbose=1,
        tensorboard_log=str(logdir / "tb"),
    )

    if args.background == "filter":
        from .observations import margin_from_obs, predict_next_obs
        import torch as th

        cfg = scenario.obs_cfg

        def background_fn(obs: np.ndarray) -> np.ndarray:
            """Non-learner agents run the same filter that will be deployed."""
            u_nom = np.zeros((len(obs), venv.world.action_dim), dtype=np.float32)
            nxt = predict_next_obs(obs, u_nom, cfg)
            with th.no_grad():
                t = th.as_tensor(nxt, dtype=th.float32, device=model.device)
                v = model.policy.predict_values(t).cpu().numpy().reshape(-1)
            engage = np.minimum(margin_from_obs(nxt, cfg), v) < 0.0
            act, _ = model.predict(obs, deterministic=True)
            return np.where(engage[:, None], act, u_nom)

        venv.background_action_fn = background_fn
        print("background agents: self-play (current filter)")

    callbacks = [TrainStatsCallback(venv)]
    if args.save_freq > 0:
        callbacks.append(CheckpointCallback(
            save_freq=max(args.save_freq // venv.num_envs, 1),
            save_path=str(logdir / "checkpoints"), name_prefix="safety_ppo"))
    if args.eval_freq > 0:
        eval_env = make_env_isolated(
            env_id=args.env, num_agents=args.eval_agents,
            area_size=args.eval_area_size, max_step=args.eval_max_step,
            num_obs=args.eval_obs, n_rays=args.n_rays)
        callbacks.append(FilterEvalCallback(
            lambda: model, eval_env, scenario.obs_cfg, args.eval_agents,
            n_episodes=args.eval_epi, max_step=args.eval_max_step,
            eval_freq=args.eval_freq, residual=scenario.residual_action,
            residual_gain=scenario.residual_gain, verbose=1))

    model.learn(total_timesteps=args.steps, callback=callbacks, progress_bar=False)

    model.save(str(logdir / "model"))
    vecnorm = model.get_vec_normalize_env()
    if vecnorm is not None:
        vecnorm.save(str(logdir / "vecnormalize.pkl"))
    print(f"saved model to {logdir / 'model.zip'} and scenario to "
          f"{logdir / 'scenario.json'}")


if __name__ == "__main__":
    main()
