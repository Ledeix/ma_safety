"""Is the critic wrong specifically at the states where the filter takes over?

Three state distributions, same env, same seeds, same critic:

  train-like  the first n_ego agents run the policy at EVERY step (what training
              actually samples), the rest are nominal traffic
  handoff     every agent runs the deployed filter; we look only at the steps
              where an agent goes disengaged -> engaged
  handoff+latch  same, but once engaged an agent never hands back, so the future
              really is "pi from here on" -- the thing V^pi claims to predict

For every recorded state we compare the critic V(s) against the realized avoid
backup computed backwards along the trajectory that actually happened:

    V_real(t) = (1-g)*g(t) + g*min(g(t), V_real(t+1)),   V_real(T) = g(T)

V(s) - V_real(s) > 0 means the critic was OPTIMISTIC about that state.
"""
import argparse
import json
import pathlib

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--ppo-path", required=True)
p.add_argument("-n", "--num-agents", type=int, default=8)
p.add_argument("--area-size", type=float, default=4.0)
p.add_argument("--obs", type=int, default=8)
p.add_argument("--max-step", type=int, default=256)
p.add_argument("--epi", type=int, default=5)
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--horizon", type=int, default=10)
p.add_argument("--eps", type=float, default=0.0)
args = p.parse_args()

from ma_safety_filter import select_jax_platform
select_jax_platform("cpu")

import jax
import jax.numpy as jnp
import jax.random as jr

from ma_safety_filter import observations as O
from ma_safety_filter.evaluate import load_safety_ppo
from ma_safety_filter.filters import SafetyPPOValueFilter
from ma_safety_filter.world import make_env_isolated

model, scenario, obs_rms = load_safety_ppo(args.ppo_path, device="cpu")
cfg = scenario.obs_cfg
root = pathlib.Path(args.ppo_path)
targs = json.loads((root / "train_args.json").read_text()) if (root / "train_args.json").exists() else {}
GAMMA = float(targs.get("gamma", 0.99)) if targs.get("no_gamma_anneal") else 0.9999
print(f"model {root.name}  gamma used for the realized target: {GAMMA}"
      f"  (train gamma {targs.get('gamma')}, anneal {'off' if targs.get('no_gamma_anneal') else 'on'})")

env = make_env_isolated(env_id=scenario.env_id, num_agents=args.num_agents,
                        area_size=args.area_size, max_step=args.max_step,
                        num_obs=args.obs, n_rays=cfg.n_rays)
f = SafetyPPOValueFilter(model, env, cfg, env.num_agents, eps_engage=args.eps,
                         eps_release=args.eps + 0.05, horizon=args.horizon,
                         residual=scenario.residual_action,
                         residual_gain=scenario.residual_gain)
f.obs_rms = obs_rms

step_fn = jax.jit(lambda g, u: env.step(g, u, get_eval_info=False))
reset_fn, u_ref = jax.jit(env.reset), jax.jit(env.u_ref)
states_fn = jax.jit(lambda g: g.type_states(type_idx=0, n_type=args.num_agents))
n_ego_train = int(scenario.n_ego)


def realized_backup(g_traj):
    """(T, n) margins -> (T, n) realized avoid-backup value at each step."""
    T = g_traj.shape[0]
    out = np.empty_like(g_traj)
    out[-1] = g_traj[-1]
    for t in range(T - 2, -1, -1):
        out[t] = (1 - GAMMA) * g_traj[t] + GAMMA * np.minimum(g_traj[t], out[t + 1])
    return out


def run(mode):
    """mode: 'train-like' | 'handoff' | 'handoff-latch'"""
    V_all, real_all, mask_all = [], [], []
    for k in jr.split(jr.PRNGKey(args.seed), args.epi):
        graph = reset_fn(k)
        f.reset(env.num_agents)
        if mode == "handoff-latch":
            f.eps_release = 1e9          # once engaged, never handed back
        else:
            f.eps_release = args.eps + 0.05
        Vs, gs, marks, prev = [], [], [], np.zeros(env.num_agents, bool)
        for _ in range(args.max_step):
            obs = np.asarray(f._obs_fn(graph), dtype=np.float32)
            Vs.append(f._values(obs))
            st = states_fn(graph)
            gs.append(np.asarray(O.safety_margins(st, graph.env_states.obstacle, cfg)))
            if mode == "train-like":
                # exactly the training composition: first n_ego always on policy
                u = np.array(u_ref(graph), dtype=np.float32)   # writable copy
                a = f._safe_actions(obs[:n_ego_train])
                u[:n_ego_train] = (np.clip(u[:n_ego_train] + f.residual_gain * a, -1, 1)
                                   if f.residual else a)
                mark = np.zeros(env.num_agents, bool)
                mark[:n_ego_train] = True          # every step counts for these
                u = jnp.asarray(u)
            else:
                u = f(graph)
                mark = f.engaged & ~prev           # the take-over steps only
                prev = f.engaged.copy()
            marks.append(mark)
            graph, *_ = step_fn(graph, u)
        st = states_fn(graph)
        gs.append(np.asarray(O.safety_margins(st, graph.env_states.obstacle, cfg)))
        g_traj = np.stack(gs)                       # (T+1, n)
        real = realized_backup(g_traj)[:-1]         # align with V
        V_all.append(np.stack(Vs)); real_all.append(real); mask_all.append(np.stack(marks))
    V = np.concatenate(V_all); R = np.concatenate(real_all); M = np.concatenate(mask_all)
    return V[M], R[M]


print(f"\nn={args.num_agents}  filter: H={args.horizon}, eps={args.eps}  "
      f"({args.epi} episodes x {args.max_step} steps)")
print(f"{'分布':<16} {'样本':>7} {'V 均值':>8} {'实际值均值':>11} {'偏差 V-实际':>12} "
      f"{'p50':>7} {'p90':>7} {'乐观占比':>9} {'实际<0 而 V>=0':>15}")
for mode, label in (("train-like", "训练分布"), ("handoff", "接管状态"),
                    ("handoff-latch", "接管+锁存")):
    V, R = run(mode)
    if V.size == 0:
        print(f"{label:<16} (无样本)")
        continue
    d = V - R
    miss = float(((R < 0) & (V >= 0)).mean() * 100)
    print(f"{label:<16} {V.size:>7} {V.mean():8.4f} {R.mean():11.4f} {d.mean():12.4f} "
          f"{np.percentile(d, 50):7.4f} {np.percentile(d, 90):7.4f} "
          f"{100 * (d > 0).mean():8.1f}% {miss:14.1f}%")
print("\n偏差>0 = critic 高估（乐观）。最后一列 = 实际会出事、critic 却说安全的比例。")
