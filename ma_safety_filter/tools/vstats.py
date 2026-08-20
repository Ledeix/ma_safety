"""Empirical range of the learned safety value V and of the filter score.

Rolls the *nominal* controller out (so the state distribution is the one the
filter actually gates on) and records, per (agent, step):

    V(s)                     critic at the current observation
    g(s')                    normalized margin one step ahead under u_ref
    score = min(g(s'), V(s'))   what SafetyPPOValueFilter thresholds on
    g_raw(s)                 the same margin in metres, before cap/normalize
"""
import argparse
import pathlib
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--ppo-path", required=True)
p.add_argument("-n", "--num-agents", type=int, default=8)
p.add_argument("--area-size", type=float, default=4.0)
p.add_argument("--obs", type=int, default=8)
p.add_argument("--max-step", type=int, default=256)
p.add_argument("--epi", type=int, default=3)
p.add_argument("--seed", type=int, default=1234)
args = p.parse_args()

from ma_safety_filter import select_jax_platform
select_jax_platform("cpu")

import jax
import jax.numpy as jnp
import jax.random as jr

from ma_safety_filter import observations as O
from ma_safety_filter.evaluate import load_safety_ppo
from ma_safety_filter.filters import SafetyPPOValueFilter, _graph_observations
from ma_safety_filter.world import make_env_isolated

model, scenario, obs_rms = load_safety_ppo(args.ppo_path, device="cpu")
cfg = scenario.obs_cfg
env = make_env_isolated(env_id=scenario.env_id, num_agents=args.num_agents,
                        area_size=args.area_size, max_step=args.max_step,
                        num_obs=args.obs, n_rays=cfg.n_rays)

f = SafetyPPOValueFilter(model, env, cfg, env.num_agents, eps_engage=-1e9,
                         eps_release=-1e9, residual=scenario.residual_action,
                         residual_gain=scenario.residual_gain)
f.obs_rms = obs_rms

step_fn = jax.jit(lambda g, u: env.step(g, u, get_eval_info=False))
reset_fn = jax.jit(env.reset)
u_ref = jax.jit(env.u_ref)

V, Gnext, Score, Graw = [], [], [], []
keys = jr.split(jr.PRNGKey(args.seed), 1000)[:args.epi]
for k in keys:
    graph = reset_fn(k)
    f.reset(env.num_agents)
    for _ in range(args.max_step):
        obs = np.asarray(f._obs_fn(graph), dtype=np.float32)
        u_nom = np.asarray(u_ref(graph), dtype=np.float32)
        v_now = f._values(obs)
        obs_next = O.predict_next_obs(obs, u_nom, cfg)
        g_next = O.margin_from_obs(obs_next, cfg)
        v_next = f._values(obs_next)
        V.append(v_now)
        Gnext.append(g_next)
        Score.append(np.minimum(g_next, v_next))
        Graw.append(np.asarray(O.margin_from_obs(obs, cfg)) * cfg.margin_cap)
        graph, *_ = step_fn(graph, jnp.asarray(u_nom))

V = np.concatenate(V); Gnext = np.concatenate(Gnext)
Score = np.concatenate(Score); Graw = np.concatenate(Graw)

qs = [0, 0.1, 1, 5, 10, 25, 50, 75, 90, 99, 100]


def line(name, x):
    vals = " ".join(f"{np.percentile(x, q):8.4f}" for q in qs)
    print(f"{name:>10s} {vals}   mean {x.mean():7.4f}  max {x.max():7.4f}")


print(f"n={args.num_agents} area={args.area_size} samples={V.size} "
      f"margin_cap={cfg.margin_cap} (= d_safe, metres)")
print(f"{'':>10s} " + " ".join(f"{('p'+str(q)):>8s}" for q in qs))
line("V(s)", V)
line("g(s')", Gnext)
line("score", Score)
print()
for eps in (0.2, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
    print(f"  P(score < {eps:4.2f}) = {100*(Score < eps).mean():6.2f}%    "
          f"P(V < {eps:4.2f}) = {100*(V < eps).mean():6.2f}%")
print()
print(f"  fraction of states where the margin is saturated (g == 1): "
      f"{100*(Gnext >= 0.999).mean():.2f}%")
print(f"  raw margin in metres: p1 {np.percentile(Graw,1):.4f}  "
      f"p50 {np.percentile(Graw,50):.4f}  max {Graw.max():.4f}")
