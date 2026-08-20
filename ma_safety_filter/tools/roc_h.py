"""Does a longer lookahead buy warning time at equal intervention cost?

Same nominal rollouts and same labels as roc.py, but the predictor is the
H-step gate the filter now implements:

    score_H(s) = min( min_{h<=H} g(s_h),  V(s_H) )     (s_h under the held u_ref)

Two comparisons, both at EQUAL COST rather than equal eps -- the eps scale means
something different for every H, so matching thresholds would be meaningless:

  * threshold 0            -- the certificate's own boundary, comparable across H
  * threshold at the q-th percentile of that H's own score distribution, where q
    is the firing rate of the H=1 baseline at eps=0.8 (its deployed cost)
"""
import argparse

import numpy as np
from scipy.stats import rankdata

p = argparse.ArgumentParser()
p.add_argument("--ppo-path", required=True)
p.add_argument("-n", "--num-agents", type=int, default=32)
p.add_argument("--area-size", type=float, default=4.0)
p.add_argument("--obs", type=int, default=8)
p.add_argument("--max-step", type=int, default=256)
p.add_argument("--epi", type=int, default=5)
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 5, 10])
p.add_argument("--label-k", type=int, default=10, help="collision within k steps")
p.add_argument("--baseline-eps", type=float, default=0.8)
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
env = make_env_isolated(env_id=scenario.env_id, num_agents=args.num_agents,
                        area_size=args.area_size, max_step=args.max_step,
                        num_obs=args.obs, n_rays=cfg.n_rays)
f = SafetyPPOValueFilter(model, env, cfg, env.num_agents, eps_engage=-1e9,
                         eps_release=-1e9, residual=scenario.residual_action,
                         residual_gain=scenario.residual_gain)
f.obs_rms = obs_rms

step_fn = jax.jit(lambda g, u: env.step(g, u, get_eval_info=False))
reset_fn, u_ref = jax.jit(env.reset), jax.jit(env.u_ref)
coll_fn = jax.jit(env.collision_mask)

EP = []
for k in jr.split(jr.PRNGKey(args.seed), args.epi):
    graph = reset_fn(k)
    S = {h: [] for h in args.horizons}
    C = []
    for _ in range(args.max_step):
        obs = np.asarray(f._obs_fn(graph), dtype=np.float32)
        u_nom = np.asarray(u_ref(graph), dtype=np.float32)
        for h in args.horizons:
            g_min, last = O.rollout_margins(obs, u_nom, cfg, h)
            S[h].append(np.minimum(g_min, f._values(last)))
        C.append(np.asarray(coll_fn(graph)))
        graph, *_ = step_fn(graph, jnp.asarray(u_nom))
    C.append(np.asarray(coll_fn(graph)))
    EP.append({"coll": np.stack(C), **{h: np.stack(S[h]) for h in args.horizons}})


def auc(scores, labels):
    pos, neg = labels.astype(bool), ~labels.astype(bool)
    if not pos.sum() or not neg.sum():
        return float("nan")
    r = rankdata(-scores)
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


k = args.label_k
X, Y = {h: [] for h in args.horizons}, []
for ep in EP:
    coll = ep["coll"]
    T = coll.shape[0] - 1
    fut = np.stack([coll[t + 1:t + 1 + k].max(axis=0) for t in range(T)])
    alive = ~coll[:T]
    for h in args.horizons:
        X[h].append(ep[h][alive])
    Y.append(fut[alive])
Y = np.concatenate(Y)
X = {h: np.concatenate(v) for h, v in X.items()}

print(f"n={args.num_agents}  samples={Y.size}  positives={100 * Y.mean():.2f}% "
      f"(collision within {k} steps = {k * cfg.dt:.2f}s)")

# the cost the H=1 baseline pays at --baseline-eps, as a firing rate
q = float((X[1] < args.baseline_eps).mean())
print(f"cost anchor: H=1 @ eps={args.baseline_eps} fires on {100 * q:.2f}% of "
      f"(agent, step) pairs -- every H below is thresholded to that same rate\n")


def leads(h, thr):
    out, missed, events = [], 0, 0
    for ep in EP:
        coll, x = ep["coll"], ep[h]
        T = x.shape[0]
        onset = coll[1:T + 1] & ~coll[:T]
        for t, i in zip(*np.where(onset)):
            if t == 0:
                continue
            events += 1
            lead = 0
            while lead < t and x[t - 1 - lead, i] < thr:
                lead += 1
            missed += lead == 0
            out.append(lead)
    return np.asarray(out), missed, events


print(f"{'H':>3} {'AUC':>7} | {'--- threshold 0 ---':^34} | "
      f"{'--- matched cost ---':^42}")
print(f"{'':>3} {'':>7} | {'thr':>5} {'TPR':>6} {'FPR':>6} {'lead med':>9} {'no warn':>7} | "
      f"{'thr':>6} {'TPR':>6} {'FPR':>6} {'lead med':>9} {'lead p25':>9}")
for h in args.horizons:
    x = X[h]
    a = auc(x, Y)
    fire0 = x < 0.0
    l0, m0, e0 = leads(h, 0.0)
    thr = float(np.quantile(x, q))
    firem = x < thr
    lm, mm, em = leads(h, thr)
    print(f"{h:>3} {a:7.4f} | {0.0:5.2f} {100 * fire0[Y.astype(bool)].mean():5.1f}% "
          f"{100 * fire0[~Y.astype(bool)].mean():5.1f}% {np.median(l0):9.1f} "
          f"{100 * m0 / max(e0, 1):6.1f}% | {thr:6.3f} "
          f"{100 * firem[Y.astype(bool)].mean():5.1f}% "
          f"{100 * firem[~Y.astype(bool)].mean():5.1f}% "
          f"{np.median(lm):9.1f} {np.percentile(lm, 25):9.1f}")
print("\nlead = consecutive steps the gate was already firing before a collision "
      "onset (dt=0.03s); 'no warn' = onsets with zero lead")
