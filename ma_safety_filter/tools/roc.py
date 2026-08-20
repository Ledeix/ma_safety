"""Is V(s') a useful collision predictor, and where does the useful threshold sit?

Rolls the *nominal* controller out (no filter) so the labels are the honest
counterfactual "would this agent have crashed if the filter had not engaged",
and scores four predictors on the same one-step-ahead observation the filter
gates on:

    V         critic at s'                       (learned)
    score     min(g(s'), V(s'))                  (what SafetyPPOValueFilter uses)
    g         normalized margin at s'            (no learning)
    g_brake   margin minus braking distance      (no learning, velocity aware)

Label: agent i collides at some step in (t, t+k].  Samples that are *already*
in collision at t are dropped -- predicting an ongoing collision is free.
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
p.add_argument("--horizons", type=int, nargs="+", default=[3, 10, 33])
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

BIG = 1e6


def braking_margin(obs, cfg, a_max=None, ego_only=True):
    """Margin minus the distance needed to stop the closing motion.

    ``d - 2r - v_close^2 / (2 a)``, with ``v_close`` the range rate along the
    line of sight (only the closing half counts) and ``a`` the deceleration the
    ego alone can produce (``ego_only``) or the pair together.
    Same units as ``g``: divided by ``margin_cap``.
    """
    obs = np.atleast_2d(np.asarray(obs, dtype=np.float32))
    a = (1.0 / cfg.mass) if a_max is None else a_max
    a_rel = a if ego_only else 2.0 * a

    nb = obs[:, cfg.slice_neighbors].reshape(len(obs), cfg.k_neighbors, 5)
    rel_p = nb[:, :, 0:2] * cfg.r_sense
    rel_v = nb[:, :, 2:4] * cfg.v_max
    d = np.linalg.norm(rel_p, axis=-1)
    los = rel_p / np.maximum(d, 1e-6)[..., None]
    v_close = np.maximum(-(rel_v * los).sum(-1), 0.0)     # >0 when approaching
    nb_m = d - 2.0 * cfg.car_radius - v_close ** 2 / (2.0 * a_rel)
    nb_m = np.where(nb[:, :, 4] > 0, nb_m, BIG).min(axis=1)

    li = obs[:, cfg.slice_lidar].reshape(len(obs), cfg.k_lidar, 3)
    hit_p = li[:, :, 0:2] * cfg.r_sense
    d_l = np.linalg.norm(hit_p, axis=-1)
    los_l = hit_p / np.maximum(d_l, 1e-6)[..., None]
    v_ego = obs[:, cfg.slice_ego_vel] * cfg.v_max
    v_close_l = np.maximum((v_ego[:, None, :] * los_l).sum(-1), 0.0)
    li_m = d_l - cfg.car_radius - v_close_l ** 2 / (2.0 * a)
    li_m = np.where(li[:, :, 2] > 0, li_m, BIG).min(axis=1)

    return np.minimum(nb_m, li_m) / cfg.margin_cap


def auc(scores, labels):
    """P(a future-collider scores lower than a survivor); low score = risky."""
    pos, neg = labels.astype(bool), ~labels.astype(bool)
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    r = rankdata(-scores)                       # rank 1 = highest score = safest
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
                 / (pos.sum() * neg.sum()))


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
coll_fn = jax.jit(env.collision_mask)

# per episode: (T, n) arrays
EP = []
keys = jr.split(jr.PRNGKey(args.seed), 1000)[:args.epi]
for k in keys:
    graph = reset_fn(k)
    V, S, G, B, C = [], [], [], [], []
    for _ in range(args.max_step):
        obs = np.asarray(f._obs_fn(graph), dtype=np.float32)
        u_nom = np.asarray(u_ref(graph), dtype=np.float32)
        obs_next = O.predict_next_obs(obs, u_nom, cfg)
        v = f._values(obs_next)
        g = O.margin_from_obs(obs_next, cfg)
        V.append(v)
        S.append(np.minimum(g, v))
        G.append(g)
        B.append(braking_margin(obs_next, cfg))
        C.append(np.asarray(coll_fn(graph)))
        graph, *_ = step_fn(graph, jnp.asarray(u_nom))
    C.append(np.asarray(coll_fn(graph)))
    EP.append(dict(V=np.stack(V), score=np.stack(S), g=np.stack(G),
                   g_brake=np.stack(B), coll=np.stack(C)))

PREDS = ("V", "score", "g", "g_brake")
print(f"n={args.num_agents} area={args.area_size} epi={args.epi} "
      f"steps={args.max_step}  ({args.epi * args.max_step * args.num_agents} samples)")

for k in args.horizons:
    X = {p_: [] for p_ in PREDS}
    Y = []
    for ep in EP:
        coll = ep["coll"]                          # (T+1, n)
        T = coll.shape[0] - 1
        # collides at some step in (t, t+k]
        fut = np.stack([coll[t + 1:t + 1 + k].max(axis=0) for t in range(T)])
        alive = ~coll[:T]                          # not already in collision at t
        for p_ in PREDS:
            X[p_].append(ep[p_][alive])
        Y.append(fut[alive])
    Y = np.concatenate(Y)
    print(f"\n--- horizon k={k} steps ({k * cfg.dt:.2f}s):  "
          f"positives {100 * Y.mean():.2f}%  ({Y.sum()} / {Y.size})")
    for p_ in PREDS:
        x = np.concatenate(X[p_])
        print(f"    AUC {p_:>8s} = {auc(x, Y):.4f}")

# operating points, at the middle horizon, for the two learned predictors
k = args.horizons[len(args.horizons) // 2]
X, Y = {p_: [] for p_ in PREDS}, []
for ep in EP:
    coll = ep["coll"]
    T = coll.shape[0] - 1
    fut = np.stack([coll[t + 1:t + 1 + k].max(axis=0) for t in range(T)])
    alive = ~coll[:T]
    for p_ in PREDS:
        X[p_].append(ep[p_][alive])
    Y.append(fut[alive])
Y = np.concatenate(Y)
print(f"\n=== operating points at k={k} ({k * cfg.dt:.2f}s) ===")
print(f"{'thr':>6s} " + "".join(
    f"{p_ + ' TPR':>12s}{p_ + ' FPR':>12s}" for p_ in ("score", "g_brake")))
for thr in (0.0, 0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
    row = f"{thr:6.2f} "
    for p_ in ("score", "g_brake"):
        x = np.concatenate(X[p_])
        fire = x < thr
        row += (f"{100 * fire[Y.astype(bool)].mean():11.1f}%"
                f"{100 * fire[~Y.astype(bool)].mean():11.1f}%")
    print(row)

# --- warning lead time: how early does a threshold fire before a collision onset
print("\n=== continuous warning lead before collision onset (steps; dt=0.03s) ===")
print(f"{'thr':>6s}  {'predictor':>8s}  {'events':>7s}  {'p25':>5s}  {'median':>6s}  "
      f"{'p75':>5s}  {'no warning':>10s}")
for p_ in ("score", "g_brake"):
    for thr in (0.0, 0.2, 0.3, 0.5, 0.7, 0.8):
        leads, missed, events = [], 0, 0
        for ep in EP:
            coll, x = ep["coll"], ep[p_]
            T = x.shape[0]
            onset = coll[1:T + 1] & ~coll[:T]      # first step of a collision
            for t, i in zip(*np.where(onset)):
                if t == 0:
                    continue
                events += 1
                lead = 0
                while lead < t and x[t - 1 - lead, i] < thr:
                    lead += 1
                if lead == 0:
                    missed += 1
                leads.append(lead)
        leads = np.asarray(leads)
        if events == 0:
            continue
        print(f"{thr:6.2f}  {p_:>8s}  {events:7d}  {np.percentile(leads, 25):5.1f}  "
              f"{np.median(leads):6.1f}  {np.percentile(leads, 75):5.1f}  "
              f"{100 * missed / events:9.1f}%")
