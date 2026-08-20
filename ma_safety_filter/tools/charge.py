"""How big is the braking charge, in the units eps is measured in?"""
import argparse, numpy as np
p = argparse.ArgumentParser(); p.add_argument("-n", type=int, default=32)
p.add_argument("--area-size", type=float, default=4.0); p.add_argument("--epi", type=int, default=3)
p.add_argument("--max-step", type=int, default=256); a = p.parse_args()
from ma_safety_filter import select_jax_platform; select_jax_platform("cpu")
import jax, jax.numpy as jnp, jax.random as jr, dataclasses
from ma_safety_filter import observations as O
from ma_safety_filter.scenario import obs_cfg_from_env
from ma_safety_filter.world import make_env_isolated
env = make_env_isolated(env_id="DoubleIntegrator", num_agents=a.n, area_size=a.area_size,
                        max_step=a.max_step, num_obs=8, n_rays=32)
cfg = obs_cfg_from_env(env, margin_cap=0.1)
cfg_b = dataclasses.replace(cfg, brake_margin=True)
step = jax.jit(lambda g, u: env.step(g, u, get_eval_info=False))
reset, u_ref = jax.jit(env.reset), jax.jit(env.u_ref)
D = []
for k in jr.split(jr.PRNGKey(1234), a.epi):
    g = reset(k)
    for _ in range(a.max_step):
        st = g.type_states(type_idx=0, n_type=a.n)
        gd = np.asarray(O.safety_margins(st, g.env_states.obstacle, cfg))
        gb = np.asarray(O.safety_margins(st, g.env_states.obstacle, cfg_b))
        D.append(gd - gb)
        g, *_ = step(g, u_ref(g))
D = np.concatenate(D)
print(f"n={a.n}: braking charge g_dist - g_brake, in eps units (1.0 = margin_cap = 0.1 m)")
for q in (50, 75, 90, 95, 99, 99.9, 100):
    print(f"   p{q:<5} {np.percentile(D, q):7.4f}")
print(f"   mean  {D.mean():7.4f}   fraction > 0.1: {100*(D>0.1).mean():.2f}%"
      f"   > 0.3: {100*(D>0.3).mean():.2f}%")
