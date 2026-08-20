"""Ego-centric observation and safety margin for the DoubleIntegrator team.

Two jobs, kept in one module so they cannot drift apart:

* :func:`ego_observations` -- turn the *world* state (all agent states + the
  obstacles) into one fixed-size vector per agent, built only from what that
  agent can sense: its own velocity, its ``k_neighbors`` nearest neighbours
  inside the sensing radius, and its ``k_lidar`` nearest LiDAR returns.  The
  LiDAR is gcbfplus' own :func:`~gcbfplus.env.utils.get_lidar`, so the ego sees
  exactly the obstacle information a GCBF+ agent sees.

* :func:`safety_margins` -- the physical margin ``g(s) >= 0 <=> safe`` that
  rides on the reward channel of ``SafetyPPO1P``.  Its zero level set is
  *identical* to gcbfplus' ``collision_mask``: agent-agent collision below
  ``2 * car_radius``, obstacle collision when the exact box distance drops below
  ``car_radius``.

The one-step observation predictor :func:`predict_next_obs` closes the loop for
deployment: it advances an observation under a candidate action without any
world model, using only the quantities already inside the observation (the
double integrator is exact for the ego, neighbours are assumed to hold their
velocity, LiDAR returns are static world points).  That is what lets the value
filter ask "where does the nominal action take me?" in a decentralized way.
"""
from __future__ import annotations

import functools as ft

import jax
import jax.numpy as jnp
import numpy as np

from gcbfplus.env.utils import get_lidar

from .scenario import EgoObsConfig

BIG = 1e6


# --------------------------------------------------------------------- geometry
def rect_sdf(pos: jnp.ndarray, obstacles, eps: float = 0.0) -> jnp.ndarray:
    """Exact signed distance from a 2-D point to each (rotated) rectangle.

    Sign convention matches :meth:`gcbfplus.env.obstacle.Rectangle.inside`:
    ``inside(pos, r)`` is true iff ``rect_sdf(pos) < r``.

    :param eps: smoothing added under the square root.  ``0.0`` (the default) is
        the exact distance; anything positive costs ``O(eps)`` accuracy and buys
        a gradient that exists *everywhere* -- ``norm`` is not differentiable at
        the origin, which is precisely the case "the point is inside the
        rectangle", and an unguarded NaN there would ride the margin straight
        onto the reward channel.  Only the braking direction uses it.
    """
    center = obstacles.center                       # (n_obs, 2)
    rel = pos[None, :] - center
    c, s = jnp.cos(obstacles.theta), jnp.sin(obstacles.theta)
    qx = jnp.abs(rel[:, 0] * c + rel[:, 1] * s) - obstacles.width / 2
    qy = jnp.abs(rel[:, 0] * s - rel[:, 1] * c) - obstacles.height / 2
    q = jnp.stack([qx, qy], axis=-1)
    outside = jnp.sqrt(jnp.sum(jnp.maximum(q, 0.0) ** 2, axis=-1) + eps)
    inside = jnp.minimum(jnp.maximum(qx, qy), 0.0)
    return outside + inside


def obstacle_distance(pos: jnp.ndarray, obstacles) -> jnp.ndarray:
    """Distance from each point in ``pos`` (n, 2) to the nearest obstacle."""
    if obstacles is None or obstacles.center.shape[0] == 0:
        return jnp.full((pos.shape[0],), BIG)
    return jax.vmap(lambda p: rect_sdf(p, obstacles).min())(pos)


# ----------------------------------------------------------------------- margin
def brake_distance(v_close, a_brake: float):
    """Distance the ego needs to cancel a closing speed of ``v_close``.

    ``v^2 / (2a)`` with ``a = u_max / mass``, the deceleration the ego alone can
    produce along any axis.  Only the *ego* brakes: background traffic runs the
    nominal controller and does not yield, so assuming a cooperative neighbour
    would make the margin optimistic exactly where it matters.
    """
    return v_close ** 2 / (2.0 * float(a_brake))


def raw_margins(agent_states: jnp.ndarray, obstacles, cfg: EgoObsConfig) -> jnp.ndarray:
    """Un-normalized margin in metres, one per agent.

    With ``cfg.brake_margin`` the clearance to every neighbour and obstacle is
    charged its braking distance, ``d - 2r - v_close^2 / (2a)``, so ``g < 0``
    means "can no longer stop before contact" rather than "already touching".
    The zero level set is then a strict superset of gcbfplus' ``collision_mask``
    -- which is the point: the certificate becomes one an agent can act on.
    """
    pos = agent_states[:, :2]
    n = pos.shape[0]
    rel_pos = pos[None, :, :] - pos[:, None, :]              # (i, j) -> p_j - p_i
    dist = jnp.linalg.norm(rel_pos, axis=-1)

    if not cfg.brake_margin:
        g_agent = (dist + jnp.eye(n) * BIG).min(axis=1) - 2.0 * cfg.car_radius
        g_obs = obstacle_distance(pos, obstacles) - cfg.car_radius
        return jnp.minimum(g_agent, g_obs)

    vel = agent_states[:, 2:4]
    rel_vel = vel[None, :, :] - vel[:, None, :]
    los = rel_pos / jnp.maximum(dist, 1e-6)[:, :, None]
    v_close = jnp.maximum(-(rel_vel * los).sum(axis=-1), 0.0)
    g_pair = dist - 2.0 * cfg.car_radius - brake_distance(v_close, cfg.a_brake)
    g_agent = (g_pair + jnp.eye(n) * BIG).min(axis=1)

    d_obs = obstacle_distance(pos, obstacles) - cfg.car_radius
    if obstacles is None or obstacles.center.shape[0] == 0:
        return jnp.minimum(g_agent, d_obs)
    # the SDF gradient is the unit vector pointing *away* from the nearest
    # obstacle surface -- the state-space analogue of the LiDAR bearing the
    # sensed margin uses, so both sides charge the same braking distance.
    away = jax.vmap(jax.grad(lambda p: rect_sdf(p, obstacles, eps=1e-12).min()))(pos)
    away_norm = jnp.linalg.norm(away, axis=-1, keepdims=True)
    away = jnp.where(away_norm > 1e-6, away / jnp.maximum(away_norm, 1e-6), 0.0)
    v_close_obs = jnp.maximum(-(vel * away).sum(axis=-1), 0.0)
    g_obs = d_obs - brake_distance(v_close_obs, cfg.a_brake)
    return jnp.minimum(g_agent, g_obs)


def safety_margins(agent_states: jnp.ndarray, obstacles, cfg: EgoObsConfig) -> jnp.ndarray:
    """``g(s)`` per agent, clipped at the sensing radius and normalized by it.

    Clipping at ``margin_cap == comm_radius`` keeps ``g`` a function of what the
    ego can see: beyond the sensing radius the margin is simply "safe", which is
    all a decentralized agent could ever know.
    """
    g = raw_margins(agent_states, obstacles, cfg)
    return jnp.minimum(g, cfg.margin_cap) / cfg.margin_cap


# ------------------------------------------------------------------ observation
def pairwise_cpa_margins(rel_pos: jnp.ndarray, rel_vel: jnp.ndarray,
                         car_radius: float, horizon: float = 1.0) -> jnp.ndarray:
    """Constant-velocity closest-approach margin for every ordered pair.

    ``rel_pos[i,j]`` and ``rel_vel[i,j]`` are neighbour ``j`` relative to ego
    ``i``.  The score is the smallest predicted centre distance over
    ``[0, horizon]`` minus the two-agent collision radius.  Lower is more
    critical.  It is used only to *rank* already observable neighbours; the
    policy still receives the exact same 5-D neighbour features it was trained
    on, so no checkpoint or network shape changes.
    """
    vv = jnp.sum(rel_vel * rel_vel, axis=-1)
    pv = jnp.sum(rel_pos * rel_vel, axis=-1)
    t_cpa = jnp.clip(-pv / (vv + 1e-8), 0.0, float(horizon))
    closest = rel_pos + t_cpa[:, :, None] * rel_vel
    return jnp.linalg.norm(closest, axis=-1) - 2.0 * float(car_radius)


def empty_neighbor_slots(cfg: EgoObsConfig) -> jnp.ndarray:
    """``(k_neighbors, 5)`` filler for neighbour slots that hold nothing.

    Both padding paths in :func:`ego_observations` -- a slot whose occupant is
    outside ``comm_radius``, and a slot no agent exists to fill at all -- read
    their filler from here, so "empty" looks the same however it arose.

    ``valid`` is 0 in every row, which is the only channel anything downstream
    consults.  The positions and velocities exist purely because the policy is
    an MLP: they still reach its first layer, so they have to be something the
    network can learn to ignore.

    ``constant`` writes ``(pad_far, pad_far)`` at rest into every row.
    ``receding_ego`` spreads the rows evenly around the ego at ``pad_far`` and
    has each recede radially at ``v_max`` -- out of range *and* opening, which
    is what an absent neighbour physically means.  Both are expressed in the
    ego's own frame in units of ``comm_radius``, so neither smuggles the arena
    size or the ego's absolute position into an otherwise relative observation.
    """
    k = cfg.k_neighbors
    if cfg.pad_mode == "constant":
        pos = jnp.full((k, 2), cfg.pad_far)
        vel = jnp.zeros((k, 2))
    elif cfg.pad_mode == "receding_ego":
        theta = 2.0 * jnp.pi * jnp.arange(k) / max(k, 1)
        unit = jnp.stack([jnp.cos(theta), jnp.sin(theta)], axis=-1)
        pos = cfg.pad_far * unit
        vel = unit                      # normalized by v_max, so 1.0 == v_max
    else:
        raise ValueError(f"unknown pad_mode {cfg.pad_mode!r}")
    return jnp.concatenate([pos, vel, jnp.zeros((k, 1))], axis=-1)


def ego_observations(agent_states: jnp.ndarray, obstacles, cfg: EgoObsConfig,
                     neighbor_selection: str = "nearest",
                     neighbor_risk_horizon: float = 1.0) -> jnp.ndarray:
    """(n_agents, obs_dim) ego-centric observations; see :class:`EgoObsConfig`."""
    n = agent_states.shape[0]
    pos, vel = agent_states[:, :2], agent_states[:, 2:]
    empty = empty_neighbor_slots(cfg)                  # (k_neighbors, 5)

    # --- neighbours: select k, then mask to the sensing radius
    rel_pos = pos[None, :, :] - pos[:, None, :]        # [i, j] = p_j - p_i
    rel_vel = vel[None, :, :] - vel[:, None, :]
    dist = jnp.linalg.norm(rel_pos, axis=-1) + jnp.eye(n) * BIG

    k = min(cfg.k_neighbors, n - 1)
    if k > 0:
        if neighbor_selection == "nearest":
            rank_value = dist
        elif neighbor_selection == "pairwise_cpa":
            rank_value = pairwise_cpa_margins(
                rel_pos, rel_vel, cfg.car_radius, neighbor_risk_horizon)
            # Deployment experiment requested by design: rank only neighbours
            # currently inside the original observation/communication radius.
            rank_value = jnp.where(dist < cfg.r_sense, rank_value, BIG)
            rank_value = rank_value + jnp.eye(n) * BIG
        else:
            raise ValueError(f"unknown neighbor_selection {neighbor_selection!r}")
        _, idx = jax.lax.top_k(-rank_value, k)           # lowest score first
        nb_dist = jnp.take_along_axis(dist, idx, axis=1)
        nb_pos = jnp.take_along_axis(rel_pos, idx[:, :, None], axis=1)
        nb_vel = jnp.take_along_axis(rel_vel, idx[:, :, None], axis=1)
        nb_pos = nb_pos / cfg.r_sense
        nb_vel = nb_vel / cfg.v_max
        if cfg.observe_all_neighbors:
            # every occupied slot is reported; only the magnitude saturates, so
            # a distant-but-closing neighbour still carries its direction and
            # relative velocity
            scale = jnp.minimum(
                1.0, cfg.neighbor_clip / (nb_dist / cfg.r_sense + 1e-6))
            nb_pos = nb_pos * scale[:, :, None]
            nb_valid = jnp.ones_like(nb_dist)[:, :, None]
        else:
            nb_valid = (nb_dist < cfg.r_sense).astype(jnp.float32)[:, :, None]
            nb_pos = jnp.where(nb_valid > 0, nb_pos, empty[None, :k, 0:2])
            nb_vel = jnp.where(nb_valid > 0, nb_vel, empty[None, :k, 2:4])
        neighbors = jnp.concatenate([nb_pos, nb_vel, nb_valid], axis=-1)
    else:
        neighbors = jnp.zeros((n, 0, 5))
    if k < cfg.k_neighbors:  # tiny teams: pad the remaining slots as "empty"
        pad = jnp.broadcast_to(empty[None, k:, :], (n, cfg.k_neighbors - k, 5))
        neighbors = jnp.concatenate([neighbors, pad], axis=1)

    # --- obstacles: the k nearest LiDAR returns (get_lidar sorts by range)
    lidar_fn = ft.partial(
        get_lidar,
        obstacles=obstacles,
        num_beams=cfg.n_rays,
        sense_range=cfg.r_sense,
        max_returns=cfg.k_lidar,
    )
    hits = jax.vmap(lidar_fn)(pos)                     # (n, k_lidar, 2)
    hit_rel = hits - pos[:, None, :]
    hit_dist = jnp.linalg.norm(hit_rel, axis=-1)
    hit_valid = (hit_dist < cfg.r_sense).astype(jnp.float32)[:, :, None]
    hit_rel = hit_rel / cfg.r_sense
    hit_rel = jnp.where(hit_valid > 0, hit_rel, cfg.pad_far)
    lidar = jnp.concatenate([hit_rel, hit_valid], axis=-1)

    obs = jnp.concatenate(
        [vel / cfg.v_max, neighbors.reshape(n, -1), lidar.reshape(n, -1)], axis=-1)
    assert obs.shape == (n, cfg.dim)
    return obs


def margin_from_obs(obs: np.ndarray, cfg: EgoObsConfig) -> np.ndarray:
    """The margin ``g`` an agent can infer from its own observation (numpy).

    Same quantity as :func:`safety_margins`, but computed from sensed
    quantities only (LiDAR returns instead of the exact obstacle distance), so
    it can be evaluated on a *predicted* observation at deployment.
    """
    obs = np.atleast_2d(np.asarray(obs, dtype=np.float32))
    nb = obs[:, cfg.slice_neighbors].reshape(len(obs), cfg.k_neighbors, 5)
    nb_rel = nb[:, :, 0:2] * cfg.r_sense
    nb_d = np.linalg.norm(nb_rel, axis=-1)

    li = obs[:, cfg.slice_lidar].reshape(len(obs), cfg.k_lidar, 3)
    li_rel = li[:, :, 0:2] * cfg.r_sense
    li_d = np.linalg.norm(li_rel, axis=-1)

    if not cfg.brake_margin:
        nb_g = np.where(nb[:, :, 4] > 0, nb_d, BIG).min(axis=1) - 2.0 * cfg.car_radius
        li_g = np.where(li[:, :, 2] > 0, li_d, BIG).min(axis=1) - cfg.car_radius
        g = np.minimum(nb_g, li_g)
        return np.minimum(g, cfg.margin_cap) / cfg.margin_cap

    # same braking charge as :func:`raw_margins`, from sensed quantities only
    nb_los = nb_rel / np.maximum(nb_d, 1e-6)[..., None]
    nb_vclose = np.maximum(-(nb[:, :, 2:4] * cfg.v_max * nb_los).sum(-1), 0.0)
    nb_g = nb_d - 2.0 * cfg.car_radius - brake_distance(nb_vclose, cfg.a_brake)
    nb_g = np.where(nb[:, :, 4] > 0, nb_g, BIG).min(axis=1)

    # LiDAR returns are static world points, so the closing speed is the ego's
    # own velocity projected onto the bearing of the hit
    v_ego = obs[:, cfg.slice_ego_vel] * cfg.v_max
    li_los = li_rel / np.maximum(li_d, 1e-6)[..., None]
    li_vclose = np.maximum((v_ego[:, None, :] * li_los).sum(-1), 0.0)
    li_g = li_d - cfg.car_radius - brake_distance(li_vclose, cfg.a_brake)
    li_g = np.where(li[:, :, 2] > 0, li_g, BIG).min(axis=1)

    g = np.minimum(nb_g, li_g)
    return np.minimum(g, cfg.margin_cap) / cfg.margin_cap


# ------------------------------------------------- one-step observation predictor
def predict_next_obs(obs: np.ndarray, action: np.ndarray, cfg: EgoObsConfig) -> np.ndarray:
    """Advance a batch of observations one step under ``action`` (numpy).

    Exact for the ego (double-integrator Euler, matching
    ``DoubleIntegrator.agent_step_euler``), constant-velocity for neighbours,
    static for LiDAR returns.  Uses nothing but the observation itself, so the
    filter it powers stays decentralized.
    """
    obs = np.asarray(obs, dtype=np.float32)
    single = obs.ndim == 1
    if single:
        obs = obs[None]
    action = np.asarray(action, dtype=np.float32).reshape(obs.shape[0], -1)

    dt, p_s, v_s = cfg.dt, cfg.r_sense, cfg.v_max
    out = obs.copy()

    vel = obs[:, cfg.slice_ego_vel] * v_s
    accel = action / cfg.mass
    vel_new = np.clip(vel + accel * dt, -v_s, v_s)
    d_pos = vel * dt                       # Euler: position uses the OLD velocity
    d_vel = vel_new - vel
    out[:, cfg.slice_ego_vel] = vel_new / v_s

    nb = obs[:, cfg.slice_neighbors].reshape(obs.shape[0], cfg.k_neighbors, 5)
    nb = nb.copy()
    valid = nb[:, :, 4:5]
    # rel_pos' = rel_pos + rel_vel * dt ; rel_vel' = rel_vel - (v_ego' - v_ego)
    # Empty slots are gated out and stay exactly as `empty_neighbor_slots` wrote
    # them -- deliberately, including under `pad_mode="receding_ego"`, where the
    # phantom carries a velocity.  Letting them drift would make the filler a
    # function of how long the slot has been empty for no gain: `valid` is 0, so
    # neither the margin nor anything else downstream reads these numbers.
    nb[:, :, 0:2] += valid * (nb[:, :, 2:4] * v_s * dt) / p_s
    nb[:, :, 2:4] -= valid * (d_vel[:, None, :] / v_s)
    out[:, cfg.slice_neighbors] = nb.reshape(obs.shape[0], -1)

    li = obs[:, cfg.slice_lidar].reshape(obs.shape[0], cfg.k_lidar, 3).copy()
    li[:, :, 0:2] -= li[:, :, 2:3] * (d_pos[:, None, :] / p_s)
    out[:, cfg.slice_lidar] = li.reshape(obs.shape[0], -1)

    return out[0] if single else out


def rollout_margins(obs: np.ndarray, action: np.ndarray, cfg: EgoObsConfig,
                    horizon: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Advance ``obs`` ``horizon`` steps under a held ``action``; return
    ``(min_h g(s_h), s_horizon)``.

    The action is *held*, not recomputed: the ego cannot evaluate the nominal
    controller at a future state without the goal, which is not in the
    observation.  "If the nominal keeps doing what it is doing now" is the
    question the gate is asking anyway.

    ``horizon=1`` reproduces the single-step predictor exactly, so it is the
    identity for every model trained and evaluated before this existed.

    Pairs with :class:`~ma_safety_filter.filters.SafetyPPOValueFilter`: the
    filter scores ``min( min_h g(s_h), V(s_H) )``, which is the ``H``-step
    expansion of the same avoid operator the critic was trained under -- ``V``
    already covers the tail from ``s_H`` on, so it is only needed at the end.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    obs = np.atleast_2d(np.asarray(obs, dtype=np.float32))
    g_min = None
    for _ in range(int(horizon)):
        obs = predict_next_obs(obs, action, cfg)
        g = margin_from_obs(obs, cfg)
        g_min = g if g_min is None else np.minimum(g_min, g)
    return g_min, obs


# ------------------------------------------------------------- nominal controller
def u_ref_from_state(agent_states: jnp.ndarray, goal_states: jnp.ndarray,
                     K: jnp.ndarray, comm_radius: float,
                     u_lim: float = 1.0) -> jnp.ndarray:
    """The GCBF+ nominal controller, written on raw states.

    Byte-for-byte the same law as ``DoubleIntegrator.u_ref`` (LQR to the goal
    with the error clipped to the sensing radius); it just skips building a
    graph, which matters when it runs inside a vmapped training rollout.
    """
    error = goal_states - agent_states
    norm = jnp.linalg.norm(error, axis=-1, keepdims=True)
    error_max = jnp.abs(error / norm * comm_radius)
    error = jnp.clip(error, -error_max, error_max)
    return jnp.clip(error @ K.T, -u_lim, u_lim)
