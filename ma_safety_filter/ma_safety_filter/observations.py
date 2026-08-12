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
def rect_sdf(pos: jnp.ndarray, obstacles) -> jnp.ndarray:
    """Exact signed distance from a 2-D point to each (rotated) rectangle.

    Sign convention matches :meth:`gcbfplus.env.obstacle.Rectangle.inside`:
    ``inside(pos, r)`` is true iff ``rect_sdf(pos) < r``.
    """
    center = obstacles.center                       # (n_obs, 2)
    rel = pos[None, :] - center
    c, s = jnp.cos(obstacles.theta), jnp.sin(obstacles.theta)
    qx = jnp.abs(rel[:, 0] * c + rel[:, 1] * s) - obstacles.width / 2
    qy = jnp.abs(rel[:, 0] * s - rel[:, 1] * c) - obstacles.height / 2
    q = jnp.stack([qx, qy], axis=-1)
    outside = jnp.linalg.norm(jnp.maximum(q, 0.0), axis=-1)
    inside = jnp.minimum(jnp.maximum(qx, qy), 0.0)
    return outside + inside


def obstacle_distance(pos: jnp.ndarray, obstacles) -> jnp.ndarray:
    """Distance from each point in ``pos`` (n, 2) to the nearest obstacle."""
    if obstacles is None or obstacles.center.shape[0] == 0:
        return jnp.full((pos.shape[0],), BIG)
    return jax.vmap(lambda p: rect_sdf(p, obstacles).min())(pos)


# ----------------------------------------------------------------------- margin
def raw_margins(agent_states: jnp.ndarray, obstacles, cfg: EgoObsConfig) -> jnp.ndarray:
    """Un-normalized margin in metres, one per agent."""
    pos = agent_states[:, :2]
    n = pos.shape[0]
    dist = jnp.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    dist = dist + jnp.eye(n) * BIG
    g_agent = dist.min(axis=1) - 2.0 * cfg.car_radius
    g_obs = obstacle_distance(pos, obstacles) - cfg.car_radius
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
    nb_d = np.linalg.norm(nb[:, :, 0:2], axis=-1) * cfg.r_sense
    nb_d = np.where(nb[:, :, 4] > 0, nb_d, BIG).min(axis=1) - 2.0 * cfg.car_radius

    li = obs[:, cfg.slice_lidar].reshape(len(obs), cfg.k_lidar, 3)
    li_d = np.linalg.norm(li[:, :, 0:2], axis=-1) * cfg.r_sense
    li_d = np.where(li[:, :, 2] > 0, li_d, BIG).min(axis=1) - cfg.car_radius

    g = np.minimum(nb_d, li_d)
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
