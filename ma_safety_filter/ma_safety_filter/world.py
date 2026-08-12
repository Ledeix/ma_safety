"""A batch of DoubleIntegrator worlds, stepped in JAX, sampled per agent.

``MultiWorld`` runs ``n_worlds`` independent gcbfplus ``DoubleIntegrator``
worlds under one ``jax.vmap``.  It reuses the environment's own dynamics
(``agent_step_euler``), obstacles, LiDAR and nominal controller -- nothing about
the physics is re-implemented here -- and adds the three things a decentralized
safety learner needs and the graph-level env does not provide:

* **per-agent observations and margins** (see :mod:`.observations`);
* **per-agent respawn**, so one agent's collision ends *its* episode without
  disturbing the other seven (episodes are per agent, not per world);
* **mixed traffic**: only the first ``n_ego`` agents of a world are learners;
  the rest are driven by the shared GCBF+ nominal controller, which is what
  produces the goal-directed conflicts a filter has to resolve at deployment.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from gcbfplus.env import make_env
from gcbfplus.env.obstacle import Rectangle
from gcbfplus.env.utils import get_node_goal_rng, inside_obstacles

from . import observations as O
from .scenario import Scenario

#: number of rejection-sampling candidates drawn when respawning an agent
N_RESPAWN_CANDIDATES = 64

#: fraction of the arena that obstacles + agents may occupy before gcbfplus'
#: reset sampler stops being able to place everything.  Calibrated empirically
#: on DoubleIntegrator (8 agents: area 1.0 x 8 obstacles hangs, 1.2 x 8 does not)
#: and deliberately loose -- it exists to turn a hang into a message, not to
#: police scenario design.
MAX_OCCUPANCY = 0.7


def make_env_isolated(**kwargs):
    """``gcbfplus.env.make_env`` whose params cannot leak into other envs.

    ``make_env`` writes ``n_obs`` / ``n_rays`` straight into the environment
    *class*'s ``PARAMS`` dict and hands that same dict to the instance, so every
    env ever built shares one mutable dict -- building an eval env with a
    different obstacle count silently reconfigures the training env.  Copying the
    dict after construction breaks the aliasing.
    """
    env = make_env(**kwargs)
    env._params = dict(env._params)
    return env


def check_density(area_size: float, n_agents: int, n_obs: int, params: dict) -> None:
    """Refuse worlds that gcbfplus' reset sampler cannot fill.

    ``get_node_goal_rng`` rejection-samples agent and goal positions and
    *restarts from scratch* whenever a placement fails, inside a
    ``jax.lax.while_loop`` with no outer bound -- so an over-crowded arena does
    not raise, it hangs forever.  Catch it here with a readable message instead.
    """
    clearance = 4 * params["car_radius"]
    obs_len = float(np.mean(params["obs_len_range"]))
    occupied = n_obs * obs_len ** 2 + n_agents * np.pi * (clearance / 2) ** 2
    ratio = occupied / (area_size ** 2)
    if ratio > MAX_OCCUPANCY:
        raise ValueError(
            f"area_size={area_size} is too small for {n_agents} agents and "
            f"{n_obs} obstacles (estimated occupancy {ratio:.0%} > "
            f"{MAX_OCCUPANCY:.0%}). gcbfplus' reset sampler would loop forever. "
            f"Increase area_size (>= {np.sqrt(occupied / MAX_OCCUPANCY):.2f}) "
            f"or reduce the number of obstacles / agents.")


class WorldState(NamedTuple):
    agent: jnp.ndarray   # (n_agents, 4)
    goal: jnp.ndarray    # (n_agents, 4)
    obstacle: Rectangle  # batched over n_obs


class MultiWorld:
    """Vectorized DoubleIntegrator worlds with per-agent episodes."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.cfg = scenario.obs_cfg
        self.env = make_env_isolated(
            env_id=scenario.env_id,
            num_agents=scenario.num_agents,
            area_size=scenario.area_size,
            max_step=scenario.max_step,
            num_obs=scenario.n_obs,
            n_rays=scenario.obs_cfg.n_rays,
        )
        check_density(scenario.area_size, scenario.num_agents, scenario.n_obs,
                      self.env.params)
        self.n_agents = scenario.num_agents
        self.n_ego = scenario.n_ego
        self.residual = bool(scenario.residual_action)
        self.residual_gain = float(scenario.residual_gain)
        self.action_dim = self.env.action_dim

        self.reset = jax.jit(jax.vmap(self._reset_one))
        self.step = jax.jit(jax.vmap(self._step_one))
        self.step_full = jax.jit(jax.vmap(self._step_one_full))
        self.respawn = jax.jit(jax.vmap(self._respawn_one))
        self.observe = jax.jit(jax.vmap(self._observe_one))

    # ------------------------------------------------------------------ pieces
    def _observe_one(self, state: WorldState):
        obs = O.ego_observations(state.agent, state.obstacle, self.cfg)
        g = O.safety_margins(state.agent, state.obstacle, self.cfg)
        finish = self._finish_one(state)
        return obs, g, finish

    def _finish_one(self, state: WorldState) -> jnp.ndarray:
        d = jnp.linalg.norm(state.agent[:, :2] - state.goal[:, :2], axis=-1)
        return d < self.cfg.car_radius * 2

    def u_nominal(self, state: WorldState) -> jnp.ndarray:
        """GCBF+ nominal controller for every agent of one world."""
        return O.u_ref_from_state(
            state.agent, state.goal, self.env._K, self.cfg.comm_radius)

    def _reset_one(self, key) -> WorldState:
        """Same construction as ``DoubleIntegrator.reset``, minus the graph."""
        env, area = self.env, self.env.area_size
        n_obs = env.params["n_obs"]
        obs_key, key = jr.split(key, 2)
        obs_pos = jr.uniform(obs_key, (n_obs, 2), minval=0, maxval=area)
        len_key, key = jr.split(key, 2)
        obs_len = jr.uniform(len_key, (n_obs, 2),
                             minval=env.params["obs_len_range"][0],
                             maxval=env.params["obs_len_range"][1])
        theta_key, key = jr.split(key, 2)
        obs_theta = jr.uniform(theta_key, (n_obs,), minval=0, maxval=2 * np.pi)
        obstacles = jax.vmap(Rectangle.create)(
            obs_pos, obs_len[:, 0], obs_len[:, 1], obs_theta)

        states, goals = get_node_goal_rng(
            key, area, 2, obstacles, self.n_agents,
            4 * env.params["car_radius"], env.max_travel)
        states = jnp.concatenate([states, jnp.zeros((self.n_agents, 2))], axis=1)
        goals = jnp.concatenate([goals, jnp.zeros((self.n_agents, 2))], axis=1)
        return WorldState(states, goals, obstacles)

    def _step_one(self, state: WorldState, ego_action: jnp.ndarray):
        """Apply ego actions to the first ``n_ego`` agents, nominal to the rest.

        With ``residual_action`` the ego command is ``u_ref + a`` rather than
        ``a``: the learner starts from the nominal and learns what to add, the
        same structure GCBF+ gives its actor.
        """
        u_nom = self.u_nominal(state)
        u = (u_nom.at[: self.n_ego].add(self.residual_gain * ego_action)
             if self.residual else u_nom.at[: self.n_ego].set(ego_action))
        u = self.env.clip_action(u)
        agent = self.env.agent_step_euler(state.agent, u)
        new_state = WorldState(agent, state.goal, state.obstacle)
        obs, g, finish = self._observe_one(new_state)
        return new_state, obs, g, finish, u

    def _step_one_full(self, state: WorldState, action: jnp.ndarray):
        """Step with an action given for *every* agent (self-play background)."""
        u = (self.residual_gain * action + self.u_nominal(state)
             if self.residual else action)
        u = self.env.clip_action(u)
        agent = self.env.agent_step_euler(state.agent, u)
        new_state = WorldState(agent, state.goal, state.obstacle)
        obs, g, finish = self._observe_one(new_state)
        return new_state, obs, g, finish, u

    # ------------------------------------------------------------- respawning
    def _free_position(self, key, pos_all: jnp.ndarray, self_idx, obstacles):
        area = self.env.area_size
        clearance = 4 * self.cfg.car_radius
        cand = jr.uniform(key, (N_RESPAWN_CANDIDATES, 2), minval=0, maxval=area)
        d = jnp.linalg.norm(cand[:, None, :] - pos_all[None, :, :], axis=-1)
        d = d.at[:, self_idx].set(O.BIG)
        ok_agents = d.min(axis=1) > clearance
        ok_obs = jnp.logical_not(inside_obstacles(cand, obstacles, r=clearance))
        valid = jnp.logical_and(ok_agents, ok_obs)
        return cand[jnp.argmax(valid)]

    def _free_goal(self, key, pos: jnp.ndarray, obstacles):
        """A goal that is obstacle-free and far enough away to create traffic."""
        area = self.env.area_size
        clearance = 4 * self.cfg.car_radius
        cand = jr.uniform(key, (N_RESPAWN_CANDIDATES, 2), minval=0, maxval=area)
        ok_obs = jnp.logical_not(inside_obstacles(cand, obstacles, r=clearance))
        far = jnp.linalg.norm(cand - pos[None, :], axis=-1) > area / 4
        valid = jnp.logical_and(ok_obs, far)
        # fall back to "obstacle-free" if nothing was far enough
        idx = jnp.where(valid.any(), jnp.argmax(valid), jnp.argmax(ok_obs))
        return cand[idx]

    def _respawn_one(self, state: WorldState, key, reset_mask: jnp.ndarray,
                     goal_mask: jnp.ndarray):
        """``reset_mask``: teleport + new goal.  ``goal_mask``: new goal only."""
        n = self.n_agents
        pos_keys = jr.split(jr.fold_in(key, 0), n)
        goal_keys = jr.split(jr.fold_in(key, 1), n)
        idx = jnp.arange(n)

        new_pos = jax.vmap(
            lambda k, i: self._free_position(k, state.agent[:, :2], i, state.obstacle)
        )(pos_keys, idx)
        pos = jnp.where(reset_mask[:, None], new_pos, state.agent[:, :2])
        vel = jnp.where(reset_mask[:, None], 0.0, state.agent[:, 2:])
        agent = jnp.concatenate([pos, vel], axis=-1)

        new_goal = jax.vmap(
            lambda k, p: self._free_goal(k, p, state.obstacle))(goal_keys, pos)
        new_goal = jnp.concatenate([new_goal, jnp.zeros((n, 2))], axis=-1)
        want_goal = jnp.logical_or(reset_mask, goal_mask)
        goal = jnp.where(want_goal[:, None], new_goal, state.goal)

        new_state = WorldState(agent, goal, state.obstacle)
        obs, g, finish = self._observe_one(new_state)
        return new_state, obs, g

    # ---------------------------------------------------------------- helpers
    def split_keys(self, key, n: int):
        return jr.split(key, n)


def to_numpy(x) -> np.ndarray:
    return np.asarray(jax.device_get(x))
