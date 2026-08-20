"""SB3 ``VecEnv`` over a batch of multi-agent worlds -- one sub-env per ego agent.

``num_envs = n_worlds * n_ego``.  Each sub-env is *one agent's* view of its
world: its own ego observation, its own margin on the reward channel, its own
episode.  A collision ends that agent's episode and respawns it in a free spot;
the seven other agents in the world keep going.  This is what makes the learner
decentralized: it never sees a joint state and never emits a joint action.

Contract expected by ``SafetyPPO1P`` (see ``safety_sb3.backups``)::

    reward_t   = g(s_{t+1})     safety margin of the state the action led to
    done_t     = g(s_{t+1}) < 0  (terminated) or the agent hit max_step (truncated)

so the terminal backup target is the *negative* margin of the collision state --
which is what propagates "unsafe" backwards through the value function.
"""
from __future__ import annotations

from typing import Any, Sequence

import jax.random as jr
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from .scenario import Scenario
from .world import MultiWorld, to_numpy


class MultiAgentSafetyVecEnv(VecEnv):
    """One SB3 environment per ego agent, over ``n_worlds`` parallel worlds.

    :param scenario: world + observation description (also saved next to the model).
    :param seed: RNG seed for world resets and respawns.
    :param background_action_fn: optional ``obs -> actions`` for the non-learner
        agents.  ``None`` (default) drives them with the shared GCBF+ nominal
        controller, which is how the majority of agents behave under a
        least-restrictive filter at deployment.  Setting it to the learner's own
        filter turns training into self-play.
    """

    #: most recent finished episodes kept per diagnostic
    STATS_WINDOW = 4096

    def __init__(self, scenario: Scenario, seed: int = 0,
                 background_action_fn=None):
        self.scenario = scenario
        self.cfg = scenario.obs_cfg
        self.world = MultiWorld(scenario)
        self.n_worlds = scenario.n_worlds
        self.n_ego = scenario.n_ego
        self.n_agents = scenario.num_agents
        self.max_step = scenario.max_step
        self.background_action_fn = background_action_fn
        self.reach_avoid = bool(scenario.reach_avoid)
        self.reach_scale = float(scenario.reach_scale if scenario.reach_scale
                                 else scenario.area_size)

        obs_space = spaces.Box(-np.inf, np.inf, (self.cfg.dim,), dtype=np.float32)
        act_space = spaces.Box(-1.0, 1.0, (self.world.action_dim,), dtype=np.float32)
        self.render_mode = None
        super().__init__(self.n_worlds * self.n_ego, obs_space, act_space)

        self._key = jr.PRNGKey(seed)
        self._state = None
        self._obs = None            # (n_worlds, n_agents, obs_dim)
        self._actions = None
        self._ep_len = np.zeros((self.n_worlds, self.n_ego), dtype=np.int64)
        self._ep_ret = np.zeros((self.n_worlds, self.n_ego), dtype=np.float64)
        self._ep_min_g = np.full((self.n_worlds, self.n_ego), np.inf)
        # rolling diagnostics consumed by TrainStatsCallback
        self.stats: dict[str, list] = {"collision": [], "min_margin": [], "ep_len": []}

    # ------------------------------------------------------------------ utils
    def _next_keys(self, n: int):
        self._key, sub = jr.split(self._key)
        return jr.split(sub, n)

    def _target_margins(self, state) -> np.ndarray:
        """``l(s)`` for the ego agents, ``>= 0`` iff the ego is at its goal.

        ``l = clip((2r - ||p - p_goal||) / reach_scale, -1, 1)``.  The scale is
        the arena, not ``margin_cap`` -- see :attr:`Scenario.reach_scale` for
        what happens when the two share a normalizer.  The "at the goal" test is
        bit-identical to :meth:`MultiWorld._finish_one` (``dist < 2 *
        car_radius``), which is also what the deployment metric ``finish_rate``
        uses, so the learner certifies the goal the metric reports.
        """
        pos = to_numpy(state.agent[:, : self.n_ego, :2])
        goal = to_numpy(state.goal[:, : self.n_ego, :2])
        d = np.linalg.norm(pos - goal, axis=-1)
        l_raw = 2.0 * self.cfg.car_radius - d
        return np.clip(l_raw / self.reach_scale, -1.0, 1.0)

    def _ego_obs(self) -> np.ndarray:
        return np.asarray(self._obs[:, : self.n_ego].reshape(self.num_envs, -1),
                          dtype=np.float32)

    # ------------------------------------------------------------- VecEnv API
    def reset(self) -> np.ndarray:
        state = self.world.reset(self._next_keys(self.n_worlds))
        obs, g, _ = self.world.observe(state)
        self._state, self._obs = state, to_numpy(obs)
        self._ep_len[:] = 0
        self._ep_ret[:] = 0.0
        self._ep_min_g[:] = np.inf
        return self._ego_obs()

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions, dtype=np.float32)

    def step_wait(self):
        ego_actions = self._actions.reshape(self.n_worlds, self.n_ego, -1)

        if self.background_action_fn is None:
            state, obs, g, finish, _ = self.world.step(self._state, ego_actions)
        else:
            bg_obs = self._obs[:, self.n_ego:].reshape(-1, self.cfg.dim)
            bg_actions = np.asarray(
                self.background_action_fn(bg_obs), dtype=np.float32
            ).reshape(self.n_worlds, self.n_agents - self.n_ego, -1)
            actions = np.concatenate([ego_actions, bg_actions], axis=1)
            state, obs, g, finish, _ = self.world.step_full(self._state, actions)

        obs, g, finish = to_numpy(obs), to_numpy(g), to_numpy(finish)
        rewards = g[:, : self.n_ego].astype(np.float32)

        self._ep_len += 1
        self._ep_ret += rewards
        self._ep_min_g = np.minimum(self._ep_min_g, rewards)

        # target margin l(s) >= 0 iff at the goal, on g's scale and clipped the
        # same way, so min/max between the two are meaningful (reach-avoid only)
        l_x = self._target_margins(state) if self.reach_avoid else None

        collided = rewards < 0.0            # what the collision stat means
        terminated = collided
        if self.reach_avoid:
            # reaching the goal ends the episode as a success, rather than being
            # handed a fresh goal: that is the reach-avoid terminal condition
            terminated = np.logical_or(terminated, finish[:, : self.n_ego])
        truncated = np.logical_and(~terminated, self._ep_len >= self.max_step)
        dones = np.logical_or(terminated, truncated)

        # background agents are traffic: recycle them on collision, and give any
        # agent that reached its goal a new one so the world keeps flowing.
        bg_collided = g[:, self.n_ego:] < 0.0
        reset_mask = np.concatenate([dones, bg_collided], axis=1)
        goal_mask = np.logical_and(finish, ~reset_mask)

        infos: list[dict[str, Any]] = []
        terminal_obs = obs[:, : self.n_ego]
        for w in range(self.n_worlds):
            for e in range(self.n_ego):
                info: dict[str, Any] = {}
                if l_x is not None:
                    # every step, not just terminal ones: ReachAvoidRolloutBuffer
                    # reads info["l_x"] on each add()
                    info["l_x"] = float(l_x[w, e])
                if dones[w, e]:
                    info["terminal_observation"] = terminal_obs[w, e].astype(np.float32)
                    info["TimeLimit.truncated"] = bool(truncated[w, e])
                    info["episode"] = {
                        "r": float(self._ep_ret[w, e]),
                        "l": int(self._ep_len[w, e]),
                        "t": 0.0,
                    }
                    info["collision"] = bool(collided[w, e])
                    self._record("collision", float(collided[w, e]))
                    self._record("min_margin", float(self._ep_min_g[w, e]))
                    self._record("ep_len", int(self._ep_len[w, e]))
                infos.append(info)

        if reset_mask.any() or goal_mask.any():
            state, obs, g = self.world.respawn(
                state, self._next_keys(self.n_worlds), reset_mask, goal_mask)
            obs = to_numpy(obs)

        self._state, self._obs = state, obs
        self._ep_len[dones] = 0
        self._ep_ret[dones] = 0.0
        self._ep_min_g[dones] = np.inf

        return self._ego_obs(), rewards.reshape(-1), dones.reshape(-1), infos

    def close(self) -> None:  # nothing to release: the sim is pure JAX
        pass

    def _record(self, key: str, value: float) -> None:
        """Keep a bounded window, so an env used without the stats callback
        does not accumulate one float per finished episode forever."""
        buf = self.stats[key]
        buf.append(value)
        if len(buf) > self.STATS_WINDOW:
            del buf[: len(buf) - self.STATS_WINDOW]

    def pop_stats(self) -> dict[str, float]:
        """Mean of the diagnostics collected since the last call."""
        out = {}
        for k, v in self.stats.items():
            if v:
                out[k] = float(np.mean(v))
                self.stats[k] = []
        return out

    # --- the rest of the VecEnv interface: this env has no python sub-envs ---
    def get_attr(self, attr_name: str, indices=None) -> list[Any]:
        return [getattr(self, attr_name)] * self._n(indices)

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *args, indices=None, **kwargs) -> list[Any]:
        return [getattr(self, method_name)(*args, **kwargs)] * self._n(indices)

    def env_is_wrapped(self, wrapper_class, indices=None) -> list[bool]:
        return [False] * self._n(indices)

    def seed(self, seed=None) -> Sequence[None]:
        if seed is not None:
            self._key = jr.PRNGKey(seed)
        return [None] * self.num_envs

    def _n(self, indices) -> int:
        if indices is None:
            return self.num_envs
        if isinstance(indices, int):
            return 1
        return len(indices)
