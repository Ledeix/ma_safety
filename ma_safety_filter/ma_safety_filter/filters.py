"""Deployment-time controllers: one nominal, several safety filters.

Every controller here is a callable ``graph -> action`` over a gcbfplus
``GraphsTuple``, so the evaluation loop treats them interchangeably.  They all
share the **same nominal controller** -- gcbfplus' ``env.u_ref`` (the LQR
goal-seeker used by GCBF+) -- and differ only in how they modify it:

======================  ==========================================================
``nominal``             no filter at all (the control for "does filtering help?")
``gcbf+``               the trained GCBF+ policy, ``u = 2*pi_theta(graph) + u_ref``
``gcbf+_qp``            CBF-QP with the *learned* GCBF: ``min ||u - u_ref||`` s.t.
                        ``Lf h + Lg h u + alpha h >= 0``
``dec_share_cbf``       gcbfplus' hand-designed decentralized pairwise CBF-QP
``centralized_cbf``     gcbfplus' hand-designed joint CBF-QP
``safety_ppo``          this work: least-restrictive switch on the SafetyPPO1P
                        value function, evaluated on a predicted next observation
======================  ==========================================================

``SafetyPPOValueFilter`` is the only decentralized *learned* filter here that
never sees the graph: it builds each ego's fixed-size observation, asks the
critic what happens if the nominal action is taken, and hands control to the
safety actor only when that answer is bad.  Its observation size is independent
of the team size, which is what lets a policy trained on 8 agents run on 64.
"""
from __future__ import annotations

import functools as ft

import jax
import jax.numpy as jnp
import numpy as np
import torch as th

from . import observations as O
from .scenario import EgoObsConfig


class Controller:
    """A named ``graph -> (n_agents, action_dim)`` policy with hit counters."""

    name = "controller"

    def __init__(self):
        self.n_calls = 0
        self.n_interventions = 0.0

    def reset(self, n_agents: int) -> None:
        pass

    def __call__(self, graph):
        raise NotImplementedError

    @property
    def intervention_rate(self) -> float:
        """Fraction of (agent, step) pairs where the filter overrode the nominal."""
        return self.n_interventions / max(self.n_calls, 1)

    def reset_stats(self) -> None:
        self.n_calls = 0
        self.n_interventions = 0.0


class NominalController(Controller):
    """The shared GCBF+ nominal controller, unfiltered."""

    name = "nominal"

    def __init__(self, env):
        super().__init__()
        self._fn = jax.jit(env.u_ref)

    def __call__(self, graph):
        self.n_calls += 1
        return self._fn(graph)


class GCBFPlusPolicy(Controller):
    """The trained GCBF+ actor (nominal + learned residual)."""

    name = "gcbf+"

    def __init__(self, algo):
        super().__init__()
        self._fn = jax.jit(algo.act)

    def __call__(self, graph):
        self.n_calls += 1
        return self._fn(graph)


class GCBFPlusQPFilter(Controller):
    """CBF-QP filter built on the *learned* GCBF: ``min ||u - u_ref||`` s.t. CBF.

    This is the apples-to-apples GCBF+ counterpart of the value filter: same
    nominal, same "only intervene when the certificate says so" structure, only
    the certificate (a graph CBF plus a QP) differs.
    """

    name = "gcbf+_qp"

    def __init__(self, algo, env, eps: float = 1e-3):
        super().__init__()
        self._qp = jax.jit(ft.partial(algo.get_qp_action, cbf_params=algo.cbf_train_state.params))
        self._u_ref = jax.jit(env.u_ref)
        self.eps = eps

    def __call__(self, graph):
        u_qp, _ = self._qp(graph)
        u_ref = self._u_ref(graph)
        self.n_calls += 1
        diff = np.asarray(jnp.linalg.norm(u_qp - u_ref, axis=-1))
        self.n_interventions += float((diff > self.eps).mean())
        return u_qp


class HandCBFQPFilter(Controller):
    """gcbfplus' hand-designed CBF-QP baselines (``dec_share_cbf`` /
    ``centralized_cbf``): same interface, no learning anywhere."""

    def __init__(self, algo, env, name: str, eps: float = 1e-3):
        super().__init__()
        self.name = name
        self._fn = jax.jit(algo.act)
        self._u_ref = jax.jit(env.u_ref)
        self.eps = eps

    def __call__(self, graph):
        u = self._fn(graph)
        u_ref = self._u_ref(graph)
        self.n_calls += 1
        diff = np.asarray(jnp.linalg.norm(u - u_ref, axis=-1))
        self.n_interventions += float((diff > self.eps).mean())
        return u


class SafetyPPOValueFilter(Controller):
    """Least-restrictive safety filter on a ``SafetyPPO1P`` value function.

    At every step and for every ego independently:

    1. build the ego observation (``k_neighbors`` nearest neighbours + LiDAR);
    2. predict the observation ``horizon`` steps ahead **under the nominal
       action**, held (:func:`~ma_safety_filter.observations.rollout_margins`);
    3. score it with ``min( min_h g(s_h), V(s_H) )`` -- the worst margin the
       nominal is about to incur over the horizon, and the critic's verdict on
       everything after that.  Under the library's avoid backup ``V(s)`` is the
       discounted worst future margin *from that state on*, so this is the
       ``H``-step expansion of the same operator; at ``horizon=1`` it is exactly
       ``min( g(s'), V(s') )``, the original rule;
    4. if that score drops below ``eps_engage``, hand the agent to the safety
       actor; hold it there (hysteresis) until the score recovers past
       ``eps_release``, which stops the chattering an un-latched filter shows at
       the boundary.

    :param mode: ``"lookahead"`` (above) or ``"value"`` (gate on ``V(s)`` at the
        current state -- cheaper, later, and included for the ablation).
    :param horizon: how many steps the lookahead rolls forward.  Longer buys
        warning *time* without touching the threshold, but the neighbour
        extrapolation is constant-velocity, so its error grows with the horizon:
        at ``dt=0.03`` a 0.5 m/s neighbour drifts 0.15 m over 10 steps, which is
        1.5x a ``margin_cap`` of 0.1.  Ignored in ``"value"`` mode.
    :param residual: the policy was trained as a residual on the nominal, so an
        engaged agent is commanded ``clip(u_ref + pi(s))`` rather than ``pi(s)``.
        Must match ``Scenario.residual_action`` -- getting it wrong silently
        deploys a different controller than the one that was trained.
    """

    name = "safety_ppo"

    def __init__(self, model, env, cfg: EgoObsConfig, n_agents: int,
                 eps_engage: float = 0.0, eps_release: float = 0.05,
                 mode: str = "lookahead", deterministic: bool = True,
                 residual: bool = False, residual_gain: float = 1.0,
                 neighbor_selection: str = "nearest",
                 neighbor_risk_horizon: float = 1.0, horizon: int = 1):
        super().__init__()
        self.model = model
        self.cfg = cfg
        self.mode = mode
        self.horizon = int(horizon)
        # must match how the training env applied the action (Scenario.residual_action)
        self.residual = bool(residual)
        self.residual_gain = float(residual_gain)
        self.neighbor_selection = neighbor_selection
        self.neighbor_risk_horizon = float(neighbor_risk_horizon)
        self.deterministic = deterministic
        self.eps_engage = float(eps_engage)
        # hysteresis only exists if the release band sits above the engage band;
        # the other way round the filter would re-engage the step it let go
        self.eps_release = max(float(eps_release), float(eps_engage))
        self.n_agents = n_agents
        self._u_ref = jax.jit(env.u_ref)
        self._obs_fn = jax.jit(ft.partial(
            _graph_observations, env=env, cfg=cfg, n_agents=n_agents,
            neighbor_selection=neighbor_selection,
            neighbor_risk_horizon=self.neighbor_risk_horizon))
        self.engaged = np.zeros(n_agents, dtype=bool)
        self.device = model.device
        # optional VecNormalize statistics saved next to the model
        self.obs_rms = None
        self.clip_obs = 10.0

    def reset(self, n_agents: int) -> None:
        self.n_agents = n_agents
        self.engaged = np.zeros(n_agents, dtype=bool)

    # --- torch helpers -------------------------------------------------------
    def _normalize(self, obs: np.ndarray) -> np.ndarray:
        if self.obs_rms is None:
            return obs
        obs = (obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8)
        return np.clip(obs, -self.clip_obs, self.clip_obs).astype(np.float32)

    def _values(self, obs: np.ndarray) -> np.ndarray:
        with th.no_grad():
            t = th.as_tensor(self._normalize(obs), dtype=th.float32, device=self.device)
            return self.model.policy.predict_values(t).cpu().numpy().reshape(-1)

    def _safe_actions(self, obs: np.ndarray) -> np.ndarray:
        actions, _ = self.model.predict(self._normalize(obs),
                                        deterministic=self.deterministic)
        return np.asarray(actions, dtype=np.float32)

    # --- the filter ----------------------------------------------------------
    def __call__(self, graph):
        obs = np.asarray(self._obs_fn(graph), dtype=np.float32)
        u_nom = np.asarray(self._u_ref(graph), dtype=np.float32)

        if self.mode == "value":
            score = self._values(obs)
        else:
            g_min, obs_last = O.rollout_margins(obs, u_nom, self.cfg, self.horizon)
            score = np.minimum(g_min, self._values(obs_last))

        if len(self.engaged) != len(obs):
            self.reset(len(obs))
        engage = np.where(self.engaged,
                          score < self.eps_release,     # stay engaged (hysteresis)
                          score < self.eps_engage)      # engage
        self.engaged = engage

        u = u_nom.copy()
        if engage.any():
            u_safe = self._safe_actions(obs[engage])
            # residual policies were trained as a correction *on top of* the
            # nominal, so the nominal has to stay in the command
            u[engage] = (np.clip(u_nom[engage] + self.residual_gain * u_safe, -1.0, 1.0)
                         if self.residual else u_safe)
        self.n_calls += 1
        self.n_interventions += float(engage.mean())
        return jnp.asarray(u)


def _graph_observations(graph, env, cfg: EgoObsConfig, n_agents: int,
                        neighbor_selection: str = "nearest",
                        neighbor_risk_horizon: float = 1.0):
    """Ego observations for every agent, read straight off a gcbfplus graph."""
    agent_states = graph.type_states(type_idx=0, n_type=n_agents)
    obstacles = graph.env_states.obstacle
    return O.ego_observations(
        agent_states, obstacles, cfg,
        neighbor_selection=neighbor_selection,
        neighbor_risk_horizon=neighbor_risk_horizon)
