"""Training callbacks: env diagnostics and a periodic end-to-end filter eval."""
from __future__ import annotations

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class TrainStatsCallback(BaseCallback):
    """Log the training env's own episode diagnostics once per rollout."""

    def __init__(self, vec_env, verbose: int = 0):
        super().__init__(verbose)
        self.vec_env = vec_env

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        for k, v in self.vec_env.pop_stats().items():
            self.logger.record(f"env/{k}", v)


class FilterEvalCallback(BaseCallback):
    """Periodically deploy the current policy *as a filter* and log the result.

    This is the metric that actually matters -- training reward on the margin
    channel says little about how a least-restrictive filter behaves on a full
    team -- so it runs the real gcbfplus environment with the real nominal
    controller, at a team size that can differ from the training one.
    """

    def __init__(self, model_holder, env, cfg, n_agents: int, n_episodes: int = 3,
                 max_step: int = 128, eval_freq: int = 200_000, seed: int = 12345,
                 eps_engage: float = 0.0, eps_release: float = 0.05,
                 mode: str = "lookahead", residual: bool = False,
                 residual_gain: float = 1.0, verbose: int = 0):
        super().__init__(verbose)
        self.env = env
        self.cfg = cfg
        self.n_agents = n_agents
        self.n_episodes = n_episodes
        self.max_step = max_step
        self.eval_freq = eval_freq
        self.seed = seed
        self.eps_engage, self.eps_release, self.mode = eps_engage, eps_release, mode
        self.residual = bool(residual)
        self.residual_gain = float(residual_gain)
        self._next = eval_freq
        self._filter = None
        self._model_holder = model_holder

    def _on_step(self) -> bool:
        if self.eval_freq <= 0 or self.num_timesteps < self._next:
            return True
        self._next = self.num_timesteps + self.eval_freq
        from .evaluate import evaluate_controller
        from .filters import SafetyPPOValueFilter

        if self._filter is None:
            self._filter = SafetyPPOValueFilter(
                self._model_holder(), self.env, self.cfg, self.n_agents,
                eps_engage=self.eps_engage, eps_release=self.eps_release,
                mode=self.mode, residual=self.residual,
                residual_gain=self.residual_gain)
        res = evaluate_controller(self.env, self._filter, n_episodes=self.n_episodes,
                                  max_step=self.max_step, seed=self.seed)
        for k in ("safe_rate", "finish_rate", "success_rate", "intervention_rate"):
            self.logger.record(f"filter/{k}", float(res[k]))
        if self.verbose:
            print(f"[filter eval @ {self.num_timesteps}] " +
                  " ".join(f"{k}={res[k]:.3f}" for k in
                           ("safe_rate", "finish_rate", "success_rate",
                            "intervention_rate")))
        return True
