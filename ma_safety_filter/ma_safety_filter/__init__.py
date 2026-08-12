"""SafetyPPO safety filters for multi-agent GCBF+ environments.

Train a decentralized HJ-safety value function with ``safety_sb3.SafetyPPO1P``
on a team of 8 gcbfplus agents, deploy it as a least-restrictive filter on teams
of any size, and compare it against GCBF+ under an identical nominal controller.

Importing this package deliberately does **not** import JAX: the entry points
pick the JAX backend from the command line (see :mod:`._platform`), and that
choice only takes effect if nothing has imported JAX yet.  Reach into the
submodules for the heavy objects::

    from ma_safety_filter.world import MultiWorld
    from ma_safety_filter.vec_env import MultiAgentSafetyVecEnv
"""
from ._platform import select_jax_platform
from .scenario import EgoObsConfig, Scenario, obs_cfg_from_env

__all__ = [
    "EgoObsConfig",
    "Scenario",
    "obs_cfg_from_env",
    "select_jax_platform",
]
