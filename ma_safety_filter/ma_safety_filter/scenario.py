"""Scenario description shared by training and deployment.

Everything the ego observation depends on lives in one frozen dataclass that is
serialized next to the trained model.  Deployment (``evaluate.py``) rebuilds the
observation with *exactly* the numbers training used -- a filter that is fed a
differently-scaled observation is silently a different filter.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
from dataclasses import dataclass


@dataclass(frozen=True)
class EgoObsConfig:
    """Ego-centric, fixed-size observation of a decentralized agent.

    The layout is::

        [ ego_vel (2) ]
        [ k_neighbors x ( rel_pos (2), rel_vel (2), valid (1) ) ]
        [ k_lidar    x ( rel_pos (2),               valid (1) ) ]

    Positions are divided by ``comm_radius`` and velocities by ``v_max``, so the
    whole vector is O(1).  Because the size does not depend on the number of
    agents in the world, a policy trained with ``n_agents = k_neighbors + 1``
    deploys unchanged to any larger team: each ego simply keeps its
    ``k_neighbors`` nearest neighbours.
    """

    k_neighbors: int = 7
    k_lidar: int = 8
    #: keep the k nearest neighbours *regardless of range* instead of masking
    #: out everything past ``comm_radius``.  Fixes the "most observations are
    #: pure padding" problem in a sparse arena, at the cost of giving the ego
    #: information a GCBF+ agent does not have (its graph edges are cut at
    #: ``comm_radius`` too), so the comparison is no longer strictly like-for-like.
    observe_all_neighbors: bool = False
    #: with ``observe_all_neighbors``, cap |rel_pos| / comm_radius at this value
    #: (direction preserved).  Beyond ~2 m a neighbour cannot affect a margin
    #: that is itself clipped at ``margin_cap``, and leaving it unbounded would
    #: put deployment (32 m arena) far outside the training range.
    neighbor_clip: float = 4.0
    n_rays: int = 32
    #: the environment's communication radius.  This is a *physical constant of
    #: the env*, not a perception knob: ``u_ref_from_state`` clips the nominal
    #: controller's goal error at it, so changing it changes the nominal law
    #: that every method shares.  Leave it equal to the env's own value.
    comm_radius: float = 0.5
    #: how far the ego can *sense* -- neighbour gating, the position scale, and
    #: the LiDAR range.  ``None`` means "same as ``comm_radius``", which is the
    #: original behaviour and what every run before #11 used.
    #:
    #: Setting it wider lets the filter act on conflicts before they enter the
    #: comm radius, but note the same caveat as ``observe_all_neighbors``: a
    #: GCBF+ agent's graph edges are still cut at ``comm_radius``, so a filter
    #: with a larger sensing radius is no longer strictly like-for-like.
    sense_radius: float | None = None
    car_radius: float = 0.05
    v_max: float = 0.5
    #: relative position (already normalized) written into empty slots
    pad_far: float = 2.0
    #: what an empty neighbour slot looks like.  ``valid`` is 0 either way, so
    #: nothing downstream *reads* these numbers (``margin_from_obs`` gates on
    #: ``valid``, ``predict_next_obs`` freezes the slot); they only matter
    #: because they still enter the policy's first linear layer.
    #:
    #: ``constant``      -- every empty slot is ``(pad_far, pad_far)`` at rest.
    #:                      Seven coincident phantoms on a fixed world-frame
    #:                      diagonal.  The original behaviour.
    #: ``receding_ego``  -- slot ``j`` sits at angle ``2*pi*j/k_neighbors``,
    #:                      ``pad_far`` away, receding radially at ``v_max``:
    #:                      a phantom that is both out of range and provably
    #:                      opening.  Ego-frame and scaled by ``comm_radius``,
    #:                      so it carries no arena size and no absolute position
    #:                      -- the observation stays area-agnostic and a policy
    #:                      trained at ``area_size 2`` still deploys at 32.
    pad_mode: str = "constant"
    #: g(s) is clipped to this many metres before being normalized by it.  The
    #: cap equals the sensing radius, so g is a function of what the ego can
    #: actually see -- the avoid problem stays fully observable.
    margin_cap: float = 0.5
    dt: float = 0.03
    mass: float = 0.1

    @property
    def r_sense(self) -> float:
        """Effective sensing radius: everything perceptual scales by this.

        Kept distinct from :attr:`comm_radius` so that widening perception
        cannot leak into the nominal controller (which clips its goal error at
        ``comm_radius`` and must stay identical across every method compared).
        """
        return self.comm_radius if self.sense_radius is None else self.sense_radius

    @property
    def dim(self) -> int:
        return 2 + 5 * self.k_neighbors + 3 * self.k_lidar

    # --- slices into the flat observation -----------------------------------
    @property
    def slice_ego_vel(self) -> slice:
        return slice(0, 2)

    @property
    def slice_neighbors(self) -> slice:
        return slice(2, 2 + 5 * self.k_neighbors)

    @property
    def slice_lidar(self) -> slice:
        return slice(2 + 5 * self.k_neighbors, self.dim)


@dataclass(frozen=True)
class Scenario:
    """Everything needed to rebuild the training world and the observation."""

    env_id: str = "DoubleIntegrator"
    #: agents per world during training (k_neighbors + 1 by construction)
    num_agents: int = 8
    #: how many of them are PPO learners; the rest are traffic driven by the
    #: shared GCBF+ nominal controller
    n_ego: int = 4
    n_worlds: int = 16
    area_size: float = 2.0
    n_obs: int = 8
    max_step: int = 128
    dt: float = 0.03
    #: interpret the policy's action as a *residual* on the shared nominal
    #: controller (``u = clip(u_ref + a)``) instead of replacing it.  This is the
    #: structure GCBF+ uses (``u = 2*pi_theta + u_ref``): the goal-seeking drive
    #: stays in the loop even while the filter is engaged, so an intervention
    #: costs progress instead of abandoning it.
    residual_action: bool = False
    #: gain on the residual: ``u = clip(u_ref + gain * a)``.  GCBF+ uses 2, which
    #: lets the correction outvote the nominal; at gain 1 the action is the same
    #: magnitude as the nominal and an engaged filter cannot fully override it.
    residual_gain: float = 1.0
    obs_cfg: EgoObsConfig = dataclasses.field(default_factory=EgoObsConfig)

    def to_json(self, path: str | pathlib.Path) -> None:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dataclasses.asdict(self), indent=2))

    @staticmethod
    def from_json(path: str | pathlib.Path) -> "Scenario":
        raw = json.loads(pathlib.Path(path).read_text())
        raw["obs_cfg"] = EgoObsConfig(**raw["obs_cfg"])
        return Scenario(**raw)


def obs_cfg_from_env(env, k_neighbors: int = 7, k_lidar: int = 8,
                     pad_far: float = 2.0,
                     margin_cap: float | None = None,
                     observe_all_neighbors: bool = False,
                     neighbor_clip: float = 4.0,
                     pad_mode: str = "constant",
                     sense_radius: float | None = None) -> EgoObsConfig:
    """Read the physical constants out of a gcbfplus environment."""
    params = env.params
    _, upper = env.state_lim()
    v_max = float(upper[2])
    comm_radius = float(params["comm_radius"])
    return EgoObsConfig(
        k_neighbors=int(k_neighbors),
        k_lidar=int(k_lidar),
        observe_all_neighbors=bool(observe_all_neighbors),
        neighbor_clip=float(neighbor_clip),
        n_rays=int(params["n_rays"]),
        comm_radius=comm_radius,
        sense_radius=None if sense_radius is None else float(sense_radius),
        car_radius=float(params["car_radius"]),
        v_max=v_max,
        pad_far=float(pad_far),
        pad_mode=str(pad_mode),
        # the cap tracks what the ego can *see*, so g stays fully observable
        margin_cap=float((comm_radius if sense_radius is None else sense_radius)
                         if margin_cap is None else margin_cap),
        dt=float(env.dt),
        mass=float(params.get("m", 0.1)),
    )
