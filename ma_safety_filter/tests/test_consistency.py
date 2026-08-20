"""The invariants that make the comparison meaningful, checked end to end.

Each test pins one place where this integration could silently diverge from
gcbfplus: the margin's zero level set, the nominal controller, the observation's
independence from team size, the one-step predictor the filter gates on, and the
SB3 contract the safety backup relies on.
"""
import dataclasses
import functools as ft
import json

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from gcbfplus.env import make_env

from ma_safety_filter import observations as O
from ma_safety_filter.scenario import EgoObsConfig, Scenario, obs_cfg_from_env
from ma_safety_filter.vec_env import MultiAgentSafetyVecEnv
from ma_safety_filter.world import MultiWorld


def _scenario(num_agents=8, n_ego=4, n_worlds=3, area=2.0, n_obs=8):
    probe = make_env("DoubleIntegrator", num_agents=num_agents, area_size=area,
                     max_step=64, num_obs=n_obs, n_rays=32)
    return Scenario(num_agents=num_agents, n_ego=n_ego, n_worlds=n_worlds,
                    area_size=area, n_obs=n_obs, max_step=64,
                    obs_cfg=obs_cfg_from_env(probe))


def _world_and_state(seed=0, **kw):
    sc = _scenario(**kw)
    w = MultiWorld(sc)
    st = w.reset(jr.split(jr.PRNGKey(seed), sc.n_worlds))
    return sc, w, st


def _single(tree, i=0):
    return jax.tree_util.tree_map(lambda x: x[i], tree)


# ---------------------------------------------------------------- the margin
def test_margin_zero_level_set_matches_gcbfplus_collision_mask():
    """g(s) < 0 must mean exactly what gcbfplus calls a collision.

    Holds for the default distance margin.  ``brake_margin`` deliberately breaks
    it (its failure set is "cannot stop in time", a strict superset) -- see
    :func:`test_brake_margin_is_a_superset_of_the_collision_set`.
    """
    sc, w, st = _world_and_state(seed=3)
    env = w.env
    rng = np.random.default_rng(0)
    for i in range(sc.n_worlds):
        state = _single(st, i)
        for trial in range(6):
            # push agents together so both signs are exercised
            agent = np.array(state.agent)
            if trial:
                agent[:, :2] = agent[0, :2] + rng.normal(
                    scale=0.04 * trial, size=(sc.num_agents, 2))
            agent = jnp.asarray(agent)
            g = O.safety_margins(agent, state.obstacle, sc.obs_cfg)
            graph = env.get_graph(env.EnvState(agent, state.goal, state.obstacle))
            collision = np.asarray(env.collision_mask(graph))
            np.testing.assert_array_equal(np.asarray(g) < 0.0, collision)


def _brake_cfg(cfg, **kw):
    return dataclasses.replace(cfg, brake_margin=True, **kw)


def test_brake_margin_reduces_to_the_distance_margin_at_rest():
    """With every agent stopped there is nothing to brake for, so the two
    margins must agree exactly -- the braking term is a pure velocity charge."""
    sc, w, st = _world_and_state(seed=5, area=1.5, n_obs=4)
    for i in range(sc.n_worlds):
        state = _single(st, i)
        agent = state.agent.at[:, 2:4].set(0.0)          # freeze every velocity
        g_dist = O.raw_margins(agent, state.obstacle, sc.obs_cfg)
        g_brake = O.raw_margins(agent, state.obstacle, _brake_cfg(sc.obs_cfg))
        np.testing.assert_allclose(np.asarray(g_brake), np.asarray(g_dist),
                                   atol=1e-6)


def test_brake_margin_is_a_superset_of_the_collision_set():
    """Moving agents: the braking margin is never looser than the distance one,
    so ``g_brake < 0`` covers every gcbfplus collision and then some."""
    sc, w, st = _world_and_state(seed=7, area=1.5, n_obs=4)
    env = w.env
    # give everyone a velocity, then compare on the moving state
    st, _, _, _, _ = w.step_full(st, jnp.ones((sc.n_worlds, sc.num_agents, 2)))
    for i in range(sc.n_worlds):
        state = _single(st, i)
        g_dist = np.asarray(O.raw_margins(state.agent, state.obstacle, sc.obs_cfg))
        g_brake = np.asarray(
            O.raw_margins(state.agent, state.obstacle, _brake_cfg(sc.obs_cfg)))
        assert np.all(g_brake <= g_dist + 1e-6)
        graph = env.get_graph(env.EnvState(state.agent, state.goal, state.obstacle))
        collision = np.asarray(env.collision_mask(graph))
        assert np.all((g_brake < 0.0) | ~collision)      # collisions still fail


def test_brake_margin_charges_exactly_the_braking_distance():
    """Two agents closing head-on: g must be d - 2r - v_close^2/(2a)."""
    cfg = _brake_cfg(EgoObsConfig(margin_cap=0.1))
    v = 0.3
    agent = jnp.asarray([[0.0, 0.0, v, 0.0],
                         [0.5, 0.0, -v, 0.0]], dtype=jnp.float32)
    g = np.asarray(O.raw_margins(agent, None, cfg))
    expected = 0.5 - 2 * cfg.car_radius - (2 * v) ** 2 / (2 * cfg.a_brake)
    np.testing.assert_allclose(g, [expected, expected], atol=1e-6)
    # opening at the same speed costs nothing
    away = agent.at[:, 2].set(jnp.asarray([-v, v]))
    np.testing.assert_allclose(np.asarray(O.raw_margins(away, None, cfg)),
                               [0.5 - 2 * cfg.car_radius] * 2, atol=1e-6)


def test_brake_margin_from_obs_agrees_with_the_world_margin():
    """Same invariant as the distance margin: sensed may be looser, never
    tighter -- now with the braking term on both sides."""
    sc, w, st = _world_and_state(seed=13, area=1.5, n_obs=4)
    cfg = _brake_cfg(sc.obs_cfg)
    st, _, _, _, _ = w.step_full(st, jnp.ones((sc.n_worlds, sc.num_agents, 2)))
    for i in range(sc.n_worlds):
        state = _single(st, i)
        obs = np.asarray(O.ego_observations(state.agent, state.obstacle, cfg))
        g_true = np.asarray(O.safety_margins(state.agent, state.obstacle, cfg))
        g_sensed = O.margin_from_obs(obs, cfg)
        assert np.all(g_sensed >= g_true - 1e-4)


def test_brake_margin_is_finite_for_an_agent_inside_an_obstacle():
    """The braking direction is an SDF gradient, and ``norm`` is not
    differentiable at the origin -- which is exactly "the agent is inside the
    rectangle".  A NaN there would ride the margin onto the reward channel."""
    sc, w, st = _world_and_state(seed=17, area=1.5, n_obs=4)
    cfg = _brake_cfg(sc.obs_cfg)
    state = _single(st, 0)
    inside = state.obstacle.center[0]                  # dead centre of a rectangle
    agent = state.agent.at[0, :2].set(inside).at[0, 2:4].set(jnp.asarray([0.4, 0.3]))
    g = np.asarray(O.raw_margins(agent, state.obstacle, cfg))
    assert np.all(np.isfinite(g))
    assert g[0] < 0.0                                  # and it is still a failure


def test_brake_margin_round_trips_through_scenario_json(tmp_path):
    sc = _scenario()
    sc = dataclasses.replace(sc, obs_cfg=_brake_cfg(sc.obs_cfg, brake_accel=7.5))
    sc.to_json(tmp_path / "scenario.json")
    back = Scenario.from_json(tmp_path / "scenario.json")
    assert back.obs_cfg.brake_margin is True
    assert back.obs_cfg.a_brake == 7.5
    # a scenario written before the flag existed still loads, with it off
    raw = json.loads((tmp_path / "scenario.json").read_text())
    raw["obs_cfg"].pop("brake_margin")
    raw["obs_cfg"].pop("brake_accel")
    (tmp_path / "old.json").write_text(json.dumps(raw))
    assert Scenario.from_json(tmp_path / "old.json").obs_cfg.brake_margin is False


def test_scenario_json_tolerates_fields_this_version_dropped(tmp_path):
    """A run written by a since-revised version must stay evaluable: its model is
    still loadable, so an unknown contract field is a warning, not a crash."""
    sc = _scenario()
    sc.to_json(tmp_path / "scenario.json")
    raw = json.loads((tmp_path / "scenario.json").read_text())
    raw["reach_clip"] = 1.0                     # a field that no longer exists
    raw["obs_cfg"]["gone_too"] = 7
    (tmp_path / "future.json").write_text(json.dumps(raw))
    with pytest.warns(RuntimeWarning, match="reach_clip"):
        back = Scenario.from_json(tmp_path / "future.json")
    assert back.num_agents == sc.num_agents


def test_margin_is_capped_and_normalized():
    sc, w, st = _world_and_state(seed=1)
    obs, g, _ = w.observe(st)
    g = np.asarray(g)
    assert g.max() <= 1.0 + 1e-6
    assert g.min() >= -1.0


# ------------------------------------------------------- the nominal controller
def test_u_nominal_matches_env_u_ref():
    """All methods must share *the same* nominal controller, bit for bit."""
    sc, w, st = _world_and_state(seed=5)
    env = w.env
    for i in range(sc.n_worlds):
        state = _single(st, i)
        graph = env.get_graph(env.EnvState(state.agent, state.goal, state.obstacle))
        np.testing.assert_allclose(np.asarray(env.u_ref(graph)),
                                   np.asarray(w.u_nominal(state)), atol=1e-6)


# ----------------------------------------------------------- the observation
def test_observation_size_is_independent_of_team_size():
    """8-agent training, 32-agent deployment: same vector, same policy."""
    dims = []
    for n in (8, 16, 32):
        sc = _scenario(num_agents=n, n_ego=min(4, n), n_worlds=1, area=4.0)
        w = MultiWorld(sc)
        st = w.reset(jr.split(jr.PRNGKey(n), 1))
        obs, _, _ = w.observe(st)
        assert obs.shape == (1, n, sc.obs_cfg.dim)
        dims.append(sc.obs_cfg.dim)
    assert len(set(dims)) == 1


def test_observation_keeps_the_k_nearest_neighbours():
    sc = _scenario(num_agents=16, n_ego=4, n_worlds=1, area=2.0)
    cfg = sc.obs_cfg
    w = MultiWorld(sc)
    st = w.reset(jr.split(jr.PRNGKey(7), 1))
    state = _single(st, 0)
    obs = np.asarray(O.ego_observations(state.agent, state.obstacle, cfg))
    pos = np.asarray(state.agent[:, :2])
    nb = obs[:, cfg.slice_neighbors].reshape(16, cfg.k_neighbors, 5)
    for i in range(16):
        d = np.linalg.norm(pos - pos[i], axis=-1)
        d[i] = np.inf
        expected = np.sort(d)[: cfg.k_neighbors]
        got = np.linalg.norm(nb[i, :, :2], axis=-1) * cfg.comm_radius
        n_valid = int(nb[i, :, 4].sum())
        # the valid slots are the nearest ones, in order, and inside the radius
        np.testing.assert_allclose(got[:n_valid], expected[:n_valid], atol=1e-5)
        assert np.all(expected[:n_valid] < cfg.comm_radius + 1e-6)
        if n_valid < cfg.k_neighbors:
            assert expected[n_valid] >= cfg.comm_radius - 1e-6


def test_pairwise_cpa_selection_prefers_a_closing_neighbour():
    """Deployment-only risk ordering may replace a nearer receding agent."""
    import dataclasses

    sc, w, st = _world_and_state(seed=17, num_agents=9, n_ego=4,
                                 n_worlds=1, area=2.0, n_obs=2)
    cfg = dataclasses.replace(sc.obs_cfg, k_neighbors=1)
    state = _single(st, 0)
    agent = np.asarray(state.agent).copy()
    # Ego at the origin. Agent 1 is nearer but receding; agent 2 is slightly
    # farther away and closing head-on. All other agents are out of range.
    agent[:, :2] = np.array([1.5, 1.5])
    agent[:, 2:] = 0.0
    agent[0, :2] = [0.0, 0.0]
    agent[1, :2], agent[1, 2:] = [0.20, 0.0], [0.50, 0.0]
    agent[2, :2], agent[2, 2:] = [0.25, 0.0], [-0.50, 0.0]

    nearest = np.asarray(O.ego_observations(
        jnp.asarray(agent), state.obstacle, cfg, neighbor_selection="nearest"))
    risky = np.asarray(O.ego_observations(
        jnp.asarray(agent), state.obstacle, cfg,
        neighbor_selection="pairwise_cpa", neighbor_risk_horizon=1.0))
    nb_near = nearest[0, cfg.slice_neighbors].reshape(1, 5)[0]
    nb_risk = risky[0, cfg.slice_neighbors].reshape(1, 5)[0]
    np.testing.assert_allclose(nb_near[:2] * cfg.comm_radius, [0.20, 0.0], atol=1e-6)
    np.testing.assert_allclose(nb_risk[:2] * cfg.comm_radius, [0.25, 0.0], atol=1e-6)
    assert nb_near[2] > 0.0 and nb_risk[2] < 0.0


def test_margin_from_obs_agrees_with_the_world_margin():
    """The filter infers g from the observation alone; it must match the truth.

    LiDAR only samples the obstacle boundary along 32 rays, so the sensed margin
    can be looser than the exact one -- it may never be *tighter* (that would
    mean the filter sees danger that is not there) beyond ray resolution.
    """
    sc, w, st = _world_and_state(seed=11, area=1.5, n_obs=4)
    cfg = sc.obs_cfg
    for i in range(sc.n_worlds):
        state = _single(st, i)
        obs = np.asarray(O.ego_observations(state.agent, state.obstacle, cfg))
        g_true = np.asarray(O.safety_margins(state.agent, state.obstacle, cfg))
        g_sensed = O.margin_from_obs(obs, cfg)
        assert np.all(g_sensed >= g_true - 1e-4)


# ------------------------------------------------------- the one-step predictor
def test_predict_next_obs_is_exact_for_the_ego_and_neighbours():
    """With every agent holding zero acceleration, the predictor must be exact
    on the ego and neighbour blocks (that is what the filter extrapolates)."""
    sc = _scenario(num_agents=8, n_ego=8, n_worlds=2, area=1.5, n_obs=4)
    cfg = sc.obs_cfg
    w = MultiWorld(sc)
    st = w.reset(jr.split(jr.PRNGKey(21), sc.n_worlds))
    # give the agents some velocity first, then coast
    st, obs, _, _, _ = w.step_full(st, jnp.ones((sc.n_worlds, sc.num_agents, 2)))
    for _ in range(3):
        st, obs, _, _, _ = w.step_full(st, jnp.zeros((sc.n_worlds, sc.num_agents, 2)))
    obs = np.asarray(obs).reshape(-1, cfg.dim)

    st2, obs_true, _, _, _ = w.step_full(
        st, jnp.zeros((sc.n_worlds, sc.num_agents, 2)))
    obs_true = np.asarray(obs_true).reshape(-1, cfg.dim)
    obs_pred = O.predict_next_obs(obs, np.zeros((len(obs), 2), np.float32), cfg)

    np.testing.assert_allclose(obs_pred[:, cfg.slice_ego_vel],
                               obs_true[:, cfg.slice_ego_vel], atol=1e-6)
    nb_p = obs_pred[:, cfg.slice_neighbors].reshape(-1, cfg.k_neighbors, 5)
    nb_t = obs_true[:, cfg.slice_neighbors].reshape(-1, cfg.k_neighbors, 5)
    same = (nb_p[:, :, 4] > 0) & (nb_t[:, :, 4] > 0)   # slots that stayed valid
    np.testing.assert_allclose(nb_p[:, :, :4][same], nb_t[:, :, :4][same], atol=2e-3)


def test_rollout_margins_horizon_1_is_the_original_single_step_rule():
    """Every model trained before the horizon existed is gated at H=1, so H=1
    must stay bit-identical to predict_next_obs + margin_from_obs."""
    sc, w, st = _world_and_state(seed=23, area=1.5, n_obs=4)
    cfg = sc.obs_cfg
    obs, _, _ = w.observe(st)
    obs = np.asarray(obs).reshape(-1, cfg.dim)
    act = np.zeros((len(obs), 2), np.float32)

    g_min, obs_last = O.rollout_margins(obs, act, cfg, horizon=1)
    obs_next = O.predict_next_obs(obs, act, cfg)
    np.testing.assert_array_equal(obs_last, obs_next)
    np.testing.assert_array_equal(g_min, O.margin_from_obs(obs_next, cfg))


def test_rollout_margins_sees_a_conflict_the_one_step_rule_misses():
    """Two agents closing head-on from outside the margin: at H=1 the margin is
    still saturated, and only a longer horizon reports the dip."""
    cfg = EgoObsConfig(margin_cap=0.1)
    # one neighbour 0.30 m ahead closing at 0.5 m/s (both doing 0.25 m/s).
    # Contact (0.1 m) is ~13 steps of dt=0.03 away and the margin, capped at
    # 0.1 m, is still saturated at g = 1 for the first ~7.
    obs = np.zeros((1, cfg.dim), np.float32)
    obs[0, cfg.slice_ego_vel] = [0.25 / cfg.v_max, 0.0]
    nb = np.asarray(O.empty_neighbor_slots(cfg), np.float32).copy()
    nb[0] = [0.30 / cfg.r_sense, 0.0, -0.5 / cfg.v_max, 0.0, 1.0]
    obs[0, cfg.slice_neighbors] = nb.reshape(-1)
    li = np.zeros((cfg.k_lidar, 3), np.float32)
    li[:, 0:2] = cfg.pad_far                      # no LiDAR return in range
    obs[0, cfg.slice_lidar] = li.reshape(-1)
    act = np.zeros((1, 2), np.float32)

    g1, _ = O.rollout_margins(obs, act, cfg, horizon=1)
    g10, _ = O.rollout_margins(obs, act, cfg, horizon=10)
    g20, _ = O.rollout_margins(obs, act, cfg, horizon=20)
    assert g1[0] == pytest.approx(1.0, abs=1e-6)      # nothing to see yet
    assert g10[0] < g1[0]                              # the dip shows up
    assert g20[0] < 0.0                                # and becomes a collision
    # the horizon minimum is monotone non-increasing in H, by construction
    assert g20[0] <= g10[0] <= g1[0]


def test_rollout_margins_rejects_a_zero_horizon():
    with pytest.raises(ValueError):
        O.rollout_margins(np.zeros((1, EgoObsConfig().dim), np.float32),
                          np.zeros((1, 2), np.float32), EgoObsConfig(), horizon=0)


def test_predict_next_obs_tracks_a_real_accelerating_step():
    """Same, but with a non-zero ego action: the ego velocity must be exact."""
    sc = _scenario(num_agents=8, n_ego=8, n_worlds=2, area=1.5, n_obs=4)
    cfg = sc.obs_cfg
    w = MultiWorld(sc)
    st = w.reset(jr.split(jr.PRNGKey(31), sc.n_worlds))
    obs, _, _ = w.observe(st)
    action = jnp.asarray(np.random.default_rng(0).uniform(
        -1, 1, (sc.n_worlds, sc.num_agents, 2)).astype(np.float32))
    st2, obs_true, _, _, _ = w.step_full(st, action)

    obs_pred = O.predict_next_obs(np.asarray(obs).reshape(-1, cfg.dim),
                                  np.asarray(action).reshape(-1, 2), cfg)
    np.testing.assert_allclose(obs_pred[:, cfg.slice_ego_vel],
                               np.asarray(obs_true).reshape(-1, cfg.dim)[:, cfg.slice_ego_vel],
                               atol=1e-6)


# ------------------------------------------------------------------- the VecEnv
def test_vec_env_follows_the_sb3_safety_contract():
    sc = _scenario(num_agents=8, n_ego=4, n_worlds=3, area=1.5, n_obs=2)
    venv = MultiAgentSafetyVecEnv(sc, seed=2)
    obs = venv.reset()
    assert obs.shape == (venv.num_envs, sc.obs_cfg.dim)

    seen_done = False
    for _ in range(200):
        act = np.random.uniform(-1, 1, (venv.num_envs, 2)).astype(np.float32)
        obs, rew, done, infos = venv.step(act)
        assert obs.shape == (venv.num_envs, sc.obs_cfg.dim)
        assert rew.shape == (venv.num_envs,) and done.shape == (venv.num_envs,)
        assert np.isfinite(obs).all() and np.isfinite(rew).all()
        for i in np.flatnonzero(done):
            seen_done = True
            info = infos[i]
            assert "terminal_observation" in info and "episode" in info
            # a *terminated* episode must end on a negative margin -- that is
            # the label the avoid backup propagates
            if not info["TimeLimit.truncated"]:
                assert rew[i] < 0.0
    assert seen_done, "no episode terminated in 200 steps; check the margin"


def _reach_scenario(**kw):
    sc = _scenario(**kw)
    return dataclasses.replace(sc, reach_avoid=True)


def test_reach_avoid_env_emits_l_x_every_step():
    """ReachAvoidRolloutBuffer reads info["l_x"] on every add(), not just on
    terminal steps -- a missing key silently becomes l = 0.0, which reads as
    "at the goal"."""
    sc = _reach_scenario(num_agents=8, n_ego=4, n_worlds=3, area=1.5, n_obs=2)
    venv = MultiAgentSafetyVecEnv(sc, seed=5)
    venv.reset()
    for _ in range(4):
        _, _, _, infos = venv.step(np.zeros((venv.num_envs, 2), np.float32))
        assert all("l_x" in i for i in infos)
        assert all(np.isfinite(i["l_x"]) for i in infos)
        # l is capped like g: at most 1 (at the goal), never below -reach_clip
        assert all(-1.0 - 1e-6 <= i["l_x"] <= 1.0 + 1e-6 for i in infos)


def test_reach_avoid_l_matches_the_finish_test():
    """``l >= 0`` must mean exactly what ``finish_rate`` means, or the learner is
    certifying a different goal than the metric reports."""
    sc = _reach_scenario(num_agents=8, n_ego=8, n_worlds=2, area=1.5, n_obs=2)
    venv = MultiAgentSafetyVecEnv(sc, seed=6)
    venv.reset()
    state = venv._state
    l_x = venv._target_margins(state)
    d = np.linalg.norm(np.asarray(state.agent[:, : sc.n_ego, :2])
                       - np.asarray(state.goal[:, : sc.n_ego, :2]), axis=-1)
    reached = np.asarray(venv.world._finish_one(_single(state, 0)))[: sc.n_ego]
    np.testing.assert_array_equal(l_x[0] >= 0.0, reached)
    # and the raw quantity is the capped, normalized 2r - dist
    r, scale = sc.obs_cfg.car_radius, sc.area_size
    expect = np.clip((2 * r - d) / scale, -1.0, 1.0)
    np.testing.assert_allclose(l_x, expect, atol=1e-6)


def test_reach_avoid_terminates_on_reaching_the_goal():
    """Reaching the goal is a terminal success under reach-avoid (and merely a
    new goal under avoid), and it must NOT be counted as a collision."""
    sc = _reach_scenario(num_agents=8, n_ego=4, n_worlds=2, area=1.5, n_obs=2)
    venv = MultiAgentSafetyVecEnv(sc, seed=7)
    venv.reset()
    # teleport every ego on top of its goal, leaving velocities alone
    st = venv._state
    venv._state = st._replace(
        agent=st.agent.at[:, : sc.n_ego, :2].set(st.goal[:, : sc.n_ego, :2]))
    _, rewards, dones, infos = venv.step(np.zeros((venv.num_envs, 2), np.float32))
    assert all(i["l_x"] >= 0.0 for i in infos)
    assert dones.all()                                  # reaching ends the episode
    # ...and the collision flag still means g < 0 only, so a success at the goal
    # is not booked as a crash (the teleport can leave an ego touching someone)
    for r, i in zip(rewards, infos):
        assert i["collision"] == bool(r < 0.0)


def test_vec_env_respawns_only_the_agent_that_failed():
    sc = _scenario(num_agents=8, n_ego=4, n_worlds=2, area=1.5, n_obs=2)
    venv = MultiAgentSafetyVecEnv(sc, seed=4)
    venv.reset()
    for _ in range(300):
        act = np.random.uniform(-1, 1, (venv.num_envs, 2)).astype(np.float32)
        before = np.asarray(venv._state.agent).copy()
        obs, rew, done, infos = venv.step(act)
        after = np.asarray(venv._state.agent)
        moved = np.linalg.norm(after[:, :, :2] - before[:, :, :2], axis=-1)
        d = done.reshape(sc.n_worlds, sc.n_ego)
        if d.any() and not d.all():
            # untouched learners drift by at most one step of motion
            untouched = moved[:, : sc.n_ego][~d]
            assert untouched.max() < sc.obs_cfg.v_max * sc.obs_cfg.dt * 2
            return
    pytest.skip("no partial done batch observed")


# ------------------------------------------------------------ residual actions
def test_residual_action_adds_the_nominal_in_the_training_env():
    """With ``residual_action`` the ego command must be ``clip(u_ref + a)``.

    If the env and the deployed filter disagree on this, the policy that gets
    deployed is not the one that was trained -- silently, and with no shape or
    type error to catch it.
    """
    import dataclasses

    base = _scenario(num_agents=8, n_ego=4, n_worlds=2, area=2.0, n_obs=4)
    plain = MultiWorld(base)
    resid = MultiWorld(dataclasses.replace(base, residual_action=True))

    st = plain.reset(jr.split(jr.PRNGKey(9), base.n_worlds))
    a = jnp.asarray(np.random.default_rng(0).uniform(
        -1, 1, (base.n_worlds, base.n_ego, 2)).astype(np.float32))

    _, _, _, _, u_plain = plain.step(st, a)
    _, _, _, _, u_resid = resid.step(st, a)
    u_nom = jax.vmap(plain.u_nominal)(st)

    ego = slice(0, base.n_ego)
    np.testing.assert_allclose(np.asarray(u_plain[:, ego]),
                               np.clip(np.asarray(a), -1, 1), atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(u_resid[:, ego]),
        np.clip(np.asarray(u_nom[:, ego]) + np.asarray(a), -1, 1), atol=1e-6)

    # the gain scales the correction, so an engaged filter can outvote the nominal
    gained = MultiWorld(dataclasses.replace(base, residual_action=True,
                                            residual_gain=2.0))
    _, _, _, _, u_gain = gained.step(st, a)
    np.testing.assert_allclose(
        np.asarray(u_gain[:, ego]),
        np.clip(np.asarray(u_nom[:, ego]) + 2.0 * np.asarray(a), -1, 1), atol=1e-6)
    # background traffic is nominal either way
    np.testing.assert_allclose(np.asarray(u_plain[:, base.n_ego:]),
                               np.asarray(u_resid[:, base.n_ego:]), atol=1e-6)


def test_residual_flag_round_trips_through_scenario_json(tmp_path):
    """The filter reads the flag off scenario.json; it has to survive the trip."""
    import dataclasses

    sc = dataclasses.replace(_scenario(), residual_action=True)
    sc.to_json(tmp_path / "scenario.json")
    assert Scenario.from_json(tmp_path / "scenario.json").residual_action is True


# ---------------------------------------------------- unlimited-range neighbours
def test_observe_all_neighbors_reports_out_of_range_agents():
    """With the flag, every occupied slot is valid and keeps its direction.

    Default behaviour must be unchanged (far slots masked out), and the
    magnitude must saturate at ``neighbor_clip`` so a 32 m arena at deployment
    does not push the observation far outside the training range.
    """
    import dataclasses

    sc = _scenario(num_agents=8, n_ego=4, n_worlds=1, area=4.0, n_obs=4)
    cfg_gated = sc.obs_cfg
    cfg_all = dataclasses.replace(cfg_gated, observe_all_neighbors=True)
    w = MultiWorld(sc)
    state = _single(w.reset(jr.split(jr.PRNGKey(5), 1)), 0)

    o_gated = np.asarray(O.ego_observations(state.agent, state.obstacle, cfg_gated))
    o_all = np.asarray(O.ego_observations(state.agent, state.obstacle, cfg_all))
    assert o_gated.shape == o_all.shape          # same policy, same input size

    k = cfg_all.k_neighbors
    nb_g = o_gated[:, cfg_gated.slice_neighbors].reshape(-1, k, 5)
    nb_a = o_all[:, cfg_all.slice_neighbors].reshape(-1, k, 5)
    pos = np.asarray(state.agent[:, :2])

    # the sparse arena is exactly the case this flag exists for
    assert nb_g[:, :, 4].mean() < 0.5, "expected mostly-empty slots when gated"
    assert (nb_a[:, :, 4] == 1.0).all(), "every slot occupied must be reported"
    assert np.abs(nb_a[:, :, 0:2]).max() <= cfg_all.neighbor_clip + 1e-5

    for i in range(len(pos)):                    # directions must survive clipping
        d = np.linalg.norm(pos - pos[i], axis=-1); d[i] = np.inf
        j = int(np.argmin(d))
        true_dir = (pos[j] - pos[i]) / np.linalg.norm(pos[j] - pos[i])
        got = nb_a[i, 0, 0:2]
        np.testing.assert_allclose(got / np.linalg.norm(got), true_dir, atol=1e-4)


# --------------------------------------------------------------- empty-slot padding
@pytest.mark.parametrize("pad_mode", ["constant", "receding_ego"])
def test_padding_touches_only_invalid_slots(pad_mode):
    """Padding may change what "empty" looks like, never what is sensed.

    Occupied slots and the margin are both defined by real neighbours, so they
    must be bit-identical across pad modes -- otherwise the mode is not an
    ablation of the filler, it is a different observation.
    """
    import dataclasses

    sc = _scenario(num_agents=8, n_ego=4, n_worlds=1, area=4.0, n_obs=4)
    cfg = dataclasses.replace(sc.obs_cfg, pad_mode=pad_mode)
    ref = sc.obs_cfg
    w = MultiWorld(sc)
    state = _single(w.reset(jr.split(jr.PRNGKey(5), 1)), 0)

    o = np.asarray(O.ego_observations(state.agent, state.obstacle, cfg))
    o_ref = np.asarray(O.ego_observations(state.agent, state.obstacle, ref))
    k = cfg.k_neighbors
    nb = o[:, cfg.slice_neighbors].reshape(-1, k, 5)
    nb_ref = o_ref[:, ref.slice_neighbors].reshape(-1, k, 5)

    occupied = nb_ref[:, :, 4] > 0
    assert not occupied.all(), "sparse arena should leave empty slots to pad"
    np.testing.assert_array_equal(nb[:, :, 4], nb_ref[:, :, 4])   # same gating
    np.testing.assert_allclose(nb[occupied], nb_ref[occupied], atol=0)
    np.testing.assert_allclose(O.margin_from_obs(o, cfg),
                               O.margin_from_obs(o_ref, ref), atol=0)


def test_receding_ego_padding_is_out_of_range_and_opening():
    """Every phantom must be unreachable and moving away, in the ego's frame.

    Out of range so it can never enter the margin, opening so the constant-
    velocity predictor cannot turn it into a threat one step later, and free of
    ``area_size`` so an area-2 policy still deploys into a 32 m arena.
    """
    import dataclasses

    cfg = dataclasses.replace(EgoObsConfig(), pad_mode="receding_ego")
    slots = np.asarray(O.empty_neighbor_slots(cfg))
    assert slots.shape == (cfg.k_neighbors, 5)

    pos, vel, valid = slots[:, 0:2], slots[:, 2:4], slots[:, 4]
    assert (valid == 0).all()
    r = np.linalg.norm(pos, axis=-1)
    assert (r * cfg.comm_radius > cfg.margin_cap).all(), "phantom must not be sensible"
    # radially outward: velocity aligned with position, at exactly v_max
    np.testing.assert_allclose(np.linalg.norm(vel, axis=-1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.sum(pos * vel, axis=-1) / r, 1.0, atol=1e-5)
    assert len(np.unique(np.round(np.arctan2(pos[:, 1], pos[:, 0]), 5))) == \
        cfg.k_neighbors, "slots must be distinguishable, not coincident"


# ------------------------------------------------------------- sensing radius
def test_sense_radius_defaults_to_comm_radius_exactly():
    """Unset, the split must be a no-op -- every earlier run depends on that."""
    import dataclasses

    sc = _scenario(num_agents=8, n_ego=4, n_worlds=1, area=4.0, n_obs=4)
    assert sc.obs_cfg.sense_radius is None
    assert sc.obs_cfg.r_sense == sc.obs_cfg.comm_radius
    w = MultiWorld(sc)
    state = _single(w.reset(jr.PRNGKey(3)[None], ), 0)

    explicit = dataclasses.replace(sc.obs_cfg, sense_radius=sc.obs_cfg.comm_radius)
    a = np.asarray(O.ego_observations(state.agent, state.obstacle, sc.obs_cfg))
    b = np.asarray(O.ego_observations(state.agent, state.obstacle, explicit))
    np.testing.assert_array_equal(a, b)


def test_sense_radius_does_not_touch_the_nominal_controller():
    """The nominal is shared by every method; perception must not reach it.

    ``u_ref_from_state`` clips its goal error at ``comm_radius``, so if a wider
    sensing radius leaked into that constant the "same nominal" premise -- and
    every cross-method comparison resting on it -- would silently break.
    """
    import dataclasses

    sc = _scenario(num_agents=8, n_ego=4, n_worlds=1, area=4.0, n_obs=4)
    wide = dataclasses.replace(sc.obs_cfg, sense_radius=1.0)
    assert wide.comm_radius == sc.obs_cfg.comm_radius == 0.5
    w = MultiWorld(sc)
    state = _single(w.reset(jr.PRNGKey(7)[None]), 0)

    u_ref = O.u_ref_from_state(state.agent, state.goal, w.env._K,
                               sc.obs_cfg.comm_radius)
    u_wide = O.u_ref_from_state(state.agent, state.goal, w.env._K,
                                wide.comm_radius)
    np.testing.assert_array_equal(np.asarray(u_ref), np.asarray(u_wide))


def test_wider_sense_radius_reveals_more_neighbours():
    """A wider radius must admit strictly more neighbours and rescale positions.

    The observation stays the same width, so the policy shape is untouched.
    """
    import dataclasses

    sc = _scenario(num_agents=8, n_ego=4, n_worlds=1, area=4.0, n_obs=4)
    narrow, wide = sc.obs_cfg, dataclasses.replace(sc.obs_cfg, sense_radius=1.0)
    w = MultiWorld(sc)
    state = _single(w.reset(jr.PRNGKey(5)[None]), 0)

    o_n = np.asarray(O.ego_observations(state.agent, state.obstacle, narrow))
    o_w = np.asarray(O.ego_observations(state.agent, state.obstacle, wide))
    assert o_n.shape == o_w.shape == (sc.num_agents, narrow.dim)

    k = narrow.k_neighbors
    v_n = o_n[:, narrow.slice_neighbors].reshape(-1, k, 5)[:, :, 4]
    v_w = o_w[:, wide.slice_neighbors].reshape(-1, k, 5)[:, :, 4]
    assert (v_w >= v_n).all(), "a wider radius cannot hide a visible neighbour"
    assert v_w.sum() > v_n.sum(), "expected new neighbours in a sparse arena"


def test_pad_mode_round_trips_through_scenario_json(tmp_path):
    """Deployment rebuilds the observation from scenario.json.

    A filter fed different padding than it trained on is silently a different
    filter, and old runs predate the field -- both directions have to hold.
    """
    import dataclasses

    sc = _scenario()
    sc = dataclasses.replace(
        sc, obs_cfg=dataclasses.replace(sc.obs_cfg, pad_mode="receding_ego"))
    sc.to_json(tmp_path / "scenario.json")
    assert Scenario.from_json(tmp_path / "scenario.json").obs_cfg.pad_mode == \
        "receding_ego"

    import json
    raw = json.loads((tmp_path / "scenario.json").read_text())
    del raw["obs_cfg"]["pad_mode"]                 # a scenario.json from before
    (tmp_path / "old.json").write_text(json.dumps(raw))
    assert Scenario.from_json(tmp_path / "old.json").obs_cfg.pad_mode == "constant"
