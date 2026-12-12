"""
Vectorised path-following environments: n_envs aircraft on one plant (a
disturbances.Scenario: airframe + wind), each flying its own path, stepped
together with the batched dynamics (SUAS.batched).

    VecPathEnv       n copies of PathFollowingEnv on a Scenario's plant
                     (what mpc_sac.ScenarioEnv was); action = normalised
                     surfaces. The pure-SAC environment. Optionally its
                     observation also shows the path ahead (path_preview),
                     and so does every wrapper's.
    VecResidualEnv   MPC + SAC: a slow PathFollowingMPC per copy, re-solved
                     every `ratio` steps and held; the action is a bounded
                     correction added to the held command.
    VecSetpointEnv   SAC + MPC: an InnerLoopMPC per copy, re-solved every
                     step; the action is a normalised setpoint
                     [turn rate, climb rate, airspeed] for it.

Interface (shared by all three; arrays over the stepped copies):

    reset(paths, rng)               -> obs (n, obs_dim)          every copy
    reset_idx(idx, paths, rng)      -> obs (len(idx), obs_dim)   some copies
    step(actions, idx=None)         -> obs, reward, terminated, truncated, info

step advances only the copies in idx (default: all), so evaluation can stop
flying the copies that are done. There is no automatic reset: obs are the
true next observations, and the caller resets finished copies (as
SAC.train_online does). Observation, reward, termination and truncation are
PathFollowingEnv's, copy for copy (tests/test_vectorised.py checks the
vectorised environments against the scalar ones step by step).

`rollout` flies one path per copy with any policy(obs, idx) -> actions and
returns per-path logs with metrics; evaluation and the expert
demonstrations both use it.
"""

import math
import time

import numpy as np

from env import ACT_DIM, OBS_NAMES, EnvConfig
from run import make_trim
from SUAS import batched as vb
from SUAS import rk4_step, rotation_321, trim_straight_level

DEV_NAMES = ("dev_along", "dev_cross", "dev_alt", "dev_phi", "dev_theta", "dev_psi",
             "dev_u", "dev_v", "dev_w", "dev_p", "dev_q", "dev_r")  # fmt: skip
RES_NAMES = ("mpc_de", "mpc_da", "mpc_dr", "mpc_dt", "hold_phase") + DEV_NAMES  # VecResidualEnv's additions
# Scales of the plan-deviation features: m, m, m, rad x3, m/s x3, rad/s x3
DEV_SCALE = np.array([5.0, 5.0, 2.0, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 0.2, 0.2, 0.2])

SP_NAMES = ("turn_rate_ref", "climb_rate_ref", "Va_ref")
SP_DIM = len(SP_NAMES)
PREVIEW_SCALE = 100.0  # m: the path-preview features are in units of 100 m


def obs_names(controller: str, preview: tuple = ()) -> tuple:
    """Observation names of each controller's environment ("sac":
    VecPathEnv, "residual": VecResidualEnv, "setpoint": VecSetpointEnv)
    with path-preview points `preview` (m) ahead: PathFollowingEnv's, then
    the preview, then the wrapper's own."""
    names = OBS_NAMES + tuple(f"preview_{d:g}m_{ax}" for d in preview for ax in ("x", "y"))
    return names + {"sac": (), "residual": RES_NAMES, "setpoint": tuple(f"prev_{n}" for n in SP_NAMES)}[controller]

# Below this many rows the scalar RK4 loop beats the batched call, whose cost
# is mostly fixed per call
_SCALAR_BELOW = 4


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def trim_for(params, config: dict):
    """Straight-and-level trim of `params` at the configured speed and
    altitude (raises if it does not converge)."""
    init = config["initial"]
    trim = trim_straight_level(
        params, Va=init["speed"], altitude=init["altitude"], gamma=np.radians(init["flight_path_angle"])
    )
    if trim.residual > 1e-6:
        raise RuntimeError(f"{params.name}: trim did not converge ({trim.residual:.1e})")
    return trim


def integrate(X, U, wind, params, dt: float, max_h: float) -> np.ndarray:
    """Hold U for dt (ceil(dt / max_h) RK4 steps) for every row of X: the
    batched dynamics, or the scalar ones for a handful of rows."""
    if len(X) >= _SCALAR_BELOW:
        return vb.integrate(X, U, wind, params, dt, max_h)
    n = max(1, math.ceil(dt / max_h - 1e-9))
    h = dt / n
    out = np.array(X, dtype=float)
    for r in range(len(out)):
        for _ in range(n):
            out[r] = rk4_step(out[r], U[r], wind, params, h)
    return out


# ----------------------------------------------------------------------
# Plant environment
# ----------------------------------------------------------------------


class VecPathEnv:
    """n_envs copies of PathFollowingEnv flying a Scenario's plant (its
    airframe, its wind), each started in that airframe's own
    straight-and-level trim. The observation's air data are the plant's
    (measured); the action normalisation, the trim airspeed in the
    observation and the reward are the nominal ones, as in PathFollowingEnv.

    With `preview` (distances in m), the observation ends with the path
    ahead: the points that far along the path in the aircraft's yaw frame
    (path_preview, in units of PREVIEW_SCALE), so a policy can see turns
    coming in time to start them.
    """

    act_dim = ACT_DIM

    def __init__(self, config: dict, scenario, n_envs: int, env_config: EnvConfig | None = None,
                 preview: tuple = ()):  # fmt: skip
        self.config = config
        self.cfg = env_config if env_config is not None else EnvConfig()
        self.preview = tuple(preview)
        self.obs_dim = len(obs_names("sac", self.preview))
        self.n_envs = n = int(n_envs)
        nominal_params, nominal_trim = make_trim(config)
        self.lo, self.hi = nominal_params.surface_bounds
        self.u_mid, self.u_half = 0.5 * (self.lo + self.hi), 0.5 * (self.hi - self.lo)
        self.Va_trim = nominal_trim.Va
        self.h_ref = config["initial"]["altitude"]
        self.scenario = scenario
        self.plant, self.wind = scenario.params, np.asarray(scenario.wind, dtype=float)
        self.plant_trim = trim_for(scenario.params, config)
        self.integration_dt = config["simulation"]["integration_dt"]
        self.clip_surfaces = config["aircraft"]["clip_surfaces"]

        self.X = np.zeros((n, 12))  # plant states
        self.U = np.zeros((n, 4))  # surfaces applied over the last step
        self.time = np.zeros(n)
        self.prev_action = np.zeros((n, ACT_DIM))
        self.seg_idx = np.zeros(n, dtype=int)
        self.s = np.zeros(n)  # progress: arc length along the path at the last step
        self.paths = [None] * n
        self._alloc_paths(1)

    # Actions are the surfaces scaled so the limits map to [-1, 1]
    def action_to_surfaces(self, a: np.ndarray) -> np.ndarray:
        return self.u_mid + self.u_half * np.clip(a, -1.0, 1.0)

    def surfaces_to_action(self, u: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(u) - self.u_mid) / self.u_half, -1.0, 1.0)

    def _all(self, idx):
        return np.arange(self.n_envs) if idx is None else np.asarray(idx, dtype=int)

    # ------------------------------------------------------------------
    # Paths, padded to the longest one
    # ------------------------------------------------------------------

    def _alloc_paths(self, n_seg: int) -> None:
        n = self.n_envs
        old = getattr(self, "seg_a", None)
        new = {
            "seg_a": np.zeros((n, n_seg, 2)),
            "seg_ab": np.ones((n, n_seg, 2)),
            "seg_len": np.ones((n, n_seg)),
            "seg_tangent": np.tile([1.0, 0.0], (n, n_seg, 1)),
            "seg_heading": np.zeros((n, n_seg)),
        }
        if old is not None:
            s = old.shape[1]
            for k, arr in new.items():
                prev = getattr(self, k)
                arr[:, :s] = prev
                arr[:, s:] = prev[:, s - 1 : s]  # pad with each path's last segment
        for k, arr in new.items():
            setattr(self, k, arr)
        if old is None:
            self.n_seg = np.ones(n, dtype=int)

    def _set_path(self, j: int, path) -> None:
        pts = np.array(path, dtype=float)
        ab = np.diff(pts, axis=0)
        n_seg = len(ab)
        if n_seg > self.seg_a.shape[1]:
            self._alloc_paths(n_seg)
        length = np.linalg.norm(ab, axis=1)
        tangent = ab / length[:, None]
        for k, val in (("seg_a", pts[:-1]), ("seg_ab", ab), ("seg_len", length),
                       ("seg_tangent", tangent), ("seg_heading", np.arctan2(tangent[:, 1], tangent[:, 0]))):  # fmt: skip
            arr = getattr(self, k)
            arr[j, :n_seg] = val
            arr[j, n_seg:] = val[-1]  # padding: never tracked, but finite
        self.n_seg[j] = n_seg
        self.paths[j] = [tuple(map(float, p)) for p in path]

    def _distance(self, pos: np.ndarray, idx: np.ndarray, seg: np.ndarray) -> np.ndarray:
        """path_utils.distance_along_segment of pos (m, 2) to segment seg of
        copies idx."""
        ap = pos - self.seg_a[idx, seg]
        ab = self.seg_ab[idx, seg]
        t = np.clip(np.sum(ap * ab, axis=1) / np.sum(ab * ab, axis=1), 0.0, 1.0)
        return np.linalg.norm(ap - t[:, None] * ab, axis=1)

    # ------------------------------------------------------------------
    # Reset / observe / step
    # ------------------------------------------------------------------

    def reset(self, paths, rng: np.random.Generator | None = None) -> np.ndarray:
        return self.reset_idx(np.arange(self.n_envs), paths, rng)

    def reset_idx(self, idx, paths, rng: np.random.Generator | None = None) -> np.ndarray:
        """Start copies idx in the plant's trim on the first segment of
        their new paths, randomly offset per init_offset / init_heading
        (the same draws, in the same order, as PathFollowingEnv.reset)."""
        c = self.cfg
        rng = rng if rng is not None else np.random.default_rng()
        idx = np.asarray(idx, dtype=int)
        trim = self.plant_trim
        for j, path in zip(idx, paths):
            self._set_path(j, path)
            offset = rng.uniform(-c.init_offset, c.init_offset)
            heading = self.seg_heading[j, 0] + rng.uniform(-c.init_heading, c.init_heading)
            t0 = self.seg_tangent[j, 0]
            x = trim.state.copy()
            x[0:2] = self.seg_a[j, 0] + offset * np.array([-t0[1], t0[0]])
            x[2] = -self.h_ref
            x[5] = heading
            x[6:9] += rotation_321(*x[3:6]) @ self.wind  # SUAS.from_trim
            self.X[j] = x
            u = trim.surfaces
            self.U[j] = np.clip(u, *self.plant.surface_bounds) if self.clip_surfaces else u
            self.prev_action[j] = self.surfaces_to_action(self.U[j])
            self.time[j] = 0.0
            self.seg_idx[j] = 0
        self.s[idx] = self.progress(idx)
        return self.observe(idx)

    def observe(self, idx=None) -> np.ndarray:
        """PathFollowingEnv.observe for copies idx, then the path preview,
        (m, obs_dim)."""
        idx = self._all(idx)
        X = self.X[idx]
        i = self.seg_idx[idx]
        tang = self.seg_tangent[idx, i]
        rel = X[:, 0:2] - self.seg_a[idx, i]
        along = np.sum(rel * tang, axis=1)
        cross = rel[:, 1] * tang[:, 0] - rel[:, 0] * tang[:, 1]
        Va, beta, alpha = vb.wind_angles(X, self.wind)
        Vg, chi, gamma = vb.flight_path_angles(X)
        last = self.n_seg[idx] - 1
        width = self.seg_a.shape[1]
        i1, i2 = np.minimum(i + 1, width - 1), np.minimum(i + 2, width - 1)
        head = self.seg_heading[idx]
        r = np.arange(len(idx))
        turn_next = np.where(i < last, wrap(head[r, i1] - head[r, i]), 0.0)
        next_len = np.where(i < last, self.seg_len[idx, i1], 400.0)
        turn_after = np.where(i < last - 1, wrap(head[r, i2] - head[r, i1]), 0.0)
        course_err = wrap(chi - head[r, i])
        obs = np.column_stack(
            [
                np.clip(cross / 20.0, -5, 5),
                np.clip((self.seg_len[idx, i] - along) / 200.0, -1, 3),
                np.sin(course_err),
                np.cos(course_err),
                turn_next / np.pi,
                np.minimum(next_len, 400.0) / 200.0,
                turn_after / np.pi,
                (Va - self.Va_trim) / 5.0,
                alpha / 0.2,
                beta / 0.1,
                X[:, 3] / 0.8,
                X[:, 4] / 0.3,
                X[:, 9],
                X[:, 10],
                X[:, 11],
                np.clip((-X[:, 2] - self.h_ref) / 10.0, -10, 10),
                Vg * np.sin(gamma) / 5.0,
                self.prev_action[idx],
            ]
        )
        if self.preview:
            ahead = self.path_preview(idx, self.preview).reshape(len(idx), -1)
            obs = np.column_stack([obs, ahead / PREVIEW_SCALE])
        return obs

    def progress(self, idx) -> np.ndarray:
        """PathFollowingEnv.progress for copies idx: the arc length along the
        path of each aircraft's closest point on its current segment."""
        X, i = self.X[idx], self.seg_idx[idx]
        start = np.cumsum(self.seg_len[idx], axis=1) - self.seg_len[idx]
        along = np.sum((X[:, 0:2] - self.seg_a[idx, i]) * self.seg_tangent[idx, i], axis=1)
        return start[np.arange(len(idx)), i] + np.clip(along, 0.0, self.seg_len[idx, i])

    def path_preview(self, idx, distances) -> np.ndarray:
        """The path ahead as the aircraft sees it: the points `distances` (m)
        further along the path than the aircraft's closest point on its
        current segment, in the aircraft's yaw frame (x along its heading, y
        to its right; bank and pitch left out), (m, len(distances), 2) in m.
        Past the final waypoint the path continues straight on."""
        idx = self._all(idx)
        X = self.X[idx]
        r = np.arange(len(idx))[:, None]
        start = np.cumsum(self.seg_len[idx], axis=1) - self.seg_len[idx]  # arc length at each segment's start
        s = self.progress(idx)[:, None] + np.asarray(distances, dtype=float)[None, :]  # (m, K)
        # Each point lies on the last segment that starts before it (at most the path's last segment)
        k = np.minimum(np.sum(start[:, None, :] <= s[:, :, None], axis=2) - 1, self.n_seg[idx, None] - 1)
        pts = self.seg_a[idx[:, None], k] + (s - start[r, k])[..., None] * self.seg_tangent[idx[:, None], k]
        # North-east offsets, rotated into the yaw frame
        d = pts - X[:, None, 0:2]
        cos, sin = np.cos(X[:, 5])[:, None], np.sin(X[:, 5])[:, None]
        return np.stack([cos * d[..., 0] + sin * d[..., 1], -sin * d[..., 0] + cos * d[..., 1]], axis=-1)

    def step(self, actions: np.ndarray, idx=None):
        """Apply normalised surface actions (m, 4) to copies idx for one
        control period; PathFollowingEnv.step for each."""
        c = self.cfg
        idx = self._all(idx)
        a = np.clip(np.asarray(actions, dtype=float).reshape(len(idx), ACT_DIM), -1.0, 1.0)
        u = self.action_to_surfaces(a)
        if self.clip_surfaces:
            u = np.clip(u, *self.plant.surface_bounds)
        X = integrate(self.X[idx], u, self.wind, self.plant, c.dt, self.integration_dt)
        self.X[idx] = X
        self.U[idx] = u
        self.time[idx] += c.dt

        # Segment tracking: advance when the next segment is strictly closer
        i = self.seg_idx[idx]
        last = self.n_seg[idx] - 1
        pos = X[:, 0:2]
        d_cur = self._distance(pos, idx, i)
        nxt = np.minimum(i + 1, last)
        d_nxt = self._distance(pos, idx, nxt)
        advance = (i < last) & (d_nxt < d_cur)
        i = np.where(advance, nxt, i)
        self.seg_idx[idx] = i
        d = np.where(advance, d_nxt, d_cur)

        s = self.progress(idx)
        v_progress = (s - self.s[idx]) / c.dt  # speed along the path (jumps forward at a segment switch)
        self.s[idx] = s
        dh = -X[:, 2] - self.h_ref
        Va = vb.wind_angles(X, self.wind)[0]
        e_d =np.maximum(d - c.corridor_width, 0.0)  # depth outside the corridor
        e_h = np.maximum(np.abs(dh) - c.corridor_height, 0.0)
        corridor_cost = c.w_corridor * (e_d + e_h) + c.w_corridor_quad * (e_d**2 + e_h**2)
        du = a - self.prev_action[idx]
        reward = (
            c.w_progress * v_progress / c.speed_scale
            - corridor_cost
            - c.w_du * np.sum(du * du, axis=1)
        )
        self.prev_action[idx] = a

        crashed = (
            (Va < c.min_airspeed)
            | (np.abs(X[:, 3]) > c.max_abs_bank)
            | (np.abs(X[:, 4]) > c.max_abs_pitch)
            | ~np.isfinite(X).all(axis=1)
        )
        reward = np.where(crashed, reward - c.crash_penalty, reward)
        rel_end = pos - self.seg_a[idx, last]
        finished = (i == last) & (np.sum(rel_end * self.seg_tangent[idx, last], axis=1) >= self.seg_len[idx, last])
        lost = ~crashed & (np.maximum(e_d, e_h) > c.lost_excursion)
        truncated = ~crashed & (finished | lost | (self.time[idx] >= c.max_time - 1e-9))
        info = {
            "distance": d,
            "v_progress": v_progress,
            "alt_error": dh,
            "airspeed": Va,
            "segment": i.copy(),
            "corridor_cost": corridor_cost,
            "crashed": crashed,
            "lost": lost,
            "finished": finished,
        }
        return self.observe(idx), reward, crashed, truncated, info


# ----------------------------------------------------------------------
# MPC + SAC: a bounded correction to a slow MPC's held command
# ----------------------------------------------------------------------


class VecResidualEnv:
    """A VecPathEnv with a slow MPC per copy (MPC.PathFollowingMPC built on
    the believed model).

    Every `ratio` steps a copy's MPC solves from the measured state (with
    the surfaces applied last as its u_prev), and its first command u_mpc is
    held. The action a in [-1, 1]^4 is a correction on top:
        u = clip(u_mpc + scale * a, surface limits),  scale = residual_scale * u_half
    (residual_scale one fraction, or one per surface).
    The zero action is the plain slow MPC.

    Observation (obs_names("residual", preview)): the VecPathEnv observation, then u_mpc
    (normalised like the surfaces), the phase in the hold (0 right after a
    solve), and the deviation of the measured state from the MPC's plan,
    x - x_plan, where x_plan is the believed model flown from the solve
    state with u_mpc held (position in the current segment's frame; scaled
    by DEV_SCALE). It is zero right after each solve and grows with the
    model error and with the corrections applied.

    Reward: the task reward of the applied surfaces minus
    w_residual * |a|^2, so the correction is only used where it pays.
    info["task_reward"] is the task reward alone; info["base_obs"] the
    VecPathEnv observation (what pure SAC would see).
    """

    act_dim = ACT_DIM

    def __init__(self, base: VecPathEnv, mpcs: list, ratio: int, residual_scale: float,
                 w_residual: float = 0.0, plan_max_h: float = 0.05):  # fmt: skip
        assert len(mpcs) == base.n_envs
        self.base, self.mpcs, self.ratio = base, mpcs, int(ratio)
        self.obs_dim = len(obs_names("residual", base.preview))
        self.n_envs = base.n_envs
        self.lo, self.hi = base.lo, base.hi
        self.scale = np.asarray(residual_scale, dtype=float) * base.u_half  # scalar or per surface
        self.w_residual = w_residual
        self.plan_max_h = plan_max_h
        # The plan is flown on the MPC's own (believed) model
        self.model_params, self.model_wind = mpcs[0].params, mpcs[0].wind
        n = self.n_envs
        self.u_mpc = np.zeros((n, ACT_DIM))
        self.x_plan = np.zeros((n, 12))
        self.k = np.zeros(n, dtype=int)
        self.solve_times = []

    def residual_to_surfaces(self, a: np.ndarray, idx=None) -> np.ndarray:
        idx = self.base._all(idx)
        return np.clip(self.u_mpc[idx] + self.scale * np.clip(a, -1.0, 1.0), self.lo, self.hi)

    def surfaces_to_residual(self, u: np.ndarray, idx=None) -> np.ndarray:
        idx = self.base._all(idx)
        return np.clip((np.asarray(u) - self.u_mpc[idx]) / self.scale, -1.0, 1.0)

    def reset(self, paths, rng=None) -> np.ndarray:
        return self.reset_idx(np.arange(self.n_envs), paths, rng)

    def reset_idx(self, idx, paths, rng=None) -> np.ndarray:
        idx = np.asarray(idx, dtype=int)
        base_obs = self.base.reset_idx(idx, paths, rng)
        for j, path in zip(idx, paths):
            self.mpcs[j].set_path(path)
        self.k[idx] = 0
        self._solve(idx)
        self.base_obs = base_obs
        return self.observe(idx, base_obs)

    def _solve(self, idx) -> np.ndarray:
        """Re-solve the MPCs of copies idx; returns their solve times (s)."""
        b = self.base
        times = np.empty(len(idx))
        for r, j in enumerate(idx):
            sol = self.mpcs[j].solve(b.X[j], b.seg_idx[j], b.U[j])
            self.u_mpc[j] = sol.surfaces
            times[r] = sol.solve_time
        self.solve_times.extend(times)
        self.x_plan[idx] = b.X[idx]
        return times

    def plan_deviation(self, idx) -> np.ndarray:
        b = self.base
        x, xp = b.X[idx], self.x_plan[idx]
        t = b.seg_tangent[idx, b.seg_idx[idx]]
        dn = x[:, 0:2] - xp[:, 0:2]
        de = x[:, 3:6] - xp[:, 3:6]
        de[:, 2] = wrap(de[:, 2])
        dev = np.column_stack(
            [
                np.sum(dn * t, axis=1),
                dn[:, 1] * t[:, 0] - dn[:, 0] * t[:, 1],
                xp[:, 2] - x[:, 2],
                de,
                x[:, 6:9] - xp[:, 6:9],
                x[:, 9:12] - xp[:, 9:12],
            ]
        )
        return np.clip(dev / DEV_SCALE, -10.0, 10.0)

    def observe(self, idx, base_obs) -> np.ndarray:
        return np.column_stack(
            [
                base_obs,
                self.base.surfaces_to_action(self.u_mpc[idx]),
                (self.k[idx] % self.ratio) / self.ratio,
                self.plan_deviation(idx),
            ]
        )

    def step(self, actions: np.ndarray, idx=None):
        b = self.base
        idx = b._all(idx)
        a = np.clip(np.asarray(actions, dtype=float).reshape(len(idx), ACT_DIM), -1.0, 1.0)
        u_mpc = self.u_mpc[idx].copy()
        u = np.clip(u_mpc + self.scale * a, self.lo, self.hi)
        base_obs, r, terminated, truncated, info = b.step(b.surfaces_to_action(u), idx)
        self.x_plan[idx] = integrate(self.x_plan[idx], u_mpc, self.model_wind, self.model_params,
                                     b.cfg.dt, self.plan_max_h)  # fmt: skip
        self.k[idx] += 1
        due = (self.k[idx] % self.ratio == 0) & ~(terminated | truncated)
        solve_time = np.zeros(len(idx))
        if due.any():
            solve_time[due] = self._solve(idx[due])
        self.base_obs = base_obs
        info.update(task_reward=r, surfaces=u, u_mpc=u_mpc, residual=a, base_obs=base_obs, solve_time=solve_time)
        reward = r - self.w_residual * np.sum(a * a, axis=1)
        return self.observe(idx, base_obs), reward, terminated, truncated, info


# ----------------------------------------------------------------------
# SAC + MPC: turn-rate / climb-rate / airspeed setpoints for an inner-loop MPC
# ----------------------------------------------------------------------


class VecSetpointEnv:
    """A VecPathEnv with an inner-loop MPC per copy (inner_mpc.InnerLoopMPC
    built on the believed model), re-solved every step.

    The action a in [-1, 1]^3 is the setpoint
        s = sp_mid + sp_half * a = [turn rate, climb rate, Va]
    that the inner-loop MPC holds over its horizon; its first command is
    applied for the step. The policy never touches the surfaces: it is the
    guidance loop, the MPC the autopilot.

    Observation (obs_names("setpoint", preview)): the VecPathEnv observation
    (whose prev_* surfaces are the ones the MPC applied last), then the
    previous setpoint action.

    Reward: the task reward of the applied surfaces minus
    w_setpoint_rate * |a - a_prev|^2, a smoothness term on the setpoint
    itself (the task reward already penalises surface moves).
    info["task_reward"] is the task reward alone.
    """

    act_dim = SP_DIM

    def __init__(self, base: VecPathEnv, mpcs: list, sp_lo, sp_hi, sp_init, w_setpoint_rate: float = 0.0):
        assert len(mpcs) == base.n_envs
        self.base, self.mpcs = base, mpcs
        self.n_envs = base.n_envs
        self.sp_lo, self.sp_hi = np.asarray(sp_lo, float), np.asarray(sp_hi, float)
        self.sp_mid, self.sp_half = 0.5 * (self.sp_lo + self.sp_hi), 0.5 * (self.sp_hi - self.sp_lo)
        self.a_init = self.setpoints_to_action(sp_init)
        self.w_setpoint_rate = w_setpoint_rate
        self.obs_dim = len(obs_names("setpoint", base.preview))
        self.prev_a = np.tile(self.a_init, (self.n_envs, 1))
        self.solve_times = []

    def action_to_setpoints(self, a: np.ndarray) -> np.ndarray:
        return self.sp_mid + self.sp_half * np.clip(a, -1.0, 1.0)

    def setpoints_to_action(self, sp: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(sp) - self.sp_mid) / self.sp_half, -1.0, 1.0)

    def reset(self, paths, rng=None) -> np.ndarray:
        return self.reset_idx(np.arange(self.n_envs), paths, rng)

    def reset_idx(self, idx, paths, rng=None) -> np.ndarray:
        idx = np.asarray(idx, dtype=int)
        base_obs = self.base.reset_idx(idx, paths, rng)
        for j in idx:
            self.mpcs[j].reset()
        self.prev_a[idx] = self.a_init
        self.base_obs = base_obs
        return np.column_stack([base_obs, self.prev_a[idx]])

    def step(self, actions: np.ndarray, idx=None):
        b = self.base
        idx = b._all(idx)
        a = np.clip(np.asarray(actions, dtype=float).reshape(len(idx), SP_DIM), -1.0, 1.0)
        sp = self.action_to_setpoints(a)
        u = np.empty((len(idx), ACT_DIM))
        solve_time = np.empty(len(idx))
        for r, j in enumerate(idx):
            sol = self.mpcs[j].solve(b.X[j], b.U[j], sp[r])
            u[r] = sol.surfaces
            solve_time[r] = sol.solve_time
        self.solve_times.extend(solve_time)
        base_obs, rew, terminated, truncated, info = b.step(b.surfaces_to_action(u), idx)
        da = a - self.prev_a[idx]
        self.prev_a[idx] = a
        self.base_obs = base_obs
        info.update(task_reward=rew, surfaces=u, setpoint=sp, base_obs=base_obs, solve_time=solve_time)
        reward = rew - self.w_setpoint_rate * np.sum(da * da, axis=1)
        return np.column_stack([base_obs, a]), reward, terminated, truncated, info


# ----------------------------------------------------------------------
# The expert: the path MPC re-solved every step (one instance per copy)
# ----------------------------------------------------------------------


class ExpertMPCs:
    """One fast path-following MPC per copy of a vectorised environment,
    re-solved from the measured state every step (mpc_sac.ResolvingMPC),
    for the demonstrations and the reference controllers."""

    def __init__(self, mpcs: list):
        self.mpcs = mpcs
        self.params, self.wind = mpcs[0].params, mpcs[0].wind

    def reset_idx(self, idx, paths) -> None:
        for j, path in zip(idx, paths):
            self.mpcs[j].set_path(path)

    def solve(self, base: VecPathEnv, idx) -> list:
        return [self.mpcs[j].solve(base.X[j], base.seg_idx[j], base.U[j]) for j in idx]

    def surfaces(self, base: VecPathEnv, idx) -> np.ndarray:
        return np.array([s.surfaces for s in self.solve(base, idx)])

    def setpoints(self, base: VecPathEnv, idx, lead: float, va_lead: float, window: float = 0.0,
                  max_h: float = 0.05) -> np.ndarray:  # fmt: skip
        """The setpoint label for the SAC + MPC policy (plan_setpoints)."""
        return plan_setpoints(self.solve(base, idx), self.params, self.wind, lead, va_lead, window,
                              self.mpcs[0].config.dt, max_h)  # fmt: skip


def plan_states(sols: list, params, wind, times, dt: float, max_h: float = 0.05) -> list:
    """States (B, 12) where each MPC plan's commands take the aircraft at
    each of `times` (s, ascending): the plan's controls flown from its
    (measured) initial state on the prediction model. Unlike the plan's node
    states, which one RTI iteration leaves only approximately consistent with
    the dynamics, this rollout is exact for the model."""
    X = np.array([s.states[0] for s in sols])
    N = len(sols[0].controls)
    out, t = [], 0.0
    for target in times:
        while target - t > 1e-9:
            k = min(int(t / dt + 1e-9), N - 1)
            h = min((k + 1) * dt - t, target - t) if k < N - 1 else target - t
            X = integrate(X, np.array([s.controls[k] for s in sols]), wind, params, h, max_h)
            t += h
        out.append(X)
    return out


def plan_setpoints(sols: list, params, wind, lead: float, va_lead: float, window: float, dt: float,
                   max_h: float = 0.05) -> np.ndarray:  # fmt: skip
    """[turn rate, climb rate, Va] of each MPC plan: the turn and climb
    rates `lead` seconds ahead (averaged over `window` s centred there, if
    window > 0) and the airspeed `va_lead` seconds ahead."""
    from inner_mpc import turn_climb_rates

    if window > 0:
        t1, t2 = max(lead - window / 2, 0.0), lead + window / 2
        times = sorted({t1, t2, va_lead})
        X = dict(zip(times, plan_states(sols, params, wind, times, dt, max_h)))
        turn = wrap(X[t2][:, 5] - X[t1][:, 5]) / (t2 - t1)
        climb = (X[t1][:, 2] - X[t2][:, 2]) / (t2 - t1)
    else:
        times = sorted({lead, va_lead})
        X = dict(zip(times, plan_states(sols, params, wind, times, dt, max_h)))
        turn, climb = turn_climb_rates(X[lead])
    Va = vb.wind_angles(X[va_lead], wind)[0]
    return np.column_stack([turn, climb, Va])


# ----------------------------------------------------------------------
# Rollouts
# ----------------------------------------------------------------------

_LOG_KEYS = ("surfaces", "u_mpc", "residual", "setpoint", "solve_time", "reward", "train_reward", "distance",
             "alt_error", "v_progress", "airspeed", "corridor_cost")  # fmt: skip


def rollout(env, policy, paths, rng: np.random.Generator | None = None, record_transitions: bool = False) -> list:
    """Fly paths[j] with copy j of `env` (len(paths) == env.n_envs) until
    every copy is done, stepping only the copies still flying.
    policy(obs (m, d), idx (m,)) -> actions (m, a).

    Returns one log per path: time histories (surfaces, u_mpc, residual,
    setpoint and the MPC solve time per step, where the environment has
    them; task reward, distance, altitude error, speeds, corridor cost;
    state), outcome ("finished", "time", "lost" or "envelope"), metrics and, if
    record_transitions, the transitions (obs, action, reward, next_obs,
    terminated) with the training reward."""
    n = env.n_envs
    assert len(paths) == n
    base = env.base if hasattr(env, "base") else env
    obs = env.reset(paths, rng if rng is not None else np.random.default_rng(0))
    logs = [{k: [] for k in _LOG_KEYS} for _ in range(n)]
    states = [[base.X[j].copy()] for j in range(n)]
    trans = [{k: [] for k in ("obs", "action", "reward", "next_obs", "terminated", "base_obs")} for _ in range(n)]
    if record_transitions and hasattr(env, "base_obs"):  # the plant observation, for wrapped envs
        for j in range(n):
            trans[j]["base_obs"].append(env.base_obs[j])
    outcome = [None] * n
    active = np.arange(n)
    act_time = 0.0
    n_act = 0
    cur = obs
    while len(active):
        t0 = time.perf_counter()
        actions = np.asarray(policy(cur, active))
        act_time += time.perf_counter() - t0
        n_act += len(active)
        nxt, reward, terminated, truncated, info = env.step(actions, active)
        task = info.get("task_reward", reward)
        for r, j in enumerate(active):
            lg = logs[j]
            lg["surfaces"].append(info["surfaces"][r] if "surfaces" in info else base.U[j].copy())
            for k in ("u_mpc", "residual", "setpoint", "solve_time"):
                if k in info:
                    lg[k].append(info[k][r])
            lg["reward"].append(task[r])
            lg["train_reward"].append(reward[r])
            for k in ("distance", "alt_error", "v_progress", "airspeed", "corridor_cost"):
                lg[k].append(info[k][r])
            states[j].append(base.X[j].copy())
            if record_transitions:
                tr = trans[j]
                tr["obs"].append(cur[r])
                tr["action"].append(actions[r])
                tr["reward"].append(reward[r])
                tr["next_obs"].append(nxt[r])
                tr["terminated"].append(terminated[r])
                if "base_obs" in info:
                    tr["base_obs"].append(info["base_obs"][r])
            if terminated[r] or truncated[r]:
                outcome[j] = ("envelope" if terminated[r] else "finished" if info["finished"][r]
                              else "lost" if info["lost"][r] else "time")  # fmt: skip
        keep = ~(terminated | truncated)
        active, cur = active[keep], nxt[keep]

    out = []
    for j in range(n):
        lg = {k: np.asarray(v) for k, v in logs[j].items() if len(v)}
        lg["state"] = np.array(states[j])
        lg["t"] = base.cfg.dt * np.arange(len(states[j]))
        lg["outcome"] = outcome[j]
        lg["path"] = np.array(paths[j])
        lg["act_time"] = act_time / max(n_act, 1)
        lg["metrics"] = flight_metrics(lg)
        if record_transitions:
            lg["transitions"] = {k: np.asarray(v, dtype=np.float32) for k, v in trans[j].items() if len(v)}
        out.append(lg)
    return out


def flight_metrics(lg: dict) -> dict:
    d, h = lg["distance"], lg["alt_error"]
    m = {
        "outcome": lg["outcome"],
        "flight time (s)": float(lg["t"][-1]),
        "return": float(lg["reward"].sum()),
        "reward per step": float(lg["reward"].mean()),
        "RMS cross-track (m)": float(np.sqrt(np.mean(d**2))),
        "max cross-track (m)": float(d.max()),
        "RMS altitude error (m)": float(np.sqrt(np.mean(h**2))),
        "max |altitude error| (m)": float(np.abs(h).max()),
        "along-path speed (m/s)": float(lg["v_progress"].mean()),  # distance along the path / flight time
        "corridor cost per step": float(lg["corridor_cost"].mean()),
    }
    if "residual" in lg:
        m["mean |correction|"] = float(np.abs(lg["residual"]).mean())
    return m
