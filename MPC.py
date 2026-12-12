"""
Nonlinear receding-horizon path-following MPC for the SUAS 12-state model,
solved with acados (https://docs.acados.org).

At every control period a multiple-shooting OCP over the raw surface
commands [de, da, dr, dt] is solved on the full nonlinear dynamics (a CasADi
copy of dynamics.aircraft_eom, RK4 with the surfaces held over each
interval, like SUAS.step) by SQP / SQP-RTI with Gauss-Newton Hessians and
HPIPM, and only the first command is applied.

The objective is progress: how far along the path the plan gets, as in
time-optimal (contouring) MPC. How closely to follow the path is a
constraint, a corridor around it:

    |p_k - proj_k(p_k)| <= corridor_width      distance to the path
    |h_k - h_ref|       <= corridor_height     altitude

with proj_k the projection onto the path segment stage k tracks (so the
distance is path_utils.distance_along_segment). Progress s(p_k) is the arc
length along the path of the closest point on that segment, as in the
environment's reward. A plan that cuts a corner passes the corner's bisector
sooner, so its later stages track the next segment sooner and are credited
with the distance the cut saved: inside the corridor every position costs
the same, and the plan cuts corners as far as the corridor (and its horizon)
allows. The nonlinear least-squares stage cost (and the terminal one, its
first and last terms) is

    l_k = w_progress * (s(p_k) - s_k^target)^2 / (T * speed_scale)^2   progress
        + w_rate  * |omega_k|^2 + w_beta * beta_k^2           damping, sideslip
        + w_u     * |(u_k - u_trim) / u_half|^2               control effort
        + w_du    * |(u_k - u_{k-1}) / u_half|^2              control moves
        [+ w_dist * |p_k - proj_k(p_k)|^2 / dist_scale^2      off by default:
         + w_alt  * (h_k - h_ref)^2 / alt_scale^2]            the old tracking terms
    s_k^target = s(warm start's p_k) + v_push * t_k

with T the horizon and t_k the time of node k. Gauss-Newton needs least
squares, so "maximise progress" is tracking a target a little beyond what
the warm start (the previous plan) reaches: each solve asks for v_push more
speed along the path to every node. At the receding-horizon fixed point
this is a steady linear push on progress. A fixed target would not do: a far
one asks the one-iteration (RTI) solver to close a gap of 100+ m at once, and
its steps are violent; a near one is overtaken by a corner cut, and pulls
the plan back out of it. Within one solve each stage's segment is fixed, so
s(p_k) is piecewise linear in the position, with no jump at a corner for a
linearisation to misjudge. The damping, effort and move terms are small
regularisers; w_progress * v_push sets how hard the plan is pushed, and
much harder than the default makes the 2 Hz closed loop lose the aircraft.

The corridor and the bank limit are soft constraints with
exact (L1) penalties large enough that the plan only leaves them when it
can't avoid it, so the solver stays feasible after a disturbance. They are
enforced at every RK4 sub-step of the prediction, not only at the shooting
nodes, so the flight between nodes stays inside too; each sub-step's distance
is the smaller of its distances to the stage's segment and the next one, as
the path_utils tracking rule would switch to the closer. The surface limits
are hard bounds.

Optimisation state: [x (12), u_prev (4)], control: u (4), where u_prev is
the surface vector applied over the previous interval, so the cost can
penalise u - u_prev.

Stage parameters p = [a (2), ab (2), h_ref, a_next (2), ab_next (2), s_a,
s_target]: the segment a -> a + ab that the stage tracks, the reference
altitude, the segment after the tracked one, the arc length at the start of
the tracked segment, and the stage's progress target. The segments are
refreshed every solve from the warm-start trajectory by the path_utils
tracking rule.

Path waypoints are horizontal (north, east) tuples.
"""

import contextlib
import ctypes
import io
import os
import time
import warnings
from dataclasses import dataclass

import casadi as ca
import numpy as np
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver

from SUAS import AircraftParameters, rk4_step

# ----------------------------------------------------------------------
# Path geometry — vectorised path_utils
# ----------------------------------------------------------------------


class PathGeometry:
    """Segments of a waypoint path as arrays, for batched distance queries.

    Segment i runs from path[i] to path[i + 1], the same indexing as
    path_utils.get_path_segments. `runout` (m) extends the final segment
    past the last waypoint.
    """

    def __init__(self, path, runout: float = 0.0):
        pts = np.asarray(path, dtype=float)
        self.a = pts[:-1]
        self.ab = pts[1:] - pts[:-1]
        length = np.linalg.norm(self.ab, axis=1)
        self.tangent = self.ab / length[:, None]
        self.start = np.cumsum(length) - length  # arc length at each segment's start
        self.ab[-1] += runout * self.tangent[-1]
        self.len2 = np.sum(self.ab**2, axis=1)
        self.n_segments = len(self.a)

    def distance(self, points: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Distance of points (..., 2) to segments idx (...) —
        path_utils.distance_along_segment."""
        ap = points - self.a[idx]
        ab = self.ab[idx]
        t = np.clip(np.sum(ap * ab, axis=-1) / self.len2[idx], 0.0, 1.0)
        return np.linalg.norm(ap - t[..., None] * ab, axis=-1)

    def progress(self, points: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Arc length along the path of the closest point to points (..., 2)
        on segments idx (...)."""
        t = np.clip(np.sum((points - self.a[idx]) * self.ab[idx], axis=-1) / self.len2[idx], 0.0, 1.0)
        return self.start[idx] + t * np.sqrt(self.len2[idx])

    def track(self, points: np.ndarray, seg0) -> tuple[np.ndarray, np.ndarray]:
        """Segment index and distance for each point of B trajectories
        (B, N, 2) that start on segment seg0 (int or (B,)): advance to the
        next segment whenever it is strictly closer — the
        path_utils.trajectory_segments / trajectory_distance_to_path rule.
        Returns (idx, dist), both (B, N).
        """
        B, N, _ = points.shape
        idx = np.broadcast_to(np.asarray(seg0, dtype=int), (B,)).copy()
        seg = np.empty((B, N), dtype=int)
        dist = np.empty((B, N))
        last = self.n_segments - 1
        for k in range(N):
            pk = points[:, k]
            d = self.distance(pk, idx)
            nxt = np.minimum(idx + 1, last)
            dn = self.distance(pk, nxt)
            advance = (idx < last) & (dn < d)
            idx = np.where(advance, nxt, idx)
            seg[:, k] = idx
            dist[:, k] = np.where(advance, dn, d)
        return seg, dist

    def blended_tangent(
        self, points: np.ndarray, seg0: int, ahead: int, sigma: float
    ) -> np.ndarray:
        """Path direction at points (..., 2): the tangents of segments
        seg0 .. seg0 + ahead, weighted by a softmin of their distances with
        temperature sigma (m). Unlike the tangent of the tracked segment,
        which jumps at every segment switch, this is continuous in the
        points, so the speed-along-path target doesn't jump between solves
        as the prediction crosses a switch; it turns smoothly onto the
        corner bisector near a waypoint.
        """
        idx = np.arange(seg0, min(seg0 + ahead, self.n_segments - 1) + 1)
        d = self.distance(points[..., None, :], idx)
        w = np.exp(-(d - d.min(axis=-1, keepdims=True)) / sigma)
        w /= w.sum(axis=-1, keepdims=True)
        return w @ self.tangent[idx]


# ----------------------------------------------------------------------
# Dynamics — dynamics.aircraft_eom as CasADi expressions
# ----------------------------------------------------------------------


def rotation_321_casadi(phi, theta, psi):
    """Inertial-to-body rotation (3, 3)."""
    cph, sph = ca.cos(phi), ca.sin(phi)
    cth, sth = ca.cos(theta), ca.sin(theta)
    cps, sps = ca.cos(psi), ca.sin(psi)
    return ca.vertcat(
        ca.horzcat(cth * cps, cth * sps, -sth),
        ca.horzcat(sph * sth * cps - cph * sps, sph * sth * sps + cph * cps, sph * cth),
        ca.horzcat(cph * sth * cps + sph * sps, cph * sth * sps - sph * cps, cph * cth),
    )


def aircraft_eom_casadi(x, s, wind_ned, P):
    """xdot = f(x, s) for the 12-state x and surfaces s (dynamics.aircraft_eom)."""
    phi, theta = x[3], x[4]
    u, v, w = x[6], x[7], x[8]
    p, q, r = x[9], x[10], x[11]
    de, da, dr, dt = s[0], s[1], s[2], s[3]

    cph, sph = ca.cos(phi), ca.sin(phi)
    cth, sth = ca.cos(theta), ca.sin(theta)
    R = rotation_321_casadi(phi, theta, x[5])
    vel = x[6:9]
    ua, va, wa = ca.vertsplit(vel - R @ ca.DM(wind_ned))
    Va2 = ua * ua + va * va + wa * wa
    Va = ca.sqrt(Va2)
    beta = ca.asin(va / Va)
    alpha = ca.atan2(wa, ua)

    altitude = -x[2]
    T = 288.15 - 0.0065 * ca.fmin(altitude, 11000.0)
    density = ca.if_else(
        altitude <= 11000.0,
        1.225 * (T / 288.15) ** 4.255876,
        0.36392 * ca.exp(-(altitude - 11000.0) / 6341.62),
    )

    QS = 0.5 * P.S * density * Va2
    p_hat = P.b / (2 * Va) * p
    q_hat = P.c / (2 * Va) * q
    r_hat = P.b / (2 * Va) * r

    CL = P.CL0 + P.CLalpha * alpha + P.CLq * q_hat + P.CLde * de
    CD = P.CDmin + P.K * (CL - P.CLmin) ** 2
    CT = (
        2 * P.Sprop / P.S * P.Cprop * dt / Va2
        * (Va + dt * (P.kmotor - Va)) * (P.kmotor - Va)
    )  # fmt: skip
    CY = P.CYbeta * beta + P.CYp * p_hat + P.CYr * r_hat + P.CYda * da + P.CYdr * dr
    Cl = P.Clbeta * beta + P.Clp * p_hat + P.Clr * r_hat + P.Clda * da + P.Cldr * dr
    Cm = P.Cm0 + P.Cmalpha * alpha + P.Cmq * q_hat + P.Cmde * de
    Cn = P.Cnbeta * beta + P.Cnp * p_hat + P.Cnr * r_hat + P.Cnda * da + P.Cndr * dr
    CX = -CD * ca.cos(alpha) + CL * ca.sin(alpha)
    CZ = -CD * ca.sin(alpha) - CL * ca.cos(alpha)

    force = QS * ca.vertcat(CX + CT, CY, CZ) + R[:, 2] * (P.m * P.g)
    L, M, N = QS * P.b * Cl, QS * P.c * Cm, QS * P.b * Cn

    pos_dot = R.T @ vel
    euler_dot = ca.vertcat(
        p + (sph * q + cph * r) * sth / cth,
        cph * q - sph * r,
        (sph * q + cph * r) / cth,
    )
    vel_dot = ca.vertcat(r * v - q * w, p * w - r * u, q * u - p * v) + force / P.m
    gam = P.inertia_terms
    rate_dot = ca.vertcat(
        gam[0] * p * q - gam[1] * q * r + gam[2] * L + gam[3] * N,
        gam[4] * p * r - gam[5] * (p * p - r * r) + M / P.Iy,
        gam[6] * p * q - gam[0] * q * r + gam[3] * L + gam[7] * N,
    )
    return ca.vertcat(pos_dot, euler_dot, vel_dot, rate_dot)


# ----------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------

N_PARAMS = 11


@dataclass
class MPCConfig:
    dt: float = 0.1  # control period = shooting interval (s)
    N: int = 60  # shooting intervals; the horizon is N * dt
    substeps: int = 1  # RK4 steps per interval in the prediction
    # Least-squares weights (residuals are divided by the scales below)
    w_dist: float = 0.0  # path tracking in the cost: off, the corridor constrains it
    w_progress: float = 3.0
    v_push: float = 3.0  # m/s: each solve asks for this much more speed along the path than its warm start
    w_alt: float = 0.0  # altitude tracking in the cost: off, the corridor constrains it
    w_rate: float = 0.05
    w_beta: float = 5.0
    w_u: float = 0.01
    w_du: float = 1.0
    w_terminal: float = 1.0  # terminal weight on distance and altitude
    dist_scale: float = 10.0  # m
    speed_scale: float = 20.0  # m/s
    alt_scale: float = 5.0  # m
    # Soft bank limit: quadratic penalty on the slack past max_bank (rad)
    max_bank: float = np.radians(45.0)
    w_bank: float = 50.0
    # Corridor around the path (soft constraints): penalties per m and per m^2
    # of violation
    corridor_width: float = 10.0  # m
    corridor_height: float = 10.0  # m
    w_corridor: float = 100.0
    w_corridor_quad: float = 100.0
    # The prediction extends the final segment this far (m) past the last
    # waypoint; with the path ending there, progress would stop at the end
    # and the plan would no longer push forward near it.
    runout: float = 500.0
    # Solver
    nlp_solver_type: str = "SQP_RTI"  # or "SQP"
    sqp_max_iter: int = 20  # SQP only
    qp_solver: str = "PARTIAL_CONDENSING_HPIPM"
    code_export_directory: str = "acados_build"

    @property
    def horizon(self) -> float:
        return self.N * self.dt


_libc = ctypes.CDLL(None)


@contextlib.contextmanager
def c_stdout_discarded():
    """Discard what compiled code (acados) prints to stdout meanwhile.
    acados prints every failed QP ("SQP_RTI: QP solver returned error
    status ...") whatever print_level is; PathFollowingMPC.solve handles
    those failures through the returned status. Python's own prints are
    unaffected: they go to sys.stdout, not to file descriptor 1 directly."""
    _libc.fflush(None)  # first write out anything printed before
    saved, devnull = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    try:
        yield
    finally:
        _libc.fflush(None)  # C stdio buffers its text: flush it into devnull
        os.dup2(saved, 1)
        os.close(saved)
        os.close(devnull)


@dataclass
class MPCSolution:
    surfaces: np.ndarray  # (4,) command to apply now
    controls: np.ndarray  # (N, 4) planned surfaces per interval
    states: np.ndarray  # (N+1, 12) predicted states
    segments: np.ndarray  # (N,) path segment tracked by each predicted state
    cost: float
    nit: int  # SQP iterations
    success: bool
    solve_time: float  # s


class PathFollowingMPC:
    """Receding-horizon path follower driving the raw surfaces.

    The first construction (and any after a change to the config, airframe
    or wind) generates and compiles the acados solver into
    config.code_export_directory; later ones load it.

    Parameters
    ----------
    params : AircraftParameters
    path : sequence of (north, east) waypoints
    trim_surfaces : (4,) reference for the control-effort term and the
        first initial guess
    altitude : altitude to hold (m)
    wind : NED wind used by the prediction model (m/s)
    config : MPCConfig
    """

    def __init__(
        self,
        params: AircraftParameters,
        path,
        trim_surfaces: np.ndarray,
        altitude: float,
        wind: np.ndarray = (0.0, 0.0, 0.0),
        config: MPCConfig | None = None,
    ):
        self.params = params
        self.config = config if config is not None else MPCConfig()
        self.path = PathGeometry(path, self.config.runout)
        self.wind = np.asarray(wind, dtype=float)
        self.altitude = float(altitude)
        self.u_trim = np.asarray(trim_surfaces, dtype=float)
        self.solver = self._build()
        self.reset()

    def _build(self) -> AcadosOcpSolver:
        c, P = self.config, self.params
        lo, hi = P.surface_bounds
        u_half = 0.5 * (hi - lo)

        x = ca.SX.sym("x", 12)
        u_prev = ca.SX.sym("u_prev", 4)
        u = ca.SX.sym("u", 4)
        p = ca.SX.sym("p", N_PARAMS)
        a, ab, h_ref = p[0:2], p[2:4], p[4]
        a_next, ab_next = p[5:7], p[7:9]
        s_a, s_target = p[9], p[10]

        h = c.dt / c.substeps
        xk = x
        sub = [x]  # the states the corridor is checked at: node, then each sub-step
        for _ in range(c.substeps):
            k1 = aircraft_eom_casadi(xk, u, self.wind, P)
            k2 = aircraft_eom_casadi(xk + 0.5 * h * k1, u, self.wind, P)
            k3 = aircraft_eom_casadi(xk + 0.5 * h * k2, u, self.wind, P)
            k4 = aircraft_eom_casadi(xk + h * k3, u, self.wind, P)
            xk = xk + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            sub.append(xk)
        sub = sub[:-1]  # the interval's end is the next node's start

        def projection(pos, a_, ab_):
            """Closest point of segment a_ -> a_ + ab_ to pos: its fraction
            along the segment, the offset from it to pos, and their distance
            (smoothed at zero)."""
            ap_ = pos - a_
            t_ = ca.fmin(ca.fmax(ca.dot(ap_, ab_) / ca.dot(ab_, ab_), 0.0), 1.0)
            offset_ = ap_ - t_ * ab_
            return t_, offset_, ca.sqrt(ca.sumsqr(offset_) + 1e-4)

        def corridor_of(xs):
            """[distance to the path, altitude error] of state xs (the
            smaller of the two segments' distances)."""
            d_seg = projection(xs[0:2], a, ab)[2]
            d_next = projection(xs[0:2], a_next, ab_next)[2]
            return ca.fmin(d_seg, d_next), -xs[2] - h_ref

        # Path residuals: progress short of the target (progress: the arc
        # length of the closest point of the stage's segment, PathGeometry.progress),
        # offset to that point (|offset| is path_utils.distance_along_segment),
        # altitude error
        t_seg, offset, _ = projection(x[0:2], a, ab)
        progress = s_a + t_seg * ca.norm_2(ab)
        y_path = ca.vertcat(
            (progress - s_target) / (c.horizon * c.speed_scale),
            offset / c.dist_scale,
            (-x[2] - h_ref) / c.alt_scale,
        )
        R = rotation_321_casadi(x[3], x[4], x[5])
        v_air = x[6:9] - R @ ca.DM(self.wind)
        beta = ca.asin(v_air[1] / ca.norm_2(v_air))
        y = ca.vertcat(y_path, x[9:12], beta, u / u_half, (u - u_prev) / u_half)
        # Corridor at the node and every sub-step: distances, then altitudes
        checks = [corridor_of(xs) for xs in sub]
        corridor = ca.vertcat(*[d for d, _ in checks], *[dh for _, dh in checks])
        corridor_e = ca.vertcat(*corridor_of(x))

        model = AcadosModel()
        model.name = "suas_path_following"
        model.x = ca.vertcat(x, u_prev)
        model.u = u
        model.p = p
        model.disc_dyn_expr = ca.vertcat(xk, u)
        model.cost_y_expr = y
        model.cost_y_expr_e = y_path
        model.con_h_expr = corridor
        model.con_h_expr_e = corridor_e

        ocp = AcadosOcp()
        ocp.model = model
        ocp.solver_options.N_horizon = c.N
        ocp.solver_options.tf = c.horizon
        ocp.parameter_values = np.zeros(N_PARAMS)

        w_path = [c.w_progress, c.w_dist, c.w_dist, c.w_alt]
        ocp.cost.cost_type = "NONLINEAR_LS"
        ocp.cost.cost_type_e = "NONLINEAR_LS"
        ocp.cost.W = np.diag(
            w_path + [c.w_rate] * 3 + [c.w_beta] + [c.w_u] * 4 + [c.w_du] * 4
        )
        ocp.cost.W_e = np.diag([c.w_progress] + [c.w_terminal * w for w in w_path[1:]])
        ocp.cost.yref = np.concatenate([np.zeros(4 + 4), self.u_trim / u_half, np.zeros(4)])
        ocp.cost.yref_e = np.zeros(4)

        ocp.constraints.x0 = np.zeros(16)
        ocp.constraints.idxbu = np.arange(4)
        ocp.constraints.lbu = lo
        ocp.constraints.ubu = hi
        ocp.constraints.idxbx = np.array([3])
        ocp.constraints.lbx = np.array([-c.max_bank])
        ocp.constraints.ubx = np.array([c.max_bank])
        ocp.constraints.idxsbx = np.array([0])
        S = c.substeps
        # (the distance's lower bound never binds)
        ocp.constraints.lh = np.r_[np.full(S, -1.0), np.full(S, -c.corridor_height)]
        ocp.constraints.uh = np.r_[np.full(S, c.corridor_width), np.full(S, c.corridor_height)]
        ocp.constraints.lh_e = np.array([-1.0, -c.corridor_height])
        ocp.constraints.uh_e = np.array([c.corridor_width, c.corridor_height])
        ocp.constraints.idxsh = np.arange(2 * S)
        ocp.constraints.idxsh_e = np.arange(2)
        # Slacks in acados order: soft state bounds, then soft h constraints
        ocp.cost.zl = ocp.cost.zu = np.r_[0.0, np.full(2 * S, c.w_corridor)]
        ocp.cost.Zl = ocp.cost.Zu = np.r_[c.w_bank, np.full(2 * S, c.w_corridor_quad)]
        ocp.cost.zl_e = ocp.cost.zu_e = np.full(2, c.w_corridor)
        ocp.cost.Zl_e = ocp.cost.Zu_e = np.full(2, c.w_corridor_quad)

        opts = ocp.solver_options
        opts.integrator_type = "DISCRETE"
        opts.hessian_approx = "GAUSS_NEWTON"
        opts.qp_solver = c.qp_solver
        opts.nlp_solver_type = c.nlp_solver_type
        opts.nlp_solver_max_iter = c.sqp_max_iter
        opts.print_level = 0

        ocp.code_gen_options.code_export_directory = os.path.abspath(
            c.code_export_directory
        )
        ocp.code_gen_options.json_file = f"{model.name}.json"
        # Reuses the compiled solver in code_export_directory when the OCP
        # (model, cost, constraints, options) hashes the same, else
        # regenerates and rebuilds. acados prints the outcome unconditionally,
        # and warns about every field missing from an older json it compares.
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Attribute .* not in dictionary")
            return AcadosOcpSolver(ocp, generate=False, build=False, verbose=False)

    def set_path(self, path) -> None:
        """Follow a new path with the same solver (paths enter only through
        the stage parameters); resets the warm start."""
        self.path = PathGeometry(path, self.config.runout)
        self.reset()

    def reset(self) -> None:
        """Forget the warm start; the next solve starts from a trim rollout."""
        self._X = None
        self._U = None
        self.solver.reset()  # also clears the solver's own iterates (and any NaNs in them)

    def _solve_from_guess(self, state: np.ndarray, segment: int, u_prev: np.ndarray):
        """One solver call from _initial_guess: (status, augmented states,
        controls), with status None if the solve failed."""
        c, solver = self.config, self.solver
        x0 = np.concatenate([state, u_prev])
        X, U = self._initial_guess(state)
        params = self.stage_parameters(X, segment)
        solver.set(0, "lbx", x0)
        solver.set(0, "ubx", x0)
        for k in range(c.N):
            u_before = u_prev if k == 0 else U[k - 1]
            solver.set(k, "x", np.concatenate([X[k], u_before]))
            solver.set(k, "u", U[k])
            solver.set(k, "p", params[k])
        solver.set(c.N, "x", np.concatenate([X[c.N], U[-1]]))
        solver.set(c.N, "p", params[c.N])
        # A failure is reported by the status (and retried cold in solve()),
        # so acados' own message about it is not printed
        with c_stdout_discarded():
            status = solver.solve()
        X_aug = np.array([solver.get(k, "x") for k in range(c.N + 1)])
        U = np.array([solver.get(k, "u") for k in range(c.N)])
        # acados status 1: NaN detected, 4: the QP failed (the iterates are then
        # just the guess, not a plan)
        if status in (1, 4) or not (np.all(np.isfinite(U)) and np.all(np.isfinite(X_aug))):
            return None, None, None
        return status, X_aug, U

    def _initial_guess(self, x0: np.ndarray):
        c = self.config
        if self._X is None:
            # Hold trim surfaces over the horizon
            U = np.tile(self.u_trim, (c.N, 1))
            X = np.empty((c.N + 1, 12))
            X[0] = x0
            h = c.dt / c.substeps
            for k in range(c.N):
                x = X[k]
                for _ in range(c.substeps):
                    x = rk4_step(x, U[k], self.wind, self.params, h)
                X[k + 1] = x
            return X, U
        # Previous solution shifted one interval, last interval repeated
        X = np.vstack([self._X[1:], self._X[-1:]])
        U = np.vstack([self._U[1:], self._U[-1:]])
        X[0] = x0
        X[-1, 0:3] = X[-2, 0:3] + (X[-2, 0:3] - X[-3, 0:3])
        return X, U

    def stage_parameters(self, X: np.ndarray, segment: int) -> np.ndarray:
        """Parameters (N+1, N_PARAMS) for a predicted trajectory X (N+1, 12)
        whose first state is on path segment `segment`."""
        pos = X[:, 0:2]
        seg = np.empty(len(X), dtype=int)
        seg[0] = segment
        seg[1:] = self.path.track(pos[None, 1:], segment)[0][0]
        nxt = np.minimum(seg + 1, self.path.n_segments - 1)
        # Progress targets: a little beyond where the warm start reaches at each node
        c = self.config
        s_target = self.path.progress(pos, seg) + c.v_push * c.dt * np.arange(len(X))
        return np.column_stack(
            [
                self.path.a[seg],
                self.path.ab[seg],
                np.full(len(X), self.altitude),
                self.path.a[nxt],
                self.path.ab[nxt],
                self.path.start[seg],
                s_target,
            ]
        )

    def solve(self, state: np.ndarray, segment: int, u_prev: np.ndarray) -> MPCSolution:
        """Optimise the horizon from `state`, tracking path segment index
        `segment`, given the surfaces applied over the last period.

        When the solve fails (a NaN or a failed QP), the warm start (the
        previous plan) is the usual culprit, after a fast manoeuvre, so the
        solve is retried at once from a cold start; only if that fails too is
        the last command held."""
        t0 = time.perf_counter()
        status, X_aug, U = self._solve_from_guess(state, segment, u_prev)
        if status is None and self._X is not None:
            self.reset()
            status, X_aug, U = self._solve_from_guess(state, segment, u_prev)
        solve_time = time.perf_counter() - t0
        c, solver = self.config, self.solver
        if status is None:
            self.reset()
            U = np.tile(np.asarray(u_prev, dtype=float), (c.N, 1))
            return MPCSolution(surfaces=U[0].copy(), controls=U, states=np.tile(state, (c.N + 1, 1)),
                               segments=np.full(c.N, segment), cost=float("nan"), nit=0,
                               success=False, solve_time=solve_time)  # fmt: skip
        self._X, self._U = X_aug[:, :12], U
        return MPCSolution(
            surfaces=U[0].copy(),
            controls=U,
            states=self._X,
            segments=self.path.track(self._X[None, 1:, 0:2], segment)[0][0],
            cost=float(solver.get_cost()),
            nit=int(solver.get_stats("sqp_iter")),
            success=status == 0,
            solve_time=solve_time,
        )
