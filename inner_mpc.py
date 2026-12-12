"""
Inner-loop MPC for the SUAS: turn rate, climb rate and airspeed. The
autopilot of the SAC + MPC framework in mpc_sac.py.

Where MPC.PathFollowingMPC plans along the path, this MPC knows nothing
about it. It drives the raw surfaces [de, da, dr, dt] so that the aircraft
holds a setpoint

    s = [turn_rate_ref, climb_rate_ref, Va_ref]   rad/s, m/s, m/s

over a short horizon, coordinated (sideslip -> 0), within a soft bank
limit, with roll damping and smooth surface moves. A learned policy chooses
s from the state and the path. These are guidance quantities rather than
attitudes: the bank and pitch that realise a turn or a climb depend on the
airspeed and on the angle of attack the turn needs, and the MPC works them
out from the model instead of leaving the policy to anticipate them.

    turn rate   psi_dot = (q sin(phi) + r cos(phi)) / cos(theta)   (heading rate)
    climb rate  h_dot   = -(R^T v)_down                            (inertial)

Stage cost (nonlinear least squares, as in MPC.py):

    l_k = w_turn  * (psi_dot_k - turn_rate_ref)^2 / turn_scale^2
        + w_climb * (h_dot_k - climb_rate_ref)^2 / climb_scale^2
        + w_va    * (Va_k - Va_ref)^2 / va_scale^2
        + w_roll_rate * p_k^2 + w_beta * beta_k^2
        + w_u     * |(u_k - u_trim) / u_half|^2   (throttle: w_u_throttle)
        + w_du    * |(u_k - u_{k-1}) / u_half|^2
        + w_bank  * max(|phi_k| - max_bank, 0)^2   (soft bound)

and the first three, times w_terminal, at the end of the horizon. Only the
roll rate is damped: a steady turn needs yaw and pitch rates, which a
penalty on them would fight. Optimisation state [x (12), u_prev (4)],
control u (4), stage parameters p = s (the same at every stage). Dynamics:
the CasADi copy of aircraft_eom (MPC.aircraft_eom_casadi), RK4 with the
surfaces held over each interval. SQP-RTI, Gauss-Newton, HPIPM.
"""

import contextlib
import io
import os
import time
from dataclasses import dataclass
import warnings

import casadi as ca
import numpy as np
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver

from MPC import aircraft_eom_casadi, rotation_321_casadi
from SUAS import AircraftParameters
from SUAS import batched as vb

N_SETPOINT = 3
SETPOINT_NAMES = ("turn_rate_ref", "climb_rate_ref", "Va_ref")


@dataclass
class InnerLoopMPCConfig:
    dt: float = 0.1  # shooting interval (s); also the re-solve period
    N: int = 15  # intervals; horizon N * dt
    substeps: int = 2  # RK4 steps per interval (roll mode: |lambda h| < 2.8)
    w_turn: float = 1.0
    w_climb: float = 1.0
    w_va: float = 0.5
    w_roll_rate: float = 0.3
    # Heavy: heading rate answers the rudder faster than the bank, so a
    # lighter weight lets the MPC turn flat (skidding, ~9 deg sideslip)
    w_beta: float = 400.0
    w_u: float = 0.01  # control surfaces
    # Throttle effort. Zero: pulling the throttle toward its trim value leaves
    # the airspeed settling below its setpoint, by more the faster it flies
    w_u_throttle: float = 0.0
    w_du: float = 1.0
    w_terminal: float = 2.0
    # rad/s. A tighter scale tracks turn-rate steps faster but leaves the
    # loop fragile to setpoints that lead or lag the aircraft
    turn_scale: float = np.radians(10.0)
    climb_scale: float = 1.0  # m/s
    va_scale: float = 2.0  # m/s
    max_bank: float = np.radians(45.0)  # soft bound
    w_bank: float = 50.0
    nlp_solver_type: str = "SQP_RTI"  # or "SQP"
    sqp_max_iter: int = 20  # SQP only
    qp_solver: str = "PARTIAL_CONDENSING_HPIPM"
    code_export_directory: str = "acados_build/inner"

    @property
    def horizon(self) -> float:
        return self.N * self.dt


@dataclass
class InnerLoopSolution:
    surfaces: np.ndarray  # (4,) command to apply now
    controls: np.ndarray  # (N, 4)
    states: np.ndarray  # (N+1, 12)
    success: bool
    solve_time: float  # s


def turn_climb_rates(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(heading rate psi_dot, climb rate h_dot) for each row of X (B, 12):
    the quantities InnerLoopMPC tracks."""
    phi, theta = X[:, 3], X[:, 4]
    q, r = X[:, 10], X[:, 11]
    turn = (q * np.sin(phi) + r * np.cos(phi)) / np.cos(theta)
    return turn, -vb.velocity_ned(X)[:, 2]


class InnerLoopMPC:
    """Receding-horizon turn-rate / climb-rate / airspeed tracker on the raw
    surfaces.

    Parameters
    ----------
    params : AircraftParameters of the prediction model
    trim_surfaces : (4,) reference for the control-effort term and the
        first initial guess
    wind : NED wind of the prediction model (m/s)
    config : InnerLoopMPCConfig
    """

    def __init__(
        self,
        params: AircraftParameters,
        trim_surfaces: np.ndarray,
        wind: np.ndarray = (0.0, 0.0, 0.0),
        config: InnerLoopMPCConfig | None = None,
    ):
        self.params = params
        self.config = config if config is not None else InnerLoopMPCConfig()
        self.wind = np.asarray(wind, dtype=float)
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
        p = ca.SX.sym("p", N_SETPOINT)

        h = c.dt / c.substeps
        xk = x
        for _ in range(c.substeps):
            k1 = aircraft_eom_casadi(xk, u, self.wind, P)
            k2 = aircraft_eom_casadi(xk + 0.5 * h * k1, u, self.wind, P)
            k3 = aircraft_eom_casadi(xk + 0.5 * h * k2, u, self.wind, P)
            k4 = aircraft_eom_casadi(xk + h * k3, u, self.wind, P)
            xk = xk + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

        phi, theta = x[3], x[4]
        R = rotation_321_casadi(phi, theta, x[5])
        v_air = x[6:9] - R @ ca.DM(self.wind)
        Va = ca.norm_2(v_air)
        beta = ca.asin(v_air[1] / Va)
        turn = (x[10] * ca.sin(phi) + x[11] * ca.cos(phi)) / ca.cos(theta)
        climb = -(R.T @ x[6:9])[2]
        y_track = ca.vertcat(
            (turn - p[0]) / c.turn_scale,
            (climb - p[1]) / c.climb_scale,
            (Va - p[2]) / c.va_scale,
        )
        y = ca.vertcat(y_track, x[9], beta, u / u_half, (u - u_prev) / u_half)

        model = AcadosModel()
        model.name = "suas_inner_loop"
        model.x = ca.vertcat(x, u_prev)
        model.u = u
        model.p = p
        model.disc_dyn_expr = ca.vertcat(xk, u)
        model.cost_y_expr = y
        model.cost_y_expr_e = y_track

        ocp = AcadosOcp()
        ocp.model = model
        ocp.solver_options.N_horizon = c.N
        ocp.solver_options.tf = c.horizon
        ocp.parameter_values = np.zeros(N_SETPOINT)

        w_track = [c.w_turn, c.w_climb, c.w_va]
        ocp.cost.cost_type = "NONLINEAR_LS"
        ocp.cost.cost_type_e = "NONLINEAR_LS"
        ocp.cost.W = np.diag(w_track + [c.w_roll_rate, c.w_beta] + [c.w_u] * 3 + [c.w_u_throttle] + [c.w_du] * 4)
        ocp.cost.W_e = c.w_terminal * np.diag(w_track)
        ocp.cost.yref = np.concatenate([np.zeros(5), self.u_trim / u_half, np.zeros(4)])
        ocp.cost.yref_e = np.zeros(3)

        ocp.constraints.x0 = np.zeros(16)
        ocp.constraints.idxbu = np.arange(4)
        ocp.constraints.lbu = lo
        ocp.constraints.ubu = hi
        # Soft bank limit (as in MPC.py)
        ocp.constraints.idxbx = np.array([3])
        ocp.constraints.lbx = np.array([-c.max_bank])
        ocp.constraints.ubx = np.array([c.max_bank])
        ocp.constraints.idxsbx = np.array([0])
        ocp.cost.zl = ocp.cost.zu = np.zeros(1)
        ocp.cost.Zl = ocp.cost.Zu = np.array([c.w_bank])

        opts = ocp.solver_options
        opts.integrator_type = "DISCRETE"
        opts.hessian_approx = "GAUSS_NEWTON"
        opts.qp_solver = c.qp_solver
        opts.nlp_solver_type = c.nlp_solver_type
        opts.nlp_solver_max_iter = c.sqp_max_iter
        opts.print_level = 0

        ocp.code_gen_options.code_export_directory = os.path.abspath(c.code_export_directory)
        ocp.code_gen_options.json_file = f"{model.name}.json"
        # As in MPC.py: reuse the compiled solver when the OCP hashes the same
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Attribute .* not in dictionary")
            return AcadosOcpSolver(ocp, generate=False, build=False, verbose=False)

    def reset(self) -> None:
        """Forget the warm start; the next solve starts from a rollout with
        u_prev held."""
        self._X = None
        self._U = None

    def _initial_guess(self, x0: np.ndarray, u_prev: np.ndarray):
        c = self.config
        if self._X is None:
            U = np.tile(u_prev, (c.N, 1))
            X = np.empty((c.N + 1, 12))
            X[0] = x0
            for k in range(c.N):
                X[k + 1] = vb.integrate(X[k : k + 1], U[k : k + 1], self.wind, self.params,
                                        c.dt, c.dt / c.substeps)[0]  # fmt: skip
            return X, U
        # Previous solution shifted one interval, last interval repeated
        X = np.vstack([self._X[1:], self._X[-1:]])
        U = np.vstack([self._U[1:], self._U[-1:]])
        X[0] = x0
        return X, U

    def solve(self, state: np.ndarray, u_prev: np.ndarray, setpoint: np.ndarray) -> InnerLoopSolution:
        """Optimise the horizon from `state`, given the surfaces applied
        over the last period and the setpoint [turn rate, climb rate, Va]."""
        c, solver = self.config, self.solver
        state = np.asarray(state, dtype=float)
        u_prev = np.asarray(u_prev, dtype=float)
        X, U = self._initial_guess(state, u_prev)
        x0 = np.concatenate([state, u_prev])

        t0 = time.perf_counter()
        solver.set(0, "lbx", x0)
        solver.set(0, "ubx", x0)
        u_before = np.vstack([u_prev[None], U])  # u_prev of each stage
        solver.set_flat("x", np.hstack([X, u_before]).ravel())
        solver.set_flat("u", U.ravel())
        solver.set_flat("p", np.tile(np.asarray(setpoint, dtype=float), c.N + 1))
        status = solver.solve()
        X_aug = solver.get_flat("x").reshape(c.N + 1, 16)
        U = solver.get_flat("u").reshape(c.N, 4)
        solve_time = time.perf_counter() - t0
        if not (np.all(np.isfinite(U)) and np.all(np.isfinite(X_aug))):
            # A failed QP can leave NaNs: hold the last command, restart cold
            solver.reset()
            self.reset()
            U = np.tile(u_prev, (c.N, 1))
            return InnerLoopSolution(surfaces=u_prev.copy(), controls=U, states=np.tile(state, (c.N + 1, 1)),
                                     success=False, solve_time=solve_time)  # fmt: skip
        self._X, self._U = X_aug[:, :12], U
        return InnerLoopSolution(
            surfaces=U[0].copy(),
            controls=U,
            states=self._X,
            success=status == 0,
            solve_time=solve_time,
        )
