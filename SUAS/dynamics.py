"""
12-state nonlinear rigid-body fixed-wing dynamics.

Python port of matlab/AeroForcesAndMoments_BodyState_WindCoeffs.m,
AircraftForcesAndMoments.m and AircraftEOM.m, plus a fixed-step RK4
integrator and a finite-difference Jacobian for MPC.

    state    = [pn, pe, pd, phi, theta, psi, u, v, w, p, q, r]
               NED inertial position, 3-2-1 Euler angles, inertial velocity
               resolved in the body frame, body angular rates.
    surfaces = [de, da, dr, dt]
               elevator, aileron, rudder (rad), throttle (0..1).
    wind     = NED inertial wind (m/s).
"""

import numpy as np

from .aircraft import AircraftParameters
from .kinematics import air_density, rotation_321, wind_angles

STATE_NAMES = ("pn", "pe", "pd", "phi", "theta", "psi", "u", "v", "w", "p", "q", "r")
SURFACE_NAMES = ("de", "da", "dr", "dt")
N_STATES = len(STATE_NAMES)
N_SURFACES = len(SURFACE_NAMES)


def aero_forces_and_moments(
    state: np.ndarray,
    surfaces: np.ndarray,
    wind_ned: np.ndarray,
    density: float,
    params: AircraftParameters,
) -> tuple[np.ndarray, np.ndarray]:
    """Body-frame aerodynamic + thrust force [X, Y, Z] and moment [L, M, N]."""
    R = rotation_321(*state[3:6])
    return _aero(state, R, surfaces, wind_ned, density, params)


def _aero(state, R, surfaces, wind_ned, density, params):
    """aero_forces_and_moments with the inertial-to-body rotation R supplied."""
    P = params
    de, da, dr, dt = surfaces
    Va, beta, alpha = wind_angles(state[6:9] - R @ wind_ned)
    p, q, r = state[9:12]

    Q = 0.5 * density * Va * Va
    p_hat = P.b / (2 * Va) * p
    q_hat = P.c / (2 * Va) * q
    r_hat = P.b / (2 * Va) * r

    CL = P.CL0 + P.CLalpha * alpha + P.CLq * q_hat + P.CLde * de
    CD = P.CDmin + P.K * (CL - P.CLmin) ** 2
    CT = (
        2 * P.Sprop / P.S * P.Cprop * dt / (Va * Va)
        * (Va + dt * (P.kmotor - Va)) * (P.kmotor - Va)
    )  # fmt: skip
    CY = P.CYbeta * beta + P.CYp * p_hat + P.CYr * r_hat + P.CYda * da + P.CYdr * dr
    Cl = P.Clbeta * beta + P.Clp * p_hat + P.Clr * r_hat + P.Clda * da + P.Cldr * dr
    Cm = P.Cm0 + P.Cmalpha * alpha + P.Cmq * q_hat + P.Cmde * de
    Cn = P.Cnbeta * beta + P.Cnp * p_hat + P.Cnr * r_hat + P.Cnda * da + P.Cndr * dr
    CX = -CD * np.cos(alpha) + CL * np.sin(alpha)
    CZ = -CD * np.sin(alpha) - CL * np.cos(alpha)

    QS = Q * P.S
    force = QS * np.array([CX + CT, CY, CZ])
    moment = QS * np.array([P.b * Cl, P.c * Cm, P.b * Cn])
    return force, moment


def aircraft_forces_and_moments(
    state: np.ndarray,
    surfaces: np.ndarray,
    wind_ned: np.ndarray,
    density: float,
    params: AircraftParameters,
) -> tuple[np.ndarray, np.ndarray]:
    """Total body-frame force (aero + thrust + gravity) and moment."""
    R = rotation_321(*state[3:6])
    force, moment = _aero(state, R, surfaces, wind_ned, density, params)
    return force + R[:, 2] * (params.m * params.g), moment


def aircraft_eom(
    state: np.ndarray,
    surfaces: np.ndarray,
    wind_ned: np.ndarray,
    params: AircraftParameters,
) -> np.ndarray:
    """Time derivative of the 12-element state (AircraftEOM.m)."""
    density = air_density(-state[2])
    phi, theta, psi = state[3:6]
    u, v, w = state[6:9]
    p, q, r = state[9:12]

    R = rotation_321(phi, theta, psi)
    force, moment = _aero(state, R, surfaces, wind_ned, density, params)
    force = force + R[:, 2] * (params.m * params.g)

    pos_dot = R.T @ state[6:9]

    sph, cph, tth, cth = np.sin(phi), np.cos(phi), np.tan(theta), np.cos(theta)
    euler_dot = np.array(
        [
            p + (sph * q + cph * r) * tth,
            cph * q - sph * r,
            (sph * q + cph * r) / cth,
        ]
    )

    vel_dot = np.array([r * v - q * w, p * w - r * u, q * u - p * v]) + force / params.m

    gam = params.inertia_terms
    L, M, N = moment
    rate_dot = np.array(
        [
            gam[0] * p * q - gam[1] * q * r + gam[2] * L + gam[3] * N,
            gam[4] * p * r - gam[5] * (p * p - r * r) + M / params.Iy,
            gam[6] * p * q - gam[0] * q * r + gam[3] * L + gam[7] * N,
        ]
    )
    return np.concatenate([pos_dot, euler_dot, vel_dot, rate_dot])


def rk4_step(
    state: np.ndarray,
    surfaces: np.ndarray,
    wind_ned: np.ndarray,
    params: AircraftParameters,
    dt: float,
) -> np.ndarray:
    """One fixed-step RK4 integration of aircraft_eom with held surfaces."""

    def f(x):
        return aircraft_eom(x, surfaces, wind_ned, params)

    k1 = f(state)
    k2 = f(state + 0.5 * dt * k1)
    k3 = f(state + 0.5 * dt * k2)
    k4 = f(state + dt * k3)
    return state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def linearize(
    state: np.ndarray,
    surfaces: np.ndarray,
    wind_ned: np.ndarray,
    params: AircraftParameters,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous-time Jacobians A = df/dx (12x12), B = df/du (12x4) of
    aircraft_eom about (state, surfaces), by central differences.

    The full coupled model, valid about any operating point — unlike
    trim.linear_ss_straight_level, which gives the decoupled analytic
    longitudinal/lateral models about straight-and-level trim only.
    """
    state = np.asarray(state, dtype=float)
    surfaces = np.asarray(surfaces, dtype=float)

    def jac(f, x0):
        cols = []
        for i in range(x0.size):
            h = eps * max(1.0, abs(x0[i]))
            dx = np.zeros_like(x0)
            dx[i] = h
            cols.append((f(x0 + dx) - f(x0 - dx)) / (2 * h))
        return np.column_stack(cols)

    A = jac(lambda x: aircraft_eom(x, surfaces, wind_ned, params), state)
    B = jac(lambda u: aircraft_eom(state, u, wind_ned, params), surfaces)
    return A, B
