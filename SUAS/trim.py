"""
Trim solutions and linear state-space models.

Python port of matlab/FindTrimStraightLevel.m, StraightLevelCost.m,
ConvertTrimDefStraightLevel.m, FindTrimCoordinated.m, CoordinatedCost.m,
ConvertTrimDefCoordinated.m and LinearSSStraightLevel.m.

The MATLAB minimises the norm of the force/moment imbalance with fmincon;
here the imbalance vector itself goes to scipy least_squares, with the
same initial guesses and bounds.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .aircraft import AircraftParameters
from .dynamics import aero_forces_and_moments, aircraft_forces_and_moments
from .kinematics import air_density, air_relative_velocity, rotation_321, wind_angles


@dataclass(frozen=True, eq=False)
class Trim:
    """A trim condition: the 12-state and [de, da, dr, dt] that hold it.

    state is at the origin (pn = pe = 0) heading north (psi = 0) at
    altitude; SUAS.from_trim moves it to any position and heading.
    radius is inf for straight flight, positive for a right turn.
    """

    Va: float
    gamma: float
    altitude: float
    radius: float
    state: np.ndarray
    surfaces: np.ndarray
    residual: float  # norm of the imbalance at the solution

    @property
    def alpha(self) -> float:
        return wind_angles(self.state[6:9])[2]


def _straight_level(Va, gamma, altitude, x):
    """ConvertTrimDefStraightLevel.m — x = [alpha, de, dt]."""
    alpha, de, dt = x
    state = np.zeros(12)
    state[2] = -altitude
    state[4] = alpha + gamma
    state[6:9] = air_relative_velocity(Va, 0.0, alpha)
    return state, np.array([de, 0.0, 0.0, dt])


def trim_straight_level(
    params: AircraftParameters, Va: float, altitude: float, gamma: float = 0.0
) -> Trim:
    """Wings-level trim at airspeed Va (m/s), altitude (m) and flight-path
    angle gamma (rad, positive climbing) — FindTrimStraightLevel.m."""
    density = air_density(altitude)

    def residual(x):
        state, surfaces = _straight_level(Va, gamma, altitude, x)
        force, moment = aircraft_forces_and_moments(
            state, surfaces, np.zeros(3), density, params
        )
        return np.concatenate([force, moment])

    sol = least_squares(
        residual,
        x0=[0.0, 0.0, 0.1],
        bounds=([-np.pi / 2, -np.pi / 2, 0.0], [np.pi / 2, np.pi / 2, 1.0]),
        xtol=1e-12,
        ftol=1e-12,
    )
    state, surfaces = _straight_level(Va, gamma, altitude, sol.x)
    return Trim(
        Va, gamma, altitude, np.inf, state, surfaces, float(np.linalg.norm(sol.fun))
    )


def _coordinated(Va, gamma, altitude, radius, x):
    """ConvertTrimDefCoordinated.m — x = [alpha, de, dt, phi, beta, da, dr]."""
    alpha, de, dt, phi, beta, da, dr = x
    state = np.zeros(12)
    state[2] = -altitude
    state[3] = phi
    state[4] = alpha + gamma
    state[6:9] = air_relative_velocity(Va, beta, alpha)
    theta = state[4]
    course_rate = Va / radius
    state[9:12] = course_rate * np.array(
        [-np.sin(theta), np.sin(phi) * np.cos(theta), np.cos(phi) * np.cos(theta)]
    )
    return state, np.array([de, da, dr, dt])


def trim_coordinated(
    params: AircraftParameters,
    Va: float,
    altitude: float,
    radius: float,
    gamma: float = 0.0,
) -> Trim:
    """Coordinated (zero side-force) constant-radius turn trim —
    FindTrimCoordinated.m. radius (m) > 0 turns right, < 0 turns left."""
    density = air_density(altitude)

    def residual(x):
        state, surfaces = _coordinated(Va, gamma, altitude, radius, x)
        force, moment = aircraft_forces_and_moments(
            state, surfaces, np.zeros(3), density, params
        )
        aero_force, _ = aero_forces_and_moments(
            state, surfaces, np.zeros(3), density, params
        )
        a_des = rotation_321(*state[3:6]) @ np.array([0.0, Va * Va / radius, 0.0])
        return np.concatenate([force - params.m * a_des, moment, aero_force[1:2]])

    lb = -np.pi / 4 * np.ones(7)
    ub = np.pi / 4 * np.ones(7)
    lb[2], ub[2] = 0.0, 1.0
    x0 = np.zeros(7)
    x0[2] = 0.01
    sol = least_squares(residual, x0=x0, bounds=(lb, ub), xtol=1e-12, ftol=1e-12)
    state, surfaces = _coordinated(Va, gamma, altitude, radius, sol.x)
    return Trim(
        Va, gamma, altitude, radius, state, surfaces, float(np.linalg.norm(sol.fun))
    )


def linear_ss_straight_level(
    trim: Trim, params: AircraftParameters
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decoupled analytic linear models about a straight-and-level trim —
    LinearSSStraightLevel.m.

    Returns (A_lon, B_lon, A_lat, B_lat):
        longitudinal  x = [u, alpha, q, theta, h],    u = [de, dt]
        lateral       x = [beta, p, r, phi, psi],     u = [da, dr]
    as deviations from trim. For the full coupled 12-state Jacobian about
    any operating point use dynamics.linearize.
    """
    pa = params
    state, control = trim.state, trim.surfaces
    Va, beta, alpha = wind_angles(state[6:9])
    rho = air_density(-state[2])
    S, c, b, m, g = pa.S, pa.c, pa.b, pa.m, pa.g
    phi, theta = state[3], state[4]
    u, v, w = state[6:9]
    p, q, r = state[9:12]
    de, da, dr, dt = control
    ga = pa.inertia_terms
    uw = np.sqrt(u * u + w * w)

    # Lateral
    Yv = (
        rho * S * b * v / 4 / m / Va * (pa.CYp * p + pa.CYr * r)
        + rho * S * v / m * (pa.CY0 + pa.CYbeta * beta + pa.CYda * da + pa.CYdr * dr)
        + rho * S * pa.CYbeta / 2 / m * uw
    )
    Yp = w + rho * Va * S * b / 4 / m * pa.CYp
    Yr = -u + rho * Va * S * b / 4 / m * pa.CYr
    Yda = rho * Va**2 * S / 2 / m * pa.CYda
    Ydr = rho * Va**2 * S / 2 / m * pa.CYdr
    Lv = (
        rho * S * b**2 * v / 4 / Va * (pa.Cpp * p + pa.Cpr * r)
        + rho * S * b * v * (pa.Cp0 + pa.Cpbeta * beta + pa.Cpda * da + pa.Cpdr * dr)
        + rho * S * b * pa.Cpbeta / 2 * uw
    )
    Lp = ga[0] * q + rho * Va * S * b**2 / 4 * pa.Cpp
    Lr = -ga[1] * q + rho * Va * S * b**2 / 4 * pa.Cpr
    Lda = rho * Va**2 * S * b / 2 * pa.Cpda
    Ldr = rho * Va**2 * S * b / 2 * pa.Cpdr
    Nv = (
        rho * S * b**2 * v / 4 / Va * (pa.Crp * p + pa.Crr * r)
        + rho * S * b * v * (pa.Cr0 + pa.Crbeta * beta + pa.Crda * da + pa.Crdr * dr)
        + rho * S * b * pa.Crbeta / 2 * uw
    )
    Np = ga[6] * q + rho * Va * S * b**2 / 4 * pa.Crp
    Nr = -ga[0] * q + rho * Va * S * b**2 / 4 * pa.Crr
    Nda = rho * Va**2 * S * b / 2 * pa.Crda
    Ndr = rho * Va**2 * S * b / 2 * pa.Crdr

    cph, sph = np.cos(phi), np.sin(phi)
    tth, sec = np.tan(theta), 1.0 / np.cos(theta)
    Vcb = Va * np.cos(beta)
    A_lat = np.array(
        [
            [Yv, Yp / Vcb, Yr / Vcb, g * np.cos(theta) * cph / Vcb, 0],
            [Lv * Vcb, Lp, Lr, 0, 0],
            [Nv * Vcb, Np, Nr, 0, 0],
            [0, 1, cph * tth, q * cph * tth - r * sph * tth, 0],
            [0, 0, cph * sec, p * cph * sec - r * sph * sec, 0],
        ]
    )
    B_lat = np.array(
        [
            [Yda / Vcb, Ydr / Vcb],
            [Lda, Ldr],
            [Nda, Ndr],
            [0, 0],
            [0, 0],
        ]
    )

    # Longitudinal
    q_hat = c / 2 / Va * q
    CL = pa.CL0 + pa.CLalpha * alpha + pa.CLq * q_hat + pa.CLde * de
    CD = pa.CDmin + pa.K * (CL - pa.CLmin) ** 2
    ca, sa = np.cos(alpha), np.sin(alpha)
    CX = -CD * ca + CL * sa
    CZ = -CD * sa - CL * ca
    CDCL = 2 * pa.K * (CL - pa.CLmin)
    CDalpha = CDCL * pa.CLalpha
    CDq = CDCL * pa.CLq
    CDde = CDCL * pa.CLde
    CXalpha = -CDalpha * ca + CD * sa + pa.CLalpha * sa + CL * ca
    CXq = -CDq * ca + pa.CLq * sa
    CXde = -CDde * ca + pa.CLde * sa
    CZalpha = -CDalpha * sa - CD * ca - pa.CLalpha * ca + CL * sa
    CZq = -CDq * sa - pa.CLq * ca
    CZde = -CDde * sa - pa.CLde * ca
    Cm_static = pa.Cm0 + pa.Cmalpha * alpha + pa.Cmde * de
    prop = rho * pa.Sprop * pa.Cprop * dt / m

    Xu = (
        u * rho * S / m * CX
        - rho * S * w * CXalpha / 2 / m
        + rho * S * c * CXq * u * q / 4 / m / Va
        + prop * (pa.kmotor * u / Va * (1 - 2 * dt) + 2 * u * (dt - 1))
    )
    Xw = (
        -q
        + w * rho * S / m * CX
        + rho * S * c * CXq * w * q / 4 / m / Va
        + rho * S * CXalpha * u / 2 / m
        + prop * (pa.kmotor * w / Va * (1 - 2 * dt) + 2 * w * (dt - 1))
    )
    Xq = -w + rho * Va * S * CXq * c / 4 / m
    Xde = rho * Va**2 * S * CXde / 2 / m
    Xdt = (
        rho * pa.Sprop * pa.Cprop / m
        * (Va * (pa.kmotor - Va) + 2 * dt * (pa.kmotor - Va) ** 2)
    )  # fmt: skip
    Zu = (
        q
        + u * rho * S / m * CZ
        - rho * S * CZalpha * w / 2 / m
        + u * rho * S * CZq * c * q / 4 / m / Va
    )
    Zw = (
        w * rho * S / m * CZ
        + rho * S * CZalpha * u / 2 / m
        + rho * w * S * c * CZq * q / 4 / m / Va
    )
    Zq = u + rho * Va * S * CZq * c / 4 / m
    Zde = rho * Va**2 * S * CZde / 2 / m
    Mu = (
        u * rho * S * c / pa.Iy * Cm_static
        - rho * S * c * pa.Cmalpha * w / 2 / pa.Iy
        + rho * S * c**2 * pa.Cmq * q * u / 4 / pa.Iy / Va
    )
    Mw = (
        w * rho * S * c / pa.Iy * Cm_static
        + rho * S * c * pa.Cmalpha * u / 2 / pa.Iy
        + rho * S * c**2 * pa.Cmq * q * w / 4 / pa.Iy / Va
    )
    Mq = rho * Va * S * c**2 * pa.Cmq / 4 / pa.Iy
    Mde = rho * Va**2 * S * c * pa.Cmde / 2 / pa.Iy

    Vca = Va * ca
    cth, sth = np.cos(theta), np.sin(theta)
    A_lon = np.array(
        [
            [Xu, Xw * Vca, Xq, -g * cth, 0],
            [Zu / Vca, Zw, Zq / Vca, -g * sth / Vca, 0],
            [Mu, Mw * Vca, Mq, 0, 0],
            [0, 0, 1, 0, 0],
            [sth, -Va * cth * ca, 0, u * cth + w * sth, 0],
        ]
    )
    B_lon = np.array(
        [
            [Xde, Xdt],
            [Zde / Vca, 0],
            [Mde, 0],
            [0, 0],
            [0, 0],
        ]
    )
    return A_lon, B_lon, A_lat, B_lat
