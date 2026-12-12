"""
Batched SUAS dynamics: dynamics.aircraft_eom and the kinematics helpers for
B aircraft at once, sharing one airframe and one wind.

    X  (B, 12)  states   [pn, pe, pd, phi, theta, psi, u, v, w, p, q, r]
    U  (B, 4)   surfaces [de, da, dr, dt]

Same equations, term for term, as the scalar code: the results agree with
dynamics.aircraft_eom / rk4_step / SUAS.step to rounding (checked in
tests/test_vectorised.py). One call costs about as much as a handful of
scalar calls whatever B is, so stepping many aircraft together is what
makes vectorised environments fast.
"""

import math

import numpy as np

from .aircraft import AircraftParameters


def air_density(altitude: np.ndarray) -> np.ndarray:
    """kinematics.air_density, elementwise."""
    altitude = np.asarray(altitude, dtype=float)
    T = 288.15 - 0.0065 * np.minimum(altitude, 11000.0)
    return np.where(
        altitude <= 11000.0,
        1.225 * (T / 288.15) ** 4.255876,
        0.36392 * np.exp(-(altitude - 11000.0) / 6341.62),
    )


def _rotation(phi, theta, psi):
    """Rows of the inertial-to-body rotation (kinematics.rotation_321) as
    nine arrays, plus the sines and cosines."""
    cph, sph = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cps, sps = np.cos(psi), np.sin(psi)
    R = (
        (cth * cps, cth * sps, -sth),
        (sph * sth * cps - cph * sps, sph * sth * sps + cph * cps, sph * cth),
        (cph * sth * cps + sph * sps, cph * sth * sps - sph * cps, cph * cth),
    )
    return R, (cph, sph, cth, sth)


def _body_wind(R, wind):
    """R @ wind for each row: the inertial wind resolved in the body frame."""
    wn, we, wd = (float(w) for w in wind)
    return tuple(r[0] * wn + r[1] * we + r[2] * wd for r in R)


def wind_angles(X: np.ndarray, wind) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Va, beta, alpha), each (B,): SUAS.air_data for every row of X."""
    R, _ = _rotation(X[:, 3], X[:, 4], X[:, 5])
    bw = _body_wind(R, wind)
    ua, va, wa = X[:, 6] - bw[0], X[:, 7] - bw[1], X[:, 8] - bw[2]
    Va = np.sqrt(ua * ua + va * va + wa * wa)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.where(Va > 0, np.arcsin(np.clip(va / Va, -1.0, 1.0)), 0.0)
    return Va, beta, np.arctan2(wa, ua)


def velocity_ned(X: np.ndarray) -> np.ndarray:
    """(B, 3) inertial velocity in NED (SUAS.velocity_ned)."""
    R, _ = _rotation(X[:, 3], X[:, 4], X[:, 5])
    u, v, w = X[:, 6], X[:, 7], X[:, 8]
    return np.stack([R[0][j] * u + R[1][j] * v + R[2][j] * w for j in range(3)], axis=1)


def flight_path_angles(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Vg, chi, gamma), each (B,): kinematics.flight_path_angles per row."""
    v = velocity_ned(X)
    Vg = np.linalg.norm(v, axis=1)
    chi = np.arctan2(v[:, 1], v[:, 0])
    with np.errstate(invalid="ignore", divide="ignore"):
        gamma = np.where(Vg > 0, np.arcsin(np.clip(-v[:, 2] / Vg, -1.0, 1.0)), 0.0)
    return Vg, chi, gamma


def aircraft_eom(X: np.ndarray, U: np.ndarray, wind, P: AircraftParameters) -> np.ndarray:
    """(B, 12) state derivatives: dynamics.aircraft_eom for every row."""
    phi, theta = X[:, 3], X[:, 4]
    u, v, w = X[:, 6], X[:, 7], X[:, 8]
    p, q, r = X[:, 9], X[:, 10], X[:, 11]
    de, da, dr, dt = U[:, 0], U[:, 1], U[:, 2], U[:, 3]

    R, (cph, sph, cth, _) = _rotation(phi, theta, X[:, 5])
    bw = _body_wind(R, wind)
    ua, va, wa = u - bw[0], v - bw[1], w - bw[2]
    Va2 = ua * ua + va * va + wa * wa
    Va = np.sqrt(Va2)
    beta = np.arcsin(np.clip(va / Va, -1.0, 1.0))
    alpha = np.arctan2(wa, ua)

    density = air_density(-X[:, 2])
    QS = 0.5 * density * Va2 * P.S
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
    ca, sa = np.cos(alpha), np.sin(alpha)
    CX = -CD * ca + CL * sa
    CZ = -CD * sa - CL * ca

    mg = P.m * P.g
    Fx = QS * (CX + CT) + R[0][2] * mg
    Fy = QS * CY + R[1][2] * mg
    Fz = QS * CZ + R[2][2] * mg
    L, M, N = QS * P.b * Cl, QS * P.c * Cm, QS * P.b * Cn

    tth = np.tan(theta)
    sq_cr = sph * q + cph * r
    gam = P.inertia_terms
    out = np.empty_like(X)
    out[:, 0] = R[0][0] * u + R[1][0] * v + R[2][0] * w
    out[:, 1] = R[0][1] * u + R[1][1] * v + R[2][1] * w
    out[:, 2] = R[0][2] * u + R[1][2] * v + R[2][2] * w
    out[:, 3] = p + sq_cr * tth
    out[:, 4] = cph * q - sph * r
    out[:, 5] = sq_cr / cth
    out[:, 6] = r * v - q * w + Fx / P.m
    out[:, 7] = p * w - r * u + Fy / P.m
    out[:, 8] = q * u - p * v + Fz / P.m
    out[:, 9] = gam[0] * p * q - gam[1] * q * r + gam[2] * L + gam[3] * N
    out[:, 10] = gam[4] * p * r - gam[5] * (p * p - r * r) + M / P.Iy
    out[:, 11] = gam[6] * p * q - gam[0] * q * r + gam[3] * L + gam[7] * N
    return out


def rk4_step(X: np.ndarray, U: np.ndarray, wind, P: AircraftParameters, h: float) -> np.ndarray:
    """dynamics.rk4_step for every row."""
    k1 = aircraft_eom(X, U, wind, P)
    k2 = aircraft_eom(X + 0.5 * h * k1, U, wind, P)
    k3 = aircraft_eom(X + 0.5 * h * k2, U, wind, P)
    k4 = aircraft_eom(X + h * k3, U, wind, P)
    return X + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate(X: np.ndarray, U: np.ndarray, wind, P: AircraftParameters, dt: float, max_h: float) -> np.ndarray:
    """Hold U for dt with ceil(dt / max_h) equal RK4 steps: SUAS.step with
    integration_dt = max_h, for every row."""
    n = max(1, math.ceil(dt / max_h - 1e-9))
    h = dt / n
    X = np.asarray(X, dtype=float)
    U = np.asarray(U, dtype=float)
    for _ in range(n):
        X = rk4_step(X, U, wind, P, h)
    return X
