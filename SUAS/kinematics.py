"""
Atmosphere, rotations and velocity/angle conversions.

Python ports of matlab/stdatmo.m (density only), RotationMatrix321.m,
TransformFromBodyToInertial.m, TransformFromInertialToBody.m,
AirRelativeVelocityVectorToWindAngles.m,
WindAnglestoAirRelativeVelocityVector.m and FlightPathAnglesFromState.m.

Frames follow the MATLAB code: NED inertial frame, 3-2-1 Euler angles
[phi, theta, psi], body frame x forward / y right / z down.
"""

import numpy as np


def air_density(altitude: float) -> float:
    """1976 Standard Atmosphere density (kg/m^3) at geopotential altitude (m).

    Troposphere and lower stratosphere only (valid to 20 km) — the part of
    stdatmo.m a small UAS ever sees.
    """
    if altitude <= 11000.0:
        T = 288.15 - 0.0065 * altitude
        return 1.225 * (T / 288.15) ** 4.255876
    return 0.36392 * np.exp(-(altitude - 11000.0) / 6341.62)


def rotation_321(phi: float, theta: float, psi: float) -> np.ndarray:
    """Inertial-to-body rotation matrix for 3-2-1 Euler angles."""
    cph, sph = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cps, sps = np.cos(psi), np.sin(psi)
    return np.array(
        [
            [cth * cps, cth * sps, -sth],
            [sph * sth * cps - cph * sps, sph * sth * sps + cph * cps, sph * cth],
            [cph * sth * cps + sph * sps, cph * sth * sps - sph * cps, cph * cth],
        ]
    )


def inertial_to_body(vector_inertial: np.ndarray, euler: np.ndarray) -> np.ndarray:
    return rotation_321(*euler) @ vector_inertial


def body_to_inertial(vector_body: np.ndarray, euler: np.ndarray) -> np.ndarray:
    return rotation_321(*euler).T @ vector_body


def wind_angles(velocity_body_air: np.ndarray) -> tuple[float, float, float]:
    """(Va, beta, alpha) from the air-relative body-frame velocity [u, v, w].

    Uses atan2 for alpha where the MATLAB uses atan(w/u), so the result
    stays correct for u <= 0.
    """
    u, v, w = velocity_body_air
    Va = float(np.sqrt(u * u + v * v + w * w))
    beta = float(np.arcsin(min(max(v / Va, -1.0), 1.0))) if Va > 0 else 0.0
    alpha = float(np.arctan2(w, u))
    return Va, beta, alpha


def air_relative_velocity(Va: float, beta: float, alpha: float) -> np.ndarray:
    """Body-frame air-relative velocity [u, v, w] from (Va, beta, alpha)."""
    return Va * np.array(
        [np.cos(alpha) * np.cos(beta), np.sin(beta), np.sin(alpha) * np.cos(beta)]
    )


def flight_path_angles(state: np.ndarray) -> tuple[float, float, float]:
    """(Vg, chi, gamma): ground speed, course and flight-path angle.

    gamma is positive climbing. FlightPathAnglesFromState.m takes
    asin(+v_down / Vg), which has the opposite sign in NED.
    """
    v_ned = body_to_inertial(state[6:9], state[3:6])
    Vg = float(np.linalg.norm(v_ned))
    chi = float(np.arctan2(v_ned[1], v_ned[0]))
    gamma = float(np.arcsin(np.clip(-v_ned[2] / Vg, -1.0, 1.0))) if Vg > 0 else 0.0
    return Vg, chi, gamma
