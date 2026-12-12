"""
SUAS — nonlinear 12-state fixed-wing aircraft model.

Python port of the dynamics in matlab/: Ttwistor parameters, body-frame
forces and moments, rigid-body equations of motion, straight-and-level and
coordinated-turn trim, and the linear state-space models. No autopilot or
guidance is included — the input is the raw control-surface vector, for an
external controller (MPC, DDPG, ...) to drive.

    state    = [pn, pe, pd, phi, theta, psi, u, v, w, p, q, r]   (NED)
    surfaces = [de, da, dr, dt]

Quickstart
----------
    from SUAS import SUAS, ttwistor, trim_straight_level

    params = ttwistor()
    trim = trim_straight_level(params, Va=18.0, altitude=1805.0)
    uas = SUAS.from_trim(trim, params=params, heading=0.0)
    x = uas.step(trim.surfaces, dt=0.1)          # next 12-state
    A, B = uas.linearize()                       # 12x12, 12x4 Jacobians

Public API
----------
SUAS                     — vehicle: state, wind, RK4 step(surfaces, dt)
AircraftParameters       — airframe geometry, mass, inertia, aero coefficients
ttwistor                 — CU Ttwistor UAS parameter set, as in ttwistor.m
ttwistor_corr            — the same with its AVL control derivatives converted
                           from per degree to per radian (use this one)
aircraft_eom             — xdot = f(x, u, wind, params)
rk4_step                 — one fixed-step RK4 step of aircraft_eom
linearize                — finite-difference (A, B) about any (x, u)
aircraft_forces_and_moments / aero_forces_and_moments
Trim, trim_straight_level, trim_coordinated
linear_ss_straight_level — analytic decoupled lon/lat models about trim
kinematics helpers       — air_density, rotation_321, body_to_inertial,
                           inertial_to_body, wind_angles,
                           air_relative_velocity, flight_path_angles
"""

from .aircraft import AircraftParameters, ttwistor, ttwistor_corr
from .dynamics import (
    N_STATES,
    N_SURFACES,
    STATE_NAMES,
    SURFACE_NAMES,
    aero_forces_and_moments,
    aircraft_eom,
    aircraft_forces_and_moments,
    linearize,
    rk4_step,
)
from .kinematics import (
    air_density,
    air_relative_velocity,
    body_to_inertial,
    flight_path_angles,
    inertial_to_body,
    rotation_321,
    wind_angles,
)
from .suas import SUAS
from .trim import Trim, linear_ss_straight_level, trim_coordinated, trim_straight_level

__all__ = [
    "SUAS",
    "AircraftParameters",
    "ttwistor",
    "ttwistor_corr",
    "N_STATES",
    "N_SURFACES",
    "STATE_NAMES",
    "SURFACE_NAMES",
    "aero_forces_and_moments",
    "aircraft_forces_and_moments",
    "aircraft_eom",
    "rk4_step",
    "linearize",
    "Trim",
    "trim_straight_level",
    "trim_coordinated",
    "linear_ss_straight_level",
    "air_density",
    "air_relative_velocity",
    "body_to_inertial",
    "flight_path_angles",
    "inertial_to_body",
    "rotation_321",
    "wind_angles",
]
