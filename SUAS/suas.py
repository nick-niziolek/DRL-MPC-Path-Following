"""
SUAS — 12-state fixed-wing vehicle driven directly by its control surfaces.

Holds the state, wind and airframe, and integrates dynamics.aircraft_eom
with fixed-step RK4. There is no autopilot: the control input is the raw
surface vector [de, da, dr, dt], so an external controller (MPC, DDPG, ...)
closes every loop.
"""

import numpy as np

from .aircraft import AircraftParameters, ttwistor
from .dynamics import N_STATES, aircraft_eom, linearize, rk4_step
from .kinematics import body_to_inertial, flight_path_angles, rotation_321, wind_angles
from .trim import Trim


class SUAS:
    """Fixed-wing UAS with the full nonlinear 12-state rigid-body model.

    Attributes
    ----------
    state : np.ndarray, shape (12,)
        [pn, pe, pd, phi, theta, psi, u, v, w, p, q, r] — NED position (m),
        3-2-1 Euler angles (rad), body-frame inertial velocity (m/s), body
        rates (rad/s).
    surfaces : np.ndarray, shape (4,)
        Last applied [de, da, dr, dt].
    wind : np.ndarray, shape (3,)
        Constant NED inertial wind (m/s); may be reassigned between steps.
    params : AircraftParameters
    integration_dt : float
        RK4 sub-step (s); step(dt) takes ceil(dt / integration_dt) sub-steps.
    clip_surfaces : bool
        Clip commands to params.surface_bounds before applying them. Off by
        default, as in AircraftEOM.m — the limits there live in the
        autopilot. (With ttwistor(), whose control derivatives are 57x too
        weak, the straight-and-level trim elevator is only inside ±20 deg
        for roughly 19.5-22.5 m/s; use ttwistor_corr().)
    time : float
        Simulated time (s) since construction / reset.
    """

    def __init__(
        self,
        params: AircraftParameters | None = None,
        state: np.ndarray | None = None,
        surfaces: np.ndarray | None = None,
        wind: np.ndarray = (0.0, 0.0, 0.0),
        integration_dt: float = 0.01,
        clip_surfaces: bool = False,
        id=None,
    ):
        self.id = id
        self.clip_surfaces = clip_surfaces
        self.params = params if params is not None else ttwistor()
        self.wind = np.asarray(wind, dtype=float)
        self.integration_dt = float(integration_dt)
        self.reset(
            np.zeros(N_STATES) if state is None else state,
            np.zeros(4) if surfaces is None else surfaces,
        )

    @classmethod
    def from_trim(
        cls,
        trim: Trim,
        position: np.ndarray | None = None,
        heading: float = 0.0,
        params: AircraftParameters | None = None,
        wind: np.ndarray = (0.0, 0.0, 0.0),
        **kwargs,
    ) -> "SUAS":
        """Start in a trim condition at NED `position` (default: origin at
        the trim altitude) with heading psi. The trim is solved in still
        air, so the wind is added to the body velocity to keep the trim
        airspeed vector."""
        state = trim.state.copy()
        if position is not None:
            state[0:3] = position
        state[5] = heading
        wind = np.asarray(wind, dtype=float)
        state[6:9] += rotation_321(*state[3:6]) @ wind
        return cls(
            params=params,
            state=state,
            surfaces=trim.surfaces,
            wind=wind,
            **kwargs,
        )

    def reset(self, state: np.ndarray, surfaces: np.ndarray | None = None) -> None:
        self.state = np.array(state, dtype=float)
        if surfaces is not None:
            self.surfaces = self._apply(surfaces)
        self.time = 0.0

    # ------------------------------------------------------------------
    # Dynamics
    # ------------------------------------------------------------------

    def saturate(self, surfaces: np.ndarray) -> np.ndarray:
        """Clip [de, da, dr, dt] to params.surface_bounds."""
        lo, hi = self.params.surface_bounds
        return np.clip(np.asarray(surfaces, dtype=float), lo, hi)

    def _apply(self, surfaces: np.ndarray) -> np.ndarray:
        if self.clip_surfaces:
            return self.saturate(surfaces)
        return np.array(surfaces, dtype=float)

    def step(self, surfaces: np.ndarray, dt: float) -> np.ndarray:
        """Hold `surfaces` for dt seconds; return the new state."""
        self.surfaces = self._apply(surfaces)
        n = max(1, int(np.ceil(dt / self.integration_dt - 1e-9)))
        h = dt / n
        for _ in range(n):
            self.state = rk4_step(self.state, self.surfaces, self.wind, self.params, h)
        self.time += dt
        return self.state.copy()

    def derivatives(
        self, state: np.ndarray | None = None, surfaces: np.ndarray | None = None
    ) -> np.ndarray:
        """xdot = f(x, u); defaults to the current state and surfaces."""
        return aircraft_eom(
            self.state if state is None else np.asarray(state, dtype=float),
            self.surfaces if surfaces is None else np.asarray(surfaces, dtype=float),
            self.wind,
            self.params,
        )

    def linearize(
        self, state: np.ndarray | None = None, surfaces: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Continuous-time (A, B) about (state, surfaces); defaults to the
        current state and surfaces. See dynamics.linearize."""
        return linearize(
            self.state if state is None else state,
            self.surfaces if surfaces is None else surfaces,
            self.wind,
            self.params,
        )

    # ------------------------------------------------------------------
    # State views
    # ------------------------------------------------------------------

    @property
    def position(self) -> np.ndarray:
        """NED position [pn, pe, pd] (m)."""
        return self.state[0:3].copy()

    @property
    def altitude(self) -> float:
        return float(-self.state[2])

    @property
    def euler(self) -> np.ndarray:
        """[phi, theta, psi] (rad)."""
        return self.state[3:6].copy()

    @property
    def velocity_body(self) -> np.ndarray:
        """Inertial velocity in the body frame [u, v, w] (m/s)."""
        return self.state[6:9].copy()

    @property
    def velocity_ned(self) -> np.ndarray:
        """Inertial velocity in the NED frame (m/s)."""
        return body_to_inertial(self.state[6:9], self.state[3:6])

    @property
    def rates(self) -> np.ndarray:
        """Body angular rates [p, q, r] (rad/s)."""
        return self.state[9:12].copy()

    @property
    def air_data(self) -> tuple[float, float, float]:
        """(Va, beta, alpha) — airspeed, sideslip, angle of attack."""
        R = rotation_321(*self.state[3:6])
        return wind_angles(self.state[6:9] - R @ self.wind)

    @property
    def airspeed(self) -> float:
        return self.air_data[0]

    @property
    def flight_path(self) -> tuple[float, float, float]:
        """(Vg, chi, gamma) — ground speed, course, flight-path angle."""
        return flight_path_angles(self.state)
