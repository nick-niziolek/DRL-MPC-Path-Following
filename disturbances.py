"""
Plant/model mismatch for the SUAS path-following MPC, and a closed-loop
runner that measures it.

The MPC (MPC.PathFollowingMPC) predicts with the airframe parameters and the
constant wind it was built with. A Scenario is the *plant* it actually flies:
its own AircraftParameters (e.g. perturbed aero coefficients) and its own wind.
Whatever the plant does that the prediction model doesn't is a disturbance the
MPC sees only through feedback, one control period late.

run_closed_loop logs that disturbance directly: each step, the measured next
state minus the next state the MPC's model predicts for the same state and
command (integrated exactly like the plant, so it is zero when the models
match). This one-step model error is the signal a learned residual (e.g. SAC)
has to compensate.

    from disturbances import Scenario, perturb_aero, wind_from, make_plant, run_closed_loop

    plant_params, factors = perturb_aero(ttwistor_corr(), rel=0.1, rng=0)
    sc = Scenario("mismatch", plant_params, wind_from(3.0, from_deg=300))
    uas = make_plant(sc, config, PATH)
    log = run_closed_loop(uas, mpc, PATH, dt=0.25, max_time=120)
    metrics = summarize(log, PATH, h_ref)
"""

import time
from dataclasses import dataclass, field

import numpy as np

import path_utils as pu
from SUAS import (
    SUAS,
    AircraftParameters,
    body_to_inertial,
    rk4_step,
    rotation_321,
    trim_straight_level,
    wind_angles,
)

# Nondimensional aerodynamic coefficients — every AircraftParameters field
# that enters the aero force/moment model, excluding geometry, mass, inertia,
# propulsion and the zero-valued symmetric terms (CY0, Cl0, Cn0).
AERO_COEFFS = (
    "CDmin", "CLmin", "K",
    "CL0", "Cm0",
    "CLalpha", "Cmalpha", "CLq", "Cmq",
    "CYbeta", "Clbeta", "Cnbeta",
    "CYp", "Clp", "Cnp",
    "CYr", "Clr", "Cnr",
    "CLde", "Cmde",
    "CYda", "Clda", "Cnda",
    "CYdr", "Cldr", "Cndr",
)  # fmt: skip


def perturb_aero(
    params: AircraftParameters,
    rel: float = 0.1,
    rng: np.random.Generator | int | None = None,
    coeffs: tuple[str, ...] = AERO_COEFFS,
) -> tuple[AircraftParameters, dict[str, float]]:
    """Copy of params with each of `coeffs` scaled by an independent factor
    drawn uniformly from [1 - rel, 1 + rel]. Returns (params, factors)."""
    rng = np.random.default_rng(rng)
    factors = {k: float(1.0 + rng.uniform(-rel, rel)) for k in coeffs}
    perturbed = params.with_overrides(
        **{k: getattr(params, k) * f for k, f in factors.items()},
        name=f"{params.name} (perturbed)",
    )
    return perturbed, factors


def wind_from(speed: float, from_deg: float, down: float = 0.0) -> np.ndarray:
    """NED wind vector (m/s) for a horizontal wind of `speed` blowing FROM
    compass direction `from_deg` (0 = from the north, 90 = from the east),
    plus a vertical component `down` (positive = downdraft)."""
    a = np.radians(from_deg)
    return np.array([-speed * np.cos(a), -speed * np.sin(a), down])


@dataclass(eq=False)
class Scenario:
    """The plant the MPC flies: true airframe parameters and true wind."""

    name: str
    params: AircraftParameters
    wind: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        self.wind = np.asarray(self.wind, dtype=float)


def make_plant(scenario: Scenario, config: dict, path) -> SUAS:
    """The scenario's SUAS at the first waypoint, heading along the first
    segment, in straight-and-level trim *of its own airframe* at the
    configured speed and altitude, with its airspeed vector held in the
    scenario wind (SUAS.from_trim). Starting in the plant's own trim keeps
    the initial-condition transient out of the comparison: the MPC's
    nominal trim, which it uses as its effort reference, is what is wrong.
    """
    init, sim = config["initial"], config["simulation"]
    trim = trim_straight_level(
        scenario.params,
        Va=init["speed"],
        altitude=init["altitude"],
        gamma=np.radians(init["flight_path_angle"]),
    )
    if trim.residual > 1e-6:
        raise RuntimeError(
            f"{scenario.name}: plant trim did not converge (residual {trim.residual:.1e})"
        )
    p0, p1 = np.asarray(path[0], float), np.asarray(path[1], float)
    heading = float(np.arctan2(*(p1 - p0)[::-1]))
    return SUAS.from_trim(
        trim,
        position=[p0[0], p0[1], -init["altitude"]],
        heading=heading,
        params=scenario.params,
        wind=scenario.wind,
        integration_dt=sim["integration_dt"],
        clip_surfaces=config["aircraft"]["clip_surfaces"],
    )


def model_prediction(
    state: np.ndarray,
    surfaces: np.ndarray,
    params: AircraftParameters,
    wind: np.ndarray,
    dt: float,
    integration_dt: float,
) -> np.ndarray:
    """State after holding `surfaces` for dt under (params, wind), integrated
    with the same RK4 sub-steps as SUAS.step."""
    n = max(1, int(np.ceil(dt / integration_dt - 1e-9)))
    h = dt / n
    x = np.array(state, dtype=float)
    for _ in range(n):
        x = rk4_step(x, surfaces, wind, params, h)
    return x


@dataclass
class Envelope:
    """Stop the run (outcome 'envelope') if the aircraft leaves these limits —
    the PathFollowingEnv crash limits."""

    max_cross_track: float = 60.0  # m
    max_alt_error: float = 50.0  # m
    min_airspeed: float = 12.0  # m/s
    max_abs_bank: float = np.radians(80.0)
    max_abs_pitch: float = np.radians(60.0)


def run_closed_loop(
    uas: SUAS,
    mpc,
    path,
    dt: float,
    max_time: float,
    h_ref: float | None = None,
    envelope: Envelope | None = None,
    keep_plan_every: int = 20,
    verbose: bool = True,
) -> dict:
    """Fly `path` with `mpc` on the plant `uas` until the final waypoint is
    passed, max_time runs out, or the aircraft leaves `envelope`.

    Each step: update the segment with path_utils.next_segment, solve from the
    measured state, apply the first command for dt, and record the one-step
    model error x_measured - x_predicted, where x_predicted integrates the
    MPC's own model (mpc.params, mpc.wind) from the same state and command.

    Returns a dict of arrays: t (K+1), state (K+1, 12), surfaces (K, 4),
    segment, solve_time, success, cost (K), wind (K+1, 3) — the plant wind,
    model_error (K, 12), plans (list of (N+1, 12) predictions every
    keep_plan_every steps), and outcome ('finished' | 'time' | 'envelope').
    """
    env = envelope if envelope is not None else Envelope()
    h_ref = uas.altitude if h_ref is None else h_ref
    path = [tuple(map(float, p)) for p in path]
    segments = pu.get_path_segments(path)
    seg = segments[0]
    end_a, end_b = np.asarray(path[-2]), np.asarray(path[-1])
    u_prev = uas.surfaces.copy()
    mpc.reset()

    log = {
        "t": [uas.time], "state": [uas.state.copy()], "wind": [uas.wind.copy()],
        "surfaces": [], "segment": [], "solve_time": [], "success": [], "cost": [],
        "model_error": [],
    }  # fmt: skip
    plans = []
    outcome = "time"
    wall0 = time.perf_counter()
    while uas.time < max_time - 1e-9:
        seg = pu.next_segment(tuple(uas.position[:2]), seg, path)
        i = segments.index(seg)
        x0 = uas.state.copy()
        sol = mpc.solve(x0, i, u_prev)
        if len(log["cost"]) % keep_plan_every == 0:
            plans.append(sol.states)
        x_pred = model_prediction(
            x0, sol.surfaces, mpc.params, mpc.wind, dt, uas.integration_dt
        )
        uas.step(sol.surfaces, dt)
        u_prev = sol.surfaces

        log["t"].append(uas.time)
        log["state"].append(uas.state.copy())
        log["wind"].append(uas.wind.copy())
        log["surfaces"].append(sol.surfaces)
        log["segment"].append(i)
        log["solve_time"].append(sol.solve_time)
        log["success"].append(sol.success)
        log["cost"].append(sol.cost)
        log["model_error"].append(uas.state - x_pred)

        x = uas.state
        ab = end_b - end_a
        if i == len(segments) - 1 and np.dot(x[0:2] - end_a, ab) >= np.dot(ab, ab):
            outcome = "finished"
            break
        if (
            not np.all(np.isfinite(x))
            or pu.distance_along_segment(tuple(x[0:2]), seg) > env.max_cross_track
            or abs(-x[2] - h_ref) > env.max_alt_error
            or uas.airspeed < env.min_airspeed
            or abs(x[3]) > env.max_abs_bank
            or abs(x[4]) > env.max_abs_pitch
        ):
            outcome = "envelope"
            break
    if verbose:
        print(
            f"{outcome}: {uas.time:.1f} s simulated in "
            f"{time.perf_counter() - wall0:.1f} s wall"
        )
    out = {k: np.array(v) for k, v in log.items()}
    out["plans"] = plans
    out["outcome"] = outcome
    return out


def evaluate(log: dict, path, h_ref: float) -> dict:
    """Time series from a run_closed_loop log: cross-track distance and
    along-path ground speed (path_utils tracking of the flown trajectory),
    airspeed in the plant wind, altitude error, and segment switch times."""
    path = [tuple(map(float, p)) for p in path]
    segments = pu.get_path_segments(path)
    pts = np.array(path)
    tangent = np.diff(pts, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)

    states, t = log["state"], log["t"]
    traj = [tuple(p) for p in states[:, 0:2]]
    seg_idx = np.array(
        [segments.index(s) for s in pu.trajectory_segments(segments[0], traj, path)]
    )
    v_ned = np.array([body_to_inertial(x[6:9], x[3:6]) for x in states[1:]])
    airspeed = np.array(
        [
            wind_angles(x[6:9] - rotation_321(*x[3:6]) @ w)[0]
            for x, w in zip(states[1:], log["wind"][1:])
        ]
    )
    return {
        "t": t,
        "states": states,
        "cross_track": np.array(pu.trajectory_distance_to_path(segments[0], traj, path)),
        "v_along": np.sum(v_ned[:, 0:2] * tangent[seg_idx], axis=1),
        "airspeed": airspeed,
        "alt_error": -states[:, 2] - h_ref,
        "switch_times": t[1:][np.flatnonzero(np.diff(seg_idx)) + 1],
    }


def summarize(log: dict, path, h_ref: float) -> dict:
    """Scalar metrics of a run_closed_loop log."""
    r = evaluate(log, path, h_ref)
    me = log["model_error"]
    st = log["solve_time"]
    return {
        "outcome": log["outcome"],
        "flight time (s)": float(r["t"][-1]),
        "along-path speed (m/s)": float(r["v_along"].mean()),
        "RMS cross-track (m)": float(np.sqrt(np.mean(r["cross_track"] ** 2))),
        "max cross-track (m)": float(r["cross_track"].max()),
        "RMS altitude error (m)": float(np.sqrt(np.mean(r["alt_error"] ** 2))),
        "max |altitude error| (m)": float(np.abs(r["alt_error"]).max()),
        "max bank (deg)": float(np.degrees(np.abs(r["states"][:, 3]).max())),
        "RMS 1-step pos. error (m)": float(np.sqrt(np.mean(np.sum(me[:, 0:3] ** 2, 1)))),
        "RMS 1-step vel. error (m/s)": float(np.sqrt(np.mean(np.sum(me[:, 6:9] ** 2, 1)))),
        "mean solve (ms)": float(st.mean() * 1e3),
        "max solve (ms)": float(st.max() * 1e3),
        "failed solves": int(np.sum(~log["success"])),
    }
