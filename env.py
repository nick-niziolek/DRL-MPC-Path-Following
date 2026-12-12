"""
Path-following environment on the SUAS model, for reinforcement learning.

Gym-style (reset / step) without the gym dependency. The plant is the full
SUAS from config.yaml, started in trim; the action is the surface vector
[de, da, dr, dt] scaled so the surface limits map to [-1, 1], held for one
control period. Paths are lists of (north, east) tuples, tracked with
path_utils exactly as the MPC notebook does.

Observation (path-relative, so a policy is independent of where the path is
and which way it points; each entry roughly unit scale):

    0   signed cross-track offset from the current segment (right +)
    1   distance left to the end of the current segment
    2,3 sin / cos of the course error to the segment direction
    4   turn angle at the next waypoint (0 on the last segment)
    5   length of the next segment
    6   turn angle at the waypoint after
    7   airspeed - trim airspeed
    8,9 angle of attack, sideslip
    10,11 bank, pitch
    12-14 body rates p, q, r
    15  altitude error
    16  climb rate
    17-20 previous action

Reward per step: progress along the path, nothing else to trade it against.

    r = w_progress * v_progress / speed_scale
        - corridor_cost                                  soft corridor (below)
        - w_du * |a - a_prev|^2                          optional smoothness (default off)

with v_progress = (s - s_prev) / dt the speed along the path: s is the arc
length along the path of the aircraft's closest point on its current segment.
Over a flight the progress terms add up to the distance covered along the
path, so with discounting the reward asks for that distance as soon as
possible: the least time. A corner cut is credited in full. Past the
corner's bisector the next segment is the closer one, the tracked segment
switches, and s jumps forward by the distance the cut saved. (The ground
speed along the current segment's direction would not credit it: cutting
points the velocity off the segment, and the jump is never paid.)

How closely to fly the path is a constraint, not a reward term: the aircraft
should stay inside a corridor around it,

    d    <= corridor_width    (d = path_utils.distance_along_segment to the current segment)
    |dh| <= corridor_height   (dh = altitude - reference altitude)

Inside the corridor every position is equally good, so the fastest way
through it (cutting corners, within the limit) is what the reward asks for.
Leaving it is not a crash; it costs, per step,

    corridor_cost = w_corridor * (e_d + e_h) + w_corridor_quad * (e_d^2 + e_h^2)

with e_d = max(d - corridor_width, 0) and e_h = max(|dh| - corridor_height, 0)
how far outside the aircraft is. The linear term is an exact penalty (as an
L1 soft constraint in an MPC): at 10 per m, more than any corner cut can
gain, so the optimum stays inside the corridor wherever it can, and a brief,
shallow excursion costs many steps' worth of progress. The penalty steers
the aircraft back without the cliff of an episode-ending limit, and the
small quadratic term and the lost_excursion cut-off keep its size bounded. info["corridor_cost"] reports the term on its own, for
learners that treat it as a constraint cost. A flight more than
lost_excursion outside is cut short (truncated, like the time limit, so a
learner bootstraps its value rather than seeing an end to the penalty).

Leaving the flight envelope (too slow, or banked or pitched too far) ends the
episode with -crash_penalty, set above the value of flying on (about
w_progress * v / speed_scale / (1 - gamma)) so crashing never pays. Bank and
pitch are hard limits only: no reward term acts short of them. Passing the
final waypoint or max_time truncates the episode.
"""

from dataclasses import dataclass

import numpy as np

import path_utils as pu
from run import make_suas, make_trim
from SUAS import flight_path_angles

OBS_NAMES = (
    "cross_track",
    "segment_left",
    "sin_course_err",
    "cos_course_err",
    "turn_next",
    "next_length",
    "turn_after",
    "airspeed",
    "alpha",
    "beta",
    "phi",
    "theta",
    "p",
    "q",
    "r",
    "alt_error",
    "climb_rate",
    "prev_de",
    "prev_da",
    "prev_dr",
    "prev_dt",
)
OBS_DIM = len(OBS_NAMES)
ACT_DIM = 4


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def random_path(
    rng: np.random.Generator,
    n_segments: int = 8,
    first_leg: tuple[float, float] = (250.0, 400.0),
    leg: tuple[float, float] = (150.0, 400.0),
    max_turn: float = np.radians(90.0),
    start: tuple[float, float] = (0.0, 0.0),
    heading: float = 0.0,
) -> list[tuple[float, float]]:
    """Waypoints of a random path from `start`, first leg along `heading`
    (rad from north), each later leg turning uniformly within +-max_turn."""
    path = [tuple(map(float, start))]
    psi = heading
    for i in range(n_segments):
        if i > 0:
            psi += rng.uniform(-max_turn, max_turn)
        length = rng.uniform(*(first_leg if i == 0 else leg))
        n, e = path[-1]
        path.append((n + length * np.cos(psi), e + length * np.sin(psi)))
    return path


@dataclass
class EnvConfig:
    dt: float = 0.1  # control period (s)
    max_time: float = 300.0  # s; episodes are truncated after this
    # Reward: progress along the path, per speed_scale of speed along it
    w_progress: float = 1.0
    speed_scale: float = 20.0  # m/s
    # Optional smoothness: penalty on |a - a_prev|^2 (normalised surfaces)
    w_du: float = 0.0
    # Corridor around the path (soft): penalties per m and per m^2 outside it,
    # per step; a flight more than lost_excursion outside is cut short
    corridor_width: float = 50.0  # m, distance to the path
    corridor_height: float = 10.0  # m, |altitude - reference|
    w_corridor: float = 10.0
    w_corridor_quad: float = 1.0
    lost_excursion: float = 10.0  # m
    # Flight envelope; leaving it also ends the episode
    min_airspeed: float = 12.0  # m/s
    max_abs_bank: float = np.radians(80.0)
    max_abs_pitch: float = np.radians(60.0)
    crash_penalty: float = 300.0
    # Initial condition: uniform lateral offset (m) and heading error (rad)
    # from the first segment, up to these magnitudes
    init_offset: float = 0.0
    init_heading: float = 0.0


class PathFollowingEnv:
    def __init__(self, config: dict, env_config: EnvConfig | None = None):
        self.config = config
        self.cfg = env_config if env_config is not None else EnvConfig()
        self.trim = make_trim(config)
        self.params = self.trim[0]
        lo, hi = self.params.surface_bounds
        self.u_mid, self.u_half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        self.u_trim = self.trim[1].surfaces
        self.Va_trim = self.trim[1].Va
        self.h_ref = config["initial"]["altitude"]
        self.uas = None
        self.path = None

    # Actions are the surfaces scaled so the limits map to [-1, 1]
    def action_to_surfaces(self, a: np.ndarray) -> np.ndarray:
        return self.u_mid + self.u_half * np.clip(a, -1.0, 1.0)

    def surfaces_to_action(self, u: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(u) - self.u_mid) / self.u_half, -1.0, 1.0)

    def reset(self, path, rng: np.random.Generator | None = None) -> np.ndarray:
        """Start in trim on the first segment (randomly offset per
        init_offset / init_heading) and return the first observation."""
        c = self.cfg
        rng = rng if rng is not None else np.random.default_rng()
        self.path = [tuple(map(float, p)) for p in path]
        self.segments = pu.get_path_segments(self.path)
        self.pts = np.array(self.path)
        ab = np.diff(self.pts, axis=0)
        self.seg_len = np.linalg.norm(ab, axis=1)
        self.seg_start = np.cumsum(self.seg_len) - self.seg_len  # arc length at each segment's start
        self.seg_tangent = ab / self.seg_len[:, None]
        self.seg_heading = np.arctan2(self.seg_tangent[:, 1], self.seg_tangent[:, 0])

        offset = rng.uniform(-c.init_offset, c.init_offset)
        t0 = self.seg_tangent[0]
        north, east = self.pts[0] + offset * np.array([-t0[1], t0[0]])
        heading = self.seg_heading[0] + rng.uniform(-c.init_heading, c.init_heading)
        self.uas = make_suas(
            self.config, self.trim, north=north, east=east, heading=heading
        )
        self.uas.integration_dt = self.config["simulation"]["integration_dt"]

        self.segment = self.segments[0]
        self.seg_idx = 0
        self.s = self.progress()
        self.prev_action = self.surfaces_to_action(self.uas.surfaces)
        return self.observe()

    @property
    def time(self) -> float:
        return self.uas.time

    def progress(self) -> float:
        """Arc length along the path of the aircraft's closest point on its
        current segment."""
        i = self.seg_idx
        along = (self.uas.position[:2] - self.pts[i]) @ self.seg_tangent[i]
        return float(self.seg_start[i] + np.clip(along, 0.0, self.seg_len[i]))

    def observe(self) -> np.ndarray:
        i = self.seg_idx
        x = self.uas.state
        t = self.seg_tangent[i]
        rel = x[0:2] - self.pts[i]
        along = rel @ t
        Va, beta, alpha = self.uas.air_data
        Vg, chi, gamma = flight_path_angles(x)
        last = len(self.seg_len) - 1
        turn_next = (
            _wrap(self.seg_heading[i + 1] - self.seg_heading[i]) if i < last else 0.0
        )
        next_len = self.seg_len[i + 1] if i < last else 400.0
        turn_after = (
            _wrap(self.seg_heading[i + 2] - self.seg_heading[i + 1])
            if i < last - 1
            else 0.0
        )
        course_err = _wrap(chi - self.seg_heading[i])
        obs = np.array(
            [
                np.clip((rel @ np.array([-t[1], t[0]])) / 20.0, -5, 5),
                np.clip((self.seg_len[i] - along) / 200.0, -1, 3),
                np.sin(course_err),
                np.cos(course_err),
                turn_next / np.pi,
                min(next_len, 400.0) / 200.0,
                turn_after / np.pi,
                (Va - self.Va_trim) / 5.0,
                alpha / 0.2,
                beta / 0.1,
                x[3] / 0.8,
                x[4] / 0.3,
                x[9],
                x[10],
                x[11],
                np.clip((-x[2] - self.h_ref) / 10.0, -10, 10),
                Vg * np.sin(gamma) / 5.0,
            ]
        )
        return np.concatenate([obs, self.prev_action])

    def step(self, action: np.ndarray):
        """Apply normalised `action` for one control period.

        Returns (obs, reward, terminated, truncated, info): terminated means
        the aircraft left the flight envelope (no bootstrapping past it),
        truncated that the path or the time ran out, or the flight was lost
        (info["lost"]: more than lost_excursion outside the corridor).
        """
        c = self.cfg
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.uas.step(self.action_to_surfaces(a), c.dt)

        pos = tuple(self.uas.position[:2])
        self.segment = pu.next_segment(pos, self.segment, self.path)
        self.seg_idx = self.segments.index(self.segment)
        i = self.seg_idx

        x = self.uas.state
        s = self.progress()
        v_progress = (s - self.s) / c.dt  # speed along the path (jumps forward at a segment switch)
        self.s = s
        d = pu.distance_along_segment(pos, self.segment)
        dh = -x[2] - self.h_ref
        Va = self.uas.airspeed
        du = a - self.prev_action
        e_d = max(d - c.corridor_width, 0.0)
        e_h = max(abs(dh) - c.corridor_height, 0.0)
        corridor_cost = c.w_corridor * (e_d + e_h) + c.w_corridor_quad * (e_d**2 + e_h**2)
        reward = (
            c.w_progress * v_progress / c.speed_scale
            - corridor_cost
            - c.w_du * float(du @ du)
        )
        self.prev_action = a

        crashed = (
            Va < c.min_airspeed
            or abs(x[3]) > c.max_abs_bank
            or abs(x[4]) > c.max_abs_pitch
        )
        if crashed:
            reward -= c.crash_penalty
        rel_end = np.asarray(pos) - self.pts[-2]
        finished = (
            i == len(self.seg_len) - 1
            and rel_end @ self.seg_tangent[-1] >= self.seg_len[-1]
        )
        lost = max(e_d, e_h) > c.lost_excursion
        truncated = not crashed and (finished or lost or self.uas.time >= c.max_time - 1e-9)
        info = {
            "distance": d,
            "v_progress": v_progress,
            "alt_error": dh,
            "airspeed": Va,
            "segment": i,
            "corridor_cost": corridor_cost,
            "crashed": crashed,
            "lost": lost and not crashed,
            "finished": finished,
        }
        return self.observe(), float(reward), crashed, truncated, info
