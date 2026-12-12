"""
Four ways to fly the SUAS along a waypoint path, on a plant that may differ
from the model the controllers were designed with:

    MPC        PathFollowingMPC re-solved every 1 / mpc_hz s; its first
               command is held in between (zero-order hold).
    MPC + SAC  the same slow MPC, plus a SAC policy that adds a bounded
               correction to the held MPC command every 1 / sac_hz s
               (vec_env.VecResidualEnv). SAC learns the correction only.
    SAC + MPC  a SAC policy choosing setpoints [turn rate, climb rate,
               airspeed] from the state and the path every 1 / sac_hz s,
               and a short-horizon inner-loop MPC
               (inner_mpc.InnerLoopMPC) turning them into surface
               commands (vec_env.VecSetpointEnv). SAC is the guidance loop,
               the MPC the autopilot.
    SAC        a SAC policy commanding the surfaces directly every
               1 / sac_hz s (vec_env.VecPathEnv).

Two Scenarios (disturbances.Scenario: airframe parameters + wind) describe
the problem:

    believed   what the controllers are designed with: every MPC's
               prediction model, and the plant the demonstrations are
               flown on;
    actual     the plant flown in the loop (evaluation and online
               training).

When they are equal the model is known; otherwise it is mismatched.

Expert data
-----------
The expert is the path MPC re-solved at the SAC rate (ResolvingMPC): what
the MPC would command if it could run as fast as the policy. Demonstrations
fly the *believed* plant on random paths, with correlated (AR(1)) noise on
the executed action so the data include recoveries (DART-style):

  joint     the MPC + SAC loop (slow MPC held) with the expert alongside.
            The executed command is the expert's plus noise, limited to the
            correction authority around the held slow command, so each step
            is a valid transition for both MPC + SAC (action = executed
            correction, label = expert correction = expert command - held
            command) and SAC (action = executed surfaces, label = expert
            surfaces).
  setpoint  the SAC + MPC loop. The label is the expert's planned
            turn and climb rates setpoint_lead seconds ahead (averaged
            over setpoint_window) and its airspeed airspeed_lead seconds
            ahead; the executed
            setpoint is that plus noise, and the inner-loop MPC flies it.

Training
--------
Each learned agent is cloned from its demonstrations (BC), its critics
pretrained on them, then trained online on the actual plant for a few
hundred thousand steps on a vectorised environment (n_envs aircraft at once)
with SAC.train_online. Workers rebuild their own solvers from a picklable
Setup plus Scenarios; the main process compiles every solver first.
"""

import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from multiprocessing import get_context

import numpy as np

from inner_mpc import InnerLoopMPC, InnerLoopMPCConfig
from disturbances import Scenario
from env import ACT_DIM, EnvConfig, random_path
from MPC import MPCConfig, PathFollowingMPC
from vec_env import (
    SP_DIM,
    ExpertMPCs,
    VecPathEnv,
    VecResidualEnv,
    VecSetpointEnv,
    rollout,
    trim_for,
)

AGENTS = ("residual", "setpoint", "sac")  # the learned controllers
CONTROLLERS = ("mpc", "mpc_fast", "cascade") + AGENTS
_DUMMY_PATH = [(0.0, 0.0), (1000.0, 0.0)]


# ----------------------------------------------------------------------
# MPC re-solved faster than its shooting interval (the expert)
# ----------------------------------------------------------------------


class ResolvingMPC(PathFollowingMPC):
    """PathFollowingMPC re-solved every `period` s, shorter than its
    shooting interval config.dt. The warm start is the previous solution
    shifted by period (linear interpolation between shooting nodes) rather
    than by a whole interval."""

    def __init__(self, *args, period: float, **kwargs):
        self.period = float(period)
        super().__init__(*args, **kwargs)

    def _initial_guess(self, x0: np.ndarray):
        if self._X is None:
            return super()._initial_guess(x0)
        s = min(self.period / self.config.dt, 1.0)
        X, U = self._X, self._U
        X_next = np.vstack([X[1:], 2 * X[-1:] - X[-2:-1]])
        U_next = np.vstack([U[1:], U[-1:]])
        X = (1 - s) * X + s * X_next
        U = (1 - s) * U + s * U_next
        X[0] = x0
        return X, U


# ----------------------------------------------------------------------
# Setup: rates, controllers and environments (picklable)
# ----------------------------------------------------------------------


def _hash(*objs) -> str:
    return hashlib.sha1(repr(objs).encode()).hexdigest()[:10]


@dataclass
class Setup:
    config_path: str = "config.yaml"
    mpc_hz: float = 2.0
    sac_hz: float = 10.0
    mpc_horizon: float = 5.0  # s
    max_substep: float = 0.084  # s, longest RK4 step in the path MPC's prediction
    mpc_overrides: dict = field(default_factory=dict)  # other MPCConfig fields
    # Training environment (dt is replaced by 1 / sac_hz); evaluation uses
    # it with the initial offsets switched off
    env_config: EnvConfig = field(
        default_factory=lambda: EnvConfig(init_offset=5.0, init_heading=np.radians(10.0))
    )
    # The path MPCs plan this far (m) inside the task's corridor: their plan is
    # exact for the model but held commands and the plant's finer integration
    # still move the flight a little off it
    mpc_corridor_margin: float = 0.5
    # MPC + SAC
    # Correction authority: fraction of each surface's half-range, one value or
    # one per [de, da, dr, dt]
    residual_scale: float | tuple = (0.1, 0.1, 0.1, 0.5)
    w_residual: float = 0.02  # reward penalty on |correction|^2 (normalised)
    # SAC + MPC: the inner-loop MPC re-solves every SAC step, shooting
    # interval 1 / sac_hz, over inner_horizon s
    inner_horizon: float = 1.5  # s
    inner_max_substep: float = 0.05  # s
    inner_overrides: dict = field(default_factory=dict)  # other InnerLoopMPCConfig fields
    # Setpoint ranges [turn rate (rad/s), climb rate (m/s), Va (m/s)]; the action [-1, 1]^3 maps onto them
    setpoint_lo: tuple = (np.radians(-30.0), -5.0, 16.0)
    setpoint_hi: tuple = (np.radians(30.0), 5.0, 28.0)
    # SAC + MPC labels from the expert's plan: its turn and climb rates
    # setpoint_lead s ahead (averaged over setpoint_window s), its airspeed
    # airspeed_lead s ahead
    setpoint_lead: float = 0.25  # s
    setpoint_window: float = 1.0  # s
    airspeed_lead: float = 5.0  # s
    w_setpoint_rate: float = 0.05  # reward penalty on |setpoint change|^2 (normalised)
    # Every learned method sees the path ahead: the points this far (m) along
    # the path, in the aircraft's yaw frame (VecPathEnv.path_preview)
    path_preview: tuple = (25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 400.0)

    def __post_init__(self):
        ratio = self.sac_hz / self.mpc_hz
        if abs(ratio - round(ratio)) > 1e-9 or ratio < 1:
            raise ValueError("sac_hz must be an integer multiple of mpc_hz")
        # SAC + MPC's labels read the teacher's plan; past its horizon there is no plan
        if max(self.setpoint_lead + self.setpoint_window / 2, self.airspeed_lead) > self.mpc_horizon:
            raise ValueError("setpoint_lead + setpoint_window / 2 and airspeed_lead must be within mpc_horizon")
        self._config = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_config"] = None
        state.pop("_trims", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    @property
    def ratio(self) -> int:
        return int(round(self.sac_hz / self.mpc_hz))

    @property
    def mpc_dt(self) -> float:
        return 1.0 / self.mpc_hz

    @property
    def sac_dt(self) -> float:
        return 1.0 / self.sac_hz

    @property
    def config(self) -> dict:
        if self._config is None:
            from run import load_config

            self._config = load_config(self.config_path)
        return self._config

    @property
    def h_ref(self) -> float:
        return self.config["initial"]["altitude"]

    # ------------------------------------------------------------------
    # Controllers
    # ------------------------------------------------------------------

    def mpc_config(self) -> MPCConfig:
        return MPCConfig(
            dt=self.mpc_dt,
            N=int(round(self.mpc_horizon / self.mpc_dt)),
            substeps=math.ceil(self.mpc_dt / self.max_substep - 1e-9),
            corridor_width=self.env_config.corridor_width - self.mpc_corridor_margin,
            corridor_height=self.env_config.corridor_height - self.mpc_corridor_margin,
            **self.mpc_overrides,
        )

    def inner_config(self) -> InnerLoopMPCConfig:
        return InnerLoopMPCConfig(
            dt=self.sac_dt,
            N=int(round(self.inner_horizon / self.sac_dt)),
            substeps=math.ceil(self.sac_dt / self.inner_max_substep - 1e-9),
            **self.inner_overrides,
        )

    def ocp_config(self, believed: Scenario):
        """mpc_config() with a build directory of its own for this
        (config, airframe, wind). acados keeps one json per directory and
        compares against it to decide whether the compiled solver can be
        reused, so different OCPs sharing a directory rebuild each other on
        every load (and race when worker processes do it concurrently)."""
        config = self.mpc_config()
        key = _hash(config, believed.params, np.asarray(believed.wind).tolist())
        config.code_export_directory = os.path.join(config.code_export_directory, f"mpc_sac_{key}")
        return config

    def inner_ocp_config(self, believed: Scenario) -> InnerLoopMPCConfig:
        config = self.inner_config()
        key = _hash(config, believed.params, np.asarray(believed.wind).tolist())
        config.code_export_directory = os.path.join("acados_build", f"inner_{key}")
        return config

    def believed_trim(self, believed: Scenario):
        cache = self.__dict__.setdefault("_trims", {})
        if believed.params not in cache:
            cache[believed.params] = trim_for(believed.params, self.config)
        return cache[believed.params]

    def mpc(self, believed: Scenario, path=None, fast: bool = False) -> PathFollowingMPC:
        """The path MPC designed with the believed scenario; `fast` re-solves
        at the SAC rate (ResolvingMPC) instead of the MPC rate."""
        args = (believed.params, path or _DUMMY_PATH, self.believed_trim(believed).surfaces,
                self.h_ref, believed.wind)  # fmt: skip
        if fast:
            return ResolvingMPC(*args, config=self.ocp_config(believed), period=self.sac_dt)
        return PathFollowingMPC(*args, config=self.ocp_config(believed))

    def inner_mpc(self, believed: Scenario) -> InnerLoopMPC:
        return InnerLoopMPC(believed.params, self.believed_trim(believed).surfaces, believed.wind,
                            self.inner_ocp_config(believed))  # fmt: skip

    def setpoint_init(self, believed: Scenario) -> np.ndarray:
        """The setpoint of the believed trim: straight and level at the trim airspeed."""
        return np.array([0.0, 0.0, self.believed_trim(believed).Va])

    def expert(self, believed: Scenario, n: int) -> ExpertMPCs:
        return ExpertMPCs([self.mpc(believed, fast=True) for _ in range(n)])

    def precompile(self, believed: Scenario) -> None:
        """Build (or load) this believed model's solvers here, once, so
        worker processes only ever load compiled solvers."""
        self.mpc(believed)
        self.inner_mpc(believed)

    # ------------------------------------------------------------------
    # Environments
    # ------------------------------------------------------------------

    def env_cfg(self, evaluation: bool = False) -> EnvConfig:
        cfg = replace(self.env_config, dt=self.sac_dt)
        return replace(cfg, init_offset=0.0, init_heading=0.0) if evaluation else cfg

    def base_env(self, actual: Scenario, n: int, evaluation: bool = False) -> VecPathEnv:
        return VecPathEnv(self.config, actual, n, self.env_cfg(evaluation), self.path_preview)

    def residual_env(self, actual: Scenario, believed: Scenario, n: int, evaluation: bool = False) -> VecResidualEnv:
        return VecResidualEnv(self.base_env(actual, n, evaluation), [self.mpc(believed) for _ in range(n)],
                              self.ratio, self.residual_scale, self.w_residual)  # fmt: skip

    def setpoint_env(self, actual: Scenario, believed: Scenario, n: int, evaluation: bool = False) -> VecSetpointEnv:
        return VecSetpointEnv(self.base_env(actual, n, evaluation), [self.inner_mpc(believed) for _ in range(n)],
                              self.setpoint_lo, self.setpoint_hi, self.setpoint_init(believed),
                              self.w_setpoint_rate)  # fmt: skip

    def make_env(self, controller: str, actual: Scenario, believed: Scenario, n: int, evaluation: bool):
        if controller in ("mpc", "residual"):
            return self.residual_env(actual, believed, n, evaluation)
        if controller in ("cascade", "setpoint"):
            return self.setpoint_env(actual, believed, n, evaluation)
        if controller in ("mpc_fast", "sac"):
            return self.base_env(actual, n, evaluation)
        raise ValueError(controller)


# ----------------------------------------------------------------------
# Policies for rollout(): policy(obs, idx) -> actions
# ----------------------------------------------------------------------


def expert_policy(setup: Setup, controller: str, env, believed: Scenario, paths):
    """The reference controllers flown through `env`:
    mpc       the slow MPC alone (zero correction in VecResidualEnv)
    mpc_fast  the expert's surfaces (VecPathEnv)
    cascade   the expert's planned setpoints through the inner-loop MPC
              (VecSetpointEnv): what SAC + MPC is cloned from."""
    if controller == "mpc":
        return lambda obs, idx: np.zeros((len(idx), ACT_DIM))
    expert = setup.expert(believed, env.n_envs)
    expert.reset_idx(range(env.n_envs), paths)
    if controller == "mpc_fast":
        return lambda obs, idx: env.surfaces_to_action(expert.surfaces(env, idx))
    if controller == "cascade":
        return lambda obs, idx: env.setpoints_to_action(expert.setpoints(env.base, idx, setup.setpoint_lead, setup.airspeed_lead,
                                                                                setup.setpoint_window))
    raise ValueError(controller)


def agent_policy(agent_path: str):
    from SAC import SACAgent

    fn = SACAgent.load(agent_path, device="cpu").policy()
    return lambda obs, idx: fn(obs)


class _DemoPolicy:
    """The expert plus per-copy AR(1) noise on the executed action, recording
    the expert labels (see the module docstring)."""

    def __init__(self, setup: Setup, kind: str, env, expert: ExpertMPCs, noise_std, noise_corr, rng):
        self.setup, self.kind, self.env, self.expert = setup, kind, env, expert
        self.noise_std, self.corr, self.rng = np.asarray(noise_std), noise_corr, rng
        dim = ACT_DIM if kind == "joint" else SP_DIM
        self.noise = np.zeros((env.n_envs, dim))
        self.labels = [[] for _ in range(env.n_envs)]

    def _noise(self, idx):
        eps = self.rng.normal(size=(len(idx), self.noise.shape[1]))
        self.noise[idx] = self.corr * self.noise[idx] + math.sqrt(1 - self.corr**2) * self.noise_std[idx, None] * eps
        return self.noise[idx]

    def __call__(self, obs, idx):
        env = self.env
        if self.kind == "joint":
            u_exp = self.expert.surfaces(env.base, idx)
            a = env.surfaces_to_residual(u_exp + env.base.u_half * self._noise(idx), idx)
            labels = zip(u_exp, env.surfaces_to_residual(u_exp, idx))
        else:
            a_exp = env.setpoints_to_action(self.expert.setpoints(env.base, idx, self.setup.setpoint_lead, self.setup.airspeed_lead,
                                                                       self.setup.setpoint_window))
            a = np.clip(a_exp + self._noise(idx), -1.0, 1.0)
            labels = a_exp
        for j, lab in zip(idx, labels):
            self.labels[j].append(lab)
        return a


# ----------------------------------------------------------------------
# Expert demonstrations
# ----------------------------------------------------------------------

DEMO_KINDS = {"joint": ("residual", "sac"), "setpoint": ("setpoint",)}
# cost: the step's corridor cost (already in the reward; kept for the statistics)
_TRANSITION = ("obs", "action", "expert", "reward", "next_obs", "terminated", "cost")


def _episode_record(setup, kind, env, log, labels) -> dict:
    tr = log["transitions"]
    f32 = lambda x: np.asarray(x, dtype=np.float32)
    cost = f32(log["corridor_cost"])
    if kind == "joint":
        u_exp = np.array([lab[0] for lab in labels])
        res_exp = np.array([lab[1] for lab in labels])
        base = env.base
        rec = {
            "residual": dict(obs=tr["obs"], action=tr["action"], expert=f32(res_exp), reward=tr["reward"],
                             next_obs=tr["next_obs"], terminated=tr["terminated"], cost=cost),
            "sac": dict(obs=tr["base_obs"][:-1], action=f32(base.surfaces_to_action(log["surfaces"])),
                        expert=f32(base.surfaces_to_action(u_exp)), reward=f32(log["reward"]),
                        next_obs=tr["base_obs"][1:], terminated=tr["terminated"], cost=cost),
        }  # fmt: skip
    else:
        rec = {"setpoint": dict(obs=tr["obs"], action=tr["action"], expert=f32(np.array(labels)),
                                reward=tr["reward"], next_obs=tr["next_obs"], terminated=tr["terminated"],
                                cost=cost)}  # fmt: skip
    rec["state"] = log["state"][:-1]
    rec["outcome"] = log["outcome"]
    rec["return"] = float(log["reward"].sum())
    return rec


def _demo_worker(job: dict) -> list[dict]:
    setup, believed, kind = job["setup"], job["believed"], job["kind"]
    ids, seeds = list(job["episode_ids"]), list(job["seeds"])
    episodes = []
    for w in range(0, len(ids), job["n_envs"]):
        wave_ids, wave_seeds = ids[w : w + job["n_envs"]], seeds[w : w + job["n_envs"]]
        m = len(wave_ids)
        env = (setup.residual_env if kind == "joint" else setup.setpoint_env)(believed, believed, m)
        expert = setup.expert(believed, m)
        paths = [random_path(np.random.default_rng(s), **job["path_kwargs"]) for s in wave_seeds]
        rng = np.random.default_rng(wave_seeds[0])
        noise_std = rng.choice(job["noise_levels"], size=m)
        expert.reset_idx(range(m), paths)
        policy = _DemoPolicy(setup, kind, env, expert, noise_std, job["noise_corr"], rng)
        t0 = time.perf_counter()
        logs = rollout(env, policy, paths, rng, record_transitions=True)
        wall = time.perf_counter() - t0
        for j, lg in enumerate(logs):
            ep = _episode_record(setup, kind, env, lg, policy.labels[j])
            ep.update(episode=wave_ids[j], path=np.array(paths[j]), noise_std=float(noise_std[j]), wall_time=wall)
            episodes.append(ep)
    return episodes


def _spawn_pool(n_workers: int):
    return ProcessPoolExecutor(n_workers, mp_context=get_context("spawn"))


class _SingleThreaded:
    """One BLAS / OpenMP / torch thread per worker process; the processes
    are the parallelism."""

    KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in self.KEYS}
        os.environ.update({k: "1" for k in self.KEYS})

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 4)


def generate_demos(
    setup: Setup,
    believed: Scenario,
    kind: str,
    n_episodes: int,
    seed: int = 0,
    n_workers: int | None = None,
    n_envs: int = 4,
    path_kwargs: dict | None = None,
    noise_levels: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2),
    noise_corr: float = 0.9,
    verbose: bool = True,
) -> dict:
    """Demonstrations of `kind` ("joint": MPC + SAC and SAC; "setpoint":
    SAC + MPC) on random paths (env.random_path), flown on the believed
    plant in parallel worker processes, n_envs paths at a time per worker.
    `noise_levels` are the per-episode AR(1) noise standard deviations, in
    normalised action units. Returns {agent: transitions} for the kind's
    agents, plus per-step "state" and "episode", and per-episode "paths",
    "noise_std", "episode_return" (task reward), "episode_length",
    "crashed" (left the flight envelope), "lost" (cut short, too far outside
    the corridor)."""
    path_kwargs = path_kwargs or {}
    n_workers = min(n_workers or default_workers(), max(1, n_episodes // n_envs))
    setup.precompile(believed)
    seeds = np.random.SeedSequence(seed).generate_state(n_episodes)
    ids = np.arange(n_episodes)
    jobs = [
        dict(setup=setup, believed=believed, kind=kind, path_kwargs=path_kwargs, n_envs=n_envs,
             noise_levels=tuple(noise_levels), noise_corr=noise_corr,
             episode_ids=ids[w::n_workers], seeds=seeds[w::n_workers])
        for w in range(n_workers)
    ]  # fmt: skip
    t0 = time.perf_counter()
    with _SingleThreaded(), _spawn_pool(n_workers) as pool:
        episodes = [ep for eps in pool.map(_demo_worker, jobs) for ep in eps]
    episodes.sort(key=lambda ep: ep["episode"])

    agents = DEMO_KINDS[kind]
    data = {a: {k: np.concatenate([ep[a][k] for ep in episodes]) for k in _TRANSITION} for a in agents}
    data["agents"] = list(agents)
    data["state"] = np.concatenate([ep["state"] for ep in episodes])
    data["episode"] = np.concatenate([np.full(len(ep["state"]), ep["episode"]) for ep in episodes])
    data["paths"] = [ep["path"] for ep in episodes]
    data["noise_std"] = np.array([ep["noise_std"] for ep in episodes])
    data["episode_return"] = np.array([ep["return"] for ep in episodes])
    data["episode_length"] = np.array([len(ep["state"]) for ep in episodes])
    data["crashed"] = np.array([ep["outcome"] == "envelope" for ep in episodes])
    data["lost"] = np.array([ep["outcome"] == "lost" for ep in episodes])
    if verbose:
        wall = time.perf_counter() - t0
        print(f"{kind}: {n_episodes} episodes, {len(data['state'])} transitions in {wall:.0f} s on "
              f"{n_workers} workers; {data['crashed'].sum()} crashed, {data['lost'].sum()} lost")  # fmt: skip
    return data


def completed_flights(data: dict) -> dict:
    """A demonstration dataset (generate_demos) without the flights that
    crashed or were lost, its episodes renumbered."""
    keep_ep = ~(data["crashed"] | data["lost"])
    keep = keep_ep[data["episode"]]
    out = {a: {k: v[keep] for k, v in data[a].items()} for a in data["agents"]}
    out.update(agents=data["agents"], state=data["state"][keep], episode=(np.cumsum(keep_ep) - 1)[data["episode"][keep]],
               paths=[p for p, k in zip(data["paths"], keep_ep) if k])  # fmt: skip
    for k in ("noise_std", "episode_return", "episode_length", "crashed", "lost"):
        out[k] = data[k][keep_ep]
    return out


def save_data(data: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    agents = data["agents"]
    arrays = {f"{a}__{k}": v for a in agents for k, v in data[a].items()}
    arrays.update({k: v for k, v in data.items() if k not in agents and k not in ("paths", "agents")})
    arrays["paths"] = np.array(data["paths"], dtype=object)
    arrays["agents"] = np.array(agents)
    np.savez_compressed(path, **arrays)


def load_data(path: str) -> dict:
    with np.load(path, allow_pickle=True) as f:
        raw = {k: f[k] for k in f.files}
    agents = [str(a) for a in raw.pop("agents")]
    data = {a: {k: raw.pop(f"{a}__{k}") for k in _TRANSITION} for a in agents}
    data.update(raw)
    data["agents"] = agents
    data["paths"] = list(data["paths"])
    return data


# ----------------------------------------------------------------------
# Pretraining
# ----------------------------------------------------------------------


def pretrain_agent(data: dict, actor_steps: int, critic_steps: int, config=None, seed: int = 0, verbose: bool = True):
    """A SACAgent cloned from one agent's demonstrations (e.g. demos["sac"])
    with its critics pretrained on them."""
    import torch

    from SAC import Buffer, SACAgent, SACConfig, observation_stats

    torch.manual_seed(seed)
    config = config if config is not None else SACConfig()
    agent = SACAgent(*observation_stats(data["obs"], config.min_obs_std), data["action"].shape[1], config)
    t0 = time.perf_counter()
    bc = agent.pretrain_actor(data["obs"], data["expert"], actor_steps)
    t1 = time.perf_counter()
    critic = agent.pretrain_critic(Buffer.from_data(data, agent.device), critic_steps)
    if verbose:
        print(f"BC {actor_steps} steps in {t1 - t0:.0f} s (final loss {np.mean(bc[-500:]):.2e}); "
              f"critic {critic_steps} steps in {time.perf_counter() - t1:.0f} s "
              f"(final loss {np.mean(critic[-500:]):.3f})")  # fmt: skip
    return agent, {"bc_loss": bc, "critic_loss": critic}


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------


def run_eval(job: dict) -> dict:
    """Fly every path in job["paths"] ({name: path}) with one controller, as
    one vectorised rollout. job: setup, controller (CONTROLLERS), actual,
    believed, paths, agent_path (learned controllers), label. Returns
    {"label", "logs": {name: flight log}}."""
    import torch

    torch.set_num_threads(1)
    setup, ctrl, names = job["setup"], job["controller"], list(job["paths"])
    paths = [job["paths"][k] for k in names]
    env = setup.make_env(ctrl, job["actual"], job["believed"], len(paths), evaluation=True)
    if ctrl in AGENTS:
        policy = agent_policy(job["agent_path"])
    else:
        policy = expert_policy(setup, ctrl, env, job["believed"], paths)
    logs = rollout(env, policy, paths, np.random.default_rng(job.get("seed", 0)))
    return {"label": job.get("label"), "logs": dict(zip(names, logs))}


def evaluate_jobs(jobs: list[dict], n_workers: int | None = None) -> list[dict]:
    """run_eval over jobs in parallel spawned processes (results in order)."""
    for believed in {id(j["believed"]): j["believed"] for j in jobs}.values():
        jobs[0]["setup"].precompile(believed)
    n_workers = min(n_workers or default_workers(), len(jobs))
    with _SingleThreaded(), _spawn_pool(n_workers) as pool:
        return list(pool.map(run_eval, jobs))


def eval_summary(logs) -> dict:
    """Mean metrics over flight logs (as used during training)."""
    m = [lg["metrics"] for lg in logs]
    return {
        "return": float(np.mean([x["return"] for x in m])),
        "reward_per_step": float(np.mean([x["reward per step"] for x in m])),
        "rms_distance": float(np.mean([x["RMS cross-track (m)"] for x in m])),
        "rms_alt": float(np.mean([x["RMS altitude error (m)"] for x in m])),
        "cost_per_step": float(np.mean([x["corridor cost per step"] for x in m])),
        "crashes": int(sum(x["outcome"] == "envelope" for x in m)),
        "lost": int(sum(x["outcome"] == "lost" for x in m)),
    }


# ----------------------------------------------------------------------
# Online training
# ----------------------------------------------------------------------


def run_training(spec: dict) -> dict:
    """Online SAC training in the loop on the actual plant, on a vectorised
    environment.

    spec: name, setup, agent (AGENTS), actual, believed, out_path (agent
    .pt; the history goes next to it as .json), init_path (pretrained agent
    .pt, or None to start from scratch), data_path (demonstrations .npz:
    the replay mix, and the observation statistics from scratch), steps,
    n_envs, utd, eval_paths, eval_every, bc / demo ((start, end,
    decay_steps) schedules of the BC weight and the demonstration share of
    each batch, starting after actor_delay), actor_delay, random_steps,
    seed, path_kwargs, sac_config (from scratch). A rerun with an existing
    history loads it instead of training."""
    import torch

    from SAC import (
        Buffer,
        SACAgent,
        SACConfig,
        linear_schedule,
        observation_stats,
        train_online,
    )

    hist_path = os.path.splitext(spec["out_path"])[0] + ".json"
    if os.path.exists(hist_path) and os.path.exists(spec["out_path"]):
        with open(hist_path) as f:
            return json.load(f)

    torch.set_num_threads(2)
    setup, name = spec["setup"], spec["agent"]
    actual, believed = spec["actual"], spec["believed"]
    path_kwargs = spec.get("path_kwargs", {})
    data = load_data(spec["data_path"])[name] if spec.get("data_path") else None
    if spec.get("init_path"):
        agent = SACAgent.load(spec["init_path"])
    else:
        config = spec.get("sac_config") or SACConfig()
        agent = SACAgent(*observation_stats(data["obs"], config.min_obs_std), data["action"].shape[1], config)
    demo_sched = spec.get("demo", (0.0, 0.0, 1))
    use_demo = data is not None and max(demo_sched[:2]) > 0
    demo = Buffer.from_data(data, agent.device) if use_demo else None

    env = setup.make_env(name, actual, believed, spec["n_envs"], evaluation=False)
    eval_paths = spec["eval_paths"]
    eval_env = setup.make_env(name, actual, believed, len(eval_paths), evaluation=True)

    def eval_fn(policy):
        return eval_summary(rollout(eval_env, lambda obs, idx: policy(obs), eval_paths))

    delay = spec.get("actor_delay", 0)
    bc = spec.get("bc", (0.0, 0.0, 1))
    t0 = time.perf_counter()
    hist = train_online(
        agent, env, demo,
        path_sampler=lambda rng: random_path(rng, **path_kwargs),
        total_steps=spec["steps"],
        eval_fn=eval_fn,
        eval_every=spec["eval_every"],
        bc_schedule=linear_schedule(bc[0], bc[1], bc[2], delay),
        demo_schedule=linear_schedule(demo_sched[0], demo_sched[1], demo_sched[2], delay),
        actor_delay=delay,
        random_steps=spec.get("random_steps", 0),
        utd=spec.get("utd", 1.0),
        seed=spec["seed"],
        verbose=spec.get("verbose", False),
    )  # fmt: skip
    hist["wall_time"] = time.perf_counter() - t0
    hist["name"] = spec.get("name")
    os.makedirs(os.path.dirname(spec["out_path"]) or ".", exist_ok=True)
    agent.save(spec["out_path"])
    with open(hist_path, "w") as f:
        json.dump(_to_json(hist), f)
    return _to_json(hist)


def train_all(specs: list[dict]) -> dict:
    """run_training for each spec in parallel processes; {name: history}."""
    for s in specs:
        s["setup"].precompile(s["believed"])
    with _spawn_pool(len(specs)) as pool:
        hists = list(pool.map(run_training, specs))
    return {s["name"]: h for s, h in zip(specs, hists)}


def _to_json(obj):
    if isinstance(obj, dict):
        return {k: _to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
