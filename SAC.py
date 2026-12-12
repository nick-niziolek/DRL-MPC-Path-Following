"""
Soft actor-critic (SAC; Haarnoja et al., "Soft Actor-Critic Algorithms and
Applications", 2018, with the automatically tuned temperature), started from
MPC demonstrations and trained on a vectorised environment.

The agent only knows the observation and action sizes, so one class serves
every learned controller in mpc_sac.py (surfaces, a correction to the MPC's
command, or setpoints for an inner-loop MPC). Actions are normalised to
[-1, 1].

Networks
--------
actor    pi(a|s): a Gaussian squashed by tanh, a = tanh(mean(s) + std(s) * eps),
         eps ~ N(0, I). The deterministic action tanh(mean(s)) is used for
         evaluation and behaviour cloning.
critics  two Q networks Q_1, Q_2 (s, a) -> Q, each with a target copy Q'_i
         that follows it slowly. The smaller of the two values is used, against
         Q-value overestimation. Optional LayerNorm on the hidden layers (as in
         RLPD) keeps Q bounded for actions far from the data.
All networks normalise the observation with fixed statistics from the
demonstrations, so a saved agent is self-contained.

One update, on a minibatch of (s, a, r, s', terminated, expert action)
----------------------------------------------------------------------
critics  y = r + gamma (1 - terminated) [min_i Q'_i(s', a') - alpha log pi(a'|s')],  a' ~ pi(.|s')
         minimise sum_i (Q_i(s, a) - y)^2
actor    minimise [alpha log pi(a|s) - min_i Q_i(s, a)] / mean|Q|  +  bc_weight |tanh(mean(s)) - a_expert|^2,
         a ~ pi(.|s). The first term is SAC's (high value, but stay random);
         dividing it by the batch's mean |Q| (as in TD3+BC) makes bc_weight
         mean the same whatever the reward scale. The second is behaviour
         cloning on the rows that come from the demonstrations, which keeps
         the policy near the expert while the critic is still poor.
alpha    minimise -log(alpha) (log pi(a|s) + target_entropy): the temperature
         rises while the policy is less random than the target, falls while
         it is more.
targets  Q'_i <- (1 - tau) Q'_i + tau Q_i

Exploration
-----------
SAC explores by sampling its actions, and the temperature holds the policy's
entropy at target_entropy. Here the target is the entropy of a Gaussian with
standard deviation explore_std in every action dimension,
    target_entropy = act_dim (log explore_std + 0.5 log(2 pi e)),
so explore_std is the spread of the exploration noise in normalised action
units (before the tanh). The actor starts with that spread too. Behaviour
cloning fits only the mean, so a cloned actor explores with explore_std from
its first online step: it should be small enough that the aircraft stays in
the corridor while exploring.

Training
--------
1. pretrain_actor   behaviour cloning of the expert's actions
2. pretrain_critic  critic updates only, on the demonstrations (the soft
                    Q-function of the cloned actor)
3. train_online     SAC on the vectorised environment. Each minibatch draws
                    demo_fraction of its rows from the demonstrations and the
                    rest from the online transitions (as in SACfD / RLPD);
                    the BC weight and demo_fraction follow schedules. The
                    actor with the best evaluation reward per step is kept.
With no demonstrations the agent learns from scratch, starting with
uniformly random actions.
"""

import copy
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class SACConfig:
    hidden: tuple[int, ...] = (256, 256)  # hidden layer sizes (actor and critics)
    critic_layer_norm: bool = False  # LayerNorm after each hidden critic layer
    gamma: float = 0.99  # discount per step
    tau: float = 0.005  # target-network averaging rate
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    init_alpha: float = 0.01  # initial temperature
    explore_std: float = 0.1  # exploration spread, normalised action units (see the module docstring)
    batch_size: int = 256
    grad_clip: float = 10.0  # max gradient norm, actor and critics
    min_obs_std: float = 0.1  # floor on the observation std, so near-constant features aren't blown up
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------
# Networks
# ----------------------------------------------------------------------


def mlp(sizes: list[int], layer_norm: bool = False) -> nn.Sequential:
    """Linear layers of the given sizes with ReLU (after an optional
    LayerNorm) between them; the output layer is linear."""
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            if layer_norm:
                layers.append(nn.LayerNorm(sizes[i + 1]))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class Normalised(nn.Module):
    """Holds the observation statistics and normalises with them."""

    def __init__(self, obs_mean, obs_std):
        super().__init__()
        self.register_buffer("obs_mean", torch.as_tensor(obs_mean, dtype=torch.float32))
        self.register_buffer("obs_std", torch.as_tensor(obs_std, dtype=torch.float32))

    def normalise(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.obs_mean) / self.obs_std


class Actor(Normalised):
    LOG_STD_MIN, LOG_STD_MAX = -7.0, 1.0

    def __init__(self, obs_mean, obs_std, act_dim: int, hidden, init_std: float):
        super().__init__(obs_mean, obs_std)
        self.trunk = nn.Sequential(mlp([len(obs_mean), *hidden]), nn.ReLU())
        self.mean = nn.Linear(hidden[-1], act_dim)
        self.log_std = nn.Linear(hidden[-1], act_dim)
        # Start with the mean action 0 (for MPC + SAC trained from scratch: no
        # correction, the plain MPC) and the same spread, init_std, in every state
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, math.log(init_std))

    def forward(self, obs):
        h = self.trunk(self.normalise(obs))
        return self.mean(h), self.log_std(h).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)

    def deterministic(self, obs):
        return torch.tanh(self(obs)[0])

    def sample(self, obs):
        """A sampled action, its log-probability, and the deterministic action."""
        mean, log_std = self(obs)
        eps = torch.randn_like(mean)
        u = mean + log_std.exp() * eps
        # log pi(a) = log N(u; mean, std) - sum log(1 - tanh(u)^2), using
        # log(1 - tanh(u)^2) = 2 (log 2 - u - softplus(-2u)), which is stable
        logp = (-0.5 * eps**2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp = logp - (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return torch.tanh(u), logp, torch.tanh(mean)


class Critic(Normalised):
    """Twin Q networks; forward returns both values, shape (2, batch)."""

    def __init__(self, obs_mean, obs_std, act_dim: int, hidden, layer_norm: bool):
        super().__init__(obs_mean, obs_std)
        sizes = [len(obs_mean) + act_dim, *hidden, 1]
        self.q1, self.q2 = mlp(sizes, layer_norm), mlp(sizes, layer_norm)

    def forward(self, obs, action):
        x = torch.cat([self.normalise(obs), action], dim=-1)
        return torch.stack([self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)])


# ----------------------------------------------------------------------
# Replay buffers
# ----------------------------------------------------------------------


class Buffer:
    """Circular buffer of transitions, kept on the training device. `expert`
    is the expert's action on demonstration rows and NaN on online ones."""

    FIELDS = ("obs", "action", "reward", "next_obs", "terminated", "expert")

    def __init__(self, obs_dim: int, act_dim: int, capacity: int, device: str):
        self.capacity, self.device = int(capacity), device
        self.size = self.ptr = 0
        shapes = dict(obs=(obs_dim,), action=(act_dim,), reward=(), next_obs=(obs_dim,), terminated=(),
                      expert=(act_dim,))  # fmt: skip
        self.data = {k: torch.zeros((self.capacity, *s), device=device) for k, s in shapes.items()}

    def __len__(self) -> int:
        return self.size

    @classmethod
    def from_data(cls, data: dict, device: str) -> "Buffer":
        """A buffer holding a demonstration dataset (a dict with the FIELDS)."""
        buf = cls(data["obs"].shape[1], data["action"].shape[1], len(data["reward"]), device)
        buf.add(**{k: data[k] for k in cls.FIELDS})
        return buf

    def add(self, obs, action, reward, next_obs, terminated, expert=None) -> None:
        """Add a batch of transitions (arrays with a leading batch axis)."""
        n = len(obs)
        if expert is None:
            expert = np.full((n, self.data["expert"].shape[1]), np.nan)
        idx = torch.as_tensor((self.ptr + np.arange(n)) % self.capacity, device=self.device)
        new = dict(obs=obs, action=action, reward=reward, next_obs=next_obs, terminated=terminated, expert=expert)
        for k, v in new.items():
            self.data[k][idx] = torch.as_tensor(np.asarray(v, dtype=np.float32), device=self.device)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, n: int) -> dict:
        idx = torch.randint(0, self.size, (n,), device=self.device)
        return {k: v[idx] for k, v in self.data.items()}


def sample_mixed(demo: Buffer | None, online: Buffer, batch_size: int, demo_fraction: float) -> dict:
    """A minibatch with demo_fraction of its rows from the demonstrations and
    the rest from the online buffer (all demonstrations until the online
    buffer holds a batch)."""
    if demo is None:
        return online.sample(batch_size)
    if len(online) < batch_size:
        return demo.sample(batch_size)
    n_demo = round(batch_size * demo_fraction)
    d, o = demo.sample(n_demo), online.sample(batch_size - n_demo)
    return {k: torch.cat([d[k], o[k]]) for k in d}


def observation_stats(obs: np.ndarray, min_std: float) -> tuple[np.ndarray, np.ndarray]:
    return obs.mean(axis=0), np.maximum(obs.std(axis=0), min_std)


# ----------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------


def adam(params, lr: float, device: str) -> torch.optim.Adam:
    # capturable: Adam keeps its step count on the GPU, so its steps can be
    # recorded in a CUDA graph (see SACAgent.fast_update)
    return torch.optim.Adam(params, lr=lr, capturable=str(device).startswith("cuda"))


class SACAgent:
    def __init__(self, obs_mean, obs_std, act_dim: int, config: SACConfig | None = None):
        self.config = c = config if config is not None else SACConfig()
        self.device, self.act_dim = c.device, act_dim
        self.actor = Actor(obs_mean, obs_std, act_dim, c.hidden, c.explore_std).to(c.device)
        self.critic = Critic(obs_mean, obs_std, act_dim, c.hidden, c.critic_layer_norm).to(c.device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(c.init_alpha), device=c.device, requires_grad=True)
        # The entropy of a Gaussian with std explore_std in each dimension
        self.target_entropy = act_dim * (math.log(c.explore_std) + 0.5 * math.log(2 * math.pi * math.e))
        self.actor_opt = adam(self.actor.parameters(), c.actor_lr, c.device)
        self.critic_opt = adam(self.critic.parameters(), c.critic_lr, c.device)
        self.alpha_opt = adam([self.log_alpha], c.alpha_lr, c.device)
        self._graphs = {}  # recorded updates (fast_update)

    @property
    def obs_dim(self) -> int:
        return self.actor.obs_mean.shape[0]

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().detach()

    # Acting --------------------------------------------------------------

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Exploring (sampled) actions for a batch of observations."""
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        return self.actor.sample(obs)[0].cpu().numpy()

    def policy(self, device: str = "cpu"):
        """A copy of the deterministic actor as a numpy function, for a
        batch of observations or a single one."""
        actor = copy.deepcopy(self.actor).to(device)

        @torch.no_grad()
        def fn(obs):
            o = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=device)
            return actor.deterministic(o.reshape(-1, o.shape[-1])).cpu().numpy().reshape(*o.shape[:-1], -1)

        return fn

    # Updates (the equations in the module docstring) ------------------------

    def _step(self, opt, loss, params) -> None:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if params is not None:
            nn.utils.clip_grad_norm_(params, self.config.grad_clip)
        opt.step()

    def critic_update(self, b: dict) -> dict:
        c = self.config
        with torch.no_grad():
            a_next, logp_next, _ = self.actor.sample(b["next_obs"])
            q_next = self.critic_target(b["next_obs"], a_next).min(0).values
            y = b["reward"] + c.gamma * (1.0 - b["terminated"]) * (q_next - self.alpha * logp_next)
        q = self.critic(b["obs"], b["action"])
        loss = (q - y).pow(2).mean(1).sum()  # summed over the two critics
        self._step(self.critic_opt, loss, self.critic.parameters())
        return {"critic_loss": loss.detach() / 2, "q": q.mean().detach()}

    def actor_update(self, b: dict, bc_weight) -> dict:
        a, logp, a_det = self.actor.sample(b["obs"])
        self.critic.requires_grad_(False)  # only the actor learns from this loss
        q = self.critic(b["obs"], a).min(0).values
        self.critic.requires_grad_(True)
        sac = (self.alpha * logp - q).mean() / q.abs().mean().detach().clamp_min(1e-6)
        # Behaviour cloning over the demonstration rows (expert label not NaN),
        # as a masked mean so the batch shape never depends on the data
        labelled = ~torch.isnan(b["expert"][:, 0])
        err = (a_det - torch.nan_to_num(b["expert"])).pow(2).mean(1)
        bc = (err * labelled).sum() / labelled.sum().clamp_min(1)
        self._step(self.actor_opt, sac + bc_weight * bc, self.actor.parameters())
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self._step(self.alpha_opt, alpha_loss, None)
        return {"actor_loss": sac.detach(), "bc_loss": bc.detach(), "entropy": -logp.mean().detach(),
                "alpha": self.alpha}  # fmt: skip

    @torch.no_grad()
    def soft_update(self) -> None:
        for target, p in zip(self.critic_target.parameters(), self.critic.parameters()):
            target.lerp_(p, self.config.tau)

    def update(self, batch: dict, bc_weight=0.0, actor: bool = True) -> dict:
        """One SAC update: the critics, then (if actor) the actor and the
        temperature, then the target critics. Returns diagnostics as
        tensors."""
        info = self.critic_update(batch)
        if actor:
            info.update(self.actor_update(batch, bc_weight))
        self.soft_update()
        return info

    def fast_update(self, batch: dict, bc_weight: float = 0.0, actor: bool = True) -> dict:
        """update(), replayed from a CUDA graph on a GPU.

        An update is a few hundred small GPU kernels, and launching them one
        at a time from Python takes about ten times longer than running
        them. A CUDA graph records the kernels of one update once and then
        replays them with a single launch (PyTorch's "whole-network capture"
        recipe). The recorded kernels always read the same input tensors, so
        each call copies its batch and BC weight into those before the
        replay. The returned diagnostics are overwritten by the next call."""
        if not str(self.device).startswith("cuda"):
            return self.update(batch, bc_weight, actor)
        if actor not in self._graphs:
            self._graphs[actor] = self._record(batch, bc_weight, actor)
        inputs, graph, out = self._graphs[actor]
        for k, v in batch.items():
            inputs[k].copy_(v)
        inputs["bc_weight"].fill_(bc_weight)
        graph.replay()
        return out

    def _record(self, batch: dict, bc_weight: float, actor: bool):
        inputs = {k: v.clone() for k, v in batch.items()}
        inputs["bc_weight"] = torch.tensor(float(bc_weight), device=self.device)
        # As the recipe asks: a few ordinary updates on a side stream first
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.update(inputs, inputs["bc_weight"], actor)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self.update(inputs, inputs["bc_weight"], actor)
        return inputs, graph, out

    # Pretraining on demonstrations ------------------------------------------

    def pretrain_actor(self, obs, expert, steps: int, batch_size: int = 1024, lr: float = 1e-3) -> np.ndarray:
        """Behaviour cloning: regress the deterministic action tanh(mean(s))
        onto the expert's. Returns the loss per step."""
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        expert = torch.as_tensor(expert, dtype=torch.float32, device=self.device)
        opt = torch.optim.Adam([*self.actor.trunk.parameters(), *self.actor.mean.parameters()], lr=lr)
        lr_decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        losses = torch.empty(steps, device=self.device)
        for i in range(steps):
            idx = torch.randint(0, len(obs), (batch_size,), device=self.device)
            loss = F.mse_loss(self.actor.deterministic(obs[idx]), expert[idx])
            self._step(opt, loss, None)
            lr_decay.step()
            losses[i] = loss.detach()
        return losses.cpu().numpy()

    def pretrain_critic(self, demo: Buffer, steps: int) -> np.ndarray:
        """Critic updates only, on the demonstrations: the soft Q-function of
        the current (cloned) actor. Returns the loss per step."""
        losses = torch.empty(steps, device=self.device)
        for i in range(steps):
            losses[i] = self.fast_update(demo.sample(self.config.batch_size), actor=False)["critic_loss"]
        return losses.cpu().numpy()

    # Checkpoints ---------------------------------------------------------------

    def state_dict(self) -> dict:
        nets = {k: copy.deepcopy(getattr(self, k).state_dict()) for k in ("actor", "critic", "critic_target")}
        return {**nets, "log_alpha": self.log_alpha.detach().clone()}

    def load_state_dict(self, state: dict) -> None:
        for k in ("actor", "critic", "critic_target"):
            getattr(self, k).load_state_dict(state[k])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])

    def save(self, path: str) -> None:
        config = {k: v for k, v in asdict(self.config).items() if k != "device"}
        stats = {"obs_mean": self.actor.obs_mean.cpu().numpy(), "obs_std": self.actor.obs_std.cpu().numpy()}
        torch.save({"state": self.state_dict(), "config": config, "act_dim": self.act_dim, **stats}, path)

    @classmethod
    def load(cls, path: str, device: str | None = None) -> "SACAgent":
        saved = torch.load(path, map_location="cpu", weights_only=False)
        config = SACConfig(**saved["config"])
        config.device = device or config.device
        agent = cls(saved["obs_mean"], saved["obs_std"], saved["act_dim"], config)
        agent.load_state_dict(saved["state"])
        return agent


# ----------------------------------------------------------------------
# Online training on a vectorised environment
# ----------------------------------------------------------------------


def linear_schedule(start: float, end: float, steps: int, delay: int = 0):
    """step -> value: start until `delay`, then linear to `end` over `steps`."""
    return lambda step: start + (end - start) * min(1.0, max(0.0, (step - delay) / max(steps, 1)))


def train_online(
    agent: SACAgent,
    env,
    demo: Buffer | None,
    path_sampler,
    total_steps: int,
    eval_fn,
    eval_every: int = 10_000,
    bc_schedule=lambda step: 0.0,
    demo_schedule=lambda step: 0.0,
    actor_delay: int = 0,
    random_steps: int = 0,
    utd: float = 1.0,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    """Online SAC on a vectorised environment with env.n_envs aircraft:
    reset(paths, rng) -> obs (n, d); reset_idx(idx, paths, rng) -> obs of
    those aircraft; step(actions) -> obs, reward, terminated, truncated, info
    (arrays over the aircraft). Finished aircraft restart on a new path from
    path_sampler(rng).

    Steps count transitions (one per aircraft per env.step), and each buys
    `utd` gradient updates. bc_schedule(step) and demo_schedule(step) set the
    BC weight and the demonstration share of each minibatch. For the first
    actor_delay steps only the critics learn, so they adapt to the plant
    before the actor follows them; for the first random_steps the actions
    are uniformly random (from scratch). eval_fn(policy) scores the
    deterministic policy (a dict with at least "reward_per_step") every
    eval_every steps, and the agent with the best reward per step is kept.
    Not the return: a flight that finishes its path collects the path's
    length in progress however fast it flies, so the return is blind to
    speed, while the reward per step is its speed along the path."""
    c = agent.config
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n = env.n_envs
    online = Buffer(agent.obs_dim, agent.act_dim, total_steps + n, agent.device)
    hist = {"step": [], "episode_return": [], "episode_length": [], "crashed": [], "lost": [],
            "eval_step": [], "eval": [], "losses": []}  # fmt: skip

    def evaluate(step):
        hist["eval_step"].append(step)
        hist["eval"].append(eval_fn(agent.policy(agent.device)))
        return hist["eval"][-1]

    best, best_state = evaluate(0), agent.state_dict()
    obs = env.reset([path_sampler(rng) for _ in range(n)], rng)
    ep_return, ep_length = np.zeros(n), np.zeros(n, dtype=int)
    step, owed, info = 0, 0.0, None
    next_eval, next_log = eval_every, 1000
    t0 = time.perf_counter()
    while step < total_steps:
        action = rng.uniform(-1.0, 1.0, (n, agent.act_dim)) if step < random_steps else agent.act(obs)

        # The gradient updates for the transitions so far. They are queued on
        # the GPU and run while the CPU steps the aircraft below.
        bc_weight, demo_fraction = bc_schedule(step), demo_schedule(step)
        if demo is not None or len(online) >= c.batch_size:
            owed += n * utd
            while owed >= 1:
                batch = sample_mixed(demo, online, c.batch_size, demo_fraction)
                info = agent.fast_update(batch, bc_weight, actor=step >= actor_delay)
                owed -= 1

        next_obs, reward, terminated, truncated, env_info = env.step(action)
        online.add(obs, action, reward, next_obs, terminated)
        ep_return += reward
        ep_length += 1
        step += n

        # Episode bookkeeping; finished aircraft restart on new paths
        done = np.flatnonzero(terminated | truncated)
        lost = env_info.get("lost", np.zeros(n, dtype=bool))  # cut short, too far off the path
        for i in done:
            hist["step"].append(step)
            hist["episode_return"].append(float(ep_return[i]))
            hist["episode_length"].append(int(ep_length[i]))
            hist["crashed"].append(bool(terminated[i]))
            hist["lost"].append(bool(lost[i]))
        if len(done):
            next_obs[done] = env.reset_idx(done, [path_sampler(rng) for _ in done], rng)
            ep_return[done], ep_length[done] = 0.0, 0
        obs = next_obs

        if info is not None and step >= next_log:
            next_log += 1000
            hist["losses"].append({"step": step, "bc_weight": bc_weight, "demo_fraction": demo_fraction,
                                   **{k: float(v) for k, v in info.items()}})  # fmt: skip
        if step >= next_eval or step >= total_steps:
            next_eval += eval_every
            ev = evaluate(step)
            if ev["reward_per_step"] > best["reward_per_step"]:
                best, best_state = ev, agent.state_dict()
            if verbose:
                recent = hist["episode_return"][-20:]
                print(f"step {step:8d}  {step / (time.perf_counter() - t0):5.0f} steps/s  recent return "
                      f"{np.mean(recent) if recent else float('nan'):8.1f} ({sum(hist['crashed'][-20:])} crashed, "
                      f"{sum(hist['lost'][-20:])} lost of {len(recent)})  eval reward/step "
                      f"{ev['reward_per_step']:.4f} (best {best['reward_per_step']:.4f})", flush=True)  # fmt: skip
    hist["train_time"] = time.perf_counter() - t0
    hist["best_eval"] = best
    agent.load_state_dict(best_state)
    return hist
