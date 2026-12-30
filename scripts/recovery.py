"""Long-horizon residual PPO for the guarded terrain controller."""

import json
import math
from types import SimpleNamespace

import distance_train as tr  # Isaac Gym must precede torch
import torch
from fit_slope import cool
from foothold_plan import Planner
from local_route import Router
from slip_meter import SlipMeter
from slope_config import ROOT, SEEDS, baseline, fallback
from torch import nn

OUT = ROOT / "ppo_recovery"
TRAIN = (401, 409)
CASES = 64
HOLD = 5
STD = 0.40


def network(outputs):
    return nn.Sequential(
        nn.Linear(13, 48), nn.ELU(), nn.Linear(48, 32), nn.ELU(), nn.Linear(32, outputs)
    )


def logprob(x, mu):
    # The same Gaussian constant and action transform cancel in the PPO ratio.
    return -0.5 * ((x - mu) / STD).square().sum(-1)


class Agent:
    def __init__(self, seed, terrain, device):
        torch.manual_seed(seed)
        self.actor = network(4).to(device)
        self.actor[-1].weight.data.mul_(0.05)
        nn.init.zeros_(self.actor[-1].bias)
        self.critic = network(1).to(device)
        self.params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.opt = torch.optim.Adam(self.params, lr=0.001)
        self.rng = torch.Generator(device=device).manual_seed(terrain * 100 + seed)

    def update(self, x, u, r, valid, live, next_obs):
        with torch.no_grad():
            old = logprob(u, self.actor(x))
            value = self.critic(x).squeeze(-1)
            after = self.critic(next_obs).squeeze(-1)
            adv = torch.zeros_like(value)
            gae = 0
            for t in reversed(range(len(r))):
                delta = r[t] + 0.985 * live[t] * after - value[t]
                gae = delta + 0.985 * 0.95 * live[t] * gae
                adv[t] = gae
                after = value[t]
            returns = adv + value
            n = valid.sum().clamp_min(1)
            centered = adv - (adv * valid).sum() / n
            adv = centered / ((valid * centered.square()).sum() / n + 1e-6).sqrt()
        for _ in range(4):
            mu = self.actor(x)
            ratio = (logprob(u, mu) - old).exp()
            policy = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2))
            loss_v = (self.critic(x).squeeze(-1) - returns).square()
            loss = (
                (policy + 0.25 * loss_v + 0.01 * mu.square().sum(-1)) * valid
            ).sum() / n
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.params, 0.8, error_if_nonfinite=True)
            self.opt.step()
        return float(loss.detach())


class Controller:
    def __init__(self, env, count, copies=1):
        self.env = env
        self.n = n = count * len(SEEDS) * copies
        self.state = SimpleNamespace(
            **{
                k: getattr(env, k)[-n:]
                for k in ("projected_gravity", "base_ang_vel", "base_lin_vel")
            }
        )
        self.meter = env.slip_meter = SlipMeter(env, tr.sim.gymtorch)
        z = env.measured_heights[-n:]
        self.relief = (z - z[:, 93:94]).abs().amax(1, keepdim=True)
        self.allow = self.relief < 0.13

        def expand(rows):
            return (
                torch.tensor(rows, device=env.device)
                .repeat(copies, 1)
                .repeat_interleave(count, 0)
            )

        weights = torch.where(self.allow, expand(baseline()), expand(fallback()))
        self.fb = tr.Feedback(env, weights[:, :12], 1, 500)
        self.base = self.fb.p
        self.planner = Planner(env, self.fb, weights[:, :16], 1, "fresh")
        self.planner.dynamic = True
        self.router = Router(env, weights[:, 16:18])
        self.filtered = torch.zeros(n, 4, device=env.device)

    def observe(self, cmd):
        s = self.state
        z = self.env.measured_heights[-self.n :]
        rough = (z - z[:, 93:94]).abs().amax(1, keepdim=True)
        return torch.cat(
            (
                cmd * 2,
                s.base_lin_vel[:, :2] * 2,
                s.projected_gravity[:, :2] * 12,
                s.base_ang_vel[:, :3],
                self.meter.speed[-self.n :] * 15,
                self.planner.gain,
                rough * 6,
                s.base_lin_vel[:, 2:3] * 3,
            ),
            1,
        ).clamp(-4, 4)

    def step(self, tick, target, action):
        # Keep cadence continuous. The network cannot override the brace,
        # route selection, rough-start fallback or joint limits.
        self.filtered.lerp_(self.allow * action, 0.26)
        stride, flex, level, damp = self.filtered.split(1, 1)
        p = list(self.base)
        p[1], p[2] = p[1] * (1 + 0.18 * stride), p[2] * (1 + 0.18 * stride)
        p[3], p[4] = p[3] * (1 + 0.14 * flex), p[4] * (1 + 0.14 * flex)
        p[9], p[10] = p[9] + 0.24 * level, p[10] + 0.035 * damp
        self.fb.p = p
        z = self.env.measured_heights[-self.n :]
        cmd = self.router(tick, target, z, self.meter.speed[-self.n :])
        return self.planner(tick, cmd, self.state, z)


def reset(env):
    env.reset_idx(torch.arange(env.num_envs, device=env.device))
    env.actions.zero_()
    env.last_actions.zero_()
    env.last_dof_vel.zero_()
    env.base_quat[:] = env.root_states[:, 3:7]
    for name, v in (
        ("base_lin_vel", env.root_states[:, 7:10]),
        ("base_ang_vel", env.root_states[:, 10:13]),
        ("projected_gravity", env.gravity_vec),
    ):
        getattr(env, name)[:] = tr.sim.quat_rotate_inverse(env.base_quat, v)
    env.measured_heights = env._get_heights()


@torch.no_grad()
def episode(env, agents, episode_id):
    reset(env)
    ctl = Controller(env, CASES)
    idx = torch.arange(CASES, device=env.device)
    theta = (idx % 8 + episode_id * 0.37) * math.pi / 4
    cmd = (
        torch.stack([theta.cos(), theta.sin()], 1)
        * (0.25 + 0.15 * ((idx // 8) % 4))[:, None]
    ).repeat(len(agents), 1)
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    progress = torch.zeros_like(env.work)
    pushes = (265 + 15 * episode_id, 600, 825 - 10 * episode_id)
    buf, losses = [], []
    for t in range(0, 1000, HOLD):
        if t == 500:
            cmd = -cmd
        env.commands[:, :2] = cmd
        x = ctl.observe(cmd)
        draws = []
        for a, obs in zip(agents, x.chunk(len(agents))):
            mu = a.actor(obs)
            draws.append(
                mu + STD * torch.randn(mu.shape, device=env.device, generator=a.rng)
            )
        u = torch.cat(draws)
        action = u.tanh()
        if t in pushes:
            sign = 1 - 2 * ((idx // 4 + episode_id + pushes.index(t)) % 2)
            env.root_states[:, 8] += (
                sign * (0.55 + 0.2 * (idx // 32) + 0.05 * episode_id)
            ).repeat(len(agents))
            env.gym.set_actor_root_state_tensor(
                env.sim, tr.sim.gymtorch.unwrap_tensor(env.root_states)
            )
        valid = alive & ctl.allow[:, 0]
        reward = torch.zeros_like(progress)
        recovering = any(p <= t < p + 100 for p in pushes)
        for tick in range(t, t + HOLD):
            env.work.zero_()
            ctl.meter.begin(alive)
            _, _, _, done, _ = env.step(ctl.step(tick, cmd, action))
            v = env.base_lin_vel[:, :2]
            speed = (v * cmd).sum(1) / cmd.norm(dim=1)
            progress += env.dt * alive * speed
            tilt = env.projected_gravity[:, :2].square().sum(1)
            err = (v - cmd).square().sum(1)
            cost = 0.0016 * env.work / env.dt + 1.7 * ctl.meter.speed[:, 0]
            balance = 18 * tilt + 0.028 * env.base_ang_vel[:, :2].square().sum(1)
            score = speed - 0.45 * err - cost - (1.8 if recovering else 1) * balance
            reward += alive * (score / HOLD - 6 * done.bool().float())
            alive = alive & ~done.bool()
        buf.append(
            (
                x,
                u,
                reward,
                valid,
                alive.clone() if t + HOLD < 1000 else torch.zeros_like(alive),
            )
        )
        if (t + HOLD) % 200 == 0:
            future = ctl.observe(-cmd if t + HOLD == 500 else cmd)
            batches = [torch.stack(col).chunk(len(agents), 1) for col in zip(*buf)]
            with torch.enable_grad():
                losses.append(
                    [
                        a.update(*batch)
                        for a, batch in zip(
                            agents, zip(*batches, future.chunk(len(agents)))
                        )
                    ]
                )
            buf.clear()
            print(
                "Episode",
                episode_id + 1,
                "step",
                t + HOLD,
                "alive",
                int(alive.sum()),
                flush=True,
            )
    return dict(
        losses=losses,
        trained_cases=int(ctl.allow.sum()),
        completed=alive.view(3, -1).sum(1).tolist(),
        progress_m=progress.view(3, -1).mean(1).tolist(),
        push_ticks=pushes,
        samples=ctl.meter.samples,
    )


def train():
    args = tr.sim.get_args()
    if args.seed not in TRAIN or not args.headless:
        raise ValueError("Invalid training configuration")
    OUT.mkdir(exist_ok=True)
    env = tr.sim.scene(args, len(SEEDS), CASES)
    agents = [Agent(seed, args.seed, env.device) for seed in SEEDS]
    if args.seed == TRAIN[-1]:
        prior = torch.load(OUT / f"fit-{TRAIN[0]}.pt", map_location=env.device)
        for a, b in zip(agents, prior):
            a.actor.load_state_dict(b["actor"])
            a.critic.load_state_dict(b["critic"])
            a.opt.load_state_dict(b["optimizer"])
    log = dict(
        seeds=SEEDS,
        terrain=args.seed,
        gpu=torch.cuda.get_device_name(),
        dt=env.dt,
        cases=CASES,
        episodes=[],
    )
    print(
        "Training on", log["gpu"], "with GPU PhysX", env.num_envs, "robots", flush=True
    )
    for i in range(3):
        cool()
        row = episode(env, agents, i)
        print(row, flush=True)
        log["episodes"].append(row)
        (OUT / f"fit-{args.seed}.json").write_text(
            json.dumps(log, indent=2, allow_nan=False)
        )
        torch.save(
            [
                dict(
                    actor=a.actor.state_dict(),
                    critic=a.critic.state_dict(),
                    optimizer=a.opt.state_dict(),
                )
                for a in agents
            ],
            OUT / f"partial-{args.seed}.pt",
        )
    (OUT / f"partial-{args.seed}.pt").replace(OUT / f"fit-{args.seed}.pt")


if __name__ == "__main__":
    train()
