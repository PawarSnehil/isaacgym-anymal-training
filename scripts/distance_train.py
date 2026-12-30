"""Fit a low-dimensional feedback controller by cross-entropy search on GPU."""

import json
import math
from time import perf_counter

import numpy as np
import paired_eval as sim  # loads Isaac Gym before torch
import torch
from trot import Trot

OUT = sim.ROOT / "isaac_trial" / "distance"
SEEDS = (11, 19, 23)
POP = 16
CASES = 8
GENERATIONS = 12
LENGTH = 240
# Centre, initial spread, lower limit, upper limit.
SPACE = {
    "frequency": (3.1, 0.45, 2.1, 4.3),
    "forward": (0.24, 0.065, 0.08, 0.44),
    "lateral": (0.19, 0.055, 0.06, 0.34),
    "lift": (0.33, 0.105, 0.09, 0.58),
    "extension": (0.31, 0.09, 0.08, 0.52),
    "phase_shift": (0, 0.55, -1.6, 1.6),
    "stance_bias": (-0.06, 0.105, -0.34, 0.16),
    "velocity": (0.12, 0.12, -0.08, 0.48),
    "lean": (0.15, 0.18, -0.25, 0.65),
    "level": (0.35, 0.30, -0.4, 1.3),
    "damping": (0.035, 0.032, -0.04, 0.12),
    "splay": (0.04, 0.05, -0.04, 0.21),
}


class Feedback:
    def __init__(self, env, weights, count, reverse):
        self.reverse = reverse
        self.p = weights.repeat_interleave(count, dim=0).split(1, dim=1)
        self.g = Trot(env, {"basis": (3, 0.22, 0.33)}, 1)
        self.side = torch.tensor(
            [1 if x[0] == "L" else -1 for x in env.dof_names], device=env.device
        )
        self.end = torch.tensor(
            [1 if x[1] == "F" else -1 for x in env.dof_names], device=env.device
        )
        self.filtered = torch.zeros((len(weights) * count, 2), device=env.device)

    def __call__(self, tick, command, env):
        hz, ax, ay, lift, extend, delta, bias, kv, kg, level, damping, splay = self.p
        g = self.g
        phase = hz * (2 * math.pi * g.dt * tick)
        reach = g.phase * (phase + delta).cos()
        sine = g.phase * phase.sin()
        direction = command / command.norm(dim=1, keepdim=True).clamp_min(0.50)
        stride = reach * (ax * direction[:, :1] * g.x - ay * direction[:, 1:] * g.y)
        flex = lift * sine.clamp_min(0) + extend * sine.clamp_max(0)
        # Dynamic foot placement follows velocity error and the downhill axis.
        gravity = env.projected_gravity[:, :2]
        self.filtered.lerp_(env.base_lin_vel[:, :2] - command, 0.16)
        place = (kv * self.filtered + kg * gravity).clamp(-0.24, 0.24)
        offset = -place[:, :1] * g.x + (place[:, 1:] + self.side * splay) * g.y
        # Shorten legs on the high side, attenuate angular oscillation.
        omega = env.base_ang_vel
        correction = level * gravity + damping * torch.cat(
            (omega[:, 1:2], -omega[:, :1]), 1
        )
        trim = (correction[:, :1] * self.end + correction[:, 1:] * self.side).clamp(
            -0.22, 0.22
        )
        ramp = min(tick / 25, abs(tick - self.reverse) / 15, 1.0)
        return (
            (stride + flex * g.knee) * ramp
            + (offset + (bias - trim) * g.knee) * min(tick / 18, 1.0)
        ).clamp(-0.72, 0.72) / g.scale


def rollout(env, weights, gen, controller=None):
    groups = len(weights)
    controller = controller or Feedback(env, weights, CASES, LENGTH // 2)
    env.reset_idx(torch.arange(env.num_envs, device=env.device))
    env.actions.zero_()
    env.base_lin_vel[:] = env.root_states[:, 7:10]
    env.base_ang_vel[:] = env.root_states[:, 10:13]
    env.projected_gravity[:] = env.gravity_vec
    index = torch.arange(CASES, device=env.device)
    theta = (index + gen) * math.pi / 4
    speed = 0.25 + 0.15 * ((index + gen // 2) % 4)
    cmd = (torch.stack((theta.cos(), theta.sin()), 1) * speed[:, None]).repeat(
        groups, 1
    )
    alive = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    totals = torch.zeros((env.num_envs, 5), device=env.device)
    for t in range(LENGTH):
        if t == LENGTH // 2:
            cmd = -cmd
        if t == LENGTH // 2 + 28:
            env.root_states[:, 8] += (0.75 * (1 - 2 * ((index + gen) % 2))).repeat(
                groups
            )
            env.gym.set_actor_root_state_tensor(
                env.sim, sim.gymtorch.unwrap_tensor(env.root_states)
            )
        env.work.zero_()
        if env.slip_meter is not None:
            env.slip_meter.begin(alive)
        _, _, _, done, _ = env.step(controller(t, cmd, env))
        v = env.base_lin_vel[:, :2]
        along = (v * cmd).sum(1) / cmd.norm(dim=1)
        totals[:, 0] += alive
        totals[:, 1] += alive * along.clamp(-0.8, 0.8)
        totals[:, 2] += alive * env.work
        totals[:, 3] += alive * (v - cmd).square().sum(1).clamp_max(2)
        totals[:, 4] += alive * env.projected_gravity[:, :2].square().sum(1)
        alive &= ~done.bool()
    steps, travel, work, err, tilt = totals.view(groups, CASES, 5).mean(1).T
    power = work / (steps * env.dt)
    survival = alive.float().view(groups, CASES).mean(1)
    rms = (tilt / steps).sqrt()
    score = (
        travel / LENGTH
        - 0.34 * err / LENGTH
        + 0.24 * survival
        + 0.13 * steps / LENGTH
        - 0.5 * rms
        - 0.00036 * power
        - 0.0012 * (power - 145).clamp_min(0)
    )
    return torch.stack([score, travel * env.dt, survival, power, rms], 1)


@torch.no_grad()
def train():
    torch.backends.cudnn.enabled = False
    args = sim.get_args()
    if args.seed != 127 or not args.headless:
        raise ValueError("Use headless training on map 127")
    OUT.mkdir(parents=True, exist_ok=True)
    env = sim.scene(args, len(SEEDS) * POP, CASES)
    centre, spread, low, high = torch.tensor(list(SPACE.values()), device=env.device).T
    generators = [torch.Generator(device=env.device).manual_seed(s) for s in SEEDS]
    mu = centre.repeat(len(SEEDS), 1)
    sd = spread.repeat(len(SEEDS), 1)
    log = {
        "map": args.seed,
        "gpu": torch.cuda.get_device_name(),
        "seeds": SEEDS,
        "space": SPACE,
        "population": POP,
        "cases": CASES,
        "steps": LENGTH,
        "history": [],
    }
    print(env.num_envs, "GPU robots", log["gpu"], flush=True)
    start = perf_counter()
    for gen in range(GENERATIONS):
        noise = torch.stack(
            [
                torch.randn((POP, len(centre)), device=env.device, generator=r)
                for r in generators
            ]
        )
        noise[:, 0] = 0
        pool = (mu[:, None, :] + sd[:, None, :] * noise).clamp(low, high)
        metrics = rollout(env, pool.flatten(0, 1), gen).view(len(SEEDS), POP, 5)
        if not torch.isfinite(metrics).all():
            raise ValueError("Nonfinite training measurements")
        best = metrics[:, :, 0].topk(5).indices
        elite = pool[torch.arange(len(SEEDS))[:, None], best]
        mu = mu.lerp(elite.mean(1), 0.78)
        sd = sd.lerp(elite.std(1, unbiased=False), 0.55).maximum(0.16 * spread)
        record = {
            "generation": gen + 1,
            "parameters": mu.tolist(),
            "spread": sd.tolist(),
            "population_metrics": metrics.tolist(),
            "elapsed_s": perf_counter() - start,
        }
        log["history"].append(record)
        tmp = OUT / "train.tmp"
        tmp.write_text(json.dumps(log, allow_nan=False))
        tmp.replace(OUT / "train.json")
        print(
            "Generation",
            gen + 1,
            "centre [score,m,survival,W,tilt]",
            np.round(metrics[:, 0].mean(0).cpu().numpy(), 3),
            flush=True,
        )


if __name__ == "__main__":
    train()
