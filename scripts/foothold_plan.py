"""Local terrain search and phase-dependent joint corrections for ANYmal C."""

import math

import torch


def choose(z, cells, offset, limit, ring):
    """Choose one of nine reachable samples per leg using a cross of neighbours."""
    n = len(z)
    center = cells[..., 0] * 11 + cells[..., 1]
    idx = (center[..., None] + ring).reshape(n, -1)
    patch = z.gather(1, idx).reshape(n, 4, 9, 5) - z[:, 93:94, None, None]
    dz = patch[:, :, :, 0]
    edge = patch.amax(-1) - patch.amin(-1)
    cost = dz.abs() + 0.65 * edge + 0.028 * offset.square().sum(-1)
    mincost, best = cost.min(-1)
    height = dz.gather(-1, best.unsqueeze(-1)).squeeze(-1)
    return offset[best], height, (mincost.amax(1, keepdim=True) / limit)


class Planner:
    def __init__(self, env, feedback, weights, count, stage):
        self.stage = stage
        self.gate_only = 0
        self.feedback = feedback
        self.ring = torch.tensor([0, -11, 11, -1, 1], device=env.device)
        self.count = count
        self.risk, self.limit, self.trim = (
            weights[:, 12:15].repeat_interleave(count, dim=0).split(1, dim=1)
        )
        self.window = None
        if weights.shape[1] == 16:
            self.window = weights[:, 15:].repeat_interleave(count, dim=0)
            self.points = env.height_points[0, :, :2]
        self.gain = torch.ones_like(self.risk)
        self.dt = env.dt
        self.joint = torch.zeros_like(self.risk).expand(-1, 12).clone()
        self.stats = torch.zeros((len(weights) * count, 3), device=env.device)
        self.steps = 0
        self.offset = torch.cartesian_prod(
            *[torch.arange(-1, 2, device=env.device)] * 2
        )
        legs = ["LF", "RF", "LH", "RH"]
        self.index = torch.tensor(
            [legs.index(k[:2]) for k in env.dof_names], device=env.device
        )
        self.stance = torch.tensor(
            [[3, 2], [3, -2], [-3, 2], [-3, -2]], device=env.device
        )
        self.center = torch.tensor([8, 5], device=env.device)
        if env.height_points.shape[1] != 187 or not torch.allclose(
            env.height_points[0, 93], torch.zeros(3, device=env.device)
        ):
            raise ValueError("Unexpected height grid")

    def refresh(self, tick, cmd, z):
        if tick in (0, self.feedback.reverse) or getattr(self, "dynamic", False):
            if self.window is not None:
                self.ahead = (
                    ((cmd @ self.points.T) > 0.01)
                    & (self.points[:, 0].abs() <= 0.61)
                    & (self.points[:, 1].abs() <= 0.41)
                )
            lead = (cmd / cmd.norm(dim=1, keepdim=True) * 1.15).round().long()
            if self.stage != "pilot":
                lead[:, 0] = (cmd[:, 0] / cmd.norm(dim=1) * 1.8).round().long()
            self.cells = (
                self.center
                + self.stance[None, :, None, :]
                + lead[:, None, None, :]
                + self.offset[None, None, :, :]
            )
        offset, dz, rough = choose(z, self.cells, self.offset, self.limit, self.ring)
        # A one-cell change requests 0.11 rad of swing correction. Joint
        # targets approximate placement and do not guarantee exact touchdown.
        g = self.feedback.g
        shift = offset[:, self.index, :]
        self.placement = (shift[:, :, 1] * g.y - shift[:, :, 0] * g.x) * 0.11
        self.vertical = dz[:, self.index].clamp(-0.07, 0.07) * 2.2 * g.knee
        self.safe = ((1.1 - rough) * 2.8).clamp(0, 1)
        if self.window is not None:
            height = ((z - z[:, 93:94]).abs() * self.ahead).amax(1, keepdim=True)
            self.safe = torch.minimum(
                self.safe, ((self.window - height) / 0.04 + 0.5).clamp(0, 1)
            )
        self.stats[:, 0] += (offset != 0).any(2).float().mean(1)
        self.stats[:, 1] += self.safe.squeeze(1)
        self.steps += 1

    def __call__(self, tick, cmd, state, z):
        if tick % 4 == 0:
            self.refresh(tick, cmd, z)
        fb = self.feedback
        g = fb.g
        action = fb(tick, cmd, state)
        swing = (g.phase * (fb.p[0] * (2 * math.pi * tick * self.dt)).sin()).clamp_min(
            0
        )
        self.joint.lerp_(self.placement, 0.22)
        correction = (self.joint * swing + self.vertical) / g.scale
        # The ablation keeps the planner's risk gate, removing only placement.
        if self.gate_only:
            correction[-self.gate_only :] = 0
        gravity = state.projected_gravity[:, :2]
        risk = gravity.norm(dim=1, keepdim=True) + 0.035 * state.base_ang_vel[
            :, :2
        ].norm(dim=1, keepdim=True)
        if self.stage in ("stress", "fresh"):
            # Only steer a swinging foot when balanced and making progress.
            # On slip or high tilt the terrain gate still protects each step.
            confidence = ((0.095 - risk) / 0.055).clamp(0, 1)
            speed = (state.base_lin_vel[:, :2] * cmd).sum(1, keepdim=True) / cmd.norm(
                dim=1, keepdim=True
            ).clamp_min(0.01)
            correction = correction * confidence * (speed / 0.18).clamp(0, 1)
        action = action + correction
        desired = torch.minimum(self.safe, (1 - (risk - self.risk) / 0.075).clamp(0, 1))
        self.gain.add_((desired - self.gain).clamp(-0.23, 0.035))
        slope = gravity[:, :1] * fb.end + gravity[:, 1:] * fb.side
        if self.stage == "pilot":
            brace = (0.02 - self.trim * slope).clamp(-0.24, 0.43) * g.knee / g.scale
        else:
            brace = (0.04 - self.trim * slope).clamp(-0.30, 0.58) * g.knee / g.scale
        self.stats[:, 2] += self.gain.squeeze(1)
        return (self.gain * action + (1 - self.gain) * brace).clamp(-1.44, 1.44)

    def summary(self):
        data = self.stats.view(-1, self.count, 3).mean(1) / self.steps
        data[:, 2] /= 4
        return {"refreshes": self.steps, "shift_clearance_gain": data.tolist()}
