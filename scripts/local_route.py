"""Receding-horizon heading search in the measured 17 × 11 terrain grid."""

import math

import torch


class Router:
    def __init__(self, env, options, pilot=False):
        self.pilot = pilot
        self.bias, self.slip = options.split(1, dim=1)
        self.points = env.height_points[0, :, :2]
        angles = (
            torch.tensor([0, 25, -25, 50, -50, 75, -75, 95, -95], device=env.device)
            * math.pi
            / 180
        )
        self.cos = angles.cos()
        self.sin = angles.sin()
        self.stats = torch.zeros((len(options), 3), device=env.device)
        self.reverse = 500

    def geometry(self, target):
        unit = target / target.norm(dim=1, keepdim=True)
        left = torch.stack((-unit[:, 1], unit[:, 0]), 1)
        self.dirs = (
            unit[:, None, :] * self.cos[None, :, None]
            + left[:, None, :] * self.sin[None, :, None]
        )
        across = self.dirs @ self.points.T
        side = (
            self.dirs[:, :, 0:1] * self.points[:, 1]
            - self.dirs[:, :, 1:2] * self.points[:, 0]
        ).abs()
        self.lane = (across >= 0.09) & (across <= 0.62) & (side <= 0.24)
        self.near = self.lane & (across <= 0.4)
        self.previous = unit
        self.command = target.clone()

    def plan(self, z):
        diff = (z - z[:, 93:94]).abs()
        near = (diff[:, None, :] * self.near).amax(2)
        far = (diff[:, None, :] * self.lane).amax(2)
        # Keep the forward lane when clear. Prefer lateral movement over a
        # steep edge, and penalize flipping detours from one side to the other.
        danger = ((near - 0.055) / 0.09).clamp(0, 2) + 0.68 * (
            (far - 0.055) / 0.095
        ).clamp(0, 2)
        heading = (self.dirs * self.previous[:, None, :]).sum(2)
        # Negative bias disables turning for the straight-line ablation.
        scores = self.cos + 0.26 * heading - self.bias.clamp_min(0) * danger
        best = scores.argmax(1)
        return self.dirs.gather(1, best[:, None, None].expand(-1, 1, 2)).squeeze(
            1
        ), danger

    def __call__(self, tick, target, z, slip):
        if tick in (0, self.reverse):
            self.geometry(target)
        if tick % 12 == 0 or tick == self.reverse:
            self.previous, self.danger = self.plan(z)
        scale = (1 - self.slip * (slip - 0.075).clamp_min(0)).clamp_min(0.62)
        self.command.lerp_(
            self.previous * target.norm(dim=1, keepdim=True) * scale, 0.18
        )
        # Under load, reduce lateral movement more strongly than forward drive.
        lateral = (1 - self.slip * (slip - 0.035).clamp_min(0) * 2.5).clamp_min(0.5)
        if self.pilot:
            lateral = torch.ones_like(lateral)
        result = torch.where(
            self.bias != 0,
            torch.cat((self.command[:, :1], self.command[:, 1:] * lateral), 1),
            target,
        )
        self.stats[:, 0] += (self.previous * self.dirs[:, 0]).sum(1) < 0.98
        self.stats[:, 1] += self.danger[:, 0] > 0
        self.stats[:, 2] += 1 - scale[:, 0]
        return result
