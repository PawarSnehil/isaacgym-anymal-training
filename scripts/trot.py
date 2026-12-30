"""Directional diagonal gait. Angles are offsets from the ANYmal C stance."""

import itertools
import math

import torch


def candidates(stage):
    if stage == "fast":
        return {
            f"fast-{hz}-{stroke}-{lift}": (hz, stroke, lift)
            for hz, stroke, lift in itertools.product(
                (2.5, 3.0, 3.5), (0.22, 0.33), (0.33, 0.55)
            )
        }
    if stage == "sweep":
        return {
            f"sweep-{hz}-{stroke}-{lift}": (hz, stroke, lift)
            for hz, stroke, lift in itertools.product(
                (1.0, 1.6, 2.2), (-0.23, 0.23), (0.55, 0.85)
            )
        }
    return {
        f"trot-{hz}-{stroke}-{lift}": (hz, stroke, lift)
        for hz, stroke, lift in itertools.product(
            (1.5, 2.0, 2.5), (0.10, 0.17), (0.24, 0.44)
        )
    }


def testing(seeds):
    # Freeze settings from the development map before using either new map.
    selected = (3.0, 0.22, 0.33)
    return {
        **{f"blend-{s}": selected for s in seeds},
        "selected": selected,
        "reference": (2.2, 0.23, 0.55),
    }


class Trot:
    def __init__(self, env, params, count):
        def tensor(data):
            return torch.tensor(data, device=env.device, dtype=torch.float32)

        self.scale = env.cfg.control.action_scale
        self.dt = env.dt
        # The initial search only flexed the swing leg. All subsequent
        # experiments also extended the stance leg by up to 0.32 radians.
        self.extension = 0.0 if all(p.startswith("trot-") for p in params) else 0.32
        self.hz, self.stroke, self.lift = (
            tensor(list(params.values()))
            .T.repeat_interleave(count, dim=1)
            .unsqueeze(-1)
        )
        # Rotate the stance feet opposite to the velocity command. In the
        # body frame HAA turns about +x and HFE/KFE about +y.
        joints = [name.split("_") for name in env.dof_names]
        self.phase = tensor([1 if leg in ("LF", "RH") else -1 for leg, _ in joints])
        self.x = tensor([joint == "HFE" for _, joint in joints])
        self.y = tensor([joint == "HAA" for _, joint in joints])
        self.knee = tensor(
            [
                (1 if leg[1] == "F" else -1) * {"HAA": 0, "HFE": 0.5, "KFE": -1}[joint]
                for leg, joint in joints
            ]
        )

    def __call__(self, tick, command):
        phase = (2 * math.pi * tick * self.dt) * self.hz
        reach = self.stroke * self.phase * phase.cos()
        flex = self.lift * (self.phase * phase.sin()).clamp_min(0)
        flex += (self.phase * phase.sin()).clamp_max(0) * self.extension
        direction = command / command.norm(dim=1, keepdim=True).clamp_min(0.5)
        swing = reach * (direction[:, :1] * self.x - direction[:, 1:] * self.y)
        ramp = min(tick / 25, abs(tick - 500) / 15, 1.0)
        return (swing + flex * self.knee) * (ramp / self.scale)
