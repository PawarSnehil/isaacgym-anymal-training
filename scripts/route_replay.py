"""World-frame path evidence, sampled before integration to exclude resets."""

import numpy as np
import torch


class Replay:
    def __init__(self, env, n, count):
        self.origin = env.root_states[-n:, :2].clone()
        cfg = env.cfg.terrain
        grid = env.terrain.heightsamples
        self.pitch = float(cfg.horizontal_scale)
        self.height = float(cfg.vertical_scale)
        self.patches = []
        # Store the native terrain samples around each matched start. The
        # planner sees only the on-board height scan, never these patches.
        for x, y in (self.origin[:count].cpu().numpy() + cfg.border_size) / self.pitch:
            ix, iy = int(x), int(y)
            ids = np.arange(-32, 33)
            z = grid[
                np.ix_(
                    (ids + ix).clip(0, len(grid) - 1),
                    (ids + iy).clip(0, grid.shape[1] - 1),
                )
            ]
            self.patches.append(
                [
                    float(x - ix),
                    float(y - iy),
                    (z.astype(int) - int(grid[ix, iy])).tolist(),
                ]
            )
        self.frames = []

    def record(self, env, active, router, meter, gain):
        n = len(self.origin)
        xy = env.root_states[-n:, :2] - self.origin
        turning = (router.previous * router.dirs[:, 0]).sum(1, keepdim=True) < 0.98
        self.frames.append(
            torch.cat(
                (
                    xy,
                    turning.float(),
                    meter.speed[-n:],
                    active[-n:, None].float(),
                    gain,
                ),
                1,
            )
        )

    def dump(self):
        return {
            "pitch": self.pitch,
            "height": self.height,
            "patches": self.patches,
            "paths": torch.stack(self.frames, 1).tolist(),
            "stride": 10,
        }
