"""Run the new and prior controllers together with matched first episodes."""

from types import SimpleNamespace

import distance_train as tr
import torch
from foothold_plan import Planner
from local_route import Router
from route_replay import Replay
from slip_meter import SlipMeter
from slope_config import (
    CONFIRM,
    OUT,
    SEEDS,
    SPEED,
    TEST,
    VALID,
    baseline,
    candidates,
    confirmation,
    fallback,
    speed_policies,
    test_policies,
)
from support_plane import SupportPlane


class Experiment:
    maps = VALID + TEST + CONFIRM + SPEED

    def weights(self, seed):
        self.confirm = seed in CONFIRM
        self.speed = seed in SPEED
        self.test = seed in TEST or self.confirm or self.speed
        self.table = test_policies() if self.test else candidates()
        if self.confirm:
            self.table = confirmation()
        if self.speed:
            self.table = speed_policies()
        assert self.table["previous"] == baseline()
        self.params = {
            f"{name}-{s}": w
            for name, rows in self.table.items()
            for s, w in zip(SEEDS, rows)
        }
        return self.params

    def policy(self, env, count):
        n = count * len(self.params)
        self.meter = env.slip_meter = SlipMeter(env, tr.sim.gymtorch)
        state = SimpleNamespace(
            **{
                k: getattr(env, k)[-n:]
                for k in ("projected_gravity", "base_ang_vel", "base_lin_vel")
            }
        )
        z = env.measured_heights[-n:]
        relief = (z - z[:, 93:94]).abs().amax(1, keepdim=True)
        self.relief = relief[:count, 0].tolist()
        self.flags = (relief[:count, 0] >= 0.13).tolist()
        prior = torch.tensor(fallback(), device=env.device).repeat(len(self.table), 1)
        params = torch.tensor(list(self.params.values()), device=env.device)
        weights = torch.where(
            relief >= 0.13,
            prior.repeat_interleave(count, 0),
            params.repeat_interleave(count, 0),
        )
        self.enabled = None
        self.replay = Replay(env, n, count) if self.test else None
        plane = SupportPlane(env.height_points)
        self.filtered = torch.zeros((n, 2), device=env.device)

        def act(tick, target, scene):
            if tick == 0:
                effective = weights
                if self.speed:
                    # Commit to a gait at the first command. Reversal keeps
                    # speed constant and cannot introduce a phase discontinuity.
                    use = (target.norm(dim=1, keepdim=True) >= 0.60) & (relief < 0.13)
                    self.enabled = use[:count, 0].tolist()
                    effective = torch.where(
                        use, weights, weights[: n // 2].repeat(2, 1)
                    )
                self.planner = Planner(
                    env,
                    tr.Feedback(env, effective[:, :12], 1, 500),
                    effective[:, :16],
                    1,
                    "fresh",
                )
                self.planner.dynamic = True
                self.router = Router(env, effective[:, 16:18])
            heights = scene.measured_heights[-n:]
            if tick % 4 == 0:
                heights, self.adjust = plane(heights, weights[:, 18:])
            cmd = self.router(tick, target, heights, self.meter.speed[-n:])
            if self.confirm and tick % 4 == 0:
                heights[-count * len(SEEDS) :] = scene.measured_heights[
                    -count * len(SEEDS) :
                ]
            return self.planner(tick, cmd, state, heights)

        return act

    def observe(self, tick, env, active):
        if tick % 4 == 0:
            valid = active[-len(self.filtered) :]
            self.filtered[:, 0] += valid
            self.filtered[:, 1] += valid & (self.adjust[:, 0] > 0.005)
        if self.replay and tick % 10 == 0:
            self.replay.record(env, active, self.router, self.meter, self.planner.gain)

    def diagnostics(self):
        return {
            "settings": list(self.table),
            "enabled": self.enabled,
            "names": list(self.params),
            "guard": {"fallback": self.flags, "relief": self.relief, "limit": 0.13},
            "samples": self.meter.samples,
            "refreshes": self.filtered.tolist(),
            "replay": self.replay.dump() if self.replay else None,
        }

    def destination(self, seed):
        return OUT / f"map-{seed}.json"


if __name__ == "__main__":
    tr.sim.benchmark(Experiment())
