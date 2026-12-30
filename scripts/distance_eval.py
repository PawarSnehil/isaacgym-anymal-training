"""Replay candidate controllers alongside the previous gait and PPO blend."""

import json
import os
from types import SimpleNamespace

import distance_train as training
import torch
from distance_report import TEST, candidates


class Experiment:
    def weights(self, seed):
        model = json.loads((training.OUT / "train.json").read_text())
        if list(model["space"]) != list(training.SPACE):
            raise ValueError("Unexpected weights")
        self.guard = os.getenv("GUARD") == "1" and seed not in TEST
        if os.getenv("GUARD") in ("scan", "stride") and seed not in TEST:
            self.guard = os.getenv("GUARD")
        self.params = candidates(model, self.guard)
        if seed in TEST:
            lock = json.loads((training.OUT / "selection.json").read_text())
            self.params = lock["weights"]
            if not self.params:
                raise ValueError("No candidate cleared validation")
            expected = candidates(model, "stride")
            if self.params != {
                k: v for k, v in expected.items() if k.split("-")[0] == lock["method"]
            }:
                raise ValueError("Controller has changed since selection")
        return self.params

    def policy(self, env, count):
        weights = torch.tensor(list(self.params.values()), device=env.device)
        controller = training.Feedback(env, weights[:, :12], count, 500)
        # The last groups in the shared scene belong to the new controller.
        state = SimpleNamespace(
            **{
                key: getattr(env, key)[-len(self.params) * count :]
                for key in ("projected_gravity", "base_lin_vel", "base_ang_vel")
            }
        )
        if weights.shape[1] == 12:
            return lambda tick, target, scene: controller(tick, target, state)
        threshold = weights[:, 12:13].repeat_interleave(count, dim=0)
        preview = weights.shape[1] == 15
        if preview:
            height, trim = (
                weights[:, 13:].repeat_interleave(count, dim=0).split(1, dim=1)
            )
            points = env.height_points[0, :, :2]
            mask = (points[:, 0].abs() <= 0.61) & (points[:, 1].abs() <= 0.41)
            xy = points[mask]

            def ahead(cmd):
                return (cmd @ xy.T) > 0.01

        gain = torch.ones_like(threshold)

        def guarded(tick, target, scene):
            action = controller(tick, target, state)
            risk = state.projected_gravity[:, :2].norm(
                dim=1, keepdim=True
            ) + 0.035 * state.base_ang_vel[:, :2].norm(dim=1, keepdim=True)
            desired = (1 - (risk - threshold) / 0.085).clamp(0, 1)
            if preview:
                # Slow before an abrupt height change in the commanded half-plane.
                if tick in (0, 500):
                    self.look = ahead(target)
                z = scene.measured_heights[-len(target) :]
                drop = ((z[:, mask] - z[:, 93:94]).abs() * self.look).amax(
                    1, keepdim=True
                )
                desired = torch.minimum(
                    desired, ((height - drop) / 0.04 + 0.5).clamp(0, 1)
                )
            # Fast retreat to stance, slow re-entry to avoid oscillation.
            gain.add_((desired - gain).clamp(-0.23, 0.035))
            if not preview:
                return gain * action
            # While bracing, bend the uphill legs to reduce body inclination.
            slope = (
                state.projected_gravity[:, :1] * controller.end
                + state.projected_gravity[:, 1:2] * controller.side
            )
            brace = (
                (0.02 - trim * slope).clamp(-0.24, 0.43)
                * controller.g.knee
                / controller.g.scale
            )
            return gain * action + (1 - gain) * brace

        return guarded

    def destination(self, seed):
        prefix = "guard" if self.guard else "map"
        if self.guard in ("scan", "stride"):
            prefix = self.guard
        return training.OUT / f"{prefix}-{seed}.json"


if __name__ == "__main__":
    training.sim.benchmark(Experiment())
