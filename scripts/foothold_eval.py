"""Batch terrain-aware candidates alongside the unchanged extended gait."""

import json
import os
from types import SimpleNamespace

import distance_eval as previous
import torch
from foothold_config import BALANCE, DEV, FRESH, OUT, PILOT, SEEDS, STRESS, TEST, VALID
from foothold_plan import Planner

training = previous.training


class Study:
    def weights(self, seed):
        self.stage = os.getenv("STAGE", "pilot")
        allowed = {
            "pilot": DEV,
            "balance": DEV,
            "validate": VALID,
            "support": VALID,
            "test": TEST,
            "stress": STRESS,
            "fresh": FRESH,
        }
        if seed not in allowed[self.stage]:
            raise ValueError("Map outside the specified split")
        self.settings = {"pilot": PILOT, "balance": BALANCE}.get(
            self.stage, {k: BALANCE[k] for k in ("push", "high")}
        )
        self.source = previous.Experiment()
        base = self.source.weights(157)
        self.params = {}
        for name, (
            stride,
            lift,
            hz,
            phase,
            velocity,
            height,
            risk,
            *extra,
        ) in self.settings.items():
            for s in SEEDS:
                w = base[f"extend-{s}"].copy()
                w[0] = 0.25 * w[0] + 0.75 * hz
                w[1] *= stride
                w[2] *= stride
                w[3] *= lift
                w[4] *= lift
                w[5] = 0.2 * w[5] + 0.8 * phase
                w[7] = 0.2 * w[7] + 0.8 * velocity
                w[12] = risk
                w[13] = height
                if extra:
                    bias, trim = extra
                    w[6] = 0.2 * w[6] + bias
                    w[9] = 0.8
                    w[14] = trim
                self.params[f"{name}-{s}"] = w
        if self.stage in ("validate", "support", "test", "stress", "fresh"):
            fit = json.loads((OUT / "fit.json").read_text())
            if (
                len(fit["history"]) != 12
                or fit["seeds"] != list(SEEDS)
                or fit["terrain"] != 181
            ):
                raise ValueError("Incomplete planner fit")
            for name, gen, scale in (
                ("early", 6, 1.0),
                ("trained", 12, 1.0),
                ("thrift", 12, 0.87),
            ):
                self.settings[name] = [gen, scale]
                for s, w in zip(SEEDS, fit["history"][gen - 1]["parameters"]):
                    self.params[f"{name}-{s}"] = [
                        v * scale if i in (1, 2, 3, 4) else v for i, v in enumerate(w)
                    ]
        if self.stage in ("support", "test", "stress", "fresh"):
            self.params = {}
            # Generation, stride scale, tilt threshold, local height limit,
            # bracing gain and forward support window limit in metres.
            self.settings = {
                "edge": (12, 0.90, 0.103, 0.080, 2.95, 0.135),
                "brake": (12, 0.86, 0.094, 0.075, 3.20, 0.11),
                "terrain": (12, 0.94, 0.100, 0.078, 2.90, 0.15),
                "stable": (6, 0.94, 0.106, 0.078, 3.05, 0.12),
                "energy": (12, 0.80, 0.102, 0.082, 3.10, 0.125),
            }
            if self.stage in ("stress", "fresh"):
                self.settings = {
                    "fade": (12, 0.94, 0.100, 0.078, 2.90, 0.15),
                    "reach": (12, 0.96, 0.105, 0.088, 3.10, 0.166),
                    "pace": (12, 0.91, 0.112, 0.092, 3.05, 0.18),
                    "shift": (12, 0.90, 0.118, 0.096, 3.0, 0.19),
                    "light": (12, 0.84, 0.11, 0.09, 3.15, 0.168),
                }
            for name, (gen, scale, risk, height, trim, window) in self.settings.items():
                for s, w in zip(SEEDS, fit["history"][gen - 1]["parameters"]):
                    p = [
                        v * scale if i in (1, 2, 3, 4) else v
                        for i, v in enumerate(w[:12])
                    ]
                    self.params[f"{name}-{s}"] = p + [risk, height, trim, window]
        if self.stage in ("test", "fresh"):
            lock = json.loads(
                (
                    OUT
                    / ("recovery.json" if self.stage == "fresh" else "selection.json")
                ).read_text()
            )
            name = lock["winner"]
            expected = {f"{name}-{s}": self.params[f"{name}-{s}"] for s in SEEDS}
            if expected != lock["weights"]:
                raise ValueError("Weights changed after validation")
            self.settings = {name: self.settings[name], "gate": self.settings[name]}
            self.params = {
                **expected,
                **{f"gate-{s}": w for s, w in zip(SEEDS, expected.values())},
            }
        self.params.update(base)
        return self.params

    maps = DEV + VALID + TEST + FRESH

    def policy(self, env, count):
        baseline = self.source.policy(env, count)
        n = len(self.settings) * len(SEEDS) * count
        start = env.num_envs - n - len(SEEDS) * count
        section = slice(start, start + n)
        state = SimpleNamespace(
            **{
                k: getattr(env, k)[section]
                for k in ("projected_gravity", "base_ang_vel", "base_lin_vel")
            }
        )
        weights = torch.tensor(
            list(self.params.values())[: -len(SEEDS)], device=env.device
        )
        feedback = training.Feedback(env, weights[:, :12], count, 500)
        self.planner = Planner(env, feedback, weights, count, self.stage)
        if self.stage in ("test", "fresh"):
            self.planner.gate_only = len(SEEDS) * count

        def act(tick, target, scene):
            planned = self.planner(
                tick, target[:n], state, scene.measured_heights[section]
            )
            original = baseline(tick, target[n:], scene)
            return torch.cat((planned, original))

        return act

    def diagnostics(self):
        return {"settings": self.settings, **self.planner.summary()}

    def destination(self, seed):
        OUT.mkdir(exist_ok=True)
        return OUT / f"{self.stage}-{seed}.json"


if __name__ == "__main__":
    training.sim.benchmark(Study())
