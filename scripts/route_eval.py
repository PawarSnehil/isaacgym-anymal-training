"""Matched original and locally routed policies, all on Isaac Gym GPU PhysX."""

import json
import os
from types import SimpleNamespace

import distance_train as tr
import torch
from foothold_config import OUT as FOOT
from foothold_config import SEEDS
from foothold_plan import Planner
from local_route import Router
from route_replay import Replay
from slip_meter import SlipMeter

OUT = FOOT.parent / "routes"
PILOT = {
    # route preference, stroke, flex, cadence, slip sensitivity, terrain threshold
    "route": (1.0, 1, 1, 1, 0, 0.15),
    "cruise": (1.25, 1, 0.84, 1.02, 0.45, 0.15),
    "pace": (1.4, 1.08, 0.87, 1.04, 0.6, 0.16),
    "sidestep": (1.7, 0.94, 0.93, 1.0, 0.35, 0.155),
    "careful": (0.92, 0.9, 0.85, 1.015, 0.45, 0.145),
}


class Experiment:
    maps = (233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293)

    def weights(self, seed):
        self.stage = os.getenv("STAGE", "pilot")
        base = json.loads((FOOT / "recovery.json").read_text())["weights"]
        self.params = {}
        self.routing = []
        self.replay = None
        if (self.stage == "test" and seed in (263, 269, 271)) or (
            self.stage == "guard" and seed in (277, 281, 283)
        ):
            selected = json.loads((OUT / "selection.json").read_text())
            self.options = dict.fromkeys(("routed", "straight", "noslip", "fade"))
            if self.stage == "guard":
                self.options["unguarded"] = None
            for name in self.options:
                for s in SEEDS:
                    w = selected["controllers"][str(s)].copy()
                    if name == "fade":
                        w = base[f"fade-{s}"] + [0.0, 0.0]
                    elif name == "straight":
                        w[16] = -1.0
                    elif name == "noslip":
                        w[17] = 0.0
                    self.params[f"{name}-{s}"] = w[:16]
                    self.routing.append(w[16:])
            return self.params
        if self.stage == "refine" and seed in (241, 251):
            # Budget extra drive by reducing the knee excursion and cadence.
            # These are multipliers on the final trained controller.
            fit = json.loads((OUT / "fit.json").read_text())["history"][-1]
            self.options = {
                # cadence, stride, knee excursion, terrain limit, risk limit
                "drive": (0.985, 1.05, 0.83, 0.151, 0.098),
                "stride": (0.955, 1.08, 0.88, 0.141, 0.092),
                "glide": (0.995, 0.99, 0.81, 0.141, 0.093),
                "compact": (0.98, 0.94, 0.84, 0.136, 0.091),
                "level": (0.965, 1.00, 0.87, 0.155, 0.088),
                "fade": None,
            }
            for name, opt in self.options.items():
                for i, s in enumerate(SEEDS):
                    w = fit["weights"][i].copy()
                    if opt:
                        hz, reach, lift, limit, risk = opt
                        w[0] *= hz
                        w[1] *= reach
                        w[2] *= reach
                        w[3] *= lift
                        w[4] *= lift
                        w[12:16] = [risk, 0.079, 3.12, limit]
                        w[17] = 1.35
                    else:
                        w = base[f"fade-{s}"] + [0.0, 0.0]
                    self.params[f"{name}-{s}"] = w[:16]
                    self.routing.append(w[16:])
            return self.params
        if self.stage == "validate" and seed in (241, 251):
            fit = json.loads((OUT / "fit.json").read_text())["history"]
            self.options = dict.fromkeys(
                ("fitted", "mid", "mix", "eco", "steady", "fade")
            )
            for name in self.options:
                for i, s in enumerate(SEEDS):
                    ref = base[f"fade-{s}"] + [0.0, 0.0]
                    w = fit[5 if name == "mid" else 9]["weights"][i].copy()
                    if name == "fade":
                        w = ref
                    elif name in ("mix", "eco", "steady"):
                        alpha = {"mix": 0.65, "eco": 0.9, "steady": 0.55}[name]
                        w[:16] = [
                            a * alpha + b * (1 - alpha) for a, b in zip(w[:16], ref)
                        ]
                        w[12:16] = [0.098, 0.078, 3.15, 0.145]
                        if name != "mix":
                            w[1] *= 0.94
                            w[2] *= 0.94
                            w[3] *= 0.92
                            w[4] *= 0.92
                            w[17] = 1.45
                        if name == "steady":
                            w[12] = 0.09
                            w[15] = 0.136
                    self.params[f"{name}-{s}"] = w[:16]
                    self.routing.append(w[16:])
            return self.params
        if self.stage != "pilot" or seed != 233:
            raise ValueError("Wrong stage or map")
        self.options = PILOT.copy()
        self.options["fade"] = (0, 1, 1, 1, 0, 0.15)
        for name, (bias, swing, lift, hz, slip, limit) in self.options.items():
            for s in SEEDS:
                w = base[f"fade-{s}"].copy()
                w[0] *= hz
                w[1] *= swing
                w[2] *= swing
                w[3] *= lift
                w[4] *= lift
                w[15] = limit
                self.params[f"{name}-{s}"] = w
                self.routing.append([bias, slip])
        return self.params

    def policy(self, env, count):
        n = len(self.params) * count
        self.meter = env.slip_meter = SlipMeter(env, tr.sim.gymtorch)
        state = SimpleNamespace(
            **{
                k: getattr(env, k)[-n:]
                for k in ("projected_gravity", "base_ang_vel", "base_lin_vel")
            }
        )
        weights = torch.tensor(list(self.params.values()), device=env.device)
        options = torch.tensor(
            self.routing, device=env.device, dtype=torch.float32
        ).repeat_interleave(count, dim=0)
        self.guard = None
        repeats = count
        if self.stage == "guard":
            # Select once per start to avoid a phase jump in mid-stride.
            z = env.measured_heights[-n:]
            relief = (z - z[:, 93:94]).abs().amax(1, keepdim=True)
            guarded = (
                torch.arange(n, device=env.device)[:, None] < 3 * len(SEEDS) * count
            )
            fallback = guarded & (relief >= 0.13)
            ref = torch.stack(
                [weights[list(self.params).index(f"fade-{s}")] for s in SEEDS]
            )
            ref = ref.repeat(len(self.options), 1).repeat_interleave(count, dim=0)
            weights = weights.repeat_interleave(count, dim=0)
            weights[:, 12:13] = torch.where(guarded, 0.090, weights[:, 12:13])
            weights = torch.where(fallback, ref, weights)
            options = torch.where(fallback, torch.zeros_like(options), options)
            repeats = 1
            self.guard = {
                "relief": relief[:count, 0].tolist(),
                "fallback": fallback[:count, 0].tolist(),
                "limit": 0.13,
                "risk": 0.090,
            }
        feedback = tr.Feedback(env, weights[:, :12], repeats, 500)
        planner = Planner(env, feedback, weights, repeats, "fresh")
        planner.dynamic = True
        self.planner = planner
        self.router = Router(env, options, self.stage == "pilot")
        if self.stage in ("test", "guard"):
            self.replay = Replay(env, n, count)

        def act(tick, target, scene):
            z = scene.measured_heights[-n:]
            cmd = self.router(tick, target, z, self.meter.speed[-n:])
            return planner(tick, cmd, state, z)

        return act

    def observe(self, tick, env, active):
        if self.replay is not None and tick % 10 == 0:
            self.replay.record(env, active, self.router, self.meter, self.planner.gain)

    def diagnostics(self):
        return {
            "settings": self.options,
            "guard": self.guard,
            "routing": dict(zip(self.params, self.routing)),
            "samples": self.meter.samples,
            "replay": self.replay.dump() if self.replay else None,
            "actions": self.router.stats.tolist(),
            "names": list(self.params),
        }

    def destination(self, seed):
        OUT.mkdir(exist_ok=True)
        return OUT / f"{self.stage}-{seed}.json"


if __name__ == "__main__":
    tr.sim.benchmark(Experiment())
