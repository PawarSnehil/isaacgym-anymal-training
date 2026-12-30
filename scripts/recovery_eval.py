"""Matched 20 s trials using the final actor means, with no exploration."""

import recovery as rl
import torch
from recovery_config import (
    CONFIRM_MAPS,
    CONSECUTIVE,
    LIMIT,
    METHODS,
    OUT,
    SPEED_TOL,
    TEST_MAPS,
    WINDOW,
    fingerprint,
    weights,
)


class Experiment:
    maps = TEST_MAPS + CONFIRM_MAPS

    def weights(self, seed):
        self.params = weights()
        self.digest = fingerprint()
        return self.params

    def policy(self, env, count):
        self.ctl = ctl = rl.Controller(env, count, len(METHODS))
        self.before = torch.zeros_like(env.base_lin_vel[:, :2])
        self.run = torch.zeros(env.num_envs, device=env.device, dtype=torch.int32)
        self.first = torch.zeros_like(self.run)
        self.sums = torch.zeros(env.num_envs, 3, device=env.device)
        actors = []
        for model in torch.load(OUT / "fit-409.pt", map_location=env.device):
            actor = rl.network(4).to(env.device)
            actor.load_state_dict(model["actor"])
            actors.append(actor.eval())
        n = count * len(actors)
        zero = torch.zeros(n, 4, device=env.device)

        def act(tick, target, scene):
            if tick % rl.HOLD == 0:
                # Query each policy on its own trajectory, including the half-gain arm.
                x = ctl.observe(target)[n:].split(count)
                u = [a(v).tanh() for a, v in zip(actors * 2, x)]
                self.action = torch.cat([zero, *u[:3], *(a * 0.5 for a in u[3:])])
            return ctl.step(tick, target, self.action)

        return act

    def observe(self, tick, env, active):
        # Called before integration. Tick 601 is the first *post*-push state.
        v = env.base_lin_vel[:, :2]
        if 550 <= tick < 600:
            self.before.add_(v, alpha=1 / 50)
        if 600 < tick <= 600 + WINDOW:
            tilt = env.projected_gravity[:, :2].norm(dim=1)
            error = (v - self.before).norm(dim=1)
            ok = active & (tilt < LIMIT) & (error < SPEED_TOL)
            self.run = (self.run + 1) * ok
            self.first = torch.where(
                (self.first == 0) & (self.run >= CONSECUTIVE), tick - 600, self.first
            )
            self.sums[:, 0] += active
            self.sums[:, 1] += active * tilt.square()
            self.sums[:, 2] += active * error.square()

    def diagnostics(self):
        if fingerprint() != self.digest:
            raise RuntimeError("Checkpoint changed during test")
        return dict(
            settings=list(METHODS),
            names=list(self.params),
            samples=self.ctl.meter.samples,
            checkpoint=self.digest,
            relief=self.ctl.relief[:32, 0].tolist(),
            fallback=(~self.ctl.allow[:32, 0]).tolist(),
            recovery=self.first.tolist(),
            window=self.sums.tolist(),
        )

    def destination(self, seed):
        return OUT / f"map-{seed}.json"


if __name__ == "__main__":
    rl.tr.sim.benchmark(Experiment())
