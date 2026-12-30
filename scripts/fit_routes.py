"""Fit routed gait parameters with load-conditioned foot motion penalties."""

import json

import distance_train as tr
import torch
from foothold_plan import Planner
from local_route import Router
from route_eval import FOOT, OUT, SEEDS, SlipMeter


@torch.no_grad()
def fit():
    tr.torch.backends.cudnn.enabled = False
    args = tr.sim.get_args()
    if not args.headless or args.seed != 239:
        raise ValueError("Training uses map 239")
    pop = 16
    env = tr.sim.scene(args, pop * len(SEEDS), tr.CASES)
    device = env.device
    meter = env.slip_meter = SlipMeter(env, tr.sim.gymtorch)
    base = json.loads((FOOT / "recovery.json").read_text())["weights"]
    mu = torch.tensor([base[f"fade-{s}"] + [1.25, 0.9] for s in SEEDS], device=device)
    spread = torch.tensor(
        [
            0.29,
            0.035,
            0.035,
            0.046,
            0.04,
            0.32,
            0.08,
            0.085,
            0.09,
            0.19,
            0.017,
            0.03,
            0.009,
            0.01,
            0.35,
            0.016,
            0.38,
            0.4,
        ],
        device=device,
    )
    sd = spread.repeat(len(SEEDS), 1)
    low = torch.tensor(
        [
            3.55,
            0.11,
            0.08,
            0.19,
            0.09,
            0.55,
            -0.30,
            0.03,
            0.04,
            0.3,
            0.01,
            -0.04,
            0.081,
            0.060,
            2.0,
            0.115,
            0.5,
            0.2,
        ],
        device=device,
    )
    high = torch.tensor(
        [
            5.2,
            0.33,
            0.29,
            0.47,
            0.3,
            1.8,
            0.07,
            0.45,
            0.55,
            1.42,
            0.115,
            0.13,
            0.125,
            0.101,
            3.5,
            0.178,
            2.2,
            2.0,
        ],
        device=device,
    )
    rng = [torch.Generator(device=device).manual_seed(s) for s in SEEDS]
    history = []
    OUT.mkdir(exist_ok=True)
    for gen in range(10):
        noise = torch.stack(
            [torch.randn((pop, len(spread)), device=device, generator=r) for r in rng]
        )
        noise[:, 0] = 0
        pool = (mu[:, None] + noise * sd[:, None]).clamp(low, high)
        w = pool.flatten(0, 1)
        meter.reset()
        planner = Planner(
            env,
            tr.Feedback(env, w[:, :12], tr.CASES, tr.LENGTH // 2),
            w[:, :16],
            tr.CASES,
            "fresh",
        )
        planner.dynamic = True
        router = Router(env, w[:, 16:].repeat_interleave(tr.CASES, dim=0))
        router.reverse = tr.LENGTH // 2

        def step(tick, target, scene, planner=planner, router=router):
            z = scene.measured_heights if tick else scene._get_heights()
            cmd = router(tick, target, z, meter.speed)
            return planner(tick, cmd, scene, z)

        data = tr.rollout(env, w, gen, step).view(len(SEEDS), pop, 5)
        foot = meter.sums.view(len(SEEDS), pop, tr.CASES, 4, 5).sum((2, 3))
        slip = foot[:, :, 1] / foot[:, :, 0].clamp_min(0.1)
        score, travel, survival, power, tilt = data.unbind(-1)
        fitness = (
            score
            + 0.36 * travel
            + 0.35 * survival
            - 0.0028 * power
            - 0.85 * tilt
            - 3 * slip
        )
        if meter.samples != 4 * tr.LENGTH or not torch.isfinite(fitness).all():
            raise RuntimeError("Missing physics samples")
        elite = pool[torch.arange(len(SEEDS))[:, None], fitness.topk(5).indices]
        mu = mu.lerp(elite.mean(1), 0.70)
        sd = sd.lerp(elite.std(1, unbiased=False), 0.50).maximum(0.19 * spread)
        history.append(
            {
                "weights": mu.tolist(),
                "results": data.tolist(),
                "slip": slip.tolist(),
                "fitness": fitness.tolist(),
            }
        )
        tmp = OUT / "fit.tmp"
        tmp.write_text(
            json.dumps(
                {
                    "seeds": SEEDS,
                    "terrain": 239,
                    "cases": tr.CASES,
                    "steps": tr.LENGTH,
                    "pop": pop,
                    "history": history,
                    "gpu": torch.cuda.get_device_name(),
                },
                allow_nan=False,
            )
        )
        tmp.replace(OUT / "fit.json")
        print(
            "Generation",
            gen + 1,
            "metrics",
            data[:, 0].mean(0).tolist(),
            "slip",
            slip[:, 0].mean().item(),
            flush=True,
        )


if __name__ == "__main__":
    fit()
