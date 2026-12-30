"""Cross-entropy fit on map 181. Independent searches share physical cases."""

import json

import distance_train as tr
import torch
from foothold_config import OUT, SEEDS
from foothold_plan import Planner

# Parameters follow distance_train.SPACE plus tilt threshold, terrain limit, brace gain.
CENTER = [
    3.85,
    0.26,
    0.18,
    0.36,
    0.23,
    1.13,
    -0.05,
    0.23,
    0.23,
    0.8,
    0.04,
    0.04,
    0.12,
    0.08,
    2.7,
]
SPREAD = [
    0.43,
    0.062,
    0.055,
    0.08,
    0.07,
    0.43,
    0.09,
    0.11,
    0.13,
    0.25,
    0.024,
    0.04,
    0.017,
    0.014,
    0.38,
]
LOW = [
    3.1,
    0.14,
    0.10,
    0.15,
    0.08,
    0.3,
    -0.26,
    0.02,
    0.02,
    0.35,
    0,
    -0.03,
    0.08,
    0.052,
    1.8,
]
HIGH = [
    4.8,
    0.43,
    0.33,
    0.54,
    0.42,
    1.85,
    0.10,
    0.43,
    0.54,
    1.3,
    0.1,
    0.17,
    0.15,
    0.118,
    3.4,
]


@torch.no_grad()
def run():
    torch.backends.cudnn.enabled = False
    args = tr.sim.get_args()
    if args.seed != 181 or not args.headless:
        raise ValueError("Map 181 only")
    pop = 16
    env = tr.sim.scene(args, len(SEEDS) * pop, tr.CASES)
    device = env.device
    rngs = [torch.Generator(device=device).manual_seed(s) for s in SEEDS]
    init, std, low, high = torch.tensor([CENTER, SPREAD, LOW, HIGH], device=device)
    mu = init.repeat(len(SEEDS), 1)
    sd = std.repeat(len(SEEDS), 1)
    history = []
    OUT.mkdir(exist_ok=True, parents=True)
    for gen in range(12):
        z = torch.stack(
            [torch.randn((pop, len(init)), generator=g, device=device) for g in rngs]
        )
        z[:, 0] = 0
        pool = (mu[:, None, :] + sd[:, None, :] * z).clamp(low, high)
        w = pool.flatten(0, 1)
        feedback = tr.Feedback(env, w[:, :12], tr.CASES, tr.LENGTH // 2)
        planner = Planner(env, feedback, w, tr.CASES, "fit")

        def act(tick, cmd, scene, planner=planner):
            z = scene._get_heights() if tick == 0 else scene.measured_heights
            return planner(tick, cmd, scene, z)

        result = tr.rollout(env, w, gen, act).view(len(SEEDS), pop, 5)
        original, travel, survival, power, tilt = result.unbind(-1)
        fitness = (
            original
            + 0.25 * travel
            + 0.25 * survival
            - 0.75 * tilt
            - 0.0014 * power
            - 0.003 * (power - 92).clamp_min(0)
        )
        if not torch.isfinite(fitness).all():
            raise ValueError("Nonfinite fitness")
        elite = pool[torch.arange(len(SEEDS))[:, None], fitness.topk(5).indices]
        mu = mu.lerp(elite.mean(1), 0.75)
        sd = sd.lerp(elite.std(1, unbiased=False), 0.5).maximum(0.2 * std)
        history.append(
            {
                "parameters": mu.tolist(),
                "population": result.tolist(),
                "fitness": fitness.tolist(),
            }
        )
        record = {
            "terrain": args.seed,
            "gpu": torch.cuda.get_device_name(),
            "seeds": SEEDS,
            "steps": tr.LENGTH,
            "cases": tr.CASES,
            "population": pop,
            "history": history,
        }
        tmp = OUT / "fit.tmp"
        tmp.write_text(json.dumps(record, allow_nan=False))
        tmp.replace(OUT / "fit.json")
        print(
            "Generation", gen + 1, "centres", result[:, 0].mean(0).tolist(), flush=True
        )


if __name__ == "__main__":
    run()
