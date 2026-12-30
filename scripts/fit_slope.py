"""Continue three GPU searches from the route controller on two terrain draws."""

import json
import subprocess
import time

import distance_train as tr
import torch
from foothold_plan import Planner
from local_route import Router
from route_eval import OUT as PREVIOUS
from route_eval import SEEDS, SlipMeter
from support_plane import SupportPlane

OUT = PREVIOUS.parent / "slope"
POP = 16
# Distinct training draws. Use the first fit as the prior for the second.
TRAIN = (307, 311)
STD = [
    0.28,
    0.03,
    0.025,
    0.045,
    0.044,
    0.28,
    0.055,
    0.066,
    0.06,
    0.19,
    0.016,
    0.026,
    0.009,
    0.011,
    0.24,
    0.012,
    0.28,
    0.42,
    0.22,
]
LOW = [
    3.25,
    0.095,
    0.07,
    0.15,
    0.055,
    0.8,
    -0.42,
    0.05,
    0.04,
    0.28,
    0.035,
    -0.08,
    0.068,
    0.058,
    2.55,
    0.105,
    0.20,
    0.3,
    0.25,
]
HIGH = [
    5.1,
    0.33,
    0.255,
    0.43,
    0.31,
    2.25,
    -0.08,
    0.47,
    0.54,
    1.44,
    0.14,
    0.07,
    0.106,
    0.107,
    3.65,
    0.168,
    1.6,
    2.25,
    1.0,
]


def cool():
    for _ in range(10):
        temp = int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu",
                    "--format=csv,noheader,nounits",
                ]
            ).splitlines()[0]
        )
        if temp < 83:
            return
        print("Cooling", temp, flush=True)
        time.sleep(4)
    raise RuntimeError("GPU still warm. Stop at checkpoint.")


@torch.no_grad()
def fit():
    torch.backends.cudnn.enabled = False
    args = tr.sim.get_args()
    if not args.headless or args.seed not in TRAIN:
        raise ValueError("Unexpected training map")
    OUT.mkdir(exist_ok=True)
    idx = TRAIN.index(args.seed)
    base = json.loads((PREVIOUS / "selection.json").read_text())["controllers"]
    env = tr.sim.scene(args, POP * len(SEEDS), tr.CASES)
    meter = env.slip_meter = SlipMeter(env, tr.sim.gymtorch)
    plane = SupportPlane(env.height_points)

    def tensor(x):
        return torch.tensor(x, device=env.device, dtype=torch.float32)

    mu = tensor([base[str(s)] + [0.72] for s in SEEDS])
    mu[:, 12] = 0.09
    mu[:, 16] *= 0.75
    if idx:
        prev = json.loads((OUT / "fit-307.json").read_text())
        assert len(prev["history"]) == 6
        mu = tensor(prev["history"][-1]["weights"])
    spread, low, high = map(tensor, (STD, LOW, HIGH))
    std = spread.repeat(3, 1) * (0.72 if idx else 1)
    rng = [
        torch.Generator(device=env.device).manual_seed(s + idx * 1000) for s in SEEDS
    ]
    history = []
    for gen in range(6):
        cool()
        noise = torch.stack(
            [torch.randn((POP, len(STD)), device=env.device, generator=g) for g in rng]
        )
        noise[:, 0] = 0
        pool = (mu[:, None] + noise * std[:, None]).clamp(low, high)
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
        opt = w[:, 16:].repeat_interleave(tr.CASES, dim=0)
        router = Router(env, opt[:, :2])
        router.reverse = tr.LENGTH // 2

        def step(tick, cmd, scene, opt=opt, planner=planner, router=router):
            z = scene.measured_heights if tick else scene._get_heights()
            if tick % 4 == 0:
                z, _ = plane(z, opt[:, 2:])
            return planner(tick, router(tick, cmd, z, meter.speed), scene, z)

        data = tr.rollout(env, w, gen + idx * 6, step).view(3, POP, 5)
        feet = meter.sums.view(3, POP, tr.CASES, 4, 5).sum((2, 3))
        slip = feet[:, :, 1] / feet[:, :, 0].clamp_min(0.1)
        score, travel, alive, power, tilt = data.unbind(-1)

        # Rank gains relative to this generation's incumbent on identical starts.
        # Energy and balance penalties get steeper above the incumbent.
        def excess(x):
            return (x - x[:, :1]).clamp_min(0)

        fitness = (
            score + 0.41 * travel + 2 * alive - 0.0038 * power - 1.6 * tilt - 3.0 * slip
        )
        fitness -= 0.004 * excess(power) + 2.0 * excess(tilt) + 2.5 * excess(slip)
        if meter.samples != 4 * tr.LENGTH or not torch.isfinite(fitness).all():
            raise RuntimeError("Invalid GPU rollout")
        elites = pool[
            torch.arange(3, device=env.device)[:, None], fitness.topk(5).indices
        ]
        mu = mu.lerp(elites.mean(1), 0.72)
        std = std.lerp(elites.std(1, unbiased=False), 0.5).maximum(0.18 * spread)
        history.append(
            {
                "weights": mu.tolist(),
                "results": data.tolist(),
                "slip": slip.tolist(),
                "fitness": fitness.tolist(),
            }
        )
        record = {
            "terrain": args.seed,
            "seeds": SEEDS,
            "history": history,
            "cases": tr.CASES,
            "pop": POP,
            "steps": tr.LENGTH,
            "gpu": torch.cuda.get_device_name(),
        }
        tmp = OUT / "fit.tmp"
        tmp.write_text(json.dumps(record, allow_nan=False))
        tmp.replace(OUT / f"fit-{args.seed}.json")
        print(
            "Generation",
            gen + 1,
            "incumbent",
            data[:, 0].mean(0).tolist(),
            "slip",
            slip[:, 0].mean().item(),
            flush=True,
        )


if __name__ == "__main__":
    fit()
