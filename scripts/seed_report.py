"""Reduce paired rollouts. This file needs only the Python standard library."""

import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "isaac_trial"
SEEDS = (11, 19, 23)
TERRAINS = (103, 107)
METHODS = ("baseline", "filtered", "efficient")
TRAINED = {f"{name}-{seed}" for seed in SEEDS for name in ("baseline", "efficient")}
POLICIES = {f"{name}-{seed}" for seed in SEEDS for name in METHODS} | {"stance"}


def verify(d, terrains=TERRAINS, policies=POLICIES):
    if d.get("start") != "pre-integration":
        raise ValueError("Unmatched start protocol")
    if d["terrain"] not in terrains or set(d["training"]) != TRAINED:
        raise ValueError("Unexpected protocol")
    if d["horizon"] != 1000 or abs(d["dt"] - 0.02) > 1e-6:
        raise ValueError("Unexpected timestep")
    for key, run in d["training"].items():
        if (
            run["transitions"] != 76800
            or not run["gpu_physics"]
            or not run["gpu_pipeline"]
        ):
            raise ValueError("Inconsistent training budget")
        if key != f"{run['variant']}-{run['seed']}":
            raise ValueError("Mislabeled policy")
    expected = {(p, i) for p in policies for i in range(32)}
    for r in d["rows"]:
        pair = (r["policy"], r["case"])
        if pair not in expected:
            raise ValueError(f"Duplicate or unknown case {pair}")
        expected.remove(pair)
        n = r["steps"]
        if not 1 <= n <= d["horizon"] or (r["survived"] and n != d["horizon"]):
            raise ValueError("Inconsistent survival")
        if any(
            not math.isfinite(r[k]) or r[k] < 0
            for k in ("work_j", "error_sq", "demand_m", "tilt_sq")
        ):
            raise ValueError("Invalid physical value")
        requested = math.hypot(*d["first_command"][r["case"]]) * d["dt"] * n
        if not math.isfinite(r["progress_m"]) or not math.isclose(
            r["demand_m"], requested, abs_tol=0.001
        ):
            raise ValueError("Velocity integration mismatch")
    if expected:
        raise ValueError("Missing measurements")


def reduce_rows(rows, dt, horizon):
    seconds = sum(r["steps"] for r in rows) * dt
    work = sum(r["work_j"] for r in rows)
    travel = sum(r["progress_m"] for r in rows)
    # A failed robot contributes zero velocity for the rest of the command.
    error = sum(r["error_sq"] + (horizon - r["steps"]) * r["speed"] ** 2 for r in rows)
    return {
        "trials": len(rows),
        "completed": sum(r["survived"] for r in rows),
        "duration": seconds / len(rows),
        "power_w": work / seconds,
        "work_j": work / len(rows),
        "rmse": math.sqrt(error / (horizon * len(rows))),
        "progress_m": travel / len(rows),
        "command_m": mean(r["speed"] * dt * horizon for r in rows),
        "work_per_m": work / travel if travel > 0 else None,
        "tilt_rms": math.sqrt(sum(r["tilt_sq"] for r in rows) * dt / seconds),
    }


def aggregate(files):
    for d in files:
        verify(d)
    if (
        sorted(d["terrain"] for d in files) != list(TERRAINS)
        or len({d["terrain_digest"] for d in files}) != 2
    ):
        raise ValueError("Expected two different test maps")
    ref = files[0]
    if any(d["training"] != ref["training"] for d in files):
        raise ValueError("Checkpoint changed during testing")
    rows = [
        dict(r, terrain=d["terrain"], speed=math.hypot(*d["first_command"][r["case"]]))
        for d in files
        for r in d["rows"]
    ]
    output = []
    for terrain in (0, *TERRAINS):
        for method in (*METHODS, "stance"):
            for seed in (0,) if method == "stance" else (0, *SEEDS):
                policies = (
                    {method}
                    if method == "stance"
                    else {f"{method}-{k}" for k in SEEDS if not seed or k == seed}
                )
                subset = [
                    r
                    for r in rows
                    if r["policy"] in policies
                    and (not terrain or r["terrain"] == terrain)
                ]
                metrics = reduce_rows(subset, ref["dt"], ref["horizon"])
                output.append(
                    dict(terrain=terrain, method=method, seed=seed, **metrics)
                )
    return {
        "training": ref["training"],
        "metrics": output,
        "maps": {d["terrain"]: d["terrain_digest"] for d in files},
    }


def walking():
    """Keep parameter search and independent evaluation on separate maps."""
    dev = []
    tests = []
    source = json.loads((ROOT / "paired-103.json").read_text())["training"]
    expected = {"reference", "selected"} | {f"blend-{s}" for s in SEEDS}
    digests = {}
    for tag, terrain in (
        ("gait", 101),
        ("sweep", 101),
        ("fast", 101),
        ("walking", 109),
        ("walking", 113),
    ):
        d = json.loads((ROOT / f"{tag}-{terrain}.json").read_text())
        dev_map = terrain == 101
        policies = set(d["gait"])
        if (dev_map and len(policies) != 12) or (not dev_map and policies != expected):
            raise ValueError("Missing controller")
        verify(d, [terrain], policies)
        if (
            d["training"] != source
            or digests.setdefault(terrain, d["terrain_digest"]) != d["terrain_digest"]
        ):
            raise ValueError("Maps or checkpoints changed")
        if not dev_map and (
            d["residual_gain"] != 0.25
            or any(d["gait"][p] != [3.0, 0.22, 0.33] for p in policies - {"reference"})
            or d["gait"]["reference"] != [2.2, 0.23, 0.55]
        ):
            raise ValueError("Walking parameters changed")
        rows = [
            dict(r, terrain=terrain, speed=math.hypot(*d["first_command"][r["case"]]))
            for r in d["rows"]
        ]
        if dev_map:
            for p in sorted(policies):
                metrics = reduce_rows(
                    [r for r in rows if r["policy"] == p], d["dt"], d["horizon"]
                )
                dev.append(dict(policy=p, settings=d["gait"][p], **metrics))
        else:
            tests.extend(rows)
    if len(set(digests.values())) != 3:
        raise ValueError("Expected new terrain maps")
    chosen = min(
        (r for r in dev if r["completed"] >= 24 and r["progress_m"] >= 1),
        key=lambda r: r["work_per_m"],
    )
    if chosen["settings"] != [3.0, 0.22, 0.33]:
        raise ValueError("Development result changed. Review frozen parameters.")
    metrics = []
    for terrain in (0, 109, 113):
        for method in (
            "reference",
            "selected",
            "blend",
            "blend-11",
            "blend-19",
            "blend-23",
        ):
            subset = [
                r
                for r in tests
                if (not terrain or r["terrain"] == terrain)
                and (
                    r["policy"] == method
                    or (method == "blend" and r["policy"].startswith("blend-"))
                )
            ]
            metrics.append(
                dict(
                    terrain=terrain,
                    method=method,
                    **reduce_rows(subset, d["dt"], d["horizon"]),
                )
            )
    return {"maps": digests, "development": dev, "metrics": metrics}


if __name__ == "__main__":
    result = aggregate(
        [json.loads((ROOT / f"paired-{s}.json").read_text()) for s in TERRAINS]
    )
    for r in result["metrics"]:
        if not r["terrain"]:
            print(
                r["method"],
                r["seed"],
                r["completed"],
                *[
                    round(r[k], 4)
                    for k in ("power_w", "rmse", "progress_m", "tilt_rms", "duration")
                ],
            )
    (ROOT / "comparison.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    if all((ROOT / f"walking-{t}.json").exists() for t in (109, 113)):
        (ROOT / "walking.json").write_text(
            json.dumps(walking(), allow_nan=False, indent=2)
        )
