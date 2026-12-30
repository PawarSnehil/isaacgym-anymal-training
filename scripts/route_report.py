"""Validate, aggregate and compare the exact same terrain and commanded paths."""

import json
import math
import sys
from statistics import mean

from distance_report import REFERENCE, acceptable, pooled
from seed_report import ROOT, SEEDS, reduce_rows, verify

OUT = ROOT / "routes"
FEET = ("LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT")
VALID = (241, 251)
TEST = (263, 269, 271)


def read(name):
    return json.loads((OUT / name).read_text())


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False))


def contact_metrics(cases):
    if not cases:
        raise ValueError("No stance samples")
    sums = {
        foot: [sum(row["feet"][foot][j] for row in cases) for j in range(5)]
        for foot in FEET
    }
    stance, slip, raw, fast, loaded = map(sum, zip(*sums.values()))
    if stance <= 0:
        raise ValueError("No stance samples")
    return {
        "slip": slip / stance,
        "slip_m": slip / len(cases),
        "center_speed": raw / stance,
        "fast_fraction": fast / stance,
        "contact_s": stance / len(cases),
        "loaded_s": loaded / len(cases),
        # A fall can precede the first contact of one leg. Missing stance
        # contributes no time to the pooled denominator and has no foot rate.
        "feet": {foot: v[1] / v[0] if v[0] else None for foot, v in sums.items()},
    }


def check(d, t, expected):
    verify(d, [t], expected | REFERENCE)
    if d["planner"]["samples"] != 4000:
        raise ValueError("Substep sampling missing")
    for r in d["rows"]:
        if set(r["feet"]) != set(FEET):
            raise ValueError("Missing foot")
        for stance, slide, raw, fast, loaded in r["feet"].values():
            if not (
                0 <= fast <= stance <= loaded <= r["steps"] * d["dt"] + 0.002
                and math.isfinite(slide + raw)
                and min(slide, raw) >= 0
            ):
                raise ValueError("Inconsistent contact measurements")


def evaluate(stage, maps):
    files = [read(f"{stage}-{t}.json") for t in maps]
    previous = json.loads((ROOT / "footholds" / "recovery.json").read_text())["weights"]
    return aggregate(files, maps, previous)


def aggregate(files, maps, previous):
    methods = list(files[0]["planner"]["settings"])
    expected = {f"{m}-{s}" for s in SEEDS for m in methods}
    if len({d["terrain_digest"] for d in files}) != len(files):
        raise ValueError("Repeated map")
    for d, t in zip(files, maps):
        check(d, t, expected)
        if (
            d["planner"].get("routing") != files[0]["planner"].get("routing")
            or d["training"] != files[0]["training"]
        ):
            raise ValueError("Changed routing or training")
        if d["weights"] != files[0]["weights"] or any(
            d["weights"][k] != v for k, v in previous.items()
        ):
            raise ValueError("Changed controller")
    out = []
    for t in (0, *maps):
        subset = [d for d in files if not t or t == d["terrain"]]
        for method in methods:
            for s in (0, *SEEDS):
                tags = [f"{method}-{x}" for x in SEEDS if s in (0, x)]
                cases = [
                    dict(r, speed=math.hypot(*d["first_command"][r["case"]]))
                    for d in subset
                    for r in d["rows"]
                    if r["policy"] in tags
                ]
                scores = reduce_rows(cases, files[0]["dt"], 1000)
                trace = [
                    [
                        mean(d["trace"][k][i][j] for d in subset for k in tags)
                        for j in range(3)
                    ]
                    for i in range(20)
                ]
                out.append(
                    dict(
                        method=method,
                        terrain=t,
                        seed=s,
                        trace=trace,
                        **scores,
                        **contact_metrics(cases),
                    )
                )
    return out


def display(rows):
    methods = pooled(rows)
    print(
        "Method    full trials    m   W   J/m    tilt     slip    fast fraction   speed RMSE   passes"
    )
    for name, r in methods.items():
        print(
            name,
            r["completed"],
            r["trials"],
            *(
                round(r[k] or 0, 4)
                for k in (
                    "progress_m",
                    "power_w",
                    "work_per_m",
                    "tilt_rms",
                    "slip",
                    "fast_fraction",
                    "rmse",
                )
            ),
            passes(r, methods["fade"]),
        )


def passes(row, base):
    return acceptable(row, base) and row["slip"] <= base["slip"]


def selection():
    eligible = []
    metrics = {}
    for stage in ("validate", "refine"):
        methods = pooled(evaluate(stage, VALID))
        metrics[stage] = methods
        for k, row in methods.items():
            if passes(row, methods["fade"]):
                eligible.append((row["progress_m"], stage, k))
    if not eligible:
        raise ValueError("Keep the previous planner")
    _, stage, k = max(eligible)
    d = read(f"{stage}-{VALID[0]}.json")
    weights = {}
    for s in SEEDS:
        tag = f"{k}-{s}"
        weights[str(s)] = d["weights"][tag] + d["planner"]["routing"][tag]
    return {"stage": stage, "winner": k, "controllers": weights, "validation": metrics}


if __name__ == "__main__":
    if sys.argv[1] == "select":
        lock = selection()
        if (OUT / "selection.json").exists() and read("selection.json") != lock:
            raise ValueError("Existing selection changed")
        write("selection.json", lock)
        print("Frozen", lock["stage"], lock["winner"])
    else:
        display(evaluate(sys.argv[1], [int(t) for t in sys.argv[2:]]))
