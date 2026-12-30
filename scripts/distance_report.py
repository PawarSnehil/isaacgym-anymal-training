"""Recompute controller selection and independent test results from raw trials."""

import json
import math
import statistics as stats

from seed_report import ROOT, SEEDS, reduce_rows, verify

OUT = ROOT / "distance"
VALID = (149, 151)
TEST = (157, 163, 167)
OPTIONS = {
    "early": (6, 1.0),
    "late": (9, 1.0),
    "full": (12, 1.0),
    "quiet": (12, 0.85),
    "light": (12, 0.7),
}
REFERENCE = {f"blend-{s}" for s in SEEDS} | {"selected"}
GUARDS = {
    "steady": (12, 1.0, 0.065),
    "brisk": (12, 1.0, 0.10),
    "soft": (12, 0.85, 0.075),
    "compact": (6, 0.92, 0.06),
    "level": (6, 1.0, 0.095),
}


PREVIEW = {
    # generation, stride scale, tilt threshold, height variation, trim gain
    "scan": (12, 1.0, 0.10, 0.08, 0.9),
    "low": (12, 1.0, 0.09, 0.055, 1.5),
    "mid": (12, 1.0, 0.10, 0.11, 1.4),
    "wide": (12, 1.0, 0.11, 0.15, 1.6),
    "quick": (6, 1.0, 0.09, 0.09, 1.4),
}

STRIDES = {
    "wide": PREVIEW["wide"],
    "reach": (12, 1.14, 0.13, 0.115, 1.55),
    "extend": (12, 1.28, 0.14, 0.11, 1.5),
    "pace": (12, 1.18, 0.16, 0.135, 1.5),
    "stride": (12, 1.08, 0.17, 0.12, 1.5),
}


def candidates(model, guard=False):
    if (
        len(model["history"]) != 12
        or model["seeds"] != list(SEEDS)
        or model["population"] != 16
        or model["map"] != 127
    ):
        raise ValueError("Missing training data")
    weights = {}
    settings = PREVIEW if guard == "scan" else GUARDS if guard else OPTIONS
    if guard == "stride":
        settings = STRIDES
    for name, (gen, scale, *gate) in settings.items():
        for seed, w in zip(SEEDS, model["history"][gen - 1]["parameters"]):
            weights[f"{name}-{seed}"] = [
                x * scale if i in (1, 2, 3, 4) else x for i, x in enumerate(w)
            ] + gate
            if name in ("pace", "stride"):
                params = weights[f"{name}-{seed}"]
                params[1] *= 1.12
                params[2] *= 1.27
                params[5] = 0.5 * params[5] + 0.55
    return weights


def read(name):
    return json.loads((OUT / name).read_text())


def acceptable(row, base):
    return (
        row["completed"] / row["trials"] >= base["completed"] / base["trials"]
        and row["work_per_m"] is not None
        and row["work_per_m"] <= base["work_per_m"]
        and row["power_w"] <= base["power_w"]
        and row["tilt_rms"] <= base["tilt_rms"]
        and row["progress_m"] > base["progress_m"]
    )


def summarize(maps, weights, prefix="map"):
    files = [read(f"{prefix}-{t}.json") for t in maps]
    names = ["blend", "selected"] + list(
        dict.fromkeys(p.split("-")[0] for p in weights)
    )
    for t, d in zip(maps, files):
        verify(d, [t], REFERENCE | set(weights))
        if (
            d["weights"] != weights
            or d["training"] != files[0]["training"]
            or d["residual_gain"] != 0.25
        ):
            raise ValueError("Controllers changed between maps")
    if len({d["terrain_digest"] for d in files}) != len(files):
        raise ValueError("Repeated map")
    output = []
    for terrain in (0, *maps):
        subset = [d for d in files if not terrain or d["terrain"] == terrain]
        for method in names:
            for seed in (0,) if method == "selected" else (0, *SEEDS):
                policies = (
                    [method]
                    if method == "selected"
                    else [f"{method}-{s}" for s in SEEDS if seed in (0, s)]
                )
                rows = [
                    dict(r, speed=math.hypot(*d["first_command"][r["case"]]))
                    for d in subset
                    for r in d["rows"]
                    if r["policy"] in policies
                ]
                scores = reduce_rows(rows, files[0]["dt"], 1000)
                traces = [d["trace"][p] for d in subset for p in policies]
                series = [
                    [stats.mean(trace[i][j] for trace in traces) for j in range(3)]
                    for i in range(20)
                ]
                for end, value in zip(
                    series[-1],
                    (
                        scores["progress_m"],
                        scores["work_j"],
                        scores["completed"] / scores["trials"],
                    ),
                ):
                    if not math.isclose(end, value, rel_tol=1e-5, abs_tol=1e-5):
                        raise ValueError("Trace mismatch")
                output.append(
                    dict(
                        terrain=terrain,
                        method=method,
                        seed=seed,
                        trace=series,
                        **scores,
                    )
                )
    return output


def pooled(rows):
    return {r["method"]: r for r in rows if not r["seed"] and not r["terrain"]}


def select(model):
    params = candidates(model, "stride")
    validation = summarize(VALID, params, "stride")
    groups = pooled(validation)
    eligible = [
        n
        for n in STRIDES
        if acceptable(groups[n], groups["blend"])
        and groups[n]["completed"] >= groups["wide"]["completed"]
    ]
    winner = max(eligible, key=lambda n: groups[n]["progress_m"], default=None)
    weights = {k: v for k, v in params.items() if k.split("-")[0] == winner}
    return {"method": winner, "weights": weights, "validation": validation}


def display(rows):
    for method, r in pooled(rows).items():
        print(
            method,
            r["completed"],
            r["trials"],
            *(
                round(r[k] or 0, 4)
                for k in (
                    "progress_m",
                    "power_w",
                    "work_per_m",
                    "tilt_rms",
                    "rmse",
                    "duration",
                )
            ),
        )


if __name__ == "__main__":
    import sys

    locked = select(read("train.json"))
    display(locked["validation"])
    print("Selected", locked["method"])
    if sys.argv[1:] == ["select"]:
        (OUT / "selection.json").write_text(json.dumps(locked, allow_nan=False))
    elif sys.argv[1:] == ["report"]:
        if locked != read("selection.json") or not locked["weights"]:
            raise ValueError("No matching frozen selection")
        test = summarize(TEST, locked["weights"])
        display(test)
        groups = pooled(test)
        winner = locked["method"]
        decision = acceptable(groups[winner], groups["blend"])
        print("Passed on pooled test:", decision)
        report = dict(**locked, test=test, passed=decision)
        (OUT / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    else:
        raise SystemExit("Specify select or report")
