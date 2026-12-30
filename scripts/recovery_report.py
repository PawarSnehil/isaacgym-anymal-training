"""Recompute the paired progress, push response and decision from raw GPU trials."""

import csv
import json
import math
import random
import statistics as stats
import struct

from recovery_config import (
    CONFIRM_MAPS,
    CONSECUTIVE,
    METHODS,
    OUT,
    TEST_MAPS,
    TRAIN_MAPS,
    WINDOW,
    fingerprint,
    weights,
)
from route_report import aggregate, contact_metrics, passes, pooled
from seed_report import SEEDS, reduce_rows


def read(name):
    return json.loads((OUT / name).read_text())


def training():
    history = []
    for terrain in TRAIN_MAPS:
        d = read(f"fit-{terrain}.json")
        if (
            d["terrain"] != terrain
            or d["seeds"] != list(SEEDS)
            or len(d["episodes"]) != 3
            or d["cases"] != 64
            or abs(d["dt"] - 0.02) > 1e-6
        ):
            raise ValueError("Incomplete training")
        for i, e in enumerate(d["episodes"]):
            if (
                len(e["losses"]) != 5
                or any(
                    len(b) != 3 or not all(map(math.isfinite, b)) for b in e["losses"]
                )
                or e["samples"] != 4000
                or e["push_ticks"] != [265 + 15 * i, 600, 825 - 10 * i]
                or not 0 < e["trained_cases"] <= 192
            ):
                raise ValueError("Invalid rollout")
            history.append(
                dict(
                    terrain=terrain,
                    episode=i + 1,
                    completed=sum(e["completed"]),
                    enabled=e["trained_cases"],
                    progress_m=stats.mean(e["progress_m"]),
                )
            )
    return history


def validate(d, digest):
    p = d["planner"]
    limit = struct.unpack("f", struct.pack("f", 0.13))[0]
    if (
        p["checkpoint"] != digest
        or p["names"] != list(weights())
        or p["settings"] != list(METHODS)
        or len(p["relief"]) != 32
        or p["fallback"] != [v >= limit for v in p["relief"]]
        or d["weights"] != weights()
    ):
        raise ValueError("Controller changed")
    if len(p["window"]) != len(d["rows"]) or len(p["recovery"]) != len(d["rows"]):
        raise ValueError("Missing balance sample")
    for r, first, (n, tilt, err) in zip(d["rows"], p["recovery"], p["window"]):
        expected = min(WINDOW, max(0, r["steps"] - 600 - int(not r["survived"])))
        if (
            n != expected
            or (first != 0 and not CONSECUTIVE <= first <= n)
            or not math.isfinite(tilt + err)
            or min(tilt, err) < 0
        ):
            raise ValueError("Invalid balance interval")
        r.update(
            fallback=p["fallback"][r["case"]],
            recovered=bool(first and r["survived"]),
            confirm=first,
            post_n=n,
            post_tilt=tilt,
            post_error=err,
            terrain=d["terrain"],
            speed=math.hypot(*d["first_command"][r["case"]]),
        )


def response(cases):
    n = sum(r["post_n"] for r in cases)
    if not n:
        raise ValueError("No surviving push observations")
    return dict(
        recovered=sum(r["recovered"] for r in cases),
        capped_s=stats.mean(
            (r["confirm"] if r["recovered"] else WINDOW) * 0.02 for r in cases
        ),
        post_tilt=math.sqrt(sum(r["post_tilt"] for r in cases) / n),
        post_error=math.sqrt(sum(r["post_error"] for r in cases) / n),
    )


def decision(row, base):
    return (
        passes(row, base)
        and row["recovered"] >= base["recovered"]
        and row["capped_s"] <= base["capped_s"]
        and row["post_tilt"] <= base["post_tilt"]
        and row["post_error"] <= base["post_error"]
    )


def breakdown(cases, primary):
    """Explain the shortfall without discarding falls or pooling unlike commands."""
    rows = []
    for method in ("previous", primary):
        subset = [r for r in cases if r["policy"].startswith(method + "-")]
        for label, group in (
            ("Guard active", [r for r in subset if r["fallback"]]),
            ("Residual eligible", [r for r in subset if not r["fallback"]]),
            ("Forward / reverse", [r for r in subset if r["case"] % 4 == 0]),
            ("Sideways", [r for r in subset if r["case"] % 4 == 2]),
            ("Diagonal", [r for r in subset if r["case"] % 2 == 1]),
        ):
            if group:
                rows.append(
                    dict(method=method, group=label, **reduce_rows(group, 0.02, 1000))
                )
    return rows


def paired_change(cases, maps, primary):
    """Resample physical starts within each map, keeping the three seeds together."""
    index = {(r["terrain"], r["case"], r["policy"]): r for r in cases}
    rng = random.Random(2026)
    groups = {t: [] for t in maps}
    fallback, enabled = [], []
    for t in maps:
        for i in range(32):
            diffs = [
                index[t, i, f"{primary}-{s}"]["progress_m"]
                - index[t, i, f"previous-{s}"]["progress_m"]
                for s in SEEDS
            ]
            groups[t].append(stats.mean(diffs))
            guard = index[t, i, f"previous-{SEEDS[0]}"]["fallback"]
            (fallback if guard else enabled).extend(diffs)
    draws = sorted(
        sum(sum(rng.choices(g, k=len(g))) for g in groups.values()) / 96
        for _ in range(5000)
    )
    return dict(
        delta_m=stats.mean(fallback + enabled),
        interval_m=[draws[125], draws[4874]],
        fallback_delta_m=stats.mean(fallback),
        eligible_delta_m=stats.mean(enabled),
        fallback_mean_abs_delta_m=stats.mean(map(abs, fallback)),
    )


def compute(confirm=False):
    maps, primary = (CONFIRM_MAPS, "half") if confirm else (TEST_MAPS, "ppo")
    history = training()
    files = [read(f"map-{t}.json") for t in maps]
    digest = fingerprint()
    for d in files:
        validate(d, digest)
    rows = aggregate(files, maps, weights())
    cases = [r for d in files for r in d["rows"]]
    for row in rows:
        names = {f"{row['method']}-{s}" for s in SEEDS if row["seed"] in (0, s)}
        subset = [
            r
            for r in cases
            if r["policy"] in names and row["terrain"] in (0, r["terrain"])
        ]
        row.update(response(subset))
    baseline = [r for r in cases if r["policy"] == "selected"]
    scripted = dict(
        method="scripted",
        terrain=0,
        seed=0,
        **reduce_rows(baseline, 0.02, 1000),
        **contact_metrics(baseline),
        **response(baseline),
    )
    metrics = pooled(rows)
    for method, r in metrics.items():
        seeds = [
            a["progress_m"]
            for a in rows
            if a["method"] == method and a["seed"] and not a["terrain"]
        ]
        r["seed_sd_m"] = stats.stdev(seeds)
    old, new = metrics["previous"], metrics[primary]
    failed = [
        k
        for k in (
            "power_w",
            "work_per_m",
            "tilt_rms",
            "slip",
            "capped_s",
            "post_tilt",
            "post_error",
        )
        if new[k] is None or new[k] > old[k]
    ]
    failed.extend(k for k in ("completed", "recovered") if new[k] < old[k])
    if new["progress_m"] <= old["progress_m"]:
        failed.append("progress_m")
    passed = decision(new, old)
    if passed != (not failed):
        raise ValueError("Inconsistent promotion decision")
    return dict(
        training=history,
        checkpoint=digest,
        primary=primary,
        retain=primary if passed else "previous",
        failed=failed,
        scripted=scripted,
        groups=breakdown(cases, primary),
        paired=paired_change(cases, maps, primary),
        rows=rows,
        fallback=sum(sum(d["planner"]["fallback"]) for d in files),
    )


def export(confirm):
    report = compute(confirm)
    prefix = "confirm-" if confirm else ""
    (OUT / (prefix + "report.json")).write_text(
        json.dumps(report, allow_nan=False, indent=2)
    )
    fields = "method terrain seed trials completed progress_m command_m power_w work_per_m tilt_rms slip recovered capped_s post_tilt post_error rmse seed_sd_m".split()
    with (OUT / (prefix + "scores.csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        for row in [report["scripted"], *report["rows"]]:
            w.writerow(row)
            if not row["seed"] and not row["terrain"]:
                print(
                    row["method"],
                    {k: round(row[k], 6) for k in fields[3:] if row.get(k) is not None},
                )
    print("Retain", report["retain"], "failed checks", report["failed"])


if __name__ == "__main__":
    export(False)
    export(True)
