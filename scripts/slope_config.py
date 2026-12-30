"""Locked validation and evaluation configurations, with no simulator dependency."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "isaac_trial"
OUT = ROOT / "slope"
SEEDS = (11, 19, 23)
VALID = (313, 317)
TEST = (331, 337, 347)
CONFIRM = (349, 353, 359)
SPEED = (367, 373, 379)


def read(name):
    return json.loads((OUT / name).read_text())


def baseline():
    previous = json.loads((ROOT / "routes" / "selection.json").read_text())[
        "controllers"
    ]
    out = [previous[str(s)] + [0.0] for s in SEEDS]
    for row in out:
        row[12] = 0.09
    return out


def fallback():
    data = json.loads((ROOT / "footholds" / "recovery.json").read_text())["weights"]
    return [data[f"fade-{s}"] + [0.0, 0.0, 0.0] for s in SEEDS]


def candidates():
    table = {"previous": baseline()}
    for label, t in (("early", 307), ("late", 311)):
        fit = read(f"fit-{t}.json")
        if (
            len(fit["history"]) != 6
            or fit["seeds"] != list(SEEDS)
            or fit["terrain"] != t
        ):
            raise ValueError("Incomplete fit")
        table[label] = fit["history"][-1]["weights"]
    for label, trained, fraction, knee, risk, turn in (
        ("economy", "late", 1.0, 0.88, 0.089, 0.74),
        ("light", "early", 0.8, 0.91, 0.088, 0.6),
        ("balanced", "late", 0.6, 0.94, 0.09, 0.53),
    ):
        table[label] = []
        for orig, learned in zip(table["previous"], table[trained]):
            w = [a + fraction * (b - a) for a, b in zip(orig, learned)]
            w[3] *= knee
            w[4] *= knee
            w[12] = risk
            w[16] *= turn
            w[18] = learned[18]
            table[label].append(w)
    # Limit simultaneous GPU physics copies on a 16 GB host.
    return {k: table[k] for k in ("previous", "economy", "balanced", "light")}


def test_policies():
    w = read("lock.json")["weights"]
    raw = [a[:18] + [0.0] for a in w]
    plane = [a[:18] + [b[18]] for a, b in zip(baseline(), w)]
    return {"previous": baseline(), "slope": w, "raw": raw, "plane": plane}


def confirmation():
    policies = test_policies()
    # Confirm the retrained gait on the unmodified scan. Also test using
    # the plane for steering alone, keeping the step gate raw.
    return {
        "previous": policies["previous"],
        "raw": policies["raw"],
        "slope": policies["slope"],
        "steer": policies["slope"],
    }


def speed_policies():
    policies = test_policies()
    return {"previous": policies["previous"], "fast": policies["raw"]}
