"""Freeze training and evaluation conditions before scoring the test maps."""

import hashlib

from slope_config import ROOT, SEEDS, baseline

OUT = ROOT / "ppo_recovery"
TRAIN_MAPS = (401, 409)
TEST_MAPS = (419, 421, 431)
CONFIRM_MAPS = (433, 439, 443)
METHODS = ("previous", "ppo", "half")
LIMIT = 0.10
SPEED_TOL = 0.20
CONSECUTIVE = 10
WINDOW = 100


def weights():
    return {
        f"{method}-{s}": row for method in METHODS for s, row in zip(SEEDS, baseline())
    }


def fingerprint():
    model = OUT / "fit-409.pt"
    if model.exists():
        return hashlib.sha256(model.read_bytes()).hexdigest()
    # The public replay checks the recorded identity without shipping weights.
    return (OUT / "fit-409.sha256").read_text().strip()
