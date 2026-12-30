"""Search, selection and test maps are disjoint. Only test the frozen winner."""

from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "isaac_trial" / "footholds"
DEV = (173, 179, 181)
VALID = (191, 193)
TEST = (197, 199, 211)
STRESS = (211, 193)
FRESH = (223, 227, 229)
SEEDS = (11, 19, 23)
# stride, flexion, cadence, phase advance, velocity gain, terrain limit, tilt limit
PILOT = {
    "local": (0.91, 0.87, 3.7, 0.98, 0.18, 0.105, 0.115),
    "short": (0.80, 0.73, 3.95, 1.12, 0.23, 0.10, 0.11),
    "fast": (1.00, 0.80, 4.12, 1.2, 0.20, 0.11, 0.12),
    "drive": (0.93, 0.75, 3.52, 1.16, 0.31, 0.10, 0.11),
    "soft": (0.74, 0.78, 3.63, 0.95, 0.20, 0.105, 0.12),
}
BALANCE = {
    # Additional parameters tune the stance posture and response to tilt.
    "level": (0.89, 0.78, 3.93, 1.05, 0.18, 0.075, 0.115, 0.00, 2.65),
    "high": (0.89, 0.76, 3.92, 1.05, 0.19, 0.080, 0.115, -0.13, 2.7),
    "bend": (0.9, 0.8, 3.94, 1.16, 0.2, 0.080, 0.105, 0.12, 2.65),
    "quick": (0.94, 0.84, 4.3, 1.08, 0.2, 0.075, 0.12, -0.03, 2.8),
    "push": (0.76, 0.79, 3.83, 1.23, 0.25, 0.08, 0.12, -0.03, 2.7),
}
