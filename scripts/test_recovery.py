"""Replay checks for the trained residual and push response. No GPU required."""

import unittest

import recovery_report as report
from recovery_config import CONFIRM_MAPS, TEST_MAPS, TRAIN_MAPS, fingerprint
from route_report import pooled


class RecoveryTests(unittest.TestCase):
    def test_separation_and_budget(self):
        self.assertEqual(len(set(TRAIN_MAPS + TEST_MAPS + CONFIRM_MAPS)), 8)
        h = report.training()
        self.assertEqual(len(h), 6)
        self.assertTrue(all(0 < r["completed"] <= 192 for r in h))

    def test_replay(self):
        d = report.compute()
        self.assertEqual(d, report.read("report.json"))
        m = pooled(d["rows"])
        self.assertEqual(d["scripted"]["trials"], 96)
        for method, row in m.items():
            self.assertEqual(row["trials"], 288)
            self.assertLessEqual(row["recovered"], row["completed"])
            self.assertAlmostEqual(row["command_m"], 9.5, places=4)
            self.assertTrue(0.2 <= row["capped_s"] <= 2)
            self.assertGreaterEqual(row["seed_sd_m"], 0)
        for name in ("previous", "ppo"):
            group = [r for r in d["groups"] if r["method"] == name]
            self.assertEqual(sum(r["trials"] for r in group), 576)

    def test_confirmation(self):
        d = report.compute(True)
        self.assertEqual(d, report.read("confirm-report.json"))
        self.assertEqual(d["primary"], "half")
        self.assertEqual(d["checkpoint"], report.read("report.json")["checkpoint"])
        maps = [
            report.read(f"map-{t}.json")["terrain_digest"]
            for t in TEST_MAPS + CONFIRM_MAPS
        ]
        self.assertEqual(len(set(maps)), 6)
        m = pooled(d["rows"])
        self.assertEqual(report.decision(m["half"], m["previous"]), not d["failed"])

    def test_changed_checkpoint_and_impossible_recovery(self):
        d = report.read("map-419.json")
        with self.assertRaisesRegex(ValueError, "Controller"):
            report.validate(d, "stale")
        d["planner"]["recovery"][0] = 9
        with self.assertRaisesRegex(ValueError, "balance"):
            report.validate(d, fingerprint())

    def test_failures_are_capped(self):
        r = dict(recovered=False, confirm=15, post_n=25, post_tilt=0, post_error=0)
        values = report.response([r, dict(r, recovered=True, confirm=10)])
        self.assertEqual(values["recovered"], 1)
        self.assertAlmostEqual(values["capped_s"], 1.1)

    def test_faster_does_not_override_stability(self):
        b = dict(
            trials=32,
            completed=32,
            progress_m=3,
            work_per_m=400,
            power_w=60,
            tilt_rms=0.04,
            slip=0.025,
            recovered=25,
            capped_s=0.7,
            post_tilt=0.05,
            post_error=0.2,
        )
        improved = dict(b, progress_m=3.1)
        self.assertTrue(report.decision(improved, b))
        self.assertFalse(report.decision(b, b))
        for key in set(b) - {"progress_m", "trials"}:
            worse = b[key] + (-1 if key in ("completed", "recovered") else 0.001)
            with self.subTest(key=key):
                self.assertFalse(report.decision(dict(improved, **{key: worse}), b))


if __name__ == "__main__":
    unittest.main()
