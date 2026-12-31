import sys
from io import StringIO
from pathlib import Path
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fit_mark2_clock import fit_clock, read_pulses

HEADER = "event_id,split,x5_before_ns,x5_after_ns,reference_ns\n"


class ClockFitTest(TestCase):
    def test_epoch_precision_drift_and_independent_residual(self):
        epoch = 1_700_000_000_000_000_000
        rows = []
        for sequence, split, error in (
            (0, "fit", 0),
            (2, "fit", 0),
            (1, "holdout", 2),
            (3, "holdout", -6),
        ):
            center = epoch + sequence * 1_000_000
            reference = 50 + sequence * 1_000_025 + error
            rows.append(f"e{sequence},{split},{center - 4},{center + 4},{reference}\n")
        pulses = read_pulses(StringIO(HEADER + "".join(rows)))
        report = fit_clock(pulses, "orin-monotonic", 1)
        self.assertAlmostEqual(report["slope_offset_ppm"], 25)
        self.assertEqual(report["x5_anchor_ns"], epoch + 2_000_000)
        self.assertEqual(report["reference_anchor_ns"], 2_000_100)
        self.assertAlmostEqual(report["intercept_relative_to_reference_anchor_ns"], 0)
        self.assertAlmostEqual(report["holdout_abs_residual_ns"]["p50"], 4)
        self.assertAlmostEqual(report["holdout_abs_residual_ns"]["p95"], 5.8)
        self.assertAlmostEqual(
            report["holdout_combined_bracket_half_width_ns"]["p50"], 5.0001
        )
        self.assertTrue(report["holdout"][0]["within_bracket"])
        self.assertFalse(report["holdout"][1]["within_bracket"])

    def test_rejects_duplicate_and_reversed_pulses(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            read_pulses(StringIO(HEADER + "a,fit,0,10,20\na,holdout,15,20,30\n"))
        with self.assertRaisesRegex(ValueError, "change order"):
            read_pulses(StringIO(HEADER + "a,fit,0,10,20\nb,holdout,15,20,15\n"))

    def test_requires_independent_holdout(self):
        pulses = read_pulses(StringIO(HEADER + "a,fit,0,10,20\nb,fit,15,20,30\n"))
        with self.assertRaisesRegex(ValueError, "holdout"):
            fit_clock(pulses, "independent-truth")
