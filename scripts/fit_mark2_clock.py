#!/usr/bin/env python3
"""Fit an affine clock mapping from manually matched Mark2 and reference pulses."""

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class Pulse:
    event_id: str
    split: str
    before_ns: int
    after_ns: int
    reference_ns: int

    @property
    def doubled_midpoint(self):
        return self.before_ns + self.after_ns


COLUMNS = ("event_id", "split", "x5_before_ns", "x5_after_ns", "reference_ns")


def read_pulses(source):
    rows = csv.DictReader(source)
    if (
        not rows.fieldnames
        or len(rows.fieldnames) != len(COLUMNS)
        or set(rows.fieldnames) != set(COLUMNS)
    ):
        raise ValueError("expected CSV columns " + ",".join(COLUMNS))
    pulses = []
    event_ids = set()
    for row in rows:
        try:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("expected one field per CSV column")
            event_id = row["event_id"].strip()
            if not event_id or event_id in event_ids:
                raise ValueError("event_id must be present and unique")
            split = row["split"].strip()
            if split not in ("fit", "holdout"):
                raise ValueError("split must be fit or holdout")
            before, after, reference = (int(row[key]) for key in COLUMNS[2:])
            if before < 0 or after <= before or reference < 0:
                raise ValueError(
                    "clock values must be nonnegative with x5_before_ns < x5_after_ns"
                )
        except ValueError as error:
            raise ValueError(f"CSV row {rows.line_num}: {error}") from error
        pulses.append(Pulse(event_id, split, before, after, reference))
        event_ids.add(event_id)
    pulses.sort(key=lambda pulse: pulse.doubled_midpoint)
    for first, second in pairwise(pulses):
        if (
            first.reference_ns >= second.reference_ns
            or first.after_ns > second.before_ns
        ):
            raise ValueError(
                "pulse brackets or reference times overlap or change order"
            )
    return pulses


def percentiles(values):
    values = sorted(values)

    def percentile(fraction):
        index = fraction * (len(values) - 1)
        low, high = math.floor(index), math.ceil(index)
        return values[low] + (values[high] - values[low]) * (index - low)

    return {"p50": percentile(0.50), "p95": percentile(0.95), "max": values[-1]}


def fit_clock(pulses, reference_clock, reference_uncertainty_ns=0):
    fit = [pulse for pulse in pulses if pulse.split == "fit"]
    holdout = [pulse for pulse in pulses if pulse.split == "holdout"]
    if len(fit) < 2 or not holdout:
        raise ValueError(
            "need at least two fit pulses and one independent holdout pulse"
        )
    if reference_uncertainty_ns < 0:
        raise ValueError("reference uncertainty must be nonnegative")

    origin = fit[len(fit) // 2]
    x5_anchor = origin.doubled_midpoint // 2
    reference_anchor = origin.reference_ns

    def midpoint_delta(pulse):
        return (pulse.doubled_midpoint - 2 * x5_anchor) / 2

    x = [midpoint_delta(pulse) for pulse in fit]
    y = [pulse.reference_ns - reference_anchor for pulse in fit]
    center_x, center_y = mean(x), mean(y)
    variance = math.fsum((value - center_x) ** 2 for value in x)
    if not variance:
        raise ValueError("fit pulses must span distinct camera times")
    slope = math.fsum((a - center_x) * (b - center_y) for a, b in zip(x, y)) / variance
    if slope <= 0:
        raise ValueError("fitted camera to reference slope must be positive")
    intercept = center_y - slope * center_x

    comparisons = []
    for pulse in holdout:
        delta = midpoint_delta(pulse)
        residual = (pulse.reference_ns - reference_anchor) - (intercept + slope * delta)
        half_width = slope * (pulse.after_ns - pulse.before_ns) / 2
        comparisons.append(
            {
                "event_id": pulse.event_id,
                "residual_ns": residual,
                "x5_bracket_half_width_ns": (pulse.after_ns - pulse.before_ns) / 2,
                "reference_bracket_half_width_ns": half_width,
                "combined_bracket_half_width_ns": half_width + reference_uncertainty_ns,
                "within_bracket": abs(residual)
                <= half_width + reference_uncertainty_ns,
            }
        )

    return {
        "schema": 1,
        "reference_clock": reference_clock,
        "reference_uncertainty_ns": reference_uncertainty_ns,
        "fit_pulses": len(fit),
        "holdout_pulses": len(holdout),
        "x5_anchor_ns": x5_anchor,
        "reference_anchor_ns": reference_anchor,
        "intercept_relative_to_reference_anchor_ns": intercept,
        "slope": slope,
        "slope_offset_ppm": (slope - 1) * 1_000_000,
        "holdout_abs_residual_ns": percentiles(
            [abs(row["residual_ns"]) for row in comparisons]
        ),
        "holdout_x5_bracket_half_width_ns": percentiles(
            [row["x5_bracket_half_width_ns"] for row in comparisons]
        ),
        "holdout_combined_bracket_half_width_ns": percentiles(
            [row["combined_bracket_half_width_ns"] for row in comparisons]
        ),
        "holdout": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Fit one connection clock segment per file. Camera timestamps bracket an optical change; exposure phase remains unspecified.",
    )
    parser.add_argument("pulses", type=Path, help="CSV with " + ",".join(COLUMNS))
    parser.add_argument(
        "--reference-clock",
        choices=("orin-monotonic", "independent-truth"),
        required=True,
    )
    parser.add_argument(
        "--reference-uncertainty-ns",
        type=int,
        default=0,
        help="external reference event uncertainty added to each mapped bracket half-width",
    )
    args = parser.parse_args()
    try:
        with args.pulses.open(newline="", encoding="utf-8-sig") as source:
            pulses = read_pulses(source)
        report = fit_clock(pulses, args.reference_clock, args.reference_uncertainty_ns)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Mark2 clock fit: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    sys.exit(main())
