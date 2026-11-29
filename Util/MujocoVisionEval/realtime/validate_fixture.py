"""Validate the real-time log analysis against the synthetic fixture.

Runs analyze_realtime_logs.py on the fixture logs and checks the computed
metrics against the fixture's injected ground truth (manifest.json).

Usage: python validate_fixture.py --fixture realtime-prep/fixture --output realtime-prep/fixture-analysis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import analyze_realtime_logs as an


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixture", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    fixture = args.fixture.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((fixture / "manifest.json").read_text())
    all_rows = list(an.rows(fixture / "logs.jsonl"))
    robots = sorted({r.get("robot_id") for r in all_rows if r.get("robot_id")})
    report = {
        "max_age_ms": 100.0,
        "per_robot": [an.compute_robot(all_rows, r, 100.0 * 1e6, None) for r in robots],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    checks = []
    for entry in report["per_robot"]:
        rid = entry["robot_id"]
        exp = manifest[rid]
        if exp.get("rgb_fps") is not None:
            checks.append((rid, "rgb_fps", entry["rgb_fps"], exp["rgb_fps"], 1e-6))
            checks.append((rid, "model_output_hz", entry["model_output_hz"], exp["model_output_hz"], 1e-6))
            checks.append((rid, "ros_detection_hz", entry["ros_detection_hz"], exp["ros_detection_hz"], 1e-6))
        if exp.get("missing_camera_frames") is not None:
            checks.append((rid, "missing_camera_frames", entry["missing_camera_frames"], exp["missing_camera_frames"], 0))
        checks.append((rid, "expired_camera_ball_uses", entry["expired_camera_ball_uses"], exp["expired_camera_ball_uses"], 0))
        if rid == "R2":
            checks.append((rid, "rediscovery_n", entry["rediscovery_ms"]["n"], exp["rediscovery_n"], 0))
        if rid == "R1":
            age = entry["observation_age_ms"]
            checks.append((rid, "age_p50_ms", age["p50"], 21.0, 1.5))
            checks.append((rid, "age_p95_ms", age["p95"], 21.0, 1.5))
        if rid == "R3":
            age = entry["observation_age_ms"]
            checks.append((rid, "age_p50_ms", age["p50"], 96.0, 2.0))

    failed = []
    lines = ["| check | got | expected | tol | status |", "|---|---|---|---|---|"]
    for rid, name, got, exp, tol in checks:
        ok = got is not None and abs(got - exp) <= max(tol, tol * abs(exp))
        status = "OK" if ok else "FAIL"
        if not ok:
            failed.append((rid, name, got, exp))
        lines.append(f"| {rid}/{name} | {got} | {exp} | {tol} | {status} |")
    (out / "validation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if failed:
        raise SystemExit(f"fixture validation failed: {failed}")
    print("FIXTURE VALIDATION PASSED")


if __name__ == "__main__":
    main()
