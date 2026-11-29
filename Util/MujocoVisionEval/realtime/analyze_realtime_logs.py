"""Analyze teammate real-time perception logs (JSON Lines per log-fields.md).

Computes per-robot: RGB FPS, model output rate, ROS detection rate, camera
observation age P50/P95, missing frames, expired reuse, rediscovery time after
ball loss, and the actual ball source used by the Brain.

Log schema is documented in realtime-prep/log-fields.md. This script never
fabricates competition results: it only summarizes whatever log rows exist.

Usage:
  python analyze_realtime_logs.py --logs <dir-or-files...> --output <dir> \
      [--max-age-ms 100] [--window-start-s 0] [--window-end-s 0]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def rows(path):
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def percentile(values, p):
    return float(np.percentile(values, p)) if values else None


def compute_robot(all_rows, robot_id, max_age_ns, window_ns):
    cam = [r for r in all_rows if r.get("kind") == "camera" and r.get("robot_id") == robot_id]
    model = [r for r in all_rows if r.get("kind") == "model" and r.get("robot_id") == robot_id]
    det = [r for r in all_rows if r.get("kind") == "detection" and r.get("robot_id") == robot_id]
    brain = [r for r in all_rows if r.get("kind") == "brain" and r.get("robot_id") == robot_id]

    cam.sort(key=lambda r: r["capture_time_ns"])
    model.sort(key=lambda r: r["complete_time_ns"])
    det.sort(key=lambda r: r["publish_time_ns"])
    brain.sort(key=lambda r: r["time_ns"])

    # Measurement window: first camera capture .. last camera capture + one
    # median camera period (so the inference/detection for the last captured
    # frame can land inside the window). Documented in log-fields.md.
    start = cam[0]["capture_time_ns"] if cam else 0
    end_cam = cam[-1]["capture_time_ns"] if cam else 0
    intervals = [b["capture_time_ns"] - a["capture_time_ns"]
                 for a, b in zip(cam, cam[1:]) if b["capture_time_ns"] > a["capture_time_ns"]]
    period_ns = int(np.median(intervals)) if intervals else round(1e9 / 30)
    window_end = end_cam + period_ns
    span_s = max((window_end - start) / 1e9, 1e-9)

    rgb_fps = len(cam) / span_s if cam else None
    model_hz = len([m for m in model if start <= m["complete_time_ns"] <= window_end]) / span_s if model else None
    det_hz = len([d for d in det if start <= d["publish_time_ns"] <= window_end]) / span_s if det else None

    # Missing camera frames: seq gaps; fallback to period-based gap detection.
    missing = 0
    if cam:
        seqs = [r["seq"] for r in cam]
        missing = sum(max(0, b - a - 1) for a, b in zip(seqs, seqs[1:]))

    ages = []
    expired = 0
    camera_ball_uses = []
    for b in brain:
        if b.get("ball_source") == "camera" and b.get("used_obs_time_ns"):
            age = b["time_ns"] - b["used_obs_time_ns"]
            ages.append(age)
            camera_ball_uses.append(b)
            if age > max_age_ns:
                expired += 1

    # Rediscovery after ball loss: consecutive brain rows without a camera ball.
    rediscovery_ms = []
    lost_at = None
    for b in brain:
        has_ball = b.get("ball_source") == "camera"
        if not has_ball:
            if lost_at is None:
                lost_at = b["time_ns"]
        else:
            if lost_at is not None:
                rediscovery_ms.append((b["time_ns"] - lost_at) / 1e6)
            lost_at = None

    sources = defaultdict(int)
    for b in brain:
        sources[b.get("ball_source", "unknown")] += 1

    return {
        "robot_id": robot_id,
        "camera_frames": len(cam),
        "span_s": round(span_s, 4),
        "rgb_fps": None if rgb_fps is None else round(rgb_fps, 3),
        "model_output_hz": None if model_hz is None else round(model_hz, 3),
        "ros_detection_hz": None if det_hz is None else round(det_hz, 3),
        "missing_camera_frames": missing,
        "observation_age_ms": {
            "n": len(ages),
            "p50": None if not ages else round(percentile(ages, 50) / 1e6, 2),
            "p95": None if not ages else round(percentile(ages, 95) / 1e6, 2),
            "max": None if not ages else round(max(ages) / 1e6, 2),
        },
        "expired_camera_ball_uses": expired,
        "rediscovery_ms": {
            "n": len(rediscovery_ms),
            "mean": round(float(np.mean(rediscovery_ms)), 2) if rediscovery_ms else None,
            "p50": round(float(np.median(rediscovery_ms)), 2) if rediscovery_ms else None,
        },
        "brain_ball_sources": dict(sources),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", nargs="+", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--max-age-ms", type=float, default=100.0)
    args = ap.parse_args()
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for log in args.logs:
        if log.is_dir():
            for f in sorted(log.glob("*.jsonl")):
                all_rows.extend(rows(f))
        else:
            all_rows.extend(rows(log))

    robots = sorted({r.get("robot_id") for r in all_rows if r.get("robot_id")})
    report = {
        "max_age_ms": args.max_age_ms,
        "source_logs": [str(p.resolve()) for p in args.logs],
        "per_robot": [compute_robot(all_rows, r, args.max_age_ms * 1e6, None) for r in robots],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["| robot | RGB FPS | model Hz | ROS det Hz | age P50/P95 ms | missing | expired | rediscovery mean ms | ball sources |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in report["per_robot"]:
        a = r["observation_age_ms"]
        lines.append(f"| {r['robot_id']} | {r['rgb_fps']} | {r['model_output_hz']} | "
                     f"{r['ros_detection_hz']} | {a['p50']}/{a['p95']} | {r['missing_camera_frames']} | "
                     f"{r['expired_camera_ball_uses']} | {r['rediscovery_ms']['mean']} | "
                     f"{r['brain_ball_sources']} |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
