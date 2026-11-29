"""Score the hard-negative expansion set for the two native chains.

Reads labels.jsonl (with visible_truth / physical_truth_on_field / bbox / case)
plus capture/frames.jsonl and the chain outputs, and reports per-case
composition, no-visible-ball false positives, extra predictions per frame,
positive TP/FN and robot-relative ball-position error. The scorer never deletes
failure frames: every detection appears in the output.

Usage: python score_hard_negatives.py <run-dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def index(path):
    source = rows(path)
    result = {row["frame_id"]: row for row in source}
    if len(source) != len(result):
        raise ValueError(f"Duplicate frame key in {path}")
    return result


def xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def center(box):
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]


def iou(box, truth):
    if truth is None:
        return 0.0
    ix = max(0, min(box[2], truth[2]) - max(box[0], truth[0])) * max(0, min(box[3], truth[3]) - max(box[1], truth[1]))
    area = (box[2] - box[0]) * (box[3] - box[1]) + (truth[2] - truth[0]) * (truth[3] - truth[1])
    return ix / (area - ix)


def relative_xy(frame, world):
    w, x, y, z = frame["base_quaternion_wxyz"]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = (world[i] - frame["base_position_world_m"][i] for i in range(2))
    return [c * dx + s * dy, -s * dx + c * dy]


def project(frame, pixel, plane_height=0.105):
    k = frame["intrinsics"]
    ray = [(pixel[0] - k["cx"]) / k["fx"], (pixel[1] - k["cy"]) / k["fy"], 1]
    camera = frame["camera_pose"]
    world_ray = [sum(value * direction for value, direction in zip(row, ray)) for row in camera[:3]]
    if world_ray[2] >= -1e-8:
        return None
    t = (plane_height - camera[2][3]) / world_ray[2]
    if t <= 0:
        return None
    return relative_xy(frame, [row[3] + t * direction for row, direction in zip(camera, world_ray)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    run = args.run.resolve()
    labels = index(run / "labels.jsonl")
    frames = index(run / "capture/frames.jsonl")
    assert labels.keys() == frames.keys()
    chains = {
        "t2": index(run / "t2-native.jsonl"),
        "bhuman": index(run / "bhuman/results.jsonl"),
        "bhuman-neutral-chroma": index(run / "bhuman-neutral-chroma/results.jsonl"),
    }

    per_frame_rows = []
    failures = []
    report = {key: {"all": None} for key in chains}
    for frame_id in sorted(frames):
        frame = frames[frame_id]
        label = labels[frame_id]
        truth = xyxy(label["bbox"]) if label["visible_truth"] and label["bbox"] else None
        physical = label.get("physical_ball_world_m")
        entry = {"frame_id": frame_id, "case": label["case"], "visible_truth": truth is not None,
                 "physical_truth_on_field": label.get("physical_truth_on_field", False)}
        for key, source in chains.items():
            row = source.get(frame_id)
            available = row is not None and row.get("available", True)
            dets = row["detections"] if available else []
            # T2 proxy outputs xywh boxes for every class; only class 0 (Ball)
            # counts as a ball prediction. B-Human results are already xyxy.
            if key == "t2":
                dets = [d for d in dets if d.get("class_id") == 0]
                dets = [{**d, "bbox": xyxy(d["bbox"])} for d in dets]
            matched = None
            best = -1
            for i, d in enumerate(dets):
                v = iou(d["bbox"], truth)
                if v >= 0.25 and v > best:
                    best = v
                    matched = i
            tp = matched is not None
            extras = len(dets) - (1 if matched is not None else 0)
            pos_err = None
            if matched is not None:
                pixel = center(dets[matched]["bbox"])
                robot_xy = project(frame, pixel)
                if robot_xy is not None and physical is not None:
                    pos_err = math.dist(robot_xy, relative_xy(frame, physical))
            entry[key] = {
                "tp": tp, "fn": int(truth is not None and not tp),
                "fp": extras if truth is not None else len(dets),
                "fp_frame": bool(dets) and truth is None,
                "extra_predictions": extras,
                "position_error_m": pos_err,
                "detections": len(dets),
            }
            if (truth is None and dets) or (truth is not None and (not tp or extras)):
                failures.append({"frame_id": frame_id, "case": label["case"], "chain": key,
                                 "fn": int(truth is not None and not tp), "fp": entry[key]["fp"],
                                 "visible": truth is not None, "detections": len(dets)})
        per_frame_rows.append(entry)

    # Aggregate by case and overall.
    def agg(items, key):
        n = len(items)
        obs = [x[key] for x in items]
        tp = sum(o["tp"] for o in obs)
        fn = sum(o["fn"] for o in obs)
        fp = sum(o["fp"] for o in obs)
        fp_frames = sum(bool(o["fp_frame"]) for o in obs)
        visible = sum(x["visible_truth"] for x in items)
        extras = [o["extra_predictions"] for o in obs]
        errors = [o["position_error_m"] for o in obs if o["position_error_m"] is not None]
        return {
            "frames": n, "visible_ball_frames": visible,
            "no_visible_ball_frames": n - visible,
            "fully_occluded_physical": sum(bool(not x["visible_truth"] and x["physical_truth_on_field"]) for x in items),
            "no_ball_no_physical": sum(bool(not x["visible_truth"] and not x["physical_truth_on_field"]) for x in items),
            "tp": tp, "fn": fn, "fp": fp, "fp_frames": fp_frames,
            "recall": tp / (tp + fn) if tp + fn else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "extra_predictions": {"mean": statistics.mean(extras) if extras else 0.0,
                                  "p95": sorted(extras)[math.ceil(0.95 * len(extras)) - 1] if extras else 0.0},
            "position_error_m": {"mean": statistics.mean(errors) if errors else None,
                                 "median": statistics.median(errors) if errors else None},
        }

    for key in chains:
        report[key]["all"] = agg(per_frame_rows, key)
        report[key]["by_case"] = {}
        cases = sorted({r["case"] for r in per_frame_rows})
        for case in cases:
            report[key]["by_case"][case] = agg([r for r in per_frame_rows if r["case"] == case], key)

    (run / "hard-negative-metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    with (run / "hard-negative-failures.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["frame_id", "case", "chain", "fn", "fp", "visible", "detections"])
        writer.writeheader()
        writer.writerows(failures)
    with (run / "hard-negative-per-frame.jsonl").open("w", encoding="utf-8") as stream:
        for r in per_frame_rows:
            stream.write(json.dumps(r, allow_nan=False) + "\n")

    print("=== hard-negative aggregate ===")
    for key, aggv in report.items():
        a = aggv["all"]
        print(f"{key}: frames={a['frames']} visible={a['visible_ball_frames']} "
              f"no-visible={a['no_visible_ball_frames']} (occluded={a['fully_occluded_physical']}, "
              f"absent={a['no_ball_no_physical']}) tp={a['tp']} fn={a['fn']} fp={a['fp']} "
              f"fp_frames={a['fp_frames']} rec={a['recall']} prec={a['precision']} "
              f"extras_mean={a['extra_predictions']['mean']}")
    print("=== per case (no-visible fp_frames / visible tp) ===")
    for key, aggv in report.items():
        print(f"-- {key}")
        for case, a in aggv["by_case"].items():
            print(f"   {case:20s} no-visible={a['no_visible_ball_frames']:3d} fp_frames={a['fp_frames']:2d} "
                  f"visible={a['visible_ball_frames']:3d} tp={a['tp']:3d} fn={a['fn']:3d}")


if __name__ == "__main__":
    main()
