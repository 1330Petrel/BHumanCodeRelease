"""Score synchronized ball observations and write a frame-addressable failure index."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


GROUPS = {
    "bhuman": {"description": "B-Human native RGB-to-YUYV replay"},
    "t2": {"description": "Native T2 ONNX candidates, Ball >= 0.40, center ray at 0.105 m", "score": 0.4, "height_m": 0.105},
    "bhuman-neutral-chroma": {"description": "B-Human native replay with U=V=128"},
    "t2-threshold-020": {"description": "Accept all native ball candidates", "score": 0.2, "height_m": 0.105},
    "t2-threshold-025": {"description": "Use a 0.25 final ball threshold", "score": 0.25, "height_m": 0.105},
    "t2-threshold-030": {"description": "Lower the final ball threshold to 0.30", "score": 0.3, "height_m": 0.105},
    "t2-threshold-035": {"description": "Use a 0.35 final ball threshold", "score": 0.35, "height_m": 0.105},
    "t2-threshold-045": {"description": "Use a 0.45 final ball threshold", "score": 0.45, "height_m": 0.105},
    "t2-threshold-050": {"description": "Raise the final ball threshold to 0.50", "score": 0.5, "height_m": 0.105},
    "t2-plane-010": {"description": "Use the configured 0.100 m simulation ball plane", "score": 0.4, "height_m": 0.1},
    "t2-plane-000": {"description": "Intersect the same center ray with the ground plane", "score": 0.4, "height_m": 0.0},
    "t2-legacy-decode": {"description": "Historical fixed 2x inverse letterbox on the same raw output", "score": 0.4,
                         "height_m": 0.105, "inverse_letterbox_scale": 2},
    "bhuman-ema": {"description": "Filter only native robot XY on consecutive seen frames", "alpha": 0.65, "max_gap_ns": 50_000_000},
}


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def index(path):
    source = load_jsonl(path)
    result = {row["frame_id"]: row for row in source}
    if len(source) != len(result):
        raise ValueError(f"Duplicate frame key in {path}")
    return result


def xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def center(box):
    x1, y1, x2, y2 = box
    return [(x1 + x2) / 2, (y1 + y2) / 2]


def iou(box, truth):
    if truth is None:
        return 0
    intersection = max(0, min(box[2], truth[2]) - max(box[0], truth[0])) * max(
        0, min(box[3], truth[3]) - max(box[1], truth[1]))
    area = (box[2] - box[0]) * (box[3] - box[1]) + (truth[2] - truth[0]) * (truth[3] - truth[1])
    return intersection / (area - intersection)


def relative_xy(frame, world):
    w, x, y, z = frame["base_quaternion_wxyz"]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = (world[i] - frame["base_position_world_m"][i] for i in range(2))
    return [c * dx + s * dy, -s * dx + c * dy]


def project(frame, pixel, plane_height):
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


def observation(group, row, frame, label):
    truth = xyxy(label["bbox"]) if label["bbox"] else None
    available = row is not None and row.get("available", True)
    stale = available and (row.get("reset_id", frame["reset_id"]) != frame["reset_id"] or
                           row.get("capture_time_ns", frame["capture_time_ns"]) != frame["capture_time_ns"])
    candidates, detections = [], []
    if available and not stale:
        if "score" in group:
            candidates = [{**obj, "bbox": xyxy(obj["bbox"])} for obj in row["detections"] if obj["class_id"] == 0]
            for candidate in candidates:
                if candidate["confidence"] >= group["score"]:
                    pixel = center(candidate["bbox"])
                    detections.append({**candidate, "center": pixel, "robot_xy_m": project(frame, pixel, group["height_m"])})
        else:
            candidates = row["candidates"]
            for detection in row["detections"]:
                detections.append({**detection, "robot_xy_m": [v / 1000 for v in row["native_percept"]["positionOnField"]]})
    ordered = sorted(range(len(detections)), key=lambda i: iou(detections[i]["bbox"], truth), reverse=True)
    matched = ordered[0] if ordered and iou(detections[ordered[0]]["bbox"], truth) >= 0.25 else None
    for i, detection in enumerate(detections):
        detection["matched"] = i == matched
        detection["iou"] = iou(detection["bbox"], truth)
        ball = label["physical_ball_world_m"]
        detection["position_error_m"] = (math.dist(detection["robot_xy_m"], relative_xy(frame, ball))
                                         if detection["robot_xy_m"] is not None and ball else None)
    best = detections[matched] if matched is not None else {}
    return {
        "available": available, "stale": stale, "candidates": candidates, "detections": detections,
        "latency_ms": row["latency_ms"] if available else None, "tp": int(matched is not None),
        "fp": len(detections) - int(matched is not None), "fn": int(truth is not None and matched is None),
        "center_error_px": math.dist(best["center"], center(truth)) if best else None,
        "position_error_m": best.get("position_error_m"),
    }


def stats(samples):
    ordered = sorted(x for x in samples if x is not None)
    if not ordered:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    return {"n": len(ordered), "mean": statistics.mean(ordered), "median": statistics.median(ordered),
            "p95": ordered[math.ceil(0.95 * len(ordered)) - 1]}


def aggregate(items):
    n = len(items)
    tp, fp, fn = (sum(x[key] for x in items) for key in ("tp", "fp", "fn"))
    stale = sum(x["stale"] for x in items)
    missing = sum(not x["available"] for x in items)
    return {
        "frames": n, "positive": tp + fn, "negative": n - tp - fn, "tp": tp, "fp": fp, "fn": fn,
        "fp_frames": sum(bool(x["fp"]) for x in items),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "missing": missing, "stale": stale, "usable_coverage": (n - missing - stale) / n,
        "no_ball_output": sum(x["available"] and not x["stale"] and not x["detections"] for x in items),
        **{key: stats(x[key] for x in items) for key in ("center_error_px", "position_error_m", "latency_ms")},
    }


def buckets(label):
    case = label["case"]
    distance = label["distance_m"]
    distance_name = "near_lt_2m" if distance < 2 else "mid_2_to_4m" if distance < 4 else "far_ge_4m"
    occlusion = {"partial_occlusion": "partial" if label["bbox"] else "full", "occluded": "full", "no_ball": "no_ball"}
    return ("all", f"case/{case}", f"distance/{distance_name if case != 'no_ball' else 'no_ball'}",
            f"occlusion/{occlusion.get(case, 'edge' if case == 'edge' else 'unobstructed')}",
            f"head/{'moving' if case == 'head_motion' else 'fixed'}")


def smooth(source, labels, config):
    filtered = {}
    last = None
    for frame_id, label in labels.items():
        row = source.get(frame_id)
        if row is None:
            last = None
            continue
        filtered[frame_id] = row
        time = label["capture_time_ns"]
        case = label["case"]
        if (not row["available"] or not row["detections"] or row["capture_time_ns"] != time
                or row["reset_id"] != label["reset_id"]):
            last = None
            continue
        percept = row["native_percept"]
        point = percept["positionOnField"]
        if last and last[0] == case and 0 < time - last[1] <= config["max_gap_ns"]:
            alpha = config["alpha"]
            point = [alpha * current + (1 - alpha) * previous for current, previous in zip(point, last[2])]
        filtered[frame_id] = {**row, "native_percept": {**percept, "positionOnField": point}}
        last = (case, time, point)
    return filtered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    frames = index(root / "capture/frames.jsonl")
    labels = index(root / "labels.jsonl")
    if frames.keys() != labels.keys():
        raise ValueError("Frame and label keys differ")
    t2 = index(root / "t2-native.jsonl")
    sources = {key: t2 for key in GROUPS if key.startswith("t2")}
    sources["t2-legacy-decode"] = index(root / "t2-legacy-decode.jsonl")
    for key in ("bhuman", "bhuman-neutral-chroma"):
        sources[key] = index(root / key / "results.jsonl")
    sources["bhuman-ema"] = smooth(sources["bhuman"], labels, GROUPS["bhuman-ema"])
    report = {key: {} for key in GROUPS}
    cases = []
    with (root / "per_frame.jsonl").open("w", encoding="utf-8") as frame_file:
        for frame_id, frame in frames.items():
            label = labels[frame_id]
            entries = {key: observation(group, sources[key].get(frame_id), frame, label) for key, group in GROUPS.items()}
            frame_file.write(json.dumps({"label": label, "observations": entries}, allow_nan=False) + "\n")
            for key, info in entries.items():
                for bucket in buckets(label):
                    report[key].setdefault(bucket, []).append(info)
                if info["fn"] or info["fp"] or not info["available"] or info["stale"]:
                    cases.append({"frame_id": frame_id, "source_capture": label["source_capture"],
                                  "source_frame_id": label["source_frame_id"], "case": label["case"], "group": key,
                                  **{name: info[name] for name in ("fn", "fp", "available", "stale")}})
    with (root / "failures.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["frame_id", "source_capture", "source_frame_id", "case", "group", "fn", "fp", "available", "stale"])
        writer.writeheader()
        writer.writerows(cases)
    config = {"match_iou_min": 0.25, "groups": GROUPS, "latency": "Native detector stage; T2 offline filtering and back-projection do not change the measured detector time",
              "stale": "Offline association only: mismatched capture time or reset ID. Runtime result age is unavailable.",
              "t2_timing": "Preprocess, ONNX and native decode/NMS, excluding disk/warmup",
              "bhuman_timing": "Preprocess, ONNX, decode/NMS and tensor hashes, excluding final gates and disk/IPC"}
    (root / "score_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    metrics = {key: {name: aggregate(items) for name, items in sorted(buckets.items())} for key, buckets in report.items()}
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    for key, result in metrics.items():
        print(key, json.dumps(result["all"]))


if __name__ == "__main__":
    main()
