#!/usr/bin/env python3
"""Verify a closed K1 vision-only package and summarize its recorded stages."""

import argparse
import json
import math
from collections import Counter
from itertools import pairwise
from pathlib import Path

DETECTOR_STAGES = (
    ("preprocess", "preprocess_start_ns", "inference_start_ns"),
    ("inference", "inference_start_ns", "inference_end_ns"),
    ("decode_nms", "inference_end_ns", "decode_nms_end_ns"),
    (
        "detector_geometry",
        "geometry_postprocess_start_ns",
        "geometry_postprocess_end_ns",
    ),
)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def payload(directory, relative, size=None):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError(f"invalid archive path {relative!r}")
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory) or not path.is_file():
        raise ValueError(f"missing archive payload {relative}")
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"wrong payload size for {relative}")
    return path


def verify_pixels(row, manifest, directory):
    width, height = row["width"], row["height"]
    step = row["step"]
    if (
        type(width) is not int
        or type(height) is not int
        or type(step) is not int
        or width <= 0
        or height <= 0
        or width % 2
        or height % 2
        or step < width
        or row["encoding"].lower() != "nv12"
    ):
        raise ValueError(f"invalid NV12 layout for image {row['image_sequence']}")
    nv12 = payload(directory, row["nv12_file"], step * height * 3 // 2)
    if nv12.stat().st_size != row["nv12_bytes"]:
        raise ValueError(f"invalid NV12 metadata for image {row['image_sequence']}")
    if row.get("lowstate_cdr_file"):
        payload(directory, row["lowstate_cdr_file"])
    if manifest is None:
        return
    if (
        manifest[1:3] != [str(width // 2), str(height)]
        or manifest[20] != row["yuyv_file"]
        or int(manifest[-1]) != row["receive_monotonic_ns"]
    ):
        raise ValueError(f"manifest mismatch for image {row['image_sequence']}")
    packed = payload(directory, row["yuyv_file"], 2 * width * height).read_bytes()
    planes = nv12.read_bytes()
    for y in range(height):
        line = packed[y * width * 2 : (y + 1) * width * 2]
        luma = y * step
        chroma = (height + y // 2) * step
        if (
            line[0::2] != planes[luma : luma + width]
            or line[1::2] != planes[chroma : chroma + width]
        ):
            raise ValueError(f"YUYV differs from archived NV12: {row['yuyv_file']}")


def quantiles(values):
    if not values:
        return None
    values = sorted(values)
    return {
        f"p{p}": values[math.ceil(len(values) * p / 100) - 1] for p in (50, 95, 99, 100)
    }


def stage_duration(result, row, name, start, end):
    from_ns, to_ns = row.get(start), row.get(end)
    if from_ns is None and to_ns is None:
        return
    if type(from_ns) is not int or type(to_ns) is not int or not 0 < from_ns <= to_ns:
        raise ValueError(f"invalid monotonic bounds for {name}")
    result.setdefault(name, []).append((to_ns - from_ns) / 1_000_000)


def inspect(directory):
    directory = directory.resolve()
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    native = json.loads((directory / "native-summary.json").read_text(encoding="utf-8"))
    if (
        summary.get("archive_closed") is not True
        or native.get("closed") is not True
        or not (directory / "manifest.done").is_file()
    ):
        raise ValueError("session did not close cleanly")
    frames = read_jsonl(directory / "frames.jsonl")
    manifest = [
        line.split()
        for line in (directory / "manifest.tsv")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.startswith("#")
    ]
    submitted = [row for row in frames if row.get("timestamp_ms") is not None]
    if not submitted or len(manifest) != len(submitted):
        raise ValueError("manifest and submitted frame counts disagree")
    timestamps = [row["timestamp_ms"] for row in submitted]
    if (
        [row["native_frame"] for row in submitted] != list(range(len(submitted)))
        or [int(row[0]) for row in manifest] != timestamps
        or any(first >= second for first, second in pairwise(timestamps))
        or summary["native_published"] != len(submitted)
        or summary["native_completed"] != len(submitted)
        or native["frames_acknowledged"] != len(submitted)
    ):
        raise ValueError(
            "submitted frame order or completion disagrees with the manifest"
        )
    by_timestamp = dict(zip(timestamps, manifest))
    for row in frames:
        if row.get("nv12_file"):
            verify_pixels(row, by_timestamp.get(row.get("timestamp_ms")), directory)
    results = {
        name: read_jsonl(directory / (name + ".jsonl"))
        for name in ("percepts", "detections", "estimates")
    }
    for name, rows in results.items():
        if [row["timestamp_ms"] for row in rows] != timestamps:
            raise ValueError(f"{name} records do not match the submitted frames")
    intervals = {}
    for frame, detection, percept, estimate in zip(
        submitted, results["detections"], results["percepts"], results["estimates"]
    ):
        if detection["detector_ran"]:
            for name, start, end in DETECTOR_STAGES:
                stage_duration(intervals, detection, name, start, end)
            for candidate in detection["candidates"]:
                confidence = candidate["confidence"]
                box = candidate["bbox_xyxy_px"]
                if (
                    not isinstance(confidence, (int, float))
                    or not 0 <= confidence <= 1
                    or len(box) != 4
                    or not all(
                        isinstance(value, (float, int)) and math.isfinite(value)
                        for value in box
                    )
                    or box[0] > box[2]
                    or box[1] > box[3]
                ):
                    raise ValueError(
                        f"invalid detection box on frame {detection['timestamp_ms']}"
                    )
        for name, row, start, end in (
            (
                "archive_to_color",
                {**frame, **percept},
                "manifest_ready_monotonic_ns",
                "color_start_ns",
            ),
            ("image_file_read", percept, "image_read_start_ns", "image_read_end_ns"),
            ("color", percept, "color_start_ns", "color_end_ns"),
            (
                "color_to_cognition",
                {**percept, **estimate},
                "color_end_ns",
                "cognition_start_ns",
            ),
            ("cognition", estimate, "cognition_start_ns", "cognition_end_ns"),
            (
                "receive_to_cognition",
                {**frame, **estimate},
                "receive_monotonic_ns",
                "cognition_end_ns",
            ),
        ):
            if row.get(start) is not None and row.get(end) is not None:
                stage_duration(intervals, row, name, start, end)
    return {
        "session": str(directory),
        "archived_images": sum(bool(row.get("nv12_file")) for row in frames),
        "aligned_images": sum(bool(row.get("camera_geometry")) for row in frames),
        "image_status": dict(Counter(row["status"] for row in frames)),
        "submitted_frames": len(submitted),
        "detector_frames": sum(row["detector_ran"] for row in results["detections"]),
        "candidate_counts_by_class": dict(
            Counter(
                c["class_id"]
                for row in results["detections"]
                for c in row["candidates"]
            )
        ),
        "percept_status": dict(Counter(row["status"] for row in results["percepts"])),
        "stages_monotonic_ms": {
            name: quantiles(values) for name, values in intervals.items()
        },
        "capture_duration_s": summary["capture_duration_s"],
        "capture_counts": summary["counts"],
        "track_frames": sum(
            row["ball_track"] is not None for row in results["estimates"]
        ),
        "ball_range_robot_mm": quantiles(
            [
                row["ball_range_robot_mm"]
                for row in results["percepts"]
                if row["ball_range_robot_mm"] is not None
            ]
        ),
        "native_summary": native,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    try:
        report = inspect(args.session)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.exit(1, f"K1 vision package: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
