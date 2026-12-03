#!/usr/bin/env python3
"""Validate one closed K1 Mark2 native capture and summarize observed stages."""

import argparse
import hashlib
import json
import math
import stat
import sys
from collections import Counter
from pathlib import Path

MAX_NV12_BYTES = 4 * 1024 * 1024  # X5 receiver wire payload limit
LOSS_FIELDS = ("dropped_events", "dropped_images", "write_errors")
INTRINSIC_FIELDS = ("fx", "fy", "cx", "cy")
GRAPH_STAGES = (
    "color",
    "cognition",
    "cognition_output",
    "motion_first",
    "lowcmd_submit",
)
UINT32_MAX = 2**32 - 1


def integer(row, name, minimum=0, maximum=None):
    value = row.get(name)
    if (
        type(value) is not int
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def finite(row, name, positive=False):
    value = row.get(name)
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or (positive and value <= 0)
    ):
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def no_constant(value):
    raise ValueError(f"non-JSON number {value}")


def unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate object member {name!r}")
        result[name] = value
    return result


def read_event(line):
    row = json.loads(line, parse_constant=no_constant, object_pairs_hook=unique_fields)
    if not isinstance(row, dict) or not isinstance(row.get("type"), str):
        raise TypeError("expected an event object with a type")
    integer(row, "time_ns", 1)
    return row


def check_image(row, stream, file_size, offset):
    integer(row, "channel", maximum=1)
    integer(row, "bhuman_ms", maximum=UINT32_MAX)
    width = integer(row, "width", 2, 65535)
    height = integer(row, "height", 2, 65535)
    if width % 2 or height % 2:
        raise ValueError("NV12/YUYV pixel dimensions must be even")
    nv12_size = width * height * 3 // 2
    yuyv_size = width * height * 2
    next_offset = offset + nv12_size + yuyv_size
    if nv12_size > MAX_NV12_BYTES or next_offset > file_size:
        raise ValueError("invalid or truncated image payload")
    for field, expected in (
        ("nv12_offset", offset),
        ("nv12_size", nv12_size),
        ("yuyv_offset", offset + nv12_size),
        ("yuyv_size", yuyv_size),
    ):
        if integer(row, field) != expected:
            raise ValueError(f"{field} does not match the contiguous image layout")
    if row.get("intrinsics_source") not in ("config", "x5"):
        raise ValueError("invalid intrinsics_source")
    for field in INTRINSIC_FIELDS:
        finite(row, field, positive=field in ("fx", "fy"))
    for field in ("exposure_us", "gain"):
        if field not in row:
            raise ValueError(f"missing {field} availability")
        if row[field] is not None:
            finite(row, field)

    nv12 = stream.read(nv12_size)
    yuyv = stream.read(yuyv_size)
    if len(nv12) != nv12_size or len(yuyv) != yuyv_size:
        raise ValueError("truncated image payload")
    # The provider preserves luma and repeats each NV12 chroma row twice.
    for row_index in range(height):
        luma = row_index * width
        chroma = (height + row_index // 2) * width
        packed = yuyv[luma * 2 : (luma + width) * 2]
        if (
            packed[::2] != nv12[luma : luma + width]
            or packed[1::2] != nv12[chroma : chroma + width]
        ):
            raise ValueError(f"YUYV bytes do not match NV12 on row {row_index}")
    return next_offset


def check_receive(row):
    integer(row, "raw_id", maximum=UINT32_MAX)
    integer(row, "x5_ns", maximum=2**64 - 1)
    integer(row, "channel", maximum=1)
    integer(row, "wire_channel", maximum=1)
    integer(row, "wire_width", 1, 65535)
    integer(row, "wire_height", 1, 65535)
    integer(row, "connection", 1)


def boolean(row, name):
    if not isinstance(row.get(name), bool):
        raise TypeError(f"invalid {name}: {row.get(name)!r}")


def vector(row, name, size):
    values = row.get(name)
    if not isinstance(values, list) or len(values) != size:
        raise ValueError(f"invalid {name} vector")
    for value in values:
        if value is not None:
            finite({name: value}, name)


def check_pose(row, name):
    pose = row.get(name)
    if not isinstance(pose, dict):
        raise TypeError(f"invalid {name} pose")
    vector(pose, "translation_mm", 3)
    vector(pose, "rotation_row_major", 9)


def check_unkeyed_event(row):
    event_type = row["type"]
    integer(row, "frame", maximum=0)
    if event_type == "low_state_rejected":
        integer(row, "serial_joint_count")
        integer(row, "parallel_joint_count")
    elif event_type == "low_state":
        if "source_ns" not in row:
            raise ValueError("missing LowState source clock availability")
        if row["source_ns"] is not None:
            integer(row, "source_ns", maximum=2**64 - 1)
        integer(row, "bhuman_ms", maximum=UINT32_MAX)
        for name in ("q_rad", "dq_rad_s", "tau_nm"):
            vector(row, name, 22)
        for name in ("gyro", "acc", "rpy"):
            vector(row, name, 3)
    else:
        integer(row, "connection", 1)
        if event_type == "x5_calibration":
            size = integer(row, "size", 1, MAX_NV12_BYTES)
            data = row.get("payload_hex")
            if (
                size not in (490, 858)
                or not isinstance(data, str)
                or len(data) != size * 2
                or len(bytes.fromhex(data)) != size
            ):
                raise ValueError("X5 calibration bytes do not match packet size")
        elif event_type == "x5_connection":
            if row.get("state") not in ("connect", "disconnect"):
                raise ValueError("invalid X5 connection state")
        elif not isinstance(row.get("reason"), str) or not row["reason"]:
            raise ValueError("missing bad-packet reason")


def check_graph_event(row):
    event_type = row["type"]
    if event_type == "lowcmd_submit":
        integer(row, "returned_ns", row["time_ns"])
        boolean(row, "ok")
        boolean(row, "emergency_mode")
        return
    integer(row, "frame_time_ms", maximum=UINT32_MAX)
    if event_type == "color":
        boolean(row, "camera_matrix_valid")
        boolean(row, "detector_ran")
        integer(row, "ball_status", maximum=2)
        if row["detector_ran"]:
            started = integer(row, "detector_start_ns", 1)
            integer(row, "detector_end_ns", started, row["time_ns"])
            integer(row, "ball_candidates")
        elif (
            row.get("detector_start_ns") is not None
            or row.get("detector_end_ns") is not None
        ):
            raise ValueError("unexpected detector interval without a detector run")
        if "camera_matrix" not in row:
            raise ValueError("missing camera_matrix availability")
        if row["camera_matrix"] is not None or row["camera_matrix_valid"]:
            check_pose(row, "camera_matrix")
        if "robot_camera_matrix" in row:
            check_pose(row, "robot_camera_matrix")
        camera_info = row.get("camera_info")
        if camera_info is not None:
            if not isinstance(camera_info, dict):
                raise ValueError("invalid camera_info object")
            for name in ("width", "height"):
                integer(camera_info, name, 1, 65535)
            for name in INTRINSIC_FIELDS:
                if name not in camera_info:
                    raise ValueError(f"missing camera_info.{name} availability")
                if camera_info[name] is not None:
                    finite(camera_info, name, positive=name in ("fx", "fy"))
        for name, size in (
            ("head_angles_rad", 2),
            ("camera_rotation_correction_rad", 3),
            ("body_rotation_correction_rad", 2),
        ):
            if name in row:
                vector(row, name, size)
        if row.get("joint_time_ms") is not None:
            integer(row, "joint_time_ms", maximum=UINT32_MAX)
    elif event_type in ("cognition_output", "motion_first"):
        integer(row, "ball_last_seen_ms", maximum=UINT32_MAX)
        integer(row, "motion_request")
        if event_type == "cognition_output":
            observations = row.get("filtered_observation_times_ms")
            if "filtered_observation_times_ms" not in row or (
                observations is not None and not isinstance(observations, list)
            ):
                raise ValueError("invalid filtered_observation_times_ms")
            for value in observations or ():
                integer({"observation_ms": value}, "observation_ms", maximum=UINT32_MAX)


def quantiles_ms(durations_ns):
    if not durations_ns:
        return None
    values = sorted(durations_ns)
    return {
        "count": len(values),
        **{
            f"p{percentile}": values[(len(values) * percentile + 99) // 100 - 1]
            / 1_000_000
            for percentile in (50, 95, 99, 100)
        },
    }


def clock_report(anchors):
    anchors.sort(key=lambda row: row["time_ns"])
    differences = [row["realtime_ns"] - row["time_ns"] for row in anchors]
    return {
        "anchors": len(anchors),
        "monotonic_read_bracket_ms": quantiles_ms(
            [row["bracket_ns"] for row in anchors]
        ),
        "adjacent_realtime_offset_change_ms": quantiles_ms(
            [
                abs(differences[index] - differences[index - 1])
                for index in range(1, len(differences))
            ]
        ),
    }


def transport_report(receives):
    out = {
        "receiver_connections_observed": len(
            {row["connection"] for row in receives.values()}
        ),
        "selected_channels": dict(Counter(row["channel"] for row in receives.values())),
        "raw_id_forward_gaps": 0,
        "raw_id_repeats": 0,
        "raw_id_regressions": 0,
        "x5_timestamp_regressions": 0,
    }
    previous = {}
    for row in (receives[key] for key in sorted(receives)):
        group = (row["connection"], row["channel"])
        if before := previous.get(group):
            step = (row["raw_id"] - before["raw_id"]) % (2**32)
            if step == 0:
                out["raw_id_repeats"] += 1
            elif step < 2**31:
                out["raw_id_forward_gaps"] += step - 1
            else:
                out["raw_id_regressions"] += 1
            if row["x5_ns"] < before["x5_ns"]:
                out["x5_timestamp_regressions"] += 1
        previous[group] = row
    return out


def inspect_capture(directory):
    events_path = directory / "events.jsonl"
    images_path = directory / "images.bin"
    file_size = images_path.stat().st_size
    offset = 0
    header = end = None
    frames = {}
    anchors = []
    counts = Counter()
    connection_states = Counter()
    latest = 0

    with events_path.open(encoding="utf-8") as events, images_path.open("rb") as images:
        for line_number, line in enumerate(events, 1):
            try:
                row = read_event(line)
                event_type = row["type"]
                counts[event_type] += 1
                if end is not None:
                    raise ValueError("event after end record")
                if event_type == "session":
                    if line_number != 1 or integer(row, "schema") != 1:
                        raise ValueError("expected a single schema-1 session header")
                    if row.get("clock") != "CLOCK_MONOTONIC":
                        raise ValueError("invalid session clock")
                    integer(row, "queue_events", 1)
                    integer(row, "queue_images", 1)
                    header = row
                if header is None:
                    raise ValueError("missing session header")
                if row["time_ns"] < header["time_ns"]:
                    raise ValueError("event predates the session header")
                if event_type in ("session", "clock_anchor"):
                    integer(row, "realtime_ns", 1)
                    integer(row, "bracket_ns")
                    if event_type == "clock_anchor":
                        integer(row, "frame", maximum=0)
                    anchors.append(row)
                elif event_type in (
                    "x5_calibration",
                    "x5_connection",
                    "low_state",
                    "low_state_rejected",
                    "bad_packet",
                ):
                    check_unkeyed_event(row)
                    if event_type == "x5_connection":
                        connection_states[row["state"]] += 1
                elif event_type == "end":
                    for field in LOSS_FIELDS:
                        integer(row, field)
                    if integer(row, "image_bytes") != file_size or offset != file_size:
                        raise ValueError(
                            "image file length does not match events and footer"
                        )
                    if row["time_ns"] < latest:
                        raise ValueError("end record predates a recorded operation")
                    end = row
                elif event_type in ("receive", "image", "replaced", *GRAPH_STAGES):
                    key = integer(row, "frame", 1)
                    stages = frames.setdefault(key, {})
                    if event_type in stages:
                        raise ValueError(f"duplicate {event_type} for frame {key}")
                    if event_type == "receive":
                        check_receive(row)
                    elif event_type == "image":
                        offset = check_image(row, images, file_size, offset)
                    elif event_type == "replaced":
                        integer(row, "replacement", key + 1)
                    else:
                        check_graph_event(row)
                    stages[event_type] = row
                latest = max(
                    latest,
                    row["time_ns"],
                    row.get("returned_ns", 0) if event_type == "lowcmd_submit" else 0,
                )
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{events_path}:{line_number}: {error}") from error

    if end is None:
        raise ValueError("missing end record: capture did not close cleanly")
    report = summarize(header, end, anchors, counts, frames)
    report["transport"]["connection_events"] = dict(connection_states)
    try:
        marker = (directory / "closed").lstat()
    except FileNotFoundError:
        report["archive_closed"] = False
    else:
        report["archive_closed"] = stat.S_ISREG(marker.st_mode) and marker.st_size == 0
    return report, frames


def graph_report(frames, collector):
    durations = {
        name: [] for name in ("color", "cognition", "motion_first", "lowcmd_submit")
    }
    detector_durations = []
    out = Counter()
    for key, stages in frames.items():
        received = stages.get("receive")
        previous = None
        for stage in ("receive", "image", *GRAPH_STAGES):
            event = stages.get(stage)
            if event is None:
                continue
            time = event["time_ns"]
            if previous is not None and time < previous["time_ns"]:
                raise ValueError(f"frame {key} {stage} predates {previous['type']}")
            previous = event
            if stage in durations and received is not None:
                durations[stage].append(time - received["time_ns"])

        image = stages.get("image")
        color = stages.get("color")
        cognition = stages.get("cognition")
        cognition_output = stages.get("cognition_output")
        motion = stages.get("motion_first")
        command = stages.get("lowcmd_submit")
        if any(
            start in stages and finish not in stages
            for start, finish in zip(GRAPH_STAGES[1:], GRAPH_STAGES)
        ):
            out["incomplete_stage_joins"] += 1
        if image is None and color is not None:
            out["color_without_archived_image"] += 1
        if image is not None:
            for stage in GRAPH_STAGES[:-1]:
                if (
                    stage in stages
                    and stages[stage]["frame_time_ms"] != image["bhuman_ms"]
                ):
                    raise ValueError(
                        f"frame {key} {stage} has a different B-Human timestamp"
                    )
            if color is None:
                out["image_without_color"] += 1
        if color is not None:
            if not color["camera_matrix_valid"]:
                out["invalid_camera_matrix"] += 1
            if color.get("joint_time_ms") is None or "head_angles_rad" not in color:
                out["color_without_head_sample"] += 1
            camera_info = color.get("camera_info")
            if camera_info is None:
                out["color_without_effective_intrinsics"] += 1
            elif image is not None and any(
                camera_info[field] != image[field]
                for field in ("width", "height", *INTRINSIC_FIELDS)
            ):
                out["color_intrinsics_differ_from_image_provider"] += 1
            if color["detector_ran"]:
                if image is not None and color["detector_start_ns"] < image["time_ns"]:
                    raise ValueError(f"frame {key} detector starts before image")
                detector_durations.append(
                    color["detector_end_ns"] - color["detector_start_ns"]
                )
                out[
                    ("detector_no_percept", "detector_seen", "detector_guessed")[
                        color["ball_status"]
                    ]
                ] += 1
            else:
                out["color_without_detector_run"] += 1
            if cognition is None:
                out["color_without_cognition"] += 1
        if cognition_output is not None:
            observations = cognition_output["filtered_observation_times_ms"]
            if observations is None:
                out["cognition_filter_observations_unavailable"] += 1
            elif cognition_output["frame_time_ms"] in observations:
                out["cognition_filter_emitted_current_time"] += 1
            if motion is None:
                out["cognition_output_without_motion_first"] += 1
        if motion is not None and command is None:
            out["motion_first_without_lowcmd_submit"] += 1
        if command is not None and not command["ok"]:
            out["lowcmd_submit_failed"] += 1
        if command is not None and command["emergency_mode"]:
            out["lowcmd_submit_emergency_mode"] += 1

    if out["incomplete_stage_joins"] and not collector["dropped_events"]:
        raise ValueError("graph joins are incomplete with no event drops reported")
    if out["color_without_archived_image"] and not (
        collector["dropped_events"] or collector["dropped_images"]
    ):
        raise ValueError(
            "Color frame has no archived image and no collector drops were reported"
        )
    return {
        "counts": dict(out),
        "receive_to_stage_ms": {
            stage: quantiles_ms(intervals) for stage, intervals in durations.items()
        },
        "detector_interval_ms": quantiles_ms(detector_durations),
    }


def summarize(header, end, anchors, counts, frames):
    collector = {field: end[field] for field in LOSS_FIELDS}
    receives = {
        key: stages["receive"] for key, stages in frames.items() if "receive" in stages
    }
    orphan_frames = replaced = unaccounted = 0
    terminal_censored = False
    terminal = max(receives, default=0)
    receive_to_image = []
    for key, stages in frames.items():
        received = stages.get("receive")
        image = stages.get("image")
        replaced_by = stages.get("replaced")
        if received is None:
            orphan_frames += 1
            continue
        if image is not None:
            if replaced_by is not None:
                raise ValueError(
                    f"frame {key} is both imaged and replaced before imaging"
                )
            if (
                image["channel"] != received["channel"]
                or image["width"] != received["wire_width"]
            ):
                raise ValueError(
                    f"frame {key} receive and image disagree on channel or width"
                )
            if received["wire_height"] not in (image["height"], 2 * image["height"]):
                raise ValueError(
                    f"frame {key} has incompatible wire and selected image heights"
                )
            if (
                received["wire_height"] == image["height"]
                and received["wire_channel"] != image["channel"]
            ):
                raise ValueError(
                    f"frame {key} separate wire image has a different channel"
                )
            if image["time_ns"] < received["time_ns"]:
                raise ValueError(f"frame {key} image predates receive")
            receive_to_image.append(image["time_ns"] - received["time_ns"])
        elif replaced_by is not None:
            replacement = receives.get(replaced_by["replacement"])
            if replacement is None:
                orphan_frames += 1
            elif replacement["time_ns"] < received["time_ns"]:
                raise ValueError(f"frame {key} is replaced by an earlier arrival")
            replaced += 1
        else:
            unaccounted += 1
            terminal_censored = terminal_censored or key == terminal

    if orphan_frames and not collector["dropped_events"]:
        raise ValueError("frame joins are incomplete with no event drops reported")
    return {
        "schema": header["schema"],
        "duration_s": (end["time_ns"] - header["time_ns"]) / 1_000_000_000,
        "events": dict(counts),
        "collector": collector,
        "image_bytes": end["image_bytes"],
        "frame_accounting": {
            "replaced_before_image": replaced,
            "receive_without_image_or_replacement": unaccounted,
            "terminal_receive_without_image_or_replacement": terminal_censored,
            "incomplete_receive_joins": orphan_frames,
        },
        "transport": transport_report(receives),
        "clock": clock_report(anchors),
        "receive_to_image_ms": quantiles_ms(receive_to_image),
        "graph": graph_report(frames, collector),
    }


def acceptance_issues(report):
    issues = [name for name, count in report["collector"].items() if count]
    if not report["archive_closed"]:
        issues.append("archive_close_not_confirmed")
    if report["events"].get("bad_packet", 0):
        issues.append("bad_packets")
    transport = report["transport"]
    connections = transport["connection_events"]
    if (
        transport["receiver_connections_observed"] > 1
        or connections.get("connect", 0) > 1
    ):
        issues.append("reconnects")
    if connections.get("disconnect", 0):
        issues.append("disconnected")
    if transport["x5_timestamp_regressions"]:
        issues.append("x5_timestamp_regressions")
    frames = report["frame_accounting"]
    if (
        frames["receive_without_image_or_replacement"]
        > frames["terminal_receive_without_image_or_replacement"]
    ):
        issues.append("nonterminal_receives_unaccounted")
    for event in (
        "receive",
        "image",
        "color",
        "cognition",
        "cognition_output",
        "motion_first",
        "lowcmd_submit",
        "x5_calibration",
        "low_state",
    ):
        if not report["events"].get(event, 0):
            issues.append(f"missing_{event}_evidence")
    counts = report["graph"]["counts"]
    if not report["graph"]["detector_interval_ms"]:
        issues.append("missing_detector_run")
    if counts.get("invalid_camera_matrix", 0) == report["events"].get("color", 0) > 0:
        issues.append("missing_valid_camera_matrix")
    if (
        counts.get("color_without_head_sample", 0)
        == report["events"].get("color", 0)
        > 0
    ):
        issues.append("missing_color_head_sample")
    if counts.get("lowcmd_submit_failed", 0):
        issues.append("failed_lowcmd_submit")
    return issues


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="closed capture directory")
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="exit 1 on capture losses or missing stages",
    )
    parser.add_argument(
        "--sha256",
        action="store_true",
        help="include file digests for post-copy verification",
    )
    parser.add_argument(
        "--frames-jsonl", type=Path, help="export frame-keyed joins to a new JSONL file"
    )
    args = parser.parse_args()
    try:
        report, frames = inspect_capture(args.directory)
        report["acceptance_issues"] = acceptance_issues(report)
        if args.sha256:
            report["sha256"] = {
                name: sha256(args.directory / name)
                for name in ("events.jsonl", "images.bin")
            }
        if args.frames_jsonl:
            with args.frames_jsonl.open("x", encoding="utf-8") as output:
                for key in sorted(frames):
                    output.write(
                        json.dumps({"frame": key, **frames[key]}, allow_nan=False)
                        + "\n"
                    )
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(args.require_clean and bool(report["acceptance_issues"]))


if __name__ == "__main__":
    sys.exit(main())
