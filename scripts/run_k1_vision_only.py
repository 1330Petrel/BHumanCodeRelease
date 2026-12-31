#!/usr/bin/env python3
"""Record live K1 ROS inputs and run the native Color/Cognition graph."""

import argparse
import json
import math
import os
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__:
    from .capture_mark2_vendor_ros import host_firmware, info_value, positive_seconds
else:
    from capture_mark2_vendor_ros import host_firmware, info_value, positive_seconds

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "/boostercamera/head/rgb"
HEAD = "/head_pose_stamped"
ODOM = "/odom"
LOW = "/low_state"
HEAD_LINK = "head_pitch_link"
HEAD_POINT = "head_point"
INPUT_CAPACITY = 32
MIN_TIMESTAMP_MS = 100_000
BALL_RADIUS_MM = 95
ALIGN_WAIT_NS = 75_000_000
SOURCE_SKEW_NS = 100_000_000


def monotonic_ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def stamp(msg):
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def xyz(vector):
    return [vector.x, vector.y, vector.z]


def quaternion_matrix(q):
    values = np.array((q.w, q.x, q.y, q.z))
    length = np.linalg.norm(values)
    if not np.isfinite(length) or length < 1e-9:
        raise ValueError("invalid orientation")
    w, x, y, z = values / length
    return np.array(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
        )
    )


def orientation(q):
    return [q.w, q.x, q.y, q.z]


def transform(msg):
    return np.array(xyz(msg.translation)), quaternion_matrix(msg.rotation)


def tf_record(sample):
    return {
        "ros_header_ns": sample.key,
        "receive_monotonic_ns": sample.receipt_ns,
        "translation_m": xyz(sample.value.translation),
        "quaternion_wxyz": orientation(sample.value.rotation),
    }


def camera_in_body(head, camera_tf, point_tf):
    camera_t, camera_r = transform(camera_tf)
    if point_tf is not None:
        point_t, point_r = transform(point_tf)
        camera_t = point_r.T @ (camera_t - point_t)
        camera_r = point_r.T @ camera_r
    head_t, head_r = np.array(xyz(head.position)), quaternion_matrix(head.orientation)
    return head_t + head_r @ camera_t, head_r @ camera_r


def relative_odometry(pose, origin):
    rotation = quaternion_matrix(pose.orientation)
    x, y, _ = xyz(pose.position)
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    if origin is None:
        origin = (x, y, yaw)
    x, y, angle = x - origin[0], y - origin[1], origin[2]
    c, s = math.cos(angle), math.sin(angle)
    return (
        1000 * (c * x + s * y),
        1000 * (-s * x + c * y),
        math.remainder(yaw - angle, math.tau),
    ), origin


def nv12_to_yuyv(data, width, height, stride):
    if min(width, height) <= 0 or width % 2 or height % 2 or stride < width:
        raise ValueError("invalid NV12 shape or stride")
    if len(data) != stride * (height + height // 2):
        raise ValueError("NV12 byte count disagrees with stride and dimensions")
    nv12 = np.frombuffer(data, dtype=np.uint8).reshape(height + height // 2, stride)
    yuyv = np.empty((height, width * 2), dtype=np.uint8)
    yuyv[:, ::2] = nv12[:height, :width]
    yuyv[::2, 1::2] = yuyv[1::2, 1::2] = nv12[height:, :width]
    return yuyv.tobytes()


def imu_from_cdr(raw):
    # LowState starts with fixed ImuState float32 arrays: rpy, gyro, acc.
    if len(raw) < 40 or raw[:2] not in (b"\0\0", b"\0\1"):
        raise ValueError("unsupported LowState CDR layout")
    values = struct.unpack_from(("<" if raw[1] else ">") + "9f", raw, 4)
    if not all(map(math.isfinite, values)):
        raise ValueError("non-finite LowState IMU data")
    return {"rpy": values[:3], "gyro_rad_s": values[3:6], "acc": values[6:]}


@dataclass
class Image:
    event: dict
    data: bytes


@dataclass
class Sample:
    key: int
    receipt_ns: int
    value: object


def nearest(samples, key):
    return min(samples, key=lambda sample: abs(sample.key - key), default=None)


class Inputs:
    def __init__(self, head_origin):
        self.head_origin = head_origin
        self.condition = threading.Condition()
        self.camera = deque(maxlen=48)
        self.head = deque(maxlen=256)
        self.odom = deque(maxlen=1024)
        self.imu = deque(maxlen=1024)
        self.tf = {}
        self.closed = False

    def record(self, name, key, value, receipt):
        if key <= 0:
            return
        with self.condition:
            getattr(self, name).append(Sample(key, receipt, value))
            if name == "camera":
                self.condition.notify()

    def transforms(self, msg):
        receipt = monotonic_ns()
        with self.condition:
            for entry in msg.transforms:
                child = entry.child_frame_id
                if entry.header.frame_id == HEAD_LINK and (
                    child == HEAD_POINT or "optical" in child
                ):
                    if child not in self.tf:
                        self.condition.notify()
                    self.tf[child] = Sample(stamp(entry), receipt, entry.transform)

    def finish(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def align(self, event):
        source = event["ros_header_ns"]
        receipt = event["receive_monotonic_ns"]
        camera_frame = event["frame_id"]
        with self.condition:
            while True:
                camera = next(
                    (
                        sample
                        for sample in reversed(self.camera)
                        if sample.key == source
                        and sample.value.header.frame_id == camera_frame
                    ),
                    None,
                )
                head = nearest(self.head, source)
                odom = nearest(self.odom, source)
                imu = nearest(self.imu, receipt)
                camera_tf = self.tf.get(camera_frame)
                point_tf = self.tf.get(HEAD_POINT)
                missing = [
                    label
                    for label, sample, key in (
                        ("camera_info_exact_stamp", camera, source),
                        ("head_pose", head, source),
                        ("odometry", odom, source),
                        ("imu", imu, receipt),
                    )
                    if sample is None or abs(sample.key - key) > SOURCE_SKEW_NS
                ]
                if camera_tf is None:
                    missing.append("camera_tf")
                if self.head_origin == HEAD_POINT and point_tf is None:
                    missing.append("head_point_tf")
                remaining = receipt + ALIGN_WAIT_NS - monotonic_ns()
                if not missing or self.closed or remaining <= 0:
                    return missing, (camera, head, odom, imu, camera_tf, point_tf)
                self.condition.wait(remaining / 1e9)


def validate_candidate(binary):
    if not os.access(binary, os.X_OK):
        raise ValueError(f"candidate is not executable: {binary}")
    with binary.open("rb") as stream:
        header = stream.read(20)
        if (
            header[:6] != b"\x7fELF\x02\x01"
            or header[18:] != b"\xb7\x00"
            or b"K1_VISION_ONLY_V1" not in stream.read()
        ):
            raise ValueError("candidate lacks the K1 vision-only ARM64 ELF entry")


def write_jsonl(stream, record):
    stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


class Spool:
    def __init__(self, session, inputs, max_inflight):
        self.session = session
        self.inputs = inputs
        self.max_inflight = max_inflight
        self.images = queue.Queue(INPUT_CAPACITY)
        self.overflow = queue.Queue(128)
        self.counts = Counter()
        self.error = None
        self.started = False
        self.origin_stamp = None
        self.last_timestamp = 0
        self.odom_origin = None
        self.estimate_offset = 0
        self.completed = 0
        self.published = 0
        self.inflight_timestamps = deque()
        self.thread = threading.Thread(target=self.write)
        for dirname in ("nv12", "yuyv", "lowstate"):
            (session / dirname).mkdir()
        self.manifest_path = session / "manifest.tsv"
        self.manifest_path.touch(exist_ok=False)

    def image(self, msg, info=None):
        received = monotonic_ns()
        sequence = self.counts["received"]
        self.counts["received"] += 1
        event = {
            "image_sequence": sequence,
            "ros_header_ns": stamp(msg),
            "receive_monotonic_ns": received,
            "receive_realtime_ns": time.time_ns(),
            "dds_source_timestamp_ns": info_value(info, "source_timestamp"),
            "raw_x5_timestamp_ns": None,
            "exposure_us": None,
            "gain": None,
            "frame_id": msg.header.frame_id,
            "encoding": msg.encoding,
            "width": msg.width,
            "height": msg.height,
            "step": msg.step,
            "is_bigendian": msg.is_bigendian,
        }
        byte_count = len(msg.data)
        event["source_bytes"] = byte_count
        supported = (msg.width, msg.height) == (
            544,
            448,
        ) and msg.encoding.lower() == "nv12"
        complete = msg.width <= msg.step <= msg.width * 2 and byte_count == msg.step * (
            msg.height + msg.height // 2
        )
        if not supported or not complete:
            event["status"] = (
                "unsupported_image" if not supported else "invalid_image_payload"
            )
        try:
            self.images.put_nowait(
                Image(event, bytes(msg.data) if supported and complete else b"")
            )
        except queue.Full:
            self.counts["capture_queue_full"] += 1
            event["status"] = "capture_queue_full"
            try:
                self.overflow.put_nowait(event)
            except queue.Full:
                self.counts["overflow_metadata_discarded"] += 1

    def acknowledge(self):
        path = self.session / "estimates.jsonl"
        if not path.is_file():
            return
        with path.open("rb") as stream:
            stream.seek(self.estimate_offset)
            for line in iter(stream.readline, b""):
                if not line.endswith(b"\n"):
                    break
                expected = (
                    self.inflight_timestamps[0] if self.inflight_timestamps else None
                )
                record = json.loads(line)
                if (
                    expected is None
                    or not isinstance(record, dict)
                    or record.get("timestamp_ms") != expected
                ):
                    raise ValueError(
                        "native Cognition acknowledgement does not match the manifest"
                    )
                self.inflight_timestamps.popleft()
                self.estimate_offset += len(line)
                self.completed += 1

    def model(self, event, image, aligned, manifest, *, admit=True):
        camera, head, odom, imu, camera_tf, point_tf = aligned
        origin = point_tf if self.inputs.head_origin == HEAD_POINT else None
        camera_t, camera_r = camera_in_body(
            head.value.pose, camera_tf.value, origin.value if origin else None
        )
        measured_odom = odom.value.pose.pose
        odom_fields, odom_origin = relative_odometry(measured_odom, self.odom_origin)
        low = imu_from_cdr(imu.value)
        cal = camera.value
        intrinsics = [cal.k[0], cal.k[4], cal.k[2], cal.k[5]]
        fields = [*intrinsics, *camera_r.ravel(), *(camera_t * 1000)]
        geometry = fields + [
            *odom_fields,
            *cal.k,
            *cal.p,
            *cal.d,
            *xyz(measured_odom.position),
        ]
        if not all(map(math.isfinite, geometry)) or min(intrinsics[:2]) <= 0:
            raise ValueError("non-finite or invalid geometry")
        if (cal.width, cal.height) != (event["width"], event["height"]):
            raise ValueError("CameraInfo dimensions do not match image")
        low_name = f"lowstate/{event['image_sequence']:08d}.cdr"
        (self.session / low_name).write_bytes(imu.value)
        event.update(
            lowstate_cdr_file=low_name,
            camera_info={
                "ros_header_ns": camera.key,
                "receive_monotonic_ns": camera.receipt_ns,
                "k": list(cal.k),
                "p": list(cal.p),
                "distortion_model": cal.distortion_model,
                "d": list(cal.d),
            },
            head_pose={
                "ros_header_ns": head.key,
                "receive_monotonic_ns": head.receipt_ns,
                "frame_id": head.value.header.frame_id,
                "translation_m": xyz(head.value.pose.position),
                "quaternion_wxyz": orientation(head.value.pose.orientation),
            },
            odometry={
                "ros_header_ns": odom.key,
                "receive_monotonic_ns": odom.receipt_ns,
                "frame_id": odom.value.header.frame_id,
                "child_frame_id": odom.value.child_frame_id,
                "x_y_mm_yaw_rad": odom_fields,
                "source_translation_m": xyz(measured_odom.position),
                "source_quaternion_wxyz": orientation(measured_odom.orientation),
            },
            imu={"receive_monotonic_ns": imu.receipt_ns, **low},
            camera_geometry={
                "head_pose_origin": self.inputs.head_origin,
                "reference": "head pose parent used as a ground-plane proxy",
                "vendor_axes": "x-forward, y-left, z-up camera-mount convention",
                "translation_mm": (camera_t * 1000).tolist(),
                "rotation_row_major": camera_r.ravel().tolist(),
                "ball_radius_mm": BALL_RADIUS_MM,
                "vendor_head_pitch_to_camera": tf_record(camera_tf),
                "vendor_head_pitch_to_head_point": tf_record(point_tf)
                if point_tf
                else None,
            },
        )
        if not admit:
            event["status"] = "native_queue_full"
            return
        stamp_ns = event["ros_header_ns"]
        first_stamp = self.origin_stamp if self.origin_stamp is not None else stamp_ns
        timestamp = MIN_TIMESTAMP_MS + (stamp_ns - first_stamp) // 1_000_000
        if timestamp <= self.last_timestamp or timestamp >= 2**32:
            event["status"] = "nonmonotonic_ros_stamp"
            return
        yuyv_name = f"yuyv/{self.published:08d}.yuyv"
        (self.session / yuyv_name).write_bytes(
            nv12_to_yuyv(image.data, event["width"], event["height"], event["step"])
        )
        event.update(
            status="submitted",
            native_frame=self.published,
            timestamp_ms=timestamp,
            yuyv_file=yuyv_name,
            manifest_ready_monotonic_ns=monotonic_ns(),
        )
        row = [
            timestamp,
            event["width"] // 2,
            event["height"],
            *fields,
            BALL_RADIUS_MM,
            yuyv_name,
            *odom_fields,
            low["gyro_rad_s"][2],
            event["receive_monotonic_ns"],
        ]
        manifest.write("\t".join(map(str, row)) + "\n")
        manifest.flush()
        self.odom_origin = odom_origin
        self.origin_stamp = first_stamp
        self.last_timestamp = timestamp
        self.published += 1
        self.inflight_timestamps.append(timestamp)

    def write(self):
        try:
            with (
                self.manifest_path.open("a", encoding="utf-8") as manifest,
                (self.session / "frames.jsonl").open("x", encoding="utf-8") as log,
            ):
                for image in iter(self.images.get, None):
                    while not self.overflow.empty():
                        write_jsonl(log, self.overflow.get_nowait())
                    event = image.event
                    if image.data:
                        raw_name = f"nv12/{event['image_sequence']:08d}.nv12"
                        (self.session / raw_name).write_bytes(image.data)
                        event["nv12_file"] = raw_name
                        event["nv12_bytes"] = len(image.data)
                        if event["ros_header_ns"] <= 0:
                            event["status"] = "missing_ros_stamp"
                        else:
                            missing, aligned = self.inputs.align(event)
                            if missing:
                                event.update(status="unmatched_input", missing=missing)
                            else:
                                self.acknowledge()
                                admit = (
                                    self.published - self.completed < self.max_inflight
                                )
                                try:
                                    self.model(
                                        event, image, aligned, manifest, admit=admit
                                    )
                                except ValueError as exc:
                                    event.update(
                                        status="invalid_input", detail=str(exc)
                                    )
                    self.counts[event["status"]] += 1
                    write_jsonl(log, event)
                while not self.overflow.empty():
                    write_jsonl(log, self.overflow.get_nowait())
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.error = str(exc)

    def finish(self):
        self.inputs.finish()
        if self.started:
            while self.thread.is_alive():
                try:
                    self.images.put(None, timeout=0.1)
                except queue.Full:
                    continue
                break
            self.thread.join()
        (self.session / "manifest.done").touch(exist_ok=False)


def launch(args, imports):
    rclpy, qos, messages, shutdown_error = imports
    session = args.directory.resolve()
    binary, config = args.binary.resolve(), args.config_root.resolve()
    validate_candidate(binary)
    if not (config / "Config/Scenarios/K1VisionOnly").is_dir():
        raise ValueError(f"K1 vision-only graph configuration missing under {config}")
    os.umask(0o077)
    session.mkdir(mode=0o700)
    start = monotonic_ns()
    inputs = Inputs(args.head_pose_origin)
    spool = Spool(session, inputs, args.max_inflight)
    command = [
        str(binary),
        "--vision-only",
        "--session",
        str(session),
        "--config-root",
        str(config),
    ]
    rclpy.init(args=[])
    node = rclpy.create_node(
        "bhuman_k1_vision_capture", enable_rosout=False, start_parameter_services=False
    )
    child = None
    failure = None
    capture_start = capture_end = None
    try:
        node.create_subscription(
            messages["image"], args.image_topic, spool.image, qos["sensor"]
        )

        # ROS Humble determines whether callbacks request MessageInfo by arity.
        def stamped_callback(name):
            return lambda msg: inputs.record(name, stamp(msg), msg, monotonic_ns())

        for name, topic in (
            ("camera", args.image_topic + "/camera_info"),
            ("head", HEAD),
            ("odom", ODOM),
        ):
            node.create_subscription(
                messages[name], topic, stamped_callback(name), qos["sensor"]
            )

        def lowstate(raw):
            receipt = monotonic_ns()
            inputs.record("imu", receipt, raw, receipt)

        node.create_subscription(
            messages["low"], LOW, lowstate, qos["sensor"], raw=True
        )
        node.create_subscription(
            messages["tf"], "/tf", inputs.transforms, qos["sensor"]
        )
        node.create_subscription(
            messages["tf"], "/tf_static", inputs.transforms, qos["static"]
        )
        spool.thread.start()
        spool.started = True
        with (session / "native.log").open("x", encoding="utf-8") as log:
            child = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=config,
                start_new_session=True,
            )
        capture_start = monotonic_ns()
        deadline = capture_start + int(args.duration * 1e9)
        while rclpy.ok() and spool.error is None and child.poll() is None:
            seconds = (deadline - monotonic_ns()) / 1e9
            if seconds <= 0:
                break
            rclpy.spin_once(node, timeout_sec=min(0.1, seconds))
        if child.poll() is not None:
            failure = (
                f"native vision stopped before input closed (exit {child.returncode})"
            )
    except (shutdown_error, KeyboardInterrupt):
        pass
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        failure = str(exc)
    finally:
        capture_end = monotonic_ns()
        node.destroy_node()
        rclpy.try_shutdown()
        spool.finish()
        if child is not None:
            try:
                child.wait(timeout=args.drain_timeout)
            except subprocess.TimeoutExpired:
                child.terminate()
                failure = "native vision drain timed out"
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()

    try:
        spool.acknowledge()
    except (OSError, ValueError) as exc:
        failure = failure or str(exc)
    complete = (
        child is not None
        and child.returncode == 0
        and failure is None
        and spool.error is None
        and spool.published > 0
        and spool.completed == spool.published
    )
    summary = {
        "schema": 1,
        "source": "vendor_ros_to_bhuman_k1_vision_only",
        "firmware": host_firmware(),
        "image_topic": args.image_topic,
        "native_command": command,
        "head_pose_origin": args.head_pose_origin,
        "capture_duration_s": (capture_end - capture_start) / 1e9
        if capture_start is not None
        else None,
        "wall_duration_s": (monotonic_ns() - start) / 1e9,
        "clock": "CLOCK_MONOTONIC on K1; ROS Image Header retained separately; exposure phase unknown",
        "counts": dict(spool.counts),
        "native_published": spool.published,
        "native_completed": spool.completed,
        "native_exit": child.returncode if child is not None else None,
        "error": failure or spool.error,
        "archive_closed": complete,
    }
    rendered = json.dumps(summary, indent=2) + "\n"
    (session / "summary.json").write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if complete else 1


def positive_count(value):
    count = int(value)
    if count <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new capture directory")
    parser.add_argument("--duration", type=positive_seconds, default=60.0)
    parser.add_argument(
        "--max-inflight",
        type=positive_count,
        default=2,
        help="maximum pending native frames (default: %(default)s)",
    )
    parser.add_argument("--drain-timeout", type=positive_seconds, default=30.0)
    parser.add_argument("--image-topic", default=IMAGE)
    parser.add_argument(
        "--binary", type=Path, default=ROOT / "Build/Linux/Booster/Develop/bhuman"
    )
    parser.add_argument("--config-root", type=Path, default=ROOT)
    parser.add_argument(
        "--head-pose-origin", choices=(HEAD_POINT, HEAD_LINK), default=HEAD_POINT
    )
    args = parser.parse_args()
    try:
        import rclpy
        from rclpy.executors import ExternalShutdownException
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from rosidl_runtime_py.utilities import get_message

        messages = {
            name: get_message(ros_type)
            for name, ros_type in (
                ("image", "sensor_msgs/msg/Image"),
                ("camera", "sensor_msgs/msg/CameraInfo"),
                ("head", "geometry_msgs/msg/PoseStamped"),
                ("odom", "nav_msgs/msg/Odometry"),
                ("low", "booster_interface/msg/LowState"),
                ("tf", "tf2_msgs/msg/TFMessage"),
            )
        }
        qos = {
            "sensor": QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT),
            "static": QoSProfile(
                depth=10,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        }

        def stop_on_disconnect(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGHUP, stop_on_disconnect)
        return launch(args, (rclpy, qos, messages, ExternalShutdownException))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"K1 vision-only capture failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
