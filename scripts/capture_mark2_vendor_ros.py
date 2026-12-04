#!/usr/bin/env python3
"""Capture the live vendor ROS image and telemetry streams in a bounded ROS bag."""

import argparse
import json
import math
import os
import queue
import socket
import struct
import sys
import threading
import time
from collections import Counter
from pathlib import Path

IMAGE_TOPIC = "/boostercamera/head/rgb"
AUXILIARY_TOPICS = (
    "/boostercamera/head/rgb/camera_info",
    "/head_pose_stamped",
    "/low_state",
)
IMAGE_TYPES = {"sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"}
QUEUE_ENTRIES = 128
QUEUE_BYTES = 32 * 1024 * 1024


def info_value(info, key):
    value = info.get(key) if isinstance(info, dict) else getattr(info, key, None)
    return value if isinstance(value, int) and value > 0 else None


def header_stamp_ns(data):
    # ROS CDR1 encapsulation is four bytes. std_msgs/Header begins with ROS Time.
    if len(data) < 12 or data[:2] not in (b"\x00\x00", b"\x00\x01"):
        return None
    sec, nanosec = struct.unpack_from("<iI" if data[1] else ">iI", data, 4)
    if sec < 0 or nanosec >= 1_000_000_000 or not (sec or nanosec):
        return None
    return sec * 1_000_000_000 + nanosec


def host_firmware():
    path = Path("/opt/booster/version.txt")
    try:
        for line in reversed(path.read_text().splitlines()):
            if line.startswith("Version:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


class Archive:
    def __init__(self, directory, topics, bag_api):
        self.directory = directory
        self.topics = topics
        self.pending = queue.Queue(QUEUE_ENTRIES)
        self.queue_lock = threading.Lock()
        self.queued_bytes = 0
        self.received = Counter()
        self.dropped = Counter()
        self.written = Counter()
        self.written_bytes = Counter()
        self.failure = None
        self.monotonic_origin = time.monotonic_ns()
        self.realtime_origin = time.time_ns()
        directory.mkdir(mode=0o700)
        self.writer = bag_api.SequentialWriter()
        self.writer.open(
            bag_api.StorageOptions(uri=str(directory / "bag"), storage_id="sqlite3"),
            bag_api.ConverterOptions("", ""),
        )
        for topic, (type_name, _) in topics.items():
            self.writer.create_topic(
                bag_api.TopicMetadata(
                    name=topic, type=type_name, serialization_format="cdr"
                )
            )
        self.worker = threading.Thread(target=self.write_pending)
        self.worker.start()

    def receive(self, topic, has_header, data, info):
        monotonic = time.monotonic_ns()
        realtime = time.time_ns()
        self.received[topic] += 1
        event = {
            "topic": topic,
            "received_monotonic_ns": monotonic,
            "received_realtime_ns": realtime,
            "bag_timestamp_ns": self.realtime_origin
            + (monotonic - self.monotonic_origin),
            "dds_source_timestamp_ns": info_value(info, "source_timestamp"),
            "header_stamp_ns": header_stamp_ns(data) if has_header else None,
            "bytes": len(data),
        }
        with self.queue_lock:
            if self.queued_bytes + len(data) > QUEUE_BYTES or self.pending.full():
                self.dropped[topic] += 1
                return
            self.pending.put_nowait((data, event))
            self.queued_bytes += len(data)

    def write_pending(self):
        stream = None
        try:
            stream = (self.directory / "events.jsonl").open("x", encoding="utf-8")
        except OSError as error:
            self.failure = str(error)
        try:
            sequence = 0
            while (entry := self.pending.get()) is not None:
                data, event = entry
                with self.queue_lock:
                    self.queued_bytes -= len(data)
                if self.failure is not None:
                    continue
                topic = event["topic"]
                try:
                    self.writer.write(topic, data, event["bag_timestamp_ns"])
                    stream.write(json.dumps({"sequence": sequence, **event}) + "\n")
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    self.failure = str(error)
                else:
                    self.written[topic] += 1
                    self.written_bytes[topic] += len(data)
                    sequence += 1
        finally:
            if stream is not None:
                try:
                    stream.close()
                except OSError as error:
                    self.failure = str(error)

    def close(self):
        self.pending.put(None)
        self.worker.join()
        writer = self.writer
        self.writer = None
        if hasattr(writer, "close"):
            writer.close()
        del writer
        metadata = self.directory / "bag" / "metadata.yaml"
        return metadata.is_file() and self.failure is None

    def summary(self, closed, image_topic, requested, capture_duration_s):
        return {
            "schema": 1,
            "source": "booster_vendor_ros",
            "host": socket.gethostname(),
            "firmware": host_firmware(),
            "image_topic": image_topic,
            "capture_duration_s": capture_duration_s,
            "wall_duration_s": (time.monotonic_ns() - self.monotonic_origin)
            / 1_000_000_000,
            "clock_anchor": {
                "monotonic_ns": self.monotonic_origin,
                "realtime_ns": self.realtime_origin,
            },
            "unavailable_topics": [
                name for name in requested if name not in self.topics
            ],
            "topics": [
                {
                    "name": name,
                    "type": message_type,
                    "received": self.received[name],
                    "written": self.written[name],
                    "serialized_bytes": self.written_bytes[name],
                    "dropped": self.dropped[name],
                }
                for name, (message_type, _) in self.topics.items()
            ],
            "archive_closed": closed,
            "archive_error": self.failure,
            "raw_x5_timestamp_ns": None,
            "exposure": None,
            "gain": None,
        }


def subscription_callback(archive, topic, has_header):
    def callback(data, info=None):
        archive.receive(topic, has_header, data, info)

    return callback


def discover(node, image, requested, timeout, spin_once):
    deadline = time.monotonic() + timeout
    while True:
        topics = dict(node.get_topic_names_and_types())
        if all(name in topics for name in requested) or time.monotonic() >= deadline:
            break
        spin_once(node, timeout_sec=0.1)
    if image not in topics:
        raise ValueError(f"image topic not discovered: {image}")
    resolved = {}
    for name in requested:
        types = topics.get(name)
        if not types:
            print(f"optional topic not discovered: {name}", file=sys.stderr)
            continue
        if len(types) != 1 or (name == image and types[0] not in IMAGE_TYPES):
            error = f"unexpected ROS message type for {name}: {types}"
            if name == image:
                raise ValueError(error)
            print(error, file=sys.stderr)
            continue
        resolved[name] = types[0]
    return resolved


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number of seconds")
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new private output directory")
    parser.add_argument("--duration", type=positive_seconds, default=10.0)
    parser.add_argument("--discovery-timeout", type=positive_seconds, default=5.0)
    parser.add_argument("--image-topic", default=IMAGE_TOPIC)
    parser.add_argument("--topic", action="append", help="override auxiliary topics")
    args = parser.parse_args()
    requested = tuple(
        dict.fromkeys((args.image_topic, *(args.topic or AUXILIARY_TOPICS)))
    )

    try:
        import rclpy
        import rosbag2_py
        from rclpy.executors import ExternalShutdownException
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from rosidl_runtime_py.utilities import get_message
    except ImportError as error:
        parser.exit(
            2, f"Source the robot's ROS and message setup before capture: {error}\n"
        )

    os.umask(0o077)
    rclpy.init(args=[])
    node = rclpy.create_node(
        "mark2_vendor_capture", enable_rosout=False, start_parameter_services=False
    )
    archive = None
    capture_start = None
    capture_duration_s = None
    try:
        discovered = discover(
            node, args.image_topic, requested, args.discovery_timeout, rclpy.spin_once
        )
        topics = {}
        for name, type_name in discovered.items():
            try:
                message = get_message(type_name)
            except (ImportError, AttributeError, ValueError) as error:
                if name == args.image_topic:
                    raise
                print(f"optional topic {name}: {error}", file=sys.stderr)
            else:
                topics[name] = (type_name, message)
        archive = Archive(args.directory.resolve(), topics, rosbag2_py)
        for name, (_, message_class) in topics.items():
            first_field = next(
                iter(message_class.get_fields_and_field_types().items()), None
            )
            has_header = first_field in (
                ("header", "std_msgs/Header"),
                ("header", "std_msgs/msg/Header"),
            )
            publishers = node.get_publishers_info_by_topic(name)
            transient_local = publishers and all(
                info.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL
                for info in publishers
            )
            qos = QoSProfile(
                depth=10,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=(
                    DurabilityPolicy.TRANSIENT_LOCAL
                    if transient_local
                    else DurabilityPolicy.VOLATILE
                ),
            )

            callback = subscription_callback(archive, name, has_header)
            node.create_subscription(message_class, name, callback, qos, raw=True)
        capture_start = time.monotonic()
        deadline = capture_start + args.duration
        while rclpy.ok() and archive.failure is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            rclpy.spin_once(node, timeout_sec=min(remaining, 0.1))
    except (ExternalShutdownException, KeyboardInterrupt):
        pass
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError) as error:
        if archive is not None:
            archive.failure = str(error)
        else:
            print(error, file=sys.stderr)
    finally:
        if capture_start is not None:
            capture_duration_s = time.monotonic() - capture_start
        node.destroy_node()
        rclpy.try_shutdown()

    if archive is None:
        return 2
    try:
        closed = archive.close()
    except (OSError, RuntimeError) as error:
        archive.failure = str(error)
        closed = False
    summary = archive.summary(closed, args.image_topic, requested, capture_duration_s)
    rendered = json.dumps(summary, indent=2)
    (archive.directory / "summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if not closed or not archive.written[args.image_topic]:
        return 1
    return 3 if sum(archive.dropped.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
