import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Namespace

import numpy as np

from scripts.run_k1_vision_only import (
    Image,
    Inputs,
    Sample,
    Spool,
    camera_in_body,
    imu_from_cdr,
    nv12_to_yuyv,
)


class VisionOnlyInputTest(unittest.TestCase):
    def test_padded_nv12_preserves_luma_and_repeats_chroma(self):
        nv12 = bytes([10, 20, 0, 30, 40, 0, 110, 150, 0])
        self.assertEqual(
            nv12_to_yuyv(nv12, 2, 2, 3), bytes([10, 110, 20, 150, 30, 110, 40, 150])
        )
        with self.assertRaises(ValueError):
            nv12_to_yuyv(nv12[:-1], 2, 2, 3)

    def test_imu_layout_does_not_consume_motor_array(self):
        cdr = b"\x00\x01\x00\x00" + struct.pack("<9f", *range(9)) + b"motors"
        self.assertEqual(imu_from_cdr(cdr)["gyro_rad_s"], (3.0, 4.0, 5.0))

    def test_camera_pose_can_be_relative_to_head_point(self):
        q = Namespace(w=1, x=0, y=0, z=0)
        measured = Namespace(position=Namespace(x=0, y=0, z=0.9), orientation=q)
        camera = Namespace(translation=Namespace(x=0.06, y=0.01, z=0.11), rotation=q)
        point = Namespace(translation=Namespace(x=0.05, y=0, z=0.10), rotation=q)
        p, r = camera_in_body(measured, camera, point)
        np.testing.assert_allclose(p, [0.01, 0.01, 0.91])
        np.testing.assert_allclose(r, np.eye(3))

    def test_queue_full_keeps_aligned_inputs_without_consuming_a_native_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            spool = Spool(path, Inputs("head_pitch_link"), 1)
            ident = Namespace(w=1, x=0, y=0, z=0)
            position = Namespace(x=0, y=0, z=1)
            pose = Namespace(position=position, orientation=ident)
            hdr = Namespace(frame_id="cam")
            cal = Namespace(
                header=hdr,
                width=2,
                height=2,
                distortion_model="",
                d=[],
                k=[2, 0, 1, 0, 2, 1, 0, 0, 1],
                p=[],
            )
            tf = Namespace(translation=Namespace(x=0, y=0, z=0), rotation=ident)
            odom = Namespace(
                pose=Namespace(pose=pose), header=hdr, child_frame_id="body"
            )
            imu = b"\x00\x01\x00\x00" + struct.pack("<9f", *range(9))
            aligned = (
                Sample(10, 100, cal),
                Sample(10, 100, Namespace(pose=pose, header=hdr)),
                Sample(10, 100, odom),
                Sample(100, 100, imu),
                Sample(0, 100, tf),
                None,
            )
            event = {
                "image_sequence": 7,
                "ros_header_ns": 10,
                "receive_monotonic_ns": 100,
                "width": 2,
                "height": 2,
                "step": 2,
            }
            rejected = dict(event, image_sequence=6)
            with spool.manifest_path.open("a") as manifest:
                spool.model(
                    rejected, Image(rejected, b""), aligned, manifest, admit=False
                )
            self.assertEqual(rejected["status"], "native_queue_full")
            self.assertTrue(
                {"camera_info", "head_pose", "odometry", "imu", "camera_geometry"}
                <= rejected.keys()
            )
            self.assertTrue(
                {"native_frame", "timestamp_ms", "yuyv_file"}.isdisjoint(rejected)
            )
            self.assertEqual((path / rejected["lowstate_cdr_file"]).read_bytes(), imu)
            self.assertEqual(spool.published, 0)
            self.assertEqual(spool.manifest_path.read_bytes(), b"")
            with spool.manifest_path.open("a") as manifest:
                spool.model(
                    event, Image(event, b"\x01\x02\x03\x04\x05\x06"), aligned, manifest
                )
            row = spool.manifest_path.read_text().split()
            self.assertEqual(len(row), 26)
            self.assertEqual(row[20], "yuyv/00000000.yuyv")
            self.assertEqual(row[-1], "100")
            self.assertEqual(event["lowstate_cdr_file"], "lowstate/00000007.cdr")

    def test_acknowledgements_match_complete_native_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            spool = Spool(path, Inputs("head_point"), 1)
            spool.inflight_timestamps.extend([100_000, 100_050])
            estimate = path / "estimates.jsonl"
            estimate.write_text(
                json.dumps({"timestamp_ms": 100_000}) + '\n{"timestamp_ms":'
            )
            spool.acknowledge()
            self.assertEqual(spool.completed, 1)
            with estimate.open("a") as stream:
                stream.write("100999}\n")
            with self.assertRaisesRegex(ValueError, "does not match"):
                spool.acknowledge()
