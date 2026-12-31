import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts import verify_mark2_capture as capture

NV12 = bytes((1, 2, 3, 4, 81, 161))
YUYV = bytes((1, 81, 2, 161, 3, 81, 4, 161))


def receive(frame, time_ns, raw_id):
    return {
        "type": "receive",
        "frame": frame,
        "time_ns": time_ns,
        "raw_id": raw_id,
        "x5_ns": raw_id + 100 if frame < 3 else raw_id + 2**32 + 100,
        "channel": 0,
        "wire_channel": 0,
        "wire_width": 2,
        "wire_height": 4,
        "connection": 1,
    }


def fixture_events():
    return [
        {
            "type": "session",
            "time_ns": 1_000_000,
            "realtime_ns": 3_000_000_000,
            "bracket_ns": 22,
            "schema": 1,
            "clock": "CLOCK_MONOTONIC",
            "queue_events": 512,
            "queue_images": 4,
        },
        {
            "type": "x5_connection",
            "frame": 0,
            "time_ns": 1_020_000,
            "connection": 1,
            "state": "connect",
        },
        {
            "type": "x5_calibration",
            "frame": 0,
            "time_ns": 1_030_000,
            "connection": 1,
            "size": 858,
            "payload_hex": "01" * 858,
        },
        {
            "type": "low_state",
            "frame": 0,
            "time_ns": 1_040_000,
            "source_ns": None,
            "bhuman_ms": 100,
            "q_rad": [0.0] * 22,
            "dq_rad_s": [0.0] * 22,
            "tau_nm": [0.0] * 22,
            "gyro": [0.0, 0.0, 0.0],
            "acc": [0.0, 0.0, 9.8],
            "rpy": [0.0, 0.0, 0.0],
        },
        receive(1, 1_100_000, 2**32 - 2),
        # The queues can interleave. File order is different from event time order.
        {"type": "cognition", "frame": 2, "time_ns": 1_260_000, "frame_time_ms": 101},
        receive(2, 1_200_000, 2**32 - 1),
        {"type": "replaced", "frame": 1, "time_ns": 1_200_001, "replacement": 2},
        {
            "type": "image",
            "frame": 2,
            "time_ns": 1_210_000,
            "bhuman_ms": 101,
            "channel": 0,
            "width": 2,
            "height": 2,
            "nv12_offset": 0,
            "nv12_size": len(NV12),
            "yuyv_offset": len(NV12),
            "yuyv_size": len(YUYV),
            "intrinsics_source": "x5",
            "fx": 1.0,
            "fy": 1.0,
            "cx": 1.0,
            "cy": 1.0,
            "exposure_us": None,
            "gain": None,
        },
        {
            "type": "color",
            "frame": 2,
            "time_ns": 1_240_000,
            "frame_time_ms": 101,
            "camera_matrix_valid": True,
            "detector_ran": True,
            "ball_status": 0,
            "detector_start_ns": 1_220_000,
            "detector_end_ns": 1_230_000,
            "ball_candidates": 0,
            "camera_matrix": {
                "translation_mm": [0, 0, 250],
                "rotation_row_major": [1, 0, 0, 0, 1, 0, 0, 0, 1],
            },
            "camera_info": {
                "width": 2,
                "height": 2,
                "fx": 1.0,
                "fy": 1.0,
                "cx": 1.0,
                "cy": 1.0,
            },
            "joint_time_ms": 100,
            "head_angles_rad": [0.0, 0.0],
        },
        {
            "type": "cognition_output",
            "frame": 2,
            "time_ns": 1_270_000,
            "frame_time_ms": 101,
            "filtered_observation_times_ms": [97],
            "ball_last_seen_ms": 97,
            "motion_request": 0,
        },
        {
            "type": "motion_first",
            "frame": 2,
            "time_ns": 1_280_000,
            "frame_time_ms": 101,
            "ball_last_seen_ms": 97,
            "motion_request": 0,
        },
        {
            "type": "lowcmd_submit",
            "frame": 2,
            "time_ns": 1_290_000,
            "returned_ns": 1_300_000,
            "ok": True,
            "emergency_mode": False,
        },
        receive(3, 1_310_000, 1),
        {
            "type": "clock_anchor",
            "frame": 0,
            "time_ns": 1_000_000_000,
            "realtime_ns": 3_999_000_055,
            "bracket_ns": 33,
        },
        {
            "type": "end",
            "time_ns": 1_000_001_000,
            "dropped_events": 0,
            "dropped_images": 0,
            "write_errors": 0,
            "image_bytes": len(NV12 + YUYV),
        },
    ]


class Mark2CaptureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.events = fixture_events()

    def write_fixture(self, images=NV12 + YUYV, closed=True):
        (self.directory / "events.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.events), encoding="utf-8"
        )
        (self.directory / "images.bin").write_bytes(images)
        if closed:
            (self.directory / "closed").touch()

    def test_counts_distinguish_camera_replacement_detector_miss_and_motion(self):
        self.write_fixture()
        report, frames = capture.inspect_capture(self.directory)
        self.assertEqual(report["frame_accounting"]["replaced_before_image"], 1)
        self.assertEqual(
            report["frame_accounting"]["receive_without_image_or_replacement"], 1
        )
        self.assertEqual(report["transport"]["raw_id_forward_gaps"], 1)
        self.assertEqual(report["transport"]["connection_events"], {"connect": 1})
        self.assertEqual(report["graph"]["counts"]["detector_no_percept"], 1)
        self.assertEqual(
            report["graph"]["receive_to_stage_ms"]["motion_first"]["p95"], 0.08
        )
        self.assertEqual(
            report["clock"]["adjacent_realtime_offset_change_ms"]["p95"], 0.000055
        )
        self.assertTrue(frames[2]["lowcmd_submit"]["ok"])
        self.assertTrue(report["archive_closed"])
        self.assertEqual(capture.acceptance_issues(report), [])

    def test_rejects_corrupt_yuyv_even_when_sizes_match(self):
        self.write_fixture(NV12 + YUYV[:-1] + b"\x00")
        with self.assertRaisesRegex(ValueError, "YUYV bytes do not match NV12"):
            capture.inspect_capture(self.directory)

    def test_missing_footer_and_trailing_bytes_are_rejected(self):
        self.write_fixture(NV12 + YUYV + b"\x00")
        with self.assertRaisesRegex(ValueError, "image file length does not match"):
            capture.inspect_capture(self.directory)
        self.events.pop()
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "missing end record"):
            capture.inspect_capture(self.directory)

    def test_structurally_readable_footer_does_not_prove_successful_close(self):
        self.write_fixture(closed=False)
        report, _ = capture.inspect_capture(self.directory)
        self.assertEqual(
            capture.acceptance_issues(report), ["archive_close_not_confirmed"]
        )

    def test_rejects_calibration_size_and_lowstate_shape_mismatch(self):
        calibration = next(
            row for row in self.events if row["type"] == "x5_calibration"
        )
        good_data = calibration["payload_hex"]
        calibration["payload_hex"] = good_data[:-2]
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "calibration bytes do not match"):
            capture.inspect_capture(self.directory)
        calibration["payload_hex"] = good_data
        low_state = next(row for row in self.events if row["type"] == "low_state")
        low_state["q_rad"].pop()
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "invalid q_rad vector"):
            capture.inspect_capture(self.directory)

    def test_missing_parent_requires_collector_loss_and_fails_clean_acceptance(self):
        self.events = [row for row in self.events if row["type"] != "cognition"]
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "graph joins are incomplete"):
            capture.inspect_capture(self.directory)
        self.events[-1]["dropped_events"] = 1
        self.write_fixture()
        report, _ = capture.inspect_capture(self.directory)
        self.assertEqual(report["graph"]["counts"]["incomplete_stage_joins"], 1)
        self.assertIn("dropped_events", capture.acceptance_issues(report))

    def test_unavailable_filtered_observations_are_not_a_detector_miss(self):
        event = next(row for row in self.events if row["type"] == "cognition_output")
        event["filtered_observation_times_ms"] = None
        self.write_fixture()
        report, _ = capture.inspect_capture(self.directory)
        counts = report["graph"]["counts"]
        self.assertEqual(counts["cognition_filter_observations_unavailable"], 1)
        self.assertEqual(counts["detector_no_percept"], 1)

    def test_effective_color_intrinsics_can_differ_from_provider(self):
        color = next(row for row in self.events if row["type"] == "color")
        color["camera_info"]["fy"] = 2.0
        self.write_fixture()
        report, frames = capture.inspect_capture(self.directory)
        self.assertEqual(
            report["graph"]["counts"]["color_intrinsics_differ_from_image_provider"], 1
        )
        self.assertEqual(frames[2]["color"]["camera_info"]["fy"], 2.0)

    def test_cli_exports_keyed_join_and_sha256(self):
        self.write_fixture()
        output = self.directory / "frames.jsonl"
        result = subprocess.run(
            [
                sys.executable,
                capture.__file__,
                str(self.directory),
                "--require-clean",
                "--sha256",
                "--frames-jsonl",
                str(output),
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        self.assertEqual(len(json.loads(result.stdout)["sha256"]["images.bin"]), 64)
        frames = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual([frame["frame"] for frame in frames], [1, 2, 3])
        self.assertEqual(frames[1]["receive"]["raw_id"], 2**32 - 1)


if __name__ == "__main__":
    unittest.main()
