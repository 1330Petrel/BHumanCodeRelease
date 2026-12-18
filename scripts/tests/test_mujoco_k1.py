"""Exercise the Linux MujocoK1 binary with synthetic, offline sensor frames."""

import math
import os
from pathlib import Path
import select
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[2]
CONTROLLER = ROOT / "Build/Linux/MujocoK1/Develop/MujocoK1"
# Include a newline byte to catch reads that treat image data as lines.
IMAGE = bytes((10, 128, 16, 128)) + bytes((16, 128, 16, 128)) * (544 * 448 // 2 - 1)

# Never fall back to the host network if user namespaces are disabled.
COMMAND = [
    "unshare", "-Urn", "sh", "-ec", 'ip link set lo up; exec "$@"', "sh",
    CONTROLLER, "--root", ROOT, "--seed", "123",
]


def step(index, *, camera=False, ball_status=-1, penalty=0, source_ms=None,
         roll=0, pitch=0, yaw=0, gyro=(0, 0, 0)):
    fields = [
        "STEP", index, index * 10 if source_ms is None else source_ms, 3, 31, 600, penalty,
        *((544, 448) if camera else (0, 0)), 420, 420, 272, 224,
        40, 0, 860, 1, 0, 0, 0, 1, 0, 0, 0, 1,
        2 if ball_status == 1 else 0, 0, ball_status, 60, 60,
        -9.81 * math.sin(pitch), 9.81 * math.cos(pitch) * math.sin(roll), 9.81 * math.cos(pitch) * math.cos(roll),
        *gyro, roll, pitch, yaw,
        *([0] * (3 * 22)),
    ]
    header = (" ".join(map(str, fields)) + "\n").encode("ascii")
    return header + (IMAGE if camera else b"")


@unittest.skipUnless(CONTROLLER.is_file(), "build MujocoK1 Develop on Linux first")
class MujocoK1Test(unittest.TestCase):
    def run_controller(self, data, *options, error=None, diagnostics=None):
        if diagnostics is not None:
            options += ("--diagnostics", "on")
        result = subprocess.run(
            [*COMMAND, *options],
            cwd=ROOT.parent,
            input=data,
            capture_output=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0 if error is None else 1, result.stderr)
        if error is not None:
            self.assertIn(error, result.stderr)
        for line in result.stderr.splitlines():
            if line.startswith(b"K1 "):
                self.assertIsNotNone(diagnostics, "diagnostics must be opt-in")
                _, thread, *fields = line.decode("ascii").split()
                values = dict(field.split("=") for field in fields)
                key = thread, int(values.pop("step"))
                self.assertNotIn(key, diagnostics)
                diagnostics[key] = {name: float(value) for name, value in values.items()}
        return result.stdout.splitlines()

    def check_config(self, diagnostics, hz, radius, mass, competition):
        for thread in ("Motion", "Color", "Cognition"):
            self.assertEqual(diagnostics[thread, 0]["radius"], radius)
            self.assertAlmostEqual(diagnostics[thread, 0]["mass"], mass)
        self.assertEqual(diagnostics["Color", 0]["hz"], hz)
        self.assertEqual(diagnostics["Cognition", 0]["competition"], competition)

    def test_rgb_20_hz_with_empty_opponents(self):
        diagnostics = {}
        stream = b"".join(step(i, camera=i % 5 == 0) for i in range(11))
        lines = self.run_controller(
            stream,
            "--camera-hz", "20", "--ball-profile", "touchline", "--location", "MField", "--side", "blue",
            "--team", "31", "--opponent-team", "32", "--players", "5", "--player", "2",
            "--active-players", "1,2,3,4,5", "--opponent-active-players", "",
            diagnostics=diagnostics,
        )
        self.check_config(diagnostics, hz=20, radius=110, mass=0.41, competition=1)
        self.assertEqual(lines[0], b"READY")
        self.assertEqual(len(lines), 12)
        for i, line in enumerate(lines[1:]):
            row = line.split()
            self.assertEqual(len(row), 121)
            self.assertEqual(row[0], b"JOINTS")
            self.assertEqual((int(row[1]), int(row[2])), (i, 10 * i))
            self.assertEqual(int(row[10]), (i // 5) * 50)
            self.assertTrue(all(math.isfinite(float(n)) for n in row[1:]))
            self.assertTrue(all(0 <= float(n) <= 1 for n in row[33:55]))
            self.assertTrue(all(float(n) >= 0 for n in row[55:99]))
            self.assertTrue(all(float(n) > 0 for n in row[99:]))

    def test_default_rate_with_sparse_red_roster(self):
        diagnostics = {}
        lines = self.run_controller(
            b"".join(step(i, camera=i in (0, 4, 7)) for i in range(8)),
            "--side", "red", "--team", "32", "--opponent-team", "31",
            "--player", "3", "--active-players", "1,3", "--opponent-active-players", "2,5",
            diagnostics=diagnostics,
        )
        self.check_config(diagnostics, hz=30, radius=95, mass=0.3, competition=2)
        self.assertEqual(lines[0], b"READY")
        self.assertEqual([int(row.split()[10]) for row in lines[1:]], [0, 0, 0, 0, 40, 40, 40, 70])

    def test_injected_ball_uses_the_loaded_specification(self):
        for vision in ("geometry", "external"):
            for profile, radius, mass in (("default", 95, 0.3), ("touchline", 110, 0.41)):
                with self.subTest(vision=vision, profile=profile):
                    diagnostics = {}
                    lines = self.run_controller(
                        step(0, camera=vision == "external", ball_status=1) + step(1, ball_status=0),
                        "--vision", vision, "--location", "SField", "--ball-profile", profile,
                        diagnostics=diagnostics,
                    )
                    self.check_config(diagnostics, hz=30, radius=radius, mass=mass, competition=0)
                    self.assertEqual(diagnostics["Color", 0]["perceptRadius"], radius)
                    self.assertEqual(diagnostics["Color", 1]["perceptRadius"], radius)
                    self.assertEqual(lines[2].split()[7], b"0")
                    self.assertEqual(list(map(float, lines[1].split()[7:10])), [1, 2, 0])

    def test_first_step_sets_heading_even_before_the_first_image(self):
        def trace(headings):
            diagnostics = {}
            self.run_controller(
                b"".join(step(i, yaw=math.radians(yaw), camera=i > 0) for i, yaw in enumerate(headings)),
                "--location", "MField", diagnostics=diagnostics,
            )
            return diagnostics

        angles = [0, -1, -3, -4]
        local = trace(angles)
        world = trace([-178, -179, 179, 178])
        for i, angle in enumerate(angles):
            motion = world["Motion", i]
            self.assertEqual(motion["time"], 100001 + i * 10)
            self.assertAlmostEqual(motion["yaw"], math.radians(angle), delta=1e-6)
            self.assertAlmostEqual(motion["odometry"], math.radians(angle), delta=1e-6)
            if i:
                for field in ("poseX", "poseY", "poseYaw"):
                    self.assertAlmostEqual(world["Cognition", i][field], local["Cognition", i][field], delta=1e-4)

    def test_ordinary_full_turn_keeps_the_native_preview_offset_zero(self):
        headings = [math.radians(degrees) for degrees in range(0, 361, 5)]
        diagnostics = {}
        self.run_controller(
            b"".join(step(i, roll=0.25, pitch=-0.3, yaw=yaw) for i, yaw in enumerate(headings)),
            diagnostics=diagnostics,
        )
        for i, yaw in enumerate(headings):
            motion = diagnostics["Motion", i]
            self.assertEqual(motion["offset"], 0)
            self.assertAlmostEqual(math.remainder(motion["odometry"] - yaw, math.tau), 0, delta=1e-5)

    def test_vertical_starts_and_crossings_keep_the_simulator_heading(self):
        for sign in (-1, 1):
            for initial_image in (False, True):
                with self.subTest(sign=sign, initial_image=initial_image):
                    pitches = [sign * math.radians(d) for d in (90, 89, 90, 91, 95, 90, 85, 0)]
                    diagnostics = {}
                    lines = self.run_controller(
                        b"".join(step(i, camera=initial_image or i > 0, roll=0.25, pitch=p, yaw=0.1 if i else 0)
                                 for i, p in enumerate(pitches)),
                        "--location", "MField", diagnostics=diagnostics,
                    )
                    self.assertEqual(len(lines), len(pitches) + 1)
                    for i, pitch in enumerate(pitches):
                        motion = diagnostics["Motion", i]
                        self.assertAlmostEqual(motion["roll"], 0.25)
                        self.assertAlmostEqual(motion["pitch"], pitch, delta=1e-5)
                        self.assertAlmostEqual(motion["odometry"], 0.1 if i else 0, delta=1e-5)
                        self.assertTrue(all(math.isfinite(float(n)) for n in lines[i + 1].split()[1:]))

    def test_coupled_roll_and_yaw_near_vertical_do_not_invent_a_turn(self):
        # At +90 degrees, adding the same angle to roll and yaw represents
        # the same orientation. Just off vertical the actual turn is tiny.
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                diagnostics = {}
                packets = []
                for i in range(21):
                    twist = .12 * i
                    packets.append(step(i, roll=sign * twist, pitch=sign * math.radians(89.9), yaw=twist))
                # A genuine world-Z rotation must still be observed while tipped.
                packets.append(step(21, roll=sign * 2.4, pitch=sign * math.radians(89.9), yaw=2.6))
                packets.extend(step(i, yaw=.2) for i in (22, 23))
                self.run_controller(b"".join(packets), diagnostics=diagnostics)
                for i in range(21):
                    sample = diagnostics["Motion", i]
                    self.assertAlmostEqual(sample["yaw"], .12 * i, delta=1e-5)
                    self.assertAlmostEqual(sample["odometry"], 0, delta=1e-5)
                # Frame 22 reports recovery at the end of its module pass.
                self.assertEqual(diagnostics["Motion", 22]["fall"], 1)  # upright
                for i in (21, 23):
                    self.assertAlmostEqual(diagnostics["Motion", i]["odometry"], .2, delta=1e-5)

    def test_tilted_motion_waits_for_upright_confirmation(self):
        # Ry(90), then world Rx(a), then world Ry(-b). Both increments have
        # zero vertical twist. The last pose is just inside 45 degrees but
        # the robot is still picked up and its projected yaw has changed.
        a, b = math.radians(15), math.radians(50)
        roll = math.atan2(math.cos(b) * math.sin(a), math.sin(b))
        pitch = math.asin(math.cos(b) * math.cos(a))
        yaw = math.atan2(math.sin(a), math.sin(b) * math.cos(a))
        diagnostics = {}
        self.run_controller(
            step(0, pitch=math.pi / 2)
            + step(1, pitch=math.pi / 2 - a, roll=math.pi / 2, yaw=math.pi / 2)
            + step(2, roll=roll, pitch=pitch, yaw=yaw)
            + step(3, roll=roll, pitch=pitch, yaw=yaw)
            + step(4, yaw=yaw) + step(5, yaw=yaw),
            diagnostics=diagnostics,
        )
        for i in range(4):
            self.assertEqual(diagnostics["Motion", i]["fall"], 0)  # pickedUp
            self.assertAlmostEqual(diagnostics["Motion", i]["odometry"], 0, delta=1e-5)
        self.assertEqual(diagnostics["Motion", 4]["fall"], 1)  # upright
        self.assertAlmostEqual(diagnostics["Motion", 5]["odometry"], yaw, delta=1e-5)

    def test_falling_and_fallen_defer_heading_until_recovery(self):
        # Pitch past vertical, turn while down, then return to standing.
        degrees = [0] * 60 + list(range(2, 102, 2)) + [100] * 55 + list(range(100, -1, -2)) + [0] * 20
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                diagnostics = {}
                packets = []
                for i, angle in enumerate(degrees):
                    pitch = sign * math.radians(angle)
                    rate = sign * math.radians(angle - degrees[max(0, i - 1)]) / 0.01
                    yaw = 0.1 * min(max((i - 125) / 40, 0), 1)
                    turn = 0.25 if 125 < i <= 165 else 0
                    packets.append(step(i, ball_status=0 if i % 5 == 0 else -1, pitch=pitch, yaw=yaw,
                                        gyro=(-turn * math.sin(pitch), rate, turn * math.cos(pitch))))
                self.run_controller(b"".join(packets), "--vision", "geometry", "--camera-hz", "20",
                                    "--location", "MField", diagnostics=diagnostics)
                motion = [diagnostics["Motion", i] for i in range(len(packets))]
                falling, fallen = 3, 4  # FallDownState::State
                self.assertTrue({falling, fallen} <= {m["fall"] for m in motion})
                self.assertTrue(any(m["fall"] == fallen and m["yaw"] - m["odometry"] > 0.05 for m in motion))
                for previous, current in zip(motion, motion[1:]):
                    suppressed = current["fall"] in (falling, fallen)
                    expected = previous["odometry"] if suppressed else current["yaw"]
                    self.assertAlmostEqual(current["odometry"], expected, delta=1e-5)
                self.assertAlmostEqual(motion[-1]["odometry"], 0.1, delta=1e-5)

    def test_upright_recovery_uses_the_physical_forward_axis(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                # Pitch through vertical and recover by rolling over, ending
                # upright and heading the opposite way. Do not retrace the fall.
                poses = [(0., sign * math.radians(i)) for i in range(91)]
                poses.extend((math.radians(i), sign * math.radians(90 + i / 2)) for i in range(1, 181))
                poses.extend([poses[-1]] * 20)
                diagnostics = {}
                self.run_controller(
                    b"".join(step(i, roll=r, pitch=p, camera=i % 5 == 0) for i, (r, p) in enumerate(poses)),
                    "--location", "MField", "--camera-hz", "20", diagnostics=diagnostics,
                )
                end = diagnostics["Motion", len(poses) - 1]
                self.assertAlmostEqual(abs(end["odometry"]), math.pi, delta=1e-5)
                self.assertAlmostEqual(abs(end["yaw"]), math.pi, delta=1e-5)
                # The same upright orientation expressed two different ways at startup.
                diagnostics = {}
                self.run_controller(step(0, roll=math.pi, pitch=sign * math.pi, yaw=.4)
                                    + step(1, yaw=.5 - math.pi), diagnostics=diagnostics)
                self.assertAlmostEqual(diagnostics["Motion", 0]["odometry"], 0., delta=1e-5)
                self.assertAlmostEqual(diagnostics["Motion", 1]["odometry"], .1, delta=1e-5)

    def test_versioned_handshake_is_opt_in(self):
        self.assertEqual(self.run_controller(b"", "--protocol", "touchline-v1"), [b"READY touchline-v1"])
        self.assertEqual(self.run_controller(b""), [b"READY"])
        self.assertEqual(self.run_controller(b"", "--protocol", "unsupported", error=b"--protocol"), [])

    def test_onnx_thread_override_changes_the_live_pool(self):
        def threads(budget):
            env = os.environ.copy()
            env.pop("BH_ONNX_THREADS", None)
            if budget is not None:
                env["BH_ONNX_THREADS"] = budget
            with subprocess.Popen(
                COMMAND, cwd=ROOT.parent, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            ) as process:
                try:
                    self.assertTrue(select.select([process.stdout], [], [], 90)[0], "READY timed out")
                    self.assertEqual(process.stdout.readline(), b"READY\n")
                    count = len(list(Path(f"/proc/{process.pid}/task").iterdir()))
                    process.communicate(timeout=10)
                    self.assertEqual(process.returncode, 0)
                    return count
                finally:
                    if process.poll() is None:
                        process.kill()

        # Only the extra ONNX workers should change. Do not assume a fixed graph thread count.
        baseline = threads("1")
        self.assertEqual(threads(None), baseline)
        self.assertEqual(threads("3"), baseline + 2)

    def test_repeated_rosters_replace_previous_values(self):
        self.assertEqual(self.run_controller(
            b"", "--active-players", "1", "--active-players", "2", error=b"contain --player",
        ), [])
        self.assertEqual(self.run_controller(
            step(0), "--active-players", "1,2", "--active-players", "1",
            "--opponent-active-players", "2", "--opponent-active-players", "2,3",
        )[0], b"READY")

    def test_bad_options_fail_before_ready(self):
        for option, value, error in (
            ("--ball-profile", "unknown", b"--ball-profile"),
            ("--camera-hz", "0", b"--camera-hz"),
            ("--camera-hz", "101", b"--camera-hz"),
            ("--camera-hz", "20.5", b"invalid unsigned"),
            ("--active-players", "", b"cannot be empty"),
            ("--active-players", "2,4", b"contain --player"),
            ("--active-players", "1,1", b"duplicate player"),
            ("--opponent-active-players", "2,", b"trailing comma"),
            ("--location", "..", b"unknown B-Human location"),
        ):
            with self.subTest(option=option, value=value):
                self.assertEqual(self.run_controller(b"", option, value, error=error), [])

    def test_bad_steps_fail_without_a_reply_for_the_bad_step(self):
        for sample, error in (
            (step(1, source_ms=20), b"10 ms"),
            (step(1, ball_status=1), b"observation contract"),
            (step(1, penalty=14), b"observation contract"),
            (step(1)[:-1], b"incomplete STEP header"),
            (step(1, camera=True)[:-1], b"incomplete STEP image"),
        ):
            with self.subTest(error=error):
                lines = self.run_controller(step(0) + sample, error=error)
                self.assertEqual(len(lines), 2)
                self.assertEqual(lines[0], b"READY")
                self.assertTrue(lines[1].startswith(b"JOINTS 0 0 "))


if __name__ == "__main__":
    unittest.main()
