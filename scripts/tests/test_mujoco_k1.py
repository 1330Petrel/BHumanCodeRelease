"""Exercise the Linux MujocoK1 binary with synthetic, offline sensor frames."""

import math
from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[2]
CONTROLLER = ROOT / "Build/Linux/MujocoK1/Develop/MujocoK1"
# Include a newline byte to catch reads that treat image data as lines.
IMAGE = bytes((10, 128, 16, 128)) + bytes((16, 128, 16, 128)) * (544 * 448 // 2 - 1)


def step(index, *, camera=False, ball_status=-1, penalty=0, source_ms=None):
    fields = [
        "STEP", index, index * 10 if source_ms is None else source_ms, 3, 31, 600, penalty,
        *((544, 448) if camera else (0, 0)), 420, 420, 272, 224,
        40, 0, 860, 1, 0, 0, 0, 1, 0, 0, 0, 1,
        0, 0, ball_status, 60, 60,
        0, 0, 9.81, 0, 0, 0, 0, 0, 0,
        *([0] * (3 * 22)),
    ]
    header = (" ".join(map(str, fields)) + "\n").encode("ascii")
    return header + (IMAGE if camera else b"")


@unittest.skipUnless(CONTROLLER.is_file(), "build MujocoK1 Develop on Linux first")
class MujocoK1Test(unittest.TestCase):
    def run_controller(self, data, *options, error=None):
        # Never fall back to the host network if user namespaces are disabled.
        result = subprocess.run(
            [
                "unshare", "-Urn", "sh", "-ec", 'ip link set lo up; exec "$@"', "sh",
                CONTROLLER, "--root", ROOT, "--vision", "rgb", "--seed", "123", *options,
            ],
            cwd=ROOT.parent,
            input=data,
            capture_output=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0 if error is None else 1, result.stderr)
        if error is not None:
            self.assertIn(error, result.stderr)
        return result.stdout.splitlines()

    def test_rgb_20_hz_with_empty_opponents(self):
        stream = b"".join(step(i, camera=i % 5 == 0) for i in range(11))
        lines = self.run_controller(
            stream,
            "--camera-hz", "20", "--ball-profile", "touchline", "--location", "MField", "--side", "blue",
            "--team", "31", "--opponent-team", "32", "--players", "5", "--player", "2",
            "--active-players", "1,2,3,4,5", "--opponent-active-players", "",
        )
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
        lines = self.run_controller(
            b"".join(step(i, camera=i in (0, 4, 7)) for i in range(8)),
            "--side", "red", "--team", "32", "--opponent-team", "31",
            "--player", "3", "--active-players", "1,3", "--opponent-active-players", "2,5",
        )
        self.assertEqual(lines[0], b"READY")
        self.assertEqual([int(row.split()[10]) for row in lines[1:]], [0, 0, 0, 0, 40, 40, 40, 70])

    def test_bad_options_fail_before_ready(self):
        for option, value, error in (
            ("--ball-profile", "unknown", b"--ball-profile"),
            ("--camera-hz", "0", b"--camera-hz"),
            ("--camera-hz", "101", b"--camera-hz"),
            ("--camera-hz", "20.5", b"invalid unsigned"),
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
