"""Check effective K1 camera and ball settings and relative odometry on the wire."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from transport import CAMERA, HEIGHT, ROOT, SENSORS, WIDTH, check_joints


# A newline inside the YUYV payload must not terminate the frame.
IMAGE = bytes((10, 128, 16, 128)) * (WIDTH * HEIGHT // 2)


def step(index, *, image=False, seen=False, roll=0., pitch=0., yaw=0.):
    gravity = (-math.sin(pitch), math.cos(pitch) * math.sin(roll), math.cos(pitch) * math.cos(roll))
    sensors = (*SENSORS[:2], *(9.81 * g for g in gravity), 0, 0, 0, roll, pitch, yaw, *SENSORS[11:])
    camera = CAMERA if image else (0,) * len(CAMERA)
    ball = (2, 0, 1) if seen else (0, 0, -1)
    fields = ("STEP", index, index * 10, 3, 31, 600, 0, *camera, *ball, *sensors)
    return (" ".join(map(str, fields)) + "\n").encode("ascii") + (IMAGE if image else b"")


class Profiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory(prefix="profiles-", dir=args.tmpdir)
        cls.addClassCleanup(scratch.cleanup)
        cls.root = Path(scratch.name).resolve()
        config = cls.root / "Config"
        shutil.copytree(args.config, config, ignore=shutil.ignore_patterns("CoreMLCache", "TensorRTCache"))
        (config / "NeuralNets/CoreMLCache").mkdir()
        cls.env = {k: v for k, v in os.environ.items() if not k.startswith(("BH_K1_", "BHUMAN_REPLAY_"))}
        platform, key = ("macOS", "DYLD_LIBRARY_PATH") if sys.platform == "darwin" else ("Linux", "LD_LIBRARY_PATH")
        lib = ROOT / "Util/onnxruntime/lib" / platform
        cls.env[key] = os.pathsep.join(filter(None, (str(lib), cls.env.get(key))))
        cls.env.update(HOME=str(cls.root), TMPDIR=str(cls.root), BH_K1_TIMING="1", BH_ONNX_THREADS="1")

    def invoke(self, data, *options):
        return subprocess.run([args.binary, "--root", self.root, "--seed", "1729", "--diagnostics", "on", *options],
                              cwd=self.root, env=self.env, input=data, capture_output=True, timeout=90)

    def trace(self, packets, exposures, *options):
        result = self.invoke(b"".join(packets), *options)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        lines = result.stdout.decode("ascii").splitlines()
        self.assertEqual(lines[0], "READY")
        self.assertEqual(len(lines), len(packets) + 1)
        last = -1
        for i, line in enumerate(lines[1:]):
            if i in exposures:
                last = i * 10
            check_joints(line, i, last)
        timing = b"MujocoK1 timing "
        events = [json.loads(line[len(timing):]) for line in result.stderr.splitlines() if line.startswith(timing)]
        self.assertEqual(sum(r["stage"] == "header" for r in events), 1)
        self.assertEqual([r["step"] for r in events if r["stage"] == "cognition"], list(exposures))
        self.assertTrue(all(r["stage"] in ("header", "cognition", "first_motion") for r in events))
        prefix = b"MujocoK1 diagnostic "
        records = [json.loads(line[len(prefix):]) for line in result.stderr.splitlines() if line.startswith(prefix)]
        stages = {}
        for stage in ("motion", "color", "cognition"):
            stages[stage] = [r for r in records if r["stage"] == stage]
            expected = range(len(packets)) if stage == "motion" else exposures
            self.assertEqual([r["step"] for r in stages[stage]], list(expected))
        return stages

    def test_effective_profiles(self):
        for vision, field, competition, hz, radius, mass, options in [
            ("geometry", "LField", 2, 30, 95, .30, []),
            ("geometry", "LField", 2, 30, 110, .41, ["--ball-profile", "touchline"]),
            ("external", "SField", 0, 30, 110, .41, ["--ball-profile", "touchline"]),
            ("rgb", "MField", 1, 20, 110, .41, ["--ball-profile", "touchline", "--camera-hz", "20"]),
        ]:
            with self.subTest(vision=vision, radius=radius):
                exposures = (0, 5, 10) if hz == 20 else (0, 4, 7)
                packets = [step(i, image=i in exposures and vision != "geometry",
                                seen=i in exposures and vision != "rgb") for i in range(exposures[-1] + 1)]
                stages = self.trace(packets, exposures, "--vision", vision, "--location", field, *options)
                for records in stages.values():
                    for r in records:
                        self.assertEqual(r["radius_mm"], radius)
                for r in stages["motion"]:
                    self.assertAlmostEqual(r["mass_kg"], mass, places=6)
                for r in stages["color"]:
                    self.assertEqual(r["camera_hz"], hz)
                    if vision != "rgb":
                        self.assertEqual(r["percept_radius_mm"], radius)
                for r in stages["cognition"]:
                    self.assertEqual(r["competition"], competition)

    def test_heading_without_camera(self):
        # A real turn crosses the yaw wrap. The final roll/yaw pair describes
        # the same vertical orientation, with no further physical turn.
        poses = [(0, 0, -178), (0, 0, -179), (0, 0, 179), (0, 90, 179), (-90, 90, 89)]
        packets = [step(i, roll=math.radians(r), pitch=math.radians(p), yaw=math.radians(y))
                   for i, (r, p, y) in enumerate(poses)]
        motion = self.trace(packets, ())["motion"]
        for r, degrees in zip(motion, [0, -1, -3, -3, -3]):
            self.assertAlmostEqual(r["odometry"], math.radians(degrees), delta=1e-5)

    def test_reject_before_ready(self):
        for flag, value in [("--ball-profile", "unknown"), ("--camera-hz", "0"), ("--camera-hz", "101"),
                            ("--camera-hz", "20.5"), ("--active-players", ""), ("--active-players", "1,1"),
                            ("--opponent-active-players", "2,2"), ("--location", "mfield"),
                            ("--location", "../Locations/MField")]:
            with self.subTest(flag=flag, value=value):
                result = self.invoke(b"", flag, value)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(result.stdout, b"")
                self.assertIn(b"MujocoK1:", result.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="B-Human Config directory")
    parser.add_argument("--tmpdir", type=Path, default=Path(tempfile.gettempdir()), help="External scratch parent")
    args = parser.parse_args()
    args.binary = args.binary.resolve(strict=True)
    if any(args.tmpdir.resolve().is_relative_to(p) for p in (ROOT, args.config.resolve())):
        parser.error("use a scratch parent outside the checkout and source Config")
    unittest.main(argv=[__file__], verbosity=2)
