#!/usr/bin/env python3
"""Exercise the actual MujocoReplay CLI with generated gray YUYV frames."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest


def row(stamp, pairs=272, height=448, image="frame.yuyv", modeling=False):
    fields = [stamp, pairs, height, 300, 300, pairs, height / 2,
              .6, 0, .8, 0, 1, 0, -.8, 0, .6, 80, 0, 550, 100, image]
    if modeling:
        fields += [0, 0, 0, 0]
    return "\t".join(map(str, fields))


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory(prefix="replay-", dir=args.tmpdir)
        cls.addClassCleanup(scratch.cleanup)
        cls.root = Path(scratch.name).resolve()
        config = cls.root / "Config"
        shutil.copytree(args.config, config, ignore=shutil.ignore_patterns("CoreMLCache", "TensorRTCache"))
        (config / "NeuralNets/CoreMLCache").mkdir()
        cls.scenario = config / "Scenarios/MujocoReplay"

    def fixture(self, name, lines, *, modeling=False, seed="1729"):
        self.work = self.root / name
        self.work.mkdir()
        self.manifest = self.work / "manifest.tsv"
        self.manifest.write_text("\n".join(lines))  # No final newline until the live producer commits it.
        self.image = self.work / "frame.yuyv"
        self.image.write_bytes(bytes([100, 128, 100, 128]) * (272 * 448))
        self.output = self.work / "percepts.jsonl"
        self.summary = self.work / "percepts.jsonl.summary.json"
        self.candidates = self.work / "candidates.jsonl"
        self.estimates = self.work / "estimates.jsonl"
        self.threads = self.scenario / ("modeling.cfg" if modeling else "threads.cfg")
        self.command = [args.binary, "--threads", self.threads, "--manifest", self.manifest, "--output", self.output]
        if modeling:
            self.command += ["--modeling-output", self.estimates]
        env = {k: v for k, v in os.environ.items() if not k.startswith("BHUMAN_REPLAY_")}
        env.update(HOME=str(self.root), TMPDIR=str(self.root), BH_ONNX_THREADS="2",
                   BHUMAN_REPLAY_CANDIDATES=str(self.candidates), BHUMAN_REPLAY_SEED=seed)
        self.options = dict(cwd=self.work, env=env, text=True, stderr=subprocess.STDOUT)

    def reject(self, reason):
        original = {p: p.read_bytes() for p in (self.manifest, self.image, self.threads)}
        result = subprocess.run(self.command, stdout=subprocess.PIPE, timeout=30, **self.options)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn(reason, result.stdout)
        for path, data in original.items():
            self.assertTrue(path.read_bytes() == data, f"input overwritten: {path}")

    def test_manifest(self):
        for name, lines, error in [
            ("tall", [row(1200, height=545)], "544x448"),
            ("switch", [row(1200), row(1250, 320, 480, "wide.yuyv")], "resolution changed"),
            ("zero", [row(0)], "strictly increasing"),
            ("negative", [row(-1)], "unsigned decimal timestamp"),
            ("overflow", [row(4294967296)], "unsigned decimal timestamp"),
            ("repeat", [row(1200), row(1200)], "strictly increasing"),
            ("backwards", [row(1200), row(1199)], "strictly increasing"),
            ("joined-dimensions", [row(1200).replace("272\t448", "272+448")], "separator"),
            ("joined-focals", [row(1200).replace("300\t300", "300+300")], "separator"),
            ("reflection", [row(1200).replace("\t0\t1\t0\t", "\t0\t-1\t0\t")], "camera rotation"),
            ("scaled", [row(1200).replace("0.6", "0.5")], "camera rotation"),
            ("extra", [row(1200, modeling=True) + "\t1000000\t1"], "trailing manifest"),
            ("missing-odometry", [row(1200)], "odometry"),
        ]:
            with self.subTest(name=name):
                self.fixture(name, lines, modeling=name == "missing-odometry")
                if name == "tall":
                    self.image.write_bytes(bytes(272 * 545 * 4))
                if name == "switch":
                    (self.work / "wide.yuyv").write_bytes(bytes(320 * 480 * 4))
                self.reject(error)

    def test_modeling_requires_an_initial_ec_image(self):
        self.fixture("early-modeling", [row(10, modeling=True)], modeling=True)
        self.reject("ECImageProvider")

    def test_image_length(self):
        for delta in (-1, 1):
            with self.subTest(delta=delta):
                self.fixture(f"length{delta}", [row(1200)])
                self.image.write_bytes(bytes(272 * 448 * 4 + delta))
                self.reject("mis-sized YUYV")

    def test_seed(self):
        for i, seed in enumerate(["-1", "0x12", "4294967296", "123x", ""]):
            with self.subTest(seed=seed):
                modeling = bool(i % 2)
                self.fixture(f"seed{i}", [row(1200, modeling=modeling)], modeling=modeling, seed=seed)
                self.reject("BHUMAN_REPLAY_SEED")

    def test_live_cannot_model(self):
        self.fixture("live-modeling", [row(1200, modeling=True)], modeling=True)
        self.command.append("--live")
        self.reject("modeling requires offline input")

    def test_aliases(self):
        for name in ("manifest", "threads", "image", "summary", "candidate", "two-outputs"):
            with self.subTest(name=name):
                self.fixture(name, [row(1200, modeling=True)], modeling=True)
                if name == "manifest":
                    self.command[self.command.index("--output") + 1] = self.manifest
                elif name == "threads":
                    self.output.symlink_to(self.threads)
                elif name == "two-outputs":
                    self.output.write_text("existing")
                    os.link(self.output, self.estimates)
                else:
                    os.link(self.image, {"image": self.output, "summary": self.summary,
                                         "candidate": self.candidates}[name])
                self.reject("alias")
                if name == "two-outputs":
                    self.assertEqual(self.output.read_text(), "existing")

    def check_rows(self, stamps, summary_frame):
        percepts = rows(self.output)
        self.assertEqual([p["frame"] for p in percepts], list(range(len(stamps))))
        self.assertEqual([p["timestamp"] for p in percepts], stamps)
        self.assertEqual([p["timestamp_ms"] for p in rows(self.candidates)], stamps)
        summary = json.loads(self.summary.read_text())
        self.assertEqual((summary["lastFrame"], summary["timestamp"], summary["framesProvided"]),
                         (summary_frame, stamps[summary_frame], summary_frame + 1))

    def test_offline_final_row_and_feedback(self):
        stamps = [1200, 1250]
        self.fixture("offline", [row(t, modeling=True) for t in stamps], modeling=True)
        result = subprocess.run(self.command, stdout=subprocess.PIPE, timeout=90, **self.options)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(result.stdout.count("RNG seed 1729"), 1)
        self.check_rows(stamps, 1)
        self.assertEqual([p["timestamp"] for p in rows(self.estimates)], stamps)

    def test_wide_camera(self):
        self.fixture("wide", [row(1200, 320, 480)])
        self.image.write_bytes(bytes([100, 128, 100, 128]) * (320 * 480))
        result = subprocess.run(self.command, stdout=subprocess.PIPE, timeout=90, **self.options)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.check_rows([1200], 0)
        frame, = rows(self.output)
        self.assertEqual((frame["width"], frame["height"]), (640, 480))

    def test_live_partial_row(self):
        for complete in (False, True):
            with self.subTest(complete=complete):
                self.fixture(f"live{complete}", [row(1200), row(1250)])
                log = self.work / "live.log"
                with log.open("w") as stream, subprocess.Popen(
                        self.command + ["--live"], stdout=stream, **self.options) as process:
                    try:
                        deadline = time.monotonic() + 90
                        while not (self.output.exists() and b"\n" in self.output.read_bytes()):
                            if process.poll() is not None or time.monotonic() > deadline:
                                self.fail(log.read_text())
                            time.sleep(.02)
                        if complete:
                            with self.manifest.open("a") as producer:
                                producer.write("\n")
                        process.terminate()  # Drain complete frames already submitted before SIGTERM.
                        process.wait(timeout=15)
                    finally:
                        if process.poll() is None:
                            process.kill()
                self.assertEqual(process.returncode, 0 if complete else 1, log.read_text())
                if not complete:
                    self.assertIn("incomplete final live manifest row", log.read_text())
                self.check_rows([1200, 1250] if complete else [1200], 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="MujocoReplay executable")
    parser.add_argument("--config", type=Path, required=True, help="B-Human Config directory")
    parser.add_argument("--tmpdir", type=Path, default=Path(tempfile.gettempdir()), help="External scratch parent")
    args = parser.parse_args()
    args.binary = args.binary.resolve(strict=True)
    if any(args.tmpdir.resolve().is_relative_to(p) for p in (Path(__file__).resolve().parents[2], args.config.resolve())):
        parser.error("use a scratch parent outside the checkout and source Config")
    unittest.main(argv=[__file__], verbosity=2)
