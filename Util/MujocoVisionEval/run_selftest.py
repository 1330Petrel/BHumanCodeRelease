"""Self-test for Util/MujocoVisionEval scripts and repository formatting rules."""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def check_repo_hygiene() -> None:
    checked = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found: {path}"
        assert b"\r\n" not in raw, f"CRLF found: {path}"
        assert raw.endswith(b"\n"), f"Missing trailing newline: {path}"
        assert len(raw) < 500_000, f"File exceeds 500 KB limit: {path}"
        text = raw.decode("utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            assert "\t" not in line, f"Tab found in {path}:{lineno}"
            if path.suffix != ".md":
                assert line == line.rstrip(" "), f"Trailing whitespace in {path}:{lineno}"
        if path.suffix == ".py":
            py_compile.compile(str(path), doraise=True)
        elif path.suffix == ".json":
            json.loads(text)
        checked += 1
    print(f"[hygiene] verified {checked} files (UTF-8 no-BOM, LF, no tabs, syntax/JSON OK)")


def test_offline_timing_stress(tmp: Path) -> None:
    out = tmp / "timing"
    subprocess.run([sys.executable, str(ROOT / "offline_timing_stress.py"), "--output", str(out)], check=True)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    for name, row in report["scenarios"].items():
        assert row["wrong_stale_use"] == 0, (name, row)
    print(f"[timing_stress] verified {len(report['scenarios'])} scenario/protocol runs with wrong_stale_use=0")


def test_realtime_fixture(tmp: Path) -> None:
    fixture = tmp / "fixture"
    analysis = tmp / "fixture-analysis"
    subprocess.run([sys.executable, str(ROOT / "realtime/make_synthetic_fixture.py"), str(fixture)], check=True)
    subprocess.run([
        sys.executable, str(ROOT / "realtime/validate_fixture.py"),
        "--fixture", str(fixture), "--output", str(analysis),
    ], check=True)
    print("[realtime_fixture] verified 15/15 assertions")


def test_scoring_and_pr_curve(tmp: Path) -> None:
    run = tmp / "mini_run"
    (run / "capture").mkdir(parents=True)
    (run / "bhuman").mkdir()
    (run / "bhuman-neutral-chroma").mkdir()
    frame_meta = {
        "frame_id": 0, "reset_id": 0, "capture_time_ns": 0,
        "base_position_world_m": [0.0, 0.0, 0.98],
        "base_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "intrinsics": {"fx": 200.0, "fy": 200.0, "cx": 272.0, "cy": 224.0},
        "camera_pose": [
            [0.0, 0.0, 1.0, 0.1],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    }
    frame_neg = {**frame_meta, "frame_id": 1, "capture_time_ns": 34_000_000}
    (run / "capture/frames.jsonl").write_text(
        json.dumps(frame_meta) + "\n" + json.dumps(frame_neg) + "\n", encoding="utf-8"
    )
    labels = [
        {
            "frame_id": 0, "reset_id": 0, "capture_time_ns": 0, "case": "near",
            "source_capture": "mini", "source_frame_id": 0, "distance_m": 1.0,
            "bbox": [260, 210, 24, 24], "physical_ball_world_m": [1.0, 0.0, 0.1],
        },
        {
            "frame_id": 1, "reset_id": 0, "capture_time_ns": 34_000_000, "case": "no_ball",
            "source_capture": "mini", "source_frame_id": 1, "distance_m": 10.0,
            "bbox": None, "physical_ball_world_m": None,
        },
    ]
    (run / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in labels), encoding="utf-8")
    t2_rows = [
        {"frame_id": 0, "latency_ms": 10.0, "detections": [{"class_id": 0, "confidence": 0.45, "bbox": [260, 210, 24, 24]}]},
        {"frame_id": 1, "latency_ms": 10.0, "detections": []},
    ]
    (run / "t2-native.jsonl").write_text("".join(json.dumps(r) + "\n" for r in t2_rows), encoding="utf-8")
    (run / "t2-legacy-decode.jsonl").write_text(
        json.dumps({"frame_id": 0, "latency_ms": None, "detections": []}) + "\n"
        + json.dumps({"frame_id": 1, "latency_ms": None, "detections": []}) + "\n",
        encoding="utf-8",
    )
    bh_rows = [
        {
            "frame_id": 0, "reset_id": 0, "capture_time_ns": 0, "available": True,
            "latency_ms": 5.0, "candidates": [],
            "detections": [{"bbox": [260, 210, 284, 234], "center": [272.0, 222.0]}],
            "native_percept": {"positionOnField": [1000.0, 0.0]},
        },
        {
            "frame_id": 1, "reset_id": 0, "capture_time_ns": 34_000_000, "available": True,
            "latency_ms": 5.0, "candidates": [], "detections": [], "native_percept": None,
        },
    ]
    for sub in ("bhuman", "bhuman-neutral-chroma"):
        (run / sub / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bh_rows), encoding="utf-8")

    subprocess.run([sys.executable, str(ROOT / "score_vision_ablation.py"), str(run)], check=True)
    pr_out = run / "pr-curve.json"
    subprocess.run([
        sys.executable, str(ROOT / "pr_curve_ball.py"), str(run), "--output", str(pr_out),
    ], check=True)
    pr = json.loads(pr_out.read_text(encoding="utf-8"))
    assert pr["positive_frames"] == 1 and pr["negative_frames"] == 1, pr
    p040 = next(r for r in pr["curve"] if abs(r["threshold"] - 0.40) < 1e-6)
    p050 = next(r for r in pr["curve"] if abs(r["threshold"] - 0.50) < 1e-6)
    assert p040["tp"] == 1 and p050["tp"] == 0, (p040, p050)
    print("[scoring_pr] verified dynamic positive/negative counts and threshold sweep")


def main() -> None:
    check_repo_hygiene()
    with tempfile.TemporaryDirectory(prefix="mujoco-vision-eval-") as td:
        tmp = Path(td)
        test_offline_timing_stress(tmp)
        test_realtime_fixture(tmp)
        test_scoring_and_pr_curve(tmp)
    print("ALL SELF-TESTS PASSED")


if __name__ == "__main__":
    main()
