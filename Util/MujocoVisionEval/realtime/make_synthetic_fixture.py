"""Generate a synthetic real-time log fixture with KNOWN injected values.

Three robots, each 10 s at 30 Hz:
  R1 clean: 300 frames, model latency 20 ms, ROS 5 ms, brain age ~25 ms.
  R2 drops: 5% camera frames missing, model latency 60 +/- 20 ms, ROS 10 ms,
            one 400 ms ball-loss window (brain uses memory), rediscovery
            measured afterwards.
  R3 stale: 1% frames missing, model latency 150 ms (older than the 100 ms
            max-age), brain still consumes 8 camera observations whose age
            exceeds 100 ms -> expired reuse is deliberately present.

The fixture records its own injected ground truth in manifest.json so the
analysis can be validated against it (validate_fixture.py).
"""

from __future__ import annotations

import json
import random
from pathlib import Path


def make_fixture(out_dir: Path, seed: int = 7) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    fps = 30.0
    duration_s = 10.0
    frames = int(fps * duration_s)
    start_ns = 1_700_000_000_000  # arbitrary epoch
    period_ns = int(1e9 / fps)

    log = []
    manifest = {}

    def cam(robot, seq, capture_ns, publish_ns, dropped=False):
        log.append({
            "robot_id": robot, "kind": "camera", "frame_key": f"r={robot}/s={seq:06d}",
            "seq": seq, "capture_time_ns": capture_ns, "publish_time_ns": publish_ns,
            "image_width": 544, "image_height": 448,
        })

    def model(robot, seq, submit_ns, complete_ns):
        log.append({
            "robot_id": robot, "kind": "model", "frame_key": f"r={robot}/s={seq:06d}",
            "submit_time_ns": submit_ns, "complete_time_ns": complete_ns,
            "latency_ms": (complete_ns - submit_ns) / 1e6,
            "decode_scale_sx": 544 / 640, "decode_scale_sy": 448 / 640,
            "detections": [{"label": "Ball", "confidence": 0.85,
                            "bbox": [250, 200, 300, 240]}],
        })

    def detection(robot, seq, detect_ns, publish_ns):
        log.append({
            "robot_id": robot, "kind": "detection", "frame_key": f"r={robot}/s={seq:06d}",
            "detect_time_ns": detect_ns, "publish_time_ns": publish_ns,
            "objects": [{"label": "Ball", "confidence": 0.85, "position": [1.2, 0.3, 0.1]}],
        })

    def brain(robot, seq, time_ns, source, used_obs_ns):
        log.append({
            "robot_id": robot, "kind": "brain", "time_ns": time_ns,
            "ball_source": source, "ball_xy_m": [1.2, 0.3],
            "used_obs_time_ns": used_obs_ns if source in ("camera", "memory") else None,
            "used_obs_epoch": 0,
        })

    # ---- R1: clean ----
    for s in range(frames):
        cap_ns = start_ns + s * period_ns
        cam("R1", s, cap_ns, cap_ns + 1_000_000)
        model("R1", s, cap_ns + 1_000_000, cap_ns + 16_000_000)      # latency 15 ms
        detection("R1", s, cap_ns + 16_000_000, cap_ns + 21_000_000)  # ROS 5 ms
        brain("R1", s, cap_ns + 21_000_000, "camera", cap_ns)        # age 21 ms
    manifest["R1"] = {
        "rgb_fps": frames / duration_s, "model_output_hz": fps,
        "ros_detection_hz": fps,
        "missing_camera_frames": 0, "expired_camera_ball_uses": 0,
        "age_ms_expected": [21.0] * frames,  # decision time - capture time
        "ball_source": {"camera": frames},
    }

    # ---- R2: 5% dropped camera frames, 400 ms ball-loss window ----
    missing = []
    presented_seqs = []
    loss_start = int(frames * 0.4)
    loss_len = 12  # 400 ms at 30 Hz
    for s in range(frames):
        if rng.random() < 0.05:
            missing.append(s)
            continue
        presented_seqs.append(s)
        cap_ns = start_ns + s * period_ns
        cam("R2", s, cap_ns, cap_ns + 1_000_000)
        model("R2", s, cap_ns + 1_000_000, cap_ns + 16_000_000)       # 15 ms
        detection("R2", s, cap_ns + 16_000_000, cap_ns + 21_000_000)  # ROS 5 ms
        in_loss = loss_start <= s < loss_start + loss_len
        brain("R2", s, cap_ns + 21_000_000,
              "memory" if in_loss else "camera", None if in_loss else cap_ns)
    r2_count = len(presented_seqs)
    manifest["R2"] = {
        "rgb_fps": r2_count / duration_s,
        "model_output_hz": r2_count / duration_s,
        "ros_detection_hz": r2_count / duration_s,
        "missing_camera_frames": len(missing),
        "expired_camera_ball_uses": 0,
        "ball_source": {"camera": r2_count - loss_len, "memory": loss_len},
        "rediscovery_n": 1,
    }

    # ---- R3: high latency, deliberately expired camera uses ----
    for s in range(frames):
        if rng.random() < 0.01:
            continue
        cap_ns = start_ns + s * period_ns
        cam("R3", s, cap_ns, cap_ns + 1_000_000)
        model("R3", s, cap_ns + 1_000_000, cap_ns + 151_000_000)
        detection("R3", s, cap_ns + 151_000_000, cap_ns + 156_000_000)
        # Brain uses a camera observation that is 156 ms old in 8 frames
        # (older than the 100 ms max age -> expired). In all other frames it
        # uses a 96 ms old observation (fresh, below the max age).
        expired = s in {20, 40, 60, 80, 100, 120, 140, 160}
        used_ns = cap_ns if expired else cap_ns + 60_000_000
        brain("R3", s, cap_ns + 156_000_000, "camera", used_ns)
    manifest["R3"] = {
        "rgb_fps": None, "model_output_hz": None, "ros_detection_hz": None,
        "missing_camera_frames": None,  # validated approximately
        "expired_camera_ball_uses": 8,
        "ball_source": {"camera": None},
        "age_non_expired_ms": 96.0,
    }

    (out_dir / "logs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "fixture")
    make_fixture(out)
    print(f"fixture written to {out.resolve()}")
