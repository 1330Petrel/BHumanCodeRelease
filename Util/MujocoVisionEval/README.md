# MuJoCo Vision Evaluation & Replay Tools

Offline evaluation, hard-negative scoring, timing-protocol stress testing, real-time log analysis, and MuJoCo dataset/appearance capture scripts paired with MujocoReplay (see ../../MujocoReplay.md).

Large datasets, rendered PNG/MP4 artifacts, ONNX weights, and machine-specific run logs are intentionally excluded from git.

## Layout

- Evaluation & visualization:
  - score_vision_ablation.py: scores MujocoReplay and T2 outputs against visible segmentation boxes and physical ball positions (metrics.json, per_frame.jsonl, ailures.csv).
  - score_hard_negatives.py: scores complex no-visible-ball & distractor captures while separating visible truth from physical ball truth.
  - pr_curve_ball.py: sweeps Ball confidence thresholds over fixed class-0 candidates in per_frame.jsonl.
  - erify_vision_ablation.py: verifies RGB SHA-256 hashes, frame keys, neutral-chroma YUYV bytes, geometric projection consistency, and demo examples.
  - compare_appearances.py: pairwise comparison between two scored 120-frame runs (e.g. native vs Arena/Trionda).
  -
ender_vision_demo.py: renders a 6-panel synchronized MP4 comparison via FFmpeg.
  - hard_negative_strip.py / hard_negative_montage.py: generates per-case and full contact sheets for hard-negative captures.
- Offline protocol stress test:
  - offline_timing_stress.py: injects drops, latency, reordering, duplicates, future timestamps, and old-epoch resets into a fixed timeline to validate hold-last vs EMA stale-rejection rules (offline simulation only).
- Real-time log schema & analyzer (
ealtime/):
  -
ealtime/log-fields.md: JSONL log schema (camera, model, detection, rain, system) and metric definitions.
  -
ealtime/analyze_realtime_logs.py: computes per-robot RGB FPS, model/ROS rates, observation age P50/P95, missing frames, expired reuse, rediscovery latency, and Brain ball sources.
  -
ealtime/make_synthetic_fixture.py &
ealtime/validate_fixture.py: synthetic 3-robot fixture generator and 15-assertion validator.
  -
ealtime/config-ball-020.json &
ealtime/config-input-rescale.json: independent candidate verification configs.
- MuJoCo capture & replay runners (capture/):
  - capture/convert_bhuman_ball_mesh.py & capture/mujoco_soccer_assets.py: convert Config/Scenes/Includes/BallFifa5.rsi3 into a 100 mm OBJ with SimRobot UVs.
  - capture/check_arena_appearance.py & capture/check_trionda_appearance.py: render close-up static/rotating checks and verify 100 mm physics radius.
  - capture/capture_arena_shared_rgb.py, capture/capture_ball_motion.py, capture/capture_hard_negatives.py: generate reproducible RGB datasets via
obocup_mujoco.
  - capture/run_vision_ablation.py, capture/run_hard_negative_chains.py, capture/capture_t2_network_output.py: portable CLI wrappers (accepting --mujoco-root, --bhuman-root, --t2-binary, --bhuman-binary).

## Self-Test

Run from the BHumanCodeRelease root (requires Python 3.10+,
umpy, pillow; optional pyyaml for YAML check):

`sh
python Util/MujocoVisionEval/run_selftest.py
`
