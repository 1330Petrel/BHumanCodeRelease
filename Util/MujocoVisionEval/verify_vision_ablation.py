"""Verify replay sources, fixed-factor controls and rendering examples."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from render_vision_demo import image_path, PANELS
from score_vision_ablation import index, load_jsonl, project, relative_xy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--skip-native-repeat", action="store_true",
                        help="Skip comparison with the original native-appearance 96-frame run")
    args = parser.parse_args()
    root = args.run
    labels = index(root / "labels.jsonl")
    frames = index(root / "capture/frames.jsonl")
    rgb_list = (root / "images.txt").read_text().splitlines()
    t2 = index(root / "t2-native.jsonl")
    bh = index(root / "bhuman/results.jsonl")
    neutral = index(root / "bhuman-neutral-chroma/results.jsonl")
    assert list(frames) == list(labels) == list(t2) == list(bh) == list(neutral) == list(range(120))
    assert rgb_list == [row["rgb_path"] for row in labels.values()]
    assert [row["capture_time_ns"] for row in labels.values()] == sorted({row["capture_time_ns"] for row in labels.values()})

    for frame_id, label in labels.items():
        frame = frames[frame_id]
        with image_path(label["rgb_path"]).open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == label["rgb_sha256"]
        assert all(detector[frame_id]["capture_time_ns"] == label["capture_time_ns"] for detector in (bh, neutral))
        base = (root / "bhuman/yuyv" / f"{frame_id:08d}.yuyv").read_bytes()
        variant = (root / "bhuman-neutral-chroma/yuyv" / f"{frame_id:08d}.yuyv").read_bytes()
        assert len(base) == len(variant) == 544 * 448 * 2
        assert base[::2] == variant[::2] and variant[1::2] == bytes([128]) * (len(variant) // 2)
        truth = label["physical_ball_world_m"]
        pixel = frame["evaluation_truth"]["ball_center_pixel"]
        if truth and pixel:
            assert math.dist(project(frame, pixel, truth[2]), relative_xy(frame, truth)) < 1e-8

    if not args.skip_native_repeat:
        source = root.parent
        previous_t2 = index(source / "vision-shared-rgb/t2-native-onnx.jsonl")
        previous_bhuman = index(source / "vision-bhuman-baseline/results.jsonl")
        fields = ("input_tensor_fnv1a64", "raw_output_fnv1a64", "candidates", "native_percept")
        assert all(t2[i]["detections"] == previous_t2[i]["detections"] for i in previous_t2)
        assert all(bh[i][field] == previous_bhuman[i][field] for i in previous_bhuman for field in fields)

    scored = load_jsonl(root / "per_frame.jsonl")
    for row in scored:
        groups = row["observations"]
        baseline = groups["t2"]
        gt = groups["bhuman"]
        for name in ("t2-threshold-020", "t2-threshold-030", "t2-threshold-050", "t2-plane-010", "t2-plane-000"):
            assert groups[name]["candidates"] == baseline["candidates"]
        for name in ("t2-plane-010", "t2-plane-000"):
            assert [d["bbox"] for d in groups[name]["detections"]] == [d["bbox"] for d in baseline["detections"]]
        assert [d["bbox"] for d in groups["bhuman-ema"]["detections"]] == [d["bbox"] for d in gt["detections"]]
    examples = json.loads((root / "demo_examples.json").read_text())
    assert examples["Both baselines hit"] is not None
    if isinstance(examples["Both baselines hit"], dict):
        example = json.loads((root / "demo-double-hit.json").read_text())
        assert example["label"]["frame_id"] == examples["Both baselines hit"]["frame_id"]
        assert all(example["observations"][name]["tp"] for name in ("bhuman", "t2"))
    assert examples["One baseline misses"] is not None
    for name in ("Partial occlusion", "Full occlusion", "No ball", "Rolling ball"):
        assert examples[name] is not None
    false_positive = examples["False positive"]
    assert (false_positive is not None) == any(row["observations"][name]["fp"] for row in scored for name in PANELS)
    repeat = "fixed-factor controls" if args.skip_native_repeat else "96 repeated native results per backend and fixed-factor controls"
    print(f"Verified 120 RGB hashes and paired frame keys, {repeat}, and demo examples")


if __name__ == "__main__":
    main()
