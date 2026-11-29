"""Combine locked MuJoCo captures and run T2 ONNX + B-Human MujocoReplay serially."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_rows(path, values):
    path.write_text("".join(json.dumps(value, allow_nan=False) + "\n" for value in values), encoding="utf-8")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    default_bhuman = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Path to T2 ONNX model")
    parser.add_argument("--output", required=True, type=Path, help="Output run directory")
    parser.add_argument("--mujoco-root", required=True, type=Path, help="Path to robocup_mujoco repo")
    parser.add_argument("--bhuman-root", type=Path, default=default_bhuman, help="Path to BHumanCodeRelease root")
    parser.add_argument("--t2-root", type=Path, help="Optional robocup_T2 root for commit/config metadata")
    parser.add_argument("--t2-binary", required=True, type=Path, help="Path to t2_onnx_proxy binary")
    parser.add_argument("--bhuman-binary", type=Path, help="Path to MujocoReplay binary")
    parser.add_argument("--use-prepared-capture", action="store_true")
    parser.add_argument("--dataset-dir", type=Path, action="append", help="Capture directory to include (repeatable, in order)")
    args = parser.parse_args()

    import mujoco

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.use_prepared_capture)
    capture = output / "capture"
    capture.mkdir(parents=True, exist_ok=args.use_prepared_capture)
    repo = args.mujoco_root.resolve()
    bhuman = args.bhuman_root.resolve()
    t2_repo = args.t2_root.resolve() if args.t2_root else None
    t2_binary = args.t2_binary.resolve()
    bh_binary = (args.bhuman_binary or (bhuman / "Build/Linux/MujocoReplay/Develop/MujocoReplay")).resolve()
    sys.path.insert(0, str(repo))
    from mujoco_runtime import bhuman_replay

    frames, labels = [], []
    datasets = [] if args.use_prepared_capture else (args.dataset_dir or [])
    if not args.use_prepared_capture and not datasets:
        raise ValueError("Provide at least one --dataset-dir or --use-prepared-capture")
    for dataset in datasets:
        dataset = dataset.resolve()
        model = mujoco.MjModel.from_xml_path(str(dataset / "scene.xml"))
        head = [int(model.joint(name).qposadr[0]) for name in ("aa_head_yaw_joint", "head_pitch_joint")]
        data = mujoco.MjData(model)
        source = dataset / "capture"
        if not frames:
            (capture / "manifest.json").write_bytes((source / "manifest.json").read_bytes())
        offset = (frames[-1]["capture_time_ns"] + 34_000_000) if frames else 0
        for image, label in zip(rows(source / "frames.jsonl"), rows(dataset / "labels.jsonl"), strict=True):
            assert image["frame_id"] == label["frame_id"] and image["rgb_path"] == label["rgb_path"]
            frame_id = len(frames)
            time_ns = offset + image["capture_time_ns"]
            rgb = Path(image["rgb_path"])
            data.qpos[:] = image["qpos"]
            mujoco.mj_forward(model, data)
            truth = image["evaluation_truth"]["ball_position_world_m"]
            assert np.allclose(truth, data.body("ball").xpos)
            frames.append({**image, "frame_id": frame_id, "capture_time_ns": time_ns})
            labels.append({
                **label, "frame_id": frame_id, "capture_time_ns": time_ns,
                "source_capture": dataset.name, "source_frame_id": label["frame_id"],
                "source_capture_time_ns": image["capture_time_ns"],
                "rgb_sha256": sha256(rgb), "head_yaw_rad": image["qpos"][head[0]],
                "head_pitch_rad": image["qpos"][head[1]],
                "physical_ball_world_m": truth if label["case"] != "no_ball" else None,
            })

    images = output / "images.txt"
    if args.use_prepared_capture:
        frames = rows(capture / "frames.jsonl")
        labels = rows(output / "labels.jsonl")
    else:
        write_rows(capture / "frames.jsonl", frames)
        write_rows(output / "labels.jsonl", labels)
        images.write_text("".join(row["rgb_path"] + "\n" for row in frames), encoding="utf-8")

    runtime_lib = bhuman / "Util/onnxruntime/lib/Linux"
    if runtime_lib.is_dir():
        os.environ["LD_LIBRARY_PATH"] = ":".join(
            filter(None, (str(runtime_lib), str(Path(sys.prefix) / "lib"), os.environ.get("LD_LIBRARY_PATH")))
        )
    with (output / "t2-native.log").open("w", encoding="utf-8") as log:
        subprocess.run([t2_binary, args.model.resolve(), images, output / "t2-native.jsonl"], check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    print("T2 baseline finished", flush=True)
    bhuman_replay.run_replay(capture, output / "bhuman", bhuman, bh_binary)
    print("B-Human baseline finished", flush=True)

    convert = bhuman_replay.rgb_to_yuyv

    def neutral_chroma(rgb):
        yuyv = bytearray(convert(rgb))
        yuyv[1::2] = bytes([128]) * (len(yuyv) // 2)
        return bytes(yuyv)

    bhuman_replay.rgb_to_yuyv = neutral_chroma
    bhuman_replay.run_replay(capture, output / "bhuman-neutral-chroma", bhuman, bh_binary)
    print("B-Human neutral chroma finished", flush=True)

    repos = [p for p in (repo, t2_repo, bhuman) if p is not None]
    commits = {p.name: subprocess.check_output(["git", "-C", p, "rev-parse", "HEAD"], text=True).strip()
               for p in repos}
    config = {
        "commits": commits, "frames": len(frames), "t2_model": str(args.model.resolve()),
        "t2_model_sha256": sha256(args.model), "t2_binary_sha256": sha256(t2_binary),
        "label_manifest_sha256": sha256(output / "labels.jsonl"),
        "t2_config_sha256": sha256(t2_repo / "src/vision/config/vision.yaml") if t2_repo else None,
        "t2_ball_threshold": 0.4, "t2_candidate_threshold": 0.2, "t2_nms_threshold": 0.4,
        "t2_single_ball_assumption": False,
        "bhuman_neutral_chroma": "Preserve every Y byte and set shared U and V to 128 before native replay",
    }
    (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
