"""Run T2 ONNX and B-Human MujocoReplay on a hard-negative capture directory."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    default_bhuman = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mujoco-root", required=True, type=Path)
    parser.add_argument("--bhuman-root", type=Path, default=default_bhuman)
    parser.add_argument("--t2-binary", required=True, type=Path)
    parser.add_argument("--bhuman-binary", type=Path)
    args = parser.parse_args()

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    capture = output / "capture"
    capture.mkdir(exist_ok=True)
    repo = args.mujoco_root.resolve()
    bhuman = args.bhuman_root.resolve()
    dataset = args.dataset_dir.resolve()
    t2_binary = args.t2_binary.resolve()
    bh_binary = (args.bhuman_binary or (bhuman / "Build/Linux/MujocoReplay/Develop/MujocoReplay")).resolve()
    sys.path.insert(0, str(repo))
    from mujoco_runtime import bhuman_replay

    source = dataset / "capture"
    (capture / "manifest.json").write_bytes((source / "manifest.json").read_bytes())
    labels_out, frames_out = [], []
    for image, label in zip(rows(source / "frames.jsonl"), rows(dataset / "labels.jsonl"), strict=True):
        assert image["frame_id"] == label["frame_id"] and image["rgb_path"] == label["rgb_path"]
        frame_id = len(frames_out)
        time_ns = frame_id * 34_000_000
        frames_out.append({**image, "frame_id": frame_id, "capture_time_ns": time_ns})
        labels_out.append({
            **label, "frame_id": frame_id, "capture_time_ns": time_ns,
            "source_capture": dataset.name, "source_frame_id": label["frame_id"],
            "rgb_sha256": sha256(Path(image["rgb_path"])),
        })
    (capture / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in frames_out), encoding="utf-8")
    (output / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in labels_out), encoding="utf-8")
    (output / "images.txt").write_text("".join(row["rgb_path"] + "\n" for row in frames_out), encoding="utf-8")

    runtime_lib = bhuman / "Util/onnxruntime/lib/Linux"
    if runtime_lib.is_dir():
        os.environ["LD_LIBRARY_PATH"] = ":".join(
            filter(None, (str(runtime_lib), str(Path(sys.prefix) / "lib"), os.environ.get("LD_LIBRARY_PATH")))
        )
    with (output / "t2-native.log").open("w", encoding="utf-8") as log:
        subprocess.run([t2_binary, args.model.resolve(), output / "images.txt",
                        output / "t2-native.jsonl"], check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    print("T2 hard-negative baseline finished", flush=True)
    bhuman_replay.run_replay(capture, output / "bhuman", bhuman, bh_binary)
    print("B-Human hard-negative baseline finished", flush=True)

    convert = bhuman_replay.rgb_to_yuyv

    def neutral_chroma(rgb):
        yuyv = bytearray(convert(rgb))
        yuyv[1::2] = bytes([128]) * (len(yuyv) // 2)
        return bytes(yuyv)

    bhuman_replay.rgb_to_yuyv = neutral_chroma
    bhuman_replay.run_replay(capture, output / "bhuman-neutral-chroma", bhuman, bh_binary)
    print("B-Human neutral chroma finished", flush=True)


if __name__ == "__main__":
    main()
