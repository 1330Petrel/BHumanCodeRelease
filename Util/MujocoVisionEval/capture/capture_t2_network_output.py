"""Archive fixed raw T2 tensors and compare two coordinate decoders."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score_vision_ablation import index


def t2_tensor(bgr):
    height, width = bgr.shape[:2]
    scale = np.float32(max(width, height)) / np.float32(640)
    target = (640, int(np.float32(height) / scale)) if width >= height else (int(np.float32(width) / scale), 640)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, target, interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((640, 640, 3), dtype=np.uint8)
    canvas[:target[1], :target[0], :] = resized
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255)


def decode(raw, width, height, scale):
    boxes, scores, classes = [], [], []
    categories = raw[0, 4:].argmax(axis=0)
    maxima = raw[0, 4:].max(axis=0)
    for i in np.flatnonzero(maxima > np.float32(0.2)):
        x, y, w, h = raw[0, :4, i]
        left = int((float(x) - 0.5 * float(w)) * float(scale))
        top = int((float(y) - 0.5 * float(h)) * float(scale))
        if not (0 <= left < width and 0 <= top < height):
            continue
        box_w = min(width - 1, left + int(w * scale)) - left
        box_h = min(height - 1, top + int(h * scale)) - top
        if box_w >= 3 and box_h >= 3:
            boxes.append([left, top, box_w, box_h])
            scores.append(float(maxima[i]))
            classes.append(int(categories[i]))
    retained = cv2.dnn.NMSBoxes(boxes, scores, 0.2, 0.4)
    return [{"class_id": classes[i], "confidence": scores[i], "bbox": boxes[i]} for i in retained]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--frame-id", type=int, help="Archive a single frame from a supplemental capture")
    args = parser.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=["CPUExecutionProvider"])
    inp, = session.get_inputs()
    native = index(args.run / "t2-native.jsonl")
    frame_list = (args.run / "images.txt").read_text().splitlines()
    snapshots, legacy = [], []
    selected = range(len(frame_list)) if args.frame_id is None else [args.frame_id]
    for i in selected:
        path = frame_list[i]
        bgr = cv2.imread(path)
        if bgr is None:
            raise OSError(f"Could not read {path}")
        height, width = bgr.shape[:2]
        raw, = session.run(None, {inp.name: t2_tensor(bgr)})
        assert raw.shape == (1, 13, 8400) and np.isfinite(raw).all()
        checked = decode(raw, width, height, np.float32(max(width, height) / 640))
        reference = native[i]["detections"]
        assert len(checked) == len(reference), (i, checked, reference)
        for actual, expected in zip(checked, reference):
            assert actual["class_id"] == expected["class_id"] and actual["bbox"] == expected["bbox"], (i, actual, expected)
            assert abs(actual["confidence"] - expected["confidence"]) < 4e-6, (i, actual, expected)
        snapshots.append(raw[0])
        legacy.append({"frame_id": i, "latency_ms": None,
                       "detections": decode(raw, width, height, np.float32(2))})
        if (i + 1) % 30 == 0:
            print(f"Cross-checked {i + 1} frames against native T2", flush=True)
    np.savez_compressed(args.run / "t2-network-output.npz", frame_id=np.array(list(selected)),
                        prediction=np.stack(snapshots))
    (args.run / "t2-legacy-decode.jsonl").write_text("".join(json.dumps(row) + "\n" for row in legacy))


if __name__ == "__main__":
    main()
