"""Render matching RGB, visible labels, candidates, detections and XY errors."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

from score_vision_ablation import GROUPS, index, load_jsonl, observation, xyxy


PANELS = {
    "bhuman": "B-Human native",
    "t2": "T2 native ONNX / Ball 0.40",
    "bhuman-neutral-chroma": "B-Human / neutral chroma",
    "t2-threshold-020": "T2 / native candidates",
    "t2-plane-000": "T2 / ground-plane projection",
    "t2-legacy-decode": "T2 / historical fixed 2x decode",
}
TILE_W, TILE_H = 432, 404
RGB_H = 356
WIDTH, HEIGHT = TILE_W * 3, TILE_H * 2 + 84
TRUTH, CANDIDATE, DETECTION, UNMATCHED = "#62e6ff", "#ffe17a", "#7cff93", "#ff8e94"


def image_path(raw):
    if raw.startswith("/mnt/") and os.name == "nt":
        return Path(f"{raw[5]}:/{raw[7:]}")
    return Path(raw)


def render(entry, headline, supplemental=False):
    label = entry["label"]
    with Image.open(image_path(label["rgb_path"])) as source:
        rgb = source.convert("RGB").resize((TILE_W, RGB_H), Image.Resampling.LANCZOS)
        scale_x, scale_y = TILE_W / source.width, RGB_H / source.height
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#111923")
    draw = ImageDraw.Draw(canvas)
    header_font, text_font = ImageFont.load_default(size=20), ImageFont.load_default(size=16)
    sequence = "Demo-only frame" if supplemental else "Frame"
    draw.text((15, 12), f"{sequence} {label['frame_id']:03d}   {label['capture_time_ns'] / 1e9:.3f} s   {label['case'].replace('_', ' ')}", font=header_font, fill="#edf3fa")
    draw.text((655, 12), headline, font=header_font, fill="#edf3fa")
    for i, (key, name) in enumerate(PANELS.items()):
        left, top = (i % 3) * TILE_W, 42 + (i // 3) * TILE_H
        canvas.paste(rgb, (left, top + 23))

        def box(rect, color, width, pad=0):
            x1, y1, x2, y2 = rect
            x1, y1 = max(0, x1 * scale_x - pad), max(0, y1 * scale_y - pad)
            x2, y2 = min(TILE_W - 1, x2 * scale_x + pad), min(RGB_H - 1, y2 * scale_y + pad)
            if x1 <= x2 and y1 <= y2:
                draw.rectangle((left + x1, top + 23 + y1, left + x2, top + 23 + y2), outline=color, width=width)

        seen = entry["observations"][key]
        draw.text((left + 10, top + 2), name, font=text_font, fill="#edf3fa")
        if label["bbox"]:
            box(xyxy(label["bbox"]), TRUTH, 2, 4)
        for candidate in seen["candidates"]:
            box(candidate["bbox"], CANDIDATE, 2, 2)
        for detection in seen["detections"]:
            box(detection["bbox"], DETECTION if detection["matched"] else UNMATCHED, 2)
        errors = [d["position_error_m"] for d in seen["detections"] if d["position_error_m"] is not None]
        status = "missing" if not seen["available"] else "stale" if seen["stale"] else f"TP {seen['tp']}   FP {seen['fp']}   FN {seen['fn']}"
        positions = ", ".join(f"{error:.3f}" for error in errors)
        draw.text((left + 10, top + 381), f"{status}   |   Robot XY error (m) {positions or '--'}", font=text_font, fill="#edf3fa")
        draw.line((left, top, left, top + TILE_H - 1), fill="#303d4c")
    for x, message, color in [(15, "Visible truth", TRUTH), (194, "Ball candidate", CANDIDATE),
                              (389, "Matched final", DETECTION), (582, "Unmatched final", UNMATCHED)]:
        draw.text((x, HEIGHT - 30), message, font=header_font, fill=color)
    return canvas


def pick_examples(frames):
    def base(row, key):
        return row["observations"][key]["tp"]

    categories = {
        "Both baselines hit": lambda r: base(r, "bhuman") and base(r, "t2"),
        "One baseline misses": lambda r: base(r, "bhuman") != base(r, "t2"),
        "False positive": lambda r: any(r["observations"][key]["fp"] for key in PANELS),
        "Partial occlusion": lambda r: r["label"]["case"] == "partial_occlusion" and r["label"]["bbox"],
        "Full occlusion": lambda r: r["label"]["case"] == "occluded" and not r["label"]["bbox"],
        "No ball": lambda r: r["label"]["case"] == "no_ball",
        "Rolling ball": lambda r: r["label"]["case"] == "rolling",
    }
    examples = {}
    for name, predicate in categories.items():
        eligible = [r for r in frames if predicate(r)]
        examples[name] = eligible[len(eligible) // 2]["label"]["frame_id"] if eligible else None
    return examples


def witness_frame(root):
    labels = index(root / "labels.jsonl")
    frames = index(root / "capture/frames.jsonl")
    t2 = index(root / "t2-native.jsonl")
    bhuman = index(root / "bhuman/results.jsonl")
    neutral = index(root / "bhuman-neutral-chroma/results.jsonl")
    legacy_path = root / "t2-legacy-decode.jsonl"
    legacy = index(legacy_path) if legacy_path.is_file() else {}
    assert labels.keys() == frames.keys() == t2.keys() == bhuman.keys() == neutral.keys()
    for i, label in labels.items():
        sources = {"bhuman": bhuman[i], "bhuman-neutral-chroma": neutral[i], "t2-legacy-decode": legacy.get(i)}
        groups = {key: observation(GROUPS[key], sources.get(key, t2[i]), frames[i], label) for key in PANELS}
        if groups["bhuman"]["tp"] and groups["t2"]["tp"]:
            return {"label": label, "observations": groups}
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--witness", type=Path, help="Separate capture for a demo-only double hit")
    args = parser.parse_args()
    rows = load_jsonl(args.run / "per_frame.jsonl")
    examples = pick_examples(rows)
    supplemental = witness_frame(args.witness) if args.witness and examples["Both baselines hit"] is None else None
    if supplemental:
        examples["Both baselines hit"] = {"source": args.witness.name, "frame_id": supplemental["label"]["frame_id"]}
        (args.run / "demo-double-hit.json").write_text(json.dumps(supplemental, indent=2) + "\n", encoding="utf-8")
    (args.run / "demo_examples.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")
    headlines = {value: key for key, value in examples.items() if isinstance(value, int)}
    command = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", "8", "-i", "-", "-c:v", "libx264", "-crf", "19",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.run / "vision-ablation-demo.mp4")]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        if supplemental:
            preview = render(supplemental, "Both baselines hit", supplemental=True)
            encoder.stdin.write(preview.tobytes() * 16)
            preview.save(args.run / "demo-preview.png")
        for entry in rows:
            frame = entry["label"]["frame_id"]
            headline = headlines.get(frame, "")
            image = render(entry, headline)
            raw = image.tobytes()
            encoder.stdin.write(raw * (9 if headline else 1))
            if headline == "Both baselines hit":
                image.save(args.run / "demo-preview.png")
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg failed to encode the demo")


if __name__ == "__main__":
    main()
