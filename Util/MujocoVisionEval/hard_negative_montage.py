"""Build a representative hard-negative contact sheet from the capture.

Usage: python hard_negative_montage.py <hard-neg-dir> <out.png>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from render_vision_demo import image_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    labels = [json.loads(line) for line in args.capture.joinpath("labels.jsonl").read_text().splitlines()]
    cols = 4
    tile_w, tile_h, rgb_h = 272, 272, 200
    rows_c = (len(labels) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w, rows_c * tile_h + 30), "#111923")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=13)
    draw.text((12, 8), "Hard-negative expansion (green-Trionda) — visible truth vs physical truth", fill="#edf3fa", font=font)
    for i, label in enumerate(labels):
        col, row = i % cols, i // cols
        left, top = col * tile_w, 30 + row * tile_h
        with Image.open(image_path(label["rgb_path"])) as src:
            rgb = src.convert("RGB")
            scale_x, scale_y = tile_w / src.width, rgb_h / src.height
            rgb = rgb.resize((tile_w, rgb_h), Image.Resampling.LANCZOS)
        canvas.paste(rgb, (left, top))
        d = ImageDraw.Draw(canvas)
        if label["bbox"]:
            bx, by, bw, bh = label["bbox"]
            d.rectangle((left + bx * scale_x, top + by * scale_y,
                         left + (bx + bw) * scale_x, top + (by + bh) * scale_y),
                        outline="#62e6ff", width=2)
        vis = "VIS" if label["visible_truth"] else "no-vis"
        phys = "phys" if label["physical_truth_on_field"] else "off"
        d.text((left + 4, top + rgb_h + 4),
               f"{label['frame_id']:03d} {label['case'].replace('_', ' ')[:16]} | {vis} {phys}",
               fill="#edf3fa", font=font)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(f"montage saved: {args.out} ({canvas.size})")


if __name__ == "__main__":
    main()
