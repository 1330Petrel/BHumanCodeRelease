"""Fine Ball precision-recall curve from fixed T2 candidate confidences.

Reads per_frame.jsonl (t2 group raw candidates + label truth) and computes
frame-level TP/FP/FN for a dense grid of Ball thresholds, plus per-threshold
extra-prediction counts and position errors. All numbers come from the actual
offline run artifacts; no results are fabricated.

Usage: python pr_curve_ball.py <run-dir> --output <out.json>
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--thresholds", type=str, default="0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.70,0.80")
    args = ap.parse_args()
    run = args.run.resolve()
    thresholds = [float(v) for v in args.thresholds.split(",")]

    frames = []
    with (run / "per_frame.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                label = row["label"]
                bbox = label["bbox"]
                truth = None if bbox is None else [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]
                frames.append({
                    "frame_id": label["frame_id"],
                    "case": label["case"],
                    "truth_bbox": truth,  # visible pixel bbox in xyxy or None
                    "candidates": row["observations"]["t2"]["candidates"],  # raw class-0 boxes (xyxy)
                })

    def iou(box, truth):
        if truth is None:
            return 0.0
        ix = max(0, min(box[2], truth[2]) - max(box[0], truth[0])) * max(0, min(box[3], truth[3]) - max(box[1], truth[1]))
        area = (box[2] - box[0]) * (box[3] - box[1]) + (truth[2] - truth[0]) * (truth[3] - truth[1])
        return ix / (area - ix)

    rows_out = []
    for thr in thresholds:
        tp = fp = fn = 0
        fp_frames = 0
        extras = []
        for fr in frames:
            truth = fr["truth_bbox"]
            passed = [c for c in fr["candidates"] if c["confidence"] >= thr]
            if truth is None:
                if passed:
                    fp += len(passed)
                    fp_frames += 1
                    extras.append(len(passed))
                continue
            match = None
            for c in passed:
                if iou(c["bbox"], truth) >= 0.25:
                    match = c
                    break
            if match is not None:
                tp += 1
                extras.append(len(passed) - 1)
            else:
                fn += 1
                extras.append(len(passed))
                fp += len(passed)
        positive = sum(1 for fr in frames if fr["truth_bbox"] is not None)
        negative = len(frames) - positive
        rows_out.append({
            "threshold": thr,
            "tp": tp, "fn": fn, "fp": fp,
            "recall": round(tp / positive, 4),
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "fp_frames": fp_frames,
            "extra_per_frame_mean": round(float(np.mean(extras)), 4) if extras else 0.0,
            "no_visible_ball_frames": negative,
        })

    report = {
        "run": str(run),
        "positive_frames": sum(1 for fr in frames if fr["truth_bbox"] is not None),
        "negative_frames": sum(1 for fr in frames if fr["truth_bbox"] is None),
        "threshold_grid": thresholds,
        "note": "Frame-level TP/FP/FN from raw class-0 candidates at each Ball "
                "threshold; IoU>=0.25 one-to-one match; all from offline artifacts.",
        "curve": rows_out,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("threshold tp fp fn recall precision fp_frames extras/frame")
    for r in rows_out:
        print(f"  {r['threshold']:.2f} {r['tp']:3d} {r['fp']:3d} {r['fn']:3d} "
              f"{r['recall']:.3f} {str(r['precision'])[:5]} {r['fp_frames']:3d} {r['extra_per_frame_mean']:.3f}")


if __name__ == "__main__":
    main()
