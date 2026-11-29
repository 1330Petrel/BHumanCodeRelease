"""Pairwise appearance comparison: native 120-frame set vs green-Trionda set.

Reads per_frame.jsonl of both runs and prints per-case TP/FN/FP for the
bhuman and t2 baselines, plus the B-Human recall change and position errors.

Usage: python compare_appearances.py <native-run> <green-run>
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("native", type=Path)
    ap.add_argument("green", type=Path)
    ap.add_argument("--output", type=Path, help="Optional JSON output path")
    args = ap.parse_args()
    native = load_jsonl(args.native / "per_frame.jsonl")
    green = load_jsonl(args.green / "per_frame.jsonl")
    assert len(native) == len(green) == 120

    def by_case(rows, key):
        out = {}
        for row in rows:
            case = row["label"]["case"]
            obs = row["observations"][key]
            out.setdefault(case, []).append(obs)
        return out

    cases = sorted({r["label"]["case"] for r in native} | {r["label"]["case"] for r in green})
    lines = ["| case | native BH TP/FN/FP | green BH TP/FN/FP | native T2 TP/FN/FP | green T2 TP/FN/FP |",
             "|---|---|---|---|---|"]
    for case in cases:
        def agg(rows, key):
            obs = rows
            tp = sum(1 for o in obs if o["tp"])
            fn = sum(1 for o in obs if o["fn"])
            fp = sum(1 for o in obs if o["fp"])
            return f"{tp}/{fn}/{fp}"
        n_bh = by_case(native, "bhuman").get(case, [])
        g_bh = by_case(green, "bhuman").get(case, [])
        n_t2 = by_case(native, "t2").get(case, [])
        g_t2 = by_case(green, "t2").get(case, [])
        lines.append(f"| {case} | {agg(n_bh, 'bhuman')} | {agg(g_bh, 'bhuman')} | "
                     f"{agg(n_t2, 't2')} | {agg(g_t2, 't2')} |")

    def totals(rows, key):
        obs = [o for r in rows for o in [r["observations"][key]]]
        tp = sum(1 for o in obs if o["tp"]); fn = sum(1 for o in obs if o["fn"])
        fp = sum(1 for o in obs if o["fp"])
        errs = [o["position_error_m"] for o in obs if o["position_error_m"] is not None]
        return {"tp": tp, "fn": fn, "fp": fp,
                "recall": tp / (tp + fn) if tp + fn else None,
                "precision": tp / (tp + fp) if tp + fp else None,
                "pos_err_mean": statistics.mean(errs) if errs else None,
                "pos_err_p95": sorted(errs)[math.ceil(0.95 * len(errs)) - 1] if errs else None}

    report = {
        "native": {k: totals(native, k) for k in ("bhuman", "t2", "bhuman-neutral-chroma")},
        "green": {k: totals(green, k) for k in ("bhuman", "t2", "bhuman-neutral-chroma")},
    }
    out = args.output if args.output else (args.green / "appearance-comparison.json")
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("\n".join(lines))
    print()
    for side in ("native", "green"):
        for k in ("bhuman", "t2", "bhuman-neutral-chroma"):
            v = report[side][k]
            print(f"{side} {k}: tp={v['tp']} fn={v['fn']} fp={v['fp']} "
                  f"recall={v['recall']} precision={v['precision']} pos_err_mean={v['pos_err_mean']}")
    print()
    nb, gb = report["native"]["bhuman"], report["green"]["bhuman"]
    print(f"B-Human recall change: {nb['recall']:.3f} -> {gb['recall']:.3f} "
          f"(TP {nb['tp']} -> {gb['tp']})")


if __name__ == "__main__":
    main()
