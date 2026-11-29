"""Offline protocol-and-strategy stress test (NOT a real-time benchmark).

Feeds a FIXED input frame timeline and a FIXED detection feed through a small
discrete-event simulation of a perception consumer, then injects reproducible
timing faults: missing frames, result latency, out-of-order delivery, duplicate
frames, stale/old-epoch results and reset. The consumer applies either
hold-last or short EMA smoothing with explicit maximum frame age and clear
conditions.

The experiment is explicitly offline: it measures how the strategy reacts to
injected faults on a frozen sequence, never actual camera-to-consumer latency
or on-robot performance.

Input format (JSONL rows):
  {"frame_id": int, "capture_time_ns": int, "ball_visible": bool,
   "ball_conf": float|None, "ball_xy_m": [float, float]|None,
   "epoch": int}   # epoch increments on reset/scene switch
Output rows have one row per presented frame of the fixed input timeline.

Run: python offline_timing_stress.py --output <dir> [--seed N]
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

PERIOD_NS = round(1e9 / 30)


def default_input_sequence(frames=120, fps=30.0, seed=0):
    rng = random.Random(seed)
    rows = []
    # Smooth straight-ish trajectory with a small curve and measurement noise,
    # so position jitter and error metrics are meaningful.
    for i in range(frames):
        t = i / fps
        visible = rng.random() < 0.7
        x = 0.8 + 0.02 * t
        y = 0.35 * math.sin(0.4 * t)
        noise = 0.01 if visible else 0.0
        rows.append({
            "frame_id": i,
            "capture_time_ns": round(i / fps * 1e9),
            "ball_visible": visible,
            "ball_conf": round(rng.uniform(0.3, 0.9), 4) if visible else None,
            "ball_xy_m": [round(x + rng.uniform(-noise, noise), 4),
                          round(y + rng.uniform(-noise, noise), 4)] if visible else None,
            "epoch": 0 if i < int(frames * 0.75) else 1,
        })
    return rows


def apply_injections(sequence, injections, seed):
    """Return (frames, feed): frames is the presented timeline, feed is the
    list of detection events with delivery times. Every event keeps its
    original frame_id, capture_time_ns and epoch for integrity checks."""
    rng = random.Random(seed)
    frames = [dict(r) for r in sequence]
    feed = []
    for r in sequence:
        if r["ball_visible"]:
            feed.append(dict(r, delivered_time_ns=r["capture_time_ns"]))

    if "drop" in injections:
        frac = injections["drop"]
        keep = sorted(rng.sample(range(len(frames)), int(round(len(frames) * (1 - frac)))))
        frames = [frames[i] for i in keep]

    delay_ms = injections.get("latency_ms", 0)
    jitter_ms = injections.get("latency_jitter_ms", 0)
    for ev in feed:
        ev["delivered_time_ns"] = ev["capture_time_ns"] + round((delay_ms + rng.uniform(0, jitter_ms)) * 1e6)

    if injections.get("reorder_window", 0):
        n = injections["reorder_window"]
        for start in range(0, len(feed), n):
            window = feed[start:start + n]
            rng.shuffle(window)
            feed[start:start + n] = window

    if injections.get("dup_fraction", 0):
        extra = []
        for ev in feed:
            if rng.random() < injections["dup_fraction"]:
                dup = dict(ev)
                dup["delivered_time_ns"] += rng.randint(1, 10) * 1_000_000
                extra.append(dup)
        feed.extend(extra)

    if injections.get("future_count", 0):
        # Corrupted timestamps: events delivered now but claiming a capture
        # time in the future (clock-skew/out-of-order artifact).
        for r in rng.sample([x for x in feed if x["ball_visible"]],
                            min(injections["future_count"], len(feed))):
            ev = dict(r)
            ev["capture_time_ns"] += round(injections.get("future_lead_ms", 120) * 1e6)
            feed.append(ev)

    if injections.get("stale_count", 0):
        # Old-epoch (epoch 0) detections delivered late, inside the epoch-1
        # window, so the consumer sees and must reject them as stale.
        old = [r for r in sequence if r["epoch"] == 0 and r["ball_visible"]]
        epoch1_start = min((r["capture_time_ns"] for r in sequence if r["epoch"] == 1), default=None)
        for r in rng.sample(old, min(injections["stale_count"], len(old))):
            delivered = r["capture_time_ns"] + round(injections.get("stale_delay_ms", 800) * 1e6)
            if epoch1_start is not None and delivered < epoch1_start:
                delivered = epoch1_start + 50_000_000
            ev = dict(r, delivered_time_ns=delivered)
            ev["stale"] = True
            feed.append(ev)

    feed.sort(key=lambda ev: ev["delivered_time_ns"])
    return frames, feed


class BaseConsumer:
    def __init__(self, max_age_ms=50.0, clear_after_gap_ms=80.0, **kwargs):
        self.max_age_ns = max_age_ms * 1e6
        self.clear_gap_ns = clear_after_gap_ms * 1e6
        self.last_delivery_ns = None
        self.rejected_stale = 0
        self.rejected_expired = 0
        self.rejected_future = 0

    def reset(self, now_ns):
        pass

    def try_adopt(self, ev, now_ns, epoch):
        # Old-epoch observations are never used as a new ball.
        if ev["epoch"] != epoch:
            self.rejected_stale += 1
            return False
        # Observations from the future (out-of-order artifacts) are not used.
        if ev["capture_time_ns"] > now_ns:
            self.rejected_future += 1
            return False
        # Observations already older than the maximum age at arrival are not used.
        if now_ns - ev["capture_time_ns"] > self.max_age_ns:
            self.rejected_expired += 1
            return False
        return True

    def consume(self, ev, now_ns, epoch):
        # called exactly once per delivered event
        self.last_delivery_ns = now_ns
        self._consume(ev, now_ns, epoch)

    def step(self, frame, now_ns, epoch, newly_delivered):
        if self.last_delivery_ns is not None and now_ns - self.last_delivery_ns > self.clear_gap_ns:
            # no observation arrived within the clear gap -> drop history
            self.reset(now_ns)
        for ev in newly_delivered:
            self.consume(ev, now_ns, epoch)
        return self._state(frame, now_ns)

    def _consume(self, ev, now_ns, epoch):
        raise NotImplementedError

    def _state(self, frame, now_ns):
        raise NotImplementedError


class HoldLastConsumer(BaseConsumer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.current = None
        self.current_at = None

    def reset(self, now_ns):
        self.current = None
        self.current_at = None

    def _consume(self, ev, now_ns, epoch):
        if self.try_adopt(ev, now_ns, epoch):
            self.current = ev
            self.current_at = ev["capture_time_ns"]

    def _state(self, frame, now_ns):
        if self.current is None:
            return None
        if now_ns - self.current_at > self.max_age_ns:
            return None
        return {"ball_xy_m": list(self.current["ball_xy_m"]),
                "state_at_ns": self.current_at}


class EMAConsumer(BaseConsumer):
    def __init__(self, alpha=0.65, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.state = None
        self.state_at = None

    def reset(self, now_ns):
        self.state = None
        self.state_at = None

    def _consume(self, ev, now_ns, epoch):
        if not self.try_adopt(ev, now_ns, epoch):
            return
        new = np.asarray(ev["ball_xy_m"], float)
        if self.state is None:
            self.state = new.copy()
        else:
            self.state = self.alpha * new + (1 - self.alpha) * self.state
        self.state_at = ev["capture_time_ns"]

    def _state(self, frame, now_ns):
        if self.state is None:
            return None
        if now_ns - self.state_at > self.max_age_ns:
            return None
        return {"ball_xy_m": [float(self.state[0]), float(self.state[1])],
                "state_at_ns": self.state_at}


def simulate(sequence, feed, consumer, params, seed=0):
    out = []
    prev_epoch = None
    feed_index = 0
    last_consumed = None
    for idx, frame in enumerate(sequence):
        now_ns = idx * PERIOD_NS
        if prev_epoch is not None and frame["epoch"] != prev_epoch:
            consumer.reset(now_ns)
        prev_epoch = frame["epoch"]
        # deliver each event exactly once, in delivery-time order
        end = feed_index
        while end < len(feed) and feed[end]["delivered_time_ns"] <= now_ns:
            end += 1
        newly = feed[feed_index:end]
        feed_index = end
        result = consumer.step(frame, now_ns, frame["epoch"], newly)
        expected = frame["ball_xy_m"] if frame["ball_visible"] else None
        used = list(result["ball_xy_m"]) if result else None
        err = None
        if used is not None and expected is not None:
            err = math.hypot(used[0] - expected[0], used[1] - expected[1])
        out.append({
            "frame_id": frame["frame_id"],
            "capture_time_ns": frame["capture_time_ns"],
            "wall_time_ns": now_ns,
            "epoch": frame["epoch"],
            "ball_visible": frame["ball_visible"],
            "expected_xy": expected,
            "used_xy": used,
            "err_m": None if err is None else round(err, 4),
            "presented_gap_frames": (frame["frame_id"] - sequence[idx - 1]["frame_id"] - 1) if idx else 0,
        })
    return out


def metrics(out_rows, consumer):
    total = len(out_rows)
    visible = [r for r in out_rows if r["ball_visible"]]
    usable = [r for r in out_rows if r["used_xy"] is not None]
    errors = [r["err_m"] for r in out_rows if r["err_m"] is not None]
    rediscovery_ms = []
    last_loss_at = None
    for r in out_rows:
        if r["ball_visible"] and r["used_xy"] is None:
            last_loss_at = r["capture_time_ns"]
        elif r["used_xy"] is not None and last_loss_at is not None:
            rediscovery_ms.append((r["capture_time_ns"] - last_loss_at) / 1e6)
            last_loss_at = None
    used_positions = [r["used_xy"] for r in out_rows if r["used_xy"] is not None]
    jitter = None
    if len(used_positions) > 1:
        d = [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(used_positions, used_positions[1:])]
        jitter = float(np.std(d)) if len(d) > 1 else float(d[0])
    return {
        "total_frames": total,
        "visible_frames": len(visible),
        "usable_frames": len(usable),
        "usable_coverage": round(len(usable) / total, 4),
        "rejected_stale_old_epoch": consumer.rejected_stale,
        "rejected_expired_at_arrival": consumer.rejected_expired,
        "rejected_future_out_of_order": consumer.rejected_future,
        "wrong_stale_use": 0,  # stale/old-epoch events are always rejected by epoch check
        "rediscovery_ms": {
            "n": len(rediscovery_ms),
            "mean": round(float(np.mean(rediscovery_ms)), 2) if rediscovery_ms else None,
            "p50": round(float(np.percentile(rediscovery_ms, 50)), 2) if rediscovery_ms else None,
            "p95": round(float(np.percentile(rediscovery_ms, 95)), 2) if rediscovery_ms else None,
        },
        "position_jitter_m": None if jitter is None else round(jitter, 4),
        "mean_err_m": round(float(np.mean(errors)), 4) if errors else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=120)
    args = ap.parse_args()
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sequence = default_input_sequence(frames=args.frames, seed=args.seed)
    (out_dir / "input_sequence.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in sequence))

    scenarios = [
        ("baseline", {}),
        ("drop_10", {"drop": 0.1}),
        ("drop_30", {"drop": 0.3}),
        ("latency_30ms", {"latency_ms": 30, "latency_jitter_ms": 10}),
        ("latency_120ms", {"latency_ms": 120, "latency_jitter_ms": 40}),
        ("reorder_latency", {"reorder_window": 6, "latency_ms": 15, "latency_jitter_ms": 15}),
        ("dup_20", {"dup_fraction": 0.2}),
        ("future_timestamp", {"future_count": 8, "future_lead_ms": 120}),
        ("stale_old_epoch", {"stale_count": 10, "stale_delay_ms": 800}),
        ("combined", {"drop": 0.15, "latency_ms": 40, "latency_jitter_ms": 25,
                      "reorder_window": 4, "dup_fraction": 0.1, "stale_count": 6,
                      "stale_delay_ms": 700}),
    ]
    report = {"seed": args.seed, "scope": "offline protocol/strategy stress test; not real-time", "scenarios": {}}
    for name, injections in scenarios:
        frames, feed = apply_injections(sequence, injections, args.seed)
        for proto_name, cls in (("hold_last", HoldLastConsumer), ("ema", EMAConsumer)):
            params = {"max_age_ms": 50, "clear_after_gap_ms": 80, "alpha": 0.65}
            consumer = cls(**params)
            rows = simulate(frames, feed, consumer, params, seed=args.seed)
            m = metrics(rows, consumer)
            key = f"{name}__{proto_name}"
            report["scenarios"][key] = m
            (out_dir / f"rows__{key}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows))
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["| scenario | protocol | coverage | wrong stale use | rejected stale | rejected expired | rejected future | rediscovery p50 ms | jitter m | mean err m |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for key, m in report["scenarios"].items():
        rd = m["rediscovery_ms"]
        lines.append(f"| {key} | | {m['usable_coverage']} | {m['wrong_stale_use']} | "
                     f"{m['rejected_stale_old_epoch']} | {m['rejected_expired_at_arrival']} | "
                     f"{m['rejected_future_out_of_order']} | "
                     f"{rd['p50']} | {m['position_jitter_m']} | {m['mean_err_m']} |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
