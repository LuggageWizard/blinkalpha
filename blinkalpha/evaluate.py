"""Score detector output against simulated ground truth."""
from __future__ import annotations

import numpy as np


def match_blinks(detected, truth, tol: float = 0.15) -> dict:
    """Greedy one-to-one matching of detected vs true blink times."""
    detected, truth = sorted(detected), sorted(truth)
    used = set()
    tp = 0
    errors = []
    for d in detected:
        best, best_err = None, tol
        for i, t in enumerate(truth):
            if i not in used and abs(d - t) <= best_err:
                best, best_err = i, abs(d - t)
        if best is not None:
            used.add(best)
            tp += 1
            errors.append(d - truth[best])
    fp, fn = len(detected) - tp, len(truth) - tp
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "mean_abs_timing_ms": 1000 * float(np.mean(np.abs(errors))) if errors else float("nan")}


def eye_state_report(events, closed, duration: float, grid: float = 0.05,
                     transition_tol: float = 1.5) -> dict:
    """Accuracy of the eyes-closed state over time, ignoring `transition_tol`
    seconds after each true transition, plus per-transition latencies."""
    state_events = sorted((e for e in events if e.kind in ("eyes_closed", "eyes_open")),
                          key=lambda e: e.time)
    ts = np.arange(0, duration, grid)
    truth = np.zeros_like(ts, dtype=bool)
    for s, e in closed:
        truth[(ts >= s) & (ts < e)] = True
    pred = np.zeros_like(ts, dtype=bool)
    for ev in state_events:
        pred[ts >= ev.time] = ev.kind == "eyes_closed"
    keep = np.ones_like(ts, dtype=bool)
    for s, e in closed:
        for edge in (s, e):
            keep[(ts >= edge) & (ts < edge + transition_tol)] = False

    lat_on, lat_off = [], []
    for s, e in closed:
        on = [ev.time - s for ev in state_events if ev.kind == "eyes_closed" and s - 0.5 <= ev.time <= s + 3]
        off = [ev.time - e for ev in state_events if ev.kind == "eyes_open" and e - 0.5 <= ev.time <= e + 3]
        lat_on.append(on[0] if on else float("nan"))
        lat_off.append(off[0] if off else float("nan"))
    expected = 2 * len(closed)
    return {"accuracy": float(np.mean(pred[keep] == truth[keep])),
            "onset_latency_s": lat_on, "offset_latency_s": lat_off,
            "n_state_events": len(state_events), "expected_state_events": expected}
