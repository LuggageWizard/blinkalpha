"""Command line: `python -m blinkalpha {run,calibrate,demo} ...`"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time

import numpy as np

from .detectors import EyeStateMonitor, AlphaDetector
from .sources import SimSource, CSVSource, BrainFlowSource, BOARDS


def _ints(s):
    return [int(x) if x.strip().isdigit() else x.strip() for x in s.split(",")] if s else None


def add_source_args(p):
    p.add_argument("--source", choices=["sim", "csv", "brainflow"], default="sim")
    p.add_argument("--board", choices=list(BOARDS), default="cyton", help="BrainFlow board")
    p.add_argument("--port", default="", help="serial port, e.g. /dev/ttyUSB0 or COM3 (Cyton, Ganglion dongle)")
    p.add_argument("--mac", default="", help="MAC address (optional, Bluetooth boards)")
    p.add_argument("--file", help="CSV file for --source csv")
    p.add_argument("--fs", type=float, default=250.0, help="sampling rate for --source csv")
    p.add_argument("--frontal", type=_ints, help="frontal channels (indices or CSV names), e.g. 0,1 or Fp1,Fp2")
    p.add_argument("--occipital", type=_ints, help="occipital channels, e.g. 6,7 or O1,O2")
    p.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    p.add_argument("--seed", type=int, default=0, help="simulator seed")
    p.add_argument("--realtime", action="store_true", help="play sim/CSV at real speed")


def make_source(a, duration=None):
    if a.source == "sim":
        return SimSource(duration or a.seconds or 60.0, seed=a.seed, realtime=a.realtime, n_artifacts=2)
    if a.source == "csv":
        if not a.file or not a.frontal or not a.occipital:
            sys.exit("--source csv needs --file, --frontal and --occipital")
        return CSVSource(a.file, a.fs, a.frontal, a.occipital, realtime=a.realtime)
    return BrainFlowSource(a.board, a.port, a.mac, a.frontal, a.occipital,
                           max_seconds=duration or a.seconds)


def cmd_run(a):
    src = make_source(a)
    m = EyeStateMonitor(src.fs, src.frontal, src.occipital)
    if a.calibration:
        m.alpha.load_calibration(a.calibration)
    names = src.ch_names
    print(f"fs={src.fs:g} Hz · blinks from {[names[i] for i in src.frontal]} · "
          f"alpha from {[names[i] for i in src.occipital]}")
    print(f"alpha thresholds: close > {m.alpha.on_threshold:.2f}, open < {m.alpha.off_threshold:.2f}"
          + ("" if a.calibration else "  (defaults — run `calibrate` for yours)"))
    print("Ctrl-C to stop.\n")
    live = None
    if a.plot:
        from .plot import LivePlot
        live = LivePlot(m, src.fs)
    log = open(a.log, "w", newline="") if a.log else None
    writer = csv.writer(log) if log else None
    if writer:
        writer.writerow(["kind", "time_s", "value", "duration_s"])
    counts = {"blink": 0, "artifact": 0}
    t0 = time.time()
    try:
        for chunk in src.chunks():
            events = m.process(chunk)
            for e in events:
                if e.kind in counts:
                    counts[e.kind] += 1
                if e.kind == "artifact" and a.quiet_artifacts:
                    continue
                print(e, flush=True)
                if writer:
                    writer.writerow([e.kind, f"{e.time:.3f}", f"{e.value:.3f}", f"{e.duration:.3f}"])
                if e.kind == "blink" and a.on_blink:
                    subprocess.Popen(a.on_blink, shell=True)
                if e.kind in ("eyes_closed", "eyes_open") and a.on_eyes:
                    subprocess.Popen(a.on_eyes.replace("{state}", e.kind), shell=True)
            if live:
                live.update(chunk, events)
    except KeyboardInterrupt:
        pass
    finally:
        if log:
            log.close()
    print(f"\n{counts['blink']} blinks, {counts['artifact']} artifacts ignored, "
          f"{m.blink.n / src.fs:.1f} s of data in {time.time() - t0:.1f} s.")


def _collect(src_iter, n):
    parts, got = [], 0
    for chunk in src_iter:
        parts.append(chunk)
        got += chunk.shape[1]
        if got >= n:
            break
    return np.concatenate(parts, axis=1)[:, :n]


def cmd_calibrate(a):
    secs = a.duration
    if a.source == "sim":
        from .simulate import simulate, OCCIPITAL
        d_open, _ = simulate(secs, seed=a.seed, closed=[])
        d_closed, _ = simulate(secs, seed=a.seed + 1, closed=[(0, secs)])
        fs, occ = 250.0, OCCIPITAL
        eyes_open, eyes_closed = d_open[occ], d_closed[occ]
    else:
        src = make_source(a, duration=2 * secs + 30)
        fs, occ = src.fs, src.occipital
        it = src.chunks()
        input(f"Sit still, relax, eyes OPEN looking at one spot for {secs:g} s. Press Enter to start...")
        eyes_open = _collect(it, int(secs * fs))[occ]
        print("\a  Now CLOSE your eyes and stay relaxed until you hear the next beep.")
        _collect(it, int(1.0 * fs))                                 # time to react
        eyes_closed = _collect(it, int(secs * fs))[occ]
        print("\a  Done — you can open your eyes.")
        it.close()
    det = AlphaDetector(fs)
    try:
        info = det.calibrate(eyes_open, eyes_closed)
    except ValueError as err:
        sys.exit(f"Calibration failed: {err}")
    det.save_calibration(a.out, info)
    print(f"eyes-open alpha ratio  {info['open_ratio']:.2f}\n"
          f"eyes-closed alpha ratio {info['closed_ratio']:.2f}\n"
          f"thresholds: close > {info['on_threshold']:.2f}, open < {info['off_threshold']:.2f}\n"
          f"saved to {a.out} — use it with: run --calibration {a.out}")


def cmd_demo(a):
    from .simulate import simulate, FRONTAL, OCCIPITAL
    from .evaluate import match_blinks, eye_state_report
    from .plot import demo_figure
    fs = 250.0
    data, truth = simulate(a.seconds, fs, a.seed, n_artifacts=a.artifacts)
    m = EyeStateMonitor(fs, FRONTAL, OCCIPITAL)
    events = []
    step = int(0.1 * fs)
    for i in range(0, data.shape[1], step):
        events += m.process(data[:, i:i + step])
    b = match_blinks([e.time for e in events if e.kind == "blink"], truth["blinks"])
    s = eye_state_report(events, truth["closed"], a.seconds)
    lat_on = np.nanmean(s["onset_latency_s"]); lat_off = np.nanmean(s["offset_latency_s"])
    summary = (f"blinks: {b['tp']}/{len(truth['blinks'])} found, {b['fp']} false · "
               f"eyes-closed state {100 * s['accuracy']:.1f}% right · "
               f"latency close {lat_on:.2f} s / open {lat_off:.2f} s")
    print(summary)
    demo_figure(data, truth, events, m, fs, FRONTAL, OCCIPITAL, a.out,
                title=f"Simulated EEG, seed {a.seed} — {summary}")
    print(f"figure saved to {a.out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="blinkalpha", description="EEG blink + alpha (eyes closed) detector")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="detect blinks and eyes open/closed from a stream")
    add_source_args(r)
    r.add_argument("--calibration", help="JSON from `calibrate`")
    r.add_argument("--plot", action="store_true", help="live scrolling plot")
    r.add_argument("--log", help="write events to this CSV")
    r.add_argument("--on-blink", help="shell command to run on every blink")
    r.add_argument("--on-eyes", help="shell command on eye-state change; {state} is replaced")
    r.add_argument("--quiet-artifacts", action="store_true", help="don't print rejected artifacts")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("calibrate", help="measure your eyes-open vs eyes-closed alpha")
    add_source_args(c)
    c.add_argument("--duration", type=float, default=20.0, help="seconds per condition")
    c.add_argument("--out", default="calibration.json")
    c.set_defaults(func=cmd_calibrate)

    d = sub.add_parser("demo", help="score the detectors on simulated EEG and save a figure")
    d.add_argument("--seconds", type=float, default=60.0)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--artifacts", type=int, default=2)
    d.add_argument("--out", default="demo.png")
    d.set_defaults(func=cmd_demo)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
