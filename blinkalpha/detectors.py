"""Streaming blink and alpha-wave detectors.

Everything here works on chunks of shape (n_channels, n_samples) in microvolts,
in whatever size the hardware hands you. Results don't depend on chunk size:
filters carry their state between chunks, and thresholds / alpha estimates are
recomputed on a fixed sample grid rather than once per chunk.
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, asdict

import numpy as np
from scipy import signal


@dataclass
class Event:
    kind: str          # "blink", "artifact", "eyes_closed", "eyes_open"
    time: float        # seconds since the stream started. Blinks: time of the peak
                       # (reported ~0.5 s later, after the artifact check).
                       # Eye state: when the alpha ratio first crossed the
                       # threshold (reported min_dwell later).
    value: float       # blink/artifact: peak amplitude (µV); eye state: alpha ratio
    duration: float = 0.0

    def __str__(self) -> str:
        if self.kind == "blink":
            return f"[{self.time:8.2f}s] BLINK        amp={self.value:6.0f} µV  dur={self.duration*1000:4.0f} ms"
        if self.kind == "artifact":
            return f"[{self.time:8.2f}s] (artifact)   amp={self.value:6.0f} µV  dur={self.duration*1000:4.0f} ms  — ignored"
        label = "EYES CLOSED" if self.kind == "eyes_closed" else "EYES OPEN  "
        return f"[{self.time:8.2f}s] {label}  alpha ratio={self.value:.2f}"


def _robust_sigma(x: np.ndarray) -> float:
    """Noise level that ignores the occasional blink (MAD scaled to σ)."""
    if x.size == 0:
        return 0.0
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


class BlinkDetector:
    """Finds blinks as short, large deflections on the frontal channels (Fp1/Fp2).

    Pipeline: 0.5–10 Hz band-pass → average the frontal channels → rectify →
    adaptive threshold (k × robust noise σ over the last few seconds, never
    below `min_amp`) → a blink is an excursion lasting min_dur–max_dur seconds.
    Longer or huger excursions are reported as "artifact" (head movement,
    cable tug, electrode pop) instead of blinks.

    The high-pass that removes drift also turns one slow artifact into a chain
    of shorter lobes, and the first lobe looks like a blink. Two things sort
    that out. Every filtered blink is followed by an opposite-sign rebound that
    is smaller than the blink (≤ ~0.75× for blinks up to 0.4 s), whereas an
    artifact's second lobe is as big or bigger (~1.2×). So a blink candidate
    is held for `confirm_delay` seconds and dropped as an artifact if a rebound
    ≥ `rebound_ratio` × its peak, or an over-long excursion, shows up in that
    time. Detection pauses for `post_artifact` seconds afterwards. Set
    confirm_delay=0 for the lowest latency (more false blinks around movement).
    """

    def __init__(self, fs: float, band=(0.5, 10.0), k: float = 5.0,
                 min_amp: float = 50.0, max_amp: float = 1000.0,
                 min_dur: float = 0.05, max_dur: float = 0.6,
                 refractory: float = 0.25, release: float = 0.5,
                 confirm_delay: float = 0.35, post_artifact: float = 1.0,
                 undershoot_window: float = 0.5, rebound_ratio: float = 1.0,
                 stats_window: float = 10.0, update_every: float = 0.25,
                 warmup: float = 2.0):
        self.fs = float(fs)
        self.sos = signal.butter(2, band, btype="bandpass", fs=self.fs, output="sos")
        self.k, self.min_amp, self.max_amp = k, min_amp, max_amp
        self.min_len = int(round(min_dur * fs))
        self.max_len = int(round(max_dur * fs))
        self.refractory = int(round(refractory * fs))
        self.release = release
        self.confirm_n = int(round(confirm_delay * fs))
        self.post_artifact_n = int(round(post_artifact * fs))
        self.undershoot_n = int(round(undershoot_window * fs))
        self.rebound_ratio = rebound_ratio
        self.stats_n = int(stats_window * fs)
        self.update_n = max(1, int(round(update_every * fs)))
        self.warmup_n = int(warmup * fs)

        self.threshold = min_amp
        self.n = 0                       # samples seen so far
        self._zi = None
        self._hist = np.zeros(0)         # recent filtered signal, for noise stats
        self._in_event = False
        self._ev_start = self._ev_peak_idx = 0
        self._ev_peak = 0.0
        self._ev_sign = 1.0
        self._last_cand_peak = -10 ** 9  # most recent accepted blink candidate
        self._last_cand_end = -10 ** 9
        self._last_cand_sign = 0.0
        self._suppress_until = -1
        self._pending: list[tuple[int, Event]] = []   # (end sample, event)
        self.last_filtered = np.zeros(0)  # handy for plotting

    def process(self, x: np.ndarray) -> list[Event]:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1] == 0:
            return []
        if self._zi is None:
            # Start the filter in steady state for the first sample so a big
            # DC offset (OpenBCI sits at tens of thousands of µV) doesn't ring.
            base = signal.sosfilt_zi(self.sos)
            self._zi = base[:, None, :] * x[:, 0][None, :, None]   # (sections, ch, 2)
        filt, self._zi = signal.sosfilt(self.sos, x, axis=-1, zi=self._zi)
        y = filt.mean(axis=0)
        self.last_filtered = y

        full = np.concatenate([self._hist, y])
        h = len(self._hist)
        events: list[Event] = []
        for j, v in enumerate(y):
            g = self.n + j
            if g >= self.warmup_n and (g - self.warmup_n) % self.update_n == 0:
                idx = h + j
                seg = full[max(0, idx - self.stats_n):idx]
                self.threshold = max(self.min_amp, self.k * _robust_sigma(seg))
            if g < self.warmup_n:
                continue
            a = abs(v)
            if not self._in_event:
                if a > self.threshold:
                    self._in_event = True
                    self._ev_start, self._ev_peak, self._ev_peak_idx = g, a, g
                    self._ev_sign = 1.0 if v >= 0 else -1.0
            else:
                if a > self._ev_peak:
                    self._ev_peak, self._ev_peak_idx = a, g
                    self._ev_sign = 1.0 if v >= 0 else -1.0
                if a < self.threshold * self.release:
                    self._in_event = False
                    ev = self._classify(g)
                    if ev is not None:
                        events.append(ev)
            events.extend(self._release_pending(g))

        self.n += len(y)
        self._hist = full[-self.stats_n:]
        return events

    def _release_pending(self, g: int) -> list[Event]:
        out = []
        while self._pending:
            end, ev = self._pending[0]
            if g < end + self.confirm_n:
                break
            # an excursion that began inside the hold window might still turn
            # out to be an artifact — wait for it to finish
            if self._in_event and self._ev_start <= end + self.confirm_n:
                break
            out.append(ev)
            self._pending.pop(0)
        return out

    def _classify(self, end: int) -> Event | None:
        start = self._ev_start
        length = end - start
        dur = length / self.fs
        t, peak = self._ev_peak_idx / self.fs, self._ev_peak
        rebound = (self._ev_sign != self._last_cand_sign
                   and start - self._last_cand_end < self.undershoot_n)
        # compare against the biggest held blink: in a quick double blink the
        # second one rides on the first's rebound and comes out smaller
        big_rebound = (rebound and self._pending
                       and peak >= self.rebound_ratio * max(ev.value for _, ev in self._pending))
        if length > self.max_len or peak > self.max_amp or big_rebound:
            # blink candidates just before this were probably its first lobe
            self._pending = [(e, ev) for e, ev in self._pending if start > e + self.confirm_n]
            continuing = start < self._suppress_until   # same disturbance as the last one
            self._suppress_until = end + self.post_artifact_n
            return None if continuing else Event("artifact", t, peak, dur)
        if length < self.min_len or start < self._suppress_until:
            return None
        if rebound:
            return None                      # ordinary rebound after a blink
        if self._ev_peak_idx - self._last_cand_peak < self.refractory:
            return None
        self._last_cand_peak, self._last_cand_end = self._ev_peak_idx, end
        self._last_cand_sign = self._ev_sign
        self._pending.append((end, Event("blink", t, peak, dur)))
        return None


class AlphaDetector:
    """Tracks eyes open/closed from occipital alpha (8–12 Hz).

    Every `step` seconds it takes the last `window` seconds, estimates the power
    spectrum (Welch), and computes the *alpha ratio* = alpha power / 2–30 Hz
    power, averaged over the occipital channels. Closing your eyes makes alpha
    jump (the Berger effect), so the ratio is switched with hysteresis:
    above `on_threshold` → eyes closed, below `off_threshold` → eyes open,
    each needing to hold for `min_dwell` seconds.

    The default thresholds are a reasonable starting point; real heads vary a
    lot, so run `calibrate()` (or `blinkalpha calibrate`) for your own.

    `history` keeps the last `history_seconds` of (time, alpha ratio) pairs, for plotting.
    """

    def __init__(self, fs: float, window: float = 1.5, step: float = 0.25,
                 alpha_band=(8.0, 12.0), ref_band=(2.0, 30.0),
                 on_threshold: float = 0.50, off_threshold: float = 0.38,
                 min_dwell: float = 0.5, history_seconds: float = 600.0):
        if off_threshold >= on_threshold:
            raise ValueError("off_threshold must be below on_threshold")
        self.fs = float(fs)
        self.win_n = int(round(window * fs))
        self.step_n = max(1, int(round(step * fs)))
        self.alpha_band, self.ref_band = alpha_band, ref_band
        self.on_threshold, self.off_threshold = on_threshold, off_threshold
        self.confirm = max(1, int(round(min_dwell / step)))

        self.n = 0
        self.eyes_closed = False
        self.ratio = float("nan")
        self.history: deque[tuple[float, float]] = deque(maxlen=max(1, int(round(history_seconds / step))))   # (time, ratio)
        self._tail = None
        self._run = 0
        self._run_start = 0.0

    def alpha_ratio(self, win: np.ndarray) -> float:
        """Alpha ratio of one window, shape (n_channels, n_samples)."""
        nper = min(win.shape[-1], int(self.fs))
        f, p = signal.welch(win, fs=self.fs, nperseg=nper, noverlap=nper // 2,
                            detrend="linear", axis=-1)
        a = (f >= self.alpha_band[0]) & (f <= self.alpha_band[1])
        r = (f >= self.ref_band[0]) & (f <= self.ref_band[1])
        ratios = p[..., a].sum(axis=-1) / np.maximum(p[..., r].sum(axis=-1), 1e-12)
        return float(np.mean(ratios))

    def process(self, x: np.ndarray) -> list[Event]:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        n_new = x.shape[1]
        if n_new == 0:
            return []
        full = x if self._tail is None else np.concatenate([self._tail, x], axis=1)
        start_g = self.n + n_new - full.shape[1]          # global index of full[:, 0]
        events: list[Event] = []

        # every step boundary b in (n, n + n_new] that has a full window behind it
        first = (self.n // self.step_n + 1) * self.step_n
        for b in range(first, self.n + n_new + 1, self.step_n):
            if b < self.win_n:
                continue
            end = b - start_g
            ratio = self.alpha_ratio(full[:, end - self.win_n:end])
            t = b / self.fs
            self.ratio = ratio
            self.history.append((t, ratio))
            ev = self._update_state(t, ratio)
            if ev is not None:
                events.append(ev)

        self.n += n_new
        self._tail = full[:, -self.win_n:]
        return events

    def _update_state(self, t: float, ratio: float) -> Event | None:
        wants_flip = (ratio > self.on_threshold) if not self.eyes_closed else (ratio < self.off_threshold)
        if not wants_flip:
            self._run = 0
            return None
        if self._run == 0:
            self._run_start = t
        self._run += 1
        if self._run < self.confirm:
            return None
        self._run = 0
        self.eyes_closed = not self.eyes_closed
        kind = "eyes_closed" if self.eyes_closed else "eyes_open"
        return Event(kind, self._run_start, ratio)

    # ---- calibration -----------------------------------------------------
    def window_ratios(self, data: np.ndarray) -> np.ndarray:
        data = np.atleast_2d(data)
        ends = range(self.win_n, data.shape[1] + 1, self.step_n)
        return np.array([self.alpha_ratio(data[:, e - self.win_n:e]) for e in ends])

    def calibrate(self, eyes_open: np.ndarray, eyes_closed: np.ndarray,
                  skip: float = 2.0) -> dict:
        """Set thresholds from a recording with eyes open and one with eyes closed.

        The first `skip` seconds of each are dropped (people take a moment to
        settle). Thresholds land at 60 % / 40 % of the way from the open median
        to the closed median.
        """
        s = int(skip * self.fs)
        o = float(np.median(self.window_ratios(eyes_open[:, s:])))
        c = float(np.median(self.window_ratios(eyes_closed[:, s:])))
        if not c > o * 1.25:
            raise ValueError(
                f"Eyes-closed alpha ratio ({c:.2f}) isn't clearly above eyes-open ({o:.2f}). "
                "Check the occipital electrodes' contact and that they're over O1/O2, then try again.")
        self.on_threshold = o + 0.6 * (c - o)
        self.off_threshold = o + 0.4 * (c - o)
        return {"open_ratio": o, "closed_ratio": c,
                "on_threshold": self.on_threshold, "off_threshold": self.off_threshold}

    def save_calibration(self, path: str, info: dict | None = None) -> None:
        info = dict(info or {}, on_threshold=self.on_threshold, off_threshold=self.off_threshold)
        with open(path, "w") as f:
            json.dump(info, f, indent=2)

    def load_calibration(self, path: str) -> None:
        with open(path) as f:
            info = json.load(f)
        self.on_threshold = float(info["on_threshold"])
        self.off_threshold = float(info["off_threshold"])


class EyeStateMonitor:
    """Both detectors together, fed the full multichannel stream.

    `frontal` and `occipital` are row indices into each chunk.
    """

    def __init__(self, fs: float, frontal, occipital,
                 blink_kwargs: dict | None = None, alpha_kwargs: dict | None = None):
        self.fs = fs
        self.frontal, self.occipital = list(frontal), list(occipital)
        self.blink = BlinkDetector(fs, **(blink_kwargs or {}))
        self.alpha = AlphaDetector(fs, **(alpha_kwargs or {}))

    @property
    def eyes_closed(self) -> bool:
        return self.alpha.eyes_closed

    def process(self, chunk: np.ndarray) -> list[Event]:
        chunk = np.atleast_2d(chunk)
        events = self.blink.process(chunk[self.frontal]) + self.alpha.process(chunk[self.occipital])
        return sorted(events, key=lambda e: e.time)


def events_to_rows(events) -> list[dict]:
    return [asdict(e) for e in events]
