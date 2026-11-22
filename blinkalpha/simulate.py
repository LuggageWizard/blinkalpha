"""Synthetic 4-channel EEG (Fp1, Fp2, O1, O2) with known blinks and eyes-closed periods.

Not a physiological model — just realistic enough to exercise the detectors:
1/f background noise, mains hum, slow electrode drift, weak alpha with eyes
open, strong ~10 Hz alpha over the occipital channels with eyes closed, blinks
of 100–250 µV on the frontal channels (sometimes in quick pairs), and optional
slow motion artifacts that should *not* count as blinks.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

CH_NAMES = ("Fp1", "Fp2", "O1", "O2")
FRONTAL, OCCIPITAL = [0, 1], [2, 3]


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    x = np.fft.irfft(spec / np.sqrt(f), n)
    return (x - x.mean()) / x.std()


def _smooth_noise(n: int, fs: float, cutoff: float, rng) -> np.ndarray:
    sos = signal.butter(2, cutoff, fs=fs, output="sos")
    x = signal.sosfiltfilt(sos, rng.standard_normal(n))
    return x / (x.std() + 1e-12)


def _blink_shape(fs: float, dur: float) -> np.ndarray:
    """Quick rise, slower fall — roughly what a blink looks like at Fp1."""
    rise, fall = int(dur * 0.4 * fs), int(dur * 0.6 * fs)
    up = np.sin(np.linspace(0, np.pi / 2, rise, endpoint=False)) ** 2
    down = np.cos(np.linspace(0, np.pi / 2, fall)) ** 2
    return np.concatenate([up, down])


def simulate(duration: float = 60.0, fs: float = 250.0, seed: int = 0,
             closed=None, n_artifacts: int = 0, double_blink_prob: float = 0.12,
             noise_uv: float = 8.0, alpha_open_uv: float = 2.5, alpha_closed_uv: float = 15.0,
             line_freq: float = 60.0, drift_uv: float = 20.0, dc_offset_uv: float = 0.0):
    """Returns (data, truth). data is (4, n) in µV; truth is a dict with
    'blinks' (peak times, s), 'closed' (list of (start, end)), 'artifacts' (times)."""
    rng = np.random.default_rng(seed)
    n = int(round(duration * fs))
    t = np.arange(n) / fs
    if closed is None:
        closed = [(round(0.2 * duration, 2), round(0.35 * duration, 2)),
                  (round(0.6 * duration, 2), round(0.75 * duration, 2))]
    closed = [tuple(map(float, c)) for c in closed]

    # background: independent + shared 1/f noise, mains hum, drift on the frontal pair
    data = np.stack([noise_uv * pink_noise(n, rng) for _ in CH_NAMES])
    data += 0.5 * noise_uv * pink_noise(n, rng)
    data += 3.0 * np.sin(2 * np.pi * line_freq * t + rng.uniform(0, 2 * np.pi))
    data[FRONTAL] += drift_uv * _smooth_noise(n, fs, 0.2, rng)
    data += dc_offset_uv            # e.g. OpenBCI's large electrode offsets

    # alpha: amplitude ramps between open and closed levels over ~0.3 s
    level = np.full(n, alpha_open_uv)
    for s, e in closed:
        level[(t >= s) & (t < e)] = alpha_closed_uv
    ramp = int(0.3 * fs)
    level = np.convolve(level, np.ones(ramp) / ramp, mode="same")
    freq = rng.uniform(9.5, 10.5) + 0.3 * _smooth_noise(n, fs, 0.5, rng)
    phase = 2 * np.pi * np.cumsum(freq) / fs
    wax = 1.0 + 0.3 * _smooth_noise(n, fs, 0.7, rng)
    alpha = level * wax
    for ch, w, ph in [(0, 0.15, 0.0), (1, 0.15, 0.3), (2, 1.0, 0.0), (3, 0.9, 0.4)]:
        data[ch] += w * alpha * np.sin(phase + ph)

    def is_open(x, margin):
        if x < margin or x > duration - margin:
            return False
        return all(not (s - margin <= x <= e + margin) for s, e in closed)

    # motion artifacts: long, big frontal swings
    artifacts = []
    tries = 0
    while len(artifacts) < n_artifacts and tries < 1000:
        tries += 1
        a = rng.uniform(3, duration - 3)
        if is_open(a, 1.5) and all(abs(a - b) > 4 for b in artifacts):
            artifacts.append(float(a))
    for a in artifacts:
        bump = _blink_shape(fs, 1.4) * rng.uniform(250, 400)
        i = int(a * fs) - len(bump) // 2
        data[FRONTAL, i:i + len(bump)] += bump

    # blinks while eyes are open, avoiding artifacts
    blinks = []
    x = 2.0 + rng.uniform(0, 1)
    while x < duration - 1:
        if is_open(x, 0.8) and all(abs(x - a) > 1.8 for a in artifacts):
            blinks.append(x)
            if rng.random() < double_blink_prob and is_open(x + 0.45, 0.8):
                blinks.append(x + 0.45)
                x += 0.45
        x += 1.5 + rng.exponential(2.0)
    for b in blinks:
        shape = _blink_shape(fs, rng.uniform(0.2, 0.4))
        amp = rng.uniform(100, 250)
        peak = int(len(shape) * 0.4)
        i = int(round(b * fs)) - peak
        data[0, i:i + len(shape)] += amp * shape
        data[1, i:i + len(shape)] += amp * rng.uniform(0.9, 1.1) * shape
        data[OCCIPITAL, i:i + len(shape)] += 0.03 * amp * shape

    truth = {"blinks": np.array(blinks), "closed": closed, "artifacts": artifacts,
             "fs": fs, "duration": duration}
    return data, truth
