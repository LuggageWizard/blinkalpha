"""Plots: a scrolling live view, and a static figure for the offline demo."""
from __future__ import annotations

import numpy as np
from scipy import signal

SURFACE = "#fcfcfb"
INK, INK2, GRID = "#2b2b29", "#6b6a64", "#e4e3de"
TRUE_C, DET_C, CLOSED_C = "#2a78d6", "#eb6834", "#1baf7a"   # palette slots 1–3


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.label.set_color(INK2)
    ax.grid(axis="y", color=GRID, lw=0.6)


def _display_filter(fs, x):
    sos = signal.butter(2, (1, 30), btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def demo_figure(data, truth, events, monitor, fs, frontal, occipital, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(data.shape[1]) / fs
    sos = monitor.blink.sos
    front = signal.sosfilt(sos, data[frontal] - data[frontal, :1], axis=-1).mean(0)
    occ = _display_filter(fs, data[occipital[0]])

    fig, axes = plt.subplots(3, 1, figsize=(13, 7.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 1, 1]})
    fig.patch.set_facecolor(SURFACE)
    for ax in axes:
        _style(ax)
        for s, e in truth["closed"]:
            ax.axvspan(s, e, color=CLOSED_C, alpha=0.10, lw=0)

    ax = axes[0]
    ax.plot(t, front, color=INK, lw=0.7)
    top = max(np.percentile(np.abs(front), 99.9), 120) * 1.15
    blinks = [e for e in events if e.kind == "blink"]
    arts = [e for e in events if e.kind == "artifact"]
    ax.vlines(truth["blinks"], top * 0.93, top * 1.08, color=TRUE_C, lw=2, label="true blink")
    ax.scatter([e.time for e in blinks], [top * 0.82] * len(blinks), s=40, color=DET_C,
               edgecolor=SURFACE, lw=1.5, zorder=3, label="detected blink")
    if truth.get("artifacts"):
        ax.vlines(truth["artifacts"], top * 0.93, top * 1.08, color=INK2, lw=2, ls=":", label="true motion artifact")
    if arts:
        ax.scatter([e.time for e in arts], [top * 0.82] * len(arts), marker="x", s=40,
                   color=INK2, zorder=3, label="rejected as artifact")
    ax.set_ylim(-top * 0.8, top * 1.12)
    ax.set_ylabel("Fp1/Fp2, 0.5–10 Hz (µV)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=8, frameon=False, labelcolor=INK)

    ax = axes[1]
    ax.plot(t, occ, color=INK, lw=0.5)
    ax.set_ylabel("O1, 1–30 Hz (µV)")

    ax = axes[2]
    h = np.array(monitor.alpha.history)
    ax.plot(h[:, 0], h[:, 1], color=TRUE_C, lw=2, label="alpha ratio")
    ax.axhline(monitor.alpha.on_threshold, color=INK2, lw=1, ls="--")
    ax.axhline(monitor.alpha.off_threshold, color=INK2, lw=1, ls=":")
    ax.text(t[-1], monitor.alpha.on_threshold, " close", va="center", fontsize=8, color=INK2)
    ax.text(t[-1], monitor.alpha.off_threshold, " open", va="center", fontsize=8, color=INK2)
    state = [e for e in events if e.kind in ("eyes_closed", "eyes_open")]
    on = None
    for e in state:
        if e.kind == "eyes_closed":
            on = e.time
        elif on is not None:
            ax.hlines(-0.04, on, e.time, color=DET_C, lw=5)
            on = None
    if on is not None:
        ax.hlines(-0.04, on, t[-1], color=DET_C, lw=5)
    ax.set_ylim(-0.1, 1.0)
    ax.set_ylabel("alpha / 2–30 Hz power")
    ax.set_xlabel("time (s)", color=INK2)
    ax.set_title("green band = eyes actually closed · orange bar = detected eyes closed",
                 loc="left", fontsize=8, color=INK2)
    ax.set_xlim(0, t[-1])
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


class LivePlot:
    """Scrolling window: frontal trace with blink marks, occipital trace, alpha ratio."""

    def __init__(self, monitor, fs, seconds: float = 10.0):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.m, self.fs = monitor, fs
        self.n = int(seconds * fs)
        self.front = np.zeros(self.n)
        self.occ = np.zeros(self.n)
        self.t_end = 0.0
        self.blinks: list[float] = []
        self.occ_sos = signal.butter(2, (1, 30), btype="bandpass", fs=fs, output="sos")
        self.occ_zi = None
        plt.ion()
        self.fig, self.ax = plt.subplots(3, 1, figsize=(11, 6.5))
        self.fig.patch.set_facecolor(SURFACE)
        for a in self.ax:
            _style(a)
        x = np.linspace(-seconds, 0, self.n)
        (self.l_front,) = self.ax[0].plot(x, self.front, color=INK, lw=0.8)
        (self.l_thr,) = self.ax[0].plot([-seconds, 0], [0, 0], color=INK2, lw=1, ls="--")
        self.sc = self.ax[0].scatter([], [], s=50, color=DET_C, zorder=3)
        (self.l_occ,) = self.ax[1].plot(x, self.occ, color=INK, lw=0.6)
        (self.l_ratio,) = self.ax[2].plot([], [], color=TRUE_C, lw=2)
        self.ax[2].axhline(monitor.alpha.on_threshold, color=INK2, ls="--", lw=1)
        self.ax[2].axhline(monitor.alpha.off_threshold, color=INK2, ls=":", lw=1)
        self.ax[0].set_ylabel("frontal (µV)")
        self.ax[1].set_ylabel("occipital (µV)")
        self.ax[2].set_ylabel("alpha ratio")
        self.ax[2].set_ylim(0, 1)
        for a in self.ax:
            a.set_xlim(-seconds, 0)
        self.status = self.fig.text(0.01, 0.98, "", fontsize=12, color=INK, va="top")
        self.seconds = seconds
        self.fig.tight_layout(rect=(0, 0, 1, 0.95))

    def update(self, chunk, events):
        k = chunk.shape[1]
        f = self.m.blink.last_filtered
        occ_raw = chunk[self.m.occipital[0]]
        if self.occ_zi is None:
            self.occ_zi = signal.sosfilt_zi(self.occ_sos) * occ_raw[0]
        occ, self.occ_zi = signal.sosfilt(self.occ_sos, occ_raw, zi=self.occ_zi)
        self.t_end += k / self.fs
        k = min(k, self.n)
        self.front = np.roll(self.front, -k); self.front[-k:] = f[-k:]
        self.occ = np.roll(self.occ, -k); self.occ[-k:] = occ[-k:]
        self.blinks += [e.time for e in events if e.kind == "blink"]
        self.blinks = [b for b in self.blinks if b > self.t_end - self.seconds]

        self.l_front.set_ydata(self.front)
        thr = self.m.blink.threshold
        self.l_thr.set_ydata([thr, thr])
        lim = max(150, np.abs(self.front).max() * 1.1)
        self.ax[0].set_ylim(-lim, lim)
        self.sc.set_offsets(np.c_[np.array(self.blinks) - self.t_end, np.full(len(self.blinks), lim * 0.85)]
                            if self.blinks else np.empty((0, 2)))
        self.l_occ.set_ydata(self.occ)
        olim = max(30, np.abs(self.occ).max() * 1.1)
        self.ax[1].set_ylim(-olim, olim)
        h = [(tt - self.t_end, r) for tt, r in self.m.alpha.history if tt > self.t_end - self.seconds]
        if h:
            self.l_ratio.set_data(*zip(*h))
        self.status.set_text("EYES CLOSED" if self.m.eyes_closed else "eyes open")
        self.status.set_color(CLOSED_C if self.m.eyes_closed else INK)
        self.fig.canvas.draw_idle()
        self.plt.pause(0.001)
