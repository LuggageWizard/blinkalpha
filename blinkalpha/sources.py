"""Where the EEG comes from: the simulator, a CSV recording, or live hardware via BrainFlow.

Every source has `fs`, `ch_names`, `frontal`, `occipital` (row indices) and a
`chunks()` generator yielding arrays of shape (n_channels, n_samples) in µV.
"""
from __future__ import annotations

import time

import numpy as np

from .simulate import simulate, CH_NAMES, FRONTAL, OCCIPITAL


class SimSource:
    def __init__(self, duration: float = 60.0, fs: float = 250.0, seed: int = 0,
                 chunk: float = 0.1, realtime: bool = False, **sim_kwargs):
        self.fs = fs
        self.ch_names = list(CH_NAMES)
        self.frontal, self.occipital = FRONTAL, OCCIPITAL
        self.data, self.truth = simulate(duration, fs, seed, **sim_kwargs)
        self.chunk_n = max(1, int(chunk * fs))
        self.realtime = realtime

    def chunks(self):
        for i in range(0, self.data.shape[1], self.chunk_n):
            if self.realtime:
                time.sleep(self.chunk_n / self.fs)
            yield self.data[:, i:i + self.chunk_n]


class CSVSource:
    """A recording with one column per channel (header row of channel names
    optional). Pick the frontal/occipital columns by name or index."""

    def __init__(self, path: str, fs: float, frontal, occipital,
                 chunk: float = 0.1, realtime: bool = False, delimiter: str = ","):
        with open(path) as f:
            first = f.readline().strip().split(delimiter)
        try:
            [float(x) for x in first]
            header = None
        except ValueError:
            header = [h.strip() for h in first]
        self.data = np.loadtxt(path, delimiter=delimiter, skiprows=1 if header else 0, ndmin=2).T
        self.ch_names = header or [str(i) for i in range(self.data.shape[0])]
        self.fs = fs
        self.frontal = [self._col(c) for c in frontal]
        self.occipital = [self._col(c) for c in occipital]
        self.chunk_n = max(1, int(chunk * fs))
        self.realtime = realtime

    def _col(self, c) -> int:
        if isinstance(c, int) or str(c).isdigit():
            return int(c)
        return self.ch_names.index(c)

    def chunks(self):
        for i in range(0, self.data.shape[1], self.chunk_n):
            if self.realtime:
                time.sleep(self.chunk_n / self.fs)
            yield self.data[:, i:i + self.chunk_n]


# Default electrode placement per board. Indices are positions within that
# board's EEG channels. Override with --frontal / --occipital.
BOARDS = {
    # name: (BoardIds attribute, frontal, occipital, note)
    "cyton":     ("CYTON_BOARD", [0, 1], [6, 7], "OpenBCI default montage: N1P=Fp1, N2P=Fp2, N7P=O1, N8P=O2"),
    "cyton-daisy": ("CYTON_DAISY_BOARD", [0, 1], [6, 7], "Same first 8 as Cyton"),
    "ganglion":  ("GANGLION_NATIVE_BOARD", [0, 1], [2, 3], "Put ch1/ch2 on Fp1/Fp2, ch3/ch4 on O1/O2"),
    "ganglion-dongle": ("GANGLION_BOARD", [0, 1], [2, 3], "Ganglion via the BLED112 dongle (needs --port)"),
    "muse2":     ("MUSE_2_BOARD", [1, 2], [0, 3], "AF7/AF8 for blinks; no occipital sensors, so alpha uses TP9/TP10 (weaker)"),
    "muse-s":    ("MUSE_S_BOARD", [1, 2], [0, 3], "Same layout as Muse 2"),
    "synthetic": ("SYNTHETIC_BOARD", [0, 1], [5, 6], "BrainFlow's fake board — plumbing test only, has no blinks"),
}


class BrainFlowSource:
    def __init__(self, board: str = "synthetic", serial_port: str = "", mac_address: str = "",
                 frontal=None, occipital=None, chunk: float = 0.1, max_seconds: float | None = None):
        from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds

        if board not in BOARDS:
            raise ValueError(f"unknown board {board!r}; choose from {', '.join(BOARDS)}")
        attr, f_def, o_def, self.note = BOARDS[board]
        self.board_id = int(getattr(BoardIds, attr))
        params = BrainFlowInputParams()
        params.serial_port = serial_port
        params.mac_address = mac_address
        BoardShim.disable_board_logger()
        self.shim = BoardShim(self.board_id, params)
        self.fs = BoardShim.get_sampling_rate(self.board_id)
        self.eeg_rows = BoardShim.get_eeg_channels(self.board_id)
        try:
            self.ch_names = BoardShim.get_eeg_names(self.board_id)
        except Exception:
            self.ch_names = [f"ch{i + 1}" for i in range(len(self.eeg_rows))]
        self.frontal = list(frontal) if frontal is not None else f_def
        self.occipital = list(occipital) if occipital is not None else o_def
        self.chunk = chunk
        self.max_seconds = max_seconds

    def chunks(self):
        self.shim.prepare_session()
        try:
            self.shim.start_stream()
            t0 = time.time()
            while self.max_seconds is None or time.time() - t0 < self.max_seconds:
                time.sleep(self.chunk)
                data = self.shim.get_board_data()
                if data.shape[1]:
                    yield data[self.eeg_rows]
        finally:
            try:
                self.shim.stop_stream()
            except Exception:
                pass
            self.shim.release_session()
