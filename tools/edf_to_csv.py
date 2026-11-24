"""Turn EDF recordings (the format PhysioNet and many EEG labs use) into a CSV
that blinkalpha can read.

Example, PhysioNet EEG Motor Movement/Imagery dataset, subject 1:
    python3 tools/edf_to_csv.py S001R01.edf S001R02.edf -o s001.csv --calibrate cal.json

Several files are joined end to end, in the order given (R01 = eyes open,
R02 = eyes closed, so the result is 1 minute open then 1 minute closed).
"""
import argparse
import os
import sys

import numpy as np

# let this script import blinkalpha from the repo folder one level up
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

WANTED = ["Fp1", "Fp2", "O1", "O2"]


def clean(name: str) -> str:
    # PhysioNet pads names with dots ("Fp1.", "O1..") and some files use "EEG Fp1-REF"
    n = name.replace(".", "").strip()
    for prefix in ("EEG ", "eeg "):
        if n.startswith(prefix):
            n = n[len(prefix):]
    return n.split("-")[0].strip().lower()


def load(path: str):
    import mne
    raw = mne.io.read_raw_edf(path, preload=True, verbose="error")
    lookup = {clean(ch): ch for ch in raw.ch_names}
    missing = [w for w in WANTED if w.lower() not in lookup]
    if missing:
        sys.exit(f"{path}: couldn't find channels {missing}. Channels in the file: {raw.ch_names}")
    picks = [lookup[w.lower()] for w in WANTED]
    data = raw.get_data(picks=picks) * 1e6          # MNE gives volts; blinkalpha wants µV
    return data, raw.info["sfreq"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("edf", nargs="+", help="EDF file(s), joined in this order")
    p.add_argument("-o", "--out", required=True, help="CSV file to write")
    p.add_argument("--calibrate", metavar="JSON",
                   help="with exactly two files (eyes open, then eyes closed): also save alpha thresholds")
    a = p.parse_args()

    parts, rates = [], set()
    for path in a.edf:
        d, fs = load(path)
        parts.append(d)
        rates.add(fs)
        print(f"{path}: {d.shape[1] / fs:.1f} s at {fs:g} Hz")
    if len(rates) > 1:
        sys.exit(f"files have different sampling rates: {sorted(rates)}")
    fs = rates.pop()
    data = np.concatenate(parts, axis=1)
    np.savetxt(a.out, data.T, delimiter=",", header=",".join(WANTED), comments="", fmt="%.3f")
    print(f"wrote {a.out}: {data.shape[1] / fs:.1f} s, channels {', '.join(WANTED)}")

    if a.calibrate:
        if len(parts) != 2:
            sys.exit("--calibrate needs exactly two files: eyes open, then eyes closed")
        from blinkalpha.detectors import AlphaDetector
        det = AlphaDetector(fs)
        try:
            info = det.calibrate(parts[0][2:], parts[1][2:])     # rows 2,3 = O1, O2
        except ValueError as err:
            sys.exit(f"calibration failed: {err}")
        det.save_calibration(a.calibrate, info)
        print(f"alpha ratio eyes open {info['open_ratio']:.2f}, eyes closed {info['closed_ratio']:.2f} "
              f"-> saved thresholds to {a.calibrate}")

    print(f"\nnext: python3 -m blinkalpha run --source csv --file {a.out} --fs {fs:g} "
          f"--frontal Fp1,Fp2 --occipital O1,O2" + (f" --calibration {a.calibrate}" if a.calibrate else ""))


if __name__ == "__main__":
    main()
