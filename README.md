# blinkalpha — EEG blink + alpha-wave detector

Real-time detection of **eye blinks** (frontal channels) and **eyes open / closed** (occipital alpha, the Berger effect), from an OpenBCI Cyton/Ganglion, a Muse, a CSV recording, or a built-in simulator with ground truth.

![demo](demo.png)

```
[    2.46s] BLINK        amp=   144 µV  dur= 184 ms
[    3.90s] (artifact)   amp=   178 µV  dur= 708 ms  — ignored
[    6.70s] EYES CLOSED  alpha ratio=0.68
[   12.40s] EYES OPEN    alpha ratio=0.36
```

## Quick start

```bash
pip install -r requirements.txt

python -m blinkalpha demo                 # simulated EEG → scores + demo.png
python -m blinkalpha run --source sim     # stream simulated EEG, print events
python -m blinkalpha run --source sim --realtime --plot   # live scrolling plot
pytest                                    # 10 tests
```

## With a headset

**Electrodes.** Blinks: Fp1 + Fp2 (forehead, above each eye). Alpha: O1 + O2 (back of the head, a few cm either side of the midline, just above the bump at the base of the skull). Reference/bias on the earlobes or mastoids. Good contact on O1/O2 matters most — hair is the enemy; use gel or comb-style electrodes.

| `--board` | Default channels | Notes |
|---|---|---|
| `cyton` | Fp1, Fp2 = 0, 1 · O1, O2 = 6, 7 | OpenBCI's standard montage. Needs `--port` (`/dev/ttyUSB0`, `COM3`, `/dev/cu.usbserial-…`) |
| `cyton-daisy` | same | |
| `ganglion` | ch1/2 frontal, ch3/4 occipital | native Bluetooth |
| `ganglion-dongle` | same | BLED112 dongle, needs `--port` |
| `muse2`, `muse-s` | AF7/AF8 blinks, TP9/TP10 alpha | Muse has no occipital sensors, so alpha is weaker — calibration is a must |
| `synthetic` | — | BrainFlow's fake board: plumbing test only (it has no blinks) |

Override with `--frontal 0,1 --occipital 6,7` (indices into the board's EEG channels).

```bash
# 1. measure your own eyes-open vs eyes-closed alpha (20 s each, guided by prompts + beeps)
python -m blinkalpha calibrate --source brainflow --board cyton --port /dev/ttyUSB0

# 2. run with it
python -m blinkalpha run --source brainflow --board cyton --port /dev/ttyUSB0 \
    --calibration calibration.json --plot --log events.csv
```

**Do the calibration.** The default alpha thresholds (close > 0.50, open < 0.38) are tuned on the simulator. Real heads vary a lot: some people's eyes-closed alpha barely clears 0.4, others hit 0.8. If calibration says alpha doesn't react, it's almost always O1/O2 contact.

**Hooks**, for turning blinks into actions:
```bash
python -m blinkalpha run ... --on-blink "osascript -e 'beep'" --on-eyes "echo {state}"
```

**CSV recordings**: one column per channel, optional header row:
```bash
python -m blinkalpha run --source csv --file rec.csv --fs 250 --frontal Fp1,Fp2 --occipital O1,O2
```

## Try it on real EEG

The [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/) has a 1-minute eyes-open and a 1-minute eyes-closed recording for each of 109 people, with Fp1, Fp2, O1 and O2 at 160 Hz.

```bash
mkdir -p data
curl -L -f -o data/S001R01.edf https://physionet.org/files/eegmmidb/1.0.0/S001/S001R01.edf   # eyes open
curl -L -f -o data/S001R02.edf https://physionet.org/files/eegmmidb/1.0.0/S001/S001R02.edf   # eyes closed

# EDF -> CSV (joins the two minutes) and measures this person's alpha levels
python3 tools/edf_to_csv.py data/S001R01.edf data/S001R02.edf -o data/s001.csv --calibrate data/cal.json

python3 -m blinkalpha run --source csv --file data/s001.csv --fs 160 \
    --frontal Fp1,Fp2 --occipital O1,O2 --calibration data/cal.json --realtime --plot
```

Results for subject 1:
- Alpha ratio goes from 0.17 (eyes open) to 0.68 (eyes closed), a 4× jump.
- EYES CLOSED is flagged at 61.5 s, half a second after the files join at 61.0 s.
- One brief false EYES OPEN at 69 s (back to closed within 0.5 s), probably an eye movement behind closed lids.
- 8 blinks and 3 rejected "artifacts" in the eyes-open minute. Real blinks here are bigger (200–400 µV) than in the simulator, so some of those artifacts may be real blinks; the artifact rule needs tuning on real data.

There's no blink answer key for real data, so judge blinks by eye on the live plot. `data/` is git-ignored.

## How it works

**Blinks** (`BlinkDetector`)
1. Band-pass 0.5–10 Hz (removes drift and the huge OpenBCI DC offset; keeps the blink shape), average Fp1/Fp2, rectify.
2. Adaptive threshold = 5 × the robust noise level (median absolute deviation) over the last 10 s, never below 50 µV.
3. An excursion of 50–600 ms is a blink candidate; longer or > 1000 µV is an **artifact** (head movement, cable tug, electrode pop).
4. *The tricky part:* the high-pass turns one slow movement into a chain of shorter lobes, and the first lobe looks exactly like a blink. A filtered blink is followed by an opposite-sign rebound **smaller** than itself (≤ 0.75× for blinks up to 0.4 s); a movement's second lobe is **as big or bigger** (~1.2×). So each blink is held 0.35 s and dropped if a big rebound or an over-long excursion follows. Detection then pauses 1 s after an artifact.

**Eyes open/closed** (`AlphaDetector`)
1. Every 0.25 s, take the last 1.5 s of O1/O2 and estimate the spectrum (Welch, 1 s segments).
2. *Alpha ratio* = 8–12 Hz power ÷ 2–30 Hz power, averaged over channels. A ratio cancels out overall signal level and contact quality, unlike raw alpha power.
3. Hysteresis + 0.5 s dwell: ratio above the *close* threshold → EYES CLOSED, below the lower *open* threshold → EYES OPEN. The gap stops it flickering.

Both run on chunks of any size with identical results (filter state carries over; estimates sit on a fixed sample grid). A test checks this for chunks of 1 to 3000 samples.

## How well it does (simulated data)

Scored on 20 simulated minutes (193 blinks, including quick double blinks, plus 40 slow motion artifacts):

| | |
|---|---|
| Blink precision / recall | 99.5 % / 97.9 % |
| Blink timing error | ~10–20 ms |
| Blink reporting delay | ~0.5 s after the peak (the artifact check) |
| Eyes-closed state accuracy | 99.9 %, no flapping |
| Latency: eyes close → detected | ~0.5–0.7 s |
| Latency: eyes open → detected | ~1.3 s (median), up to ~2.3 s |

These numbers are for the simulator, which is cleaner and more regular than a real head. Expect worse on real data until you calibrate and tune.

## Known limitations

- **Tight double blinks** (< ~0.5 s apart) can count as one: the filter's rebound from the first blink partly cancels the second.
- **Heavy electrode drift** (≳ 50 µV of slow wander) gets flagged as artifacts and can mask blinks: recall drops to ~92 % at 50 µV and ~83 % at 100 µV in simulation. Fix the contact.
- **Eyes-open is slower than eyes-closed** because old alpha has to leave the 1.5 s window. Tune it with `AlphaDetector(window=…)`; shorter windows are faster but noisier.
- **Blink latency** — for a "blink to click" interface, `BlinkDetector(confirm_delay=0)` cuts ~0.35 s at the cost of more false blinks around head movement.
- Horizontal eye movements, jaw clenches (EMG) and talking aren't modelled in the simulator.

## Using it from Python

```python
from blinkalpha import EyeStateMonitor

m = EyeStateMonitor(fs=250, frontal=[0, 1], occipital=[6, 7])
m.alpha.load_calibration("calibration.json")      # optional
for chunk in my_stream():                          # (n_channels, n_samples), µV
    for event in m.process(chunk):
        print(event)                               # .kind .time .value .duration
    if m.eyes_closed: ...
```

## Files

```
blinkalpha/detectors.py   BlinkDetector, AlphaDetector, EyeStateMonitor
blinkalpha/sources.py     SimSource, CSVSource, BrainFlowSource (+ board presets)
blinkalpha/simulate.py    synthetic EEG with ground truth
blinkalpha/evaluate.py    scoring against ground truth
blinkalpha/plot.py        live plot + demo figure
blinkalpha/cli.py         run / calibrate / demo
tests/                    pytest suite
```
