import numpy as np
import pytest

from blinkalpha.detectors import EyeStateMonitor, AlphaDetector, BlinkDetector
from blinkalpha.evaluate import match_blinks, eye_state_report
from blinkalpha.simulate import simulate, FRONTAL, OCCIPITAL

FS = 250.0


def run(data, chunk=25, **kw):
    m = EyeStateMonitor(FS, FRONTAL, OCCIPITAL, **kw)
    events = []
    for i in range(0, data.shape[1], chunk):
        events += m.process(data[:, i:i + chunk])
    return m, events


def blink_times(events):
    return [e.time for e in events if e.kind == "blink"]


@pytest.fixture(scope="module")
def recordings():
    return [simulate(60, FS, seed=s, n_artifacts=2) for s in range(10)]


def test_blink_accuracy(recordings):
    tp = fp = fn = 0
    for data, truth in recordings:
        _, ev = run(data)
        r = match_blinks(blink_times(ev), truth["blinks"])
        tp, fp, fn = tp + r["tp"], fp + r["fp"], fn + r["fn"]
    assert tp / (tp + fp) >= 0.97
    assert tp / (tp + fn) >= 0.95


def test_motion_artifacts_are_not_blinks(recordings):
    for data, truth in recordings:
        _, ev = run(data)
        for a in truth["artifacts"]:
            assert not any(abs(t - a) < 1.0 for t in blink_times(ev))


def test_blink_timing_is_accurate(recordings):
    data, truth = recordings[0]
    _, ev = run(data)
    assert match_blinks(blink_times(ev), truth["blinks"])["mean_abs_timing_ms"] < 40


def test_eye_state(recordings):
    for data, truth in recordings:
        _, ev = run(data)
        s = eye_state_report(ev, truth["closed"], 60)
        assert s["accuracy"] > 0.97
        assert s["n_state_events"] == s["expected_state_events"]       # no flapping
        assert max(s["onset_latency_s"]) < 1.5
        assert max(s["offset_latency_s"]) < 2.5


def test_chunk_size_does_not_matter(recordings):
    data, _ = recordings[1]
    results = []
    for chunk in (1, 7, 25, 256, 3000):
        _, ev = run(data, chunk=chunk)
        results.append([(e.kind, round(e.time, 4)) for e in ev])
    assert all(r == results[0] for r in results[1:])


def test_large_dc_offset_is_harmless():
    data, truth = simulate(40, FS, seed=3, dc_offset_uv=40000)
    _, ev = run(data)
    r = match_blinks(blink_times(ev), truth["blinks"])
    assert r["fp"] == 0 and r["recall"] >= 0.9


def test_no_blinks_in_plain_noise():
    rng = np.random.default_rng(0)
    noise = 8 * rng.standard_normal((2, int(30 * FS)))
    assert [e for e in BlinkDetector(FS).process(noise) if e.kind == "blink"] == []


def test_calibration_sets_thresholds_between_conditions():
    d_open, _ = simulate(20, FS, seed=1, closed=[])
    d_closed, _ = simulate(20, FS, seed=2, closed=[(0, 20)])
    det = AlphaDetector(FS)
    info = det.calibrate(d_open[OCCIPITAL], d_closed[OCCIPITAL])
    assert info["open_ratio"] < info["off_threshold"] < info["on_threshold"] < info["closed_ratio"]


def test_calibration_refuses_when_alpha_does_not_react():
    d_open, _ = simulate(20, FS, seed=1, closed=[])
    d_also_open, _ = simulate(20, FS, seed=2, closed=[])
    with pytest.raises(ValueError):
        AlphaDetector(FS).calibrate(d_open[OCCIPITAL], d_also_open[OCCIPITAL])


def test_calibration_roundtrip(tmp_path):
    det = AlphaDetector(FS, on_threshold=0.61, off_threshold=0.44)
    p = tmp_path / "cal.json"
    det.save_calibration(str(p))
    other = AlphaDetector(FS)
    other.load_calibration(str(p))
    assert (other.on_threshold, other.off_threshold) == (0.61, 0.44)


def test_alpha_history_is_bounded():
    data, _ = simulate(30, FS, seed=4)
    det = AlphaDetector(FS, history_seconds=5)
    for i in range(0, data.shape[1], 25):
        det.process(data[OCCIPITAL, i:i + 25])
    assert len(det.history) == 20                     # 5 s / 0.25 s step
    assert det.history[-1][0] == pytest.approx(30.0, abs=0.25)  # newest entry kept (within one step)
