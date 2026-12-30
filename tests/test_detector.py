import pytest

from meyes.gaze import Direction, GazeConfig, GazeDetector, GazeSample

FPS = 30
DT = 1 / FPS


def neutral(offset: float = 0.0) -> GazeSample:
    # A resting gaze often isn't exactly 0; offset simulates a personal baseline.
    return GazeSample(look_up=0.0, look_down=0.1 + offset, blink=0.0)


def down(strength: float = 0.8) -> GazeSample:
    return GazeSample(look_up=0.0, look_down=strength, blink=0.0)


def up(strength: float = 0.7) -> GazeSample:
    return GazeSample(look_up=strength, look_down=0.0, blink=0.0)


def blink() -> GazeSample:
    return GazeSample(look_up=0.0, look_down=0.9, blink=0.95)


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def tick(self) -> float:
        self.t += DT
        return self.t


def feed(det: GazeDetector, clock: Clock, sample: GazeSample, seconds: float) -> list[Direction]:
    out = []
    for _ in range(round(seconds * FPS)):
        d = det.update(sample, clock.tick())
        if d is not None:
            out.append(d)
    return out


@pytest.fixture
def cfg() -> GazeConfig:
    return GazeConfig(smoothing=1.0, dwell_time=0.5, repeat_interval=0.25, calibration_time=1.0)


@pytest.fixture
def calibrated(cfg):
    det, clock = GazeDetector(cfg), Clock()
    assert feed(det, clock, neutral(), 1.2) == []
    assert det.calibrated
    return det, clock


def test_sample_from_blendshapes_averages_eyes():
    s = GazeSample.from_blendshapes(
        {"eyeLookDownLeft": 0.6, "eyeLookDownRight": 0.4, "eyeLookUpLeft": 0.1, "eyeLookUpRight": 0.1,
         "eyeBlinkLeft": 0.2, "eyeBlinkRight": 0.0}
    )
    assert s.look_down == pytest.approx(0.5)
    assert s.look_up == pytest.approx(0.1)
    assert s.blink == pytest.approx(0.1)
    assert s.score == pytest.approx(0.4)


def test_calibration_sets_baseline(cfg):
    det, clock = GazeDetector(cfg), Clock()
    feed(det, clock, neutral(offset=0.15), 1.2)
    assert det.calibrated
    assert det.baseline == pytest.approx(0.25)


def test_no_events_during_calibration(cfg):
    det, clock = GazeDetector(cfg), Clock()
    assert feed(det, clock, down(), 0.9) == []
    assert not det.calibrated


def test_neutral_gaze_never_scrolls(calibrated):
    det, clock = calibrated
    assert feed(det, clock, neutral(), 3.0) == []


def test_brief_glance_down_does_not_scroll(calibrated):
    det, clock = calibrated
    assert feed(det, clock, down(), 0.3) == []
    assert feed(det, clock, neutral(), 1.0) == []


def test_sustained_look_down_scrolls_down_and_repeats(calibrated):
    det, clock = calibrated
    events = feed(det, clock, down(), 1.6)
    # first event after 0.5s dwell, then every 0.25s → ~5 events
    assert events and set(events) == {Direction.DOWN}
    assert 4 <= len(events) <= 6
    assert det.active is Direction.DOWN


def test_sustained_look_up_scrolls_up(calibrated):
    det, clock = calibrated
    events = feed(det, clock, up(), 1.0)
    assert events and set(events) == {Direction.UP}


def test_returning_to_neutral_stops_scrolling(calibrated):
    det, clock = calibrated
    feed(det, clock, down(), 1.0)
    assert feed(det, clock, neutral(), 1.0) == []
    assert det.active is None


def test_hysteresis_keeps_hold_slightly_below_threshold(calibrated):
    det, clock = calibrated
    feed(det, clock, down(), 1.0)
    # baseline is 0.1; this sits between release (0.21) and trigger (0.35) above baseline
    events = feed(det, clock, down(0.1 + 0.28), 1.0)
    assert events and det.active is Direction.DOWN


def test_baseline_offset_is_respected(cfg):
    det, clock = GazeDetector(cfg), Clock()
    feed(det, clock, neutral(offset=0.3), 1.2)  # person naturally reads "lowish"
    assert feed(det, clock, neutral(offset=0.3), 2.0) == []


def test_blinks_are_ignored(calibrated):
    det, clock = calibrated
    assert feed(det, clock, blink(), 1.0) == []


def test_no_face_drops_hold(calibrated):
    det, clock = calibrated
    feed(det, clock, down(), 1.0)
    det.no_face()
    assert det.active is None


def test_recalibrate(calibrated):
    det, _ = calibrated
    det.recalibrate()
    assert not det.calibrated
    assert det.calibration_progress == 0.0
