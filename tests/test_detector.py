import pytest

from meyes.detector import DetectorConfig, Direction, GestureDetector

FPS = 30
DT = 1 / FPS

# Scores follow the gesture convention: negative = scroll-up gesture, positive = scroll-down.
NEUTRAL = 0.0
UP = -0.8
DOWN = 0.7


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def tick(self) -> float:
        self.t += DT
        return self.t


def feed(det: GestureDetector, clock: Clock, score: float, seconds: float) -> list[Direction]:
    out = []
    for _ in range(round(seconds * FPS)):
        d = det.update(score, clock.tick())
        if d is not None:
            out.append(d)
    return out


@pytest.fixture
def cfg() -> DetectorConfig:
    return DetectorConfig(
        up_threshold=0.45, down_threshold=0.35, smoothing=1.0,
        dwell_time=0.4, repeat_interval=0.25, calibration_time=1.0,
    )


@pytest.fixture
def calibrated(cfg):
    det, clock = GestureDetector(cfg), Clock()
    assert feed(det, clock, NEUTRAL, 1.2) == []
    assert det.calibrated
    return det, clock


def test_direction_flipped():
    assert Direction.UP.flipped() is Direction.DOWN
    assert Direction.DOWN.flipped() is Direction.UP


def test_calibration_sets_baseline(cfg):
    det, clock = GestureDetector(cfg), Clock()
    feed(det, clock, 0.1, 1.2)
    assert det.calibrated
    assert det.baseline == pytest.approx(0.1)


def test_no_events_during_calibration(cfg):
    det, clock = GestureDetector(cfg), Clock()
    assert feed(det, clock, UP, 0.9) == []
    assert not det.calibrated
    assert 0.0 < det.calibration_progress < 1.0


def test_neutral_never_scrolls(calibrated):
    det, clock = calibrated
    assert feed(det, clock, NEUTRAL, 3.0) == []


def test_brief_gesture_does_not_scroll(calibrated):
    det, clock = calibrated
    assert feed(det, clock, UP, 0.2) == []
    assert feed(det, clock, NEUTRAL, 1.0) == []


def test_held_up_gesture_scrolls_up_and_repeats(calibrated):
    det, clock = calibrated
    events = feed(det, clock, UP, 1.5)
    # first event after 0.4s dwell, then every 0.25s → ~5 events
    assert events and set(events) == {Direction.UP}
    assert 4 <= len(events) <= 6
    assert det.active is Direction.UP


def test_held_down_gesture_scrolls_down(calibrated):
    det, clock = calibrated
    events = feed(det, clock, DOWN, 1.0)
    assert events and set(events) == {Direction.DOWN}
    assert det.active is Direction.DOWN


def test_weak_gesture_is_not_enough(calibrated):
    det, clock = calibrated
    assert feed(det, clock, -0.3, 2.0) == []


def test_returning_to_neutral_stops_scrolling(calibrated):
    det, clock = calibrated
    feed(det, clock, UP, 1.0)
    assert feed(det, clock, NEUTRAL, 1.0) == []
    assert det.active is None


def test_hysteresis_keeps_hold_while_gesture_fades_a_little(calibrated):
    det, clock = calibrated
    feed(det, clock, UP, 1.0)
    # -0.35 is below the 0.45 trigger but above the 0.27 release level
    events = feed(det, clock, -0.35, 1.0)
    assert events and det.active is Direction.UP


def test_baseline_offset_is_respected(cfg):
    det, clock = GestureDetector(cfg), Clock()
    feed(det, clock, 0.3, 1.2)  # e.g. a resting head that's slightly tilted
    assert feed(det, clock, 0.3, 2.0) == []


def test_switching_gestures_needs_a_new_dwell(calibrated):
    det, clock = calibrated
    feed(det, clock, UP, 1.0)
    assert feed(det, clock, DOWN, 0.2) == []
    assert feed(det, clock, DOWN, 0.5)[0] is Direction.DOWN


def test_thresholds_in_other_units():
    # Tilt works in degrees; the detector is unit-agnostic.
    cfg = DetectorConfig(up_threshold=15, down_threshold=15, smoothing=1.0, dwell_time=0.2, calibration_time=0.5)
    det, clock = GestureDetector(cfg), Clock()
    feed(det, clock, 2.0, 0.6)
    assert feed(det, clock, 12.0, 1.0) == []  # 10 deg beyond neutral: not enough
    assert Direction.DOWN in feed(det, clock, 22.0, 0.5)


def test_no_face_drops_hold(calibrated):
    det, clock = calibrated
    feed(det, clock, UP, 1.0)
    det.no_face()
    assert det.active is None


def test_recalibrate(calibrated):
    det, _ = calibrated
    det.recalibrate()
    assert not det.calibrated
    assert det.calibration_progress == 0.0
