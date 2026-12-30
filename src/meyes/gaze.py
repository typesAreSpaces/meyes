"""Pure gaze-classification logic (no camera, no OS calls) so it can be unit tested.

The tracker feeds a vertical gaze score per frame:

    score = mean(eyeLookDown) - mean(eyeLookUp)      in [-1, 1]

Positive means looking down, negative means looking up. To count as *really*
looking up/down the (baseline-corrected, smoothed) score has to cross a
threshold and stay there for a dwell time. While held, the detector emits a
scroll event every ``repeat_interval`` seconds.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping


class Direction(Enum):
    UP = "up"
    DOWN = "down"


@dataclass(frozen=True)
class GazeSample:
    look_up: float
    look_down: float
    blink: float

    @property
    def score(self) -> float:
        """Signed vertical gaze: > 0 down, < 0 up."""
        return self.look_down - self.look_up

    @classmethod
    def from_blendshapes(cls, shapes: Mapping[str, float]) -> GazeSample:
        def avg(*names: str) -> float:
            return sum(shapes.get(n, 0.0) for n in names) / len(names)

        return cls(
            look_up=avg("eyeLookUpLeft", "eyeLookUpRight"),
            look_down=avg("eyeLookDownLeft", "eyeLookDownRight"),
            blink=avg("eyeBlinkLeft", "eyeBlinkRight"),
        )


@dataclass
class GazeConfig:
    down_threshold: float = 0.35
    up_threshold: float = 0.25
    # Fraction of the threshold the score must drop below to release a hold.
    release_ratio: float = 0.6
    dwell_time: float = 0.5
    repeat_interval: float = 0.25
    smoothing: float = 0.4  # EMA alpha, 1.0 = no smoothing
    blink_threshold: float = 0.75
    calibration_time: float = 2.0


@dataclass
class GazeDetector:
    config: GazeConfig = field(default_factory=GazeConfig)

    baseline: float = 0.0
    smoothed: float | None = None
    calibrated: bool = False

    _calib_start: float | None = None
    _calib_last: float = 0.0
    _calib_samples: list[float] = field(default_factory=list)
    _candidate: Direction | None = None
    _candidate_since: float = 0.0
    _active: Direction | None = None
    _last_emit: float = 0.0

    # -- calibration -----------------------------------------------------
    def recalibrate(self) -> None:
        self.calibrated = False
        self.baseline = 0.0
        self.smoothed = None
        self._calib_start = None
        self._calib_samples.clear()
        self._reset_hold()

    @property
    def calibration_progress(self) -> float:
        if self.calibrated:
            return 1.0
        if self._calib_start is None:
            return 0.0
        elapsed = self._calib_last - self._calib_start
        return min(1.0, elapsed / max(self.config.calibration_time, 1e-9))

    def _calibrate(self, sample: GazeSample, t: float) -> None:
        if self._calib_start is None:
            self._calib_start = t
        self._calib_last = t
        if sample.blink < self.config.blink_threshold:
            self._calib_samples.append(sample.score)
        if t - self._calib_start >= self.config.calibration_time and self._calib_samples:
            self.baseline = statistics.median(self._calib_samples)
            self.calibrated = True
            self._calib_samples.clear()

    # -- detection -------------------------------------------------------
    @property
    def active(self) -> Direction | None:
        return self._active

    @property
    def relative_score(self) -> float:
        return 0.0 if self.smoothed is None else self.smoothed - self.baseline

    def _reset_hold(self) -> None:
        self._candidate = None
        self._active = None

    def no_face(self) -> None:
        """Call when no face is visible: drop any hold so scrolling stops."""
        self._reset_hold()

    def _classify(self, rel: float) -> Direction | None:
        cfg = self.config
        if self._active is Direction.DOWN:
            return Direction.DOWN if rel > cfg.down_threshold * cfg.release_ratio else None
        if self._active is Direction.UP:
            return Direction.UP if rel < -cfg.up_threshold * cfg.release_ratio else None
        if rel > cfg.down_threshold:
            return Direction.DOWN
        if rel < -cfg.up_threshold:
            return Direction.UP
        return None

    def update(self, sample: GazeSample, t: float) -> Direction | None:
        """Feed one frame (``t`` in seconds). Returns a direction when a scroll should fire."""
        cfg = self.config
        if not self.calibrated:
            self._calibrate(sample, t)
            return None

        # Ignore blink frames entirely: they don't advance or break a hold.
        if sample.blink >= cfg.blink_threshold:
            return None

        a = cfg.smoothing
        self.smoothed = sample.score if self.smoothed is None else a * sample.score + (1 - a) * self.smoothed

        direction = self._classify(self.relative_score)

        if direction is None:
            self._reset_hold()
            return None

        if self._active is direction:
            if t - self._last_emit >= cfg.repeat_interval:
                self._last_emit = t
                return direction
            return None

        if self._candidate is not direction:
            self._candidate = direction
            self._candidate_since = t
            return None

        if t - self._candidate_since >= cfg.dwell_time:
            self._active = direction
            self._last_emit = t
            return direction
        return None
