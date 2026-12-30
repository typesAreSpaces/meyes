"""Gesture-agnostic hold detection (no camera, no OS calls) so it can be unit tested.

Each frame a gesture produces one signed score: negative means the "scroll up"
gesture, positive means the "scroll down" gesture (see ``meyes.gestures``).
The detector:

1. calibrates a neutral baseline (median of the first ``calibration_time`` s),
2. smooths the baseline-corrected score with an EMA,
3. requires it to stay past a threshold for ``dwell_time`` before scrolling,
4. repeats a scroll every ``repeat_interval`` while held,
5. releases only once the score falls below ``release_ratio`` x threshold
   (hysteresis, so it doesn't flicker at the edge).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from enum import Enum


class Direction(Enum):
    UP = "up"
    DOWN = "down"

    def flipped(self) -> Direction:
        return Direction.UP if self is Direction.DOWN else Direction.DOWN


@dataclass
class DetectorConfig:
    up_threshold: float = 0.45
    down_threshold: float = 0.35
    release_ratio: float = 0.6
    dwell_time: float = 0.4
    repeat_interval: float = 0.25
    smoothing: float = 0.4  # EMA alpha, 1.0 = no smoothing
    calibration_time: float = 2.0


@dataclass
class GestureDetector:
    config: DetectorConfig = field(default_factory=DetectorConfig)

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

    def _calibrate(self, score: float, t: float) -> None:
        if self._calib_start is None:
            self._calib_start = t
        self._calib_last = t
        self._calib_samples.append(score)
        if t - self._calib_start >= self.config.calibration_time:
            self.baseline = statistics.median(self._calib_samples)
            self.calibrated = True
            self._calib_samples.clear()

    # -- detection -------------------------------------------------------
    @property
    def active(self) -> Direction | None:
        """The gesture currently held (as the direction it maps to), if any."""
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

    def update(self, score: float, t: float) -> Direction | None:
        """Feed one frame's score (``t`` in seconds). Returns a direction when a scroll should fire."""
        cfg = self.config
        if not self.calibrated:
            self._calibrate(score, t)
            return None

        a = cfg.smoothing
        self.smoothed = score if self.smoothed is None else a * score + (1 - a) * self.smoothed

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
