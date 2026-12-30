"""The gestures meyes understands. Each one turns a tracked face into a signed score.

Convention: negative score = the "scroll up" gesture, positive = "scroll down".

* ``tilt`` - head roll from the line between the outer eye corners, in degrees.
  Tilt your head to the LEFT to scroll up, to the RIGHT to scroll down.
  Purely geometric, so it's steady and consistent across faces and lighting.
* ``face`` - facial expressions from MediaPipe blendshapes.
  SMILE to scroll up, PUCKER your lips to scroll down.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Mapping

import numpy as np

from meyes.detector import DetectorConfig

# Landmark indices in MediaPipe's 478-point face mesh.
EYE_OUTER_CORNERS = (33, 263)
MOUTH_POINTS = (61, 0, 291, 17)  # left corner, upper lip, right corner, lower lip


@dataclass(frozen=True)
class FaceData:
    """What the tracker extracts from one frame."""

    landmarks: np.ndarray  # (N, 2) pixel coordinates in the (mirrored) preview frame
    blendshapes: Mapping[str, float] = field(default_factory=dict)


def tilt_score(face: FaceData) -> float:
    """Head roll in degrees as seen in the mirrored preview.

    Negative when the head tilts to the user's left, positive to the right.
    The two corners are ordered by x, so this doesn't depend on whether the
    model labels the eyes for a mirrored or un-mirrored image.
    """
    a, b = (face.landmarks[i] for i in EYE_OUTER_CORNERS)
    left, right = (a, b) if a[0] <= b[0] else (b, a)
    dx, dy = right[0] - left[0], right[1] - left[1]
    # Image y grows downwards: tilting left (in a mirror) lowers the left-side eye,
    # making dy negative.
    return math.degrees(math.atan2(dy, dx))


def expression_score(face: FaceData) -> float:
    """``pucker - smile`` from blendshapes, roughly in [-1, 1]."""
    s = face.blendshapes
    smile = (s.get("mouthSmileLeft", 0.0) + s.get("mouthSmileRight", 0.0)) / 2
    return s.get("mouthPucker", 0.0) - smile


@dataclass(frozen=True)
class Gesture:
    key: str
    title: str  # menu button text
    up_label: str  # status text while the scroll-up gesture is held
    down_label: str
    gauge_up: str  # small labels at the ends of the gauge
    gauge_down: str
    gauge_range: float  # score shown at the very end of the gauge
    unit: str
    calibration_hint: str
    needs_blendshapes: bool
    overlay_points: tuple[int, ...]
    config: DetectorConfig
    score: Callable[[FaceData], float]

    def with_config(self, **overrides: float | None) -> Gesture:
        """Copy with some DetectorConfig fields changed; ``None`` values are ignored."""
        changes = {k: v for k, v in overrides.items() if v is not None}
        return replace(self, config=replace(self.config, **changes)) if changes else self


TILT = Gesture(
    key="tilt",
    title="Tilt",
    up_label="TILT LEFT",
    down_label="TILT RIGHT",
    gauge_up="left",
    gauge_down="right",
    gauge_range=30.0,
    unit="deg",
    calibration_hint="hold your head straight",
    needs_blendshapes=False,
    overlay_points=EYE_OUTER_CORNERS,
    # The angle signal is steady, so it can react faster than expressions.
    config=DetectorConfig(
        up_threshold=15.0,
        down_threshold=15.0,
        dwell_time=0.2,
        repeat_interval=0.2,
        smoothing=0.6,
    ),
    score=tilt_score,
)

FACE = Gesture(
    key="face",
    title="Face",
    up_label="SMILING",
    down_label="PUCKER",
    gauge_up="smile",
    gauge_down="pucker",
    gauge_range=1.0,
    unit="",
    calibration_hint="keep a neutral face",
    needs_blendshapes=True,
    overlay_points=MOUTH_POINTS,
    config=DetectorConfig(
        up_threshold=0.45,
        down_threshold=0.35,
        dwell_time=0.4,
        repeat_interval=0.25,
        smoothing=0.4,
    ),
    score=expression_score,
)

GESTURES: dict[str, Gesture] = {g.key: g for g in (TILT, FACE)}
