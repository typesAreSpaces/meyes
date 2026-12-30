import math

import numpy as np
import pytest

from meyes.gestures import EYE_OUTER_CORNERS, FACE, GESTURES, TILT, FaceData, expression_score, tilt_score


def face_with_eyes(left: tuple[float, float], right: tuple[float, float], swap: bool = False) -> FaceData:
    pts = np.zeros((478, 2), np.float32)
    a, b = EYE_OUTER_CORNERS
    pts[a], pts[b] = (right, left) if swap else (left, right)
    return FaceData(landmarks=pts)


def test_level_head_is_zero():
    assert tilt_score(face_with_eyes((200, 200), (400, 200))) == pytest.approx(0.0)


def test_tilt_left_is_negative():
    # In the mirrored preview, tilting left lowers the eye on the left of the image.
    left, right = (200, 250), (400, 200)
    expected = -math.degrees(math.atan2(50, 200))
    assert tilt_score(face_with_eyes(left, right)) == pytest.approx(expected)
    assert tilt_score(face_with_eyes(left, right)) < -10


def test_tilt_right_is_positive():
    assert tilt_score(face_with_eyes((200, 200), (400, 260))) > 10


def test_tilt_does_not_depend_on_eye_label_order():
    left, right = (200, 250), (400, 200)
    assert tilt_score(face_with_eyes(left, right)) == pytest.approx(tilt_score(face_with_eyes(left, right, swap=True)))


def test_expression_score():
    face = FaceData(np.zeros((478, 2)), {"mouthSmileLeft": 0.7, "mouthSmileRight": 0.5, "mouthPucker": 0.2})
    assert expression_score(face) == pytest.approx(0.2 - 0.6)
    assert expression_score(FaceData(np.zeros((478, 2)))) == 0.0


def test_registry_and_metadata():
    assert set(GESTURES) == {"tilt", "face"}
    assert not TILT.needs_blendshapes
    assert FACE.needs_blendshapes


def test_with_config_ignores_none():
    assert TILT.with_config(dwell_time=None) is TILT
    g = TILT.with_config(up_threshold=20.0, dwell_time=None)
    assert g.config.up_threshold == 20.0
    assert g.config.dwell_time == TILT.config.dwell_time
    assert TILT.config.up_threshold == 15.0  # original untouched
