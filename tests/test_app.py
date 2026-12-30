import numpy as np

from meyes.app import (
    UiState,
    configured_gestures,
    draw_overlay,
    gesture_button_rects,
    parse_args,
    point_in_rect,
    reverse_button_rect,
    scroll_label,
)
from meyes.detector import Direction, GestureDetector
from meyes.gestures import FACE, TILT, FaceData

H, W = 480, 640


def centre(rect):
    x1, y1, x2, y2 = rect
    return (x1 + x2) // 2, (y1 + y2) // 2


def test_buttons_fit_and_do_not_overlap():
    rects = [reverse_button_rect(H, W), *gesture_button_rects(H, W, ["tilt", "face"]).values()]
    for r in rects:
        x1, y1, x2, y2 = r
        assert 0 <= x1 < x2 < W - 50  # clear of the gauge on the right
        assert 0 <= y1 < y2 < H
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            assert not point_in_rect(*centre(a), b)


def test_button_hit_testing():
    rect = reverse_button_rect(H, W)
    assert point_in_rect(*centre(rect), rect)
    assert not point_in_rect(rect[2] + 5, rect[1], rect)
    assert not point_in_rect(rect[0], 10, rect)


def test_scroll_label():
    assert scroll_label(TILT, Direction.UP, False) == "TILT LEFT -> SCROLL UP"
    assert scroll_label(TILT, Direction.DOWN, True) == "TILT RIGHT -> SCROLL UP"
    assert scroll_label(FACE, Direction.UP, False) == "SMILING -> SCROLL UP"
    assert scroll_label(FACE, Direction.DOWN, True) == "PUCKER -> SCROLL UP"


def test_defaults():
    args = parse_args([])
    assert args.gesture == "tilt"
    assert args.reverse is False


def test_cli_overrides_apply_to_the_right_gesture():
    args = parse_args(["--tilt-angle", "20", "--smile-threshold", "0.6", "--pucker-threshold", "0.1", "--dwell", "0.3"])
    g = configured_gestures(args)
    assert (g["tilt"].config.up_threshold, g["tilt"].config.down_threshold) == (20, 20)
    assert (g["face"].config.up_threshold, g["face"].config.down_threshold) == (0.6, 0.1)
    assert g["tilt"].config.dwell_time == g["face"].config.dwell_time == 0.3


def test_no_overrides_keeps_gesture_defaults():
    g = configured_gestures(parse_args([]))
    assert g["tilt"] is TILT and g["face"] is FACE


def test_overlay_draws_menu_for_each_gesture():
    for gesture in (TILT, FACE):
        frame = np.zeros((H, W, 3), np.uint8)
        face = FaceData(np.full((478, 2), 300, np.float32))
        draw_overlay(frame, GestureDetector(gesture.config), face, UiState(gesture=gesture, reversed=True))
        for rect in [reverse_button_rect(H, W), *gesture_button_rects(H, W, ["tilt", "face"]).values()]:
            assert frame[rect[1] + 3, rect[0] + 3].any()


def test_overlay_without_face():
    frame = np.zeros((H, W, 3), np.uint8)
    draw_overlay(frame, GestureDetector(), None, UiState())
    assert frame.any()


def test_overlay_shows_permission_warning():
    frame = np.zeros((H, W, 3), np.uint8)
    draw_overlay(frame, GestureDetector(), None, UiState(can_scroll=False))
    assert frame[46, 5].any()
