import numpy as np

from meyes.app import (
    GazeDetector,
    UiState,
    draw_overlay,
    parse_args,
    point_in_rect,
    reverse_button_rect,
    scroll_label,
)
from meyes.gaze import Direction


def test_button_hit_testing():
    rect = reverse_button_rect(480, 640)
    x1, y1, x2, y2 = rect
    assert point_in_rect((x1 + x2) // 2, (y1 + y2) // 2, rect)
    assert not point_in_rect(x2 + 5, y1, rect)
    assert not point_in_rect(x1, 10, rect)
    assert y2 < 480  # fully inside the frame


def test_scroll_label():
    assert scroll_label(Direction.DOWN, False) == "LOOKING DOWN -> SCROLL DOWN"
    assert scroll_label(Direction.DOWN, True) == "LOOKING DOWN -> SCROLL UP"
    assert scroll_label(Direction.UP, True) == "LOOKING UP -> SCROLL DOWN"


def test_reverse_flag():
    assert parse_args([]).reverse is False
    assert parse_args(["--reverse"]).reverse is True


def test_overlay_draws_button():
    frame = np.zeros((480, 640, 3), np.uint8)
    draw_overlay(frame, GazeDetector(), [], UiState(reversed=True), face=True)
    x1, y1, x2, y2 = reverse_button_rect(480, 640)
    assert frame[y1 + 3, x1 + 3].any()  # button background was painted
