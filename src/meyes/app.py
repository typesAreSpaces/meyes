"""Webcam window + main loop."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import cv2
import numpy as np

from meyes.gaze import Direction, GazeConfig, GazeDetector
from meyes.scroller import Scroller
from meyes.tracker import EyeTracker

WINDOW = "meyes - eye scroll (q: quit, c: calibrate, space: pause, r: reverse)"

GREEN = (80, 200, 80)
RED = (60, 60, 230)
YELLOW = (0, 200, 230)
WHITE = (255, 255, 255)
GREY = (150, 150, 150)
BUTTON_BG = (60, 60, 60)
BUTTON_ON = (40, 120, 200)


@dataclass
class UiState:
    paused: bool = False
    reversed: bool = False
    frame_size: tuple[int, int] = (480, 640)  # (h, w) of the last drawn frame


def reverse_button_rect(h: int, w: int) -> tuple[int, int, int, int]:
    """(x1, y1, x2, y2) of the on-screen 'reverse direction' button."""
    return 12, h - 52, 232, h - 12


def point_in_rect(x: int, y: int, rect: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def scroll_label(gaze: Direction, reversed: bool) -> str:
    """Text for the status line: which way the page actually scrolls."""
    scroll = gaze if not reversed else (Direction.UP if gaze is Direction.DOWN else Direction.DOWN)
    return f"LOOKING {gaze.value.upper()} -> SCROLL {scroll.value.upper()}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    d = GazeConfig()
    p = argparse.ArgumentParser(prog="meyes", description="Scroll by looking up or down.")
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--mode", choices=["wheel", "keys"], default="wheel",
                   help="wheel: scroll window under pointer; keys: arrow keys to focused window")
    p.add_argument("--amount", type=int, default=3, help="wheel clicks / key presses per scroll step")
    p.add_argument("--down-threshold", type=float, default=d.down_threshold)
    p.add_argument("--up-threshold", type=float, default=d.up_threshold)
    p.add_argument("--dwell", type=float, default=d.dwell_time,
                   help="seconds the gaze must be held before scrolling starts")
    p.add_argument("--repeat", type=float, default=d.repeat_interval,
                   help="seconds between scroll steps while gaze is held")
    p.add_argument("--reverse", action="store_true",
                   help="start reversed: look down to scroll up, look up to scroll down")
    p.add_argument("--dry-run", action="store_true", help="detect only, never send scroll input")
    return p.parse_args(argv)


def draw_reverse_button(frame: np.ndarray, reversed: bool) -> None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = reverse_button_rect(h, w)
    cv2.rectangle(frame, (x1, y1), (x2, y2), BUTTON_ON if reversed else BUTTON_BG, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), WHITE, 1)
    label = "Reverse: ON" if reversed else "Reverse: OFF"
    cv2.putText(frame, label, (x1 + 14, y2 - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, det: GazeDetector, irises, ui: UiState, face: bool) -> None:
    h, w = frame.shape[:2]
    cfg = det.config

    for x, y in irises:
        cv2.circle(frame, (x, y), 4, GREEN, -1)

    if not face:
        status, color = "NO FACE", RED
    elif not det.calibrated:
        status, color = f"CALIBRATING - look straight at the screen {det.calibration_progress:4.0%}", YELLOW
    elif ui.paused:
        status, color = "PAUSED", GREY
    elif det.active is not None:
        status, color = scroll_label(det.active, ui.reversed), GREEN
    else:
        status, color = "watching", WHITE
    cv2.putText(frame, status, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

    # Vertical gauge on the right: centre = baseline, down is positive.
    gx, top, bot = w - 30, 40, h - 40
    mid = (top + bot) // 2
    half = (bot - top) // 2
    cv2.rectangle(frame, (gx - 8, top), (gx + 8, bot), GREY, 1)
    cv2.line(frame, (gx - 12, mid), (gx + 12, mid), GREY, 1)
    for thr, sign in ((cfg.down_threshold, 1), (cfg.up_threshold, -1)):
        y = int(mid + sign * min(thr, 1.0) * half)
        cv2.line(frame, (gx - 12, y), (gx + 12, y), YELLOW, 1)
    if det.calibrated and det.smoothed is not None:
        rel = max(-1.0, min(1.0, det.relative_score))
        y = int(mid + rel * half)
        cv2.rectangle(frame, (gx - 6, min(mid, y)), (gx + 6, max(mid, y)), color, -1)
        cv2.putText(frame, f"{rel:+.2f}", (gx - 70, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    draw_reverse_button(frame, ui.reversed)


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = GazeConfig(
        down_threshold=args.down_threshold,
        up_threshold=args.up_threshold,
        dwell_time=args.dwell,
        repeat_interval=args.repeat,
    )
    detector = GazeDetector(config)
    ui = UiState(reversed=args.reverse)
    scroller = None if args.dry_run else Scroller(args.mode, args.amount, reversed=ui.reversed)

    def toggle_reverse() -> None:
        ui.reversed = not ui.reversed
        if scroller:
            scroller.reversed = ui.reversed

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONUP and point_in_rect(x, y, reverse_button_rect(*ui.frame_size)):
            toggle_reverse()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}. On macOS, grant your terminal Camera access "
              "in System Settings > Privacy & Security > Camera.")
        return 1

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 640, 480)
    cv2.setMouseCallback(WINDOW, on_mouse)
    t0 = time.monotonic()

    try:
        with EyeTracker() as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera frame grab failed.")
                    break
                frame = cv2.flip(frame, 1)  # mirror for a natural preview
                now = time.monotonic() - t0

                result = tracker.process(frame, int(now * 1000))
                if result is None:
                    detector.no_face()
                else:
                    direction = detector.update(result.sample, now)
                    if direction and not ui.paused and scroller:
                        scroller.scroll(direction)

                ui.frame_size = frame.shape[:2]
                draw_overlay(frame, detector, result.irises if result else [], ui, result is not None)
                cv2.imshow(WINDOW, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    detector.recalibrate()
                if key == ord(" "):
                    ui.paused = not ui.paused
                if key == ord("r"):
                    toggle_reverse()
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0
