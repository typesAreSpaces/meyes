"""Webcam window, on-screen menu and main loop."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from meyes.detector import Direction, GestureDetector
from meyes.gestures import FACE, GESTURES, TILT, FaceData, Gesture
from meyes.scroller import Scroller, input_permission_ok, request_input_permission
from meyes.tracker import FaceTracker

WINDOW = "meyes (q: quit, c: calibrate, space: pause, r: reverse, g: gesture)"

GREEN = (80, 200, 80)
RED = (60, 60, 230)
YELLOW = (0, 200, 230)
WHITE = (255, 255, 255)
GREY = (150, 150, 150)
BUTTON_BG = (60, 60, 60)
BUTTON_ON = (40, 120, 200)

Rect = tuple[int, int, int, int]


@dataclass
class UiState:
    paused: bool = False
    reversed: bool = False
    gesture: Gesture = TILT
    frame_size: tuple[int, int] = (480, 640)  # (h, w) of the last drawn frame
    can_scroll: bool = True  # False when the OS will drop our scroll events
    gestures: dict[str, Gesture] = field(default_factory=lambda: dict(GESTURES))


# -- layout --------------------------------------------------------------------
def reverse_button_rect(h: int, w: int) -> Rect:
    """(x1, y1, x2, y2) of the on-screen 'reverse direction' button."""
    return 12, h - 52, 202, h - 12


def gesture_button_rects(h: int, w: int, keys: list[str]) -> dict[str, Rect]:
    """The gesture menu: one segment per gesture, right of the reverse button."""
    x = 218
    rects = {}
    for key in keys:
        rects[key] = (x, h - 52, x + 90, h - 12)
        x += 90
    return rects


def point_in_rect(x: int, y: int, rect: Rect) -> bool:
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def scroll_label(gesture: Gesture, held: Direction, reversed: bool) -> str:
    """Status text: the gesture being held and which way the page scrolls."""
    name = gesture.up_label if held is Direction.UP else gesture.down_label
    scroll = held.flipped() if reversed else held
    return f"{name} -> SCROLL {scroll.value.upper()}"


# -- CLI -----------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="meyes",
        description="Scroll hands-free. Tilt: head left = up, right = down. "
        "Face: smile = up, pucker = down. Switch gestures in the window.",
    )
    p.add_argument("--gesture", choices=list(GESTURES), default=TILT.key,
                   help="gesture selected at startup (default %(default)s)")
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--mode", choices=["wheel", "keys"], default="wheel",
                   help="wheel: scroll window under pointer; keys: arrow keys to focused window")
    p.add_argument("--amount", type=int, default=3, help="lines (wheel) or key presses per scroll step")
    p.add_argument("--tilt-angle", type=float, default=None,
                   help=f"degrees of head tilt needed to scroll (default {TILT.config.up_threshold:g})")
    p.add_argument("--smile-threshold", type=float, default=None,
                   help=f"how big a smile has to be to scroll up (default {FACE.config.up_threshold:g})")
    p.add_argument("--pucker-threshold", type=float, default=None,
                   help=f"how strong a pucker has to be to scroll down (default {FACE.config.down_threshold:g})")
    p.add_argument("--dwell", type=float, default=None,
                   help="seconds a gesture must be held before scrolling starts "
                   f"(default tilt {TILT.config.dwell_time:g}, face {FACE.config.dwell_time:g})")
    p.add_argument("--repeat", type=float, default=None,
                   help="seconds between scroll steps while a gesture is held "
                   f"(default tilt {TILT.config.repeat_interval:g}, face {FACE.config.repeat_interval:g})")
    p.add_argument("--reverse", action="store_true", help="start with the scroll direction reversed")
    p.add_argument("--dry-run", action="store_true", help="detect only, never send scroll input")
    return p.parse_args(argv)


def configured_gestures(args: argparse.Namespace) -> dict[str, Gesture]:
    """Apply CLI overrides to the built-in gestures."""
    common = dict(dwell_time=args.dwell, repeat_interval=args.repeat)
    return {
        TILT.key: TILT.with_config(up_threshold=args.tilt_angle, down_threshold=args.tilt_angle, **common),
        FACE.key: FACE.with_config(up_threshold=args.smile_threshold,
                                   down_threshold=args.pucker_threshold, **common),
    }


# -- drawing -------------------------------------------------------------------
def draw_button(frame: np.ndarray, rect: Rect, label: str, on: bool) -> None:
    x1, y1, x2, y2 = rect
    cv2.rectangle(frame, (x1, y1), (x2, y2), BUTTON_ON if on else BUTTON_BG, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), WHITE, 1)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    org = (x1 + (x2 - x1 - tw) // 2, y1 + (y2 - y1 + th) // 2)
    cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2, cv2.LINE_AA)


def draw_menu(frame: np.ndarray, ui: UiState) -> None:
    h, w = frame.shape[:2]
    draw_button(frame, reverse_button_rect(h, w), "Reverse: ON" if ui.reversed else "Reverse: OFF", ui.reversed)
    rects = gesture_button_rects(h, w, list(ui.gestures))
    first = next(iter(rects.values()))
    cv2.putText(frame, "Gesture", (first[0], first[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    for key, rect in rects.items():
        draw_button(frame, rect, ui.gestures[key].title, key == ui.gesture.key)


def draw_face_marks(frame: np.ndarray, gesture: Gesture, face: FaceData | None) -> None:
    if face is None:
        return
    pts = [tuple(int(v) for v in face.landmarks[i]) for i in gesture.overlay_points if i < len(face.landmarks)]
    if len(pts) > 1:
        poly = np.array(pts, np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [poly], isClosed=len(pts) > 2, color=GREEN, thickness=2, lineType=cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 4, GREEN, -1)


def draw_overlay(frame: np.ndarray, det: GestureDetector, face: FaceData | None, ui: UiState) -> None:
    h, w = frame.shape[:2]
    g, cfg = ui.gesture, det.config

    draw_face_marks(frame, g, face)

    if face is None:
        status, color = "NO FACE", RED
    elif not det.calibrated:
        status, color = f"CALIBRATING - {g.calibration_hint} {det.calibration_progress:4.0%}", YELLOW
    elif ui.paused:
        status, color = "PAUSED", GREY
    elif det.active is not None:
        status, color = scroll_label(g, det.active, ui.reversed), GREEN
    else:
        status, color = "watching", WHITE
    cv2.putText(frame, status, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

    # Vertical gauge on the right: centre = calibrated neutral,
    # the scroll-up gesture moves it up, the scroll-down gesture moves it down.
    gx, top, bot = w - 30, 40, h - 70
    mid = (top + bot) // 2
    half = (bot - top) // 2
    cv2.rectangle(frame, (gx - 8, top), (gx + 8, bot), GREY, 1)
    cv2.line(frame, (gx - 12, mid), (gx + 12, mid), GREY, 1)
    for text, y in ((g.gauge_up, top - 8), (g.gauge_down, bot + 18)):
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(frame, text, (min(gx - tw // 2, w - tw - 2), y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1,
                    cv2.LINE_AA)
    for thr, sign in ((cfg.down_threshold, 1), (cfg.up_threshold, -1)):
        y = int(mid + sign * min(thr / g.gauge_range, 1.0) * half)
        cv2.line(frame, (gx - 12, y), (gx + 12, y), YELLOW, 1)
    if det.calibrated and det.smoothed is not None:
        rel = det.relative_score
        frac = max(-1.0, min(1.0, rel / g.gauge_range))
        y = int(mid + frac * half)
        cv2.rectangle(frame, (gx - 6, min(mid, y)), (gx + 6, max(mid, y)), color, -1)
        text = f"{abs(rel):.0f} {g.unit}" if g.unit else f"{abs(rel):.2f}"
        cv2.putText(frame, text, (gx - 80, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    if not ui.can_scroll:
        msg = "NO SCROLL PERMISSION: allow your terminal in Accessibility, then restart it"
        cv2.rectangle(frame, (0, 44), (w, 70), (30, 30, 30), -1)
        cv2.putText(frame, msg, (12, 63), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 1, cv2.LINE_AA)

    draw_menu(frame, ui)


# -- main loop -----------------------------------------------------------------
def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    gestures = configured_gestures(args)
    ui = UiState(reversed=args.reverse, gesture=gestures[args.gesture], gestures=gestures)
    detector = GestureDetector(ui.gesture.config)

    scroller = None if args.dry_run else Scroller(args.mode, args.amount, reversed=ui.reversed)
    if scroller and not input_permission_ok():
        ui.can_scroll = request_input_permission()
        if not ui.can_scroll:
            print(
                "WARNING: macOS will ignore meyes' scroll events.\n"
                "  Open System Settings > Privacy & Security > Accessibility, click +, add your\n"
                "  terminal app, then quit it (Cmd+Q) and reopen it."
            )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}. On macOS, grant your terminal Camera access "
              "in System Settings > Privacy & Security > Camera.")
        return 1

    with FaceTracker(blendshapes=ui.gesture.needs_blendshapes) as tracker:

        def toggle_reverse() -> None:
            ui.reversed = not ui.reversed
            if scroller:
                scroller.reversed = ui.reversed

        def select_gesture(key: str) -> None:
            nonlocal detector
            if key == ui.gesture.key:
                return
            ui.gesture = gestures[key]
            tracker.set_blendshapes(ui.gesture.needs_blendshapes)
            detector = GestureDetector(ui.gesture.config)  # starts a fresh calibration

        def next_gesture() -> None:
            keys = list(gestures)
            select_gesture(keys[(keys.index(ui.gesture.key) + 1) % len(keys)])

        def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
            if event != cv2.EVENT_LBUTTONUP:
                return
            h, w = ui.frame_size
            if point_in_rect(x, y, reverse_button_rect(h, w)):
                toggle_reverse()
            for key, rect in gesture_button_rects(h, w, list(gestures)).items():
                if point_in_rect(x, y, rect):
                    select_gesture(key)

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 640, 480)
        cv2.setMouseCallback(WINDOW, on_mouse)
        t0 = time.monotonic()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera frame grab failed.")
                    break
                frame = cv2.flip(frame, 1)  # mirror for a natural preview
                now = time.monotonic() - t0

                face = tracker.process(frame, int(now * 1000))
                if face is None:
                    detector.no_face()
                else:
                    direction = detector.update(ui.gesture.score(face), now)
                    if direction and not ui.paused and scroller:
                        scroller.scroll(direction)

                ui.frame_size = frame.shape[:2]
                draw_overlay(frame, detector, face, ui)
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
                if key == ord("g"):
                    next_gesture()
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
    return 0
