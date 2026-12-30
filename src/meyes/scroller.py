"""Sends scroll input to the OS.

Two modes:
  * ``wheel`` - synthetic mouse-wheel events. On macOS these go to the window
    under the mouse pointer (works in nearly every app, no side effects).
  * ``keys``  - Up/Down arrow key presses, delivered to the focused (selected)
    window. Use this if you want strictly the active window, but note that in
    text editors arrows move the caret instead of scrolling.

On macOS, synthetic input is silently dropped unless the app running meyes
(your terminal) has Accessibility permission; see ``input_permission_ok``.
"""

from __future__ import annotations

import sys
from typing import Any, Literal, Protocol

from meyes.detector import Direction

Mode = Literal["wheel", "keys"]


class _Mouse(Protocol):
    def scroll(self, dx: int, dy: int) -> None: ...


class _Keyboard(Protocol):
    def tap(self, key: Any) -> None: ...


def input_permission_ok() -> bool:
    """True if the OS will accept synthetic scroll/key events from this process."""
    if sys.platform != "darwin":
        return True
    import Quartz

    return bool(Quartz.CGPreflightPostEventAccess())


def request_input_permission() -> bool:
    """Ask macOS for permission to send input. Shows the system prompt and adds
    the terminal to Privacy & Security > Accessibility. Returns the current state;
    a newly granted permission only applies after the terminal app is restarted."""
    if sys.platform != "darwin":
        return True
    import Quartz

    return bool(Quartz.CGRequestPostEventAccess())


class _QuartzLineMouse:
    """macOS wheel events in *line* units. pynput uses pixel units on macOS,
    so a few clicks barely move most pages."""

    def scroll(self, dx: int, dy: int) -> None:
        import Quartz

        event = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 2, int(dy), int(dx))
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def _default_mouse() -> _Mouse:
    if sys.platform == "darwin":
        return _QuartzLineMouse()
    from pynput.mouse import Controller

    return Controller()


class Scroller:
    def __init__(
        self,
        mode: Mode = "wheel",
        amount: int = 3,
        mouse: _Mouse | None = None,
        keyboard: _Keyboard | None = None,
        reversed: bool = False,
    ) -> None:
        self.mode = mode
        self.amount = amount
        # When True, every gesture scrolls the opposite way.
        self.reversed = reversed
        if mode == "wheel":
            self._mouse = mouse if mouse is not None else _default_mouse()
        elif mode == "keys":
            if keyboard is None:
                from pynput.keyboard import Controller

                keyboard = Controller()
            self._keyboard = keyboard
        else:
            raise ValueError(f"unknown scroll mode: {mode!r}")

    def toggle_reversed(self) -> bool:
        self.reversed = not self.reversed
        return self.reversed

    def scroll(self, direction: Direction) -> None:
        if self.reversed:
            direction = Direction.UP if direction is Direction.DOWN else Direction.DOWN
        if self.mode == "wheel":
            # Positive dy scrolls up, negative scrolls down.
            dy = self.amount if direction is Direction.UP else -self.amount
            self._mouse.scroll(0, dy)
        else:
            from pynput.keyboard import Key

            key = Key.up if direction is Direction.UP else Key.down
            for _ in range(self.amount):
                self._keyboard.tap(key)  # type: ignore[union-attr]
