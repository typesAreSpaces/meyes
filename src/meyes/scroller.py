"""Sends scroll input to the OS.

Two modes:
  * ``wheel`` - synthetic mouse-wheel events. On macOS these go to the window
    under the mouse pointer (works in nearly every app, no side effects).
  * ``keys``  - Up/Down arrow key presses, delivered to the focused (selected)
    window. Use this if you want strictly the active window, but note that in
    text editors arrows move the caret instead of scrolling.
"""

from __future__ import annotations

from typing import Any, Literal, Protocol

from meyes.gaze import Direction

Mode = Literal["wheel", "keys"]


class _Mouse(Protocol):
    def scroll(self, dx: int, dy: int) -> None: ...


class _Keyboard(Protocol):
    def tap(self, key: Any) -> None: ...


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
        # When True, looking down scrolls up and vice versa.
        self.reversed = reversed
        if mode == "wheel":
            if mouse is None:
                from pynput.mouse import Controller

                mouse = Controller()
            self._mouse = mouse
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
            # pynput: positive dy scrolls up, negative scrolls down.
            dy = self.amount if direction is Direction.UP else -self.amount
            self._mouse.scroll(0, dy)
        else:
            from pynput.keyboard import Key

            key = Key.up if direction is Direction.UP else Key.down
            for _ in range(self.amount):
                self._keyboard.tap(key)  # type: ignore[union-attr]
