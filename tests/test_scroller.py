import pytest
from pynput.keyboard import Key

from meyes.detector import Direction
from meyes.scroller import Scroller


class FakeMouse:
    def __init__(self):
        self.calls = []

    def scroll(self, dx, dy):
        self.calls.append((dx, dy))


class FakeKeyboard:
    def __init__(self):
        self.taps = []

    def tap(self, key):
        self.taps.append(key)


def test_wheel_mode_direction_and_amount():
    mouse = FakeMouse()
    s = Scroller("wheel", amount=4, mouse=mouse)
    s.scroll(Direction.DOWN)
    s.scroll(Direction.UP)
    assert mouse.calls == [(0, -4), (0, 4)]


def test_keys_mode_taps_arrows():
    kb = FakeKeyboard()
    s = Scroller("keys", amount=2, keyboard=kb)
    s.scroll(Direction.DOWN)
    s.scroll(Direction.UP)
    assert kb.taps == [Key.down, Key.down, Key.up, Key.up]


def test_invalid_mode():
    with pytest.raises(ValueError):
        Scroller("telepathy")  # type: ignore[arg-type]


def test_reversed_wheel_flips_direction():
    mouse = FakeMouse()
    s = Scroller("wheel", amount=3, mouse=mouse, reversed=True)
    s.scroll(Direction.DOWN)
    s.scroll(Direction.UP)
    assert mouse.calls == [(0, 3), (0, -3)]


def test_toggle_reversed_keys():
    kb = FakeKeyboard()
    s = Scroller("keys", amount=1, keyboard=kb)
    assert s.toggle_reversed() is True
    s.scroll(Direction.DOWN)
    assert s.toggle_reversed() is False
    s.scroll(Direction.DOWN)
    assert kb.taps == [Key.up, Key.down]


def test_permission_helpers_return_bool():
    from meyes.scroller import input_permission_ok

    assert isinstance(input_permission_ok(), bool)
