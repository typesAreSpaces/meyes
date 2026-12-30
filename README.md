# meyes

Scroll the current window by looking at your webcam: look **really** down to scroll down and **really** up to scroll up.

## How it works

1. A preview window opens with your webcam feed.
2. MediaPipe's FaceLandmarker gives each frame `eyeLookDown` and `eyeLookUp` scores for both eyes. meyes turns them into one signed score (positive means down).
3. **Calibration:** for the first 2 s, look straight at the screen. Your resting score becomes the baseline, so a slightly lowered resting gaze doesn't count as looking down.
4. **"Really" looking:** the smoothed score, minus the baseline, has to pass a threshold and **stay past it for a dwell time** (default 0.5 s). A quick glance never scrolls. While you keep looking, it scrolls again every 0.25 s. To stop, the score has to drop back to 60 % of the threshold (hysteresis), which prevents flicker at the edge.
5. Blinks are ignored. When no face is visible, any scrolling in progress stops.

## Run

```bash
uv sync
uv run meyes              # or: uv run python -m meyes
uv run meyes --dry-run    # only detect, never scroll
```

The first run downloads the face model (~3.7 MB) to `~/.cache/meyes/`.

Keys in the preview window: `q`/`Esc` to quit, `c` to recalibrate, `space` to pause or resume, `r` to reverse.

**Reverse button:** click **Reverse: OFF/ON** in the bottom-left corner of the preview (or press `r`) to flip the scroll direction, so looking down scrolls up and looking up scrolls down. Start reversed with `--reverse`. The status line shows both, e.g. `LOOKING DOWN -> SCROLL UP`.

### Scroll modes

| `--mode` | What it sends | Target |
|---|---|---|
| `wheel` (default) | mouse-wheel events | the window under the mouse pointer (macOS) |
| `keys` | ↑ / ↓ arrow presses | the focused (selected) window |

Click the window you want to scroll after starting meyes. The preview window keeps running in the background.

### Tuning

```bash
uv run meyes --down-threshold 0.3 --up-threshold 0.2 --dwell 0.7 --repeat 0.2 --amount 5
```

The gauge on the right of the preview shows your live score. The yellow lines mark the thresholds.

## macOS permissions

Grant your terminal app (Terminal, iTerm, VS Code…) access in **System Settings → Privacy & Security**:
- **Camera**, to read the webcam
- **Accessibility**, so it can send scroll and key events

## Development

```
src/meyes/
  gaze.py      # pure detection logic: calibration, smoothing, dwell, hysteresis
  tracker.py   # MediaPipe FaceLandmarker wrapper → GazeSample
  scroller.py  # pynput wheel/keys output
  app.py       # webcam window, overlay, main loop, CLI
tests/         # pytest (no camera needed)
```

```bash
uv run pytest
```
