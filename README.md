# meyes

Scroll the current window hands-free using your webcam. Pick a gesture from the menu in the app window:

| Gesture | Scroll up | Scroll down |
|---|---|---|
| **Tilt** (default) | tilt your head to the **left** | tilt your head to the **right** |
| **Face** | **smile** | **pucker your lips** (a "kiss" face) |

## How it works

1. A preview window opens with your webcam feed and a menu along the bottom.
2. MediaPipe's FaceLandmarker tracks your face each frame. Each gesture turns that into one score:
   - **Tilt:** the angle of the line between your outer eye corners, in degrees. It's pure geometry, so it's steady and works much the same for every face and lighting.
   - **Face:** expression scores, `mouthPucker − mean(mouthSmileLeft/Right)`.
3. **Calibration:** for the first 2 s, hold your head straight (Tilt) or keep a neutral face (Face). Your resting position becomes the baseline. Switching gesture recalibrates automatically; press `c` to redo it at any time.
4. **Holding the gesture:** the score has to stay past its threshold for a hold time before scrolling starts, and then it scrolls repeatedly until you relax. Scrolling stops once the score falls below 60 % of the threshold, which prevents flicker at the edge.

   | | Threshold | Hold time | Repeat every |
   |---|---|---|---|
   | Tilt | 15° | 0.2 s | 0.2 s |
   | Face | smile 0.45 / pucker 0.35 | 0.4 s | 0.25 s |

   Tilt reacts faster because its signal is steadier.
5. When no face is visible, any scrolling in progress stops.

## Run

```bash
uv sync
uv run meyes                  # starts with Tilt
uv run meyes --gesture face   # starts with Face
uv run meyes --dry-run        # only detect, never scroll
```

The first run downloads the face model (~3.7 MB) to `~/.cache/meyes/`.

### The menu

Along the bottom of the preview window:
- **Reverse: OFF/ON:** flips the scroll direction for every gesture. You can also press `r`, or start reversed with `--reverse`.
- **Gesture: Tilt | Face:** click to switch at any time, or press `g`.

The status line shows what's happening, e.g. `TILT LEFT -> SCROLL UP`.

Keys in the preview window: `q`/`Esc` to quit, `c` to recalibrate, `space` to pause or resume, `r` to reverse, `g` to switch gesture.

### Scroll modes

| `--mode` | What it sends | Target |
|---|---|---|
| `wheel` (default) | mouse-wheel events | the window under the mouse pointer (macOS) |
| `keys` | ↑ / ↓ arrow presses | the focused (selected) window |

Click the window you want to scroll after starting meyes. The preview window keeps running in the background.

### Tuning

```bash
uv run meyes --tilt-angle 12                               # Tilt: degrees needed
uv run meyes --smile-threshold 0.35 --pucker-threshold 0.25 # Face
uv run meyes --dwell 0.3 --repeat 0.15 --amount 5           # both gestures
```

The gauge on the right of the preview shows the live score for the selected gesture: the scroll-up gesture moves it up and the scroll-down gesture moves it down. The yellow lines mark the thresholds. If a gesture doesn't reach its line, lower its threshold. `--dwell` and `--repeat` apply to both gestures; leave them out to keep each gesture's own defaults.

## macOS permissions

Grant your terminal app (Terminal, iTerm, VS Code…) access in **System Settings → Privacy & Security**:
- **Camera**, to read the webcam
- **Accessibility**, so it can send scroll and key events

Without Accessibility, macOS **silently ignores** the scroll events: faces are detected but nothing scrolls. meyes checks this at startup, opens the system prompt, prints a warning and shows a red **NO SCROLL PERMISSION** bar in the preview. After turning the switch on, quit the terminal app completely (⌘Q) and reopen it. If you use tmux, also run `tmux kill-server`, since the tmux server keeps the old permission.

## Development

```
src/meyes/
  detector.py    # gesture-agnostic logic: calibration, smoothing, hold, hysteresis
  gestures.py    # Tilt and Face: how each turns a face into a score, plus defaults
  tracker.py     # MediaPipe FaceLandmarker wrapper → FaceData (landmarks, blendshapes)
  scroller.py    # pynput wheel/keys output
  app.py         # webcam window, overlay, menu, main loop, CLI
tests/           # pytest (no camera needed)
```

```bash
uv run pytest
```
# meyes
