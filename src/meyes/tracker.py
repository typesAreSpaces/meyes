"""MediaPipe FaceLandmarker wrapper that turns camera frames into GazeSamples."""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from meyes.gaze import GazeSample

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

# Landmark indices (468-478 are iris points when the model refines irises).
LEFT_IRIS = 468
RIGHT_IRIS = 473


def default_model_path() -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "meyes" / "face_landmarker.task"


def ensure_model(path: Path | None = None) -> Path:
    path = path or default_model_path()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading face landmarker model to {path} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    return path


@dataclass
class TrackResult:
    sample: GazeSample
    # Pixel coordinates of each iris centre, for the overlay.
    irises: list[tuple[int, int]]


class EyeTracker:
    def __init__(self, model_path: Path | None = None) -> None:
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(model_path))),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> TrackResult | None:
        # VIDEO mode requires strictly increasing timestamps.
        timestamp_ms = max(timestamp_ms, self._last_ts + 1)
        self._last_ts = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        if not result.face_blendshapes:
            return None

        shapes = {c.category_name: c.score for c in result.face_blendshapes[0]}
        irises: list[tuple[int, int]] = []
        landmarks = result.face_landmarks[0] if result.face_landmarks else []
        h, w = frame_bgr.shape[:2]
        for idx in (LEFT_IRIS, RIGHT_IRIS):
            if idx < len(landmarks):
                lm = landmarks[idx]
                irises.append((int(lm.x * w), int(lm.y * h)))
        return TrackResult(GazeSample.from_blendshapes(shapes), irises)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> EyeTracker:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
