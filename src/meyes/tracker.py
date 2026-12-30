"""MediaPipe FaceLandmarker wrapper that turns camera frames into FaceData."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from meyes.gestures import FaceData

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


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


class FaceTracker:
    def __init__(self, model_path: Path | None = None, blendshapes: bool = True) -> None:
        self._model_path = ensure_model(model_path)
        self._landmarker = None
        self._last_ts = -1
        self.blendshapes = blendshapes
        self._create()

    def _create(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self._model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=self.blendshapes,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def set_blendshapes(self, enabled: bool) -> None:
        """Turn the expression model on/off. Off saves work per frame (tilt doesn't need it)."""
        if enabled != self.blendshapes:
            self.blendshapes = enabled
            self._create()

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceData | None:
        # VIDEO mode requires strictly increasing timestamps.
        timestamp_ms = max(timestamp_ms, self._last_ts + 1)
        self._last_ts = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        assert self._landmarker is not None, "tracker is closed"
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        if not result.face_landmarks:
            return None

        h, w = frame_bgr.shape[:2]
        pts = np.array([(lm.x * w, lm.y * h) for lm in result.face_landmarks[0]], dtype=np.float32)
        shapes = {}
        if result.face_blendshapes:
            shapes = {c.category_name: c.score for c in result.face_blendshapes[0]}
        return FaceData(landmarks=pts, blendshapes=shapes)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> FaceTracker:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
