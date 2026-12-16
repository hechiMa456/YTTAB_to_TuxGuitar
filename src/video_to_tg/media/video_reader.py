"""Video metadata probing and frame sampling wrapper over OpenCV."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float


def probe_video(video_path: str | Path) -> VideoInfo:
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = frame_count / fps if frame_count > 0 else 0.0
        return VideoInfo(
            path=path,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_sec=duration_sec,
        )
    finally:
        cap.release()


class VideoReader:
    """Efficient sequential / sampled video reader with optional start/end window and ROI crop."""

    def __init__(
        self,
        video_path: str | Path,
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> None:
        self.info = probe_video(video_path)
        self.start_sec = max(0.0, start_sec or 0.0)
        self.end_sec = (
            min(self.info.duration_sec, end_sec)
            if end_sec is not None and self.info.duration_sec > 0
            else (end_sec if end_sec is not None else self.info.duration_sec)
        )

    def read_frame_at(self, time_sec: float) -> np.ndarray | None:
        cap = cv2.VideoCapture(str(self.info.path))
        if not cap.isOpened():
            return None
        try:
            frame_idx = max(0, int(round(time_sec * self.info.fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            return frame if ok else None
        finally:
            cap.release()

    def iter_frames(
        self,
        sample_fps: float | None = None,
        roi: tuple[int, int, int, int] | None = None,
    ) -> Iterator[tuple[float, np.ndarray]]:
        """Yield ``(timestamp_sec, bgr_frame)`` sampled at *sample_fps* (or native fps if None)."""
        cap = cv2.VideoCapture(str(self.info.path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {self.info.path}")
        try:
            fps = self.info.fps
            start_frame = int(round(self.start_sec * fps))
            end_frame = (
                int(round(self.end_sec * fps))
                if self.end_sec and self.end_sec > 0
                else max(1, self.info.frame_count)
            )
            step = max(1, int(round(fps / sample_fps))) if sample_fps and sample_fps < fps else 1

            if start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            idx = start_frame
            while idx <= end_frame:
                if (idx - start_frame) % step == 0:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    ts = idx / fps
                    if roi is not None:
                        x, y, w, h = roi
                        frame = frame[y : y + h, x : x + w].copy()
                    yield ts, frame
                else:
                    if not cap.grab():
                        break
                idx += 1
        finally:
            cap.release()

    def sample_uniform(self, count: int = 12) -> list[tuple[float, np.ndarray]]:
        """Sample up to *count* evenly spaced frames within [start_sec, end_sec]."""
        dur = max(0.0, self.end_sec - self.start_sec)
        if dur <= 0.0:
            frame = self.read_frame_at(self.start_sec)
            return [(self.start_sec, frame)] if frame is not None else []
        n = max(1, count)
        results: list[tuple[float, np.ndarray]] = []
        cap = cv2.VideoCapture(str(self.info.path))
        if not cap.isOpened():
            return results
        try:
            for i in range(n):
                frac = (i + 0.5) / n
                ts = self.start_sec + dur * frac
                frame_idx = int(round(ts * self.info.fps))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                if ok:
                    results.append((ts, frame))
        finally:
            cap.release()
        return results
