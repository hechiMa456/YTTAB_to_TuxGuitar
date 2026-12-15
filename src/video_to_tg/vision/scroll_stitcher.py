"""Horizontal-scrolling TAB video stitcher with fixed-playhead detection & timestamp mapping."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from video_to_tg.media.video_reader import VideoReader


@dataclass(frozen=True)
class ScrollTimeAnchor:
    """Maps a video timestamp to the horizontal strip X coordinate passing the playhead."""

    timestamp_sec: float
    strip_x: float


@dataclass
class StitchedStrip:
    """Continuous panorama TAB strip reconstructed from a horizontal-scrolling video."""

    image_bgr: np.ndarray
    playhead_x_in_roi: int
    time_anchors: list[ScrollTimeAnchor] = field(default_factory=list)
    median_px_per_sec: float = 0.0

    def time_for_strip_x(self, x: float) -> float | None:
        """Piecewise-linear interpolation mapping a strip X coordinate to video timestamp (sec)."""
        if not self.time_anchors:
            return None
        anchors = self.time_anchors
        if x <= anchors[0].strip_x:
            if len(anchors) >= 2 and self.median_px_per_sec > 1.0:
                dt = (anchors[0].strip_x - x) / self.median_px_per_sec
                return max(0.0, anchors[0].timestamp_sec - dt)
            return anchors[0].timestamp_sec
        if x >= anchors[-1].strip_x:
            if len(anchors) >= 2 and self.median_px_per_sec > 1.0:
                dt = (x - anchors[-1].strip_x) / self.median_px_per_sec
                return anchors[-1].timestamp_sec + dt
            return anchors[-1].timestamp_sec

        # Binary search in monotonic strip_x
        lo, hi = 0, len(anchors) - 1
        while lo < hi - 1:
            mid = (lo + hi) // 2
            if anchors[mid].strip_x <= x:
                lo = mid
            else:
                hi = mid
        a, b = anchors[lo], anchors[hi]
        span = b.strip_x - a.strip_x
        if span <= 1e-6:
            return a.timestamp_sec
        frac = (x - a.strip_x) / span
        return a.timestamp_sec + frac * (b.timestamp_sec - a.timestamp_sec)


def detect_fixed_playhead_x(frames_bgr: list[np.ndarray]) -> int:
    """Locate the fixed vertical playhead X inside scrolling TAB frames.

    A fixed playhead stays at the exact same X coordinate across all frames while notes
    scroll behind it, creating a vertical stripe with low temporal variance AND distinct
    color/intensity relative to neighboring columns in the temporal median image.
    """
    if not frames_bgr:
        return 0
    sample = frames_bgr[:: max(1, len(frames_bgr) // 20)][:20]
    stack = np.stack(sample, axis=0).astype(np.float32)
    med = np.median(stack, axis=0)  # (H, W, 3)
    h, w = med.shape[:2]

    # Compare each column in the central staff region to local horizontal median background
    y0, y1 = int(h * 0.20), int(h * 0.80)
    band = med[y0:y1, :, :]
    # Blur horizontally with wide kernel to estimate local background (strings + bg)
    bg_est = cv2.blur(band, (31, 1))
    col_contrast = np.abs(band - bg_est).max(axis=2).mean(axis=0)

    # Playhead is typically in the left 5%..55% of the frame (often ~20%-30%)
    x_lo = max(4, int(w * 0.05))
    x_hi = min(w - 4, int(w * 0.60))
    if x_hi <= x_lo:
        return w // 4

    sub = col_contrast[x_lo:x_hi]
    best_rel = int(np.argmax(sub))
    if float(sub[best_rel]) > 15.0:
        return x_lo + best_rel
    return w // 4


def _estimate_horizontal_shift(
    prev_gx: np.ndarray,
    cur_gx: np.ndarray,
    win: np.ndarray,
) -> tuple[float, float]:
    """Estimate rightward scroll displacement ``dx`` (positive when content moves left).

    Returns ``(dx_positive_leftward, response)``.
    """
    (shift_x, shift_y), resp = cv2.phaseCorrelate(prev_gx, cur_gx, win)
    # In OpenCV phaseCorrelate(src1, src2), if src2 is src1 shifted LEFT by D pixels,
    # shift_x is approximately -D. So content advancing right-to-left gives -shift_x > 0.
    if abs(shift_y) > 4.0:
        return 0.0, 0.0
    dx = -float(shift_x)
    return dx, float(resp)


def stitch_scrolling_strip(
    reader: VideoReader,
    roi: tuple[int, int, int, int],
    sample_fps: float = 12.0,
) -> StitchedStrip:
    """Reconstruct a clean continuous horizontal TAB strip from a scrolling video."""
    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    for ts, crop in reader.iter_frames(sample_fps=sample_fps, roi=roi):
        frames.append(crop)
        timestamps.append(ts)

    if not frames:
        raise RuntimeError("No frames extracted from scrolling TAB video.")

    h, w = frames[0].shape[:2]
    if len(frames) == 1:
        return StitchedStrip(
            image_bgr=frames[0].copy(),
            playhead_x_in_roi=w // 4,
            time_anchors=[ScrollTimeAnchor(timestamp_sec=timestamps[0], strip_x=float(w // 4))],
        )

    playhead_x = detect_fixed_playhead_x(frames)
    # Mask out playhead zone [playhead_x - pad, playhead_x + pad] during shift estimation & stitching
    ph_pad = max(14, int(w * 0.02))
    right_x0 = min(w - 64, playhead_x + ph_pad)
    right_w = w - right_x0
    if right_w < 64:
        right_x0 = 0
        right_w = w

    win = cv2.createHanningWindow((right_w, h), cv2.CV_32F)

    def _edge_band(bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr[:, right_x0 : right_x0 + right_w], cv2.COLOR_BGR2GRAY).astype(np.float32)
        return np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))

    # Pass 1: estimate per-step shifts
    raw_dxs: list[float] = []
    resps: list[float] = []
    prev_gx = _edge_band(frames[0])
    for cur in frames[1:]:
        cur_gx = _edge_band(cur)
        dx, resp = _estimate_horizontal_shift(prev_gx, cur_gx, win)
        raw_dxs.append(dx)
        resps.append(resp)
        prev_gx = cur_gx

    # Compute robust median scroll velocity (px/sec) from high-confidence steps
    dts = np.diff(np.array(timestamps, dtype=np.float64))
    dxs_arr = np.array(raw_dxs, dtype=np.float64)
    resps_arr = np.array(resps, dtype=np.float64)

    valid = (dxs_arr > 0.5) & (dxs_arr < right_w * 0.45) & (resps_arr >= 0.12) & (dts > 1e-4)
    if np.any(valid):
        med_vel = float(np.median(dxs_arr[valid] / dts[valid]))
    else:
        med_vel = 0.0

    # Replace weak/outlier steps with expected shift only during active scrolling (keep 0 during pauses)
    clean_dxs: list[float] = []
    for i, (dx, resp, dt) in enumerate(zip(raw_dxs, resps, dts)):
        if 0.0 <= dx < right_w * 0.45 and resp >= 0.12:
            clean_dxs.append(dx)
        elif abs(dx) < 0.8 and resp >= 0.30:
            # Stationary / lead-in / tail pause
            clean_dxs.append(0.0)
        elif med_vel > 0.0 and i > 0 and i < len(raw_dxs) - 1 and clean_dxs[-1] > 0.5:
            # Brief blank-bar gap between scrolling steps: bridge using median velocity
            clean_dxs.append(med_vel * float(dt))
        else:
            clean_dxs.append(0.0)

    # Cumulative strip offsets (frame 0 starts at offset 0)
    cum_offsets = [0.0]
    for dx in clean_dxs:
        cum_offsets.append(cum_offsets[-1] + dx)

    total_shift = int(round(cum_offsets[-1]))
    canvas_w = w + total_shift + 4
    # Accumulate clean pixels ONLY from outside the fixed playhead band so the playhead vanishes!
    canvas_sum = np.zeros((h, canvas_w, 3), dtype=np.float32)
    canvas_cnt = np.zeros((h, canvas_w, 1), dtype=np.float32)

    # First frame fills the initial left region (excluding playhead band)
    ph_lo = max(0, playhead_x - ph_pad)
    ph_hi = min(w, playhead_x + ph_pad)

    for idx, (frame, off) in enumerate(zip(frames, cum_offsets)):
        x0 = int(round(off))
        # Paint clean right-of-playhead portion (always unoccluded!)
        if ph_hi < w:
            seg = frame[:, ph_hi:w].astype(np.float32)
            # Only composite frames that moved at least 2px (or first/last frame) to avoid over-blurring
            if idx == 0 or idx == len(frames) - 1 or (idx > 0 and clean_dxs[idx - 1] >= 1.0):
                # Prefer clean crisp single-frame writes in newly revealed columns, light blend on overlap
                dst_x0 = x0 + ph_hi
                dst_x1 = x0 + w
                if dst_x1 <= canvas_w:
                    canvas_sum[:, dst_x0:dst_x1, :] += seg
                    canvas_cnt[:, dst_x0:dst_x1, :] += 1.0
        # Also paint left-of-playhead portion on early frames to fill canvas start
        if idx == 0 and ph_lo > 0:
            canvas_sum[:, x0 : x0 + ph_lo, :] += frame[:, 0:ph_lo].astype(np.float32)
            canvas_cnt[:, x0 : x0 + ph_lo, :] += 1.0

    # Fill any narrow uncovered strip (e.g. initial playhead gap at frame 0) from later frames or frame 0
    zero_mask = (canvas_cnt[:, :, 0] < 0.5)
    if np.any(zero_mask):
        # Back-fill from frame 0 left side if still empty
        for x in range(min(w, canvas_w)):
            if zero_mask[:, x].any():
                # Interpolate horizontally from nearest valid columns
                left_valid = np.where(~zero_mask[h // 2, :x])[0]
                right_valid = np.where(~zero_mask[h // 2, x + 1 :])[0]
                if len(right_valid) > 0:
                    src_x = x + 1 + int(right_valid[0])
                    canvas_sum[:, x, :] = canvas_sum[:, src_x, :] / np.maximum(1.0, canvas_cnt[:, src_x, :])
                    canvas_cnt[:, x, :] = 1.0
                elif len(left_valid) > 0:
                    src_x = int(left_valid[-1])
                    canvas_sum[:, x, :] = canvas_sum[:, src_x, :] / np.maximum(1.0, canvas_cnt[:, src_x, :])
                    canvas_cnt[:, x, :] = 1.0

    strip_bgr = np.clip(canvas_sum / np.maximum(1.0, canvas_cnt), 0, 255).astype(np.uint8)

    # Trim empty padding columns at the far left/right (where only static strings exist)
    # Record exact playhead time anchors in strip coordinates
    anchors: list[ScrollTimeAnchor] = []
    for ts, off in zip(timestamps, cum_offsets):
        sx = off + float(playhead_x)
        if not anchors or sx > anchors[-1].strip_x + 0.25:
            anchors.append(ScrollTimeAnchor(timestamp_sec=ts, strip_x=sx))

    return StitchedStrip(
        image_bgr=strip_bgr,
        playhead_x_in_roi=playhead_x,
        time_anchors=anchors,
        median_px_per_sec=med_vel,
    )
