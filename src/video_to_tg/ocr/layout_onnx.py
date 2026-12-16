"""PP-DocLayoutV3 ONNX measure-box detector (Flurry-L/guitarOCR auxiliary-layout.onnx).

Runs on Windows AMD Radeon RX 7600 via onnxruntime-directml (or CPU fallback).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

LAYOUT_LABELS: tuple[str, ...] = (
    "measure_tab",
    "measure_notation",
    "measure_both",
    "tempo_region",
    "clef_region",
    "annotation_region",
    "title_region",
    "subtitle_region",
    "credit_region",
    "tuning_region",
    "header_text_region",
)

MeasureMode = Literal["tab", "notation", "both"]


@dataclass(frozen=True)
class LayoutMeasureBox:
    """One detected musical measure bounding box in image pixel coordinates."""

    x0: int
    y0: int
    x1: int
    y1: int
    score: float
    mode: MeasureMode

    @property
    def width(self) -> int:
        return max(1, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(1, self.y1 - self.y0)

    @property
    def x_center(self) -> float:
        return 0.5 * (self.x0 + self.x1)


def _round_even(v: float) -> int:
    return int(round(v / 2.0) * 2)


def _iou_1d(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(1e-6, (a1 - a0) + (b1 - b0) - inter)
    return inter / union


def _iou_2d(a: LayoutMeasureBox, b: LayoutMeasureBox) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    area_a = max(1, a.width * a.height)
    area_b = max(1, b.width * b.height)
    return inter / float(area_a + area_b - inter)


def _detect_interior_barline_xs(
    rgb: np.ndarray,
    gap_x0: int,
    gap_x1: int,
    y0: int,
    y1: int,
    min_sep: int,
) -> list[int]:
    """Find crisp vertical barlines inside an undetected horizontal gap [gap_x0, gap_x1]."""
    h, w = rgb.shape[:2]
    gy0 = max(0, min(h - 1, y0))
    gy1 = max(gy0 + 10, min(h, y1))
    gx0 = max(0, min(w - 1, gap_x0))
    gx1 = max(gx0 + 10, min(w, gap_x1))
    if gx1 - gx0 < min_sep * 2:
        return []

    gray = cv2.cvtColor(rgb[gy0:gy1, gx0:gx1], cv2.COLOR_RGB2GRAY)
    bg = float(np.percentile(gray, 90))
    dark = (bg - gray.astype(np.float32)) > 55.0

    # Restrict vertically to the 6-string staff band by finding horizontal lines inside the patch
    row_mean = dark.mean(axis=1)
    h_rows = np.where(row_mean >= 0.45)[0]
    if len(h_rows) >= 2:
        sy0 = int(h_rows[0])
        sy1 = int(h_rows[-1])
        if sy1 - sy0 >= 25:
            dark = dark[sy0 : sy1 + 1, :]

    col_frac = dark.mean(axis=0)
    cand_cols = np.where(col_frac >= 0.72)[0]
    if len(cand_cols) == 0:
        return []

    # Group contiguous dark columns into barline centers
    centers: list[int] = []
    run_start = int(cand_cols[0])
    run_prev = run_start
    for c in cand_cols[1:]:
        ci = int(c)
        if ci <= run_prev + 2:
            run_prev = ci
        else:
            run_w = run_prev - run_start + 1
            if run_w <= 6:
                centers.append(gx0 + (run_start + run_prev) // 2)
            run_start = ci
            run_prev = ci
    if (run_prev - run_start + 1) <= 6:
        centers.append(gx0 + (run_start + run_prev) // 2)

    # Filter out edges too close to gap boundaries or too close to each other
    valid: list[int] = []
    for cx in centers:
        if cx - gap_x0 < min_sep or gap_x1 - cx < min_sep:
            continue
        if valid and cx - valid[-1] < min_sep:
            continue
        valid.append(cx)
    return valid


def _fill_interior_measure_gaps(
    rgb: np.ndarray,
    boxes: list[LayoutMeasureBox],
) -> list[LayoutMeasureBox]:
    """Recover missed interior measures when PP-DocLayoutV3 drops a sparse/tied bar between two boxes."""
    if len(boxes) < 2:
        return boxes

    ordered = sorted(boxes, key=lambda b: b.x0)
    med_w = float(np.median([b.width for b in ordered]))
    min_gap = max(90.0, med_w * 0.48)
    min_sep = max(70, int(round(med_w * 0.45)))

    filled: list[LayoutMeasureBox] = [ordered[0]]
    for nxt in ordered[1:]:
        prev = filled[-1]
        gap_w = nxt.x0 - prev.x1
        same_band = abs(prev.y0 - nxt.y0) <= max(45.0, prev.height * 0.5)
        if same_band and gap_w >= min_gap:
            band_y0 = min(prev.y0, nxt.y0)
            band_y1 = max(prev.y1, nxt.y1)
            splits = _detect_interior_barline_xs(
                rgb,
                gap_x0=prev.x1,
                gap_x1=nxt.x0,
                y0=band_y0,
                y1=band_y1,
                min_sep=min_sep,
            )
            edges = [prev.x1, *splits, nxt.x0]
            for a, b in zip(edges[:-1], edges[1:]):
                span = b - a
                if span < 50:
                    continue
                if span > med_w * 1.75:
                    n_sub = max(2, int(round(span / med_w)))
                    step = span / float(n_sub)
                    for k in range(n_sub):
                        sx0 = int(round(a + k * step))
                        sx1 = int(round(a + (k + 1) * step))
                        filled.append(
                            LayoutMeasureBox(
                                x0=sx0,
                                y0=band_y0,
                                x1=sx1,
                                y1=band_y1,
                                score=0.50,
                                mode=prev.mode,
                            )
                        )
                else:
                    filled.append(
                        LayoutMeasureBox(
                            x0=a,
                            y0=band_y0,
                            x1=b,
                            y1=band_y1,
                            score=0.50,
                            mode=prev.mode,
                        )
                    )
        filled.append(nxt)

    filled.sort(key=lambda b: b.x0)
    return filled


def _nms_measures(boxes: list[LayoutMeasureBox], iou_thresh: float = 0.45) -> list[LayoutMeasureBox]:
    """Deduplicate overlapping measure boxes, keeping highest confidence."""
    ranked = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: list[LayoutMeasureBox] = []
    for cand in ranked:
        duplicate = False
        for ex in kept:
            if _iou_2d(cand, ex) >= iou_thresh or _iou_1d(cand.x0, cand.x1, ex.x0, ex.x1) >= 0.65:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    kept.sort(key=lambda b: b.x0)
    return kept


class OnnxLayoutDetector:
    """Wrapper over GuitarOCR's PP-DocLayoutV3 ``auxiliary-layout.onnx``."""

    def __init__(self, model_path: str | Path, prefer_directml: bool = True) -> None:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers: list[str] = []
        if prefer_directml and "DmlExecutionProvider" in avail:
            providers.append("DmlExecutionProvider")
        providers.append("CPUExecutionProvider")

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        try:
            self.session = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
        except Exception:
            self.session = ort.InferenceSession(
                str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )

        # Read expected square input size from model input shape (typically [1, 3, 800, 800])
        img_input = next(i for i in self.session.get_inputs() if i.name == "image")
        shape = img_input.shape
        self.input_size = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 800
        self.output_name = self.session.get_outputs()[0].name

    def _predict_single(self, rgb: np.ndarray, threshold: float = 0.35) -> list[LayoutMeasureBox]:
        orig_h, orig_w = rgb.shape[:2]
        if orig_h < 20 or orig_w < 20:
            return []

        size = self.input_size
        ratio = size / float(max(orig_w, orig_h))
        rw = max(1, int(np.floor(orig_w * ratio + 0.5)))
        rh = max(1, int(np.floor(orig_h * ratio + 0.5)))

        resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_CUBIC)
        canvas = np.ones((size, size, 3), dtype=np.float32)
        canvas[:rh, :rw, :] = resized.astype(np.float32) / 255.0
        # CHW [1, 3, S, S]
        tensor = np.transpose(canvas, (2, 0, 1))[None, :, :, :].astype(np.float32)
        im_shape = np.array([[float(size), float(size)]], dtype=np.float32)
        scale_factor = np.array([[rh / float(orig_h), rw / float(orig_w)]], dtype=np.float32)

        outputs = self.session.run(
            [self.output_name],
            {"image": tensor, "im_shape": im_shape, "scale_factor": scale_factor},
        )
        rows = outputs[0]
        if rows.ndim != 2 or rows.shape[1] < 6:
            return []

        boxes: list[LayoutMeasureBox] = []
        mode_map: dict[int, MeasureMode] = {0: "tab", 1: "notation", 2: "both"}
        for row in rows:
            cls_f, score, x0, y0, x1, y1 = (
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
            )
            if score < threshold or cls_f < 0:
                continue
            cls_id = int(round(cls_f))
            if cls_id not in mode_map:
                continue
            ix0 = max(0, min(orig_w - 1, _round_even(x0)))
            iy0 = max(0, min(orig_h - 1, _round_even(y0)))
            ix1 = max(ix0 + 2, min(orig_w, _round_even(x1)))
            iy1 = max(iy0 + 2, min(orig_h, _round_even(y1)))
            if ix1 - ix0 < 30 or iy1 - iy0 < 30:
                continue
            boxes.append(
                LayoutMeasureBox(
                    x0=ix0,
                    y0=iy0,
                    x1=ix1,
                    y1=iy1,
                    score=score,
                    mode=mode_map[cls_id],
                )
            )
        return boxes

    def detect_measures(
        self,
        roi_bgr: np.ndarray,
        is_dark_theme: bool = False,
        threshold: float = 0.35,
    ) -> list[LayoutMeasureBox]:
        """Detect all measure boxes inside a TAB ROI or long stitched horizontal strip.

        Automatically converts dark-theme TABs to white-background RGB before detection,
        and tiles wide horizontal strips so small/dense measures retain crisp resolution.
        """
        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        if is_dark_theme:
            rgb = 255 - rgb

        h, w = rgb.shape[:2]
        # Pad vertically with white margin so the model sees a natural page-like band around the staff
        pad_y = max(40, int(h * 0.25))
        padded = cv2.copyMakeBorder(rgb, pad_y, pad_y, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))

        all_boxes: list[LayoutMeasureBox] = []
        # For wide strips (e.g. > 2200px stitched panorama), tile horizontally with generous overlap
        tile_w = 1920
        stride = 1400
        if w <= tile_w + 200:
            raw = self._predict_single(padded, threshold=threshold)
            for b in raw:
                all_boxes.append(
                    LayoutMeasureBox(
                        x0=b.x0,
                        y0=max(0, b.y0 - pad_y),
                        x1=b.x1,
                        y1=min(h, b.y1 - pad_y),
                        score=b.score,
                        mode=b.mode,
                    )
                )
        else:
            for tx0 in range(0, w, stride):
                tx1 = min(w, tx0 + tile_w)
                if tx1 - tx0 < 200 and tx0 > 0:
                    break
                tile = padded[:, tx0:tx1]
                raw = self._predict_single(tile, threshold=threshold)
                for b in raw:
                    # Drop edge-truncated boxes at internal tile boundaries
                    if tx0 > 0 and b.x0 < 8:
                        continue
                    if tx1 < w and b.x1 > (tx1 - tx0) - 8:
                        continue
                    all_boxes.append(
                        LayoutMeasureBox(
                            x0=tx0 + b.x0,
                            y0=max(0, b.y0 - pad_y),
                            x1=tx0 + b.x1,
                            y1=min(h, b.y1 - pad_y),
                            score=b.score,
                            mode=b.mode,
                        )
                    )

        kept = _nms_measures(all_boxes)
        return _fill_interior_measure_gaps(rgb, kept)


def crop_measure_for_ocr(
    roi_bgr: np.ndarray,
    box: LayoutMeasureBox,
    is_dark_theme: bool = False,
) -> np.ndarray:
    """Crop one measure with GuitarOCR's exact horizontal/vertical margin and grayscale-RGB normalization.

    Returns a white-background RGB numpy array ready for ``score_ocr``.
    """
    h, w = roi_bgr.shape[:2]
    # Small horizontal margin (~1.5mm @ 250dpi ≈ 15px, scaled to measure height) + vertical margin
    px = max(6, min(20, int(round(box.height * 0.06))))
    py = max(12, min(48, int(round(box.height * 0.16))))
    x0 = max(0, _round_even(box.x0 - px))
    y0 = max(0, _round_even(box.y0 - py))
    x1 = min(w, _round_even(box.x1 + px))
    y1 = min(h, _round_even(box.y1 + py))

    crop_bgr = roi_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if is_dark_theme:
        gray = 255 - gray
    # Contrast-normalize gently so pale yellow active-bar highlights turn clean white
    p95 = float(np.percentile(gray, 95))
    if p95 > 180 and p95 < 252:
        gray = np.clip(gray.astype(np.float32) * (255.0 / p95), 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


@dataclass(frozen=True)
class SystemMeasureSpan:
    """One synchronized horizontal measure interval [x0, x1] shared across all tracks in a system."""

    x0: int
    x1: int
    left_bar_width: int = 1
    right_bar_width: int = 1

    @property
    def width(self) -> int:
        return max(1, self.x1 - self.x0)

    @property
    def x_center(self) -> float:
        return 0.5 * (self.x0 + self.x1)


def detect_system_measure_spans(
    roi_bgr: np.ndarray,
    tab_y_bands_in_roi: list[tuple[int, int]],
    notation_y_bands_in_roi: list[tuple[int, int]] | None = None,
    is_dark_theme: bool = False,
) -> list[SystemMeasureSpan]:
    """Detect exact vertical system barlines shared across all staves in a multi-track / both-mode page.

    Merges adjacent double/repeat barline strokes (gap <= 18px), excludes right-edge scrollbars,
    and merges ultra-narrow pre-repeat time-signature boxes (e.g. a 4/4 printed immediately before
    a ``|:`` repeat-open barline) into the measure they introduce.
    """
    h, w = roi_bgr.shape[:2]
    if h < 40 or w < 100 or not tab_y_bands_in_roi:
        return []

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if is_dark_theme:
        gray = 255 - gray
    bg = float(np.percentile(gray, 90))
    dark_ink = (bg - gray.astype(np.float32)) > 75.0

    # A system barline spans >= 82% of EVERY TAB staff height (and notation staves if only 1 track)
    bands = list(tab_y_bands_in_roi)
    if len(bands) == 1 and notation_y_bands_in_roi:
        bands.extend(notation_y_bands_in_roi)

    is_bar_col = np.ones(w, dtype=bool)
    for y0, y1 in bands:
        ya = max(0, min(h - 1, y0))
        yb = max(ya + 5, min(h, y1 + 1))
        col_cov = dark_ink[ya:yb, :].mean(axis=0)
        is_bar_col &= col_cov >= 0.82

    cols = np.where(is_bar_col)[0]
    if len(cols) == 0:
        return []

    # Group contiguous / double-barline / repeat-barline columns (gap <= 18px)
    groups: list[tuple[int, int]] = []
    g_start = int(cols[0])
    g_end = g_start
    for c in cols[1:]:
        ci = int(c)
        if ci <= g_end + 18:
            g_end = ci
        else:
            groups.append((g_start, g_end))
            g_start = ci
            g_end = ci
    groups.append((g_start, g_end))

    # Drop extreme right-edge UI scrollbars (within 15px of right border)
    barlines: list[tuple[int, int]] = []
    for a, b in groups:
        cx = (a + b) // 2
        bw = b - a + 1
        if cx >= w - 15:
            continue
        # Reject abnormally wide solid blocks (e.g. non-score graphic borders > 26px)
        if bw > 26:
            continue
        barlines.append((cx, bw))

    if len(barlines) < 2:
        return []

    # Build initial raw spans between consecutive system barlines
    raw_spans: list[SystemMeasureSpan] = []
    for (x0, w0), (x1, w1) in zip(barlines[:-1], barlines[1:]):
        if x1 - x0 < 20:
            continue
        raw_spans.append(SystemMeasureSpan(x0=x0, x1=x1, left_bar_width=w0, right_bar_width=w1))

    if not raw_spans:
        return []

    # Merge ultra-narrow pre-repeat time-signature sliver (e.g. "| 4/4 |:") into the following measure
    merged: list[SystemMeasureSpan] = []
    i = 0
    while i < len(raw_spans):
        cur = raw_spans[i]
        if (
            cur.width < 75
            and cur.right_bar_width >= 6
            and i + 1 < len(raw_spans)
        ):
            nxt = raw_spans[i + 1]
            merged.append(
                SystemMeasureSpan(
                    x0=cur.x0,
                    x1=nxt.x1,
                    left_bar_width=cur.left_bar_width,
                    right_bar_width=nxt.right_bar_width,
                )
            )
            i += 2
            continue
        # Also drop tiny stray slivers (< 50px) that are not valid musical bars
        if cur.width < 50:
            i += 1
            continue
        merged.append(cur)
        i += 1

    return merged


def crop_track_measure_for_ocr(
    roi_bgr: np.ndarray,
    x0: int,
    x1: int,
    track_y0: int,
    track_y1: int,
    is_dark_theme: bool = False,
) -> np.ndarray:
    """Crop one track's synchronized measure rectangle into a clean white-background RGB array."""
    h, w = roi_bgr.shape[:2]
    px = 10
    cx0 = max(0, _round_even(x0 - px))
    cx1 = min(w, _round_even(x1 + px))
    cy0 = max(0, _round_even(track_y0))
    cy1 = min(h, _round_even(track_y1))
    crop_bgr = roi_bgr[cy0:cy1, cx0:cx1]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if is_dark_theme:
        gray = 255 - gray
    p95 = float(np.percentile(gray, 95))
    if 180 < p95 < 252:
        gray = np.clip(gray.astype(np.float32) * (255.0 / p95), 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
