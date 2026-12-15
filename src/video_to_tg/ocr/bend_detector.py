"""Visual bend-arrow detector for Guitar Pro / Soundslice measures (TuxGuitar 2.0 single-note bends).

Detects upward-curving bend arrows rising above string 1 (e.g. ``1/2``, ``full``) inside a
cropped measure image so Guitar Pro's wide/cross-beat bend arrows are reliably converted into
TuxGuitar 2.0's native per-note ``<bend>`` effect on the origin note.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from video_to_tg.ocr.symbol_helpers import _detect_barline_bounds
from video_to_tg.vision.roi_detector import _find_best_string_group, _find_horizontal_line_rows_both_polarities


@dataclass(frozen=True)
class DetectedVisualBend:
    """A visually detected upward bend arrow inside a measure crop."""

    quarter_tones: int  # 2 = 1/2 step (semitone), 4 = full step (whole tone)
    tip_x_ratio: float  # Normalized X position (0..1) of the arrowhead inside the crop
    start_x_ratio: float  # Normalized X position (0..1) where the bend curve starts
    target_string: int | None = None  # 1..6 if inferred from curve origin Y


def detect_visual_bends_in_crop(crop_rgb: np.ndarray) -> list[DetectedVisualBend]:
    """Detect all upward bend arrows rising above string 1 in a white-background RGB measure crop."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY) if crop_rgb.ndim == 3 else crop_rgb
    h, w = gray.shape
    if h < 80 or w < 60:
        return []

    # Locate string 1 Y and line_spacing inside this measure crop
    light_lines, _ = _find_horizontal_line_rows_both_polarities(gray, min_run_ratio=0.14)
    found = _find_best_string_group(light_lines, target_strings=6)
    if found is None:
        return []
    group, spacing, _ = found
    y_s1 = int(round(group[0][0]))
    if y_s1 < int(spacing * 1.4):
        return []

    # Focus on dark ink strictly inside the left/right barlines (never let barlines or
    # printed bar numbers above barlines merge with a cross-bar tie arc to fake a bend arrow!)
    bg = float(np.percentile(gray, 90))
    dark = ((bg - gray.astype(np.float32)) > 65.0).astype(np.uint8) * 255
    string_ys = [float(g[0]) for g in group]
    lx, rx = _detect_barline_bounds(dark, string_ys)

    scan_x0 = max(lx + 4, int(round(w * 0.04)))
    scan_x1 = min(rx - 4, w - max(4, int(round(w * 0.04))))
    if scan_x1 - scan_x0 < max(24, int(spacing * 1.2)):
        return []
    # Check connected components in the region from top of crop down to string 3
    y_scan_bot = min(h, int(round(y_s1 + spacing * 2.4)))
    sub = dark[0:y_scan_bot, scan_x0:scan_x1].copy()
    if sub.size == 0:
        return []

    # Mask narrow printed bar-number overlap directly touching left/right barline edges
    bn_y_cut = max(0, int(round(y_s1 - spacing * 0.45)))
    bn_w = max(8, int(round(spacing * 0.42)))
    if bn_y_cut > 0:
        sub[:bn_y_cut, : min(sub.shape[1], bn_w)] = 0
        sub[:bn_y_cut, max(0, sub.shape[1] - bn_w) :] = 0
    margin_x = scan_x0

    # Erase horizontal string 1..3 lines inside sub so bend curves separate cleanly from strings
    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(14, int(spacing * 0.9)), 1))
    h_lines = cv2.morphologyEx(sub, cv2.MORPH_OPEN, h_kern)
    for sy_raw in group[:3]:
        sy = int(round(sy_raw[0]))
        if 0 <= sy < sub.shape[0]:
            ya, yb = max(0, sy - 2), min(sub.shape[0], sy + 3)
            above = sub[max(0, ya - 2) : ya, :] > 0 if ya > 0 else np.zeros((1, sub.shape[1]), dtype=bool)
            below = sub[yb : min(sub.shape[0], yb + 2), :] > 0 if yb < sub.shape[0] else np.zeros((1, sub.shape[1]), dtype=bool)
            keep = above.any(axis=0) | below.any(axis=0)
            erase = (h_lines[ya:yb, :] > 0) & (~keep[None, :])
            sub[ya:yb, :][erase] = 0

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    bends: list[DetectedVisualBend] = []

    for i in range(1, n_lbl):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])

        # A Guitar Pro bend arrow curve starts at/near string 1..3 (by+bh >= y_s1 - 4),
        # rises WELL above string 1 (by <= y_s1 - 0.85 * spacing), and stays inside the barline.
        if (by + bh) < (y_s1 - 4) or by > (y_s1 - int(spacing * 0.85)):
            continue
        if bw < int(spacing * 0.95) or bh < int(spacing * 0.95) or area < 40:
            continue
        if (bx + bw) >= sub.shape[1] - 3:
            continue

        # Verify rising shape: right quarter of the component is HIGHER (smaller Y) than left quarter!
        ys, xs = np.where(labels[by : by + bh, bx : bx + bw] == i)
        if len(xs) < 25:
            continue
        left_mask = xs <= bw * 0.35
        right_mask = xs >= bw * 0.65
        if not np.any(left_mask) or not np.any(right_mask):
            continue
        y_left = float(np.median(ys[left_mask]))
        y_right_top = float(np.min(ys[right_mask]))
        if (y_left - y_right_top) < spacing * 0.70:
            continue

        # Check arrowhead tip is near the top-right (not a flat chord text or slur)
        tip_local_x = float(np.mean(xs[ys <= y_right_top + 4]))
        if tip_local_x < bw * 0.55:
            continue

        # Infer origin string from the leftmost curve origin Y
        origin_abs_y = by + y_left
        best_s = min(range(1, len(string_ys) + 1), key=lambda s_idx: abs(origin_abs_y - string_ys[s_idx - 1]))
        target_string: int | None = (
            best_s if abs(origin_abs_y - string_ys[best_s - 1]) <= spacing * 0.85 else None
        )

        # Inspect label directly above the arrowhead tip (e.g., "1/2" vs "full")
        tip_abs_x = margin_x + bx + tip_local_x
        tip_abs_y = by + y_right_top
        quarter_tones = _classify_bend_amount_label(dark, tip_abs_x, tip_abs_y, spacing)

        bends.append(
            DetectedVisualBend(
                quarter_tones=quarter_tones,
                tip_x_ratio=float(tip_abs_x / max(1, w)),
                start_x_ratio=float((margin_x + bx) / max(1, w)),
                target_string=target_string,
            )
        )

    bends.sort(key=lambda b: b.start_x_ratio)
    # Deduplicate overlapping components sharing nearly the same arrowhead tip X
    deduped: list[DetectedVisualBend] = []
    min_tip_sep = max(0.03, (spacing * 0.75) / max(1, w))
    for b in bends:
        if deduped and abs(b.tip_x_ratio - deduped[-1].tip_x_ratio) < min_tip_sep:
            continue
        deduped.append(b)
    return deduped


def detect_visual_bend_in_crop(crop_rgb: np.ndarray) -> DetectedVisualBend | None:
    """Detect the primary upward bend arrow rising above string 1 in a measure crop."""
    bends = detect_visual_bends_in_crop(crop_rgb)
    if not bends:
        return None
    return max(bends, key=lambda b: b.tip_x_ratio - b.start_x_ratio)


def _classify_bend_amount_label(
    dark_mask: np.ndarray,
    tip_x: float,
    tip_y: float,
    spacing: float,
) -> int:
    """Classify text right above a bend arrowhead as half-step (2) vs full-step (4).

    Defaults to full-step (4 quarter-tones) when no label is printed or the target pitch
    is ambiguous; returns half-step (2) only when a clear squarish '1/2' / '½' label sits
    directly above the arrowhead tip.
    """
    h, w = dark_mask.shape
    ly1 = max(0, int(round(tip_y - 2)))
    ly0 = max(0, int(round(tip_y - spacing * 1.7)))
    lx0 = max(0, int(round(tip_x - spacing * 1.2)))
    lx1 = min(w, int(round(tip_x + spacing * 1.2)))
    if ly1 - ly0 < 6 or lx1 - lx0 < 8:
        return 4

    lbl_band = dark_mask[ly0:ly1, lx0:lx1].copy()
    # Exclude a detached arrowhead triangle sitting directly at (tip_x, tip_y) at the bottom of
    # lbl_band so the arrowhead itself is never mistaken for a squarish "1/2" text label!
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(lbl_band, connectivity=8)
    local_tip_x = tip_x - lx0
    band_h = ly1 - ly0
    for i in range(1, n_cc):
        cx0 = int(cc_stats[i, cv2.CC_STAT_LEFT])
        cy0 = int(cc_stats[i, cv2.CC_STAT_TOP])
        cw = int(cc_stats[i, cv2.CC_STAT_WIDTH])
        ch = int(cc_stats[i, cv2.CC_STAT_HEIGHT])
        touches_tip_y = (cy0 + ch) >= (band_h - 4)
        aligned_tip_x = (cx0 - 4) <= local_tip_x <= (cx0 + cw + 4)
        if touches_tip_y and aligned_tip_x and cw <= spacing * 0.75 and ch <= spacing * 0.75:
            lbl_band[cc_labels == i] = 0

    ys, xs = np.where(lbl_band > 0)
    if len(xs) < 10:
        return 4
    lw = int(xs.max() - xs.min() + 1)
    lh = int(ys.max() - ys.min() + 1)
    aspect = lw / max(1.0, float(lh))
    # "full" is a wide horizontal 4-letter word (aspect >= 1.85), while "1/2" / "½" is squarish (~0.60..1.65)
    if 0.60 <= aspect <= 1.65 and lh >= max(6, int(round(spacing * 0.35))):
        return 2
    return 4
