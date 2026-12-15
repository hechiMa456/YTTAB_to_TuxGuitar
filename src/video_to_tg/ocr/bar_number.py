"""Optional Layer-2 printed bar-number reader (non-blocking, zero generality trade-off).

Reads small gray/dark bar numbers printed directly above opening barlines (e.g. Guitar Pro,
TuxGuitar, Soundslice) using lightweight multi-font template matching. Returns ``None`` cleanly
when a video has no printed bar numbers, so Layer-1 geometric dx tracking works universally.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from video_to_tg.ocr.layout_onnx import LayoutMeasureBox

_TW, _TH = 16, 22


def _norm_digit(patch_dark_on_white: np.ndarray) -> np.ndarray:
    inv = 255 - patch_dark_on_white
    _, bw = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ys, xs = np.where(bw > 0)
    if len(xs) == 0:
        return np.zeros((_TH, _TW), dtype=np.float32)
    crop = bw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    ch, cw = crop.shape
    scale = min((_TW - 2) / max(1, cw), (_TH - 2) / max(1, ch))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    res = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((_TH, _TW), dtype=np.float32)
    oy, ox = (_TH - nh) // 2, (_TW - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = (res > 64).astype(np.float32)
    return cv2.GaussianBlur(canvas, (3, 3), 0.6)


@lru_cache(maxsize=1)
def _digit_bank() -> tuple[np.ndarray, list[str]]:
    vecs: list[np.ndarray] = []
    lbls: list[str] = []
    font_paths = [
        Path(r"C:\Windows\Fonts\times.ttf"),
        Path(r"C:\Windows\Fonts\georgia.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\calibri.ttf"),
    ]
    for fp in font_paths:
        if not fp.exists():
            continue
        try:
            font = ImageFont.truetype(str(fp), size=24)
        except OSError:
            continue
        for d in "0123456789":
            img = Image.new("L", (40, 40), color=255)
            ImageDraw.Draw(img).text((8, 6), d, fill=0, font=font)
            v = _norm_digit(np.asarray(img, dtype=np.uint8)).reshape(-1)
            n = float(np.linalg.norm(v))
            if n > 1e-4:
                vecs.append(v / n)
                lbls.append(d)
    for face in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
        for d in "0123456789":
            c = np.full((40, 40), 255, dtype=np.uint8)
            cv2.putText(c, d, (8, 30), face, 0.9, 0, 2, cv2.LINE_AA)
            v = _norm_digit(c).reshape(-1)
            n = float(np.linalg.norm(v))
            if n > 1e-4:
                vecs.append(v / n)
                lbls.append(d)
    return np.stack(vecs, axis=0).astype(np.float32), lbls


def read_printed_bar_number(
    roi_bgr: np.ndarray,
    box: LayoutMeasureBox,
    top_string_y_in_roi: float,
    line_spacing: float,
    is_dark_theme: bool = False,
) -> tuple[int | None, float]:
    """Attempt to read a printed bar number above ``box.x0`` (returns ``(number, conf)`` or ``(None, 0.0)``)."""
    h, w = roi_bgr.shape[:2]
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if is_dark_theme:
        gray = 255 - gray

    # Printed bar numbers sit centered just above the opening barline (x0) and just above string 1.
    # Use a wide enough window (~±1.45*sp) so 3-digit numbers (100..999) are never clipped even when
    # the layout box edge is slightly offset from the barline.
    y1 = max(2, int(round(top_string_y_in_roi - 3)))
    y0 = max(0, int(round(top_string_y_in_roi - line_spacing * 1.45)))
    x0 = max(0, int(round(box.x0 - line_spacing * 1.45)))
    x1 = min(w, int(round(box.x0 + line_spacing * 1.45)))
    if y1 - y0 < 10 or x1 - x0 < 10:
        return None, 0.0

    patch = gray[y0:y1, x0:x1]
    bg = float(np.percentile(patch, 90))
    # Bar numbers are often medium gray (~110-160 on 250 bg) -> use relative threshold
    ink = ((bg - patch.astype(np.float32)) > 45.0).astype(np.uint8) * 255

    n_lbl, _lbls, stats, _cent = cv2.connectedComponentsWithStats(ink, connectivity=8)
    raw_glyphs: list[tuple[int, int, int, int]] = []
    min_h = max(7, int(round(line_spacing * 0.35)))
    max_h = max(16, int(round(line_spacing * 1.05)))
    for i in range(1, n_lbl):
        gx, gy, gw, gh, area = (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
            int(stats[i, cv2.CC_STAT_AREA]),
        )
        if area < 12 or gh < min_h or gh > max_h or gw < 3 or gw > max_h:
            continue
        # Must sit near the bottom half of the bar-number band (not a high bend arrow / chord)
        if gy + gh < (y1 - y0) * 0.45:
            continue
        raw_glyphs.append((gx, gy, gw, gh))

    if not raw_glyphs:
        return None, 0.0

    # Cluster glyphs horizontally into tight digit words and pick the cluster anchored to box.x0
    raw_glyphs.sort(key=lambda g: g[0])
    clusters: list[list[tuple[int, int, int, int]]] = [[raw_glyphs[0]]]
    for g in raw_glyphs[1:]:
        prev = clusters[-1][-1]
        gap = g[0] - (prev[0] + prev[2])
        if gap <= line_spacing * 0.45 and abs(g[1] - prev[1]) <= 5:
            clusters[-1].append(g)
        else:
            clusters.append([g])

    target_x = float(box.x0 - x0)
    best_cluster: list[tuple[int, int, int, int]] | None = None
    best_dist = float("inf")
    for cl in clusters:
        if not (1 <= len(cl) <= 3):
            continue
        cl_cx = 0.5 * (cl[0][0] + cl[-1][0] + cl[-1][2])
        dist = abs(cl_cx - target_x)
        if dist < best_dist:
            best_dist = dist
            best_cluster = cl

    if best_cluster is None or best_dist > line_spacing * 0.95:
        return None, 0.0
    glyphs = best_cluster

    mat, lbls = _digit_bank()
    digits = ""
    confs: list[float] = []
    for gx, gy, gw, gh in glyphs:
        sub = patch[max(0, gy - 1) : min(patch.shape[0], gy + gh + 1), max(0, gx - 1) : min(patch.shape[1], gx + gw + 1)]
        v = _norm_digit(sub).reshape(-1)
        vn = float(np.linalg.norm(v))
        if vn < 1e-4:
            return None, 0.0
        sims = mat @ (v / vn)
        best_i = int(np.argmax(sims))
        best_s = float(sims[best_i])
        if best_s < 0.72:
            return None, 0.0
        digits += lbls[best_i]
        confs.append(best_s)

    val = int(digits)
    if val < 1 or val > 999:
        return None, 0.0
    return val, float(min(confs))
