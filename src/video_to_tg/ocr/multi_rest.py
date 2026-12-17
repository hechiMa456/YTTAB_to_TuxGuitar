"""Generic OpenCV helpers for notation+TAB ('both') measures:
1. Multi-bar rest detection (thick horizontal bar in 5-line notation + bold count above staff).
2. Track Capo label detection ('Capo. fret N' / 'Capo N' above the first measure).
3. Empty TAB verification inside 'both' crops (prevents VLM fret hallucinations on rest bars).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from video_to_tg.ocr.bar_number import _digit_bank, _norm_digit
from video_to_tg.ocr.both_features import (
    BothModeVisualFeatures,
    _detect_five_line_notation_ys,
    _erase_horizontal_lines,
    _ph_pm_label_templates,
    _x_glyph_templates,
    detect_both_mode_beat_dots,
    detect_both_mode_visual_features,
)
from video_to_tg.vision.roi_detector import (
    _find_best_string_group,
    _find_horizontal_line_rows_both_polarities,
)


def detect_is_empty_tab_in_both_crop(
    crop_rgb: np.ndarray,
    tab_ys_in_crop: list[float],
    tab_spacing: float,
) -> bool:
    """Return True if the 6-string TAB staff interior contains zero fret digits or dead-note X glyphs.

    Checks strictly between left and right barlines inside ``[y_s1 - 0.45*sp, y_s6 + 0.45*sp]``
    after erasing horizontal string lines. Used on ``both``-mode measures so empty bars with
    printed time signatures (e.g. ``1/4``) never hallucinate phantom fret numbers.
    """
    if len(tab_ys_in_crop) < 2 or tab_spacing < 4.0:
        return False
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY) if crop_rgb.ndim == 3 else crop_rgb
    h, w = gray.shape
    if h < 40 or w < 30:
        return False

    bg = float(np.percentile(gray, 90))
    dark = ((bg - gray.astype(np.float32)) > 65.0).astype(np.uint8) * 255

    y_s1 = max(0, int(round(tab_ys_in_crop[0])))
    y_s6 = min(h - 1, int(round(tab_ys_in_crop[-1])))
    if y_s6 - y_s1 < 20:
        return False

    # Locate left & right vertical barlines inside the TAB staff.
    # Require >= 0.90 continuous coverage from string 1 to string 6 AND no ink protruding above
    # string 1 or below string 6 so stacked 5-string parenthesized tied chords '(4)(5)(6)(6)(4)'
    # and wavy brush arrows never masquerade as the left barline.
    col_cov = (dark[y_s1 : y_s6 + 1, :] > 0).mean(axis=0)
    above_y0 = max(0, y_s1 - max(10, int(round(tab_spacing * 0.85))))
    above_y1 = max(above_y0 + 1, y_s1 - 3)
    below_y0 = min(h - 1, y_s6 + 4)
    below_y1 = min(h, y_s6 + max(10, int(round(tab_spacing * 0.85))))

    def _pure_barline_cols(cands: np.ndarray) -> list[int]:
        return [
            int(cx)
            for cx in cands
            if not (
                (dark[above_y0:above_y1, max(0, int(cx) - 2) : min(w, int(cx) + 3)] > 0).any()
                or (dark[below_y0:below_y1, max(0, int(cx) - 2) : min(w, int(cx) + 3)] > 0).any()
            )
        ]

    left_strict = _pure_barline_cols(np.where(col_cov[: max(1, int(w * 0.25))] >= 0.90)[0])
    if left_strict:
        lx = int(left_strict[-1])
    else:
        left_cands = _pure_barline_cols(np.where(col_cov[: max(1, int(w * 0.25))] > 0.72)[0])
        lx = int(left_cands[0]) if left_cands else 0
    right_strict = np.where(col_cov[int(w * 0.75) :] >= 0.90)[0] + int(w * 0.75)
    if len(right_strict):
        rx = int(right_strict[0])
    else:
        right_cands = np.where(col_cov[int(w * 0.75) :] > 0.72)[0] + int(w * 0.75)
        rx = int(right_cands[0]) if len(right_cands) else w - 1

    # Skip past any repeat dots immediately inside a repeat barline (~0.8*sp)
    bx0 = min(w - 1, lx + max(6, int(round(tab_spacing * 0.55))))
    bx1 = max(bx0 + 1, rx - max(6, int(round(tab_spacing * 0.55))))
    if bx1 - bx0 < 12:
        return False

    # Strip only long continuous horizontal string lines (length >= ~0.95 * tab_spacing) so
    # single-digit frets like '2' or '5' (whose white halo breaks the string line on both sides)
    # remain completely intact instead of being sliced in half.
    h_line_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, int(round(tab_spacing * 0.95))), 1))
    long_h = cv2.morphologyEx(dark, cv2.MORPH_OPEN, h_line_kern)
    clean = cv2.subtract(dark, long_h)
    sy0 = max(0, int(round(tab_ys_in_crop[0] - tab_spacing * 0.45)))
    sy1 = min(h, int(round(tab_ys_in_crop[-1] + tab_spacing * 0.45)))
    band = clean[sy0:sy1, bx0:bx1]

    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
    for i in range(1, n_lbl):
        gw = int(stats[i, cv2.CC_STAT_WIDTH])
        gh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        # Ignore tiny repeat dots (small circular blobs <= 5x5) and stray dust
        if area < 14:
            continue
        if gw <= 6 and gh <= 6 and area <= 28:
            continue
        # Any larger ink glyph (digit, X, harmonic <12>, paren) means the TAB is NOT empty
        if gh >= max(6, int(round(tab_spacing * 0.35))) or area >= 32:
            return False
    return True


def detect_is_empty_tab_in_both_crop_auto(crop_rgb: np.ndarray) -> bool:
    """Auto-locate the 6-string TAB staff in a ``both`` measure crop and test if it is empty."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY) if crop_rgb.ndim == 3 else crop_rgb
    h, w = gray.shape
    if h < 100 or w < 40:
        return False
    bot_y0 = int(h * 0.42)
    bot_lines, _ = _find_horizontal_line_rows_both_polarities(gray[bot_y0:, :], min_run_ratio=0.12)
    tab_found = _find_best_string_group(bot_lines, target_strings=6)
    if tab_found is None:
        return False
    tab_grp, tab_sp, _ = tab_found
    tab_ys = [g[0] + bot_y0 for g in tab_grp]
    return detect_is_empty_tab_in_both_crop(crop_rgb, tab_ys, tab_sp)


@lru_cache(maxsize=1)
def _bold_digit_bank() -> tuple[np.ndarray, list[str]]:
    """Extended digit template bank including bold serif/sans fonts for engraved multi-bar rest numbers."""
    base_mat, base_lbls = _digit_bank()
    vecs: list[np.ndarray] = [base_mat[i] for i in range(len(base_lbls))]
    lbls: list[str] = list(base_lbls)
    bold_fonts = [
        Path(r"C:\Windows\Fonts\timesbd.ttf"),
        Path(r"C:\Windows\Fonts\georgiab.ttf"),
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\segoeuib.ttf"),
        Path(r"C:\Windows\Fonts\calibrib.ttf"),
    ]
    for fp in bold_fonts:
        if not fp.exists():
            continue
        try:
            font = ImageFont.truetype(str(fp), size=26)
        except OSError:
            continue
        for d in "0123456789":
            img = Image.new("L", (44, 44), color=255)
            ImageDraw.Draw(img).text((8, 6), d, fill=0, font=font)
            v = _norm_digit(np.asarray(img, dtype=np.uint8)).reshape(-1)
            n = float(np.linalg.norm(v))
            if n > 1e-4:
                vecs.append(v / n)
                lbls.append(d)
    return np.stack(vecs, axis=0).astype(np.float32), lbls


def _classify_multi_rest_digit(sub_gray: np.ndarray) -> str | None:
    """Classify one bold engraved multi-rest digit, using upper-right notch geometry to separate 6 vs 8/0."""
    mat, lbls = _bold_digit_bank()
    v = _norm_digit(sub_gray).reshape(-1)
    vn = float(np.linalg.norm(v))
    if vn < 1e-4:
        return None
    sims = mat @ (v / vn)
    # Best score per digit class '0'..'9'
    best_per_digit: dict[str, float] = {}
    for s_val, lbl in zip(sims, lbls):
        fv = float(s_val)
        if fv > best_per_digit.get(lbl, -1.0):
            best_per_digit[lbl] = fv

    best_d = max(best_per_digit, key=lambda k: best_per_digit[k])
    if best_per_digit[best_d] < 0.70:
        return None

    # Disambiguate engraved music-font '6' vs '8'/'0': a '6' has a clear open gap on the upper-right
    # side (y in 34..52%, x in 55..100%) while '8' and '0' have a solid right wall there.
    if best_d in ("8", "0", "6") and best_per_digit.get("6", 0.0) >= 0.72:
        _, bw = cv2.threshold(255 - sub_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ys, xs = np.where(bw > 0)
        if len(xs) >= 10:
            crop = bw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            ch, cw = crop.shape
            ur = crop[int(ch * 0.34) : max(int(ch * 0.34) + 1, int(ch * 0.52)), int(cw * 0.58) :]
            ul = crop[int(ch * 0.34) : max(int(ch * 0.34) + 1, int(ch * 0.52)), : max(1, int(cw * 0.42))]
            if ur.size > 0 and ul.size > 0:
                ur_fill = float((ur > 0).mean())
                ul_fill = float((ul > 0).mean())
                if ur_fill < 0.12 and ul_fill >= 0.35:
                    return "6"
    return best_d


def detect_multi_bar_rest_count(
    roi_bgr: np.ndarray,
    x0: int,
    x1: int,
    notation_ys_in_roi: list[float],
    tab_ys_in_roi: list[float],
    tab_spacing: float,
    is_dark_theme: bool = False,
) -> int | None:
    """Detect a printed multi-bar rest (e.g. ``16``, ``4``) inside measure span ``[x0, x1]``.

    Criteria:
    1. The 5-line notation staff contains a thick solid horizontal bar centered near its middle line.
    2. The paired 6-string TAB staff interior has no fret digits.
    3. Directly above the thick bar sits a bold 1- or 2-digit integer ``2..99``.
    """
    h, w = roi_bgr.shape[:2]
    if len(notation_ys_in_roi) < 5 or len(tab_ys_in_roi) < 2:
        return None
    xa = max(0, min(w - 1, x0))
    xb = max(xa + 1, min(w, x1))
    if xb - xa < 50:
        return None

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if is_dark_theme:
        gray = 255 - gray

    not_top = float(notation_ys_in_roi[0])
    not_bot = float(notation_ys_in_roi[-1])
    not_sp = max(4.0, (not_bot - not_top) / 4.0)

    # 1. Look for the thick black horizontal multi-rest bar inside the 5-line notation staff
    ny0 = max(0, int(round(not_top - not_sp * 0.3)))
    ny1 = min(h, int(round(not_bot + not_sp * 0.3)))
    not_patch = gray[ny0:ny1, xa:xb]
    if not_patch.size == 0:
        return None
    bg = float(np.percentile(not_patch, 90))
    not_dark = ((bg - not_patch.astype(np.float32)) > 80.0).astype(np.uint8)

    min_bar_w = max(28, int(round(not_sp * 3.0)))
    min_bar_h = max(4, int(round(not_sp * 0.42)))
    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (min_bar_w, min_bar_h))
    opened = cv2.morphologyEx(not_dark, cv2.MORPH_OPEN, h_kern)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)

    best_bar: tuple[int, int, int, int] | None = None
    best_w = 0
    mid_local_y = 0.5 * (not_top + not_bot) - ny0
    for i in range(1, n_lbl):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        cy = by + 0.5 * bh
        # Must sit near the middle of the 5-line staff and not be a giant full-height block
        if abs(cy - mid_local_y) <= not_sp * 1.15 and bh <= not_sp * 1.3 and bw > best_w:
            best_w = bw
            best_bar = (bx, by, bw, bh)

    if best_bar is None:
        return None

    # 2. Verify the TAB staff below is empty (no notes)
    tab_y0 = max(0, int(round(tab_ys_in_roi[0] - tab_spacing * 0.6)))
    tab_y1 = min(h, int(round(tab_ys_in_roi[-1] + tab_spacing * 0.6)))
    tab_crop_rgb = cv2.cvtColor(gray[tab_y0:tab_y1, xa:xb], cv2.COLOR_GRAY2RGB)
    local_tab_ys = [sy - tab_y0 for sy in tab_ys_in_roi]
    if not detect_is_empty_tab_in_both_crop(tab_crop_rgb, local_tab_ys, tab_spacing):
        return None

    # 3. Read the bold count digits centered directly above the thick horizontal bar
    bar_cx = xa + best_bar[0] + 0.5 * best_bar[2]
    num_y1 = max(2, int(round(not_top - not_sp * 0.35)))
    num_y0 = max(0, int(round(not_top - not_sp * 4.5)))
    num_x0 = max(xa, int(round(bar_cx - max(best_bar[2] * 0.55, not_sp * 3.5))))
    num_x1 = min(xb, int(round(bar_cx + max(best_bar[2] * 0.55, not_sp * 3.5))))
    if num_y1 - num_y0 < 12 or num_x1 - num_x0 < 10:
        return None

    num_patch = gray[num_y0:num_y1, num_x0:num_x1]
    nbg = float(np.percentile(num_patch, 90))
    n_ink = ((nbg - num_patch.astype(np.float32)) > 75.0).astype(np.uint8) * 255
    n2, _, st2, _ = cv2.connectedComponentsWithStats(n_ink, connectivity=8)

    min_dh = max(12, int(round(not_sp * 1.35)))
    max_dh = max(28, int(round(not_sp * 3.4)))
    raw_digits: list[tuple[int, int, int, int]] = []
    for i in range(1, n2):
        gx = int(st2[i, cv2.CC_STAT_LEFT])
        gy = int(st2[i, cv2.CC_STAT_TOP])
        gw = int(st2[i, cv2.CC_STAT_WIDTH])
        gh = int(st2[i, cv2.CC_STAT_HEIGHT])
        area = int(st2[i, cv2.CC_STAT_AREA])
        if area < 35 or gh < min_dh or gh > max_dh or gw < 4 or gw > max_dh:
            continue
        raw_digits.append((gx, gy, gw, gh))

    if not raw_digits:
        return None

    # Cluster digits by baseline & horizontal adjacency, pick cluster closest to bar_cx
    raw_digits.sort(key=lambda g: g[0])
    clusters: list[list[tuple[int, int, int, int]]] = [[raw_digits[0]]]
    for g in raw_digits[1:]:
        prev = clusters[-1][-1]
        gap = g[0] - (prev[0] + prev[2])
        if gap <= not_sp * 1.2 and abs(g[1] - prev[1]) <= 6 and abs(g[3] - prev[3]) <= 6:
            clusters[-1].append(g)
        else:
            clusters.append([g])

    local_cx = bar_cx - num_x0
    best_cl = min(
        (cl for cl in clusters if 1 <= len(cl) <= 3),
        key=lambda cl: abs(0.5 * (cl[0][0] + cl[-1][0] + cl[-1][2]) - local_cx),
        default=None,
    )
    if best_cl is None:
        return None

    digits_str = ""
    for gx, gy, gw, gh in best_cl:
        sub = num_patch[
            max(0, gy - 1) : min(num_patch.shape[0], gy + gh + 1),
            max(0, gx - 1) : min(num_patch.shape[1], gx + gw + 1),
        ]
        d_char = _classify_multi_rest_digit(sub)
        if d_char is None:
            return None
        digits_str += d_char

    val = int(digits_str)
    return val if 2 <= val <= 99 else None


@lru_cache(maxsize=1)
def _capo_word_templates() -> list[np.ndarray]:
    """Render tight grayscale templates of the word 'Capo' across standard score fonts."""
    templates: list[np.ndarray] = []
    font_paths = [
        Path(r"C:\Windows\Fonts\timesbd.ttf"),
        Path(r"C:\Windows\Fonts\times.ttf"),
        Path(r"C:\Windows\Fonts\georgiab.ttf"),
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\segoeuib.ttf"),
        Path(r"C:\Windows\Fonts\calibri.ttf"),
    ]
    for fp in font_paths:
        if not fp.exists():
            continue
        for sz in (13, 15, 17, 20):
            try:
                font = ImageFont.truetype(str(fp), size=sz)
            except OSError:
                continue
            img = Image.new("L", (90, 32), color=255)
            ImageDraw.Draw(img).text((4, 4), "Capo", fill=0, font=font)
            arr = np.asarray(img, dtype=np.uint8)
            ys, xs = np.where(arr < 200)
            if len(xs) < 10:
                continue
            crop = arr[max(0, ys.min() - 1) : ys.max() + 2, max(0, xs.min() - 1) : xs.max() + 2]
            if crop.shape[0] >= 8 and crop.shape[1] >= 20:
                templates.append(crop)
    return templates


def detect_track_capo_from_first_bar(
    roi_bgr: np.ndarray,
    x0: int,
    x1: int,
    top_staff_y_in_roi: float,
    staff_spacing: float,
    is_dark_theme: bool = False,
) -> int:
    """Detect a printed 'Capo. fret N' / 'Capo N' header above the first bar of a track.

    Returns ``N`` (1..12) when confidently matched, or ``0`` when no capo label is printed.
    """
    h, w = roi_bgr.shape[:2]
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if is_dark_theme:
        gray = 255 - gray

    # Search the whitespace header band directly above bar 0's top staff line
    hy1 = max(4, int(round(top_staff_y_in_roi - max(8.0, staff_spacing * 0.8))))
    hy0 = max(0, int(round(top_staff_y_in_roi - max(78.0, staff_spacing * 7.5))))
    hx0 = max(0, x0 - 20)
    hx1 = min(w, max(x1 + 30, x0 + 260))
    if hy1 - hy0 < 16 or hx1 - hx0 < 50:
        return 0

    patch = gray[hy0:hy1, hx0:hx1]
    templates = _capo_word_templates()
    if not templates:
        return 0

    best_score = -1.0
    best_loc = (0, 0)
    best_shape = (0, 0)
    for tmpl in templates:
        th, tw = tmpl.shape[:2]
        if th >= patch.shape[0] or tw >= patch.shape[1]:
            continue
        res = cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if float(max_val) > best_score:
            best_score = float(max_val)
            best_loc = max_loc
            best_shape = (th, tw)

    if best_score < 0.62:
        return 0

    # Look to the right of the matched 'Capo' text on the same baseline for the capo fret number
    mx, my = best_loc
    th, tw = best_shape
    ry0 = max(0, my - 4)
    ry1 = min(patch.shape[0], my + th + 4)
    rx0 = min(patch.shape[1] - 1, mx + tw + 2)
    rx1 = min(patch.shape[1], mx + tw + max(95, int(tw * 3.0)))
    if rx1 - rx0 < 8 or ry1 - ry0 < 8:
        return 0

    tail = patch[ry0:ry1, rx0:rx1]
    tbg = float(np.percentile(tail, 90))
    t_ink = ((tbg - tail.astype(np.float32)) > 55.0).astype(np.uint8) * 255
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(t_ink, connectivity=8)

    # Collect rightmost tall glyph cluster (the fret number after 'fret' / space)
    cands: list[tuple[int, int, int, int]] = []
    min_h = max(7, int(round(th * 0.65)))
    for i in range(1, n_lbl):
        gx = int(stats[i, cv2.CC_STAT_LEFT])
        gy = int(stats[i, cv2.CC_STAT_TOP])
        gw = int(stats[i, cv2.CC_STAT_WIDTH])
        gh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= 12 and gh >= min_h and gw >= 3:
            cands.append((gx, gy, gw, gh))

    if not cands:
        return 0

    cands.sort(key=lambda g: g[0])
    # Take the rightmost tightly-spaced 1-2 digit cluster (avoid merging a word-separated 't' in 'fret 4')
    tight_gap = max(2, int(round(th * 0.20)))
    right_cl: list[tuple[int, int, int, int]] = [cands[-1]]
    for g in reversed(cands[:-1]):
        nxt = right_cl[0]
        gap = nxt[0] - (g[0] + g[2])
        if gap <= tight_gap and len(right_cl) < 2:
            right_cl.insert(0, g)
        else:
            break

    mat, lbls = _digit_bank()
    digits = ""
    for gx, gy, gw, gh in right_cl:
        sub = tail[
            max(0, gy - 1) : min(tail.shape[0], gy + gh + 1),
            max(0, gx - 1) : min(tail.shape[1], gx + gw + 1),
        ]
        v = _norm_digit(sub).reshape(-1)
        vn = float(np.linalg.norm(v))
        if vn < 1e-4:
            return 0
        sims = mat @ (v / vn)
        bi = int(np.argmax(sims))
        if float(sims[bi]) < 0.72:
            return 0
        digits += lbls[bi]

    val = int(digits)
    return val if 1 <= val <= 12 else 0


__all__ = ['BothModeVisualFeatures', 'detect_both_mode_beat_dots', 'detect_both_mode_visual_features', 'detect_is_empty_tab_in_both_crop', 'detect_is_empty_tab_in_both_crop_auto', 'detect_multi_bar_rest_count', 'detect_track_capo_from_first_bar']
