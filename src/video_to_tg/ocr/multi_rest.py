"""Generic OpenCV helpers for notation+TAB ('both') measures:
1. Multi-bar rest detection (thick horizontal bar in 5-line notation + bold count above staff).
2. Track Capo label detection ('Capo. fret N' / 'Capo N' above the first measure).
3. Empty TAB verification inside 'both' crops (prevents VLM fret hallucinations on rest bars).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from video_to_tg.ocr.bar_number import _digit_bank, _norm_digit
from video_to_tg.vision.roi_detector import (
    _find_best_string_group,
    _find_horizontal_line_rows_both_polarities,
)


def _erase_horizontal_lines(dark_u8: np.ndarray, line_ys: list[float]) -> np.ndarray:
    """Erase thin 1..3px horizontal staff lines while keeping strokes crossing them vertically."""
    out = dark_u8.copy()
    h = out.shape[0]
    for sy in line_ys:
        yi = int(round(sy))
        ya, yb = max(0, yi - 1), min(h, yi + 2)
        above = out[max(0, ya - 2) : ya, :] > 0 if ya > 0 else np.zeros((1, out.shape[1]), dtype=bool)
        below = out[yb : min(h, yb + 2), :] > 0 if yb < h else np.zeros((1, out.shape[1]), dtype=bool)
        keep = above.any(axis=0) & below.any(axis=0)
        out[ya:yb, :][:, ~keep] = 0
    return out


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

    # Locate left & right barlines inside the TAB staff
    col_cov = (dark[y_s1 : y_s6 + 1, :] > 0).mean(axis=0)
    left_cands = np.where(col_cov[: max(1, int(w * 0.25))] > 0.72)[0]
    right_cands = np.where(col_cov[int(w * 0.75) :] > 0.72)[0] + int(w * 0.75)
    lx = int(left_cands[-1]) if len(left_cands) else 0
    rx = int(right_cands[0]) if len(right_cands) else w - 1

    # Skip past any repeat dots immediately inside a repeat barline (~0.8*sp)
    bx0 = min(w - 1, lx + max(6, int(round(tab_spacing * 0.55))))
    bx1 = max(bx0 + 1, rx - max(6, int(round(tab_spacing * 0.55))))
    if bx1 - bx0 < 12:
        return False

    clean = _erase_horizontal_lines(dark, tab_ys_in_crop)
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


@dataclass(frozen=True)
class BothModeVisualFeatures:
    """Visual features extracted from a notation+TAB ('both') measure crop."""

    beat_dots: tuple[bool, ...]
    tab_beat_count: int
    notation_stem_count: int
    has_right_notation_rest: bool
    above_tab_label_beat_indices: tuple[int, ...] = ()
    above_tab_label_spans: tuple[tuple[int, int], ...] = ()
    beat_dot_counts: tuple[int, ...] = ()
    has_trailing_notation_rest: bool = False
    fade_in_beat_indices: tuple[int, ...] = ()
    beat_hollow_noteheads: tuple[bool, ...] = ()
    beat_stroke_directions: tuple[str, ...] = ()


def _detect_five_line_notation_ys(
    gray: np.ndarray,
    bg: float,
    top_y1: int,
    lx: int,
    rx: int,
    tab_sp: float,
) -> tuple[list[float], float] | None:
    """Locate the 5 equally-spaced horizontal notation staff lines in ``gray[:top_y1, lx:rx]``.

    Uses a strict horizontal-coverage threshold so curved tie arcs above/below the staff
    never masquerade as staff lines.
    """
    xa = max(0, lx + 2)
    xb = max(xa + 1, rx - 2)
    staff_ink = (bg - gray[:top_y1, xa:xb].astype(np.float32)) > 32.0
    row_cov = staff_ink.mean(axis=1)
    staff_rows = np.where(row_cov >= 0.65)[0]
    if len(staff_rows) < 5:
        staff_rows = np.where(row_cov >= 0.40)[0]
    if len(staff_rows) < 5:
        return None

    line_cs: list[float] = []
    rs = int(staff_rows[0])
    rp = rs
    for r in staff_rows[1:]:
        ri = int(r)
        if ri <= rp + 2:
            rp = ri
        else:
            line_cs.append(0.5 * (rs + rp))
            rs = ri
            rp = ri
    line_cs.append(0.5 * (rs + rp))

    best_5: list[float] | None = None
    best_err = 1e9
    for i in range(len(line_cs)):
        for j in range(i + 1, min(len(line_cs), i + 4)):
            sp = line_cs[j] - line_cs[i]
            if not (tab_sp * 0.42 <= sp <= tab_sp * 1.15):
                continue
            grp5 = [line_cs[i], line_cs[j]]
            err = 0.0
            for _k in range(2, 5):
                exp = grp5[-1] + sp
                nearest = min(line_cs[j + 1 :], key=lambda y: abs(y - exp), default=None)
                if nearest is None or abs(nearest - exp) > max(2.5, sp * 0.22):
                    break
                err += abs(nearest - exp)
                grp5.append(nearest)
            if len(grp5) == 5 and err < best_err:
                best_err = err
                best_5 = grp5

    if best_5 is None:
        return None
    not_sp = (best_5[-1] - best_5[0]) / 4.0
    return best_5, float(not_sp)


def detect_both_mode_visual_features(crop_rgb: np.ndarray) -> BothModeVisualFeatures | None:
    """Extract beat augmentation dots, TAB beat column count, notation stem count, and right-side rest presence.

    Aligns 5-line notation features directly against the 6-string TAB fret-digit columns (which contain
    no clefs, key signatures, or accidentals) for high-precision rhythmic verification in ``both`` mode.
    """
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY) if crop_rgb.ndim == 3 else crop_rgb
    h, w = gray.shape
    if h < 100 or w < 60:
        return None

    # 1. Locate 6-string TAB staff in lower half
    bot_y0 = int(h * 0.42)
    bot_lines, _ = _find_horizontal_line_rows_both_polarities(gray[bot_y0:, :], min_run_ratio=0.12)
    tab_found = _find_best_string_group(bot_lines, target_strings=6)
    if tab_found is None:
        return None
    tab_grp, tab_sp, _ = tab_found
    tab_ys = [g[0] + bot_y0 for g in tab_grp]
    top_y1 = max(20, int(round(tab_ys[0] - tab_sp * 1.1)))

    bg = float(np.percentile(gray, 90))
    dark = ((bg - gray.astype(np.float32)) > 70.0).astype(np.uint8) * 255

    # 2. Locate barlines in the 6-string TAB staff (excluding wavy brush/arpeggio arrows whose
    #    arrowheads protrude above tab_ys[0] or below tab_ys[-1]).
    ty0, ty1 = int(round(tab_ys[0])), int(round(tab_ys[-1]))
    col_cov = (dark[ty0 : ty1 + 1, :] > 0).mean(axis=0)
    left_c = np.where(col_cov[: max(1, int(w * 0.28))] > 0.72)[0]
    above_y0 = max(0, ty0 - max(10, int(round(tab_sp * 0.85))))
    above_y1 = max(above_y0 + 1, ty0 - 3)
    below_y0 = min(h - 1, ty1 + 4)
    below_y1 = min(h, ty1 + max(10, int(round(tab_sp * 0.85))))
    left_bar_cols = [
        int(cx)
        for cx in left_c
        if not (
            (dark[above_y0:above_y1, max(0, int(cx) - 2) : min(w, int(cx) + 3)] > 0).any()
            or (dark[below_y0:below_y1, max(0, int(cx) - 2) : min(w, int(cx) + 3)] > 0).any()
        )
    ]
    right_c = np.where(col_cov[int(w * 0.75) :] > 0.72)[0] + int(w * 0.75)
    lx = int(left_bar_cols[-1]) if left_bar_cols else (int(left_c[0]) if len(left_c) else 0)
    rx = int(right_c[0]) if len(right_c) else w - 1

    # 3. Locate the 5 equally-spaced notation staff lines in upper half (immune to curved tie arcs)
    not_res = _detect_five_line_notation_ys(gray, bg, top_y1, lx, rx, tab_sp)
    if not_res is None:
        return None
    not_ys, not_sp = not_res

    # 4. Cluster fret-digit X columns on the 6-string TAB staff (strip long horizontal string lines)
    h_line_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, int(round(tab_sp * 0.95))), 1))
    long_h = cv2.morphologyEx(dark, cv2.MORPH_OPEN, h_line_kern)
    no_lines = cv2.subtract(dark, long_h)

    band_y0 = max(0, int(round(tab_ys[0] - tab_sp * 0.45)))
    band_y1 = min(h, int(round(tab_ys[-1] + tab_sp * 0.45)))
    bx0 = min(w - 1, lx + max(8, int(round(tab_sp * 0.7))))
    bx1 = max(bx0 + 1, rx - max(6, int(round(tab_sp * 0.5))))
    if bx1 - bx0 < 12 or band_y1 <= band_y0:
        return None
    tab_band = no_lines[band_y0:band_y1, bx0:bx1]

    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(tab_band, connectivity=8)
    glyph_xs: list[float] = []
    for i in range(1, n_lbl):
        gx = int(stats[i, cv2.CC_STAT_LEFT])
        gw = int(stats[i, cv2.CC_STAT_WIDTH])
        gh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 12 or gh < tab_sp * 0.40 or gh > tab_sp * 1.35 or gw > tab_sp * 1.4:
            continue
        if gw <= 5 and gh <= 6:
            continue
        glyph_xs.append(bx0 + gx + 0.5 * gw)

    if not glyph_xs:
        return None
    glyph_xs.sort()
    cols: list[list[float]] = [[glyph_xs[0]]]
    for gx in glyph_xs[1:]:
        if gx - cols[-1][-1] <= tab_sp * 1.15:
            cols[-1].append(gx)
        else:
            cols.append([gx])
    beat_xs = [float(np.median(c)) for c in cols]

    # 5. Find isolated circular augmentation dots in the 5-line notation band
    not_clean = _erase_horizontal_lines(dark[:top_y1, :], not_ys)
    ny_lo = max(0, int(round(not_ys[0] - not_sp * 4.5)))
    ny_hi = min(top_y1, int(round(not_ys[-1] + not_sp * 4.5)))
    n_c, _, cstats, _ = cv2.connectedComponentsWithStats(not_clean[ny_lo:ny_hi, :], connectivity=8)
    dots: list[tuple[float, float]] = []
    max_dot_d = max(6, int(round(not_sp * 0.65)))
    for i in range(1, n_c):
        gx = int(cstats[i, cv2.CC_STAT_LEFT])
        gy = int(cstats[i, cv2.CC_STAT_TOP])
        gw = int(cstats[i, cv2.CC_STAT_WIDTH])
        gh = int(cstats[i, cv2.CC_STAT_HEIGHT])
        area = int(cstats[i, cv2.CC_STAT_AREA])
        cx = gx + 0.5 * gw
        cy = ny_lo + gy + 0.5 * gh
        if cx <= lx + max(14, int(round(not_sp * 1.5))) or cx >= rx - 3:
            continue
        if 2 <= gw <= max_dot_d and 2 <= gh <= max_dot_d and 5 <= area <= 36:
            ar = max(gw, gh) / float(min(gw, gh))
            fill = area / float(gw * gh)
            if ar <= 1.65 and fill >= 0.55:
                dots.append((cx, cy))

    dot_counts: list[int] = []
    for bi, bx in enumerate(beat_xs):
        nxt_x = beat_xs[bi + 1] if bi + 1 < len(beat_xs) else float(rx)
        lo_x = bx + not_sp * 0.55
        hi_x = min(bx + not_sp * 3.0, nxt_x - not_sp * 0.55)
        matched = [d for d in dots if lo_x <= d[0] <= hi_x]
        if not matched:
            dot_counts.append(0)
            continue
        # Detect double-dotted note: two horizontally paired dots on the same notehead row
        has_double_pair = any(
            not_sp * 0.45 <= (b[0] - a[0]) <= not_sp * 1.35 and abs(b[1] - a[1]) <= 2.5
            for a in matched
            for b in matched
        )
        dot_counts.append(2 if has_double_pair else 1)
    has_dot = [c > 0 for c in dot_counts]

    # 6. Count straight vertical note stems on the 5-line notation staff at/right of beat 0
    #    (excludes sharps/flats to the left of beat 0 and barlines)
    stem_h = max(24, int(round(not_sp * 2.8)))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, stem_h))
    v_open = cv2.morphologyEx(dark[:top_y1, :], cv2.MORPH_OPEN, v_kern)
    nv, _, vstats, _ = cv2.connectedComponentsWithStats(v_open, connectivity=8)
    stem_xs: list[int] = []
    min_stem_x = max(lx + 10, int(round(beat_xs[0] - not_sp * 0.95)))
    for i in range(1, nv):
        sx = int(vstats[i, cv2.CC_STAT_LEFT])
        sw = int(vstats[i, cv2.CC_STAT_WIDTH])
        cx = sx + sw // 2
        if sw > 4 or cx < min_stem_x or cx >= rx - 8:
            continue
        stem_xs.append(cx)
    stem_xs.sort()
    merged_stems: list[int] = []
    for sx in stem_xs:
        if not merged_stems or sx - merged_stems[-1] > 4:
            merged_stems.append(sx)

    # 7. Check whether any rest glyph (thick half/whole rest or tall quarter/8th rest, excluding
    #    thin horizontal tie curves) appears strictly to the right of beat 0 (and also strictly
    #    to the right of the last TAB beat) on the 5-line staff.
    def _has_rest_in_x_range(x_lo: int, x_hi: int) -> bool:
        if x_hi - x_lo < 12 or rny1 <= rny0:
            return False
        rband = not_clean[rny0:rny1, x_lo:x_hi]
        nr, labels_r, rstats, _ = cv2.connectedComponentsWithStats(rband, connectivity=8)
        for i in range(1, nr):
            gx = int(rstats[i, cv2.CC_STAT_LEFT])
            gy = int(rstats[i, cv2.CC_STAT_TOP])
            gw = int(rstats[i, cv2.CC_STAT_WIDTH])
            gh = int(rstats[i, cv2.CC_STAT_HEIGHT])
            area = int(rstats[i, cv2.CC_STAT_AREA])
            if area < 18:
                continue
            sub = labels_r[gy : gy + gh, gx : gx + gw] == i
            col_t = sub.sum(axis=0)
            mean_t = float(col_t[col_t > 0].mean()) if (col_t > 0).any() else 0.0
            if gw >= not_sp * 1.5 and mean_t <= 3.2:
                continue  # thin horizontal tie curve
            if mean_t >= 3.8 or gh >= not_sp * 1.3:
                return True
        return False

    rx0 = min(w - 1, int(round(beat_xs[0] + not_sp * 2.4)))
    rx1 = max(rx0 + 1, rx - 6)
    rny0 = max(0, int(round(not_ys[0] - not_sp * 0.8)))
    rny1 = min(top_y1, int(round(not_ys[-1] + not_sp * 0.8)))
    has_right_rest = _has_rest_in_x_range(rx0, rx1)
    trx0 = min(w - 1, int(round(beat_xs[-1] + not_sp * 2.2)))
    has_trailing_rest = _has_rest_in_x_range(trx0, rx1)

    # 8. Detect printed technique labels & dashed spans (e.g. 'P.M. ----|', 'let ring') in the
    #    clean lane directly above the 6-string TAB staff and map each span's true ink left/right
    #    bounds onto the TAB beat column indices (excluding narrow single-letter 'H'/'P' marks).
    ly0 = max(0, int(round(tab_ys[0] - tab_sp * 2.6)))
    ly1 = max(ly0 + 1, int(round(tab_ys[0] - tab_sp * 0.8)))
    label_spans: list[tuple[int, int]] = []
    if ly1 - ly0 >= 10:
        lband = ((bg - gray[ly0:ly1, :].astype(np.float32)) > 65.0).astype(np.uint8) * 255
        # Mask out left/right barline edges
        lband[:, : max(0, lx + 4)] = 0
        lband[:, max(0, rx - 4) :] = 0
        merged_lbl = cv2.dilate(lband, cv2.getStructuringElement(cv2.MORPH_RECT, (14, 3)))
        nl, _, lstats, _ = cv2.connectedComponentsWithStats(merged_lbl, connectivity=8)
        min_true_w = max(20, int(round(tab_sp * 1.45)))
        for i in range(1, nl):
            gx = int(lstats[i, cv2.CC_STAT_LEFT])
            gw = int(lstats[i, cv2.CC_STAT_WIDTH])
            gh = int(lstats[i, cv2.CC_STAT_HEIGHT])
            area = int(lstats[i, cv2.CC_STAT_AREA])
            if gw < 20 or gh < 8 or area < 100:
                continue
            sub_ink = lband[:, gx : gx + gw]
            ink_cols = np.where(sub_ink.any(axis=0))[0]
            if len(ink_cols) == 0:
                continue
            x0_true = gx + int(ink_cols[0])
            x1_true = gx + int(ink_cols[-1])
            if (x1_true - x0_true) < min_true_w:
                continue
            # Anchor start near the label head ('P.M.' / 'let ring' sits centered over its start beat)
            # and anchor end at the rightmost dash/hook ink coordinate.
            start_anchor = x0_true + tab_sp * 0.9
            bi_start = min(range(len(beat_xs)), key=lambda k: abs(beat_xs[k] - start_anchor))
            bi_end = min(range(len(beat_xs)), key=lambda k: abs(beat_xs[k] - float(x1_true)))
            if bi_end < bi_start:
                bi_end = bi_start
            if (x0_true - tab_sp) <= beat_xs[bi_start] <= (x1_true + tab_sp):
                span = (bi_start, bi_end)
                if span not in label_spans:
                    label_spans.append(span)
    label_spans.sort()
    label_beat_idxs = sorted({s for s, _ in label_spans})

    # 9. Detect fade-in '<' crescendo hairpin glyphs directly above any beat (either in the
    #    above-TAB lane or the above-notation lane) so hallucinated VLM 'fade' tokens on plain
    #    arpeggiated/tied chords can be reliably rejected while genuine fade-ins are preserved.
    def _is_fade_in_hairpin(comp_mask: np.ndarray) -> bool:
        ch, cw = comp_mask.shape
        if cw < 8 or ch < 5 or cw > int(round(tab_sp * 3.2)) or ch > int(round(tab_sp * 1.6)):
            return False
        lc = max(1, int(round(cw * 0.30)))
        rc = max(1, int(round(cw * 0.30)))
        left_ys = np.where(comp_mask[:, :lc])[0]
        right_ys = np.where(comp_mask[:, cw - rc :])[0]
        if len(left_ys) == 0 or len(right_ys) == 0:
            return False
        left_span = int(left_ys.max() - left_ys.min())
        right_span = int(right_ys.max() - right_ys.min())
        if right_span < max(4, left_span + 2):
            return False
        # Rightmost 30% of '<' must open into two prongs with an interior empty gap
        r_row_any = comp_mask[:, cw - rc :].any(axis=1)
        ry_lo, ry_hi = int(right_ys.min()), int(right_ys.max())
        return bool(ry_hi - ry_lo >= 3 and not r_row_any[ry_lo + 1 : ry_hi].all())

    fade_beat_idxs: list[int] = []
    fade_bands: list[tuple[int, int]] = []
    ft_y0 = max(0, int(round(tab_ys[0] - tab_sp * 2.6)))
    ft_y1 = max(ft_y0 + 1, int(round(tab_ys[0] - tab_sp * 0.75)))
    if ft_y1 - ft_y0 >= 6:
        fade_bands.append((ft_y0, ft_y1))
    fn_y0 = max(0, int(round(not_ys[0] - not_sp * 3.8)))
    fn_y1 = max(fn_y0 + 1, int(round(not_ys[0] - not_sp * 0.85)))
    if fn_y1 - fn_y0 >= 6:
        fade_bands.append((fn_y0, fn_y1))
    for fy0, fy1 in fade_bands:
        fband = ((bg - gray[fy0:fy1, :].astype(np.float32)) > 60.0).astype(np.uint8) * 255
        fband[:, : max(0, lx + 4)] = 0
        fband[:, max(0, rx - 4) :] = 0
        nf, flabels, fstats, _ = cv2.connectedComponentsWithStats(fband, connectivity=8)
        for i in range(1, nf):
            gx = int(fstats[i, cv2.CC_STAT_LEFT])
            gy = int(fstats[i, cv2.CC_STAT_TOP])
            gw = int(fstats[i, cv2.CC_STAT_WIDTH])
            gh = int(fstats[i, cv2.CC_STAT_HEIGHT])
            if gw < 8 or gh < 5:
                continue
            sub_m = flabels[gy : gy + gh, gx : gx + gw] == i
            if not _is_fade_in_hairpin(sub_m):
                continue
            fcx = gx + 0.5 * gw
            bi_near = min(range(len(beat_xs)), key=lambda k: abs(beat_xs[k] - fcx))
            if abs(beat_xs[bi_near] - fcx) <= tab_sp * 1.4 and bi_near not in fade_beat_idxs:
                fade_beat_idxs.append(bi_near)
    fade_beat_idxs.sort()

    # 10. Detect hollow noteheads (half / whole noteheads with enclosed white center) on the
    #     5-line notation staff aligned to each TAB beat column.
    hny_lo = max(0, int(round(not_ys[0] - not_sp * 3.5)))
    hny_hi = min(top_y1, int(round(not_ys[-1] + not_sp * 3.5)))
    not_dark_band = dark[hny_lo:hny_hi, :]
    beat_hollow: list[bool] = []
    max_hole_w = max(6, int(round(not_sp * 1.35)))
    max_hole_h = max(4, int(round(not_sp * 0.95)))
    for bx in beat_xs:
        hx0 = max(lx + 4, int(round(bx - not_sp * 1.4)))
        hx1 = min(rx - 4, int(round(bx + not_sp * 1.4)))
        if hx1 - hx0 < 6 or hny_hi <= hny_lo:
            beat_hollow.append(False)
            continue
        inv_patch = (not_dark_band[:, hx0:hx1] == 0).astype(np.uint8) * 255
        nh, _, hstats, _ = cv2.connectedComponentsWithStats(inv_patch, connectivity=4)
        ph, pw = inv_patch.shape
        hole_cnt = 0
        for i in range(1, nh):
            gx = int(hstats[i, cv2.CC_STAT_LEFT])
            gy = int(hstats[i, cv2.CC_STAT_TOP])
            gw = int(hstats[i, cv2.CC_STAT_WIDTH])
            gh = int(hstats[i, cv2.CC_STAT_HEIGHT])
            area = int(hstats[i, cv2.CC_STAT_AREA])
            if gx == 0 or gy == 0 or gx + gw >= pw or gy + gh >= ph:
                continue
            if 4 <= gw <= max_hole_w and 2 <= gh <= max_hole_h and 8 <= area <= 85:
                hole_cnt += 1
        beat_hollow.append(hole_cnt >= 1)

    # 11. Detect wavy vertical brush/arpeggio stroke arrows immediately left of TAB chord columns.
    #     An upward TAB arrow (arrowhead at top, pointing string 6 -> string 1) is a guitar downstroke
    #     ('down'); a downward TAB arrow (arrowhead at bottom) is an upstroke ('up').
    arr_y0 = max(0, int(round(tab_ys[0] - tab_sp * 1.15)))
    arr_y1 = min(h, int(round(tab_ys[-1] + tab_sp * 1.15)))
    ax0 = min(w - 1, lx + 4)
    ax1 = max(ax0 + 1, rx - 4)
    arrows: list[tuple[float, str]] = []
    if ax1 - ax0 >= 10 and arr_y1 > arr_y0:
        arr_band = no_lines[arr_y0:arr_y1, ax0:ax1]
        na, alabels, astats, _ = cv2.connectedComponentsWithStats(arr_band, connectivity=8)
        for i in range(1, na):
            gx = int(astats[i, cv2.CC_STAT_LEFT])
            gy = int(astats[i, cv2.CC_STAT_TOP])
            gw = int(astats[i, cv2.CC_STAT_WIDTH])
            gh = int(astats[i, cv2.CC_STAT_HEIGHT])
            area = int(astats[i, cv2.CC_STAT_AREA])
            if gh >= tab_sp * 2.4 and 5 <= gw <= tab_sp * 1.5 and area >= gh * 1.8:
                sub = alabels[gy : gy + gh, gx : gx + gw] == i
                tip_h = max(4, int(gh * 0.18))
                top_w = int(sub[:tip_h, :].any(axis=0).sum())
                bot_w = int(sub[gh - tip_h :, :].any(axis=0).sum())
                ax = ax0 + gx + 0.5 * gw
                if top_w >= bot_w + 2 and top_w >= 7:
                    arrows.append((ax, "down"))
                elif bot_w >= top_w + 2 and bot_w >= 7:
                    arrows.append((ax, "up"))
    beat_strokes: list[str] = []
    for bx in beat_xs:
        matched_s = [a[1] for a in arrows if (bx - tab_sp * 2.2) <= a[0] <= (bx - tab_sp * 0.25)]
        beat_strokes.append(matched_s[0] if matched_s else "")

    return BothModeVisualFeatures(
        beat_dots=tuple(has_dot),
        tab_beat_count=len(beat_xs),
        notation_stem_count=len(merged_stems),
        has_right_notation_rest=has_right_rest,
        above_tab_label_beat_indices=tuple(label_beat_idxs),
        above_tab_label_spans=tuple(label_spans),
        beat_dot_counts=tuple(dot_counts),
        has_trailing_notation_rest=has_trailing_rest,
        fade_in_beat_indices=tuple(fade_beat_idxs),
        beat_hollow_noteheads=tuple(beat_hollow),
        beat_stroke_directions=tuple(beat_strokes),
    )


def detect_both_mode_beat_dots(crop_rgb: np.ndarray) -> tuple[bool, ...] | None:
    """Convenience wrapper returning per-beat augmentation dot booleans for a ``both`` crop."""
    feat = detect_both_mode_visual_features(crop_rgb)
    return feat.beat_dots if feat is not None else None

