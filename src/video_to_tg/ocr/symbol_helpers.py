"""Lightweight OpenCV visual verifiers for TAB symbols that VLMs occasionally misread.

Provides three high-precision geometric verifiers on white-background RGB measure crops:
1. ``detect_visual_tremolos_in_crop``: Detects 2- or 3-slash tremolo picking marks (``//`` / ``///``)
   crossing a vertical note stem and identifies any TAB string line directly occluded by the slashes.
2. ``detect_x_and_zero_strings_in_crop``: Distinguishes dead-note ``X`` glyphs (solid crossing center,
   hollow cardinal edges) from open-string ``0`` glyphs (hollow center, solid left/right/top/bottom walls)
   even when ``X`` is wrapped inside a whole-note oval or tied parentheses ``(X)``.
3. ``detect_visual_ties_in_crop``: Detects cross-barline tie arcs (left incoming / right outgoing) per
   string and interior in-measure tie arc x-positions to recover dropped 5–6 string chord ties and reject
   hallucinated ties on adjacent printed chords.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from video_to_tg.vision.roi_detector import _find_best_string_group, _find_horizontal_line_rows_both_polarities


@dataclass(frozen=True)
class DetectedVisualTremolo:
    """A visually detected tremolo-picking slash cluster (// or ///) on a note stem."""

    stem_x_ratio: float
    slashes: int
    tremolo_duration: Literal[8, 16, 32]
    occupied_string: int | None  # 1..6 if the slashes directly sit on a string line


@dataclass(frozen=True)
class StringGlyphSummary:
    """Detected X-cross and hollow-0 glyph X-ratios on each TAB string (1..6), plus note stems & rests."""

    x_ratios_by_string: dict[int, list[float]]
    zero_ratios_by_string: dict[int, list[float]]
    stem_x_ratios: tuple[float, ...] = ()
    non_x_strings_by_stem: tuple[frozenset[int], ...] = ()
    rest_x_ratios: tuple[float, ...] = ()
    half_note_stem_x_ratios: tuple[float, ...] = ()


@dataclass(frozen=True)
class DetectedVisualTies:
    """Visually verified cross-barline and in-measure tie arcs on a measure crop."""

    left_tie_strings: frozenset[int]
    right_tie_strings: frozenset[int]
    interior_arc_x_ratios: tuple[float, ...]


def _erase_thin_string_lines(dark: np.ndarray, string_ys: list[float]) -> np.ndarray:
    """Erase 1..3px horizontal TAB string lines while preserving thicker strokes & glyphs."""
    out = dark.copy()
    h = out.shape[0]
    for sy in string_ys:
        yi = int(round(sy))
        ya, yb = max(0, yi - 1), min(h, yi + 2)
        above = out[max(0, ya - 2) : ya, :] > 0 if ya > 0 else np.zeros((1, out.shape[1]), dtype=bool)
        below = out[yb : min(h, yb + 2), :] > 0 if yb < h else np.zeros((1, out.shape[1]), dtype=bool)
        keep = above.any(axis=0) & below.any(axis=0)
        out[ya:yb, :][:, ~keep] = 0
    return out


def _locate_strings_and_dark(crop_rgb: np.ndarray) -> tuple[list[float], float, np.ndarray] | None:
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY) if crop_rgb.ndim == 3 else crop_rgb
    h, w = gray.shape
    if h < 80 or w < 60:
        return None
    light_lines, _ = _find_horizontal_line_rows_both_polarities(gray, min_run_ratio=0.14)
    found = _find_best_string_group(light_lines, target_strings=6)
    if found is None:
        return None
    group, spacing, _ = found
    string_ys = [float(g[0]) for g in group]
    bg = float(np.percentile(gray, 90))
    dark = ((bg - gray.astype(np.float32)) > 70.0).astype(np.uint8) * 255
    return string_ys, float(spacing), dark


def detect_visual_tremolos_in_crop(crop_rgb: np.ndarray) -> list[DetectedVisualTremolo]:
    """Detect tremolo-picking double/triple slashes (``//`` or ``///``) crossing a vertical stem."""
    located = _locate_strings_and_dark(crop_rgb)
    if located is None:
        return []
    string_ys, spacing, dark = located
    h, w = dark.shape
    clean = _erase_thin_string_lines(dark, string_ys)

    y_s1 = int(round(string_ys[0]))
    y_s6 = int(round(string_ys[5]))
    stem_len = max(18, int(round(spacing * 1.4)))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, stem_len))
    v_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, v_kern)

    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(v_lines, connectivity=8)
    hits: list[DetectedVisualTremolo] = []

    def _find_thick_bars(prof: np.ndarray) -> list[tuple[int, int, float]]:
        bars: list[tuple[int, int, float]] = []
        in_run = False
        start = 0
        for y_i, val in enumerate(prof):
            if val >= 0.72 and not in_run:
                in_run = True
                start = y_i
            elif val < 0.72 and in_run:
                in_run = False
                if 3 <= (y_i - start) <= 12:
                    bars.append((start, y_i - 1, 0.5 * (start + y_i - 1)))
        if in_run and 3 <= (len(prof) - start) <= 12:
            bars.append((start, len(prof) - 1, 0.5 * (start + len(prof) - 1)))
        return bars

    for i in range(1, n_lbl):
        sx = int(stats[i, cv2.CC_STAT_LEFT])
        sy = int(stats[i, cv2.CC_STAT_TOP])
        sw = int(stats[i, cv2.CC_STAT_WIDTH])
        sh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if sw > 4:
            continue
        # Exclude left/right barlines and full-height staff barlines
        if sx < max(18, int(w * 0.12)) or sx > w - max(18, int(w * 0.12)):
            continue
        if sy <= y_s1 + 2 and sy + sh >= y_s6 - 2:
            continue
        if sy + sh < y_s6 + int(spacing * 0.6):
            continue

        stem_cx = sx + sw // 2
        half_w = max(8, int(round(spacing * 0.42)))
        rx0 = max(0, stem_cx - half_w)
        rx1 = min(w, stem_cx + half_w + 1)
        # Inspect along stem above any bottom horizontal beam/flag
        ry0 = max(y_s1, sy - int(round(spacing * 0.5)))
        ry1 = min(h, int(round(sy + sh - spacing * 0.65)))
        if rx1 - rx0 < 12 or ry1 - ry0 < 14:
            continue

        patch = clean[ry0:ry1, rx0:rx1]
        lcx = stem_cx - rx0
        left_band = patch[:, max(0, lcx - half_w + 1) : max(0, lcx - 2)]
        right_band = patch[:, min(patch.shape[1], lcx + 3) : min(patch.shape[1], lcx + half_w)]
        if left_band.shape[1] < 4 or right_band.shape[1] < 4:
            continue

        lbars = _find_thick_bars((left_band > 0).mean(axis=1))
        rbars = _find_thick_bars((right_band > 0).mean(axis=1))

        # Match pairs where right half is 1.5..7.0px HIGHER than left half (upward-right slash /)
        matched_ys: list[float] = []
        for _, _, lc in lbars:
            for _, _, rc in rbars:
                dy = lc - rc
                if 1.5 <= dy <= 7.0:
                    matched_ys.append(ry0 + 0.5 * (lc + rc))
                    break

        if len(matched_ys) < 2:
            continue

        matched_ys.sort()
        clusters: list[list[float]] = [[matched_ys[0]]]
        for y_val in matched_ys[1:]:
            if y_val - clusters[-1][-1] <= spacing * 0.75:
                clusters[-1].append(y_val)
            else:
                clusters.append([y_val])

        for cl in clusters:
            if len(cl) < 2:
                continue
            mean_y = float(np.mean(cl))
            s_dists = [abs(mean_y - sy_k) for sy_k in string_ys]
            nearest_idx = int(np.argmin(s_dists))
            occupied: int | None = (
                nearest_idx + 1 if s_dists[nearest_idx] <= spacing * 0.42 else None
            )
            dur_val: Literal[8, 16, 32] = 32 if len(cl) >= 3 else 16
            hits.append(
                DetectedVisualTremolo(
                    stem_x_ratio=float(stem_cx / max(1, w)),
                    slashes=len(cl),
                    tremolo_duration=dur_val,
                    occupied_string=occupied,
                )
            )

    return hits


def _detect_barline_bounds(dark: np.ndarray, string_ys: list[float]) -> tuple[int, int]:
    """Return left and right barline X coordinates (defaults to 0, w-1 when absent)."""
    w = dark.shape[1]
    y_s1 = int(round(string_ys[0]))
    y_s6 = int(round(string_ys[5]))
    col_cov = (dark[y_s1 : y_s6 + 1, :] > 0).mean(axis=0)
    left_cands = np.where(col_cov[: max(1, int(w * 0.20))] > 0.75)[0]
    right_cands = np.where(col_cov[int(w * 0.80) :] > 0.75)[0] + int(w * 0.80)
    lx = int(np.median(left_cands)) if len(left_cands) else 0
    rx = int(np.median(right_cands)) if len(right_cands) else w - 1
    return lx, rx


def detect_x_and_zero_strings_in_crop(crop_rgb: np.ndarray) -> StringGlyphSummary:
    """Detect unmistakable ``X`` (dead note) vs ``0`` (open string) glyphs and note stem X columns.

    Uses a tight vertical slice around each string (``[-0.28, +0.38] * spacing``) across the full
    interior between barlines (``[lx + 4, rx - 4]``) so ``X`` glyphs on Beat 0 / Beat 15, inside
    whole-note ovals, or inside tied parentheses ``(X)`` are all captured cleanly.
    """
    located = _locate_strings_and_dark(crop_rgb)
    if located is None:
        return StringGlyphSummary(x_ratios_by_string={}, zero_ratios_by_string={})
    string_ys, spacing, dark = located
    h, w = dark.shape
    clean = _erase_thin_string_lines(dark, string_ys)
    lx, rx = _detect_barline_bounds(dark, string_ys)

    # 1. Detect vertical note stems extending below bottom string (deduplicating 8th/16th flag curves)
    y_s1 = int(round(string_ys[0]))
    y_s6 = int(round(string_ys[5]))
    stem_len = max(14, int(round(spacing * 0.95)))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, stem_len))
    v_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, v_kern)
    n_st, _, st_stats, _ = cv2.connectedComponentsWithStats(v_lines, connectivity=8)
    raw_stems: list[tuple[float, int, int, int]] = []
    for i in range(1, n_st):
        sx = int(st_stats[i, cv2.CC_STAT_LEFT])
        sy = int(st_stats[i, cv2.CC_STAT_TOP])
        sw = int(st_stats[i, cv2.CC_STAT_WIDTH])
        sh = int(st_stats[i, cv2.CC_STAT_HEIGHT])
        if sw > 5:
            continue
        cx = sx + 0.5 * sw
        if cx <= lx + 6 or cx >= rx - 6:
            continue
        if sy + sh < y_s6 + spacing * 0.55:
            continue
        if sy <= y_s1 + 2 and sy + sh >= y_s6 - 2:
            continue
        raw_stems.append((cx, sy, sh, sy + sh))
    raw_stems.sort(key=lambda t: t[0])
    stems: list[tuple[float, int, int, int]] = []
    for cx, sy, sh, bot in raw_stems:
        if (
            stems
            and (cx - stems[-1][0]) <= spacing * 0.95
            and (bot < stems[-1][3] - spacing * 0.40 or sh < stems[-1][2] * 0.70)
        ):
            continue
        stems.append((cx, sy, sh, bot))
    stem_x_ratios = tuple(float(cx / max(1, w)) for cx, _, _, _ in stems)
    # Half-note TAB stems sit strictly below string 6 (short stub below the staff, never touching string 6)
    half_note_stem_x_ratios = tuple(
        float(cx / max(1, w))
        for cx, sy, sh, _ in stems
        if sy > y_s6 + spacing * 0.55 and sh <= spacing * 2.1
    )

    # 2. Detect X and 0 glyphs across full barline interior [lx + 4 .. rx - 4]
    bx0 = min(w - 1, lx + 4)
    bx1 = max(bx0 + 1, rx - 4)
    if bx1 - bx0 < 20:
        return StringGlyphSummary(
            x_ratios_by_string={},
            zero_ratios_by_string={},
            stem_x_ratios=stem_x_ratios,
        )

    x_map: dict[int, list[float]] = {}
    z_map: dict[int, list[float]] = {}

    for s_idx, sy in enumerate(string_ys, start=1):
        # Tight band detaches X from whole-note oval top arcs while preserving full lower V-notch & center
        by0 = max(0, int(round(sy - spacing * 0.28)))
        by1 = min(h, int(round(sy + spacing * 0.38)))
        if by1 - by0 < 10:
            continue
        band = clean[by0:by1, bx0:bx1]
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
        for i in range(1, n_lbl):
            gx = int(stats[i, cv2.CC_STAT_LEFT])
            gy = int(stats[i, cv2.CC_STAT_TOP])
            gw = int(stats[i, cv2.CC_STAT_WIDTH])
            gh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if gh < spacing * 0.42 or gw < spacing * 0.34 or gw > spacing * 1.05 or area < 24:
                continue
            sub = (labels[gy : gy + gh, gx : gx + gw] == i).astype(np.float32)
            cy0, cy1 = int(gh * 0.35), max(int(gh * 0.35) + 1, int(gh * 0.65))
            cx0, cx1 = int(gw * 0.35), max(int(gw * 0.35) + 1, int(gw * 0.65))
            center = float(sub[cy0:cy1, cx0:cx1].mean())
            bot_mid = float(sub[min(gh - 1, int(gh * 0.75)) : gh, cx0:cx1].mean())
            left_mid = float(sub[cy0:cy1, 0 : max(1, int(gw * 0.25))].mean())
            right_mid = float(sub[cy0:cy1, min(gw - 1, int(gw * 0.75)) : gw].mean())
            corners = float(
                np.mean(
                    [
                        sub[0 : max(1, int(gh * 0.28)), 0 : max(1, int(gw * 0.28))].mean(),
                        sub[0 : max(1, int(gh * 0.28)), min(gw - 1, int(gw * 0.72)) : gw].mean(),
                        sub[min(gh - 1, int(gh * 0.72)) : gh, 0 : max(1, int(gw * 0.28))].mean(),
                        sub[min(gh - 1, int(gh * 0.72)) : gh, min(gw - 1, int(gw * 0.72)) : gw].mean(),
                    ]
                )
            )
            x_ratio = float((bx0 + gx + 0.5 * gw) / max(1, w))
            # Unmistakable 'X': wide square glyph, solid crossing center, hollow left/right/bottom V-notches
            if (
                gw >= spacing * 0.60
                and center >= 0.56
                and bot_mid <= 0.22
                and left_mid <= 0.12
                and right_mid <= 0.12
                and corners >= 0.35
            ):
                x_map.setdefault(s_idx, []).append(x_ratio)
            # Unmistakable '0': hollow center, solid left & right walls, closed bottom
            elif center <= 0.10 and left_mid >= 0.45 and right_mid >= 0.45 and bot_mid >= 0.30:
                z_map.setdefault(s_idx, []).append(x_ratio)

    # 3. Record which strings have non-X printed glyph ink directly at each stem X
    # Erase vertical note stems (v_lines) first so a long stem from S1 never leaks ink onto S2..S6!
    clean_no_stems = clean.copy()
    if v_lines is not None:
        v_dil = cv2.dilate(v_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)))
        clean_no_stems[v_dil > 0] = 0
    non_x_per_stem: list[frozenset[int]] = []
    half_win = max(6, int(round(spacing * 0.38)))
    x_tol = max(0.015, (spacing * 0.55) / max(1, w))
    for sx_ratio in stem_x_ratios:
        cx_i = int(round(sx_ratio * w))
        wx0, wx1 = max(0, cx_i - half_win), min(w, cx_i + half_win + 1)
        occ: set[int] = set()
        for s_idx, sy in enumerate(string_ys, start=1):
            if any(abs(xr - sx_ratio) <= x_tol for xr in x_map.get(s_idx, ())):
                continue
            by0 = max(0, int(round(sy - spacing * 0.30)))
            by1 = min(h, int(round(sy + spacing * 0.35)))
            if by1 > by0 and wx1 > wx0:
                ink = int((clean_no_stems[by0:by1, wx0:wx1] > 0).sum())
                if ink >= max(24, int(spacing * spacing * 0.06)):
                    occ.add(s_idx)
        non_x_per_stem.append(frozenset(occ))

    # 4. Detect printed rest glyphs (quarter / 8th / 16th rests) in stem-free interior columns
    ry0 = max(0, int(round(string_ys[0] - spacing * 0.10)))
    ry1 = min(h, int(round(string_ys[5] + spacing * 0.10)))
    rx0, rx1 = min(w - 1, lx + 8), max(lx + 9, rx - 8)
    rest_xs_raw: list[float] = []
    if ry1 > ry0 and rx1 > rx0:
        rband = clean[ry0:ry1, rx0:rx1]
        n_r, _, r_stats, _ = cv2.connectedComponentsWithStats(rband, connectivity=8)
        stem_tol = max(0.035, (spacing * 1.05) / max(1, w))
        for i in range(1, n_r):
            gx = int(r_stats[i, cv2.CC_STAT_LEFT])
            gw = int(r_stats[i, cv2.CC_STAT_WIDTH])
            gh = int(r_stats[i, cv2.CC_STAT_HEIGHT])
            area = int(r_stats[i, cv2.CC_STAT_AREA])
            if area < 45 or gh < spacing * 0.70 or gw < spacing * 0.25 or gw > spacing * 1.15:
                continue
            xr = float((rx0 + gx + 0.5 * gw) / max(1, w))
            if any(abs(xr - sx) <= stem_tol for sx in stem_x_ratios):
                continue
            rest_xs_raw.append(xr)
    rest_xs_raw.sort()
    merged_rest_xs: list[float] = []
    for xr in rest_xs_raw:
        if merged_rest_xs and xr - merged_rest_xs[-1] < 0.03:
            merged_rest_xs[-1] = 0.5 * (merged_rest_xs[-1] + xr)
        else:
            merged_rest_xs.append(xr)

    return StringGlyphSummary(
        x_ratios_by_string=x_map,
        zero_ratios_by_string=z_map,
        stem_x_ratios=stem_x_ratios,
        non_x_strings_by_stem=tuple(non_x_per_stem),
        rest_x_ratios=tuple(merged_rest_xs),
        half_note_stem_x_ratios=half_note_stem_x_ratios,
    )


def detect_is_whole_rest_in_crop(
    crop_rgb: np.ndarray,
    glyphs: StringGlyphSummary | None = None,
    ties: DetectedVisualTies | None = None,
) -> bool:
    """Return True iff the measure crop is unmistakably an empty / whole-measure rest bar.

    Strict invariants guarantee 0 false positives on whole-note bars (e.g. tied whole notes,
    whole notes with digits/ovals, or bars containing time signatures / TAB clefs):
    - 0 vertical note stems, 0 cross-barline tie arcs, 0 X/0 glyphs
    - Inside the 6-string staff interior, every ink component (area >= 14) is at most one solid
      horizontal whole-rest block (aspect ratio 1.4..4.2, fill >= 0.72, height <= 0.65 * spacing).
    """
    located = _locate_strings_and_dark(crop_rgb)
    if located is None:
        return False
    string_ys, spacing, dark = located
    g = glyphs if glyphs is not None else detect_x_and_zero_strings_in_crop(crop_rgb)
    t = ties if ties is not None else detect_visual_ties_in_crop(crop_rgb)
    if g.stem_x_ratios or g.x_ratios_by_string or g.zero_ratios_by_string:
        return False
    if t.left_tie_strings or t.right_tie_strings:
        return False

    h, w = dark.shape
    clean = _erase_thin_string_lines(dark, string_ys)
    lx, rx = _detect_barline_bounds(dark, string_ys)
    # Keep strictly inside the staff band so printed bar numbers above string 1 are excluded
    sy0 = max(0, int(round(string_ys[0] - spacing * 0.15)))
    sy1 = min(h, int(round(string_ys[5] + spacing * 0.35)))
    bx0 = min(w - 1, lx + 6)
    bx1 = max(bx0 + 1, rx - 6)
    if sy1 <= sy0 or bx1 - bx0 < 16:
        return False

    band = clean[sy0:sy1, bx0:bx1]
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
    rest_blocks = 0
    for i in range(1, n_lbl):
        gy = int(stats[i, cv2.CC_STAT_TOP])
        gw = int(stats[i, cv2.CC_STAT_WIDTH])
        gh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 14:
            continue
        fill = area / float(max(1, gw * gh))
        ar = gw / float(max(1, gh))
        abs_y = sy0 + gy + 0.5 * gh
        if (
            1.4 <= ar <= 4.2
            and fill >= 0.72
            and gh <= spacing * 0.65
            and string_ys[0] <= abs_y <= string_ys[4]
        ):
            rest_blocks += 1
        else:
            return False
    return rest_blocks <= 1


def detect_visual_stroke_arrows_in_crop(crop_rgb: np.ndarray) -> tuple[float, ...]:
    """Detect genuine vertical brush-stroke arrows (↑ / ↓) inside the TAB staff band.

    A brush-stroke arrow in Guitar Pro / TuxGuitar is a tall vertical shaft spanning >= 2.0 string
    spacings inside ``[y_s1 - 0.35*sp, y_s6 + 0.45*sp]`` (NOT extending below the staff like a note
    stem) with a wider arrowhead cap at its top or bottom tip. Used to reject hallucinated
    ``stroke_down`` / ``stroke_up`` effects when no stroke arrow is drawn.
    """
    located = _locate_strings_and_dark(crop_rgb)
    if located is None:
        return ()
    string_ys, spacing, dark = located
    h, w = dark.shape
    clean = _erase_thin_string_lines(dark, string_ys)
    lx, rx = _detect_barline_bounds(dark, string_ys)

    y_s1 = int(round(string_ys[0]))
    y_s6 = int(round(string_ys[5]))
    min_shaft = max(20, int(round(spacing * 2.0)))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_shaft))
    v_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, v_kern)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(v_lines, connectivity=8)

    arrow_xs: list[float] = []
    tip_r = max(4, int(round(spacing * 0.25)))
    for i in range(1, n_lbl):
        sx = int(stats[i, cv2.CC_STAT_LEFT])
        sy = int(stats[i, cv2.CC_STAT_TOP])
        sw = int(stats[i, cv2.CC_STAT_WIDTH])
        sh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if sw > 4:
            continue
        cx = sx + sw // 2
        if cx <= lx + 8 or cx >= rx - 8:
            continue
        # Must live inside the staff band (not a downward note stem extending well below y_s6)
        if sy < y_s1 - spacing * 0.40 or (sy + sh) > y_s6 + spacing * 0.45:
            continue
        # Verify an arrowhead cap (wider dark pixels on BOTH left and right of shaft) at top or bottom tip
        lx0, lx1 = max(0, cx - tip_r), max(0, cx - 1)
        rx0, rx1 = min(w, cx + 2), min(w, cx + tip_r + 1)
        if lx1 <= lx0 or rx1 <= rx0:
            continue
        top_has_head = (
            (clean[max(0, sy - 4) : min(h, sy + tip_r + 2), lx0:lx1] > 0).sum() >= 3
            and (clean[max(0, sy - 4) : min(h, sy + tip_r + 2), rx0:rx1] > 0).sum() >= 3
        )
        bot_y = sy + sh
        bot_has_head = (
            (clean[max(0, bot_y - tip_r - 2) : min(h, bot_y + 4), lx0:lx1] > 0).sum() >= 3
            and (clean[max(0, bot_y - tip_r - 2) : min(h, bot_y + 4), rx0:rx1] > 0).sum() >= 3
        )
        if top_has_head or bot_has_head:
            arrow_xs.append(float(cx / max(1, w)))

    arrow_xs.sort()
    return tuple(arrow_xs)


def detect_visual_ties_in_crop(crop_rgb: np.ndarray) -> DetectedVisualTies:
    """Detect cross-barline tie arcs (per string 1..6) and interior in-measure tie arc x-ratios.

    Cross-barline tie arcs are thin horizontal curves crossing the left or right barline and curving
    toward their target string inside the measure. Interior tie arcs are thin horizontal curves
    strictly between the barlines, used to separate genuine local ties from hallucinated ties between
    adjacent printed chords (e.g. ``(2)`` followed by ``2``).
    """
    empty = DetectedVisualTies(
        left_tie_strings=frozenset(),
        right_tie_strings=frozenset(),
        interior_arc_x_ratios=(),
    )
    located = _locate_strings_and_dark(crop_rgb)
    if located is None:
        return empty
    string_ys, spacing, dark = located
    h, w = dark.shape
    clean = _erase_thin_string_lines(dark, string_ys)

    y_s1 = int(round(string_ys[0]))
    y_s6 = int(round(string_ys[5]))
    col_cov = (dark[y_s1 : y_s6 + 1, :] > 0).mean(axis=0)
    left_cands = np.where(col_cov[: max(1, int(w * 0.20))] > 0.75)[0]
    right_cands = np.where(col_cov[int(w * 0.80) :] > 0.75)[0] + int(w * 0.80)
    lx = int(np.median(left_cands)) if len(left_cands) else 0
    rx = int(np.median(right_cands)) if len(right_cands) else w - 1
    bar_span = max(1, rx - lx)

    def _detect_barline_side(bar_x: int, direction: int) -> frozenset[int]:
        in_a = bar_x + direction * 3
        in_b = bar_x + direction * max(20, int(round(spacing * 0.92)))
        x0, x1 = max(0, min(in_a, in_b)), min(w, max(in_a, in_b))
        if x1 - x0 < 10:
            return frozenset()

        out_a = bar_x - direction * 3
        out_b = bar_x - direction * max(6, int(round(spacing * 0.35)))
        ox0, ox1 = max(0, min(out_a, out_b)), min(w, max(out_a, out_b))

        if direction == 1:
            near_sl = slice(x0, min(x1, x0 + 7))
            far_sl = slice(max(x0, x1 - 8), x1)
        else:
            near_sl = slice(max(x0, x1 - 7), x1)
            far_sl = slice(x0, min(x1, x0 + 8))

        ry0 = max(0, int(round(string_ys[0] - spacing * 0.55)))
        ry1 = min(h, int(round(string_ys[5] + spacing * 0.55)))
        strip = clean[ry0:ry1, x0:x1] > 0
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(
            strip.astype(np.uint8), connectivity=8
        )
        hits: set[int] = set()
        strip_w = x1 - x0

        for i in range(1, n_lbl):
            gx = int(stats[i, cv2.CC_STAT_LEFT])
            gy = int(stats[i, cv2.CC_STAT_TOP])
            gw = int(stats[i, cv2.CC_STAT_WIDTH])
            gh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if gw < strip_w * 0.65 or gh > spacing * 0.50:
                continue
            # Component must reach the barline edge
            if direction == 1 and gx > 3:
                continue
            if direction == -1 and (gx + gw) < strip_w - 3:
                continue

            sub = labels[gy : gy + gh, gx : gx + gw] == i
            col_thick = sub.sum(axis=0)
            if float(col_thick[col_thick > 0].mean()) > max(4.5, spacing * 0.17):
                continue

            sn0 = max(0, (near_sl.start - x0) - gx)
            sn1 = min(gw, (near_sl.stop - x0) - gx)
            sf0 = max(0, (far_sl.start - x0) - gx)
            sf1 = min(gw, (far_sl.stop - x0) - gx)
            if sn1 <= sn0 or sf1 <= sf0:
                continue
            ys_near = np.where(sub[:, sn0:sn1])[0]
            ys_far = np.where(sub[:, sf0:sf1])[0]
            if len(ys_near) == 0 or len(ys_far) == 0:
                continue
            y_near = ry0 + gy + float(ys_near.mean())
            y_far = ry0 + gy + float(ys_far.mean())
            dy = y_far - y_near

            # Require outer-side barline continuation whenever crop margin includes outer side
            if ox1 - ox0 >= 4:
                oy0 = max(0, int(round(y_near - 4)))
                oy1 = min(h, int(round(y_near + 5)))
                out_cov = float((clean[oy0:oy1, ox0:ox1] > 0).any(axis=0).mean())
                if out_cov < 0.60:
                    continue

            best_s: int | None = None
            best_d = 1e9
            if abs(dy) >= 0.7:
                # Curved arc: dy > 0 bends down toward a string below it; dy < 0 bends up toward one above
                for s_idx, sy in enumerate(string_ys, start=1):
                    if dy > 0 and sy > y_far:
                        d = sy - y_far
                    elif dy < 0 and sy < y_far:
                        d = y_far - sy
                    else:
                        continue
                    if 0.02 * spacing <= d <= 0.45 * spacing and d < best_d:
                        best_d = d
                        best_s = s_idx
            else:
                # Very long flat whole-note tie arc spanning the whole bar: assign strictly nearest string
                # inside [0.10, 0.42] * spacing (rejects bar numbers which sit >0.55*spacing above S1)
                for s_idx, sy in enumerate(string_ys, start=1):
                    d = abs(y_far - sy)
                    if 0.10 * spacing <= d <= 0.42 * spacing and d < best_d:
                        best_d = d
                        best_s = s_idx

            if best_s is not None:
                hits.add(best_s)

        return frozenset(hits)

    left_ties = _detect_barline_side(lx, +1)
    right_ties = _detect_barline_side(rx, -1)

    # Interior in-measure tie arcs (strictly between left and right barlines)
    iy0 = max(0, int(round(string_ys[0] - spacing * 1.15)))
    iy1 = min(h, int(round(string_ys[5] + spacing * 1.15)))
    iband = clean[iy0:iy1, :].copy()
    iband[:, : min(w, lx + 4)] = 0
    iband[:, max(0, rx - 3) :] = 0
    # Remove tall vertical stems so tie arcs touching stems remain isolated horizontal curves
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, int(round(spacing * 0.90)))))
    v_stems = cv2.morphologyEx(iband, cv2.MORPH_OPEN, v_kern)
    iband[v_stems > 0] = 0

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(iband, connectivity=8)
    arc_xs: list[float] = []
    for i in range(1, n_lbl):
        gx = int(stats[i, cv2.CC_STAT_LEFT])
        gy = int(stats[i, cv2.CC_STAT_TOP])
        gw = int(stats[i, cv2.CC_STAT_WIDTH])
        gh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if gx <= lx + 6 or gx + gw >= rx - 5:
            continue
        if gw < spacing * 0.70 or gh < 3 or gh > spacing * 0.58:
            continue
        if gw / float(gh) < 1.80:
            continue
        sub = labels[gy : gy + gh, gx : gx + gw] == i
        col_thick = sub.sum(axis=0)
        mean_thick = float(col_thick[col_thick > 0].mean()) if (col_thick > 0).any() else 99.0
        if mean_thick > max(4.3, spacing * 0.165):
            continue
        q1 = max(1, gw // 4)
        q3 = min(gw - 1, (3 * gw) // 4)
        ys_l = np.where(sub[:, :q1])[0]
        ys_m = np.where(sub[:, q1:q3])[0]
        ys_r = np.where(sub[:, q3:])[0]
        if len(ys_l) == 0 or len(ys_m) == 0 or len(ys_r) == 0:
            continue
        bend_px = abs(0.5 * (float(ys_l.mean()) + float(ys_r.mean())) - float(ys_m.mean()))
        if bend_px < 1.2:
            continue
        arc_xs.append(float((gx + 0.5 * gw - lx) / float(bar_span)))

    arc_xs.sort()
    return DetectedVisualTies(
        left_tie_strings=left_ties,
        right_tie_strings=right_ties,
        interior_arc_x_ratios=tuple(arc_xs),
    )
