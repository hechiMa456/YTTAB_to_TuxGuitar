"""Automatic 6-string TAB ROI detection and page-vs-scroll progression mode classifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from video_to_tg.media.video_reader import VideoReader

ThemePolarity = Literal["light", "dark"]
ProgressionMode = Literal["page", "scroll"]
StaffMode = Literal["tab", "both"]


@dataclass(frozen=True)
class TabRoiResult:
    """Detected TAB region bounding box and staff geometry summary."""

    roi: tuple[int, int, int, int]  # (x, y, w, h)
    string_ys_in_frame: list[float]  # 6 (or N) Y positions in full-frame coords
    line_spacing: float
    theme: ThemePolarity
    confidence: float


@dataclass(frozen=True)
class TrackStaffGeometry:
    """Detected vertical layout of one guitar track (6-line TAB plus optional paired 5-line notation)."""

    track_index: int
    tab_string_ys: list[float]  # full-frame Y coordinates of the TAB strings
    tab_line_spacing: float
    notation_line_ys: list[float] | None  # full-frame Y coordinates of 5-line notation staff if present
    notation_line_spacing: float | None
    y_min: int  # full-frame top crop Y for this track
    y_max: int  # full-frame bottom crop Y for this track
    mode: StaffMode


@dataclass(frozen=True)
class ScoreLayoutResult:
    """Full score panel ROI and ordered list of vertically stacked guitar tracks."""

    full_roi: tuple[int, int, int, int]  # (x, y, w, h) spanning all tracks
    tracks: list[TrackStaffGeometry]
    theme: ThemePolarity
    confidence: float

    @property
    def is_multitrack(self) -> bool:
        return len(self.tracks) > 1

    @property
    def has_notation(self) -> bool:
        return any(t.mode == "both" for t in self.tracks)


def _extract_line_rows_from_map(
    line_map: np.ndarray,
    min_run_ratio: float,
) -> list[tuple[float, float, int, int]]:
    """Convert a 2D horizontal-line response map into ``(y_center, coverage, x_min, x_max)`` rows."""
    max_val = float(line_map.max())
    if max_val < 10.0:
        return []

    # Use a low relative threshold so thin gray strings next to bold black digits still register
    thresh = max(10.0, min(28.0, max_val * 0.22))
    mask = (line_map >= thresh).astype(np.uint8)

    row_coverage = mask.mean(axis=1)
    active_rows = np.where(row_coverage >= min_run_ratio)[0]
    if len(active_rows) == 0:
        return []

    lines: list[tuple[float, float, int, int]] = []
    start = int(active_rows[0])
    prev = start
    for r in active_rows[1:]:
        ri = int(r)
        if ri > prev + 2:
            band = mask[start : prev + 1, :]
            y_c = 0.5 * (start + prev)
            col_hits = np.where(band.any(axis=0))[0]
            if len(col_hits) > 0:
                lines.append(
                    (y_c, float(row_coverage[start : prev + 1].max()), int(col_hits[0]), int(col_hits[-1]))
                )
            start = ri
        prev = ri
    band = mask[start : prev + 1, :]
    col_hits = np.where(band.any(axis=0))[0]
    if len(col_hits) > 0:
        lines.append(
            (0.5 * (start + prev), float(row_coverage[start : prev + 1].max()), int(col_hits[0]), int(col_hits[-1]))
        )

    return lines


def _find_horizontal_line_rows_both_polarities(
    gray: np.ndarray,
    min_run_ratio: float = 0.16,
) -> tuple[list[tuple[float, float, int, int]], list[tuple[float, float, int, int]]]:
    """Return ``(dark_lines_on_light_bg, light_lines_on_dark_bg)`` candidate horizontal line rows.

    Uses a short horizontal morphological kernel (~14-24px) so guitar string lines broken into
    short dashes by dense 16th-note fret knockout boxes are STILL reliably detected!
    """
    h, w = gray.shape
    if h < 40 or w < 100:
        return [], []

    # Short horizontal kernel catches 15-25px string segments between dense 16th-note chords
    k_len = max(12, min(28, int(w * 0.015)))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
    # Vertical kernel isolates thin horizontal strokes (<= 5px tall)
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7))

    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, v_kernel)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, v_kernel)

    bh_open = cv2.morphologyEx(blackhat, cv2.MORPH_OPEN, horiz_kernel)
    th_open = cv2.morphologyEx(tophat, cv2.MORPH_OPEN, horiz_kernel)

    light_bg_lines = _extract_line_rows_from_map(bh_open, min_run_ratio=min_run_ratio)
    dark_bg_lines = _extract_line_rows_from_map(th_open, min_run_ratio=min_run_ratio)
    return light_bg_lines, dark_bg_lines


def _find_horizontal_line_rows(
    gray: np.ndarray,
    min_run_ratio: float = 0.16,
) -> list[tuple[float, float, int, int]]:
    """Return candidate horizontal line rows for the dominant polarity in an already-normalized ROI."""
    light_lines, dark_lines = _find_horizontal_line_rows_both_polarities(gray, min_run_ratio=min_run_ratio)
    # In normalized dark-on-light images, prefer dark lines on light bg if enough exist
    if len(light_lines) >= 6:
        return light_lines
    if len(dark_lines) >= 6:
        return dark_lines
    return light_lines if len(light_lines) >= len(dark_lines) else dark_lines


def _find_best_string_group(
    lines: list[tuple[float, float, int, int]],
    frame_gray: np.ndarray | None = None,
    expected_theme: ThemePolarity | None = None,
    target_strings: int = 6,
) -> tuple[list[tuple[float, float, int, int]], float, float] | None:
    """Select the best *target_strings* equally-spaced horizontal lines (a guitar TAB staff)."""
    if len(lines) < target_strings:
        return None

    lines = sorted(lines, key=lambda item: item[0])
    ys = [item[0] for item in lines]
    best_group: list[tuple[float, float, int, int]] | None = None
    best_score = -1.0
    best_spacing = 0.0

    n = len(lines)
    for i in range(n):
        for j in range(i + 1, min(n, i + 5)):
            spacing = ys[j] - ys[i]
            if spacing < 8.0 or spacing > 80.0:
                continue
            group = [lines[i], lines[j]]
            last_y = ys[j]
            tol = max(2.5, spacing * 0.16)
            for _k in range(2, target_strings):
                expected = last_y + spacing
                cand_idx = -1
                cand_err = tol
                for m in range(j + 1, n):
                    err = abs(ys[m] - expected)
                    if err < cand_err:
                        cand_err = err
                        cand_idx = m
                if cand_idx < 0:
                    break
                group.append(lines[cand_idx])
                last_y = ys[cand_idx]
            if len(group) != target_strings:
                continue

            diffs = np.diff([g[0] for g in group])
            mean_sp = float(np.mean(diffs))
            cv = float(np.std(diffs) / max(1e-6, mean_sp))
            if cv > 0.12:
                continue

            # Horizontal span must be broad (not a small UI widget or guitar fretboard snippet)
            x_min = min(g[2] for g in group)
            x_max = max(g[3] for g in group)
            span_ratio = 1.0
            bg_bonus = 0.0
            if frame_gray is not None:
                fh, fw = frame_gray.shape[:2]
                span_ratio = (x_max - x_min) / max(1.0, float(fw))
                if span_ratio < 0.40:
                    continue
                # Verify theme consistency & clean uniform TAB background inside staff band
                y0 = max(0, int(round(group[0][0])))
                y1 = min(fh, int(round(group[-1][0])) + 1)
                band = frame_gray[y0:y1, x_min:x_max]
                if band.size > 0:
                    med_luma = float(np.median(band))
                    if expected_theme == "light" and med_luma < 120.0:
                        continue
                    if expected_theme == "dark" and med_luma > 140.0:
                        continue
                    # Uniform TAB panel has very tight IQR (most pixels are pure background)
                    p25, p75 = np.percentile(band, [25, 75])
                    iqr = float(p75 - p25)
                    bg_bonus = max(0.0, 0.25 * (1.0 - min(1.0, iqr / 60.0)))

            avg_cov = float(np.mean([g[1] for g in group]))
            regularity = max(0.0, 1.0 - cv * 6.0)
            score = min(1.0, avg_cov * 0.35 + regularity * 0.40 + span_ratio * 0.15 + bg_bonus)
            if score > best_score:
                best_score = score
                best_group = group
                best_spacing = mean_sp

    if best_group is None:
        return None
    return best_group, best_spacing, min(1.0, best_score)


def detect_theme_polarity(roi_bgr: np.ndarray) -> ThemePolarity:
    """Return 'dark' if the TAB background is dark, 'light' otherwise."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr
    median_luma = float(np.median(gray))
    return "dark" if median_luma < 128.0 else "light"


def _refine_tab_vertical_bounds(
    gray: np.ndarray,
    string_ys: list[float],
    spacing: float,
    x_min: int,
    x_max: int,
    theme: ThemePolarity,
) -> tuple[int, int]:
    """Expand top/bottom padding to include chords, bar numbers, and stems without bleeding into video."""
    h = gray.shape[0]
    y_s0 = int(round(string_ys[0]))
    y_s5 = int(round(string_ys[-1]))
    # Estimate clean background luma from mid-points BETWEEN string lines (never on the string rows!)
    mid_rows = [
        int(round(0.5 * (string_ys[i] + string_ys[i + 1])))
        for i in range(len(string_ys) - 1)
    ]
    mid_samples = [gray[r, x_min:x_max] for r in mid_rows if 0 <= r < h]
    bg_luma = (
        float(np.median(np.concatenate(mid_samples)))
        if mid_samples
        else (245.0 if theme == "light" else 25.0)
    )

    # Walk upward starting above string 1 up to 4.5*spacing while rows remain inside the TAB panel.
    # Require 4 consecutive non-bg rows so a thin text/slur/beam line never stops expansion early.
    max_top = max(0, y_s0 - int(round(spacing * 4.5)))
    y_min = max(0, y_s0 - int(round(spacing * 2.2)))
    non_bg_run = 0
    for y in range(max(0, y_s0 - 5), max_top - 1, -1):
        row = gray[y, x_min:x_max]
        # Background quantile (75th for light, 25th for dark) ignores dark ink/beams/text!
        ref_val = float(np.percentile(row, 75 if theme == "light" else 25))
        if abs(ref_val - bg_luma) > 40.0:
            non_bg_run += 1
            if non_bg_run >= 4:
                y_min = min(y_s0, y + non_bg_run)
                break
        else:
            non_bg_run = 0
            y_min = y

    # Walk downward starting below string 6 up to 5.5*spacing (captures full stems/beams/rests!)
    max_bot = min(h, y_s5 + int(round(spacing * 5.5)))
    y_max = min(h, y_s5 + int(round(spacing * 2.2)))
    non_bg_run = 0
    for y in range(min(h - 1, y_s5 + 5), max_bot):
        row = gray[y, x_min:x_max]
        ref_val = float(np.percentile(row, 75 if theme == "light" else 25))
        if abs(ref_val - bg_luma) > 40.0:
            non_bg_run += 1
            if non_bg_run >= 4:
                y_max = max(y_s5 + 1, y - non_bg_run + 1)
                break
        else:
            non_bg_run = 0
            y_max = y + 1

    return y_min, y_max


def detect_tab_roi_from_frame(
    frame_bgr: np.ndarray,
    num_strings: int = 6,
) -> TabRoiResult | None:
    """Detect the 6-string TAB staff ROI from a single BGR frame (searches both light & dark themes)."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    light_lines, dark_lines = _find_horizontal_line_rows_both_polarities(gray, min_run_ratio=0.16)

    cand_light = _find_best_string_group(
        light_lines, frame_gray=gray, expected_theme="light", target_strings=num_strings
    )
    cand_dark = _find_best_string_group(
        dark_lines, frame_gray=gray, expected_theme="dark", target_strings=num_strings
    )

    chosen: tuple[list[tuple[float, float, int, int]], float, float, ThemePolarity] | None = None
    if cand_light is not None and cand_dark is not None:
        if cand_light[2] >= cand_dark[2]:
            chosen = (*cand_light, "light")
        else:
            chosen = (*cand_dark, "dark")
    elif cand_light is not None:
        chosen = (*cand_light, "light")
    elif cand_dark is not None:
        chosen = (*cand_dark, "dark")

    if chosen is None:
        return None

    group, spacing, conf, theme = chosen
    string_ys = [g[0] for g in group]
    x_min = max(0, min(g[2] for g in group) - int(round(spacing * 0.6)))
    x_max = min(w, max(g[3] for g in group) + int(round(spacing * 0.6)))
    # If staff spans >92% of frame width, extend cleanly to full frame width
    if (x_max - x_min) >= w * 0.92:
        x_min, x_max = 0, w

    y_min, y_max = _refine_tab_vertical_bounds(gray, string_ys, spacing, x_min, x_max, theme)
    return TabRoiResult(
        roi=(x_min, y_min, max(1, x_max - x_min), max(1, y_max - y_min)),
        string_ys_in_frame=string_ys,
        line_spacing=spacing,
        theme=theme,
        confidence=conf,
    )


def detect_tab_roi(
    reader: VideoReader,
    num_strings: int = 6,
    manual_roi: tuple[int, int, int, int] | None = None,
) -> TabRoiResult:
    """Detect TAB ROI across sampled frames of *reader* (or honor *manual_roi*)."""
    samples = reader.sample_uniform(count=12)
    if not samples:
        raise RuntimeError("No readable frames found in video.")

    if manual_roi is not None:
        x, y, w, h = manual_roi
        crops = [f[y : y + h, x : x + w] for _, f in samples]
        med = np.median(np.stack(crops, axis=0), axis=0).astype(np.uint8)
        inner = detect_tab_roi_from_frame(med, num_strings=num_strings)
        theme = detect_theme_polarity(med)
        if inner is not None:
            return TabRoiResult(
                roi=manual_roi,
                string_ys_in_frame=[sy + y for sy in inner.string_ys_in_frame],
                line_spacing=inner.line_spacing,
                theme=theme,
                confidence=inner.confidence,
            )
        est_spacing = h / max(1, num_strings + 3)
        start_y = y + est_spacing * 2.0
        return TabRoiResult(
            roi=manual_roi,
            string_ys_in_frame=[start_y + i * est_spacing for i in range(num_strings)],
            line_spacing=est_spacing,
            theme=theme,
            confidence=0.5,
        )

    candidates: list[TabRoiResult] = []
    for _, frame in samples:
        res = detect_tab_roi_from_frame(frame, num_strings=num_strings)
        if res is not None:
            candidates.append(res)

    if not candidates:
        raise RuntimeError(
            "Failed to auto-detect a 6-string TAB region. "
            "Please specify the TAB rectangle manually with --roi x,y,w,h."
        )

    candidates.sort(key=lambda c: c.confidence, reverse=True)
    top = candidates[: max(1, len(candidates) // 2 + 1)]
    rx = int(round(float(np.median([c.roi[0] for c in top]))))
    ry = int(round(float(np.median([c.roi[1] for c in top]))))
    rw = int(round(float(np.median([c.roi[2] for c in top]))))
    rh = int(round(float(np.median([c.roi[3] for c in top]))))
    med_ys = [
        float(np.median([c.string_ys_in_frame[i] for c in top]))
        for i in range(num_strings)
    ]
    med_sp = float(np.median([c.line_spacing for c in top]))
    best_conf = float(np.mean([c.confidence for c in top]))
    return TabRoiResult(
        roi=(rx, ry, rw, rh),
        string_ys_in_frame=med_ys,
        line_spacing=med_sp,
        theme=top[0].theme,
        confidence=best_conf,
    )


def _find_all_string_groups(
    lines: list[tuple[float, float, int, int]],
    frame_gray: np.ndarray,
    expected_theme: ThemePolarity,
    target_strings: int = 6,
    min_conf: float = 0.55,
    max_groups: int = 6,
) -> list[tuple[list[tuple[float, float, int, int]], float, float]]:
    """Iteratively extract all non-overlapping *target_strings* horizontal staff groups."""
    rem = list(lines)
    found: list[tuple[list[tuple[float, float, int, int]], float, float]] = []
    for _ in range(max_groups):
        if len(rem) < target_strings:
            break
        res = _find_best_string_group(
            rem,
            frame_gray=frame_gray,
            expected_theme=expected_theme,
            target_strings=target_strings,
        )
        if res is None:
            break
        grp, sp, conf = res
        if conf < min_conf:
            break
        found.append((grp, sp, conf))
        y_lo = grp[0][0] - sp * 1.1
        y_hi = grp[-1][0] + sp * 1.1
        rem = [item for item in rem if item[0] < y_lo or item[0] > y_hi]
    found.sort(key=lambda item: item[0][0][0])
    return found


def detect_score_layout_from_frame(
    frame_bgr: np.ndarray,
    num_strings: int = 6,
) -> ScoreLayoutResult | None:
    """Detect all vertically stacked guitar TAB tracks (and paired 5-line notation staves) in one frame."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    light_lines, dark_lines = _find_horizontal_line_rows_both_polarities(gray, min_run_ratio=0.16)

    light_tabs = _find_all_string_groups(light_lines, gray, "light", target_strings=num_strings)
    dark_tabs = _find_all_string_groups(dark_lines, gray, "dark", target_strings=num_strings)

    if not light_tabs and not dark_tabs:
        return None

    light_score = sum(c for _, _, c in light_tabs)
    dark_score = sum(c for _, _, c in dark_tabs)
    if light_score >= dark_score:
        tab_groups = light_tabs
        all_lines = light_lines
        theme: ThemePolarity = "light"
    else:
        tab_groups = dark_tabs
        all_lines = dark_lines
        theme = "dark"

    # Keep only TAB groups with consistent line spacing (within 40% of the strongest group's spacing)
    best_sp = max(tab_groups, key=lambda g: g[2])[1]
    tab_groups = [g for g in tab_groups if 0.65 * best_sp <= g[1] <= 1.45 * best_sp]
    if not tab_groups:
        return None

    x_min = max(0, min(g[2] for grp, _, _ in tab_groups for g in grp) - int(round(best_sp * 0.6)))
    x_max = min(w, max(g[3] for grp, _, _ in tab_groups for g in grp) + int(round(best_sp * 0.6)))
    if (x_max - x_min) >= w * 0.92:
        x_min, x_max = 0, w

    # Pair each TAB staff with an optional 5-line standard notation staff directly above it
    raw_tracks: list[tuple[list[float], float, list[float] | None, float | None]] = []
    for ti, (tgrp, tsp, _tconf) in enumerate(tab_groups):
        tab_ys = [float(g[0]) for g in tgrp]
        prev_tab_bot = tab_groups[ti - 1][0][-1][0] + tsp * 0.8 if ti > 0 else max(0.0, tab_ys[0] - tsp * 15.0)
        above_lines = [
            item
            for item in all_lines
            if prev_tab_bot < item[0] < (tab_ys[0] - tsp * 1.4)
        ]
        not_res = _find_best_string_group(
            above_lines,
            frame_gray=gray,
            expected_theme=theme,
            target_strings=5,
        )
        not_ys: list[float] | None = None
        not_sp: float | None = None
        if not_res is not None:
            ngrp, nsp, nconf = not_res
            if nconf >= 0.55 and (0.45 * tsp <= nsp <= 1.15 * tsp):
                not_ys = [float(g[0]) for g in ngrp]
                not_sp = float(nsp)
        raw_tracks.append((tab_ys, float(tsp), not_ys, not_sp))

    # Compute clean vertical bounds per track without bleeding into video or neighbor tracks
    tracks: list[TrackStaffGeometry] = []
    n_tracks = len(raw_tracks)
    for ti, (tab_ys, tsp, not_ys, not_sp) in enumerate(raw_tracks):
        mode: StaffMode = "both" if not_ys is not None else "tab"
        top_ref_ys = not_ys if not_ys is not None else tab_ys
        top_ref_sp = not_sp if not_sp is not None else tsp

        if n_tracks == 1 and mode == "tab":
            y_min, y_max = _refine_tab_vertical_bounds(gray, tab_ys, tsp, x_min, x_max, theme)
        else:
            if ti == 0:
                # Walk upward from top_ref_ys[0] inside the uniform score panel background,
                # allowing generous headroom (~6..9 notation spacings) for ledger lines,
                # multi-bar rest counts ("16", "4"), bar numbers, and volta brackets.
                panel_y0, _ = _refine_tab_vertical_bounds(
                    gray,
                    top_ref_ys,
                    max(tsp, top_ref_sp * 2.0),
                    x_min,
                    x_max,
                    theme,
                )
                desired_top = max(0, int(round(top_ref_ys[0] - max(tsp * 5.2, top_ref_sp * 7.5))))
                y_min = max(panel_y0, desired_top)
            else:
                prev_tab_bot = raw_tracks[ti - 1][0][-1]
                gap = top_ref_ys[0] - prev_tab_bot
                # Give ~68% of inter-track whitespace to the lower track's upper headroom (ledger lines, P.M., Capo)
                y_min = int(round(prev_tab_bot + gap * 0.32))

            if ti == n_tracks - 1:
                _, y_max = _refine_tab_vertical_bounds(gray, tab_ys, tsp, x_min, x_max, theme)
                y_max = min(h, max(y_max, int(round(tab_ys[-1] + tsp * 2.4))))
            else:
                next_top = raw_tracks[ti + 1][2][0] if raw_tracks[ti + 1][2] is not None else raw_tracks[ti + 1][0][0]
                gap = next_top - tab_ys[-1]
                y_max = int(round(tab_ys[-1] + gap * 0.32))

        tracks.append(
            TrackStaffGeometry(
                track_index=ti,
                tab_string_ys=tab_ys,
                tab_line_spacing=tsp,
                notation_line_ys=not_ys,
                notation_line_spacing=not_sp,
                y_min=max(0, y_min),
                y_max=min(h, max(y_min + 20, y_max)),
                mode=mode,
            )
        )

    full_y0 = min(t.y_min for t in tracks)
    full_y1 = max(t.y_max for t in tracks)
    avg_conf = float(np.mean([c for _, _, c in tab_groups]))
    return ScoreLayoutResult(
        full_roi=(x_min, full_y0, max(1, x_max - x_min), max(1, full_y1 - full_y0)),
        tracks=tracks,
        theme=theme,
        confidence=avg_conf,
    )


def detect_score_layout(
    reader: VideoReader,
    num_strings: int = 6,
    manual_roi: tuple[int, int, int, int] | None = None,
) -> ScoreLayoutResult:
    """Detect full score panel ROI and all vertically stacked tracks across sampled video frames.

    When a single TAB-only track is detected (the classic Song 1 / Song 2 layout), preserves the
    exact ``detect_tab_roi`` rectangle for 100% backward compatibility.
    """
    if manual_roi is not None:
        tab_res = detect_tab_roi(reader, num_strings=num_strings, manual_roi=manual_roi)
        rx, ry, rw, rh = tab_res.roi
        return ScoreLayoutResult(
            full_roi=tab_res.roi,
            tracks=[
                TrackStaffGeometry(
                    track_index=0,
                    tab_string_ys=list(tab_res.string_ys_in_frame),
                    tab_line_spacing=tab_res.line_spacing,
                    notation_line_ys=None,
                    notation_line_spacing=None,
                    y_min=ry,
                    y_max=ry + rh,
                    mode="tab",
                )
            ],
            theme=tab_res.theme,
            confidence=tab_res.confidence,
        )

    samples = reader.sample_uniform(count=12)
    if not samples:
        raise RuntimeError("No readable frames found in video.")

    layouts: list[ScoreLayoutResult] = []
    for _, frame in samples:
        res = detect_score_layout_from_frame(frame, num_strings=num_strings)
        if res is not None:
            layouts.append(res)

    if not layouts:
        raise RuntimeError(
            "Failed to auto-detect a 6-string TAB region. "
            "Please specify the TAB rectangle manually with --roi x,y,w,h."
        )

    # Choose the dominant track count (preferring higher track count on tie so full-system frames win)
    counts: dict[int, int] = {}
    for lay in layouts:
        counts[len(lay.tracks)] = counts.get(len(lay.tracks), 0) + 1
    best_n_tracks = max(counts, key=lambda k: (counts[k], k))
    matching = [lay for lay in layouts if len(lay.tracks) == best_n_tracks]

    # Single-track TAB-only: delegate to detect_tab_roi for exact backward compatibility
    has_any_notation = sum(1 for lay in matching if lay.has_notation) >= max(1, len(matching) // 2)
    if best_n_tracks == 1 and not has_any_notation:
        tab_res = detect_tab_roi(reader, num_strings=num_strings, manual_roi=None)
        rx, ry, rw, rh = tab_res.roi
        return ScoreLayoutResult(
            full_roi=tab_res.roi,
            tracks=[
                TrackStaffGeometry(
                    track_index=0,
                    tab_string_ys=list(tab_res.string_ys_in_frame),
                    tab_line_spacing=tab_res.line_spacing,
                    notation_line_ys=None,
                    notation_line_spacing=None,
                    y_min=ry,
                    y_max=ry + rh,
                    mode="tab",
                )
            ],
            theme=tab_res.theme,
            confidence=tab_res.confidence,
        )

    # Aggregate geometry across frames matching the dominant track count
    agg_tracks: list[TrackStaffGeometry] = []
    for ti in range(best_n_tracks):
        t_list = [lay.tracks[ti] for lay in matching]
        med_tab_ys = [
            float(np.median([t.tab_string_ys[s] for t in t_list]))
            for s in range(num_strings)
        ]
        med_tab_sp = float(np.median([t.tab_line_spacing for t in t_list]))
        with_not = [t for t in t_list if t.notation_line_ys is not None and t.notation_line_spacing is not None]
        if len(with_not) >= max(1, len(t_list) // 2):
            med_not_ys: list[float] | None = [
                float(np.median([t.notation_line_ys[k] for t in with_not if t.notation_line_ys is not None]))
                for k in range(5)
            ]
            med_not_sp: float | None = float(
                np.median([t.notation_line_spacing for t in with_not if t.notation_line_spacing is not None])
            )
            t_mode: StaffMode = "both"
            y_src = with_not
        else:
            med_not_ys = None
            med_not_sp = None
            t_mode = "tab"
            y_src = t_list
        agg_tracks.append(
            TrackStaffGeometry(
                track_index=ti,
                tab_string_ys=med_tab_ys,
                tab_line_spacing=med_tab_sp,
                notation_line_ys=med_not_ys,
                notation_line_spacing=med_not_sp,
                y_min=int(round(float(np.median([t.y_min for t in y_src])))),
                y_max=int(round(float(np.median([t.y_max for t in y_src])))),
                mode=t_mode,
            )
        )

    rx = int(round(float(np.median([lay.full_roi[0] for lay in matching]))))
    rw = int(round(float(np.median([lay.full_roi[2] for lay in matching]))))
    full_y0 = min(t.y_min for t in agg_tracks)
    full_y1 = max(t.y_max for t in agg_tracks)
    theme = matching[0].theme
    conf = float(np.mean([lay.confidence for lay in matching]))
    return ScoreLayoutResult(
        full_roi=(rx, full_y0, rw, max(1, full_y1 - full_y0)),
        tracks=agg_tracks,
        theme=theme,
        confidence=conf,
    )


def detect_progression_mode(
    reader: VideoReader,
    roi: tuple[int, int, int, int],
    sample_fps: float = 4.0,
) -> tuple[ProgressionMode, float]:
    """Automatically classify whether the TAB video is ``page`` or ``scroll`` mode.

    Distinguishes continuous smooth horizontal translation (``scroll``) from static pages
    or bar-by-bar step-scrolling views (``page``) by checking what fraction of consecutive
    short steps exhibit steady non-zero horizontal translation.
    """
    # Sample from the middle window where playback is active (skip static intros!)
    dur = max(0.0, reader.end_sec - reader.start_sec)
    probe_start = reader.start_sec + dur * 0.18 if dur > 20.0 else reader.start_sec
    probe_reader = VideoReader(reader.info.path, start_sec=probe_start, end_sec=reader.end_sec)

    frames: list[np.ndarray] = []
    for _, crop in probe_reader.iter_frames(sample_fps=sample_fps, roi=roi):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        frames.append(gray)
        if len(frames) >= 48:
            break

    if len(frames) < 4:
        return "page", 0.5

    dx_list: list[float] = []
    dy_list: list[float] = []
    resp_list: list[float] = []

    h, w = frames[0].shape
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)

    prev_gx = np.abs(cv2.Sobel(frames[0], cv2.CV_32F, 1, 0, ksize=3))
    for cur in frames[1:]:
        cur_gx = np.abs(cv2.Sobel(cur, cv2.CV_32F, 1, 0, ksize=3))
        (dx, dy), resp = cv2.phaseCorrelate(prev_gx, cur_gx, win)
        dx_list.append(float(dx))
        dy_list.append(float(dy))
        resp_list.append(float(resp))
        prev_gx = cur_gx

    abs_dx = np.abs(np.array(dx_list))
    abs_dy = np.abs(np.array(dy_list))
    resps = np.array(resp_list)

    # Continuous scrolling translates smoothly on MOST frames (|dx| >= 1.5px, < 25% width)
    scrolling_steps = (abs_dx >= 1.5) & (abs_dx <= w * 0.25) & (abs_dy <= 3.0) & (resps >= 0.15)
    scroll_ratio = float(np.mean(scrolling_steps))
    consistent_sign = 0.0
    if np.any(scrolling_steps):
        signed_dx = np.array(dx_list)[scrolling_steps]
        consistent_sign = float(abs(np.mean(np.sign(signed_dx))))

    if scroll_ratio >= 0.45 and consistent_sign >= 0.65:
        return "scroll", min(1.0, 0.5 + 0.5 * scroll_ratio * consistent_sign)
    return "page", min(1.0, 1.0 - 0.5 * scroll_ratio)
