"""End-to-end GuitarOCR-powered video-to-tg pipeline orchestrator.

Stages:
1. Fetch YouTube/local video (yt-dlp cache; audio extraction only when --with-sync).
2. Auto-detect TAB ROI and progression mode (page/step-scroll vs continuous scroll).
3. Extract clean static screens (Sobel-X phase-correlation change detection immune to playhead
   and yellow highlight jumps) or stitch continuous scrolling panorama.
4. Detect exact measure boxes via PP-DocLayoutV3 (auxiliary-layout.onnx on DirectML/CPU).
   - Layer 1 (universal): exact cross-page horizontal scroll shift ``dx`` geometric tracking
     (never compares two adjacent bars on the same page -> zero deleted similar bars!).
   - Layer 2 (optional boost): reads printed bar numbers above barlines when present for
     extra dedup safety and gap warnings.
5. Detect visual Guitar Pro bend arrows (1/2, full) & run GuitarOCR score_ocr (GGUF via local
   llama.cpp Vulkan on RX 7600 / CPU) on each unique measure crop.
6. Assemble cross-measure ScoreIR (zero phantom ties, sanitized for 0 TuxGuitar 2.0 Measure
   errors) & write .tg, score_ir.json, optional sync_points.json, and debug/review.html.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from video_to_tg.debug.report import generate_low_confidence_report
from video_to_tg.debug.review_html import generate_review_html
from video_to_tg.ir.schema import ScoreIR, SongMetadata
from video_to_tg.ir.sync_schema import SyncPointsFile
from video_to_tg.ir.tuning import parse_tuning
from video_to_tg.media.fetcher import fetch_media
from video_to_tg.media.video_reader import VideoReader
from video_to_tg.ocr.assets import ensure_model_assets
from video_to_tg.ocr.bar_number import read_printed_bar_number
from video_to_tg.ocr.bend_detector import (
    DetectedVisualBend,
    detect_visual_bends_in_crop,
)
from video_to_tg.ocr.layout_onnx import (
    LayoutMeasureBox,
    OnnxLayoutDetector,
    SystemMeasureSpan,
    crop_measure_for_ocr,
    crop_track_measure_for_ocr,
    detect_system_measure_spans,
)
from video_to_tg.ocr.llama_engine import ScoreOcrEngine
from video_to_tg.ocr.multi_rest import (
    BothModeVisualFeatures,
    detect_both_mode_visual_features,
    detect_is_empty_tab_in_both_crop,
    detect_multi_bar_rest_count,
    detect_track_capo_from_first_bar,
)
from video_to_tg.ocr.observation_adapter import (
    MeasureOcrInput,
    TrackAssemblyConfig,
    assemble_multitrack_observations_to_score,
    assemble_observations_to_score,
)
from video_to_tg.ocr.symbol_helpers import (
    DetectedVisualTies,
    DetectedVisualTremolo,
    StringGlyphSummary,
    detect_is_whole_rest_in_crop,
    detect_visual_stroke_arrows_in_crop,
    detect_visual_ties_in_crop,
    detect_visual_tremolos_in_crop,
    detect_x_and_zero_strings_in_crop,
)
from video_to_tg.rhythm.audio_beats import analyze_audio_beats
from video_to_tg.rhythm.sync_builder import build_sync_points_from_score
from video_to_tg.tg_io.writer import write_tg
from video_to_tg.vision.page_extractor import (
    PageSegment,
    _edge_signature,
    extract_tab_pages,
    find_step_scroll_dx_candidates,
)
from video_to_tg.vision.roi_detector import (
    ScoreLayoutResult,
    detect_progression_mode,
    detect_score_layout,
    detect_tab_roi,
)
from video_to_tg.vision.scroll_stitcher import stitch_scrolling_strip

console = Console()


@dataclass
class PipelineConfig:
    source: str
    output_dir: Path
    mode: Literal["auto", "page", "scroll"] = "auto"
    roi: tuple[int, int, int, int] | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    tuning: str = "standard"
    bpm: float = 120.0
    with_sync: bool = False
    debug: bool = False
    cache_dir: Path | None = None
    models_dir: Path | None = None
    llama_server: Path | None = None
    parallel: int = 2
    include_chords: bool = False
    include_let_ring: bool = False
    max_fret: int = 24
    capo: list[int] | None = None  # Per-track Capo override (e.g. [0, 4]); None = auto-detect


@dataclass
class PipelineResult:
    tg_path: Path
    ir_path: Path
    sync_path: Path | None
    audio_path: Path | None
    review_html_path: Path | None
    debug_report_path: Path | None
    debug_report_json_path: Path | None
    measure_crop_paths: list[Path] = field(default_factory=list)
    mode_used: str = "page"
    theme_detected: str = "light"
    using_gpu: bool = False
    score: ScoreIR | None = None
    sync_points: SyncPointsFile | None = None


@dataclass
class _ExtractedMeasureCrop:
    crop_rgb: np.ndarray
    start_sec: float | None
    end_sec: float | None
    mode: str = "tab"
    visual_bends: list[DetectedVisualBend] = field(default_factory=list)
    visual_tremolos: list[DetectedVisualTremolo] = field(default_factory=list)
    visual_glyphs: StringGlyphSummary | None = None
    visual_ties: DetectedVisualTies | None = None
    visual_stroke_arrows: tuple[float, ...] | None = None
    is_whole_rest: bool = False
    printed_bar_number: int | None = None


def _safe_filename(title: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title).strip(" ._")
    return cleaned[:80] or "output"


def _page_x_to_time(page: PageSegment, x: float) -> float:
    samples = sorted(page.cursor_samples, key=lambda c: c.x_px)
    if len(samples) >= 2:
        xs = np.array([c.x_px for c in samples], dtype=np.float64)
        ts = np.array([c.timestamp_sec for c in samples], dtype=np.float64)
        return float(np.interp(x, xs, ts))
    w = max(1.0, float(page.clean_image.shape[1]))
    span = max(0.2, page.end_sec - page.start_sec)
    return page.start_sec + float(np.clip(x / w, 0.0, 1.0)) * span


def _filter_complete_boxes(
    boxes: list[LayoutMeasureBox],
    img_w: int,
    is_last_page: bool,
    cursor_max_x: float | None,
) -> list[LayoutMeasureBox]:
    """Remove viewport-clipped partial edge boxes while keeping all complete measures."""
    if len(boxes) <= 1:
        return boxes

    med_w = float(np.median([b.width for b in boxes]))
    kept: list[LayoutMeasureBox] = []
    for b in boxes:
        # Left edge partial sliver (e.g. (0, 60) or (0, 204) before the first complete barline)
        if b.x0 <= 4 and len(boxes) >= 3 and b.width < med_w * 0.86:
            continue
        # Right edge cut off at screen border (will appear complete on the next scrolled screen)
        if b.x1 >= img_w - 6 and len(boxes) >= 2:
            if not (is_last_page and cursor_max_x is not None and cursor_max_x >= b.x0 + 15):
                continue
        kept.append(b)
    return kept if kept else boxes


def _extract_unique_measures_from_video(
    reader: VideoReader,
    roi: tuple[int, int, int, int],
    top_string_y_in_roi: float,
    line_spacing: float,
    mode_used: Literal["page", "scroll"],
    is_dark_theme: bool,
    layout_det: OnnxLayoutDetector,
) -> list[_ExtractedMeasureCrop]:
    """Extract ordered, playhead-clean, deduplicated measure crops from a page or scroll video."""
    extracted: list[_ExtractedMeasureCrop] = []

    if mode_used == "page":
        pages = extract_tab_pages(reader, roi, sample_fps=4.0, min_page_frames=2)
        prev_emitted_boxes: list[LayoutMeasureBox] = []
        prev_page_bar_nums: set[int] = set()
        expected_next_bn: int | None = None

        for p_idx, page in enumerate(pages):
            is_last = p_idx == len(pages) - 1
            img_w = page.clean_image.shape[1]
            raw_boxes = layout_det.detect_measures(page.clean_image, is_dark_theme=is_dark_theme)
            if not raw_boxes:
                continue

            cursor_max_x = (
                max(c.x_px for c in page.cursor_samples) if page.cursor_samples else None
            )
            complete_boxes = _filter_complete_boxes(raw_boxes, img_w, is_last, cursor_max_x)

            # On the final screen (e.g., when --end stops mid-page), trim unplayed trailing bars
            if is_last and cursor_max_x is not None and len(complete_boxes) > 1:
                reached = [b for b in complete_boxes if b.x0 <= cursor_max_x + 12.0]
                if reached:
                    complete_boxes = reached

            dx = page.scroll_dx_from_prev
            emitted_this_page: list[LayoutMeasureBox] = []
            page_bar_nums: set[int] = set()

            # Read candidate printed bar numbers for all boxes on this page first so neighbors can
            # corroborate sequential bar numbers and reject single-box OCR outliers (e.g. "83"->"8").
            raw_bns: list[int | None] = []
            for b in complete_boxes:
                bar_num, bn_conf = read_printed_bar_number(
                    page.clean_image,
                    b,
                    top_string_y_in_roi=top_string_y_in_roi,
                    line_spacing=line_spacing,
                    is_dark_theme=is_dark_theme,
                )
                raw_bns.append(bar_num if (bar_num is not None and bn_conf >= 0.80) else None)

            for bi, b in enumerate(complete_boxes):
                cand_bn = raw_bns[bi]
                # Plausibility filter: reject OCR outliers (like clipped 3-digit "137"->"7" or "213"->"913")
                trusted_bn: int | None = None
                if cand_bn is not None:
                    neighbor_ok = (
                        (bi > 0 and raw_bns[bi - 1] == cand_bn - 1)
                        or (bi + 1 < len(raw_bns) and raw_bns[bi + 1] == cand_bn + 1)
                    )
                    if expected_next_bn is None:
                        if cand_bn <= len(extracted) + 8 or neighbor_ok:
                            trusted_bn = cand_bn
                    elif abs(cand_bn - expected_next_bn) <= 6 or neighbor_ok:
                        trusted_bn = cand_bn

                # Layer 1: exact geometric overlap test against PREVIOUS page ONLY (never same page!)
                covered_by_prev = False
                mapped_cx = (b.x_center + dx) if dx is not None else None
                if mapped_cx is not None and prev_emitted_boxes:
                    for pb in prev_emitted_boxes:
                        tol = max(18.0, min(40.0, pb.width * 0.12))
                        if (pb.x0 - tol) <= mapped_cx <= (pb.x1 + tol):
                            covered_by_prev = True
                            break

                # Layer 2 refinement: trust plausible printed bar numbers ONLY against the
                # immediately previous page (never stale historical bars) and never override
                # boxes that were geometrically completely off-screen to the right of prev page.
                if trusted_bn is not None:
                    if (
                        dx is not None
                        and trusted_bn in prev_page_bar_nums
                        and (mapped_cx is None or mapped_cx <= img_w + 40.0)
                    ):
                        covered_by_prev = True
                    elif (
                        expected_next_bn is not None
                        and trusted_bn == expected_next_bn
                        and trusted_bn not in prev_page_bar_nums
                    ):
                        covered_by_prev = False

                if covered_by_prev:
                    # Keep track of this box as covered on the current page too so chained overlaps work
                    emitted_this_page.append(b)
                    if trusted_bn is not None:
                        page_bar_nums.add(trusted_bn)
                    continue

                crop_rgb = crop_measure_for_ocr(page.clean_image, b, is_dark_theme=is_dark_theme)
                vis_bends = detect_visual_bends_in_crop(crop_rgb)
                vis_trems = detect_visual_tremolos_in_crop(crop_rgb)
                vis_glyphs = detect_x_and_zero_strings_in_crop(crop_rgb)
                vis_ties = detect_visual_ties_in_crop(crop_rgb)
                vis_strokes = detect_visual_stroke_arrows_in_crop(crop_rgb)
                vis_whole_rest = detect_is_whole_rest_in_crop(crop_rgb, glyphs=vis_glyphs, ties=vis_ties)
                t0 = _page_x_to_time(page, float(b.x0))
                t1 = _page_x_to_time(page, float(b.x1))
                if t1 < t0:
                    t0, t1 = page.start_sec, page.end_sec

                extracted.append(
                    _ExtractedMeasureCrop(
                        crop_rgb=crop_rgb,
                        start_sec=t0,
                        end_sec=t1,
                        mode=b.mode,
                        visual_bends=vis_bends,
                        visual_tremolos=vis_trems,
                        visual_glyphs=vis_glyphs,
                        visual_ties=vis_ties,
                        visual_stroke_arrows=vis_strokes,
                        is_whole_rest=vis_whole_rest,
                        printed_bar_number=trusted_bn,
                    )
                )
                emitted_this_page.append(b)
                if trusted_bn is not None:
                    page_bar_nums.add(trusted_bn)
                    expected_next_bn = trusted_bn + 1
                elif expected_next_bn is not None:
                    expected_next_bn += 1

            prev_emitted_boxes = emitted_this_page
            prev_page_bar_nums = page_bar_nums
    else:
        strip = stitch_scrolling_strip(reader, roi, sample_fps=12.0)
        boxes = layout_det.detect_measures(strip.image_bgr, is_dark_theme=is_dark_theme)
        for b in boxes:
            bar_num, bn_conf = read_printed_bar_number(
                strip.image_bgr,
                b,
                top_string_y_in_roi=top_string_y_in_roi,
                line_spacing=line_spacing,
                is_dark_theme=is_dark_theme,
            )
            trusted_bn = bar_num if (bar_num is not None and bn_conf >= 0.80) else None
            crop_rgb = crop_measure_for_ocr(strip.image_bgr, b, is_dark_theme=is_dark_theme)
            vis_bends = detect_visual_bends_in_crop(crop_rgb)
            vis_trems = detect_visual_tremolos_in_crop(crop_rgb)
            vis_glyphs = detect_x_and_zero_strings_in_crop(crop_rgb)
            vis_ties = detect_visual_ties_in_crop(crop_rgb)
            vis_strokes = detect_visual_stroke_arrows_in_crop(crop_rgb)
            vis_whole_rest = detect_is_whole_rest_in_crop(crop_rgb, glyphs=vis_glyphs, ties=vis_ties)
            t0 = strip.time_for_strip_x(float(b.x0))
            t1 = strip.time_for_strip_x(float(b.x1))
            extracted.append(
                _ExtractedMeasureCrop(
                    crop_rgb=crop_rgb,
                    start_sec=t0,
                    end_sec=t1,
                    mode=b.mode,
                    visual_bends=vis_bends,
                    visual_tremolos=vis_trems,
                    visual_glyphs=vis_glyphs,
                    visual_ties=vis_ties,
                    visual_stroke_arrows=vis_strokes,
                    is_whole_rest=vis_whole_rest,
                    printed_bar_number=trusted_bn,
                )
            )

    return extracted


@dataclass
class _PhysicalSystemBar:
    """One unique physical measure rectangle (page_idx, span_idx) shared across all tracks."""

    phys_id: int
    page_idx: int
    span: SystemMeasureSpan
    track_crops_rgb: list[np.ndarray]
    track_empty_tab: list[bool]
    track_both_features: list[BothModeVisualFeatures | None] = field(default_factory=list)
    multi_rest_count: int = 1


@dataclass
class _PlayedBarEvent:
    """One chronological visit to a physical measure in linear playback order."""

    phys_id: int
    page_idx: int
    span: SystemMeasureSpan
    start_sec: float
    end_sec: float
    frame_count: int


def _track_active_spans_on_page(
    page: PageSegment,
    spans: list[SystemMeasureSpan],
) -> list[tuple[int, float, float, int]]:
    """Return chronological active span visits ``[(span_idx, start_sec, end_sec, frame_count), ...]``.

    Uses per-frame yellow active-measure highlight profiles first, falling back to vertical
    playhead cursor X positions, or left-to-right scan if no playhead signal is present.
    """
    if not spans:
        return []

    raw_seq: list[tuple[float, int]] = []
    if page.yellow_profiles:
        for ts, col_y in page.yellow_profiles:
            w = len(col_y)
            best_k = -1
            best_val = 0.0
            for k, sp in enumerate(spans):
                xa = max(0, min(w - 1, sp.x0 + 4))
                xb = max(xa + 1, min(w, sp.x1 - 4))
                val = float(np.mean(col_y[xa:xb]))
                if val > best_val:
                    best_val = val
                    best_k = k
            if best_k >= 0 and best_val >= 6.0:
                raw_seq.append((ts, best_k))

    if len(raw_seq) < 2 and page.cursor_samples:
        raw_seq = []
        for c in page.cursor_samples:
            for k, sp in enumerate(spans):
                if sp.x0 - 4 <= c.x_px <= sp.x1 + 4:
                    raw_seq.append((c.timestamp_sec, k))
                    break

    if not raw_seq:
        # Static screen without active highlight/playhead: emit all spans left-to-right once
        img_w = page.clean_image.shape[1]
        out: list[tuple[int, float, float, int]] = []
        for k, sp in enumerate(spans):
            if sp.x0 <= 4 and len(spans) >= 3:
                continue
            if sp.x1 >= img_w - 8 and len(spans) >= 2:
                continue
            t0 = _page_x_to_time(page, float(sp.x0))
            t1 = _page_x_to_time(page, float(sp.x1))
            out.append((k, t0, max(t0, t1), 1))
        return out

    # Run-length encode consecutive identical span indices
    runs: list[list[float | int]] = []
    for ts, k in raw_seq:
        if not runs or int(runs[-1][0]) != k:
            runs.append([k, ts, ts, 1])
        else:
            runs[-1][2] = ts
            runs[-1][3] = int(runs[-1][3]) + 1

    # Suppress isolated 1-frame flicker sandwiched between identical neighbors: A -> B(1f) -> A
    cleaned: list[list[float | int]] = []
    for r in runs:
        if (
            len(cleaned) >= 2
            and int(cleaned[-1][3]) == 1
            and int(cleaned[-2][0]) == int(r[0])
        ):
            cleaned.pop()
            cleaned[-1][2] = r[2]
            cleaned[-1][3] = int(cleaned[-1][3]) + 1 + int(r[3])
        else:
            cleaned.append(r)

    return [(int(r[0]), float(r[1]), float(r[2]), int(r[3])) for r in cleaned]


def _extract_multitrack_playback_measures(
    reader: VideoReader,
    layout: ScoreLayoutResult,
) -> tuple[list[_PhysicalSystemBar], list[_PlayedBarEvent], list[int]]:
    """Extract chronological playback-order measures & auto-detected per-track Capos for multi-track/both videos."""
    rx, ry, rw, rh = layout.full_roi
    is_dark = layout.theme == "dark"
    pages = extract_tab_pages(
        reader,
        layout.full_roi,
        sample_fps=4.0,
        min_page_frames=2,
        capture_yellow_profiles=True,
    )

    tab_bands_in_roi = [
        (int(round(t.tab_string_ys[0] - ry)), int(round(t.tab_string_ys[-1] - ry)))
        for t in layout.tracks
    ]
    not_bands_in_roi = [
        (int(round(t.notation_line_ys[0] - ry)), int(round(t.notation_line_ys[-1] - ry)))
        for t in layout.tracks
        if t.notation_line_ys is not None
    ]

    phys_bars: list[_PhysicalSystemBar] = []
    phys_by_key: dict[tuple[int, int], int] = {}
    timeline: list[_PlayedBarEvent] = []
    prev_valid_page: PageSegment | None = None
    first_valid_sig: np.ndarray | None = None
    first_valid_norm: float = 0.0

    def _get_or_create_phys(p_idx: int, page: PageSegment, span_idx: int, span: SystemMeasureSpan) -> int:
        key = (p_idx, span_idx)
        if key in phys_by_key:
            return phys_by_key[key]

        pid = len(phys_bars)
        crops: list[np.ndarray] = []
        empties: list[bool] = []
        both_feats_list: list[BothModeVisualFeatures | None] = []
        mr_counts: list[int] = []

        for tr in layout.tracks:
            ty0 = max(0, tr.y_min - ry)
            ty1 = min(page.clean_image.shape[0], tr.y_max - ry)
            crop_rgb = crop_track_measure_for_ocr(
                page.clean_image,
                span.x0,
                span.x1,
                ty0,
                ty1,
                is_dark_theme=is_dark,
            )
            crops.append(crop_rgb)
            if tr.mode == "both" and tr.notation_line_ys is not None:
                tab_ys_in_crop = [sy - tr.y_min for sy in tr.tab_string_ys]
                is_emp = detect_is_empty_tab_in_both_crop(crop_rgb, tab_ys_in_crop, tr.tab_line_spacing)
                empties.append(is_emp)
                both_feats_list.append(None if is_emp else detect_both_mode_visual_features(crop_rgb))
                not_ys_roi = [sy - ry for sy in tr.notation_line_ys]
                tab_ys_roi = [sy - ry for sy in tr.tab_string_ys]
                mr = detect_multi_bar_rest_count(
                    page.clean_image,
                    span.x0,
                    span.x1,
                    not_ys_roi,
                    tab_ys_roi,
                    tr.tab_line_spacing,
                    is_dark_theme=is_dark,
                )
                if mr is not None:
                    mr_counts.append(mr)
            else:
                empties.append(detect_is_whole_rest_in_crop(crop_rgb))
                both_feats_list.append(None)

        multi_rest = 1
        if mr_counts:
            # Consensus multi-bar rest count across tracks (prefer agreement or max valid)
            multi_rest = max(set(mr_counts), key=lambda v: (mr_counts.count(v), v))

        phys_bars.append(
            _PhysicalSystemBar(
                phys_id=pid,
                page_idx=p_idx,
                span=span,
                track_crops_rgb=crops,
                track_empty_tab=empties,
                track_both_features=both_feats_list,
                multi_rest_count=multi_rest,
            )
        )
        phys_by_key[key] = pid
        return pid

    for p_idx, page in enumerate(pages):
        spans = detect_system_measure_spans(
            page.clean_image,
            tab_bands_in_roi,
            notation_y_bands_in_roi=not_bands_in_roi if not_bands_in_roi else None,
            is_dark_theme=is_dark,
        )
        if not spans:
            continue

        visits = _track_active_spans_on_page(page, spans)
        if not visits:
            continue

        # Detect & drop post-playback rewind-to-start screens at the end of a recording:
        # When Guitar Pro / TuxGuitar stops playing at the end of a video, it jumps back to Bar 1
        # (matching the opening score page, possibly slightly shifted) for a brief moment before fade-out.
        cur_sig = _edge_signature(page.clean_image)
        cur_norm = float(np.linalg.norm(cur_sig))
        if first_valid_sig is None:
            first_valid_sig = cur_sig
            first_valid_norm = cur_norm
        elif (
            len(pages) >= 4
            and p_idx >= len(pages) - 3
            and sum(nf for _, _, _, nf in visits) <= 4
            and first_valid_norm > 1e-3
            and cur_norm > 1e-3
            and cur_sig.shape == first_valid_sig.shape
        ):
            cos_first = float(np.sum(cur_sig * first_valid_sig) / (cur_norm * first_valid_norm))
            win_f = cv2.createHanningWindow((cur_sig.shape[1], cur_sig.shape[0]), cv2.CV_32F)
            _, phase_resp = cv2.phaseCorrelate(cur_sig, first_valid_sig, win_f)
            if cos_first >= 0.80 or phase_resp >= 0.35:
                continue

        # Cross-page seam deduplication: merge ONLY the single active bar split across a scroll turn
        if prev_valid_page is not None and timeline:
            dx = page.scroll_dx_from_prev
            if dx is None:
                # Check backward scroll (e.g. jumping back for a multi-page repeat)
                back_cands = find_step_scroll_dx_candidates(page.clean_image, prev_valid_page.clean_image)
                if back_cands and back_cands[0][1] >= 0.55:
                    dx = -back_cands[0][0]

            if dx is not None:
                last_ev = timeline[-1]
                first_k, first_t0, first_t1, first_nf = visits[0]
                cur_s = spans[first_k]
                prev_s = last_ev.span
                mapped_cx = cur_s.x_center + dx
                tol = max(20.0, min(48.0, prev_s.width * 0.20))
                if (prev_s.x0 - tol) <= mapped_cx <= (prev_s.x1 + tol):
                    img_w = page.clean_image.shape[1]
                    prev_clipped = prev_s.x0 <= 8 or prev_s.x1 >= img_w - 20
                    cur_clipped = cur_s.x0 <= 8 or cur_s.x1 >= img_w - 20
                    if (prev_clipped and not cur_clipped) or (
                        prev_clipped == cur_clipped and first_nf > last_ev.frame_count
                    ):
                        new_pid = _get_or_create_phys(p_idx, page, first_k, cur_s)
                        last_ev.phys_id = new_pid
                        last_ev.page_idx = p_idx
                        last_ev.span = cur_s
                    last_ev.end_sec = max(last_ev.end_sec, first_t1)
                    last_ev.frame_count += first_nf
                    visits = visits[1:]

        for span_k, t0, t1, nf in visits:
            sp = spans[span_k]
            pid = _get_or_create_phys(p_idx, page, span_k, sp)
            timeline.append(
                _PlayedBarEvent(
                    phys_id=pid,
                    page_idx=p_idx,
                    span=sp,
                    start_sec=t0,
                    end_sec=t1,
                    frame_count=nf,
                )
            )

        prev_valid_page = page

    # Auto-detect per-track Capo from the opening bar on the first valid score page
    detected_capos: list[int] = [0] * len(layout.tracks)
    if timeline:
        first_ev = timeline[0]
        first_page = pages[first_ev.page_idx]
        for ti, tr in enumerate(layout.tracks):
            top_y = (tr.notation_line_ys[0] if tr.notation_line_ys is not None else tr.tab_string_ys[0]) - ry
            sp_val = tr.notation_line_spacing if tr.notation_line_spacing is not None else tr.tab_line_spacing
            detected_capos[ti] = detect_track_capo_from_first_bar(
                first_page.clean_image,
                first_ev.span.x0,
                first_ev.span.x1,
                top_staff_y_in_roi=top_y,
                staff_spacing=sp_val,
                is_dark_theme=is_dark,
            )

    return phys_bars, timeline, detected_capos


def run_pipeline(config: PipelineConfig) -> PipelineResult:
    """Execute the complete GuitarOCR-backed video -> TuxGuitar 2.0 (.tg) pipeline."""
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tuning_midi = parse_tuning(config.tuning)
    num_strings = len(tuning_midi)

    # 1. Ensure GuitarOCR ONNX/GGUF models & llama.cpp Vulkan binary are cached locally
    assets = ensure_model_assets(
        models_dir=config.models_dir,
        llama_server_override=config.llama_server,
        prefer_vulkan=True,
    )

    # 2. Fetch media (yt-dlp cache or local file); only extract audio when --with-sync is set
    bundle = fetch_media(
        source=config.source,
        output_dir=out_dir,
        cache_dir=config.cache_dir,
        start_sec=config.start_sec,
        end_sec=config.end_sec,
        extract_audio=config.with_sync,
    )
    reader = VideoReader(bundle.video_path, start_sec=config.start_sec, end_sec=config.end_sec)

    # 3. Auto score layout (single-track TAB vs multi-track / notation+TAB 'both') & mode detection
    layout = detect_score_layout(reader, num_strings=num_strings, manual_roi=config.roi)
    if config.mode == "auto":
        mode_used, _ = detect_progression_mode(reader, layout.full_roi)
    else:
        mode_used = config.mode
    is_dark = layout.theme == "dark"

    debug_dir = out_dir / "debug"
    measures_dir = debug_dir / "measures"
    base_name = _safe_filename(bundle.title)
    tg_filename = f"{base_name}.tg"
    metadata = SongMetadata(
        title=bundle.title,
        transcriber="video-to-tg (GuitarOCR)",
        source_url=bundle.source_url,
        source_file=bundle.source_file,
    )

    if layout.is_multitrack or layout.has_notation:
        return _run_multitrack_pipeline(
            config=config,
            assets=assets,
            bundle=bundle,
            reader=reader,
            layout=layout,
            mode_used=mode_used,
            tuning_midi=tuning_midi,
            out_dir=out_dir,
            debug_dir=debug_dir,
            measures_dir=measures_dir,
            tg_filename=tg_filename,
            metadata=metadata,
        )

    # Classic single-track TAB-only pipeline (Song 1 / Song 2)
    t0_geom = layout.tracks[0]
    top_string_y_in_roi = t0_geom.tab_string_ys[0] - layout.full_roi[1]

    # 4. Layout detection (auxiliary-layout.onnx on DirectML/CPU) & unique measure extraction
    console.print(
        f"[cyan]Layout & measure extraction[/cyan] (mode={mode_used}, theme={layout.theme}, roi={layout.full_roi})..."
    )
    layout_det = OnnxLayoutDetector(assets.layout_onnx, prefer_directml=True)
    measures = _extract_unique_measures_from_video(
        reader=reader,
        roi=layout.full_roi,
        top_string_y_in_roi=top_string_y_in_roi,
        line_spacing=t0_geom.tab_line_spacing,
        mode_used=mode_used,
        is_dark_theme=is_dark,
        layout_det=layout_det,
    )
    console.print(f"  Extracted [bold]{len(measures)}[/bold] unique measures.")

    # Save cropped measure images when --debug is enabled
    measure_crop_paths: list[Path] = []
    measure_relpaths: list[str | None] = []
    if config.debug and measures:
        measures_dir.mkdir(parents=True, exist_ok=True)
        for idx, m in enumerate(measures, start=1):
            fname = f"bar_{idx:04d}.png"
            out_png = measures_dir / fname
            cv2.imwrite(str(out_png), cv2.cvtColor(m.crop_rgb, cv2.COLOR_RGB2BGR))
            measure_crop_paths.append(out_png)
            measure_relpaths.append(f"measures/{fname}")
    else:
        measure_relpaths = [None] * len(measures)

    # 5. Measure-level TAB & rhythm OCR via GuitarOCR GGUF (llama.cpp Vulkan on RX 7600)
    # Skip VLM inference on visually verified empty / whole-measure rest bars (faster + 0 hallucinations!)
    ocr_inputs: list[MeasureOcrInput] = []
    using_gpu = False
    if measures:
        ocr_indices = [idx for idx, m in enumerate(measures) if not m.is_whole_rest]
        raw_obs_by_idx: dict[int, dict[str, object]] = {}
        if ocr_indices:
            with ScoreOcrEngine(assets, parallel=config.parallel) as engine:
                using_gpu = engine.using_gpu
                accel_label = f"{engine.device_label} x{engine.parallel}" if using_gpu else f"CPU x{engine.parallel}"

                def _on_prog(done: int, tot: int) -> None:
                    progress.update(task_id, completed=done)
                    if done == tot or done % 20 == 0:
                        console.print(f"  [dim]OCR progress: {done}/{tot} bars[/dim]")

                with Progress(
                    TextColumn(f"[cyan]GuitarOCR ({accel_label})"),
                    BarColumn(),
                    TextColumn("{task.completed}/{task.total} bars"),
                    TimeElapsedColumn(),
                    TimeRemainingColumn(),
                    console=console,
                ) as progress:
                    task_id = progress.add_task("ocr", total=len(ocr_indices))
                    batch_obs = engine.recognize_batch(
                        [measures[i].crop_rgb for i in ocr_indices],
                        mode="tab",
                        on_progress=_on_prog,
                    )
            for i, obs in zip(ocr_indices, batch_obs):
                raw_obs_by_idx[i] = obs

        skipped_rests = len(measures) - len(ocr_indices)
        if skipped_rests > 0:
            console.print(f"  [dim]Skipped VLM on {skipped_rests} visually verified whole-rest bar(s).[/dim]")

        if config.debug:
            debug_dir.mkdir(parents=True, exist_ok=True)
            raw_dump = [
                {
                    "bar_index": idx,
                    "printed_bar_number": m.printed_bar_number,
                    "start_sec": round(m.start_sec, 3),
                    "end_sec": round(m.end_sec, 3),
                    "is_whole_rest": m.is_whole_rest,
                    "observation": raw_obs_by_idx.get(idx),
                }
                for idx, m in enumerate(measures)
            ]
            (debug_dir / "raw_observations.json").write_text(
                json.dumps(raw_dump, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        for idx, m in enumerate(measures):
            if m.is_whole_rest:
                obs_dict: dict[str, object] = {
                    "state": {},
                    "voices": [
                        {
                            "voice": 0,
                            "events": [
                                {"start": 0, "duration": "w", "status": "rest", "notes": []}
                            ],
                        }
                    ],
                    "relations": [],
                }
            else:
                obs_dict = raw_obs_by_idx[idx]
            ocr_inputs.append(
                MeasureOcrInput(
                    observation=obs_dict,
                    source_start_sec=m.start_sec,
                    source_end_sec=m.end_sec,
                    crop_image_name=measure_relpaths[idx],
                    visual_bends=m.visual_bends,
                    visual_tremolos=m.visual_tremolos,
                    visual_glyphs=m.visual_glyphs,
                    visual_ties=m.visual_ties,
                    visual_stroke_arrows=m.visual_stroke_arrows,
                    printed_bar_number=m.printed_bar_number,
                )
            )

    # 6. Assemble ScoreIR (strictly sanitized for 0 TuxGuitar 2.0 Measure errors) & write .tg
    score = assemble_observations_to_score(
        items=ocr_inputs,
        metadata=metadata,
        tuning_midi=tuning_midi,
        bpm=config.bpm,
        include_chords=config.include_chords,
        max_fret=config.max_fret,
    )

    tg_path = write_tg(score, out_dir / tg_filename, include_let_ring=config.include_let_ring)
    ir_path = score.save_json(out_dir / "score_ir.json")

    # 7. Optional audio sync (--with-sync)
    sync_path: Path | None = None
    sync_points: SyncPointsFile | None = None
    if config.with_sync:
        audio_info = analyze_audio_beats(bundle.audio_path)
        sync_points = build_sync_points_from_score(
            score=score,
            audio_analysis=audio_info,
            source_score_name=tg_filename,
            audio_source_name=bundle.audio_path.name if bundle.audio_path else "audio.wav",
            video_duration_sec=reader.info.duration_sec,
        )
        sync_path = sync_points.save_json(out_dir / "sync_points.json")

    # 8. Debug review outputs
    md_report, json_report = generate_low_confidence_report(
        score,
        debug_dir=debug_dir,
        mode=mode_used,
        theme=layout.theme,
    )
    review_html_path: Path | None = None
    if config.debug:
        review_html_path = generate_review_html(
            score=score,
            debug_dir=debug_dir,
            measure_image_relpaths=measure_relpaths,
            mode=mode_used,
            theme=layout.theme,
            using_gpu=using_gpu,
        )

    return PipelineResult(
        tg_path=tg_path,
        ir_path=ir_path,
        sync_path=sync_path,
        audio_path=bundle.audio_path,
        review_html_path=review_html_path,
        debug_report_path=md_report,
        debug_report_json_path=json_report,
        measure_crop_paths=measure_crop_paths,
        mode_used=mode_used,
        theme_detected=layout.theme,
        using_gpu=using_gpu,
        score=score,
        sync_points=sync_points,
    )


def _run_multitrack_pipeline(
    config: PipelineConfig,
    assets,
    bundle,
    reader: VideoReader,
    layout: ScoreLayoutResult,
    mode_used: str,
    tuning_midi: list[int],
    out_dir: Path,
    debug_dir: Path,
    measures_dir: Path,
    tg_filename: str,
    metadata: SongMetadata,
) -> PipelineResult:
    """Execute the multi-track / notation+TAB ('both') linear playback-order pipeline."""
    n_tracks = len(layout.tracks)
    modes_desc = ", ".join(f"T{t.track_index + 1}:{t.mode}" for t in layout.tracks)
    console.print(
        f"[cyan]Multi-track / notation+TAB extraction[/cyan] "
        f"({n_tracks} tracks [{modes_desc}], theme={layout.theme}, roi={layout.full_roi})..."
    )

    phys_bars, timeline, detected_capos = _extract_multitrack_playback_measures(reader, layout)
    # Apply CLI --capo override if provided
    effective_capos = list(detected_capos)
    if config.capo:
        for ti in range(min(n_tracks, len(config.capo))):
            effective_capos[ti] = max(0, min(12, int(config.capo[ti])))

    expanded_total = sum(phys_bars[ev.phys_id].multi_rest_count for ev in timeline)
    console.print(
        f"  Tracked [bold]{len(timeline)}[/bold] played bar visits "
        f"([bold]{len(phys_bars)}[/bold] unique on-screen bars, "
        f"[bold]{expanded_total}[/bold] linear bars after multi-rest expansion). "
        f"Capo: {effective_capos}"
    )

    # Save 1 PNG per unique physical (track, phys_id) when --debug is enabled
    measure_crop_paths: list[Path] = []
    phys_relpaths: dict[tuple[int, int], str | None] = {}
    if config.debug and phys_bars:
        measures_dir.mkdir(parents=True, exist_ok=True)
        for pb in phys_bars:
            for ti in range(n_tracks):
                fname = f"t{ti + 1}_phys_{pb.phys_id + 1:04d}.png"
                out_png = measures_dir / fname
                cv2.imwrite(str(out_png), cv2.cvtColor(pb.track_crops_rgb[ti], cv2.COLOR_RGB2BGR))
                measure_crop_paths.append(out_png)
                phys_relpaths[(ti, pb.phys_id)] = f"measures/{fname}"

    # Determine which unique physical (track_idx, phys_id) crops need GuitarOCR VLM inference.
    # Skip empty TAB bars unless ALL tracks are empty (run Track 0 only to capture printed time sigs!).
    ocr_jobs_by_mode: dict[str, list[tuple[int, int, np.ndarray]]] = {}
    for pb in phys_bars:
        all_empty = all(pb.track_empty_tab)
        for ti, tr in enumerate(layout.tracks):
            need_ocr = False
            if pb.multi_rest_count >= 2:
                # Run Track 0 only on opening multi-rest (bar 0) to capture initial time signature
                need_ocr = pb.phys_id == 0 and ti == 0
            elif not pb.track_empty_tab[ti]:
                need_ocr = True
            elif all_empty and ti == 0:
                need_ocr = True
            if need_ocr:
                ocr_jobs_by_mode.setdefault(tr.mode, []).append((ti, pb.phys_id, pb.track_crops_rgb[ti]))

    raw_obs_by_phys: dict[tuple[int, int], dict[str, object]] = {}
    using_gpu = False
    total_jobs = sum(len(v) for v in ocr_jobs_by_mode.values())
    if total_jobs > 0:
        with ScoreOcrEngine(assets, parallel=config.parallel) as engine:
            using_gpu = engine.using_gpu
            accel_label = f"{engine.device_label} x{engine.parallel}" if using_gpu else f"CPU x{engine.parallel}"
            done_offset = 0

            with Progress(
                TextColumn(f"[cyan]GuitarOCR ({accel_label})"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total} crops"),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                task_id = progress.add_task("ocr", total=total_jobs)
                for ocr_mode, jobs in ocr_jobs_by_mode.items():
                    def _on_prog(done: int, tot: int, _off: int = done_offset) -> None:
                        cur = _off + done
                        progress.update(task_id, completed=cur)
                        if cur == total_jobs or cur % 30 == 0:
                            console.print(f"  [dim]OCR progress: {cur}/{total_jobs} crops[/dim]")

                    batch_obs = engine.recognize_batch(
                        [j[2] for j in jobs],
                        mode=ocr_mode,
                        on_progress=_on_prog,
                    )
                    for (ti, pid, _), obs in zip(jobs, batch_obs):
                        raw_obs_by_phys[(ti, pid)] = obs
                    done_offset += len(jobs)

    # Expand linear playback timeline (including multi-bar rests) into per-track MeasureOcrInput lists
    tracks_ocr_inputs: list[list[MeasureOcrInput]] = [[] for _ in range(n_tracks)]
    per_track_relpaths: list[list[str | None]] = [[] for _ in range(n_tracks)]
    raw_tracks_dump: list[list[dict[str, object]]] = [[] for _ in range(n_tracks)]

    rest_obs_template: dict[str, object] = {
        "state": {},
        "voices": [{"voice": 0, "events": [{"start": 0, "duration": "w", "status": "rest", "notes": []}]}],
        "relations": [],
    }

    for ev in timeline:
        pb = phys_bars[ev.phys_id]
        n_rep = max(1, pb.multi_rest_count)
        dur_span = max(0.0, ev.end_sec - ev.start_sec)
        for rep_k in range(n_rep):
            t0 = ev.start_sec + (dur_span * rep_k / n_rep)
            t1 = ev.start_sec + (dur_span * (rep_k + 1) / n_rep)
            for ti, tr in enumerate(layout.tracks):
                rel = phys_relpaths.get((ti, pb.phys_id))
                per_track_relpaths[ti].append(rel)

                is_mr_rest = pb.multi_rest_count >= 2
                is_empty = True if is_mr_rest else pb.track_empty_tab[ti]
                obs = raw_obs_by_phys.get((ti, pb.phys_id))
                # Only propagate opening multi-rest's state.time onto the first expanded bar (rep_k == 0)
                if is_mr_rest and rep_k > 0:
                    obs = rest_obs_template
                elif obs is None:
                    obs = rest_obs_template

                tracks_ocr_inputs[ti].append(
                    MeasureOcrInput(
                        observation=obs,
                        source_start_sec=t0,
                        source_end_sec=t1,
                        crop_image_name=rel,
                        mode=tr.mode,
                        is_empty_tab=is_empty,
                        visual_both_features=None if is_empty else pb.track_both_features[ti],
                    )
                )
                raw_tracks_dump[ti].append(
                    {
                        "bar_index": len(tracks_ocr_inputs[ti]) - 1,
                        "phys_id": pb.phys_id,
                        "crop_relpath": rel,
                        "start_sec": round(t0, 3),
                        "end_sec": round(t1, 3),
                        "is_empty_tab": is_empty,
                        "multi_rest_count": pb.multi_rest_count,
                        "observation": obs,
                    }
                )

    track_colors = [
        (255, 0, 0),
        (0, 128, 255),
        (0, 180, 80),
        (200, 100, 255),
    ]
    track_configs = [
        TrackAssemblyConfig(
            name=f"Guitar {ti + 1}",
            tuning_midi=list(tuning_midi),
            capo=effective_capos[ti],
            max_fret=config.max_fret,
            color=track_colors[ti % len(track_colors)],
            channel_program=29,
            channel_name=f"Electric Guitar {ti + 1}",
        )
        for ti in range(n_tracks)
    ]

    if config.debug:
        debug_dir.mkdir(parents=True, exist_ok=True)
        multitrack_dump = {
            "format": "multitrack_v1",
            "bpm": config.bpm,
            "include_chords": config.include_chords,
            "max_fret": config.max_fret,
            "tracks": [
                {
                    "track_index": ti,
                    "name": track_configs[ti].name,
                    "mode": layout.tracks[ti].mode,
                    "capo": effective_capos[ti],
                    "tuning_midi": list(tuning_midi),
                    "measures": raw_tracks_dump[ti],
                }
                for ti in range(n_tracks)
            ],
        }
        (debug_dir / "raw_observations.json").write_text(
            json.dumps(multitrack_dump, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    score = assemble_multitrack_observations_to_score(
        tracks_items=tracks_ocr_inputs,
        metadata=metadata,
        track_configs=track_configs,
        bpm=config.bpm,
        include_chords=config.include_chords,
    )

    tg_path = write_tg(score, out_dir / tg_filename, include_let_ring=config.include_let_ring)
    ir_path = score.save_json(out_dir / "score_ir.json")

    sync_path: Path | None = None
    sync_points: SyncPointsFile | None = None
    if config.with_sync:
        audio_info = analyze_audio_beats(bundle.audio_path)
        sync_points = build_sync_points_from_score(
            score=score,
            audio_analysis=audio_info,
            source_score_name=tg_filename,
            audio_source_name=bundle.audio_path.name if bundle.audio_path else "audio.wav",
            video_duration_sec=reader.info.duration_sec,
        )
        sync_path = sync_points.save_json(out_dir / "sync_points.json")

    md_report, json_report = generate_low_confidence_report(
        score,
        debug_dir=debug_dir,
        mode=mode_used,
        theme=layout.theme,
    )
    review_html_path: Path | None = None
    if config.debug:
        review_html_path = generate_review_html(
            score=score,
            debug_dir=debug_dir,
            measure_image_relpaths=per_track_relpaths[0],
            per_track_image_relpaths=per_track_relpaths,
            mode=mode_used,
            theme=layout.theme,
            using_gpu=using_gpu,
        )

    return PipelineResult(
        tg_path=tg_path,
        ir_path=ir_path,
        sync_path=sync_path,
        audio_path=bundle.audio_path,
        review_html_path=review_html_path,
        debug_report_path=md_report,
        debug_report_json_path=json_report,
        measure_crop_paths=measure_crop_paths,
        mode_used=mode_used,
        theme_detected=layout.theme,
        using_gpu=using_gpu,
        score=score,
        sync_points=sync_points,
    )
