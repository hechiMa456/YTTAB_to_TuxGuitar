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
from video_to_tg.ocr.layout_onnx import LayoutMeasureBox, OnnxLayoutDetector, crop_measure_for_ocr
from video_to_tg.ocr.llama_engine import ScoreOcrEngine
from video_to_tg.ocr.observation_adapter import MeasureOcrInput, assemble_observations_to_score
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
from video_to_tg.vision.page_extractor import PageSegment, extract_tab_pages
from video_to_tg.vision.roi_detector import detect_progression_mode, detect_tab_roi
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
    max_fret: int = 24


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

    # 3. Auto TAB ROI & progression mode detection
    roi_res = detect_tab_roi(reader, num_strings=num_strings, manual_roi=config.roi)
    if config.mode == "auto":
        mode_used, _ = detect_progression_mode(reader, roi_res.roi)
    else:
        mode_used = config.mode
    is_dark = roi_res.theme == "dark"
    top_string_y_in_roi = roi_res.string_ys_in_frame[0] - roi_res.roi[1]

    # 4. Layout detection (auxiliary-layout.onnx on DirectML/CPU) & unique measure extraction
    console.print(
        f"[cyan]Layout & measure extraction[/cyan] (mode={mode_used}, theme={roi_res.theme}, roi={roi_res.roi})..."
    )
    layout_det = OnnxLayoutDetector(assets.layout_onnx, prefer_directml=True)
    measures = _extract_unique_measures_from_video(
        reader=reader,
        roi=roi_res.roi,
        top_string_y_in_roi=top_string_y_in_roi,
        line_spacing=roi_res.line_spacing,
        mode_used=mode_used,
        is_dark_theme=is_dark,
        layout_det=layout_det,
    )
    console.print(f"  Extracted [bold]{len(measures)}[/bold] unique measures.")

    # Save cropped measure images when --debug is enabled
    debug_dir = out_dir / "debug"
    measures_dir = debug_dir / "measures"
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
    base_name = _safe_filename(bundle.title)
    tg_filename = f"{base_name}.tg"
    metadata = SongMetadata(
        title=bundle.title,
        transcriber="video-to-tg (GuitarOCR)",
        source_url=bundle.source_url,
        source_file=bundle.source_file,
    )
    score = assemble_observations_to_score(
        items=ocr_inputs,
        metadata=metadata,
        tuning_midi=tuning_midi,
        bpm=config.bpm,
        include_chords=config.include_chords,
        max_fret=config.max_fret,
    )

    tg_path = write_tg(score, out_dir / tg_filename)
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
        theme=roi_res.theme,
    )
    review_html_path: Path | None = None
    if config.debug:
        review_html_path = generate_review_html(
            score=score,
            debug_dir=debug_dir,
            measure_image_relpaths=measure_relpaths,
            mode=mode_used,
            theme=roi_res.theme,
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
        theme_detected=roi_res.theme,
        using_gpu=using_gpu,
        score=score,
        sync_points=sync_points,
    )
