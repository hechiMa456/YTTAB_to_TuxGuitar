"""Tests for media fetch, automatic TAB ROI/mode detection, and page keyframe extraction."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.fixtures.synthetic_tab import render_measures_strip, render_page_video
from video_to_tg.ir import (
    BeatIR,
    DurationIR,
    MeasureHeaderIR,
    NoteIR,
    ScoreIR,
    TempoIR,
    TrackIR,
    TrackMeasureIR,
)
from video_to_tg.media import VideoReader, fetch_media
from video_to_tg.vision.page_extractor import extract_tab_pages
from video_to_tg.vision.roi_detector import (
    detect_progression_mode,
    detect_tab_roi,
    detect_tab_roi_from_frame,
)


def _make_step2_test_score() -> ScoreIR:
    headers = [MeasureHeaderIR(number=i + 1, tempo=TempoIR(bpm=120.0)) for i in range(4)]
    measures = [
        TrackMeasureIR(
            beats=[
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=6, fret=0), NoteIR(string=3, fret=2)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=5, fret=3)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=4, fret=5)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=2, fret=7)]),
            ]
        ),
        TrackMeasureIR(
            beats=[
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=10)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=2, fret=12)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=3, fret=15)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=24)]),
            ]
        ),
        TrackMeasureIR(
            beats=[
                BeatIR(duration=DurationIR(value=8), notes=[NoteIR(string=6, fret=1)]),
                BeatIR(duration=DurationIR(value=8), notes=[NoteIR(string=5, fret=4)]),
                BeatIR(duration=DurationIR(value=8), notes=[NoteIR(string=4, fret=6)]),
                BeatIR(duration=DurationIR(value=8), notes=[NoteIR(string=3, fret=8)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=2, fret=9)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=11)]),
            ]
        ),
        TrackMeasureIR(
            beats=[
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=6, fret=5), NoteIR(string=5, fret=7)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=4, fret=14)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=3, fret=17)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=2, fret=19)]),
            ]
        ),
    ]
    return ScoreIR(measure_headers=headers, tracks=[TrackIR(measures=measures)])


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_page_mode_roi_and_keyframe_extraction(tmp_path: Path, theme: str) -> None:
    score = _make_step2_test_score()
    mp4 = tmp_path / f"page_{theme}.mp4"
    render_page_video(score, mp4, theme=theme, bars_per_page=2, fps=10, with_audio=False)

    bundle = fetch_media(str(mp4), tmp_path / f"out_{theme}", extract_audio=False)
    assert bundle.video_path == mp4.resolve()
    assert bundle.audio_path is None

    reader = VideoReader(bundle.video_path)
    roi_res = detect_tab_roi(reader, num_strings=6)
    assert roi_res.theme == theme
    assert len(roi_res.string_ys_in_frame) == 6
    assert roi_res.confidence >= 0.70

    mode, mode_conf = detect_progression_mode(reader, roi_res.roi, sample_fps=4.0)
    assert mode == "page", f"Expected page mode, got {mode} (conf={mode_conf})"

    pages = extract_tab_pages(reader, roi_res.roi, sample_fps=4.0, min_page_frames=2)
    assert len(pages) == 2, f"Expected 2 pages, got {len(pages)}"
    assert sum(len(p.cursor_samples) for p in pages) >= 6


def test_roi_detection_on_dense_16th_note_broken_strings() -> None:
    """Regression test: 6-string ROI must be detected even when dense 16th-note knockout boxes
    break horizontal string lines into short ~15-25px dashes on a 1920x1080 dark-top video.
    """
    headers = [MeasureHeaderIR(number=i + 1, tempo=TempoIR(bpm=165.0)) for i in range(3)]
    dense_bar = TrackMeasureIR(
        beats=[
            BeatIR(
                duration=DurationIR(value=16),
                notes=[
                    NoteIR(string=1, fret=14),
                    NoteIR(string=2, fret=14),
                    NoteIR(string=3, fret=12),
                    NoteIR(string=4, fret=14),
                ],
            )
            for _ in range(12)
        ]
    )
    score = ScoreIR(measure_headers=headers, tracks=[TrackIR(measures=[dense_bar, dense_bar, dense_bar])])
    strip, _ = render_measures_strip(score, [0, 1, 2], theme="light", bar_width=600, strip_height=300, line_spacing=26)
    strip_resized = cv2.resize(strip, (1920, 320))

    frame = np.full((1080, 1920, 3), (30, 32, 38), dtype=np.uint8)
    cv2.rectangle(frame, (1100, 480), (1860, 720), (245, 245, 245), -1)
    frame[760:1080, 0:1920] = strip_resized

    roi_res = detect_tab_roi_from_frame(frame, num_strings=6)
    assert roi_res is not None
    assert roi_res.theme == "light"
    assert len(roi_res.string_ys_in_frame) == 6
    assert roi_res.roi[1] >= 740 and roi_res.roi[3] >= 220


def test_step_scroll_dx_disambiguates_repeating_riff_aliases() -> None:
    """Repeating bars across a page scroll create a spurious small-dx alias; multi-peak
    candidate search + expected_dx prior must recover the true large scroll jump.
    """
    from video_to_tg.vision.page_extractor import (
        estimate_step_scroll_dx,
        find_step_scroll_dx_candidates,
    )

    headers = [MeasureHeaderIR(number=i + 1, tempo=TempoIR(bpm=140.0)) for i in range(7)]
    riff_bar = TrackMeasureIR(
        beats=[
            BeatIR(duration=DurationIR(value=8), notes=[NoteIR(string=1, fret=11), NoteIR(string=2, fret=11)]),
            BeatIR(duration=DurationIR(value=8), notes=[NoteIR(string=1, fret=11), NoteIR(string=2, fret=11)]),
            BeatIR(duration=DurationIR(value=8), notes=[NoteIR(string=3, fret=9), NoteIR(string=4, fret=9)]),
            BeatIR(duration=DurationIR(value=8), notes=[NoteIR(string=1, fret=11), NoteIR(string=2, fret=11)]),
            BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=2, fret=12)]),
            BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=14)]),
        ]
    )
    score = ScoreIR(measure_headers=headers, tracks=[TrackIR(measures=[riff_bar] * 7)])
    full_strip, _ = render_measures_strip(
        score, list(range(7)), theme="light", bar_width=400, strip_height=280, line_spacing=24
    )
    # Two 1600px windows scrolled by true dx = 800px (2 identical riff bars!)
    prev_win = full_strip[:, 0:1600].copy()
    cur_win = full_strip[:, 800:2400].copy()

    cands = find_step_scroll_dx_candidates(prev_win, cur_win)
    dxs = [c[0] for c in cands]
    assert any(abs(d - 800.0) <= 10.0 for d in dxs), f"Expected ~800 in {cands}"

    dx_chosen, score_chosen = estimate_step_scroll_dx(prev_win, cur_win, expected_dx=800.0)
    assert dx_chosen is not None and abs(dx_chosen - 800.0) <= 10.0
    assert score_chosen >= 0.70
