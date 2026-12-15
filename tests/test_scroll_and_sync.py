"""Tests for horizontal-scroll mode detection, panorama stitching, and optional sync_points.json."""

from __future__ import annotations

from pathlib import Path

from tests.fixtures.synthetic_tab import render_scroll_video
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
from video_to_tg.rhythm import analyze_audio_beats, build_sync_points_from_score
from video_to_tg.vision.roi_detector import detect_progression_mode, detect_tab_roi
from video_to_tg.vision.scroll_stitcher import stitch_scrolling_strip


def _make_scroll_test_score() -> ScoreIR:
    headers = [MeasureHeaderIR(number=i + 1, tempo=TempoIR(bpm=120.0)) for i in range(4)]
    measures = [
        TrackMeasureIR(
            beats=[
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=6, fret=0)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=5, fret=2)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=4, fret=2)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=3, fret=0)]),
            ]
        ),
        TrackMeasureIR(
            beats=[
                BeatIR(duration=DurationIR(value=8), notes=[NoteIR(string=2, fret=3)]),
                BeatIR(duration=DurationIR(value=8), notes=[NoteIR(string=1, fret=5)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=7)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=12)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=2, fret=10)]),
            ]
        ),
        TrackMeasureIR(
            beats=[
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=6, fret=3), NoteIR(string=5, fret=5)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=4, fret=5)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=3, fret=7)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=2, fret=8)]),
            ]
        ),
        TrackMeasureIR(
            beats=[
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=15)]),
                BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=2, fret=14)]),
                BeatIR(duration=DurationIR(value=2), notes=[NoteIR(string=1, fret=12)]),
            ]
        ),
    ]
    return ScoreIR(measure_headers=headers, tracks=[TrackIR(measures=measures)])


def test_scroll_stitch_and_optional_sync_builder(tmp_path: Path) -> None:
    score = _make_scroll_test_score()
    mp4 = tmp_path / "scroll_dark.mp4"
    render_scroll_video(score, mp4, theme="dark", bar_width=460, fps=15, with_audio=True)

    out_dir = tmp_path / "out_scroll"
    bundle = fetch_media(str(mp4), out_dir, extract_audio=True)
    assert bundle.audio_path is not None and bundle.audio_path.exists()

    reader = VideoReader(bundle.video_path)
    roi_res = detect_tab_roi(reader, num_strings=6)
    assert roi_res.theme == "dark"

    mode, mode_conf = detect_progression_mode(reader, roi_res.roi, sample_fps=5.0)
    assert mode == "scroll", f"Expected scroll mode, got {mode} (conf={mode_conf})"

    strip = stitch_scrolling_strip(reader, roi_res.roi, sample_fps=15.0)
    assert strip.image_bgr.shape[1] > roi_res.roi[2] + 600
    assert len(strip.time_anchors) >= 10
    assert strip.median_px_per_sec > 50.0

    audio_info = analyze_audio_beats(bundle.audio_path)
    assert audio_info.duration_sec > 5.0
    sync = build_sync_points_from_score(
        score=score,
        audio_analysis=audio_info,
        source_score_name="scroll_dark.tg",
        audio_source_name="audio.wav",
        video_duration_sec=reader.info.duration_sec,
    )
    sync_path = sync.save_json(out_dir / "sync_points.json")
    assert sync_path.exists()
    assert len(sync.points) == 16
    for i in range(1, len(sync.points)):
        assert sync.points[i].audioTimeSec > sync.points[i - 1].audioTimeSec
        assert sync.points[i].tick >= sync.points[i - 1].tick
