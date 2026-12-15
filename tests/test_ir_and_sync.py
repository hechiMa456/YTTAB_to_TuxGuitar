"""Tests for ScoreIR, tuning presets, and sync_points.json v1 schema."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from video_to_tg.ir import (
    BeatIR,
    DurationIR,
    MeasureHeaderIR,
    NoteIR,
    ScoreIR,
    SyncPoint,
    SyncPointsFile,
    TrackIR,
    TrackMeasureIR,
    format_tuning,
    parse_tuning,
)


def test_tuning_presets_and_custom_parsers() -> None:
    assert parse_tuning("standard") == [64, 59, 55, 50, 45, 40]
    assert parse_tuning("drop-d") == [64, 59, 55, 50, 45, 38]
    assert parse_tuning("half-step-down") == [63, 58, 54, 49, 44, 39]
    assert parse_tuning("E4,B3,G3,D3,A2,E2") == [64, 59, 55, 50, 45, 40]
    assert parse_tuning("D2 A2 D3 G3 B3 E4") == [64, 59, 55, 50, 45, 38]
    assert parse_tuning("D A D G B E") == [64, 59, 55, 50, 45, 38]
    assert parse_tuning("40,45,50,55,59,64") == [64, 59, 55, 50, 45, 40]
    assert format_tuning([64, 59, 55, 50, 45, 38]) == "D2 A2 D3 G3 B3 E4"


def test_score_ir_json_roundtrip(tmp_path: Path) -> None:
    ir = ScoreIR(
        measure_headers=[MeasureHeaderIR(number=1)],
        tracks=[
            TrackIR(
                name="Lead Guitar",
                measures=[
                    TrackMeasureIR(
                        beats=[
                            BeatIR(
                                duration=DurationIR(value=8),
                                notes=[NoteIR(string=1, fret=12, confidence=0.92)],
                                confidence=0.92,
                            )
                        ]
                    )
                ],
            )
        ],
    )
    out = ir.save_json(tmp_path / "score_ir.json")
    loaded = ScoreIR.load_json(out)
    assert loaded == ir


def test_sync_points_v1_schema_and_monotonicity(tmp_path: Path) -> None:
    sync = SyncPointsFile(
        sourceScore="output.tg",
        audioSource="audio.wav",
        leadInSec=0.0,
        totalDurationSec=12.5,
        points=[
            SyncPoint(
                barIndex=0,
                displayBarNumber=1,
                beatIndex=0,
                tick=0,
                refTimeSec=0.0,
                audioTimeSec=1.24,
                bpm=140.0,
            ),
            SyncPoint(
                barIndex=0,
                displayBarNumber=1,
                beatIndex=1,
                tick=960,
                refTimeSec=0.429,
                audioTimeSec=1.67,
                bpm=140.0,
            ),
        ],
    )
    out = sync.save_json(tmp_path / "sync_points.json")
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["version"] == 1
    # Optional x / width omitted cleanly when None
    assert "x" not in raw["points"][0]
    assert "width" not in raw["points"][0]
    assert SyncPointsFile.load_json(out) == sync

    # Non-monotonic audioTimeSec must raise ValueError
    with pytest.raises(ValueError, match="monotonically"):
        SyncPointsFile(
            sourceScore="output.tg",
            audioSource="audio.wav",
            totalDurationSec=10.0,
            points=[
                SyncPoint(
                    barIndex=0,
                    displayBarNumber=1,
                    beatIndex=0,
                    tick=0,
                    refTimeSec=0.0,
                    audioTimeSec=2.0,
                    bpm=120.0,
                ),
                SyncPoint(
                    barIndex=0,
                    displayBarNumber=1,
                    beatIndex=1,
                    tick=960,
                    refTimeSec=0.5,
                    audioTimeSec=1.5,
                    bpm=120.0,
                ),
            ],
        )
