"""Unit tests for GuitarOCR Observation JSON adapter, cross-bar ties/spans, and review.html."""

from __future__ import annotations

from pathlib import Path

from video_to_tg.debug.review_html import generate_review_html
from video_to_tg.ir.schema import SongMetadata
from video_to_tg.ir.tuning import parse_tuning
from video_to_tg.ocr.observation_adapter import (
    MeasureOcrInput,
    assemble_observations_to_score,
    parse_observation_duration,
)
from video_to_tg.tg_io import read_tg, validate_score_for_tuxguitar, write_tg


def test_parse_observation_duration_variants() -> None:
    d_q = parse_observation_duration("q")
    assert d_q.value == 4 and not d_q.dotted and d_q.tuplet_enters == 1

    d_edot = parse_observation_duration("e.")
    assert d_edot.value == 8 and d_edot.dotted

    d_trip = parse_observation_duration("s[3:2]")
    assert d_trip.value == 16 and d_trip.tuplet_enters == 3 and d_trip.tuplet_times == 2

    d_w = parse_observation_duration("w")
    assert d_w.value == 1


def test_assemble_observations_full_mapping_and_zero_tg_errors(tmp_path: Path) -> None:
    """Verify time sig inheritance, exact durations, techniques, chords, and cross-bar tie/PM."""
    obs_bar1 = {
        "state": {
            "time": {"status": "observed", "value": "4/4"},
            "key": {"status": "observed", "value": 1},
            "clef": {"status": "observed", "value": "tab"},
        },
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "s",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": "x"},
                            {"string": 2, "fret": "x"},
                        ],
                        "effects": ["chord:F%23m7", "pick_down"],
                    },
                    {
                        "start": 240,
                        "duration": "s",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 11, "effects": ["hammer"]},
                            {"string": 2, "fret": 11},
                        ],
                    },
                    {
                        "start": 480,
                        "duration": "e",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 14, "effects": ["bend:bend:2", "vib"]},
                        ],
                    },
                    {
                        "start": 960,
                        "duration": "q",
                        "status": "rest",
                        "notes": [],
                    },
                    {
                        "start": 1920,
                        "duration": "h",
                        "status": "normal",
                        "notes": [
                            {"string": 3, "fret": 9, "effects": ["harm:natural"]},
                        ],
                    },
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": [0, 4, 0], "end": "right"},
            {"kind": "pm", "start": [0, 0], "end": [0, 1]},
        ],
    }

    # Bar 2 inherits 4/4, resolves incoming cross-bar tie with hidden null fret on string 3 -> fret 9!
    obs_bar2 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "h",
                        "status": "normal",
                        "notes": [
                            {"string": 3, "fret": None},
                        ],
                    },
                    {
                        "start": 1920,
                        "duration": "h",
                        "status": "normal",
                        "notes": [
                            {"string": 3, "fret": 12, "effects": ["sl"]},
                        ],
                    },
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": "left", "end": [0, 0, 0]},
        ],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(observation=obs_bar1, source_start_sec=0.5, source_end_sec=2.0),
            MeasureOcrInput(observation=obs_bar2, source_start_sec=2.0, source_end_sec=3.5),
        ],
        metadata=SongMetadata(title="GuitarOCR Adapter Test"),
        tuning_midi=parse_tuning("standard"),
        bpm=165.0,
        include_chords=True,
    )

    assert validate_score_for_tuxguitar(score) == []
    assert len(score.measure_headers) == 2
    assert score.measure_headers[0].tempo.bpm == 165.0

    m1 = score.tracks[0].measures[0]
    assert m1.key_signature == 1
    assert m1.beats[0].duration.value == 16
    assert m1.beats[0].chord is not None and m1.beats[0].chord.name == "F#m7"
    assert m1.beats[0].pick_stroke == "down"
    assert m1.beats[0].notes[0].effects.dead_note is True
    assert m1.beats[0].notes[0].effects.palm_mute is True
    assert m1.beats[1].notes[0].effects.hammer is True
    assert m1.beats[1].notes[0].effects.palm_mute is True
    assert m1.beats[2].notes[0].effects.bend is not None
    assert m1.beats[2].notes[0].effects.vibrato is True
    assert m1.beats[3].is_rest is True and m1.beats[3].duration.value == 4
    assert m1.beats[4].notes[0].effects.harmonic is not None

    # Bar 2 beat 0 must inherit fret=9 and tied=True across the barline!
    m2 = score.tracks[0].measures[1]
    assert m2.beats[0].notes[0].string == 3
    assert m2.beats[0].notes[0].fret == 9
    assert m2.beats[0].notes[0].tied is True
    assert m2.beats[1].notes[0].effects.slide is True

    # Write to .tg and verify round-trip + 0 TuxGuitar measure errors
    tg_path = write_tg(score, tmp_path / "adapter.tg")
    parsed = read_tg(tg_path)
    assert validate_score_for_tuxguitar(parsed) == []
    assert parsed.tracks[0].measures[1].beats[0].notes[0].tied is True

    # Verify debug/review.html generation
    html_path = generate_review_html(
        score=score,
        debug_dir=tmp_path / "debug",
        measure_image_relpaths=["measures/bar_0001.png", "measures/bar_0002.png"],
        mode="page",
        theme="light",
        using_gpu=True,
    )
    assert html_path.exists()
    content = html_path.read_text(encoding="utf-8")
    assert "F#m7" in content and "Bar 1" in content and "Bar 2" in content


def test_null_fret_in_dead_chord_becomes_dead_not_phantom_tie_and_visual_bend_attaches() -> None:
    """Ensure null fret inside X-X-X chord becomes dead note (never phantom tie) and visual bend applies."""
    from video_to_tg.ocr.bend_detector import DetectedVisualBend

    obs = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": 4, "fret": 11, "effects": ["hammer"]}],
                    },
                    {
                        "start": 960,
                        "duration": "q",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": "x"},
                            {"string": 2, "fret": "x"},
                            {"string": 3, "fret": "x"},
                            {"string": 4, "fret": None},
                        ],
                    },
                    {"start": 1920, "duration": "h", "status": "rest", "notes": []},
                ],
            }
        ],
        "relations": [],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs,
                visual_bend=DetectedVisualBend(quarter_tones=2, tip_x_ratio=0.8, start_x_ratio=0.2),
                printed_bar_number=2,
            )
        ],
        metadata=SongMetadata(title="Bend & Dead Chord Test"),
        tuning_midi=parse_tuning("standard"),
        bpm=165.0,
    )

    assert validate_score_for_tuxguitar(score) == []
    b0, b1 = score.tracks[0].measures[0].beats[0], score.tracks[0].measures[0].beats[1]
    # Beat 0 received 1/2 bend (value=2) and cleared spurious single-note hammer
    assert b0.notes[0].effects.bend is not None
    assert max(p.value for p in b0.notes[0].effects.bend) == 2
    assert b0.notes[0].effects.hammer is False
    # Beat 1 string 4 became dead note 'X', NOT a phantom tied S4:11(t)!
    s4 = next(n for n in b1.notes if n.string == 4)
    assert s4.effects.dead_note is True
    assert s4.tied is False


def test_spurious_chords_disabled_by_default_and_null_chord_rejected() -> None:
    """Chords are omitted unless include_chords=True, and invalid names like 'null' are always rejected."""
    obs = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "h",
                        "status": "normal",
                        "notes": [{"string": 2, "fret": 11}],
                        "effects": ["chord:B"],
                    },
                    {
                        "start": 1920,
                        "duration": "h",
                        "status": "normal",
                        "notes": [{"string": 2, "fret": 11}],
                        "effects": ["chord:null"],
                    },
                ],
            }
        ],
        "relations": [],
    }
    score_default = assemble_observations_to_score(
        items=[MeasureOcrInput(observation=obs)],
        metadata=SongMetadata(title="No Chords Default"),
        tuning_midi=parse_tuning("standard"),
    )
    assert all(b.chord is None for b in score_default.tracks[0].measures[0].beats)

    score_with = assemble_observations_to_score(
        items=[MeasureOcrInput(observation=obs)],
        metadata=SongMetadata(title="Valid Chords Only"),
        tuning_midi=parse_tuning("standard"),
        include_chords=True,
    )
    beats = score_with.tracks[0].measures[0].beats
    assert beats[0].chord is not None and beats[0].chord.name == "B"
    assert beats[1].chord is None


def test_visual_x_correction_and_tremolo_picking_and_effects_x() -> None:
    """Verify oval-(X) 0->X fix, effects:['x'] dead note, and // tremolo picking + occluded string fix."""
    from video_to_tg.ocr.symbol_helpers import DetectedVisualTremolo, StringGlyphSummary

    # Bar 1: S5:0 misread from oval X + S6:16 tied whole note
    obs_bar1 = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "w",
                        "status": "normal",
                        "notes": [
                            {"string": 5, "fret": 0},
                            {"string": 6, "fret": 16, "effects": ["sib"]},
                        ],
                    }
                ],
            }
        ],
        "relations": [],
    }
    # Bar 2: Bar 144 pattern — // tremolo on S5 causes phantom S5:16 + tied continuation on S5 instead of S4
    obs_bar2 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q", "status": "rest", "notes": []},
                    {"start": 960, "duration": "e", "status": "rest", "notes": []},
                    {
                        "start": 1440,
                        "duration": "e",
                        "status": "normal",
                        "notes": [
                            {"string": 2, "fret": 16},
                            {"string": 3, "fret": 16},
                            {"string": 4, "fret": 16},
                            {"string": 5, "fret": 16},
                        ],
                    },
                    {
                        "start": 1920,
                        "duration": "h",
                        "status": "normal",
                        "notes": [
                            {"string": 2, "fret": None},
                            {"string": 3, "fret": None},
                            {"string": 5, "fret": None},
                        ],
                    },
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": [0, 2, 0], "end": [0, 3, 0]},
            {"kind": "tie", "start": [0, 2, 1], "end": [0, 3, 1]},
            {"kind": "tie", "start": [0, 2, 2], "end": [0, 3, 2]},
        ],
    }
    # Bar 3: effects:['x'] without fret should become dead_note, not rest
    obs_bar3 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "h.", "status": "rest", "notes": []},
                    {"start": 2880, "duration": "e", "status": "rest", "notes": []},
                    {"start": 3360, "duration": "s", "status": "normal", "notes": [{"string": 2, "effects": ["x"]}]},
                    {"start": 3600, "duration": "s", "status": "normal", "notes": [{"string": 2, "effects": ["x"]}]},
                ],
            }
        ],
        "relations": [],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_bar1,
                visual_glyphs=StringGlyphSummary(x_ratios_by_string={5: [0.41]}, zero_ratios_by_string={}),
            ),
            MeasureOcrInput(
                observation=obs_bar2,
                visual_tremolos=[
                    DetectedVisualTremolo(
                        stem_x_ratio=0.50,
                        slashes=2,
                        tremolo_duration=16,
                        occupied_string=5,
                    )
                ],
            ),
            MeasureOcrInput(observation=obs_bar3),
        ],
        metadata=SongMetadata(title="Symbol Helpers Test"),
        tuning_midi=parse_tuning("standard"),
    )

    assert validate_score_for_tuxguitar(score) == []

    # Bar 1: S5 flipped to dead_note 'X', S6 remains 16 with slide
    m1_notes = score.tracks[0].measures[0].beats[0].notes
    assert m1_notes[0].string == 5 and m1_notes[0].effects.dead_note is True
    assert m1_notes[1].string == 6 and m1_notes[1].fret == 16 and m1_notes[1].effects.slide is True

    # Bar 2: phantom S5 removed -> [S2:16, S3:16, S4:16] with tremolo_picking=16, tied beat remapped to [2, 3, 4]
    m2_b2 = score.tracks[0].measures[1].beats[2]
    m2_b3 = score.tracks[0].measures[1].beats[3]
    assert [n.string for n in m2_b2.notes] == [2, 3, 4]
    assert all(n.effects.tremolo_picking == 16 for n in m2_b2.notes)
    assert sorted(n.string for n in m2_b3.notes) == [2, 3, 4]
    assert all(n.tied and n.fret == 16 for n in m2_b3.notes)

    # Bar 3: last two 16ths are dead notes on S2, not rests
    m3_beats = score.tracks[0].measures[2].beats
    assert not m3_beats[2].is_rest and m3_beats[2].notes[0].effects.dead_note is True
    assert not m3_beats[3].is_rest and m3_beats[3].notes[0].effects.dead_note is True


def test_layout_interior_gap_filler_recovers_missing_measure() -> None:
    """Verify _fill_interior_measure_gaps synthesizes a dropped bar between two detected boxes."""
    import numpy as np
    from video_to_tg.ocr.layout_onnx import LayoutMeasureBox, _fill_interior_measure_gaps

    rgb = np.full((260, 1920, 3), 255, dtype=np.uint8)
    boxes = [
        LayoutMeasureBox(x0=940, y0=40, x1=1168, y1=220, score=0.95, mode="tab"),
        LayoutMeasureBox(x0=1168, y0=40, x1=1394, y1=220, score=0.95, mode="tab"),
        # Missing bar at (1394..1622)
        LayoutMeasureBox(x0=1622, y0=40, x1=1852, y1=220, score=0.95, mode="tab"),
    ]
    filled = _fill_interior_measure_gaps(rgb, boxes)
    assert len(filled) == 4
    assert filled[2].x0 == 1394 and filled[2].x1 == 1622


def test_cross_bar_parenthesized_5string_tie_dead_priority_and_no_phantom_b1(tmp_path: Path) -> None:
    """Bar 163->164 pattern: 5-string chord (incl. X) ties all 5 notes cleanly and rejects phantom b0->b1."""
    from video_to_tg.ocr.symbol_helpers import DetectedVisualTies, StringGlyphSummary

    chord_2 = [
        {"string": 2, "fret": 2},
        {"string": 3, "fret": 2},
        {"string": 4, "fret": 2},
        {"string": 5, "fret": "x"},
        {"string": 6, "fret": 2},
    ]
    obs_bar1 = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "h.", "status": "rest", "notes": []},
                    {"start": 2880, "duration": "e", "status": "rest", "notes": []},
                    {"start": 3360, "duration": "e", "status": "normal", "notes": chord_2},
                ],
            }
        ],
        "relations": [
            # score_ocr only emits 4 of 5 ties (drops S6)
            {"kind": "tie", "start": [0, 2, 0], "end": "right"},
            {"kind": "tie", "start": [0, 2, 1], "end": "right"},
            {"kind": "tie", "start": [0, 2, 2], "end": "right"},
            {"kind": "tie", "start": [0, 2, 3], "end": "right"},
        ],
    }
    obs_bar2 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": i * 480, "duration": "e", "status": "normal", "notes": chord_2}
                    for i in range(8)
                ],
            }
        ],
        "relations": [
            # score_ocr drops S6 on incoming tie AND hallucinates phantom b0->b1 ties!
            {"kind": "tie", "start": "left", "end": [0, 0, 0]},
            {"kind": "tie", "start": "left", "end": [0, 0, 1]},
            {"kind": "tie", "start": "left", "end": [0, 0, 2]},
            {"kind": "tie", "start": "left", "end": [0, 0, 3]},
            {"kind": "tie", "start": [0, 0, 0], "end": [0, 1, 0]},
            {"kind": "tie", "start": [0, 0, 1], "end": [0, 1, 1]},
            {"kind": "tie", "start": [0, 0, 2], "end": [0, 1, 2]},
            {"kind": "tie", "start": [0, 0, 3], "end": [0, 1, 3]},
        ],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_bar1,
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset(),
                    right_tie_strings=frozenset({2, 3, 4, 5, 6}),
                    interior_arc_x_ratios=(),
                ),
            ),
            MeasureOcrInput(
                observation=obs_bar2,
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={5: [0.13, 0.24, 0.35]},
                    zero_ratios_by_string={},
                ),
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset({2, 3, 4, 5, 6}),
                    right_tie_strings=frozenset(),
                    interior_arc_x_ratios=(),
                ),
            ),
        ],
        metadata=SongMetadata(title="Cross-Bar 5-String Tie Test"),
        tuning_midi=parse_tuning("standard"),
    )

    assert validate_score_for_tuxguitar(score) == []

    # Bar 2 beat 0: ALL 5 strings tied (including S5 prioritized as clean tie over deadNote!)
    b0 = score.tracks[0].measures[1].beats[0]
    assert [n.string for n in b0.notes] == [2, 3, 4, 5, 6]
    assert all(n.tied for n in b0.notes)
    assert all(not n.effects.dead_note and not n.effects.ghost_note for n in b0.notes)
    s5_b0 = next(n for n in b0.notes if n.string == 5)
    assert s5_b0.fret == 0 and s5_b0.tied is True

    # Bar 2 beat 1: ZERO phantom ties, S5 remains dead_note X
    b1 = score.tracks[0].measures[1].beats[1]
    assert all(not n.tied for n in b1.notes)
    assert next(n for n in b1.notes if n.string == 5).effects.dead_note is True

    # Round-trip through TuxGuitar 2.0 .tg binary with 0 measure errors
    parsed = read_tg(write_tg(score, tmp_path / "tie5.tg"))
    assert validate_score_for_tuxguitar(parsed) == []
    assert all(n.tied for n in parsed.tracks[0].measures[1].beats[0].notes)


def test_in_measure_6string_hidden_tie_expansion_and_phantom_b5_rejection() -> None:
    """Bar 37/168 pattern: 6-string b3->b4 expands from 4 ties to all 6 strings; phantom b4->b5 rejected."""
    from video_to_tg.ocr.symbol_helpers import DetectedVisualTies

    chord_6 = [
        {"string": 1, "fret": 4},
        {"string": 2, "fret": 4},
        {"string": 3, "fret": 5},
        {"string": 4, "fret": 6},
        {"string": 5, "fret": 6},
        {"string": 6, "fret": 4},
    ]
    null_4 = [{"string": s, "fret": None} for s in (1, 2, 3, 4)]
    obs = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "e", "status": "normal", "notes": chord_6},
                    {"start": 480, "duration": "e", "status": "normal", "notes": chord_6},
                    {"start": 960, "duration": "e", "status": "rest", "notes": []},
                    {"start": 1440, "duration": "e", "status": "normal", "notes": chord_6},
                    {"start": 1920, "duration": "e", "status": "normal", "notes": null_4},
                    {"start": 2400, "duration": "e", "status": "normal", "notes": chord_6},
                    {"start": 2880, "duration": "e", "status": "normal", "notes": chord_6},
                    {"start": 3360, "duration": "e", "status": "normal", "notes": chord_6},
                ],
            }
        ],
        "relations": [
            # Real b3->b4 ties (only 4 emitted by score_ocr)
            {"kind": "tie", "start": [0, 3, 0], "end": [0, 4, 0]},
            {"kind": "tie", "start": [0, 3, 1], "end": [0, 4, 1]},
            {"kind": "tie", "start": [0, 3, 2], "end": [0, 4, 2]},
            {"kind": "tie", "start": [0, 3, 3], "end": [0, 4, 3]},
            # Hallucinated b4->b5 ties!
            {"kind": "tie", "start": [0, 4, 0], "end": [0, 5, 0]},
            {"kind": "tie", "start": [0, 4, 1], "end": [0, 5, 1]},
            {"kind": "tie", "start": [0, 4, 2], "end": [0, 5, 2]},
            {"kind": "tie", "start": [0, 4, 3], "end": [0, 5, 3]},
        ],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs,
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset(),
                    right_tie_strings=frozenset(),
                    interior_arc_x_ratios=(0.50, 0.52),
                ),
            )
        ],
        metadata=SongMetadata(title="In-Measure 6-String Tie Test"),
        tuning_midi=parse_tuning("standard"),
    )

    assert validate_score_for_tuxguitar(score) == []
    beats = score.tracks[0].measures[0].beats
    # b4 must have ALL 6 strings tied
    assert [(n.string, n.fret, n.tied) for n in beats[4].notes] == [
        (1, 4, True),
        (2, 4, True),
        (3, 5, True),
        (4, 6, True),
        (5, 6, True),
        (6, 4, True),
    ]
    # b5 must have ZERO phantom ties
    assert all(not n.tied for n in beats[5].notes)


def test_detect_visual_ties_in_crop_synthetic() -> None:
    """Verify detect_visual_ties_in_crop finds cross-barline arcs accurately with 0 false positives."""
    import cv2
    import numpy as np
    from video_to_tg.ocr.symbol_helpers import detect_visual_ties_in_crop

    h, w = 260, 500
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    ys = [70, 97, 124, 151, 178, 205]
    for y in ys:
        cv2.line(img, (0, y), (w - 1, y), (140, 140, 140), 1)
    lx, rx = 16, 484
    cv2.line(img, (lx, ys[0]), (lx, ys[-1]), (20, 20, 20), 2)
    cv2.line(img, (rx, ys[0]), (rx, ys[-1]), (20, 20, 20), 2)

    # Without any arcs -> empty sets
    empty_res = detect_visual_ties_in_crop(img)
    assert empty_res.left_tie_strings == frozenset()
    assert empty_res.right_tie_strings == frozenset()

    # Draw incoming arcs on left barline for S2 (above), S3 (above), S5 (below), S6 (below)
    cv2.ellipse(img, (lx, ys[1] + 2), (34, 15), 0, 190, 350, (20, 20, 20), 2)
    cv2.ellipse(img, (lx, ys[2] + 2), (34, 15), 0, 190, 350, (20, 20, 20), 2)
    cv2.ellipse(img, (lx, ys[4] - 2), (34, 15), 0, 10, 170, (20, 20, 20), 2)
    cv2.ellipse(img, (lx, ys[5] - 2), (34, 15), 0, 10, 170, (20, 20, 20), 2)

    res = detect_visual_ties_in_crop(img)
    assert res.left_tie_strings == frozenset({2, 3, 5, 6})
    assert res.right_tie_strings == frozenset()


def test_beat_aligned_x_fixes_cutting_chords_bar153_bar186_and_rejects_spurious_stroke() -> None:
    """Verify beat-aligned X override (Bar 27), missing S5:X + tie cascade (Bar 186), Bar 153 rescue, and stroke check."""
    from video_to_tg.ocr.symbol_helpers import StringGlyphSummary

    # 1. Bar 27 cutting pattern: b1 has S4:11 misread instead of X
    obs_bar27 = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "s",
                        "status": "normal",
                        "notes": [{"string": s, "fret": "x"} for s in (1, 2, 3, 4)],
                    },
                    {
                        "start": 240,
                        "duration": "s",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": "x"},
                            {"string": 2, "fret": "x"},
                            {"string": 3, "fret": "x"},
                            {"string": 4, "fret": 11},
                        ],
                    },
                    {
                        "start": 480,
                        "duration": "h.",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 11},
                            {"string": 2, "fret": 11},
                            {"string": 3, "fret": 9},
                            {"string": 4, "fret": 11},
                        ],
                    },
                ],
            }
        ],
        "relations": [],
    }
    # 2. Bar 147 pattern: hallucinated stroke_down when visual_stroke_arrows == ()
    obs_bar147 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "h",
                        "status": "normal",
                        "notes": [{"string": 2, "fret": 17}, {"string": 3, "fret": 17}, {"string": 4, "fret": 17}],
                        "effects": ["stroke_down"],
                    },
                    {
                        "start": 1920,
                        "duration": "h",
                        "status": "normal",
                        "notes": [{"string": 2, "fret": 17}, {"string": 3, "fret": 17}, {"string": 4, "fret": 17}],
                        "effects": ["stroke_down"],
                    },
                ],
            }
        ],
        "relations": [],
    }
    # 3. Bar 153 pattern: b0 S4:5 displaced from S5 + b1 duplicate S4 note + missing S5:X + b3 R/4 actually [S4:X, S5:X]
    obs_bar153 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q", "status": "normal", "notes": [{"string": 4, "fret": 5}]},
                    {
                        "start": 960,
                        "duration": "q",
                        "status": "normal",
                        "notes": [
                            {"string": 4, "fret": 6, "effects": ["sl"]},
                            {"string": 4, "fret": 5},
                        ],
                    },
                    {"start": 1920, "duration": "q", "status": "normal", "notes": [{"string": 5, "fret": 6}]},
                    {"start": 2880, "duration": "q", "status": "rest", "notes": []},
                ],
            }
        ],
        "relations": [],
    }
    # 4. Bar 186 pattern: b1 has S5:None (null_fret_notes) -> fixed to S5:X and NOT deleted -> propagates to b2!
    obs_bar186 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q", "status": "rest", "notes": []},
                    {
                        "start": 960,
                        "duration": "q",
                        "status": "normal",
                        "notes": [
                            {"string": 2, "fret": 2},
                            {"string": 3, "fret": 3},
                            {"string": 4, "fret": 2},
                            {"string": 5, "fret": None},
                            {"string": 6, "fret": 3},
                        ],
                    },
                    {
                        "start": 1920,
                        "duration": "h",
                        "status": "normal",
                        "notes": [
                            {"string": 2, "fret": None},
                            {"string": 3, "fret": None},
                            {"string": 4, "fret": None},
                            {"string": 5, "fret": None},
                            {"string": 6, "fret": None},
                        ],
                    },
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": [0, 1, 0], "end": [0, 2, 0]},
            {"kind": "tie", "start": [0, 1, 1], "end": [0, 2, 1]},
            {"kind": "tie", "start": [0, 1, 2], "end": [0, 2, 2]},
            {"kind": "tie", "start": [0, 1, 4], "end": [0, 2, 4]},
        ],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_bar27,
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={1: [0.10, 0.20], 2: [0.10, 0.20], 3: [0.10, 0.20], 4: [0.10, 0.20]},
                    zero_ratios_by_string={},
                    stem_x_ratios=(0.10, 0.20, 0.50),
                ),
            ),
            MeasureOcrInput(
                observation=obs_bar147,
                visual_stroke_arrows=(),
            ),
            MeasureOcrInput(
                observation=obs_bar153,
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={4: [0.10, 0.60, 0.85], 5: [0.35, 0.85]},
                    zero_ratios_by_string={},
                    stem_x_ratios=(0.10, 0.35, 0.60, 0.85),
                    non_x_strings_by_stem=(frozenset({5}), frozenset({4}), frozenset({5}), frozenset()),
                ),
            ),
            MeasureOcrInput(
                observation=obs_bar186,
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={5: [0.40]},
                    zero_ratios_by_string={5: [0.12]},
                    stem_x_ratios=(0.40, 0.65),
                ),
            ),
        ],
        metadata=SongMetadata(title="Beat-Aligned X and Stroke Test"),
        tuning_midi=parse_tuning("standard"),
    )

    assert validate_score_for_tuxguitar(score) == []

    # Bar 27: b1 S4 flipped 11 -> X
    b27_1 = score.tracks[0].measures[0].beats[1]
    assert all(n.effects.dead_note for n in b27_1.notes)

    # Bar 147: hallucinated stroke_down stripped
    assert all(b.stroke is None for b in score.tracks[0].measures[1].beats)

    # Bar 153: b0 rescued S5:5 + S4:X, b1 gained S5:X, b2 gained S4:X, b3 rest converted to [S4:X, S5:X]
    m153 = score.tracks[0].measures[2].beats
    assert [(n.string, n.fret, n.effects.dead_note) for n in m153[0].notes] == [(4, 0, True), (5, 5, False)]
    assert [(n.string, n.fret, n.effects.dead_note) for n in m153[1].notes] == [(4, 6, False), (5, 0, True)]
    assert [(n.string, n.fret, n.effects.dead_note) for n in m153[2].notes] == [(4, 0, True), (5, 6, False)]
    assert not m153[3].is_rest
    assert [(n.string, n.effects.dead_note) for n in m153[3].notes] == [(4, True), (5, True)]

    # Bar 186: b1 gained S5:X, and b2 inherited S5:0(TIE) across all 5 strings!
    m186 = score.tracks[0].measures[3].beats
    assert [(n.string, n.fret, n.effects.dead_note) for n in m186[1].notes] == [
        (2, 2, False),
        (3, 3, False),
        (4, 2, False),
        (5, 0, True),
        (6, 3, False),
    ]
    assert [(n.string, n.fret, n.tied, n.effects.dead_note) for n in m186[2].notes] == [
        (2, 2, True, False),
        (3, 3, True, False),
        (4, 2, True, False),
        (5, 0, True, False),
        (6, 3, True, False),
    ]


def test_visual_timeline_reconciler_ink_chord_completion_backfill_and_max_fret() -> None:
    """Verify Bar 143 excess drop, Bar 146 missing insert, Bar 83 ink restore, Bar 167/168 backfill, max_fret."""
    from video_to_tg.ocr.symbol_helpers import DetectedVisualTies, StringGlyphSummary

    # 1. Bar 83 pattern: b1 missing S6:4 while neighbor b2 has S1..S6 and visual ink confirms S6
    chord_6 = [
        {"string": 1, "fret": 4},
        {"string": 2, "fret": 4},
        {"string": 3, "fret": 5},
        {"string": 4, "fret": 6},
        {"string": 5, "fret": 6},
        {"string": 6, "fret": 4},
    ]
    obs_bar83 = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q", "status": "normal", "notes": chord_6},
                    {
                        "start": 960,
                        "duration": "q",
                        "status": "normal",
                        "notes": [*chord_6[:-1], {"string": 6, "fret": None}],
                    },
                    {"start": 1920, "duration": "h", "status": "normal", "notes": chord_6},
                ],
            }
        ],
        "relations": [],
    }
    # 2. Bar 143 pattern: 5 repeated (R/8, 16th) pairs -> overflow 19/16 & stems=4 -> trims 1 pair to exact 4/4!
    n15 = [{"string": 3, "fret": 15}, {"string": 4, "fret": 15}]
    obs_bar143 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q", "status": "rest", "notes": []},
                    {"start": 960, "duration": "e", "status": "rest", "notes": []},
                    {"start": 1440, "duration": "s", "status": "normal", "notes": n15},
                    {"start": 1680, "duration": "e", "status": "rest", "notes": []},
                    {"start": 2160, "duration": "s", "status": "normal", "notes": n15},
                    {"start": 2400, "duration": "e", "status": "rest", "notes": []},
                    {"start": 2880, "duration": "s", "status": "normal", "notes": n15},
                    {"start": 3120, "duration": "e", "status": "rest", "notes": []},
                    {"start": 3600, "duration": "s", "status": "normal", "notes": n15},
                    {"start": 3840, "duration": "e", "status": "rest", "notes": []},
                    {"start": 4320, "duration": "s", "status": "normal", "notes": n15},
                ],
            }
        ],
        "relations": [],
    }
    # 3. Bar 146 pattern: missing 16th chord at index 1 -> visual timeline SSRSRS inserts it cleanly!
    n16 = [{"string": 2, "fret": 16}, {"string": 3, "fret": 16}, {"string": 4, "fret": 16}]
    obs_bar146 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "h", "status": "normal", "notes": n16},
                    {"start": 1920, "duration": "e", "status": "rest", "notes": []},
                    {"start": 2400, "duration": "s", "status": "normal", "notes": n16},
                    {"start": 2640, "duration": "e", "status": "rest", "notes": []},
                    {"start": 3120, "duration": "e", "status": "normal", "notes": n16},
                ],
            }
        ],
        "relations": [],
    }
    # 4. Bar 156 pattern: out-of-range S1:29 dropped with warning -> bar becomes pure rest
    obs_bar156 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "h.", "status": "rest", "notes": []},
                    {"start": 2880, "duration": "e", "status": "normal", "notes": [{"string": 1, "fret": 29}]},
                    {"start": 3360, "duration": "e", "status": "rest", "notes": []},
                ],
            }
        ],
        "relations": [],
    }
    # 5. Bar 167 -> 168 backfill even when score_ocr ALREADY set tied=True on S5:6!
    obs_bar167 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "w", "status": "normal", "notes": [c for c in chord_6 if c["string"] != 5]}
                ],
            }
        ],
        "relations": [],
    }
    obs_bar168 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [{"start": 0, "duration": "w", "status": "normal", "notes": chord_6}],
            }
        ],
        "relations": [
            {"kind": "tie", "start": "left", "end": [0, 0, i]} for i in range(6)
        ],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_bar83,
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={},
                    zero_ratios_by_string={},
                    stem_x_ratios=(0.20, 0.50, 0.80),
                    non_x_strings_by_stem=(
                        frozenset({1, 2, 3, 4, 5, 6}),
                        frozenset({1, 2, 3, 4, 5, 6}),
                        frozenset({1, 2, 3, 4, 5, 6}),
                    ),
                ),
            ),
            MeasureOcrInput(
                observation=obs_bar143,
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={},
                    zero_ratios_by_string={},
                    stem_x_ratios=(0.36, 0.53, 0.71, 0.88),
                    rest_x_ratios=(0.10, 0.25, 0.43, 0.60, 0.78),
                ),
            ),
            MeasureOcrInput(
                observation=obs_bar146,
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={},
                    zero_ratios_by_string={},
                    stem_x_ratios=(0.16, 0.41, 0.62, 0.82),
                    rest_x_ratios=(0.49, 0.70),
                ),
            ),
            MeasureOcrInput(observation=obs_bar156),
            MeasureOcrInput(
                observation=obs_bar167,
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset(),
                    right_tie_strings=frozenset({1, 2, 3, 4, 5, 6}),
                    interior_arc_x_ratios=(),
                ),
            ),
            MeasureOcrInput(
                observation=obs_bar168,
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset({1, 2, 3, 4, 5, 6}),
                    right_tie_strings=frozenset(),
                    interior_arc_x_ratios=(),
                ),
            ),
        ],
        metadata=SongMetadata(title="General Reconciler Test"),
        tuning_midi=parse_tuning("standard"),
        max_fret=24,
    )

    assert validate_score_for_tuxguitar(score) == []

    # Bar 83: b1 recovered missing S6:4 via ink verification
    assert [n.string for n in score.tracks[0].measures[0].beats[1].notes] == [1, 2, 3, 4, 5, 6]

    # Bar 143: exact 9 beats (R/4, R/8, 16th x4) and auto-corrected warning flagged
    m143 = score.tracks[0].measures[1]
    assert [(b.is_rest, b.duration.value) for b in m143.beats] == [
        (True, 4),
        (True, 8),
        (False, 16),
        (True, 8),
        (False, 16),
        (True, 8),
        (False, 16),
        (True, 8),
        (False, 16),
    ]
    assert any("Auto-corrected excess OCR beat" in w for w in m143.warnings)

    # Bar 146: exact 6 beats [h, 16th, R/8, 16th, R/8, 8th] and auto-corrected warning flagged
    m146 = score.tracks[0].measures[2]
    assert [(b.is_rest, b.duration.value) for b in m146.beats] == [
        (False, 2),
        (False, 16),
        (True, 8),
        (False, 16),
        (True, 8),
        (False, 8),
    ]
    assert any("Auto-corrected missing OCR beat" in w for w in m146.warnings)

    # Bar 156: S1:29 dropped -> all beats rests + warning recorded
    m156 = score.tracks[0].measures[3]
    assert all(b.is_rest for b in m156.beats)
    assert any("out-of-range fret 29" in w for w in m156.warnings)

    # Bar 167 -> 168: S5:6 back-filled into Bar 167 and tied cleanly in Bar 168 (6/6)
    m167 = score.tracks[0].measures[4]
    m168 = score.tracks[0].measures[5]
    assert [n.string for n in m167.beats[0].notes] == [1, 2, 3, 4, 5, 6]
    assert all(n.tied for n in m168.beats[0].notes) and len(m168.beats[0].notes) == 6


def test_oblique_bend_s1_half_note_tie_and_bar184_hidden_to_printed_phantom_block() -> None:
    """Verify Bar 6/7 S1 half-note tie recovery (with bent S2 stopped at b2) and Bar 184 b4+b5 fix."""
    from video_to_tg.ocr.bend_detector import DetectedVisualBend
    from video_to_tg.ocr.symbol_helpers import DetectedVisualTies, StringGlyphSummary

    # 1. Bar 6 pattern: VLM omits b2->b3 tie and misreads b3 S1 tie arc as 'hammer'
    obs_bar6 = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q", "status": "normal", "notes": [{"string": 2, "fret": 11}]},
                    {"start": 960, "duration": "e", "status": "normal", "notes": [{"string": 2, "fret": None}]},
                    {
                        "start": 1440,
                        "duration": "e",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 12}, {"string": 2, "fret": None}],
                    },
                    {
                        "start": 1920,
                        "duration": "h",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": None, "effects": ["hammer"]},
                            {"string": 2, "fret": None},
                        ],
                    },
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": [0, 0, 0], "end": [0, 1, 0]},
            {"kind": "tie", "start": [0, 1, 0], "end": [0, 2, 0]},
        ],
    }
    # 2. Bar 7 pattern: VLM mis-indexes [0,2,0]->[0,3,1] (S1->S2); must retarget to S1 with zero S2:0!
    obs_bar7 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q", "status": "normal", "notes": [{"string": 2, "fret": 10}]},
                    {"start": 960, "duration": "e", "status": "normal", "notes": [{"string": 2, "fret": None}]},
                    {
                        "start": 1440,
                        "duration": "e",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 11}, {"string": 2, "fret": None}],
                    },
                    {
                        "start": 1920,
                        "duration": "h",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": None, "effects": ["hammer"]},
                            {"string": 2, "fret": None},
                        ],
                    },
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": [0, 0, 0], "end": [0, 1, 0]},
            {"kind": "tie", "start": [0, 1, 0], "end": [0, 2, 0]},
            {"kind": "tie", "start": [0, 2, 0], "end": [0, 3, 1]},
        ],
    }
    # 3. Bar 184 pattern: VLM omits b3->b4 ties AND emits phantom b4->b5 tie on S5:None!
    obs_bar184 = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q", "status": "rest", "notes": []},
                    {"start": 960, "duration": "e", "status": "rest", "notes": []},
                    {
                        "start": 1440,
                        "duration": "e",
                        "status": "normal",
                        "notes": [
                            {"string": 2, "fret": 2},
                            {"string": 3, "fret": 3},
                            {"string": 4, "fret": 2},
                            {"string": 5, "fret": None},
                            {"string": 6, "fret": 3},
                        ],
                    },
                    {
                        "start": 1920,
                        "duration": "e",
                        "status": "normal",
                        "notes": [{"string": s, "fret": None} for s in (2, 3, 4, 5, 6)],
                    },
                    {
                        "start": 2400,
                        "duration": "e",
                        "status": "normal",
                        "notes": [
                            {"string": 2, "fret": 2},
                            {"string": 3, "fret": 3},
                            {"string": 4, "fret": 2},
                            {"string": 5, "fret": None},
                            {"string": 6, "fret": 3},
                        ],
                    },
                    {"start": 2880, "duration": "q", "status": "rest", "notes": []},
                ],
            }
        ],
        "relations": [
            # Phantom b3(hidden)->b4(printed) ties including S5:None!
            {"kind": "tie", "start": [0, 3, 0], "end": [0, 4, 0]},
            {"kind": "tie", "start": [0, 3, 1], "end": [0, 4, 1]},
            {"kind": "tie", "start": [0, 3, 2], "end": [0, 4, 2]},
            {"kind": "tie", "start": [0, 3, 3], "end": [0, 4, 3]},
        ],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_bar6,
                visual_bend=DetectedVisualBend(quarter_tones=2, tip_x_ratio=0.88, start_x_ratio=0.79),
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={},
                    zero_ratios_by_string={},
                    stem_x_ratios=(0.18, 0.38, 0.52, 0.65),
                ),
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset(),
                    right_tie_strings=frozenset(),
                    interior_arc_x_ratios=(0.23, 0.60),
                ),
            ),
            MeasureOcrInput(
                observation=obs_bar7,
                visual_bend=DetectedVisualBend(quarter_tones=2, tip_x_ratio=0.88, start_x_ratio=0.18),
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={},
                    zero_ratios_by_string={},
                    stem_x_ratios=(0.18, 0.38, 0.52, 0.65),
                ),
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset(),
                    right_tie_strings=frozenset(),
                    interior_arc_x_ratios=(0.61,),
                ),
            ),
            MeasureOcrInput(
                observation=obs_bar184,
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={5: [0.44, 0.65]},
                    zero_ratios_by_string={},
                    stem_x_ratios=(0.44, 0.54, 0.65),
                ),
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset(),
                    right_tie_strings=frozenset(),
                    interior_arc_x_ratios=(0.52,),
                ),
            ),
        ],
        metadata=SongMetadata(title="Oblique Bend Tie & Bar 184 Test"),
        tuning_midi=parse_tuning("standard"),
    )

    assert validate_score_for_tuxguitar(score) == []

    # Bar 6: b0=[S2:11(BEND)], b1=[S2:11(TIE)], b2=[S1:12], b3=[S1:12(TIE)]/2 (no hammer, no S2:0!)
    m6 = score.tracks[0].measures[0].beats
    assert [(n.string, n.fret, n.tied) for n in m6[0].notes] == [(2, 11, False)]
    assert m6[0].notes[0].effects.bend is not None
    assert [(n.string, n.fret, n.tied) for n in m6[1].notes] == [(2, 11, True)]
    assert [(n.string, n.fret, n.tied) for n in m6[2].notes] == [(1, 12, False)]
    assert [(n.string, n.fret, n.tied, n.effects.hammer) for n in m6[3].notes] == [(1, 12, True, False)]
    assert m6[3].duration.value == 2

    # Bar 7: exact same clean structure with S1:11(TIE)/2 and ZERO S2:0!
    m7 = score.tracks[0].measures[1].beats
    assert [(n.string, n.fret, n.tied) for n in m7[2].notes] == [(1, 11, False)]
    assert [(n.string, n.fret, n.tied, n.effects.hammer) for n in m7[3].notes] == [(1, 11, True, False)]

    # Bar 184: ev[2]=b2 has S5:X, ev[3]=b3 recovered 5/5 tied, ev[4]=b4 has S5:X (no phantom tie -> 0!)
    m184 = score.tracks[0].measures[2].beats
    assert [(n.string, n.fret, n.effects.dead_note) for n in m184[2].notes] == [
        (2, 2, False),
        (3, 3, False),
        (4, 2, False),
        (5, 0, True),
        (6, 3, False),
    ]
    assert [(n.string, n.fret, n.tied) for n in m184[3].notes] == [
        (2, 2, True),
        (3, 3, True),
        (4, 2, True),
        (5, 0, True),
        (6, 3, True),
    ]
    assert [(n.string, n.fret, n.tied, n.effects.dead_note) for n in m184[4].notes] == [
        (2, 2, False, False),
        (3, 3, False, False),
        (4, 2, False, False),
        (5, 0, False, True),
        (6, 3, False, False),
    ]



def test_single_string_shift_zero_vs_x_protection_and_explicit_dead_chord() -> None:
    """Verify 1-string shift + tie propagation, beat-local 0-vs-X protection, and explicit X chord tie rejection."""
    from video_to_tg.ocr.symbol_helpers import DetectedVisualTies, StringGlyphSummary

    # 1. Single-string shift: b3 S2:11 -> S1:11 using OpenCV ink {1}, propagating to tied b4
    obs_shift = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "e", "status": "normal", "notes": [{"string": 4, "fret": 13}]},
                    {"start": 480, "duration": "e", "status": "normal", "notes": [{"string": 3, "fret": 11}]},
                    {"start": 960, "duration": "e", "status": "normal", "notes": [{"string": 2, "fret": 12}]},
                    {"start": 1440, "duration": "e", "status": "normal", "notes": [{"string": 2, "fret": 11}]},
                    {"start": 1920, "duration": "h", "status": "normal", "notes": [{"string": 2, "fret": None}]},
                ],
            }
        ],
        "relations": [{"kind": "tie", "start": [0, 3, 0], "end": [0, 4, 0]}],
    }

    # 2. Beat-local 0-vs-X: b1 has X on S5 (x=0.33), b0 has open S5:0 (x=0.19) -> S5:0 MUST remain open 0!
    obs_zero_x = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "q",
                        "status": "normal",
                        "notes": [
                            {"string": 2, "fret": 2},
                            {"string": 3, "fret": 2},
                            {"string": 4, "fret": 2},
                            {"string": 5, "fret": 0},
                        ],
                    },
                    {
                        "start": 960,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": s, "fret": "x"} for s in (2, 3, 4, 5)],
                    },
                    {"start": 1920, "duration": "h", "status": "rest", "notes": []},
                ],
            }
        ],
        "relations": [],
    }

    # 3. Explicit dead-note 'x' chord at b2 with hallucinated local ties from b1 -> MUST stay dead_note X!
    obs_dead_chord = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "q",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 4},
                            {"string": 2, "fret": 5},
                            {"string": 3, "fret": 6},
                            {"string": 4, "fret": 6},
                            {"string": 5, "fret": 4},
                        ],
                    },
                    {
                        "start": 960,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": s, "fret": None} for s in (1, 3, 4, 5)],
                    },
                    {
                        "start": 1920,
                        "duration": "h",
                        "status": "normal",
                        "notes": [{"string": s, "fret": "x"} for s in (1, 2, 3, 4, 5)],
                    },
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": [0, 0, 0], "end": [0, 1, 0]},
            {"kind": "tie", "start": [0, 0, 2], "end": [0, 1, 1]},
            {"kind": "tie", "start": [0, 0, 3], "end": [0, 1, 2]},
            {"kind": "tie", "start": [0, 1, 0], "end": [0, 2, 0]},
            {"kind": "tie", "start": [0, 1, 1], "end": [0, 2, 1]},
            {"kind": "tie", "start": [0, 1, 2], "end": [0, 2, 2]},
        ],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_shift,
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={},
                    zero_ratios_by_string={},
                    stem_x_ratios=(0.17, 0.29, 0.42, 0.55, 0.68),
                    non_x_strings_by_stem=(
                        frozenset({4}),
                        frozenset({3}),
                        frozenset({2}),
                        frozenset({1}),
                        frozenset(),
                    ),
                ),
            ),
            MeasureOcrInput(
                observation=obs_zero_x,
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={3: [0.33], 5: [0.33]},
                    zero_ratios_by_string={},
                    stem_x_ratios=(0.19, 0.33),
                ),
            ),
            MeasureOcrInput(
                observation=obs_dead_chord,
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset(),
                    right_tie_strings=frozenset(),
                    interior_arc_x_ratios=(0.25,),
                ),
            ),
        ],
        metadata=SongMetadata(title="Shift, 0-vs-X, and Dead Chord Protection"),
        tuning_midi=parse_tuning("standard"),
    )

    assert validate_score_for_tuxguitar(score) == []

    # Bar 1: b3 shifted to S1:11, b4 propagated to S1:11(T)
    m1 = score.tracks[0].measures[0].beats
    assert [(n.string, n.fret, n.tied) for n in m1[3].notes] == [(1, 11, False)]
    assert [(n.string, n.fret, n.tied) for n in m1[4].notes] == [(1, 11, True)]

    # Bar 2: b0 S5:0 stays open 0 (not dead_note!), b1 stays all dead_note X
    m2 = score.tracks[0].measures[1].beats
    s5_b0 = next(n for n in m2[0].notes if n.string == 5)
    assert s5_b0.fret == 0 and s5_b0.effects.dead_note is False
    assert all(n.effects.dead_note for n in m2[1].notes)

    # Bar 3: b1 completes all 5 tied strings (including S2:5), b2 stays all 5 dead_note X
    m3 = score.tracks[0].measures[2].beats
    assert [(n.string, n.fret, n.tied) for n in m3[1].notes] == [
        (1, 4, True),
        (2, 5, True),
        (3, 6, True),
        (4, 6, True),
        (5, 4, True),
    ]
    assert all(n.effects.dead_note and not n.tied for n in m3[2].notes) and len(m3[2].notes) == 5


def test_multi_bend_triplet_cross_bar_bend_and_overflow_chord_ties() -> None:
    """Verify multi-bend unison mapping + 3:2 triplet, phantom overflow drop + cross-bar bend, and N-1/N tie fix."""
    from video_to_tg.ocr.bend_detector import DetectedVisualBend
    from video_to_tg.ocr.symbol_helpers import DetectedVisualTies, StringGlyphSummary

    # 1. Multi-bend + 3:2 triplet + dense chord duplicate string [1,2,3,4,6,6] -> [1,2,3,4,5,6]
    obs_multi_bend = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "h",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 4},
                            {"string": 2, "fret": 4},
                            {"string": 3, "fret": 4},
                            {"string": 4, "fret": 4},
                            {"string": 6, "fret": 6},
                            {"string": 6, "fret": 4},
                        ],
                    },
                    {
                        "start": 1920,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 13}, {"string": 2, "fret": 15, "effects": ["hammer"]}],
                    },
                    {
                        "start": 2880,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 14}, {"string": 2, "fret": 16, "effects": ["hammer"]}],
                    },
                    {
                        "start": 3840,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 16}, {"string": 2, "fret": 18, "effects": ["hammer"]}],
                    },
                ],
            }
        ],
        "relations": [],
    }

    # 2. Whole note with phantom overflow event (bar number 151 > max_fret) -> clean /1
    obs_whole_overflow = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "w",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 14}, {"string": 2, "fret": 16}],
                    },
                    {
                        "start": 3840,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 151}, {"string": 2, "fret": None}],
                    },
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": [0, 0, 0], "end": [0, 1, 0]},
            {"kind": "tie", "start": [0, 0, 1], "end": [0, 1, 1]},
        ],
    }

    # 3. Tied whole-note continuation with bend arrow -> bends S2:16 in BOTH Bar 2 and Bar 3!
    obs_tied_bend = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "w",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 14}, {"string": 2, "fret": 16}],
                    }
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": "left", "end": [0, 0, 0]},
            {"kind": "tie", "start": "left", "end": [0, 0, 1]},
        ],
    }

    # 4. Oval 6-string whole note with overflow string 7 [1,2,3,4,6,7] -> [1,2,3,4,5,6]
    obs_oval_overflow = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "w",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 4},
                            {"string": 2, "fret": 4},
                            {"string": 3, "fret": 5},
                            {"string": 4, "fret": 6},
                            {"string": 6, "fret": 6},
                            {"string": 7, "fret": 4},
                        ],
                    }
                ],
            }
        ],
        "relations": [],
    }

    # 5. Next bar 2/4 parenthesized tied chord -> all 6 strings tied cleanly
    obs_next_24 = {
        "state": {"time": {"status": "observed", "value": "2/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "h",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 4},
                            {"string": 2, "fret": 4},
                            {"string": 3, "fret": 5},
                            {"string": 4, "fret": 6},
                            {"string": 5, "fret": 6},
                            {"string": 6, "fret": 4},
                        ],
                    }
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": "left", "end": [0, 0, 0]},
            {"kind": "tie", "start": "left", "end": [0, 0, 1]},
            {"kind": "tie", "start": "left", "end": [0, 0, 2]},
            {"kind": "tie", "start": "left", "end": [0, 0, 3]},
        ],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_multi_bend,
                visual_bends=[
                    DetectedVisualBend(quarter_tones=2, tip_x_ratio=0.55, start_x_ratio=0.47, target_string=2),
                    DetectedVisualBend(quarter_tones=2, tip_x_ratio=0.72, start_x_ratio=0.64, target_string=2),
                    DetectedVisualBend(quarter_tones=2, tip_x_ratio=0.89, start_x_ratio=0.81, target_string=2),
                ],
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={},
                    zero_ratios_by_string={},
                    stem_x_ratios=(0.14, 0.43, 0.60, 0.76),
                ),
            ),
            MeasureOcrInput(
                observation=obs_whole_overflow,
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset(),
                    right_tie_strings=frozenset({2}),
                    interior_arc_x_ratios=(),
                ),
            ),
            MeasureOcrInput(
                observation=obs_tied_bend,
                visual_bends=[
                    DetectedVisualBend(quarter_tones=2, tip_x_ratio=0.82, start_x_ratio=0.62, target_string=1),
                ],
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset({1, 2}),
                    right_tie_strings=frozenset(),
                    interior_arc_x_ratios=(),
                ),
            ),
            MeasureOcrInput(observation=obs_oval_overflow),
            MeasureOcrInput(
                observation=obs_next_24,
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset({1, 2, 5, 6}),
                    right_tie_strings=frozenset(),
                    interior_arc_x_ratios=(),
                ),
            ),
        ],
        metadata=SongMetadata(title="Multi-Bend, Triplet, and Cross-Bar Tie Test"),
        tuning_midi=parse_tuning("standard"),
    )

    assert validate_score_for_tuxguitar(score) == []

    # Bar 1: 6-string chord repaired, half note + 3x quarter-note triplets, all 3 bent on S2 (no hammer)
    m1 = score.tracks[0].measures[0].beats
    assert [(n.string, n.fret) for n in m1[0].notes] == [(1, 4), (2, 4), (3, 4), (4, 4), (5, 6), (6, 4)]
    assert m1[0].duration.value == 2
    for bi in (1, 2, 3):
        assert m1[bi].duration.value == 4
        assert m1[bi].duration.tuplet_enters == 3 and m1[bi].duration.tuplet_times == 2
        s1 = next(n for n in m1[bi].notes if n.string == 1)
        s2 = next(n for n in m1[bi].notes if n.string == 2)
        assert s1.effects.bend is None
        assert s2.effects.bend is not None and s2.effects.hammer is False

    # Bar 2 & Bar 3: Bar 2 is clean whole note with S2:16 bend propagated from Bar 3's tied unison bend
    m2 = score.tracks[0].measures[1].beats
    assert len(m2) == 1 and m2[0].duration.value == 1
    assert next(n for n in m2[0].notes if n.string == 2).effects.bend is not None
    m3 = score.tracks[0].measures[2].beats
    assert len(m3) == 1 and m3[0].duration.value == 1
    assert next(n for n in m3[0].notes if n.string == 2).effects.bend is not None
    assert next(n for n in m3[0].notes if n.string == 1).effects.bend is None

    # Bar 4 & Bar 5: [1,2,3,4,6,7] repaired to [1,2,3,4,5,6] and all 6 strings tied in Bar 5
    m4 = score.tracks[0].measures[3].beats
    assert [(n.string, n.fret) for n in m4[0].notes] == [(1, 4), (2, 4), (3, 5), (4, 6), (5, 6), (6, 4)]
    m5 = score.tracks[0].measures[4].beats
    assert all(n.tied for n in m5[0].notes) and len(m5[0].notes) == 6



def test_staccato_chord_propagation_visual_arc_completion_and_half_note_stem_recovery() -> None:
    """Verify beat-level staccato expansion, visual-arc full-chord tie completion, and half-note stem recovery."""
    import numpy as np
    from video_to_tg.ocr.bend_detector import _classify_bend_amount_label
    from video_to_tg.ocr.symbol_helpers import DetectedVisualTies, StringGlyphSummary

    # 1. Staccato on top note of a chord propagates to all non-tied, non-dead notes in that beat
    obs_stacc = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "q",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 4, "effects": ["stacc"]},
                            {"string": 2, "fret": 4},
                            {"string": 3, "fret": 4},
                            {"string": 4, "fret": "x"},
                        ],
                    },
                    {"start": 960, "duration": "h.", "status": "rest", "notes": []},
                ],
            }
        ],
        "relations": [],
    }

    # 2. Visual-arc hidden-fret beat missing S2 in e1 -> completes all 5 strings from e0
    obs_arc_complete = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "h",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 4},
                            {"string": 2, "fret": 5},
                            {"string": 3, "fret": 4},
                            {"string": 4, "fret": 6},
                            {"string": 5, "fret": 4},
                        ],
                    },
                    {
                        "start": 1920,
                        "duration": "h",
                        "status": "normal",
                        "notes": [{"string": s, "fret": None} for s in (1, 3, 4, 5)],
                    },
                ],
            }
        ],
        "relations": [],
    }

    # 3. Bar 139 pattern: q + q(short half-note stem, tied from b0) + e + e -> q + h(T) + e + e (no trailing rest)
    obs_half_stem = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q", "status": "normal", "notes": [{"string": 1, "fret": 12}]},
                    {
                        "start": 960,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 12, "effects": ["sod"]}],
                    },
                    {"start": 1920, "duration": "e", "status": "normal", "notes": [{"string": 2, "fret": 6, "effects": ["ss"]}]},
                    {"start": 2400, "duration": "e", "status": "normal", "notes": [{"string": 2, "fret": 12}]},
                ],
            }
        ],
        "relations": [{"kind": "tie", "start": [0, 0, 0], "end": [0, 1, 0]}],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(observation=obs_stacc),
            MeasureOcrInput(
                observation=obs_arc_complete,
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={},
                    zero_ratios_by_string={},
                    stem_x_ratios=(0.25, 0.65),
                ),
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset(),
                    right_tie_strings=frozenset(),
                    interior_arc_x_ratios=(0.45,),
                ),
            ),
            MeasureOcrInput(
                observation=obs_half_stem,
                visual_glyphs=StringGlyphSummary(
                    x_ratios_by_string={},
                    zero_ratios_by_string={},
                    stem_x_ratios=(0.20, 0.39, 0.66, 0.79),
                    half_note_stem_x_ratios=(0.39,),
                ),
                visual_ties=DetectedVisualTies(
                    left_tie_strings=frozenset(),
                    right_tie_strings=frozenset(),
                    interior_arc_x_ratios=(0.29,),
                ),
            ),
        ],
        metadata=SongMetadata(title="Staccato, Visual Arc, and Half-Note Stem Test"),
        tuning_midi=parse_tuning("standard"),
    )

    assert validate_score_for_tuxguitar(score) == []

    # Bar 1: S1, S2, S3 all have staccato=True; dead note S4 stays staccato=False
    m1_b0 = score.tracks[0].measures[0].beats[0]
    assert [(n.string, n.effects.staccato, n.effects.dead_note) for n in m1_b0.notes] == [
        (1, True, False),
        (2, True, False),
        (3, True, False),
        (4, False, True),
    ]

    # Bar 2: b1 completed all 5 tied strings including S2:5(T)
    m2_b1 = score.tracks[0].measures[1].beats[1]
    assert [(n.string, n.fret, n.tied) for n in m2_b1.notes] == [
        (1, 4, True),
        (2, 5, True),
        (3, 4, True),
        (4, 6, True),
        (5, 4, True),
    ]

    # Bar 3: 4 beats total (no padded rest), b1 is /2 tied with slide
    m3 = score.tracks[0].measures[2].beats
    assert len(m3) == 4
    assert m3[1].duration.value == 2
    assert m3[1].notes[0].tied is True and m3[1].notes[0].effects.slide is True

    # Unlabeled bend (empty mask above arrowhead) defaults to full-step (4 quarter-tones)
    blank = np.zeros((100, 100), dtype=np.uint8)
    assert _classify_bend_amount_label(blank, tip_x=50.0, tip_y=50.0, spacing=25.0) == 4


def test_multitrack_both_mode_capo_odd_meter_parenthesized_tie_and_harmonics(tmp_path: Path) -> None:
    """Verify multi-track assembly: real-fret Capo shift + text, odd-meter consensus, (fret) ties, harmonics."""
    from video_to_tg.ocr.observation_adapter import (
        TrackAssemblyConfig,
        assemble_multitrack_observations_to_score,
    )

    # Bar 1 (4/4): T1 holds whole chord tied right; T2 (Capo 4) has misaligned durations with exact start ticks + X
    t1_b1 = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "w",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 5},
                            {"string": 2, "fret": 7},
                            {"string": 3, "fret": 6},
                        ],
                        "notation_notes": [
                            {"staff_position": 10},
                            {"staff_position": 8},
                            {"staff_position": 5},
                        ],
                    }
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": [0, 0, 0], "end": "right", "representation": "notation"},
            {"kind": "tie", "start": [0, 0, 1], "end": "right", "representation": "notation"},
        ],
    }
    t2_b1 = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "q.",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 0}, {"string": 2, "fret": 3}],
                        "notation_notes": [],
                    },
                    {
                        "start": 1440,
                        "duration": "e.",  # Misread dot; start-tick delta is 480 (e)
                        "status": "normal",
                        "notes": [{"string": 3, "fret": "x"}],
                        "notation_notes": [],
                    },
                    {
                        "start": 1920,
                        "duration": "e.",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 1}],
                        "notation_notes": [],
                    },
                    {
                        "start": 2640,
                        "duration": "e.",  # Misread dot; start-tick delta is 480 (e)
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 0}],
                        "notation_notes": [],
                    },
                    {
                        "start": 3120,
                        "duration": "e.",
                        "status": "normal",
                        "notes": [{"string": 3, "fret": 2}],
                        "notation_notes": [],
                    },
                ],
            }
        ],
        "relations": [],
    }

    # Bar 2 (4/4): T1 has parenthesized '(5)(7)(6)' misread as ghost -> must become tied=True, ghost=False
    t1_b2 = {
        "state": {},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "w",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 5, "effects": ["ghost"]},
                            {"string": 2, "fret": 7, "effects": ["ghost"]},
                            {"string": 3, "fret": 6, "effects": ["ghost"]},
                        ],
                        "notation_notes": [],
                    }
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": "left", "end": [0, 0, 0], "representation": "notation"},
        ],
    }
    t2_b2 = {
        "state": {},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "w",
                        "status": "rest",
                        "notes": [],
                        "notation_notes": [],
                    }
                ],
            }
        ],
        "relations": [],
    }

    # Bar 3 (1/4 odd meter): T1 is empty TAB (hallucination blocked), T2 observes 1/4 + diamond harmonic <12>
    t1_b3 = {
        "state": {"time": {"status": "observed", "value": "1/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 11}],  # Hallucinated from "1/4"
                        "notation_notes": [],
                    }
                ],
            }
        ],
        "relations": [],
    }
    t2_b3 = {
        "state": {"time": {"status": "observed", "value": "1/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 12}],
                        "notation_notes": [{"staff_position": 12, "notehead": "diamond"}],
                    }
                ],
            }
        ],
        "relations": [],
    }

    score = assemble_multitrack_observations_to_score(
        tracks_items=[
            [
                MeasureOcrInput(observation=t1_b1, mode="both"),
                MeasureOcrInput(observation=t1_b2, mode="both"),
                MeasureOcrInput(observation=t1_b3, mode="both", is_empty_tab=True),
            ],
            [
                MeasureOcrInput(observation=t2_b1, mode="both"),
                MeasureOcrInput(observation=t2_b2, mode="both", is_empty_tab=True),
                MeasureOcrInput(observation=t2_b3, mode="both"),
            ],
        ],
        metadata=SongMetadata(title="Multi-Track Both Test"),
        track_configs=[
            TrackAssemblyConfig(name="Guitar 1", tuning_midi=parse_tuning("standard"), capo=0),
            TrackAssemblyConfig(name="Guitar 2", tuning_midi=parse_tuning("standard"), capo=4),
        ],
        bpm=128.0,
    )

    assert len(score.tracks) == 2
    assert len(score.channels) == 2
    assert validate_score_for_tuxguitar(score) == []

    # Round-trip .tg binary validation
    tg_path = tmp_path / "multi.tg"
    write_tg(score, tg_path)
    rt = read_tg(tg_path)
    assert validate_score_for_tuxguitar(rt) == []
    assert len(rt.tracks) == 2

    # Bar 3 odd meter consensus: 1/4 for both tracks, T1 is pure rest (no hallucinated fret 11!)
    assert score.measure_headers[2].time_signature.numerator == 1
    assert score.measure_headers[2].time_signature.denominator == 4
    assert score.tracks[0].measures[2].beats[0].is_rest is True

    # T1 Bar 2: all 3 parenthesized chord notes became tied=True and ghost_note=False
    t1_m2_notes = score.tracks[0].measures[1].beats[0].notes
    assert [(n.string, n.fret, n.tied, n.effects.ghost_note) for n in t1_m2_notes] == [
        (1, 5, True, False),
        (2, 7, True, False),
        (3, 6, True, False),
    ]

    # T2 Capo 4 -> real-fret shift (+4), TrackIR.capo == 0, "Capo 4" beat text on Bar 1
    tr2 = score.tracks[1]
    assert tr2.capo == 0
    assert tr2.measures[0].beats[0].text == "Capo 4"
    # Bar 1 beat 0: 0->4, 3->7; beat 1: dead note X stays fret 0 + dead_note=True!
    assert [(n.string, n.fret) for n in tr2.measures[0].beats[0].notes] == [(1, 4), (2, 7)]
    assert tr2.measures[0].beats[1].notes[0].fret == 0
    assert tr2.measures[0].beats[1].notes[0].effects.dead_note is True
    # Start-tick delta duration repair fixed beat 1 & 3 from dotted-eighth to plain eighth
    assert [(b.duration.value, b.duration.dotted) for b in tr2.measures[0].beats] == [
        (4, True),
        (8, False),
        (8, True),
        (8, False),
        (8, True),
    ]
    # Bar 3 harmonic: diamond notehead propagated N.H, fret shifted 12+4=16
    h_note = tr2.measures[2].beats[0].notes[0]
    assert h_note.fret == 16
    assert h_note.effects.harmonic is not None and h_note.effects.harmonic.type == "N.H"

    # Multi-track review.html generation works cleanly
    rev = generate_review_html(
        score=score,
        debug_dir=tmp_path / "debug",
        measure_image_relpaths=[None, None, None],
        per_track_image_relpaths=[[None, None, None], [None, None, None]],
        mode="page",
        theme="light",
        using_gpu=True,
    )
    assert rev.exists()
    html_txt = rev.read_text(encoding="utf-8")
    assert "Guitar 1" in html_txt and "Guitar 2" in html_txt and "Capo 4" in html_txt


def test_both_mode_invalid_meter_fallback_and_single_beat_outgoing_tie() -> None:
    """Verify invalid-denominator meter inference (e.g. '7/1' -> 2/4) and whole-bar outgoing tie completion."""
    from video_to_tg.ocr.llama_engine import ScoreOcrEngine
    from video_to_tg.ocr.observation_adapter import (
        TrackAssemblyConfig,
        assemble_multitrack_observations_to_score,
    )

    # Bar 1 (4/4): solitary chord with misread 'q' duration + outgoing right tie -> must expand to 'w'
    t1_b1 = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 5}, {"string": 2, "fret": 7}],
                        "notation_notes": [],
                    }
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": [0, 0, 0], "end": "right", "representation": "notation"},
            {"kind": "tie", "start": [0, 0, 1], "end": "right", "representation": "notation"},
        ],
    }
    # Bar 2: VLM observes invalid '7/1' on printed meter change, while non-empty events sum to exact 2/4
    t1_b2 = {
        "state": {"time": {"status": "observed", "value": "7/1"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q", "status": "rest", "notes": [], "notation_notes": []},
                    {
                        "start": 960,
                        "duration": "e",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 5}],
                        "notation_notes": [],
                    },
                    {
                        "start": 1440,
                        "duration": "s",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 5}],
                        "notation_notes": [],
                    },
                    {
                        "start": 1680,
                        "duration": "s",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 5}],
                        "notation_notes": [],
                    },
                ],
            }
        ],
        "relations": [],
    }
    rest_obs = {
        "state": {},
        "voices": [{"voice": 0, "events": [{"start": 0, "duration": "w", "status": "rest", "notes": []}]}],
        "relations": [],
    }

    score = assemble_multitrack_observations_to_score(
        tracks_items=[
            [
                MeasureOcrInput(observation=t1_b1, mode="both"),
                MeasureOcrInput(observation=t1_b2, mode="both"),
            ],
            [
                MeasureOcrInput(observation=rest_obs, mode="both", is_empty_tab=True),
                MeasureOcrInput(observation=rest_obs, mode="both", is_empty_tab=True),
            ],
        ],
        metadata=SongMetadata(title="Invalid Meter & Outgoing Tie Test"),
        track_configs=[
            TrackAssemblyConfig(name="Guitar 1", tuning_midi=parse_tuning("standard")),
            TrackAssemblyConfig(name="Guitar 2", tuning_midi=parse_tuning("standard")),
        ],
    )
    assert validate_score_for_tuxguitar(score) == []
    # Bar 1 single chord expanded cleanly from 'q' to whole note (1 beat, no padded rests)
    assert len(score.tracks[0].measures[0].beats) == 1
    assert score.tracks[0].measures[0].beats[0].duration.value == 1
    # Bar 2 inferred exact 2/4 from beat duration sum despite invalid '7/1'
    assert score.measure_headers[1].time_signature.numerator == 2
    assert score.measure_headers[1].time_signature.denominator == 4

    # JSON parser tolerates markdown fences around fallback OCR output
    parsed = ScoreOcrEngine._parse_json_object('```json\n{"state":{},"voices":[],"relations":[]}\n```')
    assert parsed == {"state": {}, "voices": [], "relations": []}


def test_both_mode_visual_beat_dots_override_misaligned_start_ticks() -> None:
    """When VLM hallucinates extra dots AND miscomputes start ticks, visual notation dots win."""
    obs = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q.", "status": "normal", "notes": [{"string": 1, "fret": 0}]},
                    {"start": 1440, "duration": "e.", "status": "normal", "notes": [{"string": 3, "fret": 2}]},
                    {"start": 1920, "duration": "e.", "status": "normal", "notes": [{"string": 1, "fret": 1}]},
                    # VLM miscalculated 2640 + 720 as 3120 instead of 3360:
                    {"start": 2640, "duration": "e.", "status": "normal", "notes": [{"string": 1, "fret": 0}]},
                    {"start": 3120, "duration": "e.", "status": "normal", "notes": [{"string": 3, "fret": 2}]},
                ],
            }
        ],
        "relations": [],
    }
    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs,
                mode="both",
                visual_beat_dots=(True, False, True, True, False),
            )
        ],
        metadata=SongMetadata(title="Visual Beat Dots Test"),
        tuning_midi=parse_tuning("standard"),
    )
    assert validate_score_for_tuxguitar(score) == []
    durs = [(b.duration.value, b.duration.dotted) for b in score.tracks[0].measures[0].beats]
    assert durs == [(4, True), (8, False), (8, True), (8, True), (8, False)]


def test_both_mode_single_chord_whole_note_phantom_beat_removal_and_tie_recovery() -> None:
    """Verify stemless whole-note & full-bar dotted-half phantom beats collapse while keeping real half+rest."""
    from video_to_tg.ocr.multi_rest import BothModeVisualFeatures

    # Bar 1 (4/4): stemless whole-note chord where VLM hallucinated phantom 16th + rest from tie arcs
    obs_b1 = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "e",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 5},
                            {"string": 2, "fret": 7},
                            {"string": 3, "fret": 6},
                        ],
                    },
                    {
                        "start": 720,
                        "duration": "s",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": None},
                            {"string": 2, "fret": None},
                            {"string": 3, "fret": 6},
                        ],
                    },
                    {"start": 1440, "duration": "e", "status": "rest", "notes": []},
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": [0, 0, 0], "end": [0, 1, 0]},
            {"kind": "tie", "start": [0, 0, 1], "end": [0, 1, 1]},
        ],
    }
    # Bar 2 (4/4): tied whole-note continuation of Bar 1 (must recover all 3 cross-bar ties!)
    obs_b2 = {
        "state": {},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "w",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 5},
                            {"string": 2, "fret": 7},
                            {"string": 3, "fret": 6},
                        ],
                    }
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": "left", "end": [0, 0, 0]},
            {"kind": "tie", "start": "left", "end": [0, 0, 1]},
            {"kind": "tie", "start": "left", "end": [0, 0, 2]},
        ],
    }
    # Bar 3 (4/4): genuine half-note chord + half rest (must NOT collapse!)
    obs_b3 = {
        "state": {},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "h", "status": "normal", "notes": [{"string": 1, "fret": 4}]},
                    {"start": 1920, "duration": "h", "status": "rest", "notes": []},
                ],
            }
        ],
        "relations": [],
    }
    # Bar 4 (3/4): dotted-half chord with phantom duplicate beat from tie arcs -> must collapse to single h.
    obs_b4 = {
        "state": {"time": {"status": "observed", "value": "3/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "h.", "status": "normal", "notes": [{"string": 1, "fret": 5}]},
                    {"start": 1440, "duration": "e.", "status": "normal", "notes": [{"string": 1, "fret": 5}]},
                ],
            }
        ],
        "relations": [{"kind": "tie", "start": [0, 0, 0], "end": "right"}],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_b1,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(False,), tab_beat_count=1, notation_stem_count=0, has_right_notation_rest=False
                ),
            ),
            MeasureOcrInput(
                observation=obs_b2,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(False,), tab_beat_count=1, notation_stem_count=0, has_right_notation_rest=False
                ),
            ),
            MeasureOcrInput(
                observation=obs_b3,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(False,), tab_beat_count=1, notation_stem_count=1, has_right_notation_rest=True
                ),
            ),
            MeasureOcrInput(
                observation=obs_b4,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(True,), tab_beat_count=1, notation_stem_count=1, has_right_notation_rest=False
                ),
            ),
        ],
        metadata=SongMetadata(title="Single-Chord Whole-Note Recovery Test"),
        tuning_midi=parse_tuning("standard"),
    )
    assert validate_score_for_tuxguitar(score) == []
    ms = score.tracks[0].measures
    # Bar 1 collapsed to single whole-note chord
    assert len(ms[0].beats) == 1 and ms[0].beats[0].duration.value == 1
    # Bar 2 recovered ALL 3 cross-barline ties cleanly!
    assert [(n.string, n.fret, n.tied) for n in ms[1].beats[0].notes] == [
        (1, 5, True),
        (2, 7, True),
        (3, 6, True),
    ]
    # Bar 3 preserved half-note + half-rest untouched
    assert len(ms[2].beats) == 2 and ms[2].beats[0].duration.value == 2 and ms[2].beats[1].is_rest
    # Bar 4 collapsed to single dotted-half chord in 3/4
    assert len(ms[3].beats) == 1 and ms[3].beats[0].duration.value == 2 and ms[3].beats[0].duration.dotted


def test_both_mode_incoming_cross_bar_tie_inherits_fret_on_parenthesized_digit_typo() -> None:
    """An explicit incoming cross-bar tie in both mode inherits prev fret when '(5)' is misread as '6'."""
    obs_prev = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "w",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 5},
                            {"string": 2, "fret": 7},
                            {"string": 3, "fret": 6},
                            {"string": 4, "fret": 7},
                            {"string": 5, "fret": 5},
                        ],
                    }
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": [0, 0, i], "end": "right"} for i in range(5)
        ],
    }
    obs_next = {
        "state": {},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "w",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 5},
                            {"string": 2, "fret": 7},
                            {"string": 3, "fret": 6},
                            {"string": 4, "fret": 7},
                            {"string": 5, "fret": 6},  # Parenthesized '(5)' misread as '6'
                        ],
                    }
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": "left", "end": [0, 0, i]} for i in range(5)
        ],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(observation=obs_prev, mode="both"),
            MeasureOcrInput(observation=obs_next, mode="both"),
        ],
        metadata=SongMetadata(title="Cross-Bar Tie Digit Typo Recovery"),
        tuning_midi=parse_tuning("standard"),
    )
    assert validate_score_for_tuxguitar(score) == []
    m2_notes = score.tracks[0].measures[1].beats[0].notes
    assert [(n.string, n.fret, n.tied) for n in m2_notes] == [
        (1, 5, True),
        (2, 7, True),
        (3, 6, True),
        (4, 7, True),
        (5, 5, True),
    ]


def test_both_mode_let_ring_label_alignment_and_tg_exclusion(tmp_path: Path) -> None:
    """Snap mis-indexed let_ring to the visually labeled beat in ScoreIR, and omit letRing from .tg when disabled."""
    from video_to_tg.ocr.multi_rest import BothModeVisualFeatures

    obs = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "q.",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 5}, {"string": 2, "fret": 7}],
                    },
                    {"start": 1440, "duration": "q", "status": "normal", "notes": [{"string": 2, "fret": 7}]},
                    {"start": 2400, "duration": "e", "status": "normal", "notes": [{"string": 3, "fret": 6}]},
                    {"start": 2880, "duration": "e", "status": "normal", "notes": [{"string": 4, "fret": 7}]},
                    {"start": 3360, "duration": "e", "status": "normal", "notes": [{"string": 2, "fret": 7}]},
                ],
            }
        ],
        # VLM shifted 'let' onto event 1 instead of event 0
        "relations": [{"kind": "let", "start": [0, 1], "end": None, "voice": 0}],
    }
    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(True, False, False, False, False),
                    tab_beat_count=5,
                    notation_stem_count=5,
                    has_right_notation_rest=False,
                    above_tab_label_beat_indices=(0,),
                ),
            )
        ],
        metadata=SongMetadata(title="Let Ring Alignment Test"),
        tuning_midi=parse_tuning("standard"),
    )
    assert validate_score_for_tuxguitar(score) == []
    b0, b1 = score.tracks[0].measures[0].beats[0], score.tracks[0].measures[0].beats[1]
    # ScoreIR correctly attaches let_ring to beat 0 (not beat 1!)
    assert all(n.effects.let_ring is True for n in b0.notes)
    assert all(n.effects.let_ring is False for n in b1.notes)

    # .tg output omits <letRing /> when include_let_ring=False
    tg_path = tmp_path / "no_letring.tg"
    write_tg(score, tg_path, include_let_ring=False)
    rt = read_tg(tg_path)
    assert validate_score_for_tuxguitar(rt) == []
    assert all(
        n.effects.let_ring is False
        for m in rt.tracks[0].measures
        for b in m.beats
        for n in b.notes
    )


def test_both_mode_pm_span_visual_alignment() -> None:
    """Visually align 'P.M. ----|' start/end beats in both mode, including triplets and leading rests."""
    from video_to_tg.ocr.multi_rest import BothModeVisualFeatures

    # Measure 1: 4 straight 8ths + 6 triplet 8ths; VLM shifted 'P.M. ----|' start from beat 4 to beat 5
    obs_triplet = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "e", "status": "normal", "notes": [{"string": 3, "fret": 2}]},
                    {"start": 480, "duration": "e", "status": "normal", "notes": [{"string": 4, "fret": 3}]},
                    {"start": 960, "duration": "e", "status": "normal", "notes": [{"string": 1, "fret": 0}]},
                    {"start": 1440, "duration": "e", "status": "normal", "notes": [{"string": 2, "fret": 1}]},
                    {"start": 1920, "duration": "e/3", "status": "normal", "notes": [{"string": 3, "fret": 2}]},
                    {"start": 2240, "duration": "e/3", "status": "normal", "notes": [{"string": 3, "fret": 0}]},
                    {"start": 2560, "duration": "e/3", "status": "normal", "notes": [{"string": 3, "fret": 2}]},
                    {"start": 2880, "duration": "e/3", "status": "normal", "notes": [{"string": 2, "fret": 1}]},
                    {"start": 3200, "duration": "e/3", "status": "normal", "notes": [{"string": 3, "fret": 3}]},
                    {"start": 3520, "duration": "e/3", "status": "normal", "notes": [{"string": 3, "fret": 2}]},
                ],
            }
        ],
        "relations": [{"kind": "pm", "start": [0, 5], "end": "right", "voice": 0}],
    }

    # Measure 2: leading 8th rest + 8 notes; VLM shifted 1st PM (+1) and missed 2nd PM dash extension
    obs_rest_pm = {
        "state": {},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "e", "status": "rest", "notes": []},
                    {"start": 480, "duration": "e", "status": "normal", "notes": [{"string": 4, "fret": 3}]},
                    {"start": 960, "duration": "e", "status": "normal", "notes": [{"string": 3, "fret": 2}]},
                    {"start": 1440, "duration": "s", "status": "normal", "notes": [{"string": 3, "fret": 2}]},
                    {"start": 1680, "duration": "s", "status": "normal", "notes": [{"string": 3, "fret": 3}]},
                    {"start": 1920, "duration": "e", "status": "normal", "notes": [{"string": 3, "fret": 2}]},
                    {"start": 2400, "duration": "e", "status": "normal", "notes": [{"string": 4, "fret": 3}]},
                    {"start": 2880, "duration": "e", "status": "normal", "notes": [{"string": 3, "fret": 0}]},
                    {"start": 3360, "duration": "e", "status": "normal", "notes": [{"string": 1, "fret": 1}]},
                ],
            }
        ],
        "relations": [
            {"kind": "pm", "start": [0, 2], "end": None, "voice": 0},
            {"kind": "pm", "start": [0, 6], "end": None, "voice": 0},
        ],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_triplet,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(False,) * 10,
                    tab_beat_count=10,
                    notation_stem_count=10,
                    has_right_notation_rest=False,
                    above_tab_label_beat_indices=(4,),
                    above_tab_label_spans=((4, 9),),
                ),
            ),
            MeasureOcrInput(
                observation=obs_rest_pm,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(False,) * 8,
                    tab_beat_count=8,
                    notation_stem_count=8,
                    has_right_notation_rest=False,
                    above_tab_label_beat_indices=(0, 5),
                    above_tab_label_spans=((0, 0), (5, 6)),
                ),
            ),
        ],
        metadata=SongMetadata(title="PM Span Alignment Test"),
        tuning_midi=parse_tuning("standard"),
    )
    assert validate_score_for_tuxguitar(score) == []

    m1_pms = [b.notes[0].effects.palm_mute for b in score.tracks[0].measures[0].beats]
    assert m1_pms == [False, False, False, False, True, True, True, True, True, True]

    m2_beats = score.tracks[0].measures[1].beats
    m2_pms = [b.notes[0].effects.palm_mute if b.notes else None for b in m2_beats]
    assert m2_pms == [None, True, False, False, False, False, True, True, False]


def test_both_mode_fade_in_verification_phantom_chord_drop_and_double_dotted_repair() -> None:
    """Verify visual fade_in filtering, overflowing duplicate chord removal, and double-dotted repair."""
    from video_to_tg.ocr.multi_rest import BothModeVisualFeatures
    from video_to_tg.tg_io import read_tg, write_tg

    # 1. Hallucinated 'fade' on a whole-note chord with no visual '<' hairpin -> cleared
    obs_false_fade = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "w",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 4},
                            {"string": 2, "fret": 5},
                            {"string": 3, "fret": 6},
                            {"string": 4, "fret": 6},
                            {"string": 5, "fret": 4},
                        ],
                        "effects": ["chord:triangle-up", "fade"],
                    }
                ],
            }
        ],
        "relations": [],
    }
    # 2. Genuine 'fade' confirmed visually by fade_in_beat_indices=(0,) -> preserved
    obs_true_fade = {
        "state": {},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "w",
                        "status": "normal",
                        "notes": [{"string": 1, "fret": 5}, {"string": 2, "fret": 7}],
                        "effects": ["fade"],
                    }
                ],
            }
        ],
        "relations": [],
    }
    # 3. Overflowing phantom duplicate chord (h. + q_dup + q = 5 > 4) with visual 2 TAB beats & 2 stems
    obs_phantom_dup = {
        "state": {},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "h.",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 0},
                            {"string": 2, "fret": 3},
                            {"string": 3, "fret": 2},
                            {"string": 4, "fret": 3},
                        ],
                    },
                    {
                        "start": 240,
                        "duration": "q",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 3},
                            {"string": 2, "fret": 3},
                            {"string": 3, "fret": 2},
                            {"string": 4, "fret": 3},
                        ],
                    },
                    {
                        "start": 360,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": 4, "fret": 3}],
                    },
                ],
            }
        ],
        "relations": [],
    }
    # 4. Double-dotted half + eighth misread as h. + e + phantom trailing rest(e)
    obs_double_dotted = {
        "state": {},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "h.",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 0},
                            {"string": 2, "fret": 1},
                            {"string": 3, "fret": 2},
                            {"string": 4, "fret": 3},
                        ],
                    },
                    {
                        "start": 240,
                        "duration": "e",
                        "status": "normal",
                        "notes": [{"string": 3, "fret": 2}],
                    },
                    {"start": 720, "duration": "e", "status": "rest", "notes": []},
                ],
            }
        ],
        "relations": [],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_false_fade,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(False,),
                    tab_beat_count=1,
                    notation_stem_count=0,
                    has_right_notation_rest=False,
                    beat_dot_counts=(0,),
                    has_trailing_notation_rest=False,
                    fade_in_beat_indices=(),
                ),
            ),
            MeasureOcrInput(
                observation=obs_true_fade,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(False,),
                    tab_beat_count=1,
                    notation_stem_count=0,
                    has_right_notation_rest=False,
                    beat_dot_counts=(0,),
                    has_trailing_notation_rest=False,
                    fade_in_beat_indices=(0,),
                ),
            ),
            MeasureOcrInput(
                observation=obs_phantom_dup,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(True, False),
                    tab_beat_count=2,
                    notation_stem_count=2,
                    has_right_notation_rest=True,
                    beat_dot_counts=(1, 0),
                    has_trailing_notation_rest=False,
                ),
            ),
            MeasureOcrInput(
                observation=obs_double_dotted,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(True, False),
                    tab_beat_count=2,
                    notation_stem_count=1,
                    has_right_notation_rest=True,
                    beat_dot_counts=(2, 0),
                    has_trailing_notation_rest=False,
                ),
            ),
        ],
        metadata=SongMetadata(title="Fade Phantom DoubleDot Test"),
        tuning_midi=parse_tuning("standard"),
    )
    assert validate_score_for_tuxguitar(score) == []

    # 1. False fade cleared
    assert all(not n.effects.fade_in for n in score.tracks[0].measures[0].beats[0].notes)
    # 2. Genuine fade preserved
    assert all(n.effects.fade_in for n in score.tracks[0].measures[1].beats[0].notes)
    # 3. Phantom duplicate chord dropped -> dotted half + quarter
    m3_beats = score.tracks[0].measures[2].beats
    assert [(b.duration.value, b.duration.dotted, len(b.notes)) for b in m3_beats] == [
        (2, True, 4),
        (4, False, 1),
    ]
    # 4. Double-dotted half + eighth, phantom trailing rest dropped
    m4_beats = score.tracks[0].measures[3].beats
    assert [(b.duration.value, b.duration.dotted, b.duration.double_dotted, len(b.notes)) for b in m4_beats] == [
        (2, False, True, 4),
        (8, False, False, 1),
    ]

    # Verify TuxGuitar 2.0 roundtrip preserves doubleDotted and fadeIn cleanly
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        tg_path = Path(td) / "test.tg"
        write_tg(score, tg_path)
        rt = read_tg(tg_path)
        assert validate_score_for_tuxguitar(rt) == []
        assert rt.tracks[0].measures[3].beats[0].duration.double_dotted is True
        assert rt.tracks[0].measures[1].beats[0].notes[0].effects.fade_in is True
        assert rt.tracks[0].measures[0].beats[0].notes[0].effects.fade_in is False


def test_both_mode_hollow_notehead_null_rest_multivoice_dup_and_stroke_alignment() -> None:
    """Verify hollow-notehead q->h promotion, trailing null-fret rest drop + tie preservation,
    overflowing trailing duplicate chord drop, multi-voice tail recovery, and visual stroke alignment."""
    from video_to_tg.ocr.multi_rest import BothModeVisualFeatures

    chord_5 = [
        {"string": 1, "fret": 5},
        {"string": 2, "fret": 7},
        {"string": 3, "fret": 6},
        {"string": 4, "fret": 7},
        {"string": 5, "fret": 5},
    ]

    # 1. Hollow dotted-half misread as dotted-quarter (q. + e(stacc) + R/8) + brush arrow on beat 0
    obs_hollow_qdot = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q.", "status": "normal", "notes": chord_5},
                    {
                        "start": 1440,
                        "duration": "e",
                        "status": "normal",
                        "notes": chord_5,
                        "notation_notes": [{"staff_position": 10, "effects": ["stacc"]}],
                    },
                    {"start": 1920, "duration": "e", "status": "rest", "notes": []},
                ],
            }
        ],
        "relations": [],
    }
    # 2. Half rest + hollow half misread as q + phantom trailing all-null-fret event (must drop & promote to h)
    obs_null_trail = {
        "state": {},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "h", "status": "rest", "notes": []},
                    {"start": 1920, "duration": "q", "status": "normal", "notes": chord_5},
                    {
                        "start": None,
                        "duration": "q",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": None},
                            {"string": 2, "fret": None},
                            {"string": 3, "fret": None},
                            {"string": 5, "fret": None},
                        ],
                    },
                ],
            }
        ],
        "relations": [],
    }
    # 3. Incoming cross-bar tied chord from Measure 2 -> must tie all 5 notes now that Measure 2 ends on chord!
    obs_tied_next = {
        "state": {},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q", "status": "normal", "notes": chord_5},
                    {
                        "start": 960,
                        "duration": "e",
                        "status": "normal",
                        "notes": chord_5,
                        "effects": ["stroke_down"],  # misplaced stroke on beat 1 (visual says no arrow)
                    },
                    {"start": 1440, "duration": "e", "status": "rest", "notes": []},
                    {"start": 1920, "duration": "h", "status": "rest", "notes": []},
                ],
            }
        ],
        "relations": [
            {"kind": "tie", "start": "left", "end": [0, 0, 0], "voice": 0},
            {"kind": "tie", "start": "left", "end": [0, 0, 2], "voice": 0},
            {"kind": "tie", "start": "left", "end": [0, 0, 3], "voice": 0},
        ],
    }
    # 4. Overflowing trailing duplicate chord after rest (h. + e + R/8 + e_dup = 4.5 > 4)
    obs_dup_tail = {
        "state": {},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "h.", "status": "normal", "notes": chord_5},
                    {"start": 240, "duration": "e", "status": "normal", "notes": chord_5},
                    {"start": 720, "duration": "e", "status": "rest", "notes": []},
                    {"start": 1200, "duration": "e", "status": "normal", "notes": chord_5},
                ],
            }
        ],
        "relations": [],
    }
    # 5. Multi-voice split: voice 0 only has h., voice 1 has duplicated e + e + R/8
    obs_multivoice = {
        "state": {},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "h.", "status": "normal", "notes": chord_5},
                ],
            },
            {
                "voice": 1,
                "events": [
                    {"start": 0, "duration": "e", "status": "normal", "notes": chord_5},
                    {"start": 480, "duration": "e", "status": "normal", "notes": chord_5},
                    {"start": 960, "duration": "e", "status": "rest", "notes": []},
                ],
            },
        ],
        "relations": [],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_hollow_qdot,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(True, False),
                    tab_beat_count=2,
                    notation_stem_count=1,
                    has_right_notation_rest=True,
                    beat_dot_counts=(1, 0),
                    has_trailing_notation_rest=True,
                    beat_hollow_noteheads=(True, False),
                    beat_stroke_directions=("down", ""),
                ),
            ),
            MeasureOcrInput(
                observation=obs_null_trail,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(False,),
                    tab_beat_count=1,
                    notation_stem_count=1,
                    has_right_notation_rest=False,
                    beat_dot_counts=(0,),
                    has_trailing_notation_rest=False,
                    beat_hollow_noteheads=(True,),
                    beat_stroke_directions=("down",),
                ),
            ),
            MeasureOcrInput(
                observation=obs_tied_next,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(False, False),
                    tab_beat_count=2,
                    notation_stem_count=2,
                    has_right_notation_rest=True,
                    beat_dot_counts=(0, 0),
                    has_trailing_notation_rest=True,
                    beat_hollow_noteheads=(False, False),
                    beat_stroke_directions=("", ""),
                ),
            ),
            MeasureOcrInput(
                observation=obs_dup_tail,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(True, False),
                    tab_beat_count=2,
                    notation_stem_count=1,
                    has_right_notation_rest=True,
                    beat_dot_counts=(1, 0),
                    has_trailing_notation_rest=True,
                    beat_hollow_noteheads=(True, False),
                    beat_stroke_directions=("down", ""),
                ),
            ),
            MeasureOcrInput(
                observation=obs_multivoice,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(True, False),
                    tab_beat_count=2,
                    notation_stem_count=1,
                    has_right_notation_rest=True,
                    beat_dot_counts=(1, 0),
                    has_trailing_notation_rest=True,
                    beat_hollow_noteheads=(True, False),
                    beat_stroke_directions=("down", ""),
                ),
            ),
        ],
        metadata=SongMetadata(title="Hollow NullRest Multivoice Stroke Test"),
        tuning_midi=parse_tuning("standard"),
    )
    assert validate_score_for_tuxguitar(score) == []

    # 1. Dotted half + staccato eighth + eighth rest, stroke on beat 0
    m1 = score.tracks[0].measures[0].beats
    assert [(b.duration.value, b.duration.dotted, b.is_rest) for b in m1] == [
        (2, True, False),
        (8, False, False),
        (8, False, True),
    ]
    assert m1[0].stroke is not None and m1[0].stroke.direction == "down"
    assert m1[1].stroke is None and all(n.effects.staccato for n in m1[1].notes)

    # 2. Half rest + half chord with downstroke (phantom trailing null-fret rest dropped)
    m2 = score.tracks[0].measures[1].beats
    assert [(b.duration.value, b.is_rest) for b in m2] == [(2, True), (2, False)]
    assert m2[1].stroke is not None and m2[1].stroke.direction == "down"

    # 3. Beat 0 tied across barline on all 5 notes; misplaced stroke on beat 1 stripped
    m3 = score.tracks[0].measures[2].beats
    assert all(n.tied for n in m3[0].notes)
    assert m3[1].stroke is None

    # 4. Duplicate trailing chord dropped -> dotted half + eighth + eighth rest
    m4 = score.tracks[0].measures[3].beats
    assert [(b.duration.value, b.duration.dotted, b.is_rest) for b in m4] == [
        (2, True, False),
        (8, False, False),
        (8, False, True),
    ]

    # 5. Multi-voice tail recovered -> dotted half + eighth + eighth rest
    m5 = score.tracks[0].measures[4].beats
    assert [(b.duration.value, b.duration.dotted, b.is_rest) for b in m5] == [
        (2, True, False),
        (8, False, False),
        (8, False, True),
    ]


def test_empty_tab_stacked_parens_and_tied_whole_note_rest_recovery() -> None:
    """Verify stacked 5-string parenthesized chords near the left barline are not marked empty TAB,
    and misclassified rest bars with incoming tie arcs recover the tied whole-note chord."""
    import cv2
    import numpy as np
    from video_to_tg.ocr.multi_rest import (
        BothModeVisualFeatures,
        detect_is_empty_tab_in_both_crop,
    )

    # 1. Synthetic 6-string TAB crop with a stacked 5-string parenthesized chord inside x < 25%
    img = np.full((120, 260, 3), 255, dtype=np.uint8)
    tab_ys = [20.0, 35.0, 50.0, 65.0, 80.0, 95.0]
    for y in tab_ys:
        cv2.line(img, (0, int(y)), (259, int(y)), (180, 180, 180), 1)
    cv2.line(img, (12, 20), (12, 95), (20, 20, 20), 2)
    cv2.line(img, (245, 20), (245, 95), (20, 20, 20), 2)

    # Truly empty TAB -> True
    assert detect_is_empty_tab_in_both_crop(img, tab_ys, 15.0) is True

    # Draw a stacked 5-string parenthesized chord '(5)' inside x in [32, 54] (< 25% of width 260)
    img_chord = img.copy()
    for y in tab_ys[:5]:
        yi = int(y)
        # Left & right vertical-ish parens spanning strings 1..5 (~75% vertical coverage)
        cv2.line(img_chord, (34, yi - 6), (34, yi + 6), (25, 25, 25), 2)
        cv2.putText(img_chord, "5", (38, yi + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1)
        cv2.line(img_chord, (50, yi - 6), (50, yi + 6), (25, 25, 25), 2)
    assert detect_is_empty_tab_in_both_crop(img_chord, tab_ys, 15.0) is False

    # 2. Adapter recovery: Bar 1 whole chord -> Bar 2 misclassified rest with incoming tie arcs -> recovered!
    #    Bar 3 genuinely empty rest (is_empty_tab=True) -> stays rest!
    chord_5 = [
        {"string": 1, "fret": 4},
        {"string": 2, "fret": 5},
        {"string": 3, "fret": 6},
        {"string": 4, "fret": 6},
        {"string": 5, "fret": 4},
    ]
    obs_chord = {
        "state": {"time": {"status": "observed", "value": "4/4"}},
        "voices": [{"voice": 0, "events": [{"start": 0, "duration": "w", "status": "normal", "notes": chord_5}]}],
        "relations": [],
    }
    obs_rest = {
        "state": {},
        "voices": [{"voice": 0, "events": [{"start": 0, "duration": "w", "status": "rest", "notes": []}]}],
        "relations": [],
    }
    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(observation=obs_chord, mode="both"),
            MeasureOcrInput(
                observation=obs_rest,
                mode="both",
                is_empty_tab=False,
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(False,),
                    tab_beat_count=1,
                    notation_stem_count=0,
                    has_right_notation_rest=False,
                    beat_dot_counts=(0,),
                    has_trailing_notation_rest=False,
                    beat_hollow_noteheads=(True,),
                    beat_stroke_directions=("",),
                    has_left_notation_tie_arcs=True,
                ),
            ),
            MeasureOcrInput(observation=obs_rest, mode="both", is_empty_tab=True),
        ],
        metadata=SongMetadata(title="Tied Whole-Note Recovery Test"),
        tuning_midi=parse_tuning("standard"),
    )
    assert validate_score_for_tuxguitar(score) == []
    m2_b0 = score.tracks[0].measures[1].beats[0]
    assert not m2_b0.is_rest
    assert m2_b0.duration.value == 1
    assert [(n.string, n.fret, n.tied) for n in m2_b0.notes] == [
        (1, 4, True),
        (2, 5, True),
        (3, 6, True),
        (4, 6, True),
        (5, 4, True),
    ]
    assert score.tracks[0].measures[2].beats[0].is_rest is True


def test_both_mode_pinch_harmonic_span_and_node_fret_mapping(tmp_path: Path) -> None:
    """Verify 'PH -----|' span alignment and '<N>' harmonic-node offset -> TuxGuitar P.H data mapping."""
    from video_to_tg.ocr.multi_rest import BothModeVisualFeatures
    from video_to_tg.ocr.observation_adapter import (
        TrackAssemblyConfig,
        assemble_multitrack_observations_to_score,
    )
    from video_to_tg.tg_io import read_tg, write_tg

    # 5/4 measure on Capo 4 track: beats 5 ('2 <9>', offset +7) and 6 ('3 <10>', offset +7) under PH -----|
    obs_ph = {
        "state": {"time": {"status": "observed", "value": "5/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "e", "status": "normal", "notes": [{"string": 3, "fret": 2}]},
                    {"start": 480, "duration": "e", "status": "normal", "notes": [{"string": 4, "fret": 3}]},
                    {"start": 960, "duration": "e", "status": "normal", "notes": [{"string": 4, "fret": 2}]},
                    {"start": 1440, "duration": "e", "status": "normal", "notes": [{"string": 4, "fret": 3}]},
                    {"start": 1920, "duration": "q", "status": "normal", "notes": [{"string": 4, "fret": 0}]},
                    {"start": 2880, "duration": "q", "status": "normal", "notes": [{"string": 3, "fret": 2}]},
                    {
                        "start": 3840,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": 4, "fret": 3}],
                        "notation_notes": [{"staff_position": 3, "effects": ["harm:natural"]}],
                    },
                ],
            }
        ],
        "relations": [],
    }
    score = assemble_multitrack_observations_to_score(
        tracks_items=[
            [
                MeasureOcrInput(
                    observation=obs_ph,
                    mode="both",
                    visual_both_features=BothModeVisualFeatures(
                        beat_dots=(False,) * 7,
                        tab_beat_count=7,
                        notation_stem_count=7,
                        has_right_notation_rest=False,
                        beat_dot_counts=(0,) * 7,
                        pinch_harmonic_spans=((5, 6),),
                        beat_harmonic_node_frets=(None, None, None, None, None, 9, 10),
                    ),
                )
            ]
        ],
        metadata=SongMetadata(title="Pinch Harmonic Test"),
        track_configs=[
            TrackAssemblyConfig(
                name="Guitar 2",
                tuning_midi=parse_tuning("standard"),
                capo=4,
            )
        ],
    )
    assert validate_score_for_tuxguitar(score) == []
    beats = score.tracks[0].measures[0].beats
    # Beats 0..4 have no harmonic
    assert all(b.notes[0].effects.harmonic is None for b in beats[:5])
    # Beats 5 and 6 shifted by Capo +4 (2->6, 3->7) and tagged P.H data=3 (+7 fret offset -> +19 semitones)
    assert beats[5].notes[0].fret == 6
    assert beats[5].notes[0].effects.harmonic is not None
    assert beats[5].notes[0].effects.harmonic.type == "P.H"
    assert beats[5].notes[0].effects.harmonic.data == 3
    assert beats[6].notes[0].fret == 7
    assert beats[6].notes[0].effects.harmonic is not None
    assert beats[6].notes[0].effects.harmonic.type == "P.H"
    assert beats[6].notes[0].effects.harmonic.data == 3

    tg_path = tmp_path / "ph_test.tg"
    write_tg(score, tg_path)
    rt = read_tg(tg_path)
    assert validate_score_for_tuxguitar(rt) == []
    assert rt.tracks[0].measures[0].beats[5].notes[0].effects.harmonic.type == "P.H"
    assert rt.tracks[0].measures[0].beats[5].notes[0].effects.harmonic.data == 3
    assert rt.tracks[0].measures[0].beats[6].notes[0].effects.harmonic.type == "P.H"
    assert rt.tracks[0].measures[0].beats[6].notes[0].effects.harmonic.data == 3


def test_empty_tab_single_digit_on_string_and_duplicate_slide_overflow() -> None:
    """Verify single un-parenthesized fret digits on a TAB string are not falsely marked empty,
    and overflowing identical same-fret duplicate slide beats are collapsed cleanly."""
    import cv2
    import numpy as np
    from video_to_tg.ocr.multi_rest import detect_is_empty_tab_in_both_crop

    # 1. Single un-parenthesized digit '2' centered on string 3 with white halo breaking the string line
    img = np.full((120, 140, 3), 255, dtype=np.uint8)
    tab_ys = [20.0, 35.0, 50.0, 65.0, 80.0, 95.0]
    for y in tab_ys:
        cv2.line(img, (0, int(y)), (139, int(y)), (180, 180, 180), 1)
    cv2.line(img, (10, 20), (10, 95), (20, 20, 20), 2)
    cv2.line(img, (128, 20), (128, 95), (20, 20, 20), 2)
    assert detect_is_empty_tab_in_both_crop(img, tab_ys, 15.0) is True

    img_single = img.copy()
    cv2.rectangle(img_single, (54, 42), (68, 58), (255, 255, 255), -1)
    cv2.putText(img_single, "2", (57, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 25, 25), 1)
    assert detect_is_empty_tab_in_both_crop(img_single, tab_ys, 15.0) is False

    # 2. 3/4 overflowing impossible same-fret duplicate slide (e + q + e + e(sl) + e(sl) + e = 3.5 > 3)
    obs_dup_slide = {
        "state": {"time": {"status": "observed", "value": "3/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "e", "status": "normal", "notes": [{"string": 3, "fret": 2, "effects": ["sl"]}]},
                    {"start": 480, "duration": "q", "status": "normal", "notes": [{"string": 3, "fret": 3}]},
                    {"start": 960, "duration": "e", "status": "normal", "notes": [{"string": 3, "fret": 3}]},
                    {"start": 1440, "duration": "e", "status": "normal", "notes": [{"string": 3, "fret": 3, "effects": ["sl"]}]},
                    {"start": 1920, "duration": "e", "status": "normal", "notes": [{"string": 3, "fret": 3, "effects": ["sl"]}]},
                    {"start": 2400, "duration": "e", "status": "normal", "notes": [{"string": 3, "fret": 5}]},
                ],
            }
        ],
        "relations": [],
    }
    score = assemble_observations_to_score(
        items=[MeasureOcrInput(observation=obs_dup_slide, mode="both")],
        metadata=SongMetadata(title="Duplicate Slide Overflow Test"),
        tuning_midi=parse_tuning("standard"),
    )
    assert validate_score_for_tuxguitar(score) == []
    beats = score.tracks[0].measures[0].beats
    assert [(b.duration.value, b.notes[0].fret, b.notes[0].effects.slide) for b in beats] == [
        (8, 2, True),
        (4, 3, False),
        (8, 3, False),
        (8, 3, True),
        (8, 5, False),
    ]


def test_both_mode_single_hollow_dotted_half_full_measure_collapse() -> None:
    """Verify a 3/4 single dotted-half chord with phantom leading 16th rest and duplicate beat
    collapses to a single full-bar dotted-half chord with its visually aligned downstroke."""
    from video_to_tg.ocr.multi_rest import BothModeVisualFeatures

    obs_34_phantom = {
        "state": {"time": {"status": "observed", "value": "3/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "s", "status": "rest", "notes": []},
                    {
                        "start": 240,
                        "duration": "q.",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": 9},
                            {"string": 2, "fret": 10},
                            {"string": 3, "fret": 11},
                            {"string": 4, "fret": 11},
                        ],
                    },
                    {
                        "start": 960,
                        "duration": "q.",
                        "status": "normal",
                        "notes": [
                            {"string": 1, "fret": None},
                            {"string": 2, "fret": 10},
                            {"string": 3, "fret": 11},
                            {"string": 4, "fret": 11},
                        ],
                    },
                ],
            }
        ],
        "relations": [],
    }
    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_34_phantom,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(True,),
                    tab_beat_count=1,
                    notation_stem_count=1,
                    has_right_notation_rest=False,
                    beat_dot_counts=(1,),
                    has_trailing_notation_rest=False,
                    beat_hollow_noteheads=(True,),
                    beat_stroke_directions=("down",),
                ),
            )
        ],
        metadata=SongMetadata(title="3/4 Single Hollow Dotted Half Collapse"),
        tuning_midi=parse_tuning("standard"),
    )
    assert validate_score_for_tuxguitar(score) == []
    beats = score.tracks[0].measures[0].beats
    assert len(beats) == 1
    assert not beats[0].is_rest
    assert beats[0].duration.value == 2 and beats[0].duration.dotted is True
    assert beats[0].stroke is not None and beats[0].stroke.direction == "down"
    assert [(n.string, n.fret) for n in beats[0].notes] == [(1, 9), (2, 10), (3, 11), (4, 11)]


def test_both_mode_dead_note_brushing_chord_recovery(tmp_path: Path) -> None:
    """Verify 'both'-mode dead-note ('X') brushing chords are recovered when VLM emits
    status='normal' events with string=None notes and OpenCV confirms 'X' glyphs per column."""
    from video_to_tg.ocr.multi_rest import BothModeVisualFeatures

    obs_brushing = {
        "state": {"time": {"status": "observed", "value": "2/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q", "status": "rest", "notes": []},
                    {
                        "start": 960,
                        "duration": "e",
                        "status": "normal",
                        "notes": [{"string": None, "fret": None} for _ in range(5)],
                    },
                    {
                        "start": 1440,
                        "duration": "s",
                        "status": "normal",
                        "notes": [{"string": None, "fret": None} for _ in range(5)],
                    },
                    {
                        "start": 1680,
                        "duration": "s",
                        "status": "normal",
                        "notes": [{"string": None, "fret": None} for _ in range(5)],
                    },
                ],
            }
        ],
        "relations": [],
    }
    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_brushing,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(False, False, False),
                    tab_beat_count=3,
                    notation_stem_count=3,
                    has_right_notation_rest=False,
                    beat_dead_note_strings=(
                        (1, 2, 3, 4, 5, 6),
                        (1, 2, 3, 4, 5, 6),
                        (1, 2, 3, 4, 5, 6),
                    ),
                ),
            )
        ],
        metadata=SongMetadata(title="Both Mode Brushing Recovery"),
        tuning_midi=parse_tuning("standard"),
    )
    assert validate_score_for_tuxguitar(score) == []
    beats = score.tracks[0].measures[0].beats
    assert len(beats) == 4
    assert beats[0].is_rest and beats[0].duration.value == 4
    for bi, exp_val in ((1, 8), (2, 16), (3, 16)):
        assert not beats[bi].is_rest
        assert beats[bi].duration.value == exp_val
        assert [(n.string, n.fret, n.effects.dead_note) for n in beats[bi].notes] == [
            (s, 0, True) for s in range(1, 7)
        ]

    tg_path = tmp_path / "brushing.tg"
    write_tg(score, tg_path)
    rt = read_tg(tg_path)
    assert validate_score_for_tuxguitar(rt) == []
    rt_beats = rt.tracks[0].measures[0].beats
    assert len(rt_beats) == 4
    assert all(n.effects.dead_note for bi in (1, 2, 3) for n in rt_beats[bi].notes)


def test_both_mode_overflow_strum_dead_note_rescue_and_trailing_rest_protection() -> None:
    """Verify:
    1. Overflowing 9-beat 3/4 strumming pattern (e,s,s,e,e,s,s,e + duplicate e at start=2880)
       drops the overflow beat, restores missing dead-note 'X', and rescues displaced frets
       (S4:12 -> S4:X + S5:12).
    2. A 3/4 half-note bar with a visually confirmed trailing rest preserves /2 + R/4 instead
       of stretching to /2. via start-tick delta repair.
    """
    from video_to_tg.ocr.multi_rest import BothModeVisualFeatures

    def _chord(s4_fret: object, include_s5: bool = True) -> list[dict[str, object]]:
        ns: list[dict[str, object]] = [{"string": 2, "fret": 15}, {"string": 3, "fret": 14}]
        if s4_fret is not None:
            ns.append({"string": 4, "fret": s4_fret})
        if include_s5:
            ns.append({"string": 5, "fret": 12})
        return ns

    obs_strum_overflow = {
        "state": {"time": {"status": "observed", "value": "3/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "e", "status": "normal", "notes": _chord("x")},
                    {"start": 480, "duration": "s", "status": "normal", "notes": _chord("x")},
                    {"start": 720, "duration": "s", "status": "normal", "notes": _chord(None)},
                    {"start": 960, "duration": "e", "status": "normal", "notes": _chord("x")},
                    {"start": 1440, "duration": "e", "status": "normal", "notes": _chord("x")},
                    {"start": 1920, "duration": "s", "status": "normal", "notes": _chord(12, include_s5=False)},
                    {"start": 2160, "duration": "s", "status": "normal", "notes": _chord("x")},
                    {"start": 2400, "duration": "e", "status": "normal", "notes": _chord("x")},
                    {"start": 2880, "duration": "e", "status": "normal", "notes": _chord("x")},
                ],
            }
        ],
        "relations": [],
    }
    obs_trailing_rest = {
        "state": {"time": {"status": "absent"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {
                        "start": 0,
                        "duration": "h",
                        "status": "normal",
                        "notes": [{"string": 2, "fret": 13, "effects": ["sod"]}],
                    }
                ],
            }
        ],
        "relations": [],
    }

    score = assemble_observations_to_score(
        items=[
            MeasureOcrInput(
                observation=obs_strum_overflow,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(False,) * 8,
                    tab_beat_count=8,
                    notation_stem_count=8,
                    has_right_notation_rest=False,
                    beat_dot_counts=(0,) * 8,
                    beat_dead_note_strings=((4,),) * 8,
                    beat_non_x_strings=((2, 3, 5),) * 8,
                ),
            ),
            MeasureOcrInput(
                observation=obs_trailing_rest,
                mode="both",
                visual_both_features=BothModeVisualFeatures(
                    beat_dots=(False,),
                    tab_beat_count=1,
                    notation_stem_count=1,
                    has_right_notation_rest=True,
                    beat_dot_counts=(0,),
                    has_trailing_notation_rest=True,
                    beat_hollow_noteheads=(True,),
                ),
            ),
        ],
        metadata=SongMetadata(title="Overflow Strum + Dead Note Rescue + Trailing Rest"),
        tuning_midi=parse_tuning("standard"),
    )
    assert validate_score_for_tuxguitar(score) == []

    # Bar 1: exact 8-beat strum pattern e,s,s,e,e,s,s,e and all 8 beats have [S2:15, S3:14, S4:X, S5:12]
    b1 = score.tracks[0].measures[0].beats
    assert [b.duration.value for b in b1] == [8, 16, 16, 8, 8, 16, 16, 8]
    assert all(not b.duration.dotted for b in b1)
    for b in b1:
        assert [(n.string, n.fret, n.effects.dead_note) for n in b.notes] == [
            (2, 15, False),
            (3, 14, False),
            (4, 0, True),
            (5, 12, False),
        ]

    # Bar 2: half note + trailing quarter rest (NOT stretched to dotted half)
    b2 = score.tracks[0].measures[1].beats
    assert len(b2) == 2
    assert not b2[0].is_rest and b2[0].duration.value == 2 and not b2[0].duration.dotted
    assert b2[1].is_rest and b2[1].duration.value == 4


def test_postprocess_pipeline_trace_and_disable_pass() -> None:
    """Verify MEASURE_PASSES trace_sink recording and disabled_passes A/B ablation."""
    from video_to_tg.ocr.both_features import BothModeVisualFeatures
    from video_to_tg.ocr.observation_adapter import (
        KNOWN_PASS_NAMES,
        MEASURE_PASSES,
        PassTraceEntry,
    )

    assert len(MEASURE_PASSES) == len(KNOWN_PASS_NAMES)
    assert "both_brushing_dead_notes" in KNOWN_PASS_NAMES

    obs = {
        "state": {"time": {"status": "observed", "value": "2/4"}},
        "voices": [
            {
                "voice": 0,
                "events": [
                    {"start": 0, "duration": "q", "status": "rest", "notes": []},
                    {
                        "start": 960,
                        "duration": "q",
                        "status": "normal",
                        "notes": [{"string": None, "fret": None} for _ in range(4)],
                    },
                ],
            }
        ],
        "relations": [],
    }
    feat = BothModeVisualFeatures(
        beat_dots=(False,),
        tab_beat_count=1,
        notation_stem_count=1,
        has_right_notation_rest=False,
        beat_dead_note_strings=((1, 2, 3, 4, 5, 6),),
    )

    traces: list[PassTraceEntry] = []
    score_on = assemble_observations_to_score(
        items=[MeasureOcrInput(observation=obs, mode="both", visual_both_features=feat)],
        metadata=SongMetadata(title="Trace On"),
        tuning_midi=parse_tuning("standard"),
        trace_sink=traces,
    )
    assert any(t.pass_name == "both_brushing_dead_notes" for t in traces)
    assert not score_on.tracks[0].measures[0].beats[1].is_rest

    traces_off: list[PassTraceEntry] = []
    score_off = assemble_observations_to_score(
        items=[MeasureOcrInput(observation=obs, mode="both", visual_both_features=feat)],
        metadata=SongMetadata(title="Trace Off"),
        tuning_midi=parse_tuning("standard"),
        disabled_passes={"both_brushing_dead_notes"},
        trace_sink=traces_off,
    )
    assert not any(t.pass_name == "both_brushing_dead_notes" for t in traces_off)
    assert score_off.tracks[0].measures[0].beats[1].is_rest










