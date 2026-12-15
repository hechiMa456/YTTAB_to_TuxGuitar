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
