"""Comprehensive TuxGuitar 2.0 (.tg) writer/reader round-trip & real TuxGuitar JRE tests."""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from video_to_tg.cli import app
from video_to_tg.ir import (
    BeatIR,
    BendPointIR,
    ChannelIR,
    DurationIR,
    GraceNoteIR,
    HarmonicIR,
    MarkerIR,
    MeasureHeaderIR,
    NoteEffectIR,
    NoteIR,
    ScoreIR,
    SongMetadata,
    StrokeIR,
    TempoIR,
    TimeSignatureIR,
    TrackIR,
    TrackMeasureIR,
    TrillIR,
    parse_tuning,
)
from video_to_tg.tg_io import (
    CONTENT_FILE_NAME,
    PRECISE_STARTING_POINT,
    VERSION_FILE_NAME,
    VERSION_TEXT,
    build_chord_ir,
    read_tg,
    read_tg_bytes,
    write_tg,
    write_tg_bytes,
)

TUXGUITAR_HOME = Path(r"C:\Program Files\tuxguitar")


def _build_rich_sample_score() -> ScoreIR:
    """Build a multi-measure ScoreIR exercising chords, markers, tuplets, ties, and all techniques."""
    headers = [
        MeasureHeaderIR(
            number=1,
            time_signature=TimeSignatureIR(numerator=4, denominator=4),
            tempo=TempoIR(bpm=128.0),
            marker=MarkerIR(title="Intro", color=(255, 64, 0)),
        ),
        MeasureHeaderIR(
            number=2,
            time_signature=TimeSignatureIR(numerator=3, denominator=4),
            tempo=TempoIR(bpm=140.0),
            repeat_open=True,
            triplet_feel="eighth",
        ),
        MeasureHeaderIR(
            number=3,
            time_signature=TimeSignatureIR(numerator=6, denominator=8),
            tempo=TempoIR(bpm=140.0),
            repeat_close=1,
            repeat_alternatives=[1, 2],
            marker=MarkerIR(title="Chorus", color=(0, 128, 255)),
            line_break=True,
        ),
    ]

    m1 = TrackMeasureIR(
        clef="treble",
        key_signature=1,  # G major (1 sharp)
        beats=[
            BeatIR(
                duration=DurationIR(value=4),
                chord=build_chord_ir("Em"),
                text="Let ring",
                stroke=StrokeIR(direction="down", value=16),
                pick_stroke="down",
                notes=[
                    NoteIR(
                        string=6,
                        fret=0,
                        effects=NoteEffectIR(palm_mute=True, let_ring=True),
                    ),
                    NoteIR(
                        string=5,
                        fret=2,
                        effects=NoteEffectIR(hammer=True),
                    ),
                ],
            ),
            BeatIR(
                duration=DurationIR(value=4, dotted=True),
                notes=[
                    NoteIR(
                        string=5,
                        fret=4,
                        effects=NoteEffectIR(
                            slide=True,
                            bend=[
                                BendPointIR(position=0, value=0),
                                BendPointIR(position=6, value=4),
                                BendPointIR(position=12, value=4),
                            ],
                        ),
                    )
                ],
            ),
            BeatIR(
                duration=DurationIR(value=8),
                notes=[
                    NoteIR(
                        string=5,
                        fret=4,
                        tied=True,
                        effects=NoteEffectIR(vibrato=True),
                    )
                ],
            ),
            BeatIR(
                duration=DurationIR(value=4),
                is_rest=True,
            ),
        ],
    )

    # Measure 2: 8th-note triplet + dead note + harmonic + grace + trill
    m2 = TrackMeasureIR(
        clef="treble",
        key_signature=1,
        beats=[
            BeatIR(
                duration=DurationIR(value=8, tuplet_enters=3, tuplet_times=2),
                chord=build_chord_ir("Am7"),
                notes=[NoteIR(string=3, fret=5, effects=NoteEffectIR(dead_note=True))],
            ),
            BeatIR(
                duration=DurationIR(value=8, tuplet_enters=3, tuplet_times=2),
                notes=[
                    NoteIR(
                        string=2,
                        fret=12,
                        effects=NoteEffectIR(harmonic=HarmonicIR(type="N.H", data=0)),
                    )
                ],
            ),
            BeatIR(
                duration=DurationIR(value=8, tuplet_enters=3, tuplet_times=2),
                notes=[
                    NoteIR(
                        string=1,
                        fret=15,
                        effects=NoteEffectIR(
                            grace=GraceNoteIR(fret=14, duration=32, transition="hammer"),
                            trill=TrillIR(fret=17, duration=16),
                        ),
                    )
                ],
            ),
            BeatIR(
                duration=DurationIR(value=2),
                notes=[
                    NoteIR(
                        string=1,
                        fret=12,
                        velocity=111,
                        effects=NoteEffectIR(tremolo_picking=16, accentuated=True),
                    )
                ],
            ),
        ],
    )

    # Measure 3: empty measure (must auto-emit a valid rest beat)
    m3 = TrackMeasureIR(clef="treble", key_signature=0, beats=[])

    return ScoreIR(
        metadata=SongMetadata(
            title="Roundtrip Verification Etude",
            artist="video-to-tg",
            album="Unit Tests",
            transcriber="video-to-tg",
        ),
        channels=[
            ChannelIR(id=1, bank=0, program=29, name="Overdriven Guitar"),
            ChannelIR(id=2, bank=0, program=33, name="Electric Bass"),
        ],
        measure_headers=headers,
        tracks=[
            TrackIR(
                name="Lead Guitar",
                channel_id=1,
                strings=parse_tuning("drop-d"),
                capo=2,
                max_fret=24,
                color=(220, 40, 40),
                measures=[m1, m2, m3],
            ),
            TrackIR(
                name="Bass",
                channel_id=2,
                strings=parse_tuning("bass_4"),
                color=(40, 120, 220),
                measures=[
                    TrackMeasureIR(
                        clef="bass",
                        beats=[
                            BeatIR(
                                duration=DurationIR(value=1),
                                notes=[NoteIR(string=4, fret=0)],
                            )
                        ],
                    ),
                    TrackMeasureIR(clef="bass", beats=[]),
                    TrackMeasureIR(clef="bass", beats=[]),
                ],
            ),
        ],
    )


def test_tg_zip_invariants_and_python_roundtrip() -> None:
    score = _build_rich_sample_score()
    raw = write_tg_bytes(score)

    # 1. Verify strict 2-entry TuxGuitar 2.0 ZIP structure
    import io

    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        assert zf.namelist() == [VERSION_FILE_NAME, CONTENT_FILE_NAME]
        assert zf.read(VERSION_FILE_NAME).decode("utf-8") == VERSION_TEXT
        xml_text = zf.read(CONTENT_FILE_NAME).decode("utf-8")
        assert f"<preciseStart>{PRECISE_STARTING_POINT}</preciseStart>" in xml_text

    # 2. Verify Python reader round-trip fidelity
    parsed = read_tg_bytes(raw)
    assert parsed.metadata.title == score.metadata.title
    assert parsed.metadata.artist == score.metadata.artist
    assert len(parsed.channels) == 2
    assert len(parsed.measure_headers) == 3
    assert parsed.measure_headers[0].marker is not None
    assert parsed.measure_headers[0].marker.title == "Intro"
    assert parsed.measure_headers[1].time_signature.numerator == 3
    assert parsed.measure_headers[1].tempo.bpm == 140.0
    assert parsed.measure_headers[1].repeat_open is True
    assert parsed.measure_headers[2].repeat_close == 1
    assert parsed.measure_headers[2].repeat_alternatives == [1, 2]
    assert parsed.measure_headers[2].line_break is True

    assert len(parsed.tracks) == 2
    lead = parsed.tracks[0]
    assert lead.strings == parse_tuning("drop-d")
    assert lead.capo == 2

    b0 = lead.measures[0].beats[0]
    assert b0.chord is not None and b0.chord.name == "Em"
    assert b0.chord.strings == [0, 0, 0, 2, 2, 0]
    assert b0.text == "Let ring"
    assert b0.stroke is not None and b0.stroke.direction == "down"
    assert b0.pick_stroke == "down"
    assert b0.notes[0].effects.palm_mute is True
    assert b0.notes[0].effects.let_ring is True
    assert b0.notes[1].effects.hammer is True

    b1 = lead.measures[0].beats[1]
    assert b1.duration.dotted is True
    assert b1.notes[0].effects.slide is True
    assert b1.notes[0].effects.bend is not None
    assert len(b1.notes[0].effects.bend) == 3

    b2 = lead.measures[0].beats[2]
    assert b2.notes[0].tied is True
    assert b2.notes[0].effects.vibrato is True

    b3 = lead.measures[0].beats[3]
    assert b3.is_rest is True

    # Measure 2: triplet + special effects
    t0 = lead.measures[1].beats[0]
    assert t0.duration.tuplet_enters == 3 and t0.duration.tuplet_times == 2
    assert t0.chord is not None and t0.chord.name == "Am7"
    assert t0.notes[0].effects.dead_note is True
    assert lead.measures[1].beats[1].notes[0].effects.harmonic is not None
    assert lead.measures[1].beats[2].notes[0].effects.grace is not None
    assert lead.measures[1].beats[2].notes[0].effects.trill is not None
    assert lead.measures[1].beats[3].notes[0].effects.tremolo_picking == 16


@pytest.mark.skipif(
    not (TUXGUITAR_HOME / "share" / "demo-songs" / "tuxguitar.tg").exists(),
    reason="Local TuxGuitar installation not found",
)
def test_read_and_rewrite_official_tuxguitar_samples(tmp_path: Path) -> None:
    for sample in [
        TUXGUITAR_HOME / "share" / "demo-songs" / "tuxguitar.tg",
        TUXGUITAR_HOME / "share" / "templates" / "template-default.tg",
    ]:
        ir = read_tg(sample)
        assert len(ir.measure_headers) >= 1
        assert len(ir.tracks) >= 1
        out = write_tg(ir, tmp_path / sample.name)
        ir2 = read_tg(out)
        assert len(ir2.measure_headers) == len(ir.measure_headers)
        assert len(ir2.tracks) == len(ir.tracks)


@pytest.mark.skipif(
    not (TUXGUITAR_HOME / "jre" / "bin" / "java.exe").exists()
    or __import__("shutil").which("javac") is None,
    reason="Local TuxGuitar JRE or javac not found",
)
def test_real_tuxguitar_2_0_reader_accepts_generated_tg(tmp_path: Path) -> None:
    """Compile & invoke TuxGuitar 2.0's own Java TGSongReaderImpl against generated .tg."""
    score = _build_rich_sample_score()
    tg_path = write_tg(score, tmp_path / "verify_real_tg.tg")

    java_src = tmp_path / "VerifyTg.java"
    java_src.write_text(
        """
import java.io.FileInputStream;
import app.tuxguitar.io.base.TGSongReaderHandle;
import app.tuxguitar.io.tg.TGFileFormatDetectorImpl;
import app.tuxguitar.io.tg.TGSongReaderImpl;
import app.tuxguitar.song.factory.TGFactory;
import app.tuxguitar.song.models.TGSong;
import app.tuxguitar.song.models.TGTrack;
import app.tuxguitar.song.models.TGBeat;

public class VerifyTg {
    public static void main(String[] args) throws Exception {
        String path = args[0];
        TGFileFormatDetectorImpl detector = new TGFileFormatDetectorImpl();
        try (FileInputStream fis = new FileInputStream(path)) {
            if (detector.getFileFormat(fis) == null) {
                throw new RuntimeException("TGFileFormatDetectorImpl returned null!");
            }
        }
        TGSongReaderImpl reader = new TGSongReaderImpl();
        TGSongReaderHandle handle = new TGSongReaderHandle();
        handle.setFactory(new TGFactory());
        try (FileInputStream fis = new FileInputStream(path)) {
            handle.setInputStream(fis);
            reader.read(handle);
        }
        TGSong song = handle.getSong();
        TGTrack lead = song.getTrack(0);
        TGBeat firstBeat = lead.getMeasure(0).getBeat(0);
        System.out.println(
            "OK|" + song.getName()
            + "|headers=" + song.countMeasureHeaders()
            + "|tracks=" + song.countTracks()
            + "|marker0=" + song.getMeasureHeader(0).getMarker().getTitle()
            + "|chord0=" + firstBeat.getChord().getName()
            + "|capo=" + lead.getOffset()
        );
    }
}
""",
        encoding="utf-8",
    )

    cp = ";".join(
        str(TUXGUITAR_HOME / "lib" / jar)
        for jar in ("tuxguitar-lib.jar", "commons-compress.jar", "commons-io.jar")
    )
    comp = subprocess.run(
        ["javac", "-cp", cp, str(java_src)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert comp.returncode == 0, f"javac failed:\n{comp.stderr}"
    proc = subprocess.run(
        [
            str(TUXGUITAR_HOME / "jre" / "bin" / "java.exe"),
            "-cp",
            f"{tmp_path};{cp}",
            "VerifyTg",
            str(tg_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"TuxGuitar Java reader failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "OK|Roundtrip Verification Etude|headers=3|tracks=2|marker0=Intro|chord0=Em|capo=2" in proc.stdout


@pytest.mark.skipif(
    not Path(r"C:\SoloDev\tg-to-video\dist\parser\tgToScore.js").exists()
    or __import__("shutil").which("node") is None,
    reason="Sibling tg-to-video build or node not found",
)
def test_tg_to_video_parser_accepts_generated_tg(tmp_path: Path) -> None:
    """Verify sibling tg-to-video (alphaTab) parses our generated TuxGuitar 2.0 .tg cleanly."""
    score = _build_rich_sample_score()
    # Note: tg-to-video's tgToScore.ts accesses note.stringTuning before beat.addNote() on <trill>,
    # so omit trill here while verifying all other TuxGuitar 2.0 features (chords, markers, bends, tuplets, etc.)
    score.tracks[0].measures[1].beats[2].notes[0].effects.trill = None
    tg_path = write_tg(score, tmp_path / "verify_tg_to_video.tg")

    script = (
        "import fs from 'node:fs';"
        "import { pathToFileURL } from 'node:url';"
        "const mod = await import(pathToFileURL(process.argv[1]).href);"
        "const buf = fs.readFileSync(process.argv[2]);"
        "const s = mod.parseTgBufferToScore(buf);"
        "console.log(JSON.stringify({"
        "  title: s.title,"
        "  tracks: s.tracks.length,"
        "  bars: s.masterBars.length,"
        "  section0: s.masterBars[0].section?.text,"
        "  capo0: s.tracks[0].staves[0].capo,"
        "  bar0Beats: s.tracks[0].staves[0].bars[0].voices[0].beats.length,"
        "}));"
    )
    proc = subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            script,
            r"C:\SoloDev\tg-to-video\dist\parser\tgToScore.js",
            str(tg_path),
        ],
        cwd=r"C:\SoloDev\tg-to-video",
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"tg-to-video parse failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    import json

    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info["title"] == "Roundtrip Verification Etude"
    assert info["tracks"] == 2
    assert info["bars"] == 3
    assert info["section0"] == "Intro"
    assert info["capo0"] == 2
    assert info["bar0Beats"] == 4


def test_xml_tag_ordering_and_precise_start_progression() -> None:
    """Verify exact XML sibling tag order and preciseStart math matching TGSongReaderImpl.java."""
    import xml.etree.ElementTree as ET
    from video_to_tg.tg_io import WHOLE_PRECISE_DURATION, build_content_xml

    score = _build_rich_sample_score()
    root = ET.fromstring(build_content_xml(score))
    song = root.find("TGSong")
    assert song is not None

    # First 9 children of TGSong must be the exact metadata tags in order
    child_tags = [c.tag for c in list(song)[:9]]
    assert child_tags == [
        "name",
        "artist",
        "album",
        "author",
        "date",
        "copyright",
        "writer",
        "transcriber",
        "comments",
    ]

    # Check preciseStart of Measure 1 Beat 0, Measure 2 Beat 0 (after 4/4), Measure 3 Beat 0 (after 3/4)
    lead = song.findall("TGTrack")[0]
    measures = lead.findall("TGMeasure")
    assert len(measures) == 3
    m1_ps = int(measures[0].findall("TGBeat")[0].findtext("preciseStart", "0"))
    m2_ps = int(measures[1].findall("TGBeat")[0].findtext("preciseStart", "0"))
    m3_ps = int(measures[2].findall("TGBeat")[0].findtext("preciseStart", "0"))
    assert m1_ps == PRECISE_STARTING_POINT
    assert m2_ps == PRECISE_STARTING_POINT + WHOLE_PRECISE_DURATION  # 4/4
    assert m3_ps == PRECISE_STARTING_POINT + WHOLE_PRECISE_DURATION + (WHOLE_PRECISE_DURATION * 3) // 4  # +3/4


def test_cli_from_ir_generates_tg(tmp_path: Path) -> None:
    score = _build_rich_sample_score()
    ir_path = score.save_json(tmp_path / "sample_ir.json")
    out_tg = tmp_path / "regen.tg"

    runner = CliRunner()
    res = runner.invoke(app, ["--from-ir", str(ir_path), "-o", str(out_tg)])
    assert res.exit_code == 0, res.output
    assert out_tg.exists()
    parsed = read_tg(out_tg)
    assert parsed.metadata.title == score.metadata.title
    from video_to_tg.tg_io import validate_score_for_tuxguitar

    assert validate_score_for_tuxguitar(parsed) == []


def test_tuxguitar_validator_fixes_too_long_too_short_and_invalid_ties(tmp_path: Path) -> None:
    """Ensure writer auto-sanitizes all TuxGuitar Measure errors (too long, too short, bad ties)."""
    from video_to_tg.tg_io import validate_score_for_tuxguitar

    # Deliberately construct a score with:
    # - Bar 1 (4/4): 5 quarter notes (TOO LONG!) + invalid tied note on beat 0
    # - Bar 2 (4/4): 2 quarter notes (TOO SHORT!) + valid tie from bar 1? no, mismatch fret
    # - Bar 3 (3/4): empty measure (must pad with dotted half rest, NOT whole rest!)
    # - Bar 4 (4/4): valid tie (S1:F7 -> S1:F7) + invalid tie after dead note (S2:X -> S2:F5 tied)
    bad_score = ScoreIR(
        measure_headers=[
            MeasureHeaderIR(number=1, time_signature=TimeSignatureIR(numerator=4, denominator=4)),
            MeasureHeaderIR(number=2, time_signature=TimeSignatureIR(numerator=4, denominator=4)),
            MeasureHeaderIR(number=3, time_signature=TimeSignatureIR(numerator=3, denominator=4)),
            MeasureHeaderIR(number=4, time_signature=TimeSignatureIR(numerator=4, denominator=4)),
        ],
        tracks=[
            TrackIR(
                measures=[
                    TrackMeasureIR(
                        beats=[
                            BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=5, tied=True)]),
                            BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=7)]),
                            BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=8)]),
                            BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=10)]),
                            BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=12)]),
                        ]
                    ),
                    TrackMeasureIR(
                        beats=[
                            BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=9, tied=True)]),
                            BeatIR(duration=DurationIR(value=4), notes=[NoteIR(string=1, fret=7)]),
                        ]
                    ),
                    TrackMeasureIR(beats=[]),
                    TrackMeasureIR(
                        beats=[
                            BeatIR(
                                duration=DurationIR(value=4),
                                notes=[
                                    NoteIR(string=1, fret=7),
                                    NoteIR(string=2, fret=0, effects=NoteEffectIR(dead_note=True)),
                                ],
                            ),
                            BeatIR(
                                duration=DurationIR(value=4),
                                notes=[
                                    NoteIR(string=1, fret=7, tied=True),  # VALID tie!
                                    NoteIR(string=2, fret=5, tied=True),  # INVALID tie after dead note!
                                ],
                            ),
                            BeatIR(duration=DurationIR(value=2), is_rest=True),
                        ]
                    ),
                ]
            )
        ],
    )

    assert len(validate_score_for_tuxguitar(bad_score)) >= 4
    tg_path = write_tg(bad_score, tmp_path / "sanitized.tg")
    parsed = read_tg(tg_path)
    assert validate_score_for_tuxguitar(parsed) == []
    # Valid tie in bar 4 beat 2 S1:F7 must be preserved!
    b4_notes = {n.string: n for n in parsed.tracks[0].measures[3].beats[1].notes}
    assert b4_notes[1].tied is True
    # Invalid tie in bar 4 beat 2 S2:F5 must be cleared!
    assert b4_notes[2].tied is False
