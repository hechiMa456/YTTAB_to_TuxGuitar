"""Pure-Python TuxGuitar 2.0 (.tg) native writer (ZIP + version.txt + content.xml).

Strictly adheres to helge17/tuxguitar TGSongWriterImpl.java / TGSongReaderImpl.java:
- ZIP contains ONLY two files: ``version.txt`` and ``content.xml``.
- First beat starts at ``preciseStart = 2882880`` (TGDuration.getPreciseStartingPoint()).
- Supports multi-track, native Chord, Marker, time signature / tempo changes, repeats,
  tuplets, ties, and all TuxGuitar 2.0 note effects.
"""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from video_to_tg.ir.schema import (
    BeatIR,
    ChannelIR,
    DurationIR,
    MeasureHeaderIR,
    NoteIR,
    ScoreIR,
    TrackIR,
)
from video_to_tg.tg_io.constants import (
    CONTENT_FILE_NAME,
    MAX_VOICES,
    PRECISE_STARTING_POINT,
    TG_APP_MAJOR,
    TG_APP_MINOR,
    TG_APP_REVISION,
    VERSION_FILE_NAME,
    VERSION_TEXT,
    WHOLE_PRECISE_DURATION,
)
from video_to_tg.tg_io.validator import (
    duration_to_precise,
    measure_precise_length,
    sanitize_score_for_tuxguitar,
)


def _sub(parent: ET.Element, tag: str, text: str | None = None, **attrs: str) -> ET.Element:
    elem = ET.SubElement(parent, tag, attrs)
    if text is not None:
        elem.text = text
    return elem


def _write_channel(parent: ET.Element, ch: ChannelIR) -> None:
    node = _sub(parent, "TGChannel")
    _sub(node, "id", str(ch.id))
    _sub(node, "bank", str(ch.bank))
    _sub(node, "program", str(ch.program))
    _sub(node, "volume", str(ch.volume))
    _sub(node, "balance", str(ch.balance))
    _sub(node, "chorus", str(ch.chorus))
    _sub(node, "reverb", str(ch.reverb))
    _sub(node, "phaser", str(ch.phaser))
    _sub(node, "tremolo", str(ch.tremolo))
    _sub(node, "name", ch.name)
    for k, v in ch.parameters.items():
        _sub(node, "TGChannelParameter", key=str(k), value=str(v))


def _write_measure_header(parent: ET.Element, header: MeasureHeaderIR) -> None:
    node = _sub(parent, "TGMeasureHeader")
    _sub(
        node,
        "timeSignature",
        numerator=str(header.time_signature.numerator),
        denominator=str(header.time_signature.denominator),
    )

    tempo_attrs: dict[str, str] = {}
    if header.tempo.base != 4:
        tempo_attrs["base"] = str(header.tempo.base)
    if header.tempo.dotted:
        tempo_attrs["dotted"] = "true"
    bpm_int = max(20, min(400, round(header.tempo.bpm)))
    _sub(node, "tempo", str(bpm_int), **tempo_attrs)

    if header.repeat_open:
        _sub(node, "repeatOpen")
    if header.repeat_close > 0:
        _sub(node, "repeatClose", str(header.repeat_close))
    if header.repeat_alternatives:
        alt_node = _sub(node, "repeatAlternative")
        for alt in sorted(set(header.repeat_alternatives)):
            if 1 <= alt <= 8:
                _sub(alt_node, "alternative", str(alt))
    if header.marker is not None:
        r, g, b = header.marker.color
        _sub(node, "marker", header.marker.title, R=str(r), G=str(g), B=str(b))
    if header.triplet_feel != "none":
        _sub(node, "tripletFeel", header.triplet_feel)
    if header.line_break:
        _sub(node, "lineBreak")


def _write_note(
    parent: ET.Element,
    note: NoteIR,
    prev_velocity: int | None,
    include_let_ring: bool = True,
) -> None:
    attrs: dict[str, str] = {
        "value": str(note.fret),
        "string": str(note.string),
    }
    if note.tied:
        attrs["tiedNote"] = "true"
    if prev_velocity is None or prev_velocity != note.velocity:
        attrs["velocity"] = str(note.velocity)

    node = _sub(parent, "note", **attrs)
    eff = note.effects
    if eff.vibrato:
        _sub(node, "vibrato")
    if eff.dead_note:
        _sub(node, "deadNote")
    if eff.slide:
        _sub(node, "slide")
    if eff.hammer:
        _sub(node, "hammer")
    if eff.ghost_note:
        _sub(node, "ghostNote")
    if eff.accentuated:
        _sub(node, "accentuatedNote")
    if eff.heavy_accentuated:
        _sub(node, "heavyAccentuatedNote")
    if eff.palm_mute:
        _sub(node, "palmMute")
    if eff.staccato:
        _sub(node, "staccato")
    if eff.tapping:
        _sub(node, "tapping")
    if eff.slapping:
        _sub(node, "slapping")
    if eff.popping:
        _sub(node, "popping")
    if eff.fade_in:
        _sub(node, "fadeIn")
    if eff.let_ring and include_let_ring:
        _sub(node, "letRing")
    if eff.bend:
        bend_node = _sub(node, "bend")
        for pt in eff.bend:
            _sub(bend_node, "point", position=str(pt.position), value=str(pt.value))
    if eff.tremolo_bar:
        tb_node = _sub(node, "tremoloBar")
        for pt in eff.tremolo_bar:
            _sub(tb_node, "point", position=str(pt.position), value=str(pt.value))
    if eff.harmonic is not None:
        _sub(node, "harmonic", type=eff.harmonic.type, data=str(eff.harmonic.data))
    if eff.grace is not None:
        g = eff.grace
        _sub(
            node,
            "grace",
            fret=str(g.fret),
            duration=str(g.duration),
            dynamic=str(g.dynamic),
            transition=g.transition,
            onBeat="true" if g.on_beat else "false",
            dead="true" if g.dead else "false",
        )
    if eff.trill is not None:
        _sub(node, "trill", fret=str(eff.trill.fret), duration=str(eff.trill.duration))
    if eff.tremolo_picking is not None:
        _sub(node, "tremoloPicking", duration=str(eff.tremolo_picking))
    if eff.alt_enharmonic:
        _sub(node, "alternativeEnharmonic")


def _write_beat(
    parent: ET.Element,
    beat: BeatIR,
    precise_start: int,
    num_strings: int,
    include_let_ring: bool = True,
) -> None:
    node = _sub(parent, "TGBeat")
    _sub(node, "preciseStart", str(precise_start))

    if beat.stroke is not None and beat.stroke.direction != "none":
        _sub(
            node,
            "stroke",
            direction=beat.stroke.direction,
            value=str(beat.stroke.value),
        )
    if beat.pick_stroke != "none":
        _sub(node, "pickStroke", beat.pick_stroke)
    if beat.chord is not None:
        chord_node = _sub(node, "chord")
        _sub(chord_node, "name", beat.chord.name)
        _sub(chord_node, "firstFret", str(beat.chord.first_fret))
        # Ensure exact number of <string> tags matching the track's string count
        chord_strings = list(beat.chord.strings[:num_strings])
        while len(chord_strings) < num_strings:
            chord_strings.append(None)
        for fret in chord_strings:
            if fret is not None and fret >= 0:
                _sub(chord_node, "string", str(fret))
            else:
                _sub(chord_node, "string")
    if beat.text:
        _sub(node, "text", beat.text)

    # Voice 0 (primary voice)
    v0_attrs: dict[str, str] = {}
    effective_notes = [] if beat.is_rest else beat.notes
    if not effective_notes:
        v0_attrs["empty"] = "false"  # explicit rest in TuxGuitar 2.0
    if beat.voice_direction != "none":
        v0_attrs["direction"] = beat.voice_direction
    v0 = _sub(node, "voice", **v0_attrs)

    dur = beat.duration
    dur_attrs: dict[str, str] = {"value": str(dur.value)}
    if dur.dotted:
        dur_attrs["dotted"] = "dotted"
    elif dur.double_dotted:
        dur_attrs["dotted"] = "doubleDotted"
    dur_node = _sub(v0, "duration", **dur_attrs)
    if dur.tuplet_enters != 1 or dur.tuplet_times != 1:
        _sub(
            dur_node,
            "divisionType",
            enters=str(dur.tuplet_enters),
            times=str(dur.tuplet_times),
        )

    prev_vel: int | None = None
    for note in effective_notes:
        _write_note(v0, note, prev_vel, include_let_ring=include_let_ring)
        prev_vel = note.velocity

    # Remaining unused voices (TuxGuitar writes MAX_VOICES = 2 voices per beat)
    for _ in range(1, MAX_VOICES):
        v_empty = _sub(node, "voice", empty="true")
        _sub(v_empty, "duration", value="4")


def _write_track(
    parent: ET.Element,
    track: TrackIR,
    headers: list[MeasureHeaderIR],
    measure_starts: list[int],
    include_let_ring: bool = True,
) -> None:
    track_attrs: dict[str, str] = {}
    if not track.is_percussion:
        track_attrs["maxFret"] = str(track.max_fret)
    node = _sub(parent, "TGTrack", **track_attrs)

    _sub(node, "name", track.name)
    if track.mute:
        _sub(node, "soloMute", "mute")
    elif track.solo:
        _sub(node, "soloMute", "solo")
    _sub(node, "channelId", str(track.channel_id))
    if track.capo != 0:
        _sub(node, "offset", str(track.capo))
    r, g, b = track.color
    _sub(node, "color", R=str(r), G=str(g), B=str(b))
    for midi_pitch in track.strings:
        _sub(node, "TGString", str(midi_pitch))
    _sub(node, "TGLyric", track.lyrics, **{"from": str(track.lyrics_from)})

    num_strings = max(1, len(track.strings))
    prev_clef: str | None = None
    prev_key: int | None = None

    for idx, header in enumerate(headers):
        m_node = _sub(node, "TGMeasure")
        m_ir = track.measures[idx] if idx < len(track.measures) else None
        clef = m_ir.clef if m_ir is not None else "treble"
        key_sig = m_ir.key_signature if m_ir is not None else 0

        if prev_clef is None or prev_clef != clef:
            _sub(m_node, "clef", clef)
            prev_clef = clef
        if prev_key is None or prev_key != key_sig:
            _sub(m_node, "keySignature", str(key_sig))
            prev_key = key_sig

        m_start = measure_starts[idx]
        m_len = measure_precise_length(header)
        beats = m_ir.beats if (m_ir is not None and m_ir.beats) else []

        if not beats:
            # Emit a single rest beat so the measure is always structurally valid
            rest_beat = BeatIR(duration=DurationIR(value=1), is_rest=True)
            _write_beat(m_node, rest_beat, m_start, num_strings, include_let_ring=include_let_ring)
            continue

        cur_precise = m_start
        m_end = m_start + m_len
        for beat in beats:
            # Clamp inside measure to guarantee valid monotonic preciseStart
            beat_start = min(cur_precise, m_end - 1)
            _write_beat(m_node, beat, beat_start, num_strings, include_let_ring=include_let_ring)
            cur_precise += duration_to_precise(beat.duration)


def build_content_xml(
    score: ScoreIR,
    sanitize: bool = True,
    include_let_ring: bool = True,
) -> bytes:
    """Serialize *score* into TuxGuitar 2.0 ``content.xml`` UTF-8 bytes.

    When *sanitize* is True (default), automatically fits every measure's voice duration to its
    time signature and removes any orphaned tied-note flags so TuxGuitar 2.0 opens the file with
    zero measure validation errors.
    """
    if not score.measure_headers:
        raise ValueError("ScoreIR must contain at least one MeasureHeaderIR")
    if not score.tracks:
        raise ValueError("ScoreIR must contain at least one TrackIR")

    if sanitize:
        score = sanitize_score_for_tuxguitar(score)

    root = ET.Element("TuxGuitarFile")
    _sub(
        root,
        "TGVersion",
        major=str(TG_APP_MAJOR),
        minor=str(TG_APP_MINOR),
        revision=str(TG_APP_REVISION),
    )

    song = _sub(root, "TGSong")
    md = score.metadata
    _sub(song, "name", md.title)
    _sub(song, "artist", md.artist)
    _sub(song, "album", md.album)
    _sub(song, "author", md.author)
    _sub(song, "date", md.date)
    _sub(song, "copyright", md.copyright)
    _sub(song, "writer", md.writer)
    _sub(song, "transcriber", md.transcriber)
    _sub(song, "comments", md.comments)

    channels = score.channels if score.channels else [ChannelIR()]
    for ch in channels:
        _write_channel(song, ch)

    measure_starts: list[int] = []
    acc = PRECISE_STARTING_POINT
    for header in score.measure_headers:
        _write_measure_header(song, header)
        measure_starts.append(acc)
        acc += measure_precise_length(header)

    for track in score.tracks:
        _write_track(
            song,
            track,
            score.measure_headers,
            measure_starts,
            include_let_ring=include_let_ring,
        )

    xml_body = ET.tostring(root, encoding="utf-8", xml_declaration=False)
    header_bytes = b'<?xml version="1.0" encoding="UTF-8" standalone="no"?>'
    return header_bytes + xml_body


def write_tg_bytes(score: ScoreIR, include_let_ring: bool = True) -> bytes:
    """Serialize *score* into in-memory TuxGuitar 2.0 ``.tg`` archive bytes."""
    content_xml = build_content_xml(score, include_let_ring=include_let_ring)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(VERSION_FILE_NAME, VERSION_TEXT.encode("utf-8"))
        zf.writestr(CONTENT_FILE_NAME, content_xml)
    return buf.getvalue()


def write_tg(score: ScoreIR, output_path: str | Path, include_let_ring: bool = True) -> Path:
    """Write *score* to a TuxGuitar 2.0 ``.tg`` file on disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(write_tg_bytes(score, include_let_ring=include_let_ring))
    return out
