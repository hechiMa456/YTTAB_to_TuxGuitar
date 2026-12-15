"""Pure-Python TuxGuitar 2.0 (.tg) native reader for round-trip validation and editing."""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import cast

from video_to_tg.ir.schema import (
    BeatIR,
    BendPointIR,
    ChannelIR,
    ChordIR,
    ClefName,
    DurationIR,
    DurationValue,
    GraceNoteIR,
    GraceTransitionName,
    HarmonicIR,
    HarmonicTypeName,
    MarkerIR,
    MeasureHeaderIR,
    NoteEffectIR,
    NoteIR,
    ScoreIR,
    SongMetadata,
    StrokeDirection,
    StrokeIR,
    TempoIR,
    TimeSignatureIR,
    TrackIR,
    TrackMeasureIR,
    TrillIR,
    TripletFeelName,
)
from video_to_tg.tg_io.constants import (
    CONTENT_FILE_NAME,
    DEFAULT_VELOCITY,
    PRECISE_STARTING_POINT,
    VERSION_FILE_NAME,
    VERSION_TEXT,
    WHOLE_PRECISE_DURATION,
)


def _text(parent: ET.Element, tag: str, default: str = "") -> str:
    elem = parent.find(tag)
    if elem is None or elem.text is None:
        return default
    return elem.text


def _int(parent: ET.Element, tag: str, default: int = 0) -> int:
    raw = _text(parent, tag, "").strip()
    return int(raw) if raw else default


def _parse_channel(node: ET.Element) -> ChannelIR:
    params: dict[str, str] = {}
    for p in node.findall("TGChannelParameter"):
        k = p.attrib.get("key")
        v = p.attrib.get("value", "")
        if k is not None:
            params[k] = v
    return ChannelIR(
        id=_int(node, "id", 1),
        bank=_int(node, "bank", 0),
        program=_int(node, "program", 25),
        volume=_int(node, "volume", 127),
        balance=_int(node, "balance", 64),
        chorus=_int(node, "chorus", 0),
        reverb=_int(node, "reverb", 0),
        phaser=_int(node, "phaser", 0),
        tremolo=_int(node, "tremolo", 0),
        name=_text(node, "name", ""),
        parameters=params,
    )


def _parse_note(node: ET.Element, inherited_velocity: int) -> NoteIR:
    velocity = int(node.attrib["velocity"]) if "velocity" in node.attrib else inherited_velocity

    bend_points: list[BendPointIR] | None = None
    bend_el = node.find("bend")
    if bend_el is not None:
        bend_points = [
            BendPointIR(position=int(p.attrib["position"]), value=int(p.attrib["value"]))
            for p in bend_el.findall("point")
        ]

    trem_points: list[BendPointIR] | None = None
    tb_el = node.find("tremoloBar")
    if tb_el is not None:
        trem_points = [
            BendPointIR(position=int(p.attrib["position"]), value=int(p.attrib["value"]))
            for p in tb_el.findall("point")
        ]

    harmonic: HarmonicIR | None = None
    h_el = node.find("harmonic")
    if h_el is not None:
        harmonic = HarmonicIR(
            type=cast(HarmonicTypeName, h_el.attrib.get("type", "N.H")),
            data=int(h_el.attrib.get("data", "0")),
        )

    grace: GraceNoteIR | None = None
    g_el = node.find("grace")
    if g_el is not None:
        grace = GraceNoteIR(
            fret=int(g_el.attrib.get("fret", "0")),
            duration=cast(int, int(g_el.attrib.get("duration", "32"))),  # type: ignore[arg-type]
            dynamic=int(g_el.attrib.get("dynamic", str(DEFAULT_VELOCITY))),
            transition=cast(GraceTransitionName, g_el.attrib.get("transition", "none")),
            on_beat=g_el.attrib.get("onBeat") == "true",
            dead=g_el.attrib.get("dead") == "true",
        )

    trill: TrillIR | None = None
    tr_el = node.find("trill")
    if tr_el is not None:
        trill = TrillIR(
            fret=int(tr_el.attrib.get("fret", "0")),
            duration=cast(int, int(tr_el.attrib.get("duration", "16"))),  # type: ignore[arg-type]
        )

    trem_pick: int | None = None
    tp_el = node.find("tremoloPicking")
    if tp_el is not None:
        trem_pick = int(tp_el.attrib.get("duration", "16"))

    effects = NoteEffectIR(
        vibrato=node.find("vibrato") is not None,
        dead_note=node.find("deadNote") is not None,
        slide=node.find("slide") is not None,
        hammer=node.find("hammer") is not None,
        ghost_note=node.find("ghostNote") is not None,
        accentuated=node.find("accentuatedNote") is not None,
        heavy_accentuated=node.find("heavyAccentuatedNote") is not None,
        palm_mute=node.find("palmMute") is not None,
        staccato=node.find("staccato") is not None,
        tapping=node.find("tapping") is not None,
        slapping=node.find("slapping") is not None,
        popping=node.find("popping") is not None,
        fade_in=node.find("fadeIn") is not None,
        let_ring=node.find("letRing") is not None,
        alt_enharmonic=node.find("alternativeEnharmonic") is not None,
        bend=bend_points,
        tremolo_bar=trem_points,
        harmonic=harmonic,
        grace=grace,
        trill=trill,
        tremolo_picking=cast(int | None, trem_pick),  # type: ignore[arg-type]
    )

    return NoteIR(
        string=int(node.attrib["string"]),
        fret=int(node.attrib["value"]),
        velocity=velocity,
        tied=node.attrib.get("tiedNote") == "true",
        effects=effects,
    )


def _parse_beat(node: ET.Element, measure_start_precise: int) -> BeatIR:
    precise_el = node.find("preciseStart")
    precise_start = (
        int(precise_el.text)
        if precise_el is not None and precise_el.text
        else measure_start_precise
    )
    rel_precise = max(0, precise_start - measure_start_precise)
    rel_tick = round((rel_precise * 960 * 4) / WHOLE_PRECISE_DURATION)

    stroke: StrokeIR | None = None
    stroke_el = node.find("stroke")
    if stroke_el is not None:
        stroke = StrokeIR(
            direction=cast(StrokeDirection, stroke_el.attrib.get("direction", "none")),
            value=int(stroke_el.attrib.get("value", "0")),
        )

    pick_stroke = cast(StrokeDirection, _text(node, "pickStroke", "none").strip() or "none")

    chord: ChordIR | None = None
    chord_el = node.find("chord")
    if chord_el is not None:
        c_strings: list[int | None] = []
        for s_el in chord_el.findall("string"):
            txt = (s_el.text or "").strip()
            c_strings.append(int(txt) if txt else None)
        chord = ChordIR(
            name=_text(chord_el, "name", ""),
            first_fret=_int(chord_el, "firstFret", 1),
            strings=c_strings,
        )

    text_el = node.find("text")
    text_val = text_el.text if text_el is not None and text_el.text else None

    voices = node.findall("voice")
    if not voices:
        return BeatIR(is_rest=True, start_tick_in_measure=rel_tick)

    v0 = voices[0]
    dur_el = v0.find("duration")
    dur_val = cast(DurationValue, int(dur_el.attrib["value"]) if dur_el is not None else 4)
    dotted_attr = dur_el.attrib.get("dotted", "") if dur_el is not None else ""
    div_el = dur_el.find("divisionType") if dur_el is not None else None
    enters = int(div_el.attrib.get("enters", "1")) if div_el is not None else 1
    times = int(div_el.attrib.get("times", "1")) if div_el is not None else 1

    duration = DurationIR(
        value=dur_val,
        dotted=dotted_attr == "dotted",
        double_dotted=dotted_attr == "doubleDotted",
        tuplet_enters=enters,
        tuplet_times=times,
    )

    notes: list[NoteIR] = []
    cur_vel = DEFAULT_VELOCITY
    for n_el in v0.findall("note"):
        note = _parse_note(n_el, cur_vel)
        cur_vel = note.velocity
        notes.append(note)

    voice_dir = cast(StrokeDirection, v0.attrib.get("direction", "none"))
    return BeatIR(
        duration=duration,
        notes=notes,
        is_rest=len(notes) == 0,
        chord=chord,
        text=text_val,
        stroke=stroke,
        pick_stroke=pick_stroke,
        voice_direction=voice_dir,
        start_tick_in_measure=rel_tick,
    )


def read_tg_bytes(data: bytes) -> ScoreIR:
    """Parse TuxGuitar 2.0 ``.tg`` archive bytes into a ScoreIR."""
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        names = zf.namelist()
        if len(names) != 2 or set(names) != {VERSION_FILE_NAME, CONTENT_FILE_NAME}:
            raise ValueError(
                f"Invalid TuxGuitar 2.0 archive entries: expected strictly "
                f"{{{VERSION_FILE_NAME!r}, {CONTENT_FILE_NAME!r}}}, got {names!r}"
            )
        ver_str = zf.read(VERSION_FILE_NAME).decode("utf-8").strip()
        if not ver_str.startswith("TuxGuitar_file_format 2."):
            raise ValueError(f"Unsupported .tg version header: {ver_str!r} (expected {VERSION_TEXT!r})")
        xml_bytes = zf.read(CONTENT_FILE_NAME)

    root = ET.fromstring(xml_bytes)
    if root.tag != "TuxGuitarFile":
        raise ValueError(f"Unexpected XML root tag: {root.tag!r}")
    song = root.find("TGSong")
    if song is None:
        raise ValueError("Missing <TGSong> element in content.xml")

    metadata = SongMetadata(
        title=_text(song, "name"),
        artist=_text(song, "artist"),
        album=_text(song, "album"),
        author=_text(song, "author"),
        date=_text(song, "date"),
        copyright=_text(song, "copyright"),
        writer=_text(song, "writer"),
        transcriber=_text(song, "transcriber"),
        comments=_text(song, "comments"),
    )

    channels = [_parse_channel(ch) for ch in song.findall("TGChannel")]
    channel_map = {c.id: c for c in channels}

    # Parse measure headers (inheriting timeSignature and tempo like TGSongReaderImpl)
    headers: list[MeasureHeaderIR] = []
    measure_starts: list[int] = []
    cur_num, cur_den = 4, 4
    cur_bpm, cur_base, cur_dotted = 120.0, 4, False
    acc_precise = PRECISE_STARTING_POINT

    for idx, h_el in enumerate(song.findall("TGMeasureHeader"), start=1):
        ts_el = h_el.find("timeSignature")
        if ts_el is not None:
            cur_num = int(ts_el.attrib.get("numerator", str(cur_num)))
            cur_den = int(ts_el.attrib.get("denominator", str(cur_den)))

        tempo_el = h_el.find("tempo")
        if tempo_el is not None and tempo_el.text:
            cur_bpm = float(int(tempo_el.text.strip()))
            cur_base = int(tempo_el.attrib.get("base", "4"))
            cur_dotted = tempo_el.attrib.get("dotted") == "true"

        repeat_open = h_el.find("repeatOpen") is not None
        repeat_close = _int(h_el, "repeatClose", 0)
        alt_el = h_el.find("repeatAlternative")
        repeat_alts = (
            [int(a.text.strip()) for a in alt_el.findall("alternative") if a.text]
            if alt_el is not None
            else []
        )

        marker: MarkerIR | None = None
        m_el = h_el.find("marker")
        if m_el is not None:
            marker = MarkerIR(
                title=m_el.text or "",
                color=(
                    int(m_el.attrib.get("R", "255")),
                    int(m_el.attrib.get("G", "0")),
                    int(m_el.attrib.get("B", "0")),
                ),
            )

        tf_text = _text(h_el, "tripletFeel", "none").strip() or "none"
        header = MeasureHeaderIR(
            number=idx,
            time_signature=TimeSignatureIR(numerator=cur_num, denominator=cur_den),  # type: ignore[arg-type]
            tempo=TempoIR(bpm=cur_bpm, base=cur_base, dotted=cur_dotted),  # type: ignore[arg-type]
            repeat_open=repeat_open,
            repeat_close=repeat_close,
            repeat_alternatives=repeat_alts,
            marker=marker,
            triplet_feel=cast(TripletFeelName, tf_text),
            line_break=h_el.find("lineBreak") is not None,
        )
        headers.append(header)
        measure_starts.append(acc_precise)
        acc_precise += cur_num * (WHOLE_PRECISE_DURATION // cur_den)

    # Parse tracks
    tracks: list[TrackIR] = []
    for t_el in song.findall("TGTrack"):
        ch_id = _int(t_el, "channelId", 1)
        ch = channel_map.get(ch_id)
        is_perc = ch.bank == 128 if ch is not None else False
        max_fret = int(t_el.attrib.get("maxFret", "24"))
        solo_mute = _text(t_el, "soloMute", "").strip()
        color_el = t_el.find("color")
        color = (
            (
                int(color_el.attrib.get("R", "255")),
                int(color_el.attrib.get("G", "0")),
                int(color_el.attrib.get("B", "0")),
            )
            if color_el is not None
            else (255, 0, 0)
        )
        strings = [int(s.text.strip()) for s in t_el.findall("TGString") if s.text]
        lyric_el = t_el.find("TGLyric")
        lyrics_from = int(lyric_el.attrib.get("from", "1")) if lyric_el is not None else 1
        lyrics_text = (lyric_el.text or "") if lyric_el is not None else ""

        m_nodes = t_el.findall("TGMeasure")
        if len(m_nodes) != len(headers):
            raise ValueError(
                f"Track { _text(t_el, 'name')!r } has {len(m_nodes)} measures, expected {len(headers)}"
            )

        cur_clef: ClefName = "treble"
        cur_key = 0
        measures: list[TrackMeasureIR] = []
        for idx, m_el in enumerate(m_nodes):
            clef_el = m_el.find("clef")
            if clef_el is not None and clef_el.text:
                cur_clef = cast(ClefName, clef_el.text.strip())
            key_el = m_el.find("keySignature")
            if key_el is not None and key_el.text:
                cur_key = int(key_el.text.strip())

            beat_nodes = m_el.findall("TGBeat")
            if idx == 0 and beat_nodes:
                first_ps = int(_text(beat_nodes[0], "preciseStart", "0"))
                if first_ps != PRECISE_STARTING_POINT:
                    raise ValueError(
                        f"First beat preciseStart={first_ps}, expected {PRECISE_STARTING_POINT}"
                    )
            beats = [_parse_beat(b, measure_starts[idx]) for b in beat_nodes]
            measures.append(TrackMeasureIR(clef=cur_clef, key_signature=cur_key, beats=beats))

        tracks.append(
            TrackIR(
                name=_text(t_el, "name", "Track"),
                channel_id=ch_id,
                strings=strings or [64, 59, 55, 50, 45, 40],
                capo=_int(t_el, "offset", 0),
                max_fret=max_fret,
                color=color,
                solo=solo_mute == "solo",
                mute=solo_mute == "mute",
                is_percussion=is_perc,
                lyrics_from=lyrics_from,
                lyrics=lyrics_text,
                measures=measures,
            )
        )

    return ScoreIR(
        metadata=metadata,
        channels=channels,
        measure_headers=headers,
        tracks=tracks,
    )


def read_tg(path: str | Path) -> ScoreIR:
    """Read a TuxGuitar 2.0 ``.tg`` file from disk into a ScoreIR."""
    return read_tg_bytes(Path(path).read_bytes())
