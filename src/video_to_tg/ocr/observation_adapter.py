"""Full adapter converting GuitarOCR Observation JSON stream into ScoreIR (TuxGuitar 2.0 ready).

Handles:
- Printed time signature & key signature state inheritance across measures
- Exact visual durations: w, h, q, e, s, t, f + dots (., ..) + tuplets ([3:2], [5:4], etc.) + rests
- All TAB notes (strings 1..6, frets 0..29, dead notes 'x')
- Note & event effects (bend, hammer, slide, vibrato, ghost, accent, staccato, tap, harmonic,
  grace, trill, tremolo, pick_down/up, stroke_down/up, chord:NAME)
- Local AND cross-measure relations (tie resolution with hidden-fret inheritance, hammer,
  slide, palm mute spans, let ring spans)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal, cast
from urllib.parse import unquote

from video_to_tg.ir.schema import (
    BeatIR,
    BendPointIR,
    ChannelIR,
    DurationIR,
    DurationValue,
    GraceNoteIR,
    GraceTransitionName,
    HarmonicIR,
    HarmonicTypeName,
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
)
from video_to_tg.ocr.bend_detector import DetectedVisualBend
from video_to_tg.ocr.multi_rest import BothModeVisualFeatures
from video_to_tg.ocr.symbol_helpers import (
    DetectedVisualTies,
    DetectedVisualTremolo,
    StringGlyphSummary,
)
from video_to_tg.tg_io.chords import build_chord_ir, is_valid_chord_symbol
from video_to_tg.tg_io.constants import WHOLE_PRECISE_DURATION
from video_to_tg.tg_io.validator import (
    decompose_precise_duration,
    duration_to_precise,
    sanitize_score_for_tuxguitar,
)

_DUR_LETTER_MAP: dict[str, DurationValue] = {
    "w": 1,
    "h": 2,
    "q": 4,
    "e": 8,
    "s": 16,
    "t": 32,
    "f": 64,
}

_DURATION_RE = re.compile(
    r"^(?P<base>[whqestf])(?P<dots>\.{0,2})(?:\[(?P<enters>\d+):(?P<times>\d+)\])?$"
)
_TIME_RE = re.compile(r"^(\d{1,2})/(\d{1,2})$")


@dataclass
class MeasureOcrInput:
    """One cropped measure image's OCR output plus optional source video timing & visual cues."""

    observation: dict[str, Any]
    source_start_sec: float | None = None
    source_end_sec: float | None = None
    crop_image_name: str | None = None
    visual_bend: DetectedVisualBend | None = None
    visual_bends: list[DetectedVisualBend] = field(default_factory=list)
    visual_tremolos: list[DetectedVisualTremolo] = field(default_factory=list)
    visual_glyphs: StringGlyphSummary | None = None
    visual_ties: DetectedVisualTies | None = None
    visual_stroke_arrows: tuple[float, ...] | None = None
    printed_bar_number: int | None = None
    mode: Literal["tab", "both"] = "tab"
    is_empty_tab: bool = False
    forced_time_signature: TimeSignatureIR | None = None
    visual_beat_dots: tuple[bool, ...] | None = None
    visual_both_features: BothModeVisualFeatures | None = None


@dataclass(frozen=True)
class TrackAssemblyConfig:
    """Per-track configuration when assembling a multi-track ScoreIR."""

    name: str = "Guitar"
    tuning_midi: list[int] = field(default_factory=lambda: [64, 59, 55, 50, 45, 40])
    capo: int = 0
    max_fret: int = 24
    color: tuple[int, int, int] = (255, 0, 0)
    channel_program: int = 29
    channel_name: str = "Overdriven Guitar"


def parse_observation_duration(raw: str | None) -> DurationIR:
    """Parse GuitarOCR duration strings like ``q``, ``e.``, ``s[3:2]``, ``h..``."""
    if not raw or not isinstance(raw, str):
        return DurationIR(value=4)
    s = raw.strip().lower()
    m = _DURATION_RE.match(s)
    if not m:
        # Fallback: extract first recognized duration letter
        for ch in s:
            if ch in _DUR_LETTER_MAP:
                return DurationIR(value=_DUR_LETTER_MAP[ch])
        return DurationIR(value=4)

    val = _DUR_LETTER_MAP[m.group("base")]
    dots = m.group("dots") or ""
    enters = int(m.group("enters")) if m.group("enters") else 1
    times = int(m.group("times")) if m.group("times") else 1
    enters = max(1, min(13, enters))
    times = max(1, min(13, times))
    return DurationIR(
        value=val,
        dotted=(len(dots) == 1),
        double_dotted=(len(dots) >= 2),
        tuplet_enters=enters,
        tuplet_times=times,
    )


def _signed_key_to_tg(signed_key: int) -> int:
    """Convert signed fifths (-7..7) into TuxGuitar keySignature (0=C, 1..7 sharps, 8..14 flats)."""
    if 0 <= signed_key <= 7:
        return signed_key
    if -7 <= signed_key <= -1:
        return 7 + abs(signed_key)
    return 0


def _apply_note_effect_token(eff: NoteEffectIR, token: str) -> None:
    t = token.strip()
    if not t:
        return
    if t in ("dead", "x"):
        eff.dead_note = True
    elif t == "vib":
        eff.vibrato = True
    elif t == "hammer":
        eff.hammer = True
    elif t in ("sl", "ss", "sib", "sia", "sod", "sou"):
        eff.slide = True
    elif t == "ghost":
        eff.ghost_note = True
    elif t == "accent":
        eff.accentuated = True
    elif t == "heavy":
        eff.heavy_accentuated = True
    elif t == "stacc":
        eff.staccato = True
    elif t == "tap":
        eff.tapping = True
    elif t.startswith("bend:"):
        # Format: bend:<kind>:<value_semitones_or_quartertones>
        parts = t.split(":")
        val_raw = 4
        if len(parts) >= 3:
            try:
                # GuitarOCR bend value is in quarter-tones or half-steps; clamp cleanly to 1..12
                parsed = abs(int(parts[2]))
                val_raw = max(2, min(12, parsed * 2 if parsed <= 4 else parsed))
            except ValueError:
                val_raw = 4
        kind = parts[1].lower() if len(parts) >= 2 else "bend"
        if "release" in kind or "br" in kind:
            eff.bend = [
                BendPointIR(position=0, value=0),
                BendPointIR(position=6, value=val_raw),
                BendPointIR(position=12, value=0),
            ]
        elif "pre" in kind:
            eff.bend = [
                BendPointIR(position=0, value=val_raw),
                BendPointIR(position=12, value=val_raw),
            ]
        else:
            eff.bend = [
                BendPointIR(position=0, value=0),
                BendPointIR(position=6, value=val_raw),
                BendPointIR(position=12, value=val_raw),
            ]
    elif t.startswith("harm:"):
        ht_raw = t.split(":", 1)[1].lower()
        hmap: dict[str, HarmonicTypeName] = {
            "natural": "N.H",
            "nh": "N.H",
            "n.h": "N.H",
            "artificial": "A.H",
            "ah": "A.H",
            "a.h": "A.H",
            "pinch": "P.H",
            "ph": "P.H",
            "p.h": "P.H",
            "semi": "S.H",
            "sh": "S.H",
            "s.h": "S.H",
            "tap": "T.H",
            "tapped": "T.H",
            "th": "T.H",
            "t.h": "T.H",
        }
        eff.harmonic = HarmonicIR(type=hmap.get(ht_raw, "N.H"), data=0)
    elif t == "trem":
        eff.tremolo_picking = 16
    elif t.startswith("trem:"):
        try:
            d = int(t.split(":", 1)[1])
            if d in (8, 16, 32):
                eff.tremolo_picking = cast(Literal[8, 16, 32], d)
        except ValueError:
            pass
    elif t.startswith("trill:"):
        m = re.match(r"^trill:f(\d+)(?::(\d+))?", t)
        if m:
            fret = max(0, min(29, int(m.group(1))))
            dur_val = int(m.group(2)) if m.group(2) else 16
            if dur_val not in (16, 32, 64):
                dur_val = 16
            eff.trill = TrillIR(fret=fret, duration=cast(Literal[16, 32, 64], dur_val))
    elif t.startswith("grace:"):
        parts = t.split(":")
        fret = 0
        dead = False
        if len(parts) >= 2:
            if parts[1] == "x":
                dead = True
            else:
                m = re.match(r"^f(\d+)", parts[1])
                if m:
                    fret = max(0, min(29, int(m.group(1))))
        dur_val = 32
        trans: GraceTransitionName = "none"
        on_beat = False
        for p in parts[2:]:
            if p in ("16", "32", "64"):
                dur_val = int(p)
            elif p in ("none", "slide", "bend", "hammer"):
                trans = cast(GraceTransitionName, p)
            elif p == "1":
                on_beat = True
        eff.grace = GraceNoteIR(
            fret=fret,
            duration=cast(Literal[16, 32, 64], dur_val),
            transition=trans,
            on_beat=on_beat,
            dead=dead,
        )


def _apply_event_effect_token(
    beat: BeatIR,
    token: str,
    num_strings: int,
    include_chords: bool = False,
) -> None:
    t = token.strip()
    if not t:
        return
    if t == "pick_down":
        beat.pick_stroke = "down"
    elif t == "pick_up":
        beat.pick_stroke = "up"
    elif t == "stroke_down":
        beat.stroke = StrokeIR(direction="down", value=16)
    elif t == "stroke_up":
        beat.stroke = StrokeIR(direction="up", value=16)
    elif t == "fade":
        for n in beat.notes:
            n.effects.fade_in = True
    elif t == "trem":
        for n in beat.notes:
            if n.effects.tremolo_picking is None:
                n.effects.tremolo_picking = 16
    elif t.startswith("trem:"):
        try:
            d = int(t.split(":", 1)[1])
            if d in (8, 16, 32):
                for n in beat.notes:
                    n.effects.tremolo_picking = cast(Literal[8, 16, 32], d)
        except ValueError:
            pass
    elif t.startswith("chord:"):
        if include_chords:
            name = unquote(t.split(":", 1)[1]).strip()
            if name and is_valid_chord_symbol(name):
                beat.chord = build_chord_ir(name, num_strings=num_strings)
    elif t.startswith("text:"):
        txt = unquote(t.split(":", 1)[1]).strip()
        if txt:
            beat.text = txt


def _disambiguate_raw_note_strings(
    raw_notes: list[Any],
    num_strings: int,
) -> list[dict[str, Any]]:
    """Repair top-to-bottom duplicate or +1 overflow string indices in VLM chord output.

    Examples:
    - ``[1, 2, 3, 4, 6, 6]`` -> ``[1, 2, 3, 4, 5, 6]`` (earlier duplicate shifts up to unused ``s-1``)
    - ``[1, 2, 3, 4, 6, 7]`` -> ``[1, 2, 3, 4, 5, 6]`` (overflow ``num_strings+1`` shifts ``[N, N+1]`` to ``[N-1, N]``)
    """
    cleaned: list[dict[str, Any]] = [dict(rn) for rn in raw_notes if isinstance(rn, dict)]
    if len(cleaned) < 2:
        return cleaned

    # 1. Repair bottom-string overflow (e.g. string 7 on a 6-string guitar when string 5 is missing)
    present_valid = {
        rn.get("string")
        for rn in cleaned
        if isinstance(rn.get("string"), int) and 1 <= rn["string"] <= num_strings
    }
    if (
        num_strings >= 2
        and (num_strings - 1) not in present_valid
        and num_strings in present_valid
        and any(rn.get("string") == num_strings + 1 for rn in cleaned)
    ):
        for rn in cleaned:
            if rn.get("string") == num_strings:
                rn["string"] = num_strings - 1
            elif rn.get("string") == num_strings + 1:
                rn["string"] = num_strings

    # 2. Repair duplicate strings emitted top-to-bottom on dense multi-string chords (>= 4 notes),
    # ONLY when s-1 is a genuine interior gap bracketed by (s-2) above and s below (e.g. [1,2,3,4,6,6]).
    # Avoids turning a 2-note monophonic duplicate (e.g. [S4:6, S4:5]) into a fake chord on S3+S4!
    if len(cleaned) >= 4:
        used: set[int] = set()
        for i, rn in enumerate(cleaned):
            s = rn.get("string")
            if not isinstance(s, int) or not (1 <= s <= num_strings):
                continue
            if s not in used:
                used.add(s)
                continue
            if s - 1 >= 1 and (s - 1) not in used and ((s - 2) in used or s == num_strings):
                for j in range(i - 1, -1, -1):
                    if cleaned[j].get("string") == s:
                        cleaned[j]["string"] = s - 1
                        used.add(s - 1)
                        break
            elif s + 1 <= num_strings and (s + 1) not in used and (s + 2) in present_valid:
                rn["string"] = s + 1
                used.add(s + 1)
    return cleaned


def _select_primary_voice(obs: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    voices = obs.get("voices")
    if not isinstance(voices, list) or not voices:
        return 0, []
    # Prefer voice 0, else the voice with the most events
    for v in voices:
        if isinstance(v, dict) and v.get("voice") == 0 and isinstance(v.get("events"), list):
            return 0, v["events"]
    best_v = max(
        (v for v in voices if isinstance(v, dict) and isinstance(v.get("events"), list)),
        key=lambda v: len(v["events"]),
        default=None,
    )
    if best_v is None:
        return 0, []
    return int(best_v.get("voice") or 0), best_v["events"]


@dataclass
class _OpenSpanState:
    pm_active: bool = False
    let_ring_active: bool = False
    outgoing_ties_by_string: dict[int, int] = field(default_factory=dict)  # string -> fret
    last_beat_notes_by_string: dict[int, tuple[int, bool]] = field(
        default_factory=dict
    )  # string -> (fret, was_dead_note)
    right_tie_strings: frozenset[int] = field(default_factory=frozenset)


def assemble_observations_to_score(
    items: list[MeasureOcrInput],
    metadata: SongMetadata,
    tuning_midi: list[int],
    bpm: float = 120.0,
    include_chords: bool = False,
    max_fret: int = 24,
) -> ScoreIR:
    """Assemble a chronological sequence of GuitarOCR Observation JSON dicts into a valid ScoreIR."""
    num_strings = max(1, len(tuning_midi))
    if not items:
        return sanitize_score_for_tuxguitar(
            ScoreIR(
                metadata=metadata,
                channels=[ChannelIR(id=1, bank=0, program=29, name="Overdriven Guitar")],
                measure_headers=[MeasureHeaderIR(number=1, tempo=TempoIR(bpm=bpm))],
                tracks=[TrackIR(name="Guitar", channel_id=1, strings=list(tuning_midi), measures=[TrackMeasureIR()])],
            )
        )

    headers: list[MeasureHeaderIR] = []
    track_measures: list[TrackMeasureIR] = []

    cur_ts = TimeSignatureIR(numerator=4, denominator=4)
    cur_key = 0
    open_state = _OpenSpanState()
    prev_printed_bar_num: int | None = None
    prev_printed_bar_idx: int | None = None

    for bar_idx, item in enumerate(items):
        obs = item.observation or {}
        warnings: list[str] = []
        if "_error" in obs:
            warnings.append(f"OCR error: {obs['_error']}")
        if (
            item.printed_bar_number is not None
            and prev_printed_bar_num is not None
            and prev_printed_bar_idx is not None
        ):
            expected_delta = bar_idx - prev_printed_bar_idx
            actual_delta = item.printed_bar_number - prev_printed_bar_num
            if actual_delta > expected_delta and (actual_delta - expected_delta) <= 8:
                warnings.append(
                    f"Possible skipped bar(s): printed bar number jumped {prev_printed_bar_num} -> {item.printed_bar_number} over {expected_delta} bar(s)."
                )
        if item.printed_bar_number is not None:
            prev_printed_bar_num = item.printed_bar_number
            prev_printed_bar_idx = bar_idx

        # 1. State inheritance (time signature, key signature)
        state = obs.get("state") if isinstance(obs.get("state"), dict) else {}
        if item.forced_time_signature is not None:
            cur_ts = item.forced_time_signature.model_copy()
        else:
            time_fact = state.get("time") if isinstance(state.get("time"), dict) else None
            if time_fact and time_fact.get("status") == "observed" and isinstance(time_fact.get("value"), str):
                tm = _TIME_RE.match(time_fact["value"].strip())
                if tm:
                    num, den = int(tm.group(1)), int(tm.group(2))
                    if 1 <= num <= 32 and den in (1, 2, 4, 8, 16, 32):
                        cur_ts = TimeSignatureIR(numerator=num, denominator=cast(Any, den))

        key_fact = state.get("key") if isinstance(state.get("key"), dict) else None
        if key_fact and key_fact.get("status") == "observed" and isinstance(key_fact.get("value"), int):
            cur_key = _signed_key_to_tg(key_fact["value"])

        # Short-circuit visually verified empty-TAB measures (e.g. rest bar with a printed time signature
        # on the 5-line notation staff) to prevent VLM fret hallucinations while keeping cur_ts intact.
        meas_precise_len = cur_ts.numerator * (WHOLE_PRECISE_DURATION // cur_ts.denominator)
        if item.is_empty_tab:
            rest_beats = [
                BeatIR(duration=d, is_rest=True, notes=[], confidence=0.98)
                for d in decompose_precise_duration(meas_precise_len)
            ]
            open_state = _OpenSpanState(
                pm_active=open_state.pm_active,
                let_ring_active=open_state.let_ring_active,
            )
            headers.append(
                MeasureHeaderIR(
                    number=bar_idx + 1,
                    time_signature=cur_ts.model_copy(),
                    tempo=TempoIR(bpm=round(bpm)),
                    source_start_sec=item.source_start_sec,
                    source_end_sec=item.source_end_sec,
                    confidence=0.98,
                    warnings=warnings,
                )
            )
            track_measures.append(
                TrackMeasureIR(
                    clef="treble",
                    key_signature=cur_key,
                    beats=rest_beats,
                    confidence=0.98,
                    source_timestamp_sec=item.source_start_sec,
                    warnings=warnings,
                )
            )
            continue

        # 2. Parse primary voice events
        primary_voice_id, raw_events = _select_primary_voice(obs)
        # In 'both' mode, if VLM split the tail of a single-voice measure into a secondary voice
        # (leaving voice 0 strictly shorter than meas_precise_len AND with fewer non-rest beats
        # than the visually detected TAB beat columns), recover the missing tail events when they
        # complete BOTH meas_precise_len and visual tab_beat_count exactly.
        if item.mode == "both" and item.visual_both_features is not None:
            raw_voices_all = obs.get("voices") if isinstance(obs.get("voices"), list) else []
            vb_mv = item.visual_both_features
            if len(raw_voices_all) > 1 and vb_mv.tab_beat_count >= 2:
                v0_p = sum(
                    duration_to_precise(parse_observation_duration(ev.get("duration")))
                    for ev in raw_events
                    if isinstance(ev, dict)
                )
                v0_nr = sum(
                    1
                    for ev in raw_events
                    if isinstance(ev, dict)
                    and str(ev.get("status") or "normal").lower() != "rest"
                    and isinstance(ev.get("notes"), list)
                    and len(ev["notes"]) > 0
                )
                if 0 < v0_p < meas_precise_len and v0_nr < vb_mv.tab_beat_count:
                    rem_p = meas_precise_len - v0_p
                    rem_nr = vb_mv.tab_beat_count - v0_nr
                    for v_alt in raw_voices_all:
                        if not isinstance(v_alt, dict) or v_alt.get("voice") == primary_voice_id:
                            continue
                        alt_evs = [
                            e
                            for e in (v_alt.get("events") or [])
                            if isinstance(e, dict) and e.get("duration") is not None
                        ]
                        if not alt_evs:
                            continue
                        dedup_alt: list[dict[str, Any]] = []
                        for e in alt_evs:
                            if (
                                dedup_alt
                                and str(e.get("status") or "normal").lower() != "rest"
                                and str(dedup_alt[-1].get("status") or "normal").lower() != "rest"
                                and e.get("duration") == dedup_alt[-1].get("duration")
                                and e.get("notes") == dedup_alt[-1].get("notes")
                            ):
                                continue
                            dedup_alt.append(e)
                        for cand_tail in (alt_evs, dedup_alt):
                            tp = sum(
                                duration_to_precise(parse_observation_duration(e.get("duration")))
                                for e in cand_tail
                            )
                            tnr = sum(
                                1
                                for e in cand_tail
                                if str(e.get("status") or "normal").lower() != "rest"
                                and isinstance(e.get("notes"), list)
                                and len(e["notes"]) > 0
                            )
                            if tp == rem_p and tnr == rem_nr:
                                raw_events = list(raw_events) + list(cand_tail)
                                break
                        else:
                            continue
                        break

        beats: list[BeatIR] = []
        # Map (event_idx, note_idx) -> NoteIR for relation linking
        note_lookup: dict[tuple[int, int], NoteIR] = {}
        # Track notes whose fret was printed as null (hidden tied fret) so we resolve them from ties
        null_fret_notes: set[tuple[int, int]] = set()
        # Track events whose raw notes were explicit dead notes ('x'), never hidden-fret ties
        explicit_dead_evs: set[int] = set()
        # Track non-rest events that became empty rests solely because every raw note had string=None/invalid
        dropped_invalid_string_beat_ids: set[int] = set()
        meas_ticks_for_x = max(1, cur_ts.measure_ticks())
        cum_parsed_precise = 0

        for ev_idx, ev in enumerate(raw_events):
            if not isinstance(ev, dict):
                continue
            dur = parse_observation_duration(ev.get("duration"))
            status = str(ev.get("status") or "normal").lower()
            raw_notes = ev.get("notes") if isinstance(ev.get("notes"), list) else []
            start_tick = ev.get("start") if isinstance(ev.get("start"), int) else None

            # Drop phantom overflow events starting at/past measure end (e.g. VLM reading the
            # next measure's printed bar number like "151" on the right barline as an extra beat)
            # when the measure is already full and the overflow event has no valid printed fret.
            if (
                beats
                and start_tick is not None
                and start_tick >= meas_ticks_for_x
                and cum_parsed_precise >= meas_precise_len
                and status != "rest"
            ):
                has_valid_printed = any(
                    isinstance(rn, dict)
                    and (
                        rn.get("fret") == "x"
                        or (isinstance(rn.get("fret"), int) and 0 <= rn["fret"] <= max_fret)
                    )
                    for rn in raw_notes
                )
                if not has_valid_printed:
                    continue

            if status == "rest" or not raw_notes:
                beat = BeatIR(
                    duration=dur,
                    is_rest=True,
                    notes=[],
                    start_tick_in_measure=start_tick,
                    confidence=0.95,
                )
            else:
                notes: list[NoteIR] = []
                seen_strings_in_beat: set[int] = set()
                disambig_notes = _disambiguate_raw_note_strings(raw_notes, num_strings)
                ev_had_explicit_dead = False
                ev_had_null_fret = False
                for n_idx, rn in enumerate(disambig_notes):
                    raw_str = rn.get("string")
                    if not isinstance(raw_str, int) or not (1 <= raw_str <= num_strings):
                        continue
                    # Guitar strings are monophonic per beat: drop duplicate notes on the same string
                    if raw_str in seen_strings_in_beat:
                        continue
                    seen_strings_in_beat.add(raw_str)
                    eff = NoteEffectIR()
                    raw_fret = rn.get("fret")
                    if raw_fret == "x":
                        fret_val = 0
                        eff.dead_note = True
                        ev_had_explicit_dead = True
                    elif isinstance(raw_fret, int):
                        if raw_fret < 0 or raw_fret > max_fret:
                            warnings.append(
                                f"Dropped out-of-range fret {raw_fret} (max_fret={max_fret}) on string {raw_str}."
                            )
                            continue
                        fret_val = raw_fret
                    else:
                        # Hidden/null fret (e.g. tied continuation without printed number)
                        fret_val = 0
                        null_fret_notes.add((ev_idx, n_idx))
                        ev_had_null_fret = True

                    for ef_tok in rn.get("effects") or []:
                        if isinstance(ef_tok, str):
                            _apply_note_effect_token(eff, ef_tok)

                    if eff.dead_note:
                        null_fret_notes.discard((ev_idx, n_idx))
                        ev_had_explicit_dead = True

                    note_ir = NoteIR(string=raw_str, fret=fret_val, effects=eff, confidence=0.95)
                    notes.append(note_ir)
                    note_lookup[(ev_idx, n_idx)] = note_ir

                # In 'both' mode, propagate notation-staff diamond noteheads / harm:* effects to TAB notes,
                # and propagate chord-level staccato dots from notation_notes to multi-note TAB chords.
                if item.mode == "both" and notes:
                    not_notes = ev.get("notation_notes") if isinstance(ev.get("notation_notes"), list) else []
                    for n_idx, n_ir in enumerate(notes):
                        if n_ir.effects.harmonic is not None or n_ir.effects.dead_note:
                            continue
                        matched_not = (
                            not_notes[n_idx]
                            if n_idx < len(not_notes) and isinstance(not_notes[n_idx], dict)
                            else (not_notes[0] if len(not_notes) == 1 and len(notes) == 1 and isinstance(not_notes[0], dict) else None)
                        )
                        if matched_not is not None:
                            if matched_not.get("notehead") == "diamond":
                                n_ir.effects.harmonic = HarmonicIR(type="N.H", data=0)
                            else:
                                for nef in matched_not.get("effects") or []:
                                    if isinstance(nef, str) and nef.startswith("harm:"):
                                        _apply_note_effect_token(n_ir.effects, nef)
                    next_ev_is_rest = (
                        ev_idx + 1 < len(raw_events)
                        and isinstance(raw_events[ev_idx + 1], dict)
                        and (
                            str(raw_events[ev_idx + 1].get("status") or "normal").lower() == "rest"
                            or not (raw_events[ev_idx + 1].get("notes") or [])
                        )
                    )
                    if (
                        len(notes) >= 2
                        and next_ev_is_rest
                        and not any(n_ir.effects.dead_note for n_ir in notes)
                        and any(
                            isinstance(nn, dict) and "stacc" in (nn.get("effects") or [])
                            for nn in not_notes
                        )
                    ):
                        for n_ir in notes:
                            n_ir.effects.staccato = True

                if ev_had_explicit_dead and not ev_had_null_fret and notes and all(n.effects.dead_note for n in notes):
                    explicit_dead_evs.add(ev_idx)

                beat = BeatIR(
                    duration=dur,
                    notes=notes,
                    is_rest=(len(notes) == 0),
                    start_tick_in_measure=start_tick,
                    confidence=0.95,
                )
                if len(notes) == 0 and any(
                    isinstance(rn, dict) and not isinstance(rn.get("string"), int)
                    for rn in disambig_notes
                ):
                    dropped_invalid_string_beat_ids.add(id(beat))

            for ev_eff in ev.get("effects") or []:
                if isinstance(ev_eff, str):
                    _apply_event_effect_token(beat, ev_eff, num_strings, include_chords=include_chords)

            beats.append(beat)
            cum_parsed_precise += duration_to_precise(dur)

        # 3. Resolve local & cross-measure relations (tie, hammer, slide, pm, let)
        raw_rels = obs.get("relations") if isinstance(obs.get("relations"), list) else []
        next_open = _OpenSpanState()
        incoming_tie_notes_b0: set[int] = set()  # note indices in beats[0] with start == "left" tie
        local_tie_sources: dict[int, int] = {}  # dst ev_idx -> src ev_idx

        # Track which events originally had any printed integer fret (non-null, non-dead)
        printed_int_evs: set[int] = set()
        for (ev_i, n_i), n_obj in note_lookup.items():
            if (ev_i, n_i) not in null_fret_notes and not n_obj.effects.dead_note:
                printed_int_evs.add(ev_i)

        all_visual_bends: list[DetectedVisualBend] = (
            list(item.visual_bends)
            if item.visual_bends
            else ([item.visual_bend] if item.visual_bend is not None else [])
        )
        has_measure_bend = bool(all_visual_bends) or any(
            bool(n.effects.bend) for b in beats for n in b.notes
        )

        # Pre-map beat indices to visual stem X ratios when exact 1:1 alignment exists
        tie_stem_x_for_bi: dict[int, float] = {}
        if item.visual_glyphs is not None and item.visual_glyphs.stem_x_ratios:
            _t_sxs = item.visual_glyphs.stem_x_ratios
            _t_nrb = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
            if len(_t_sxs) == len(_t_nrb):
                tie_stem_x_for_bi = {bi: _t_sxs[k] for k, bi in enumerate(_t_nrb)}
            elif len(_t_sxs) == len(beats):
                tie_stem_x_for_bi = {bi: _t_sxs[bi] for bi in range(len(beats))}

        def _beat_x_est(ev_i: int) -> float:
            if ev_i in tie_stem_x_for_bi:
                return tie_stem_x_for_bi[ev_i]
            if 0 <= ev_i < len(beats) and beats[ev_i].start_tick_in_measure is not None:
                return float(beats[ev_i].start_tick_in_measure) / float(meas_ticks_for_x)
            return (ev_i + 0.5) / max(1, len(beats))

        for rel in raw_rels:
            if not isinstance(rel, dict):
                continue
            kind = rel.get("kind")
            r_start = rel.get("start")
            r_end = rel.get("end")

            # Note-to-note relations: tie / hammer / sl / ss (plus unnamed curve arcs to hidden-fret ties)
            is_curve_tie = kind is None and rel.get("shape") == "curve"
            if kind in ("tie", "hammer", "sl", "ss") or is_curve_tie:
                eff_note_kind = "tie" if is_curve_tie else kind
                # Incoming cross-measure tie: start == "left", end == [v, ev_idx, note_idx]
                if eff_note_kind == "tie" and r_start == "left" and isinstance(r_end, list) and len(r_end) == 3:
                    v, ev_i, n_i = r_end
                    if (v is None or v == primary_voice_id) and (ev_i, n_i) in note_lookup:
                        target_note = note_lookup[(ev_i, n_i)]
                        if ev_i == 0:
                            incoming_tie_notes_b0.add(n_i)
                        if (ev_i, n_i) in null_fret_notes and target_note.string in open_state.outgoing_ties_by_string:
                            target_note.fret = open_state.outgoing_ties_by_string[target_note.string]
                            target_note.tied = True
                            target_note.effects.dead_note = False
                            target_note.effects.ghost_note = False
                        elif eff_note_kind == "tie" and not is_curve_tie:
                            target_note.tied = True
                            target_note.effects.dead_note = False
                            target_note.effects.ghost_note = False
                # Outgoing cross-measure tie: start == [v, ev_idx, note_idx], end == "right"
                elif eff_note_kind == "tie" and r_end == "right" and isinstance(r_start, list) and len(r_start) == 3:
                    v, ev_i, n_i = r_start
                    if (v is None or v == primary_voice_id) and (ev_i, n_i) in note_lookup:
                        src_note = note_lookup[(ev_i, n_i)]
                        next_open.outgoing_ties_by_string[src_note.string] = src_note.fret
                # Local note-to-note relation
                elif isinstance(r_start, list) and len(r_start) == 3 and isinstance(r_end, list) and len(r_end) == 3:
                    v1, e1, n1 = r_start
                    v2, e2, n2 = r_end
                    src = note_lookup.get((e1, n1)) if (v1 is None or v1 == primary_voice_id) else None
                    dst = note_lookup.get((e2, n2)) if (v2 is None or v2 == primary_voice_id) else None
                    if eff_note_kind == "tie" and dst is not None:
                        # If VLM mis-indexed note_index in a chord tie (src.string != dst.string),
                        # retarget dst to the note on src.string in beats[e2] (preferring null_fret_notes).
                        if src is not None and src.string != dst.string:
                            alt_match: tuple[int, NoteIR] | None = None
                            for (lk_e, lk_n), lk_obj in note_lookup.items():
                                if lk_e == e2 and lk_obj.string == src.string:
                                    if (lk_e, lk_n) in null_fret_notes:
                                        alt_match = (lk_n, lk_obj)
                                        break
                                    if alt_match is None:
                                        alt_match = (lk_n, lk_obj)
                            if alt_match is None:
                                continue
                            n2, dst = alt_match

                        # Reject phantom or oblique-bend-cutoff ties from a pure hidden-fret beat into
                        # a printed-fret beat (e.g. Bar 37/168/184 b4->b5, or Bar 6..24 bent S2 b1->b2):
                        # in TAB notation, chained sustain ties target another hidden-fret beat, never a
                        # freshly printed fret/chord beat or an explicit dead-note ('X') beat.
                        if e2 in explicit_dead_evs:
                            continue
                        if e1 not in printed_int_evs and e2 in printed_int_evs:
                            continue

                        if (e2, n2) in null_fret_notes and src is not None:
                            dst.fret = src.fret
                            dst.tied = True
                            dst.effects.dead_note = False
                            dst.effects.ghost_note = False
                            dst.effects.hammer = False
                            if e2 > e1:
                                local_tie_sources[e2] = e1
                        elif not is_curve_tie:
                            # Reject hallucinated local ties onto a printed-fret beat when
                            # visual tie verifier sees no interior tie arc between e1 and e2
                            # (e.g. Bar 58/164..167 parenthesized b0 -> printed b1).
                            allow_printed_local_tie = True
                            if e2 in printed_int_evs and item.visual_ties is not None:
                                gap_x = 0.5 * (_beat_x_est(e1) + _beat_x_est(e2))
                                allow_printed_local_tie = any(
                                    abs(ax - gap_x) <= 0.14
                                    for ax in item.visual_ties.interior_arc_x_ratios
                                )
                            if allow_printed_local_tie:
                                dst.tied = True
                                dst.effects.dead_note = False
                                dst.effects.ghost_note = False
                                dst.effects.hammer = False
                                if e2 > e1:
                                    local_tie_sources[e2] = e1
                    elif eff_note_kind == "hammer" and src is not None:
                        src.effects.hammer = True
                    elif eff_note_kind in ("sl", "ss") and src is not None:
                        src.effects.slide = True

            # Span relations: pm (palm mute) / let (let ring)
            elif kind in ("pm", "let") or (kind is None and (open_state.pm_active or open_state.let_ring_active)):
                eff_kind = kind
                if eff_kind is None:
                    eff_kind = "pm" if open_state.pm_active else "let"

                ev_from = 0
                ev_to = len(beats) - 1
                if isinstance(r_start, list) and len(r_start) >= 2 and isinstance(r_start[1], int):
                    ev_from = max(0, r_start[1])
                elif r_start == "left":
                    ev_from = 0

                if r_end == "right":
                    ev_to = len(beats) - 1
                    if eff_kind == "pm":
                        next_open.pm_active = True
                    elif eff_kind == "let":
                        next_open.let_ring_active = True
                elif r_end is None:
                    ev_to = ev_from
                elif isinstance(r_end, list) and len(r_end) >= 2 and isinstance(r_end[1], int):
                    ev_to = min(len(beats) - 1, r_end[1])

                # In 'both' mode, visually align printed above-TAB labels & dashed spans
                # ('P.M. ----|', 'let ring') onto the exact TAB beat columns whenever the
                # detected TAB column count matches the measure's non-rest beat count 1:1.
                if (
                    item.mode == "both"
                    and item.visual_both_features is not None
                    and isinstance(r_start, list)
                ):
                    vb_lbl = item.visual_both_features
                    non_rest_bis_lbl = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
                    if vb_lbl.tab_beat_count == len(non_rest_bis_lbl) and non_rest_bis_lbl:
                        raw_spans = (
                            vb_lbl.above_tab_label_spans
                            if vb_lbl.above_tab_label_spans
                            else tuple((idx_l, idx_l) for idx_l in vb_lbl.above_tab_label_beat_indices)
                        )
                        beat_spans = [
                            (non_rest_bis_lbl[s], non_rest_bis_lbl[e])
                            for s, e in raw_spans
                            if 0 <= s <= e < len(non_rest_bis_lbl)
                        ]
                        if beat_spans:
                            if eff_kind == "pm":
                                pm_cands = [
                                    (vs, ve)
                                    for vs, ve in beat_spans
                                    if vs <= ev_from <= ve or abs(vs - ev_from) <= 1
                                ]
                                if pm_cands:
                                    vs, ve = min(
                                        pm_cands,
                                        key=lambda sp: (
                                            0 if sp[0] <= ev_from <= sp[1] else 1,
                                            abs(sp[0] - ev_from),
                                        ),
                                    )
                                    ev_from = vs
                                    if r_end is None:
                                        ev_to = ve
                                    elif r_end == "right":
                                        ev_to = ve
                                        if ve < len(beats) - 1:
                                            next_open.pm_active = False
                                    elif isinstance(r_end, list) and ev_to < ve:
                                        ev_to = ve
                            elif eff_kind == "let" and r_end is None:
                                lbl_starts = [vs for vs, _ in beat_spans]
                                if ev_from not in lbl_starts:
                                    nearest_lbl = min(lbl_starts, key=lambda idx_l: abs(idx_l - ev_from))
                                    if abs(nearest_lbl - ev_from) == 1:
                                        ev_from = nearest_lbl
                                        ev_to = ev_from

                for b_i in range(ev_from, min(len(beats), ev_to + 1)):
                    for n in beats[b_i].notes:
                        if eff_kind == "pm":
                            n.effects.palm_mute = True
                        elif eff_kind == "let":
                            n.effects.let_ring = True

        # Incoming cross-measure tie alignment: if beat 0 is a multi-string chord where EVERY note
        # arrives via a cross-bar tie ("left") and the VLM slipped vertically by exactly +-1 string
        # relative to the previous bar's outgoing tied chord (same count & matching frets), realign it.
        if (
            beats
            and not beats[0].is_rest
            and len(beats[0].notes) >= 2
            and len(incoming_tie_notes_b0) == len(beats[0].notes)
            and len(open_state.outgoing_ties_by_string) == len(beats[0].notes)
        ):
            cur_notes_sorted = sorted(beats[0].notes, key=lambda n: n.string)
            prev_items = sorted(open_state.outgoing_ties_by_string.items())
            cur_strs = [n.string for n in cur_notes_sorted]
            prev_strs = [s for s, _ in prev_items]
            deltas = {c - p for c, p in zip(cur_strs, prev_strs)}
            if len(deltas) == 1 and next(iter(deltas)) in (-1, 1):
                if all(n.fret == pf for n, (_, pf) in zip(cur_notes_sorted, prev_items)):
                    for n, (ps, pf) in zip(cur_notes_sorted, prev_items):
                        n.string = ps
                        n.fret = pf
                        n.tied = True
                    # Keep outgoing ties consistent if this single-beat bar also ties forward
                    if len(beats) == 1 and next_open.outgoing_ties_by_string:
                        next_open.outgoing_ties_by_string = {ps: pf for ps, pf in prev_items}

        # Visual stroke-arrow verification: reject hallucinated stroke_down / stroke_up effects
        # when no vertical brush-stroke arrow exists in the crop (e.g. staccato+flag chords).
        if item.visual_stroke_arrows is not None and beats:
            for bi, b in enumerate(beats):
                if b.stroke is not None:
                    bx = _beat_x_est(bi)
                    has_arrow = any(abs(ax - bx) <= 0.14 for ax in item.visual_stroke_arrows)
                    if not has_arrow:
                        b.stroke = None

        # Beat-aligned visual X (dead-note) verification BEFORE hidden-fret tie propagation:
        # Aligns OpenCV-verified 'X' glyphs to each beat's detected vertical note stem so
        # (a) misread cutting-chord notes (e.g. Bar 27/29/31/33 b1 S4:11 -> X) flip to X,
        # (b) dropped chord dead notes (e.g. Bar 78/112/186 S5:X, Bar 153 S4/S5 X) are restored,
        # and subsequent hidden-fret & cross-bar ties inherit the complete chord cleanly!
        if item.visual_glyphs is not None and beats:
            x_map = item.visual_glyphs.x_ratios_by_string
            stem_xs = item.visual_glyphs.stem_x_ratios
            non_x_per_stem = item.visual_glyphs.non_x_strings_by_stem
            if x_map and stem_xs:
                non_rest_bis = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
                bi_to_stem: dict[int, int] = {}
                if len(stem_xs) == len(non_rest_bis):
                    bi_to_stem = {bi: k for k, bi in enumerate(non_rest_bis)}
                elif len(stem_xs) == len(beats):
                    bi_to_stem = {bi: bi for bi in range(len(beats))}
                elif len(stem_xs) >= 2 and non_rest_bis:
                    # Fallback tick-interpolated mapping (e.g. Bar 184 where OCR read hidden stem as rest)
                    ticks = [beats[bi].start_tick_in_measure for bi in non_rest_bis]
                    if all(t is not None for t in ticks):
                        t_vals = [int(t) for t in ticks if t is not None]
                        t_min, t_max = min(t_vals), max(t_vals)
                        t_span = max(1, t_max - t_min)
                        used_stems: set[int] = set()
                        for bi, tv in zip(non_rest_bis, t_vals):
                            est_x = stem_xs[0] + (stem_xs[-1] - stem_xs[0]) * ((tv - t_min) / float(t_span))
                            best_k = min(range(len(stem_xs)), key=lambda k: abs(stem_xs[k] - est_x))
                            if best_k not in used_stems and abs(stem_xs[best_k] - est_x) <= 0.06:
                                bi_to_stem[bi] = best_k
                                used_stems.add(best_k)

                if bi_to_stem:
                    tol = min(0.04, 0.40 / max(2, len(stem_xs)))
                    for s_idx, xrs in sorted(x_map.items()):
                        if not (1 <= s_idx <= num_strings):
                            continue
                        for xr in xrs:
                            best_bi = min(bi_to_stem, key=lambda bi: abs(stem_xs[bi_to_stem[bi]] - xr))
                            stem_k = bi_to_stem[best_bi]
                            if abs(stem_xs[stem_k] - xr) > tol:
                                continue
                            b = beats[best_bi]
                            existing = next((n for n in b.notes if n.string == s_idx), None)
                            if existing is not None:
                                if existing.tied or existing.effects.dead_note:
                                    continue
                                # If solo beat had its real fret displaced by 1 string onto this 'X' string
                                # (e.g. Bar 153 b0/b3 S5:5 read on S4), rescue fret onto ink-bearing neighbor!
                                if (
                                    len(b.notes) == 1
                                    and existing.fret > 0
                                    and stem_k < len(non_x_per_stem)
                                ):
                                    occ_neighbors = non_x_per_stem[stem_k]
                                    for adj_s in (s_idx + 1, s_idx - 1):
                                        if 1 <= adj_s <= num_strings and adj_s in occ_neighbors:
                                            b.notes.append(
                                                NoteIR(
                                                    string=adj_s,
                                                    fret=existing.fret,
                                                    effects=existing.effects.model_copy(),
                                                    confidence=0.85,
                                                )
                                            )
                                            break
                                existing.fret = 0
                                existing.effects.dead_note = True
                                existing.effects.slide = False
                                existing.effects.hammer = False
                                existing.effects.bend = None
                                b.notes.sort(key=lambda n: n.string)
                            else:
                                # Restore dropped dead note (or convert misread rest beat with stem into X)
                                if b.is_rest and len(stem_xs) != len(beats):
                                    continue
                                b.is_rest = False
                                b.notes.append(
                                    NoteIR(
                                        string=s_idx,
                                        fret=0,
                                        effects=NoteEffectIR(dead_note=True),
                                        confidence=0.90,
                                    )
                                )
                                b.notes.sort(key=lambda n: n.string)

        def _is_unresolved_null_note(ev_idx: int, n_obj: NoteIR) -> bool:
            if n_obj.tied or n_obj.effects.dead_note:
                return False
            return any(
                note_lookup.get((lk_e, lk_n)) is n_obj
                for lk_e, lk_n in null_fret_notes
                if lk_e == ev_idx
            )

        # Full-chord in-measure hidden-fret tie propagation: when score_ocr stops emitting tie
        # relations after 4 strings on a 5–6 string chord (e.g. Bar 37/70/168 b3->b4 or Bar 175
        # b0->b1->b2), propagate ALL valid strings from the source beat onto the pure hidden-fret
        # beat (excluding unresolved null-fret notes in the source beat).
        for e2, e1 in sorted(local_tie_sources.items()):
            if (
                0 <= e1 < e2 < len(beats)
                and e2 not in printed_int_evs
                and e2 not in explicit_dead_evs
                and not beats[e1].is_rest
                and beats[e1].notes
            ):
                valid_src_notes = [
                    src_n for src_n in beats[e1].notes if not _is_unresolved_null_note(e1, src_n)
                ]
                if not valid_src_notes:
                    continue
                beats[e2].notes = [
                    NoteIR(
                        string=src_n.string,
                        fret=src_n.fret,
                        tied=True,
                        effects=NoteEffectIR(),
                        confidence=0.95,
                    )
                    for src_n in sorted(valid_src_notes, key=lambda n: n.string)
                ]
                beats[e2].is_rest = False
                for key in [k for k in null_fret_notes if k[0] == e2]:
                    null_fret_notes.discard(key)

        # Visual-arc same-string null-fret tie recovery: when score_ocr emits a pure hidden-fret
        # beat (all notes have fret=None, e.g. Bar 6..24 b3 or Bar 184 b4) without explicit tie
        # relations (or misreads the tie arc as 'hammer'), resolve each null-fret note matching the
        # immediately preceding beat's string whenever OpenCV confirms an interior tie arc in the gap!
        if item.visual_ties is not None and item.visual_ties.interior_arc_x_ratios and len(beats) >= 2:
            stem_x_for_bi: dict[int, float] = {}
            if item.visual_glyphs is not None and item.visual_glyphs.stem_x_ratios:
                sxs = item.visual_glyphs.stem_x_ratios
                nrb = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
                if len(sxs) == len(nrb):
                    stem_x_for_bi = {bi: sxs[k] for k, bi in enumerate(nrb)}
                elif len(sxs) == len(beats):
                    stem_x_for_bi = {bi: sxs[bi] for bi in range(len(beats))}
            for ev_i in range(1, len(beats)):
                if ev_i in printed_int_evs:
                    continue
                prev_b = beats[ev_i - 1]
                cur_b = beats[ev_i]
                if prev_b.is_rest or not prev_b.notes or cur_b.is_rest or not cur_b.notes:
                    continue
                unres_keys = [
                    (ev_i, n_i)
                    for (e_k, n_i) in null_fret_notes
                    if e_k == ev_i
                    and (ev_i, n_i) in note_lookup
                    and not note_lookup[(ev_i, n_i)].tied
                    and not note_lookup[(ev_i, n_i)].effects.dead_note
                ]
                if not unres_keys:
                    continue
                x1 = stem_x_for_bi.get(ev_i - 1, _beat_x_est(ev_i - 1))
                x2 = stem_x_for_bi.get(ev_i, _beat_x_est(ev_i))
                mid_x = 0.5 * (x1 + x2)
                has_arc = any(
                    abs(ax - mid_x) <= 0.14 or (x1 - 0.03 <= ax <= x2 + 0.06)
                    for ax in item.visual_ties.interior_arc_x_ratios
                )
                if not has_arc:
                    continue
                # Only match strings that ACTUALLY survive in prev_b (excluding unresolved null notes in prev_b!)
                prev_valid_by_str = {
                    n.string: n
                    for n_idx_p, n in enumerate(prev_b.notes)
                    if not (
                        any(
                            note_lookup.get((ev_i - 1, lk_n)) is n
                            and (ev_i - 1, lk_n) in null_fret_notes
                            and not n.tied
                            and not n.effects.dead_note
                            for lk_e, lk_n in null_fret_notes
                            if lk_e == ev_i - 1
                        )
                    )
                }
                recovered_strings: set[int] = set()
                for key in unres_keys:
                    n_obj = note_lookup[key]
                    if n_obj.string in prev_valid_by_str:
                        src_p = prev_valid_by_str[n_obj.string]
                        n_obj.fret = src_p.fret
                        n_obj.tied = True
                        n_obj.effects.dead_note = False
                        n_obj.effects.ghost_note = False
                        n_obj.effects.hammer = False
                        null_fret_notes.discard(key)
                        recovered_strings.add(n_obj.string)
                # Full-chord completion for pure hidden-fret beats recovered via visual tie arc
                # (e.g. Bar 43 b3->b4 where VLM omitted S2 from e4's null-fret chord)
                if (
                    ev_i not in printed_int_evs
                    and ev_i not in explicit_dead_evs
                    and len(recovered_strings) >= 2
                    and len(prev_valid_by_str) > len(recovered_strings)
                ):
                    cur_strs = {n.string for n in cur_b.notes if n.tied}
                    added_arc_str = False
                    for s_p, src_p in sorted(prev_valid_by_str.items()):
                        if s_p not in cur_strs and not src_p.effects.dead_note:
                            cur_b.notes.append(
                                NoteIR(
                                    string=src_p.string,
                                    fret=src_p.fret,
                                    tied=True,
                                    effects=NoteEffectIR(),
                                    confidence=0.90,
                                )
                            )
                            added_arc_str = True
                    if added_arc_str:
                        cur_b.notes.sort(key=lambda n: n.string)

        # Handle unresolved null-fret notes WITHOUT inventing phantom ties:
        # - Only explicit tie relations above set tied=True.
        # - If a null-fret note sits inside a dead-note ('X') cutting chord, treat it as 'X' (dead_note)!
        # - Otherwise remove the unreadable null-fret ghost note cleanly.
        null_rest_beat_ids: set[int] = set()
        for ev_i, n_i in sorted(null_fret_notes):
            note_ir = note_lookup.get((ev_i, n_i))
            if note_ir is None or note_ir.tied or note_ir.effects.dead_note:
                continue
            beat = beats[ev_i]
            dead_mates = sum(1 for n in beat.notes if n is not note_ir and n.effects.dead_note)
            if dead_mates >= 2:
                note_ir.effects.dead_note = True
                note_ir.fret = 0
            else:
                if note_ir in beat.notes:
                    beat.notes.remove(note_ir)
                if not beat.notes:
                    beat.is_rest = True
                    null_rest_beat_ids.add(id(beat))

        # Ink-verified in-measure chord completion (runs AFTER null_fret_notes cleanup so any
        # unreadable null-fret chord string like Bar 83 b5 S6:None is cleanly restored from its
        # identical-chord neighbor whenever OpenCV visually confirms digit ink on that string!):
        if item.visual_glyphs is not None and len(beats) >= 2:
            stem_xs_ink = item.visual_glyphs.stem_x_ratios
            non_x_ink = item.visual_glyphs.non_x_strings_by_stem
            if stem_xs_ink and non_x_ink:
                non_rest_bis_ink = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
                ink_bi_to_stem: dict[int, int] = {}
                if len(stem_xs_ink) == len(non_rest_bis_ink):
                    ink_bi_to_stem = {bi: k for k, bi in enumerate(non_rest_bis_ink)}
                elif len(stem_xs_ink) == len(beats):
                    ink_bi_to_stem = {bi: bi for bi in range(len(beats))}
                for bi, stem_k in sorted(ink_bi_to_stem.items()):
                    b = beats[bi]
                    if b.is_rest or len(b.notes) < 2 or all(n.tied for n in b.notes):
                        continue
                    if stem_k >= len(non_x_ink):
                        continue
                    ink_strs = non_x_ink[stem_k]
                    if not ink_strs:
                        continue
                    cur_map = {n.string: (n.fret, n.effects.dead_note) for n in b.notes}
                    neighbor_bis: list[int] = []
                    for step in (1, -1):
                        j = bi + step
                        while 0 <= j < len(beats) and (beats[j].is_rest or not beats[j].notes):
                            j += step
                        if 0 <= j < len(beats):
                            neighbor_bis.append(j)
                    for nb_bi in neighbor_bis:
                        nb = beats[nb_bi]
                        if len(nb.notes) <= len(b.notes) or all(n.tied for n in nb.notes):
                            continue
                        nb_map = {n.string: (n.fret, n.effects.dead_note) for n in nb.notes}
                        if all(nb_map.get(s) == val for s, val in cur_map.items()):
                            added_ink = False
                            for nb_n in nb.notes:
                                if (
                                    nb_n.string not in cur_map
                                    and not nb_n.effects.dead_note
                                    and nb_n.string in ink_strs
                                ):
                                    b.notes.append(
                                        NoteIR(
                                            string=nb_n.string,
                                            fret=nb_n.fret,
                                            effects=NoteEffectIR(),
                                            confidence=0.90,
                                        )
                                    )
                                    cur_map[nb_n.string] = (nb_n.fret, False)
                                    added_ink = True
                            if added_ink:
                                b.notes.sort(key=lambda n: n.string)
                            break

        # Single-string 1-line vertical shift verification (e.g. Bar 33/88 where VLM placed a
        # single note on S2 while OpenCV confirms real digit ink ONLY on adjacent S1):
        # Requires exact 1:1 stem-to-beat alignment and propagates to any local tied continuation.
        if item.visual_glyphs is not None and beats:
            s_xs = item.visual_glyphs.stem_x_ratios
            non_x_ink_shift = item.visual_glyphs.non_x_strings_by_stem
            non_rest_bis_shift = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
            if s_xs and len(s_xs) == len(non_rest_bis_shift) and len(non_x_ink_shift) == len(s_xs):
                for stem_k, bi in enumerate(non_rest_bis_shift):
                    b = beats[bi]
                    if len(b.notes) != 1:
                        continue
                    note_s = b.notes[0]
                    if note_s.tied or note_s.effects.dead_note:
                        continue
                    ink_strs = non_x_ink_shift[stem_k]
                    if not ink_strs or note_s.string in ink_strs:
                        continue
                    adj_hits = [
                        adj_s
                        for adj_s in (note_s.string - 1, note_s.string + 1)
                        if 1 <= adj_s <= num_strings and adj_s in ink_strs
                    ]
                    if len(adj_hits) == 1 and len(ink_strs) == 1:
                        old_s, new_s = note_s.string, adj_hits[0]
                        note_s.string = new_s
                        # Propagate string shift to any local hidden-fret tied beat chained from bi
                        shifted_src = {bi}
                        for dst_e, src_e in sorted(local_tie_sources.items()):
                            if src_e in shifted_src and 0 <= dst_e < len(beats):
                                for dn in beats[dst_e].notes:
                                    if dn.string == old_s and dn.tied:
                                        dn.string = new_s
                                shifted_src.add(dst_e)
                        if old_s in next_open.outgoing_ties_by_string and (len(beats) - 1) in shifted_src:
                            fret_out = next_open.outgoing_ties_by_string.pop(old_s)
                            next_open.outgoing_ties_by_string[new_s] = fret_out

        # Visual X-vs-0 dead-note correction: when score_ocr reads an oval-wrapped or parenthesized
        # dead-note 'X' / '(X)' as open-string fret 0 (or omits it on a single-beat whole-note bar),
        # restore dead_note=True whenever that beat's column has unmistakable 'X' and zero '0'.
        if item.visual_glyphs is not None:
            x_map = item.visual_glyphs.x_ratios_by_string
            z_map = item.visual_glyphs.zero_ratios_by_string
            zx_stems = item.visual_glyphs.stem_x_ratios
            zx_bi_to_stem: dict[int, int] = {}
            if len(beats) > 1 and zx_stems:
                zx_nrb = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
                if len(zx_stems) == len(zx_nrb):
                    zx_bi_to_stem = {bi: k for k, bi in enumerate(zx_nrb)}
                elif len(zx_stems) == len(beats):
                    zx_bi_to_stem = {bi: bi for bi in range(len(beats))}
            zx_tol = min(0.045, 0.40 / max(2, len(zx_stems))) if zx_stems else 0.05
            for bi, b in enumerate(beats):
                for n in b.notes:
                    if n.fret != 0 or n.tied or n.effects.dead_note:
                        continue
                    x_list = x_map.get(n.string)
                    z_list = z_map.get(n.string) or ()
                    if not x_list:
                        continue
                    if len(beats) > 1 and bi in zx_bi_to_stem:
                        bx_pos = zx_stems[zx_bi_to_stem[bi]]
                        has_local_x = any(abs(xr - bx_pos) <= zx_tol for xr in x_list)
                        has_local_z = any(abs(zr - bx_pos) <= zx_tol for zr in z_list)
                        if has_local_x and not has_local_z:
                            n.effects.dead_note = True
                    elif len(beats) == 1 and not z_list:
                        n.effects.dead_note = True
            if len(beats) == 1 and not beats[0].is_rest and beats[0].notes:
                present_strings = {n.string for n in beats[0].notes}
                added = False
                for s_idx, x_list in sorted(x_map.items()):
                    if (
                        1 <= s_idx <= num_strings
                        and len(x_list) == 1
                        and not z_map.get(s_idx)
                        and s_idx not in present_strings
                    ):
                        beats[0].notes.append(
                            NoteIR(
                                string=s_idx,
                                fret=0,
                                effects=NoteEffectIR(dead_note=True),
                                confidence=0.90,
                            )
                        )
                        added = True
                if added:
                    beats[0].notes.sort(key=lambda n: n.string)

        # Cross-measure full-chord incoming tie verification & completion:
        # Combine visual right-barline arcs from the previous measure with visual left-barline arcs
        # of this measure so all 5–6 strings of parenthesized chord ties (including '(X)') are tied
        # cleanly (prioritizing tie over dead_note/ghost_note per TuxGuitar 2.0 rules).
        visual_cross_strings = open_state.right_tie_strings | (
            item.visual_ties.left_tie_strings if item.visual_ties is not None else frozenset()
        )
        if beats and not beats[0].is_rest and beats[0].notes and open_state.last_beat_notes_by_string:
            if visual_cross_strings:
                for n in beats[0].notes:
                    if n.string in visual_cross_strings and n.string in open_state.last_beat_notes_by_string:
                        prev_fret, prev_dead = open_state.last_beat_notes_by_string[n.string]
                        if (n.effects.dead_note and (prev_dead or prev_fret == 0)) or (
                            not n.effects.dead_note and n.fret == prev_fret
                        ):
                            n.fret = prev_fret
                            n.tied = True
                            n.effects.dead_note = False
                            n.effects.ghost_note = False
                # Back-fill: if >=2 notes on beat 0 are visually tied from prev bar's last beat,
                # and another note on beat 0 ALSO has a visual cross-bar tie arc on its string but
                # was dropped by OCR on prev bar's last beat (e.g. Bar 69/167 b7 missing S5:6),
                # restore it on prev bar's last beat so the full 6-string chord ties cleanly!
                if (
                    track_measures
                    and track_measures[-1].beats
                    and not track_measures[-1].beats[-1].is_rest
                    and sum(1 for n in beats[0].notes if n.tied) >= 2
                ):
                    prev_last_beat = track_measures[-1].beats[-1]
                    prev_strs = {pn.string for pn in prev_last_beat.notes}
                    backfilled = False
                    for n in beats[0].notes:
                        if (
                            n.string in visual_cross_strings
                            and n.string not in prev_strs
                        ):
                            prev_last_beat.notes.append(
                                NoteIR(
                                    string=n.string,
                                    fret=0 if n.effects.dead_note else n.fret,
                                    effects=NoteEffectIR(dead_note=n.effects.dead_note),
                                    confidence=0.90,
                                )
                            )
                            prev_strs.add(n.string)
                            n.fret = 0 if n.effects.dead_note else n.fret
                            n.tied = True
                            n.effects.dead_note = False
                            n.effects.ghost_note = False
                            backfilled = True
                    if backfilled:
                        prev_last_beat.notes.sort(key=lambda pn: pn.string)
                # Cross-bar N-1/N chord tie reconciliation: if >=3 strings match & tie across the
                # barline while exactly 1 string disagrees (e.g. oval whole-note fret misread in prev bar),
                # reconcile prev bar's fret to match beat 0's clear parenthesized fret and tie it!
                if (
                    track_measures
                    and track_measures[-1].beats
                    and not track_measures[-1].beats[-1].is_rest
                ):
                    prev_last_b = track_measures[-1].beats[-1]
                    prev_by_s = {pn.string: pn for pn in prev_last_b.notes if not pn.effects.dead_note}
                    cur_by_s = {n.string: n for n in beats[0].notes if not n.effects.dead_note}
                    common_s = sorted(set(prev_by_s) & set(cur_by_s))
                    if len(common_s) >= 3:
                        mismatched_s = [s for s in common_s if prev_by_s[s].fret != cur_by_s[s].fret]
                        tied_match_s = [
                            s for s in common_s if prev_by_s[s].fret == cur_by_s[s].fret and cur_by_s[s].tied
                        ]
                        if (
                            len(mismatched_s) == 1
                            and len(tied_match_s) >= max(3, len(common_s) - 1)
                            and (
                                mismatched_s[0] in visual_cross_strings
                                or (len(track_measures[-1].beats) == 1 and len(common_s) >= 4)
                            )
                        ):
                            ms = mismatched_s[0]
                            if len(track_measures[-1].beats) == 1 and not prev_by_s[ms].tied:
                                prev_by_s[ms].fret = cur_by_s[ms].fret
                            else:
                                cur_by_s[ms].fret = prev_by_s[ms].fret
                            cur_by_s[ms].tied = True
                            cur_by_s[ms].effects.dead_note = False
                            cur_by_s[ms].effects.ghost_note = False
                # If beat 0 is a pure incoming tied chord, restore any visually tied string dropped by OCR
                if all(n.tied for n in beats[0].notes):
                    cur_b0_strings = {n.string for n in beats[0].notes}
                    restored = False
                    for s_idx in sorted(visual_cross_strings):
                        if (
                            1 <= s_idx <= num_strings
                            and s_idx not in cur_b0_strings
                            and s_idx in open_state.last_beat_notes_by_string
                        ):
                            prev_fret, _ = open_state.last_beat_notes_by_string[s_idx]
                            beats[0].notes.append(
                                NoteIR(
                                    string=s_idx,
                                    fret=prev_fret,
                                    tied=True,
                                    effects=NoteEffectIR(),
                                    confidence=0.90,
                                )
                            )
                            restored = True
                    if restored:
                        beats[0].notes.sort(key=lambda n: n.string)
            elif item.visual_ties is None and len(incoming_tie_notes_b0) >= 2:
                # No-image fallback: complete partial multi-string cross-measure ties from OCR
                for n in beats[0].notes:
                    if n.string in open_state.last_beat_notes_by_string:
                        prev_fret, prev_dead = open_state.last_beat_notes_by_string[n.string]
                        if (n.effects.dead_note and (prev_dead or prev_fret == 0)) or (
                            not n.effects.dead_note and n.fret == prev_fret
                        ):
                            n.fret = prev_fret
                            n.tied = True
                            n.effects.dead_note = False
                            n.effects.ghost_note = False

        # Visual tremolo-picking (// or ///) fallback: attach tremolo_picking (16 or 32) onto the
        # matching beat and remove any hallucinated chord note on the string occluded by the slashes.
        if item.visual_tremolos and beats:
            meas_ticks = max(1, cur_ts.measure_ticks())
            for trem in item.visual_tremolos:
                # Candidate non-rest beats (preferring beats with at least one non-tied origin note)
                origin_cands = [
                    (bi, b)
                    for bi, b in enumerate(beats)
                    if not b.is_rest and b.notes and any(not n.tied for n in b.notes)
                ]
                if not origin_cands:
                    origin_cands = [
                        (bi, b) for bi, b in enumerate(beats) if not b.is_rest and b.notes
                    ]
                if not origin_cands:
                    continue

                def _beat_x_dist(pair: tuple[int, BeatIR]) -> float:
                    bi, b = pair
                    if b.start_tick_in_measure is not None:
                        est_x = float(b.start_tick_in_measure) / float(meas_ticks)
                    else:
                        est_x = (bi + 0.5) / max(1, len(beats))
                    return abs(est_x - trem.stem_x_ratio)

                target_bi, target_beat = min(origin_cands, key=_beat_x_dist)

                # If the // slashes sit directly on a string line and score_ocr hallucinated a duplicate
                # bottom chord note on that occluded string, strip it and align any immediate tied beat.
                occ = trem.occupied_string
                if occ is not None and len(target_beat.notes) >= 2:
                    by_str = {n.string: n for n in target_beat.notes}
                    if (
                        occ in by_str
                        and occ == max(by_str)
                        and (occ - 1) in by_str
                        and by_str[occ].fret == by_str[occ - 1].fret
                    ):
                        real_fret = by_str[occ - 1].fret
                        target_beat.notes = [n for n in target_beat.notes if n.string != occ]
                        # Also repair immediate tied continuation beat if it copied string `occ`
                        if target_bi + 1 < len(beats):
                            nxt_b = beats[target_bi + 1]
                            nxt_strs = {n.string for n in nxt_b.notes}
                            if occ in nxt_strs:
                                if (occ - 1) not in nxt_strs:
                                    for n in nxt_b.notes:
                                        if n.string == occ and n.tied:
                                            n.string = occ - 1
                                            n.fret = real_fret
                                else:
                                    nxt_b.notes = [
                                        n for n in nxt_b.notes if not (n.string == occ and n.tied)
                                    ]
                                if occ in next_open.outgoing_ties_by_string:
                                    next_open.outgoing_ties_by_string.pop(occ, None)
                                    next_open.outgoing_ties_by_string[occ - 1] = real_fret

                for n in target_beat.notes:
                    if n.effects.tremolo_picking is None:
                        n.effects.tremolo_picking = trem.tremolo_duration

        # Visual bend-arrow fallback: attach clean TuxGuitar bends for ALL visually detected bend
        # arrows in the measure (supporting multi-bend measures, unison bends, and cross-bar holds).
        if all_visual_bends and beats:
            already_has_bend = any(bool(n.effects.bend) for b in beats for n in b.notes)
            if not already_has_bend:
                bend_stem_x: dict[int, float] = {}
                if item.visual_glyphs is not None and item.visual_glyphs.stem_x_ratios:
                    b_sxs = item.visual_glyphs.stem_x_ratios
                    b_nrb = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
                    if len(b_sxs) == len(b_nrb):
                        bend_stem_x = {bi: b_sxs[k] for k, bi in enumerate(b_nrb)}
                    elif len(b_sxs) == len(beats):
                        bend_stem_x = {bi: b_sxs[bi] for bi in range(len(beats))}

                used_bend_bis: set[int] = set()
                for vb in all_visual_bends:
                    tip_x = vb.tip_x_ratio
                    start_x = vb.start_x_ratio
                    cand_beats = [
                        (bi, b)
                        for bi, b in enumerate(beats)
                        if bi not in used_bend_bis
                        and not b.is_rest
                        and bend_stem_x.get(bi, _beat_x_est(bi)) <= tip_x + 0.05
                        and any(not n.effects.dead_note and not n.tied for n in b.notes)
                    ]
                    if not cand_beats:
                        cand_beats = [
                            (bi, b)
                            for bi, b in enumerate(beats)
                            if bi not in used_bend_bis
                            and not b.is_rest
                            and any(not n.effects.dead_note for n in b.notes)
                        ]
                    if not cand_beats:
                        continue

                    if len(all_visual_bends) == 1:
                        target_bi, target_b = cand_beats[0]
                    else:
                        target_bi, target_b = min(
                            cand_beats,
                            key=lambda pair: abs(bend_stem_x.get(pair[0], _beat_x_est(pair[0])) - start_x)
                            + (0.0 if bend_stem_x.get(pair[0], _beat_x_est(pair[0])) <= start_x + 0.04 else 0.12),
                        )
                    used_bend_bis.add(target_bi)

                    non_dead = [n for n in target_b.notes if not n.effects.dead_note]
                    if not non_dead:
                        continue
                    if len(non_dead) == 1:
                        origin_note = non_dead[0]
                    elif len(non_dead) == 2:
                        n_hi, n_lo = sorted(non_dead, key=lambda n: n.string)
                        # Unison bend pair (e.g. S1:13 + S2:15, S1:14 + S2:16): lower string bends up!
                        if n_lo.string == n_hi.string + 1 and n_lo.fret > n_hi.fret:
                            origin_note = n_lo
                        elif vb.target_string is not None and any(n.string == vb.target_string for n in non_dead):
                            origin_note = next(n for n in non_dead if n.string == vb.target_string)
                        else:
                            origin_note = next((n for n in non_dead if not n.tied), non_dead[0])
                    else:
                        if vb.target_string is not None and any(n.string == vb.target_string for n in non_dead):
                            origin_note = next(n for n in non_dead if n.string == vb.target_string)
                        else:
                            origin_note = next((n for n in non_dead if not n.tied), non_dead[0])

                    qt = vb.quarter_tones
                    origin_note.effects.bend = [
                        BendPointIR(position=0, value=0),
                        BendPointIR(position=6, value=qt),
                        BendPointIR(position=12, value=qt),
                    ]
                    # Clear spurious 'hammer' if score_ocr mistook the bend curve for a hammer-on
                    if origin_note.effects.hammer:
                        origin_note.effects.hammer = False

                    # Cross-bar sustained bend propagation (e.g. Bar 150 whole-note -> Bar 151 tied bend):
                    # If beat 0's bent note is tied from a single-beat sustained measure right before it,
                    # propagate the bend onto the origin note in the preceding measure too.
                    if (
                        target_bi == 0
                        and origin_note.tied
                        and track_measures
                        and len(track_measures[-1].beats) == 1
                        and not track_measures[-1].beats[0].is_rest
                    ):
                        prev_origin = next(
                            (
                                pn
                                for pn in track_measures[-1].beats[0].notes
                                if pn.string == origin_note.string
                                and pn.fret == origin_note.fret
                                and not pn.effects.dead_note
                            ),
                            None,
                        )
                        if prev_origin is not None and not prev_origin.effects.bend:
                            prev_origin.effects.bend = [
                                BendPointIR(position=0, value=0),
                                BendPointIR(position=6, value=qt),
                                BendPointIR(position=12, value=qt),
                            ]

        # General visual-timeline rhythm & beat-count reconciler:
        # When BOTH measure duration != exact time-signature length AND OCR stemmed-beat count !=
        # OpenCV stem count, reconcile using visual stems + rests BEFORE validator blindly shrinks/pads!
        # Any auto-corrected measure records a warning so review.html / low_confidence_report flag it.
        if item.visual_glyphs is not None and item.visual_glyphs.stem_x_ratios and beats:
            m_len_precise = cur_ts.numerator * (WHOLE_PRECISE_DURATION // cur_ts.denominator)
            cur_precise = sum(duration_to_precise(b.duration) for b in beats)
            ocr_stemmed_bis = [
                bi for bi, b in enumerate(beats) if not b.is_rest and b.notes and b.duration.value != 1
            ]
            n_vis_stems = len(item.visual_glyphs.stem_x_ratios)

            def _beat_sig(b: BeatIR) -> tuple[Any, ...]:
                if b.is_rest or not b.notes:
                    return ("R", b.duration.value, b.duration.dotted, b.duration.double_dotted)
                return (
                    "S",
                    b.duration.value,
                    b.duration.dotted,
                    b.duration.double_dotted,
                    tuple((n.string, n.fret, n.effects.dead_note) for n in b.notes),
                )

            if cur_precise < m_len_precise and len(ocr_stemmed_bis) == n_vis_stems:
                # Half-note stem duration recovery: when the measure is short by exactly a quarter
                # note (e.g. Bar 139: q + h + e + e misread as q + q + e + e) and OpenCV confirms
                # a short half-note stem sitting strictly below string 6 on a quarter-note beat,
                # upgrade that beat from /4 to /2!
                half_xs = item.visual_glyphs.half_note_stem_x_ratios
                if half_xs:
                    sxs_h = item.visual_glyphs.stem_x_ratios
                    q_precise = WHOLE_PRECISE_DURATION // 4
                    gap_h = m_len_precise - cur_precise
                    if gap_h > 0 and gap_h % q_precise == 0:
                        h_tol = min(0.04, 0.40 / max(2, len(sxs_h)))
                        for stem_k, bi in enumerate(ocr_stemmed_bis):
                            if gap_h < q_precise:
                                break
                            b_h = beats[bi]
                            if (
                                b_h.duration.value == 4
                                and not b_h.duration.dotted
                                and not b_h.duration.double_dotted
                                and b_h.duration.tuplet_enters == 1
                                and any(abs(sxs_h[stem_k] - hx) <= h_tol for hx in half_xs)
                            ):
                                b_h.duration.value = 2
                                gap_h -= q_precise
                                cur_precise += q_precise
            if cur_precise > m_len_precise and len(ocr_stemmed_bis) == n_vis_stems:
                # 3:2 triplet recovery: when exact stem count matches OCR beat count (no extra beat)
                # and converting a contiguous 3-beat equal-duration group into 3:2 triplets fits
                # the measure length EXACTLY (e.g. Bar 149: h + q + q + q -> h + 3x q[3:2]).
                excess = cur_precise - m_len_precise
                trip_cands: list[int] = []
                for i in range(len(beats) - 2):
                    g3 = beats[i : i + 3]
                    if any(b.is_rest or not b.notes for b in g3):
                        continue
                    d0 = g3[0].duration
                    if (
                        d0.tuplet_enters == 1
                        and d0.tuplet_times == 1
                        and not d0.dotted
                        and not d0.double_dotted
                        and all(
                            b.duration.value == d0.value
                            and not b.duration.dotted
                            and not b.duration.double_dotted
                            and b.duration.tuplet_enters == 1
                            and b.duration.tuplet_times == 1
                            for b in g3[1:]
                        )
                        and duration_to_precise(d0) == excess
                    ):
                        trip_cands.append(i)
                if trip_cands:
                    # Prefer a triplet run where all 3 beats carry bends or sit at the tail of the bar
                    best_ti = max(
                        trip_cands,
                        key=lambda idx_t: (
                            sum(1 for b in beats[idx_t : idx_t + 3] if any(n.effects.bend for n in b.notes)),
                            idx_t,
                        ),
                    )
                    for b in beats[best_ti : best_ti + 3]:
                        b.duration.tuplet_enters = 3
                        b.duration.tuplet_times = 2
                    cur_precise = sum(duration_to_precise(b.duration) for b in beats)
            if cur_precise > m_len_precise and len(ocr_stemmed_bis) - n_vis_stems == 1:
                excess = cur_precise - m_len_precise
                dropped_slice: tuple[int, int] | None = None
                # 1. Look for a repeated 2-beat (R, S) or (S, R) pair whose exact length == excess
                for i in range(len(beats) - 1):
                    pair = beats[i : i + 2]
                    pair_stemmed = sum(
                        1 for b in pair if not b.is_rest and b.notes and b.duration.value != 1
                    )
                    if pair_stemmed != 1:
                        continue
                    if sum(duration_to_precise(b.duration) for b in pair) != excess:
                        continue
                    sig_pair = (_beat_sig(pair[0]), _beat_sig(pair[1]))
                    prev_match = (
                        i >= 2 and (_beat_sig(beats[i - 2]), _beat_sig(beats[i - 1])) == sig_pair
                    )
                    next_match = (
                        i + 3 < len(beats)
                        and (_beat_sig(beats[i + 2]), _beat_sig(beats[i + 3])) == sig_pair
                    )
                    if prev_match or next_match:
                        dropped_slice = (i, i + 2)
                        break
                # 2. Fallback: single repeated note beat whose exact length == excess
                if dropped_slice is None:
                    for i in ocr_stemmed_bis:
                        if duration_to_precise(beats[i].duration) != excess:
                            continue
                        sig_i = _beat_sig(beats[i])
                        prev_match = i >= 1 and _beat_sig(beats[i - 1]) == sig_i
                        next_match = i + 1 < len(beats) and _beat_sig(beats[i + 1]) == sig_i
                        if prev_match or next_match:
                            dropped_slice = (i, i + 1)
                            break
                if dropped_slice is not None:
                    a, b_end = dropped_slice
                    del beats[a:b_end]
                    warnings.append(
                        f"Auto-corrected excess OCR beat using visual stem count "
                        f"({len(ocr_stemmed_bis)} -> {n_vis_stems})."
                    )
            elif cur_precise < m_len_precise and n_vis_stems - len(ocr_stemmed_bis) == 1:
                gap = m_len_precise - cur_precise
                gap_parts = decompose_precise_duration(gap)
                if len(gap_parts) == 1 and sum(duration_to_precise(d) for d in gap_parts) == gap:
                    vis_events = sorted(
                        [("S", x) for x in item.visual_glyphs.stem_x_ratios]
                        + [("R", x) for x in item.visual_glyphs.rest_x_ratios],
                        key=lambda t: t[1],
                    )
                    vis_types = [t for t, _ in vis_events]
                    ocr_types = ["R" if (b.is_rest or not b.notes) else "S" for b in beats]
                    ins_idx: int | None = None
                    if len(vis_types) == len(ocr_types) + 1:
                        valid_cands = [
                            cand_i
                            for cand_i in range(len(ocr_types) + 1)
                            if ocr_types[:cand_i] + ["S"] + ocr_types[cand_i:] == vis_types
                        ]
                        if len(valid_cands) == 1:
                            ins_idx = valid_cands[0]
                        elif len(valid_cands) > 1:
                            # Disambiguate ties (e.g. 'S' before vs after an existing 'S') using
                            # visual X spacing vs cumulative musical time + incoming-tie protection.
                            vis_xs = [x for _, x in vis_events]
                            vx_span = max(1e-6, vis_xs[-1] - vis_xs[0])
                            x_norm = [(x - vis_xs[0]) / vx_span for x in vis_xs]
                            b0_is_tied = bool(beats and not beats[0].is_rest and any(n.tied for n in beats[0].notes))
                            gap_p = duration_to_precise(gap_parts[0])
                            orig_ps = [duration_to_precise(b.duration) for b in beats]

                            def _cand_cost(ci: int) -> tuple[int, float]:
                                tie_pen = 1 if (ci == 0 and b0_is_tied) else 0
                                ps = orig_ps[:ci] + [gap_p] + orig_ps[ci:]
                                cum = 0
                                starts: list[int] = []
                                for p_val in ps:
                                    starts.append(cum)
                                    cum += p_val
                                t_span = max(1, starts[-1])
                                err = sum(
                                    ((st / float(t_span)) - xn) ** 2
                                    for st, xn in zip(starts, x_norm)
                                )
                                return (tie_pen, err)

                            ins_idx = min(valid_cands, key=_cand_cost)
                    if ins_idx is not None:
                        # Borrow chord notes from nearest non-rest, non-tied neighbor beat
                        donor: BeatIR | None = None
                        for dist in range(0, len(beats)):
                            for idx_c in (ins_idx + dist, ins_idx - 1 - dist):
                                if 0 <= idx_c < len(beats):
                                    cand_b = beats[idx_c]
                                    if (
                                        not cand_b.is_rest
                                        and cand_b.notes
                                        and any(not n.tied for n in cand_b.notes)
                                    ):
                                        donor = cand_b
                                        break
                            if donor is not None:
                                break
                        if donor is not None:
                            cloned_notes = [n.model_copy(deep=True) for n in donor.notes]
                            for cn in cloned_notes:
                                cn.tied = False
                            beats.insert(
                                ins_idx,
                                BeatIR(
                                    duration=gap_parts[0],
                                    notes=cloned_notes,
                                    is_rest=False,
                                    confidence=0.80,
                                ),
                            )
                            warnings.append(
                                f"Auto-corrected missing OCR beat using visual stem/rest timeline "
                                f"({len(ocr_stemmed_bis)} -> {n_vis_stems})."
                            )

        # Beat-level staccato propagation: GuitarOCR often attaches 'stacc' only to the top
        # note of a chord; propagate staccato to every non-tied, non-dead note in that beat.
        for b in beats:
            if not b.is_rest and len(b.notes) >= 2 and any(n.effects.staccato for n in b.notes):
                for n in b.notes:
                    if not n.tied and not n.effects.dead_note:
                        n.effects.staccato = True

        # 'both'-mode enhancements (notation+TAB):
        # 1. Parenthesized tied continuation notes like '(5)' / '(2)' are often tagged as ghost_note
        #    by VLMs because Guitar Pro draws ties on the 5-line staff and parentheses on TAB.
        #    Promote any matching (string, fret) continuation to tied=True and clear ghost_note.
        # 2. Repair inconsistent event durations using exact start-tick deltas when start ticks form
        #    an exact partition of the measure into standard musical durations.
        if item.mode == "both" and beats:
            vb_feat = item.visual_both_features
            # 0-dead. Recover dead-note ('X') brushing chords when VLM emitted status="normal"
            #         events with string=null notes (causing them to collapse into phantom rests)
            #         and OpenCV visually confirms 'X' glyphs aligned 1:1 on the TAB beat columns.
            if (
                dropped_invalid_string_beat_ids
                and vb_feat is not None
                and vb_feat.beat_dead_note_strings
                and not item.is_empty_tab
            ):
                cand_nr_bis_dead = [
                    bi
                    for bi, b in enumerate(beats)
                    if (not b.is_rest and b.notes) or id(b) in dropped_invalid_string_beat_ids
                ]
                if (
                    len(cand_nr_bis_dead) == len(vb_feat.beat_dead_note_strings)
                    and len(cand_nr_bis_dead) == vb_feat.tab_beat_count
                ):
                    for nr_i, bi in enumerate(cand_nr_bis_dead):
                        b_dead = beats[bi]
                        dead_strs = [
                            s for s in vb_feat.beat_dead_note_strings[nr_i] if 1 <= s <= num_strings
                        ]
                        if id(b_dead) in dropped_invalid_string_beat_ids and dead_strs:
                            b_dead.is_rest = False
                            b_dead.notes = [
                                NoteIR(
                                    string=s,
                                    fret=0,
                                    effects=NoteEffectIR(dead_note=True),
                                    confidence=0.92,
                                )
                                for s in dead_strs
                            ]

            # 0-pre. Tied full-measure whole-note continuation recovery:
            #        If a non-empty 'both' bar was misclassified as a single full-bar rest despite
            #        visually containing a single hollow-notehead TAB column with no right-side rest,
            #        no brush stroke arrow, and incoming cross-bar tie arcs on the 5-line notation
            #        staff, recover the tied continuation chord from the previous measure's last beat.
            if (
                vb_feat is not None
                and not item.is_empty_tab
                and len(beats) == 1
                and beats[0].is_rest
                and vb_feat.tab_beat_count == 1
                and vb_feat.beat_hollow_noteheads == (True,)
                and not vb_feat.has_right_notation_rest
                and vb_feat.has_left_notation_tie_arcs
                and (not vb_feat.beat_stroke_directions or vb_feat.beat_stroke_directions == ("",))
                and open_state.last_beat_notes_by_string
            ):
                prev_non_dead = sorted(
                    (s, f)
                    for s, (f, is_dead) in open_state.last_beat_notes_by_string.items()
                    if not is_dead
                )
                full_tie_parts = decompose_precise_duration(meas_precise_len)
                if (
                    len(prev_non_dead) >= 2
                    and len(full_tie_parts) == 1
                    and duration_to_precise(full_tie_parts[0]) == meas_precise_len
                ):
                    beats = [
                        BeatIR(
                            duration=full_tie_parts[0],
                            notes=[
                                NoteIR(string=s, fret=f, tied=True, confidence=0.92)
                                for s, f in prev_non_dead
                            ],
                            is_rest=False,
                            start_tick_in_measure=0,
                            confidence=0.92,
                        )
                    ]

            # 0. Single-chord full-measure phantom-beat removal:
            #    When long cross-barline tie arcs or arpeggio arrows cause the VLM to hallucinate
            #    phantom extra beats/rests inside a measure that visually contains strictly ONE TAB
            #    chord and ZERO right-side rests on the 5-line staff:
            #    (a) Stemless whole-note chord (0 notation stems) -> collapse to single full-bar beat.
            #    (b) Beat 0 already declared full measure duration (e.g. 'w' in 4/4, 'h.' in 3/4) ->
            #        drop phantom trailing beats.
            #    (c) Single stemmed hollow full-bar note (e.g. dotted half 'h.' in 3/4 or half 'h' in
            #        2/4) confirmed by hollow notehead + matching dot + single stem -> collapse phantom
            #        short rest / duplicated chord into the single full-bar note.
            if (
                vb_feat is not None
                and vb_feat.tab_beat_count == 1
                and not vb_feat.has_right_notation_rest
            ):
                full_parts = decompose_precise_duration(meas_precise_len)
                if len(full_parts) == 1 and duration_to_precise(full_parts[0]) == meas_precise_len:
                    if not beats[0].is_rest and beats[0].notes:
                        if vb_feat.notation_stem_count == 0 and (
                            len(beats) > 1 or duration_to_precise(beats[0].duration) != meas_precise_len
                        ):
                            beats = [beats[0]]
                            beats[0].duration = full_parts[0]
                        elif len(beats) > 1 and duration_to_precise(beats[0].duration) == meas_precise_len:
                            beats = [beats[0]]
                    if (
                        len(beats) > 1
                        and full_parts[0].value == 2
                        and vb_feat.notation_stem_count == 1
                        and vb_feat.beat_hollow_noteheads == (True,)
                        and vb_feat.beat_dots == (full_parts[0].dotted,)
                    ):
                        nr_single = [b for b in beats if not b.is_rest and b.notes]
                        has_long_rest = any(b.is_rest and b.duration.value <= 4 for b in beats)
                        if nr_single and (len(nr_single) >= 2 or not has_long_rest):
                            primary_b = max(nr_single, key=lambda b: len(b.notes))
                            primary_b.duration = full_parts[0]
                            beats = [primary_b]

            # 0a-2. Drop trailing phantom rests originating solely from all-null-fret tie-arc events
            #       when visual inspection confirms there is NO rest after the last TAB beat.
            if (
                vb_feat is not None
                and not vb_feat.has_trailing_notation_rest
                and len(beats) >= 2
                and id(beats[-1]) in null_rest_beat_ids
            ):
                while len(beats) >= 2 and id(beats[-1]) in null_rest_beat_ids:
                    beats.pop()

            # 0b. Overflowing phantom duplicate chord removal:
            #     (i) All non-rest beats where BOTH TAB columns and notation stems agree on K >= 2
            #         beats, VLM emitted K + 1 beats overflowing meas_precise_len, and dropping one
            #         untied chord near-duplicate yields an EXACT duration + visual dot fit.
            #     (ii) Mixed rest/non-rest overflowing bar where VLM appended an exact trailing
            #          duplicate chord beyond tab_beat_count, and dropping it fits meas_precise_len.
            if (
                vb_feat is not None
                and vb_feat.tab_beat_count >= 2
                and sum(duration_to_precise(b.duration) for b in beats) > meas_precise_len
            ):
                if (
                    vb_feat.notation_stem_count == vb_feat.tab_beat_count
                    and len(beats) == vb_feat.tab_beat_count + 1
                    and all(not b.is_rest and b.notes for b in beats)
                ):
                    dup_drop_cands: list[int] = []
                    for k_dup in range(1, len(beats)):
                        prev_ns = beats[k_dup - 1].notes
                        cur_ns = beats[k_dup].notes
                        if any(n.tied for n in cur_ns):
                            continue
                        prev_strs = {n.string for n in prev_ns}
                        cur_strs = {n.string for n in cur_ns}
                        if prev_strs != cur_strs:
                            continue
                        prev_pairs = {(n.string, n.fret, n.effects.dead_note) for n in prev_ns}
                        cur_pairs = {(n.string, n.fret, n.effects.dead_note) for n in cur_ns}
                        if len(cur_ns) >= 2:
                            if len(prev_pairs & cur_pairs) < max(2, len(cur_pairs) - 1):
                                continue
                        elif prev_pairs != cur_pairs:
                            continue
                        rem_beats = beats[:k_dup] + beats[k_dup + 1 :]
                        if sum(duration_to_precise(b.duration) for b in rem_beats) != meas_precise_len:
                            continue
                        dots_match = len(vb_feat.beat_dots) == len(rem_beats) and all(
                            (b.duration.dotted or b.duration.double_dotted) == d
                            for b, d in zip(rem_beats, vb_feat.beat_dots)
                        )
                        is_strict_overflow_tail = (
                            k_dup == len(beats) - 1
                            and beats[k_dup].start_tick_in_measure is not None
                            and beats[k_dup].start_tick_in_measure >= meas_ticks_for_x
                            and not any(
                                b.duration.dotted or b.duration.double_dotted for b in rem_beats
                            )
                        )
                        if dots_match or is_strict_overflow_tail:
                            dup_drop_cands.append(k_dup)
                    if len(dup_drop_cands) > 1:
                        # 1. Deduplicate candidates producing the exact same remaining sequence (keep latest)
                        seen_rem: dict[tuple[Any, ...], int] = {}
                        for k_c in dup_drop_cands:
                            rb = beats[:k_c] + beats[k_c + 1 :]
                            rsig = tuple(
                                (
                                    b.duration.value,
                                    b.duration.dotted,
                                    b.duration.double_dotted,
                                    tuple((n.string, n.fret, n.effects.dead_note) for n in b.notes),
                                )
                                for b in rb
                            )
                            seen_rem[rsig] = k_c
                        dup_drop_cands = sorted(seen_rem.values())
                    if len(dup_drop_cands) > 1:
                        # 2. Prefer candidates whose remaining beats align cleanly to quarter-beat boundaries
                        q_unit = WHOLE_PRECISE_DURATION // 4

                        def _beat_grid_hits(k_c: int) -> int:
                            rb = beats[:k_c] + beats[k_c + 1 :]
                            pos = 0
                            hits = 0
                            for b in rb:
                                if pos % q_unit == 0:
                                    hits += 1
                                pos += duration_to_precise(b.duration)
                            return hits

                        best_hits = max(_beat_grid_hits(k_c) for k_c in dup_drop_cands)
                        dup_drop_cands = [k_c for k_c in dup_drop_cands if _beat_grid_hits(k_c) == best_hits]
                    if len(dup_drop_cands) > 1:
                        # 3. Prefer candidates starting at or past the measure end (literal overflow)
                        overflow_cands = [
                            k
                            for k in dup_drop_cands
                            if beats[k].start_tick_in_measure is not None
                            and beats[k].start_tick_in_measure >= meas_ticks_for_x
                        ]
                        if len(overflow_cands) == 1:
                            dup_drop_cands = overflow_cands
                    if len(dup_drop_cands) == 1:
                        drop_i = dup_drop_cands[0]
                        beats = beats[:drop_i] + beats[drop_i + 1 :]
                else:
                    nr_bis_dup = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
                    if len(nr_bis_dup) == vb_feat.tab_beat_count + 1 and len(nr_bis_dup) >= 2:
                        last_nr = nr_bis_dup[-1]
                        prev_nr = nr_bis_dup[-2]
                        if (
                            last_nr == len(beats) - 1
                            and len(beats[last_nr].notes) >= 2
                            and not any(n.tied for n in beats[last_nr].notes)
                            and {(n.string, n.fret, n.effects.dead_note) for n in beats[last_nr].notes}
                            == {(n.string, n.fret, n.effects.dead_note) for n in beats[prev_nr].notes}
                        ):
                            rem_beats = beats[:last_nr]
                            if sum(duration_to_precise(b.duration) for b in rem_beats) == meas_precise_len:
                                beats = rem_beats

            # 0b-2. Overflowing impossible same-string same-fret duplicate slide removal:
            #       A slide cannot connect a single note to the exact same (string, fret). When a
            #       measure overflows meas_precise_len and contains two consecutive identical
            #       single-note slide beats whose removal fits meas_precise_len EXACTLY, drop one.
            if (
                len(beats) >= 3
                and sum(duration_to_precise(b.duration) for b in beats) > meas_precise_len
            ):
                slide_dup_cands: list[int] = []
                for k_sd in range(1, len(beats)):
                    pb = beats[k_sd - 1]
                    cb = beats[k_sd]
                    if (
                        not pb.is_rest
                        and not cb.is_rest
                        and len(pb.notes) == 1
                        and len(cb.notes) == 1
                        and pb.notes[0].effects.slide
                        and cb.notes[0].effects.slide
                        and pb.notes[0].string == cb.notes[0].string
                        and pb.notes[0].fret == cb.notes[0].fret
                        and not cb.notes[0].tied
                        and not pb.notes[0].effects.dead_note
                        and not cb.notes[0].effects.dead_note
                        and duration_to_precise(pb.duration) == duration_to_precise(cb.duration)
                    ):
                        rem_sd = beats[:k_sd] + beats[k_sd + 1 :]
                        if sum(duration_to_precise(b.duration) for b in rem_sd) == meas_precise_len:
                            slide_dup_cands.append(k_sd)
                if len(slide_dup_cands) == 1:
                    d_sd = slide_dup_cands[0]
                    beats = beats[:d_sd] + beats[d_sd + 1 :]

            # 0b-3. Visual dead-note ('X') verification & string-shift rescue in 'both' mode:
            #       When TAB beat columns align 1:1 with non-rest beats and OpenCV confirms an
            #       unmistakable 'X' glyph on string s:
            #       (i) Restore missing dead note if VLM omitted 'X' or emitted null fret.
            #       (ii) If string s holds a non-tied fretted note (e.g. VLM dropped 'X' and
            #            shifted an adjacent string's fret onto s, or misread 'X' as a digit),
            #            rescue the displaced fret onto the missing ink-bearing neighbor string
            #            and mark string s as dead_note=True.
            if (
                vb_feat is not None
                and vb_feat.beat_dead_note_strings
                and any(vb_feat.beat_dead_note_strings)
            ):
                non_rest_bis_x = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
                if (
                    vb_feat.tab_beat_count == len(non_rest_bis_x)
                    and len(vb_feat.beat_dead_note_strings) == len(non_rest_bis_x)
                ):
                    for nr_i, bi in enumerate(non_rest_bis_x):
                        dead_strs = vb_feat.beat_dead_note_strings[nr_i]
                        if not dead_strs:
                            continue
                        b_x = beats[bi]
                        non_x_strs = (
                            vb_feat.beat_non_x_strings[nr_i]
                            if nr_i < len(vb_feat.beat_non_x_strings)
                            else ()
                        )
                        changed_x = False
                        for s_idx in dead_strs:
                            if not (1 <= s_idx <= num_strings):
                                continue
                            existing_x = next((n for n in b_x.notes if n.string == s_idx), None)
                            if existing_x is None:
                                b_x.notes.append(
                                    NoteIR(
                                        string=s_idx,
                                        fret=0,
                                        effects=NoteEffectIR(dead_note=True),
                                        confidence=0.92,
                                    )
                                )
                                changed_x = True
                            elif not existing_x.tied and not existing_x.effects.dead_note:
                                if existing_x.fret > 0 and non_x_strs:
                                    cur_strs_x = {n.string for n in b_x.notes}
                                    for adj_s in (s_idx + 1, s_idx - 1):
                                        if (
                                            1 <= adj_s <= num_strings
                                            and adj_s not in cur_strs_x
                                            and adj_s in non_x_strs
                                        ):
                                            b_x.notes.append(
                                                NoteIR(
                                                    string=adj_s,
                                                    fret=existing_x.fret,
                                                    effects=existing_x.effects.model_copy(),
                                                    confidence=0.90,
                                                )
                                            )
                                            break
                                existing_x.fret = 0
                                existing_x.effects.dead_note = True
                                existing_x.effects.slide = False
                                existing_x.effects.hammer = False
                                existing_x.effects.bend = None
                                changed_x = True
                        if changed_x:
                            b_x.notes.sort(key=lambda n: n.string)

            # 0c. Visual verification of VLM-emitted fade_in:
            #     In 'both' mode, VLMs occasionally hallucinate 'fade' on arpeggiated/tied chords
            #     that have no '<' hairpin printed above the TAB or notation staff.
            if vb_feat is not None and any(
                n.effects.fade_in for b in beats for n in b.notes
            ):
                non_rest_bis_fade = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
                if vb_feat.tab_beat_count == len(non_rest_bis_fade) and non_rest_bis_fade:
                    valid_fade_bis = {
                        non_rest_bis_fade[fi]
                        for fi in vb_feat.fade_in_beat_indices
                        if 0 <= fi < len(non_rest_bis_fade)
                    }
                    for bi, b in enumerate(beats):
                        if bi not in valid_fade_bis:
                            for n in b.notes:
                                n.effects.fade_in = False
                elif vb_feat.tab_beat_count == 1 and not vb_feat.fade_in_beat_indices:
                    for b in beats:
                        for n in b.notes:
                            n.effects.fade_in = False

            # 0d. Visual brush/arpeggio stroke arrow alignment:
            #     In 'both' mode, align wavy vertical stroke arrows on the TAB staff 1:1 onto
            #     multi-note chord beats (stripping misplaced VLM stroke arrows on non-arrow beats).
            if vb_feat is not None and vb_feat.beat_stroke_directions:
                non_rest_bis_str = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
                if (
                    vb_feat.tab_beat_count == len(non_rest_bis_str)
                    and len(vb_feat.beat_stroke_directions) == len(non_rest_bis_str)
                ):
                    for nr_i, bi in enumerate(non_rest_bis_str):
                        vis_dir = vb_feat.beat_stroke_directions[nr_i]
                        b_str = beats[bi]
                        if (
                            vis_dir in ("down", "up")
                            and len(b_str.notes) >= 2
                            and not all(n.tied for n in b_str.notes)
                        ):
                            b_str.stroke = StrokeIR(direction=vis_dir, value=16)  # type: ignore[arg-type]
                        elif b_str.stroke is not None:
                            b_str.stroke = None

            # 0e. Visual Pinch Harmonic ('PH -----|') span alignment:
            #     In 'both' mode, Guitar Pro prints 'PH -----|' above the TAB staff with optional
            #     small '<N>' node frets next to each fretted note (e.g. '2 <9>' -> offset +7 ->
            #     TuxGuitar NATURAL_FREQUENCIES index 3). Apply P.H across the detected span when
            #     TAB beat columns align 1:1 with non-rest beats.
            if vb_feat is not None and vb_feat.pinch_harmonic_spans:
                non_rest_bis_ph = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
                if vb_feat.tab_beat_count == len(non_rest_bis_ph) and non_rest_bis_ph:
                    _tg_harm_offset_to_data = {12: 0, 9: 1, 5: 2, 7: 3, 4: 4, 3: 5}
                    for ps, pe in vb_feat.pinch_harmonic_spans:
                        for nr_i in range(max(0, ps), min(len(non_rest_bis_ph), pe + 1)):
                            b_ph = beats[non_rest_bis_ph[nr_i]]
                            node_f = (
                                vb_feat.beat_harmonic_node_frets[nr_i]
                                if nr_i < len(vb_feat.beat_harmonic_node_frets)
                                else None
                            )
                            for n_ph in b_ph.notes:
                                if n_ph.effects.dead_note or n_ph.tied:
                                    continue
                                h_data = 0
                                if node_f is not None and node_f > n_ph.fret:
                                    h_data = _tg_harm_offset_to_data.get(node_f - n_ph.fret, 0)
                                n_ph.effects.harmonic = HarmonicIR(type="P.H", data=h_data)

            # 1a. Cross-barline parenthesized / tied chord continuation on beat 0
            b0 = beats[0]
            if not b0.is_rest and b0.notes and open_state.last_beat_notes_by_string:
                has_tie_evidence = bool(incoming_tie_notes_b0) or bool(open_state.outgoing_ties_by_string)
                all_ghost_matching = all(
                    n.effects.ghost_note
                    and not n.effects.dead_note
                    and open_state.last_beat_notes_by_string.get(n.string) == (n.fret, False)
                    for n in b0.notes
                )
                for n in b0.notes:
                    if n.effects.dead_note:
                        continue
                    prev_nf = open_state.last_beat_notes_by_string.get(n.string)
                    if prev_nf is None or prev_nf[1]:
                        continue
                    prev_fret = prev_nf[0]
                    # Explicit incoming cross-bar tie ("left"): a tied note cannot change fret,
                    # so inherit prev_fret when a parenthesized continuation digit (e.g. '(5)'->'6')
                    # was misread by OCR.
                    if n.tied and n.fret != prev_fret:
                        n.fret = prev_fret
                        n.effects.ghost_note = False
                        continue
                    if n.tied:
                        continue
                    if prev_fret == n.fret:
                        if n.effects.ghost_note and (has_tie_evidence or all_ghost_matching):
                            n.tied = True
                            n.effects.ghost_note = False
                        elif has_tie_evidence and len(incoming_tie_notes_b0) >= 1 and len(b0.notes) >= 2:
                            # Multi-string tied chord where VLM emitted incoming tie on subset of strings
                            if all(
                                open_state.last_beat_notes_by_string.get(cn.string) == (cn.fret, False)
                                for cn in b0.notes
                                if not cn.effects.dead_note
                            ):
                                n.tied = True
                                n.effects.ghost_note = False

                # Multi-string tied chord single-note OCR typo recovery: when a >= 3-note chord
                # has explicit incoming cross-bar ties on the other strings and shares the exact
                # same string set as the previous measure's last beat with >= (N-1) notes already
                # tied to the previous beat, inherit the remaining note's fret & tie cleanly.
                non_dead_b0 = [n for n in b0.notes if not n.effects.dead_note]
                if (
                    len(non_dead_b0) >= 3
                    and len(incoming_tie_notes_b0) >= 2
                    and all(
                        n.string in open_state.last_beat_notes_by_string
                        and not open_state.last_beat_notes_by_string[n.string][1]
                        for n in non_dead_b0
                    )
                ):
                    untied_b0 = [n for n in non_dead_b0 if not n.tied]
                    if len(untied_b0) == 1:
                        target_n = untied_b0[0]
                        target_n.fret = open_state.last_beat_notes_by_string[target_n.string][0]
                        target_n.tied = True
                        target_n.effects.ghost_note = False

            # 1b. In-measure parenthesized tie continuation (beats[i] immediately following beats[i-1])
            for bi in range(1, len(beats)):
                prev_b = beats[bi - 1]
                cur_b = beats[bi]
                if prev_b.is_rest or not prev_b.notes or cur_b.is_rest or not cur_b.notes:
                    continue
                prev_map = {n.string: (n.fret, n.effects.dead_note) for n in prev_b.notes}
                has_local_tie = bi in local_tie_sources
                for n in cur_b.notes:
                    if n.tied or n.effects.dead_note:
                        continue
                    if n.effects.ghost_note and prev_map.get(n.string) == (n.fret, False):
                        if has_local_tie or all(cn.effects.ghost_note for cn in cur_b.notes):
                            n.tied = True
                            n.effects.ghost_note = False

            # 2a. Visual augmentation-dot (single & double dot) duration repair (before start-tick fallback!):
            #     Check the 5-line notation staff's actual augmentation dot count (0, 1, or 2)
            #     aligned 1:1 to TAB beat columns. Apply ONLY if setting dotted / double_dotted
            #     from visual dot counts makes the measure sum fit meas_precise_len EXACTLY.
            eff_dot_counts: tuple[int, ...] | None = None
            if vb_feat is not None and vb_feat.beat_dot_counts:
                eff_dot_counts = vb_feat.beat_dot_counts
            elif item.visual_beat_dots is not None:
                eff_dot_counts = tuple(1 if d else 0 for d in item.visual_beat_dots)
            elif vb_feat is not None:
                eff_dot_counts = tuple(1 if d else 0 for d in vb_feat.beat_dots)

            # 2a-i. Double-dotted beat with phantom trailing rest:
            #       VLMs frequently read a double-dotted note (e.g. 'h..' = 3.5 beats) as single-dotted
            #       ('h.' = 3.0 beats) and invent a phantom trailing rest ('e') to fill the leftover 0.5
            #       beats. When visual inspection confirms a double-dot (dot_count == 2) AND zero rest
            #       glyph after the last TAB beat, and applying visual dot counts to the non-rest prefix
            #       fills meas_precise_len EXACTLY, upgrade to double_dotted and drop the phantom rest.
            if (
                vb_feat is not None
                and eff_dot_counts is not None
                and not vb_feat.has_trailing_notation_rest
                and any(dc == 2 for dc in eff_dot_counts)
                and len(beats) > len(eff_dot_counts)
                and all(b.is_rest for b in beats[len(eff_dot_counts) :])
            ):
                nr_prefix = beats[: len(eff_dot_counts)]
                if all(
                    not b.is_rest
                    and b.notes
                    and b.duration.tuplet_enters == 1
                    and b.duration.tuplet_times == 1
                    for b in nr_prefix
                ):
                    cand_dd = [
                        DurationIR(
                            value=b.duration.value,
                            dotted=(dc == 1),
                            double_dotted=(dc == 2),
                        )
                        for b, dc in zip(nr_prefix, eff_dot_counts)
                    ]
                    if sum(duration_to_precise(d) for d in cand_dd) == meas_precise_len:
                        for b, cd in zip(nr_prefix, cand_dd):
                            b.duration = cd
                        beats = nr_prefix

            # 2a-ii. Non-rest 1:1 visual dot-count repair when declared durations do not fit cur_ts.
            cur_p_both = sum(duration_to_precise(b.duration) for b in beats)
            if (
                cur_p_both != meas_precise_len
                and eff_dot_counts is not None
                and len(eff_dot_counts) == len(beats)
                and all(not b.is_rest and b.notes for b in beats)
                and all(
                    b.duration.tuplet_enters == 1 and b.duration.tuplet_times == 1
                    for b in beats
                )
            ):
                cand_durs = [
                    DurationIR(
                        value=b.duration.value,
                        dotted=(dc == 1),
                        double_dotted=(dc == 2),
                    )
                    for b, dc in zip(beats, eff_dot_counts)
                ]
                if sum(duration_to_precise(d) for d in cand_durs) == meas_precise_len:
                    for b, cd in zip(beats, cand_durs):
                        b.duration = cd
                    cur_p_both = meas_precise_len

            # 2a-iii. Visual hollow-notehead quarter-to-half promotion:
            #         When a measure is strictly underfilled (cur_p_both < meas_precise_len) because
            #         VLM misread a hollow half-notehead ('h' / 'h.') as a solid quarter ('q' / 'q.'),
            #         promote visually hollow quarter beats (value=4 -> value=2) ONLY when the
            #         resulting measure sum fits meas_precise_len EXACTLY.
            if (
                cur_p_both < meas_precise_len
                and vb_feat is not None
                and vb_feat.beat_hollow_noteheads
            ):
                nr_bis_hol = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
                if len(nr_bis_hol) == len(vb_feat.beat_hollow_noteheads):
                    cand_hol_durs = [b.duration for b in beats]
                    promoted_any = False
                    for nr_i, bi in enumerate(nr_bis_hol):
                        b_h = beats[bi]
                        if (
                            vb_feat.beat_hollow_noteheads[nr_i]
                            and b_h.duration.value == 4
                            and b_h.duration.tuplet_enters == 1
                            and b_h.duration.tuplet_times == 1
                        ):
                            cand_hol_durs[bi] = DurationIR(
                                value=2,
                                dotted=b_h.duration.dotted,
                                double_dotted=b_h.duration.double_dotted,
                            )
                            promoted_any = True
                    if promoted_any and sum(duration_to_precise(d) for d in cand_hol_durs) == meas_precise_len:
                        for bi, cd in enumerate(cand_hol_durs):
                            beats[bi].duration = cd
                        cur_p_both = meas_precise_len

            # 2b. Start-tick delta duration repair (only when declared durations still don't fit cur_ts,
            #     and never stretch a trailing note across a visually confirmed trailing rest)
            has_confirmed_trailing_rest = (
                cur_p_both < meas_precise_len
                and vb_feat is not None
                and vb_feat.has_trailing_notation_rest
                and not beats[-1].is_rest
            )
            if (
                not has_confirmed_trailing_rest
                and cur_p_both != meas_precise_len
                and all(b.start_tick_in_measure is not None for b in beats)
            ):
                starts = [int(b.start_tick_in_measure) for b in beats if b.start_tick_in_measure is not None]
                if (
                    len(starts) == len(beats)
                    and starts[0] == 0
                    and starts[-1] < meas_ticks_for_x
                    and all(starts[k] < starts[k + 1] for k in range(len(starts) - 1))
                ):
                    tick_deltas = [starts[k + 1] - starts[k] for k in range(len(starts) - 1)] + [
                        meas_ticks_for_x - starts[-1]
                    ]
                    # Convert MIDI ticks (960 PPQ -> quarter = WHOLE_PRECISE_DURATION // 4) to precise units
                    repaired_durs: list[DurationIR] = []
                    all_exact = True
                    for td in tick_deltas:
                        if td <= 0 or (td * (WHOLE_PRECISE_DURATION // 4)) % 960 != 0:
                            all_exact = False
                            break
                        p_u = (td * (WHOLE_PRECISE_DURATION // 4)) // 960
                        parts = decompose_precise_duration(p_u)
                        if len(parts) == 1 and duration_to_precise(parts[0]) == p_u:
                            repaired_durs.append(parts[0])
                        else:
                            all_exact = False
                            break
                    if (
                        all_exact
                        and len(repaired_durs) == len(beats)
                        and sum(duration_to_precise(d) for d in repaired_durs) == meas_precise_len
                    ):
                        for b, rd in zip(beats, repaired_durs):
                            b.duration = rd

            # 3. Single-beat outgoing-tie duration completion: a solitary non-rest beat in a measure
            #    that ties across the right barline must sustain to the barline (no trailing rests).
            if (
                len(beats) == 1
                and not beats[0].is_rest
                and beats[0].notes
                and next_open.outgoing_ties_by_string
                and duration_to_precise(beats[0].duration) < meas_precise_len
            ):
                full_parts = decompose_precise_duration(meas_precise_len)
                if len(full_parts) == 1 and duration_to_precise(full_parts[0]) == meas_precise_len:
                    beats[0].duration = full_parts[0]

        # Record any outgoing tie and last-beat note state for the next measure
        if beats and not beats[-1].is_rest and beats[-1].notes:
            next_open.last_beat_notes_by_string = {
                n.string: (n.fret, n.effects.dead_note) for n in beats[-1].notes
            }
            if not next_open.outgoing_ties_by_string:
                for n in beats[-1].notes:
                    next_open.outgoing_ties_by_string[n.string] = n.fret
        if item.visual_ties is not None:
            next_open.right_tie_strings = item.visual_ties.right_tie_strings
        open_state = next_open

        conf = 0.95 if (beats and not warnings) else 0.40
        headers.append(
            MeasureHeaderIR(
                number=bar_idx + 1,
                time_signature=cur_ts.model_copy(),
                tempo=TempoIR(bpm=round(bpm)),
                source_start_sec=item.source_start_sec,
                source_end_sec=item.source_end_sec,
                confidence=conf,
                warnings=warnings,
            )
        )
        track_measures.append(
            TrackMeasureIR(
                clef="treble",
                key_signature=cur_key,
                beats=beats,
                confidence=conf,
                source_timestamp_sec=item.source_start_sec,
                warnings=warnings,
            )
        )

    score = ScoreIR(
        metadata=metadata,
        channels=[ChannelIR(id=1, bank=0, program=29, name="Overdriven Guitar")],
        measure_headers=headers,
        tracks=[
            TrackIR(
                name="Guitar",
                channel_id=1,
                strings=list(tuning_midi),
                max_fret=max_fret,
                measures=track_measures,
            )
        ],
    )
    return sanitize_score_for_tuxguitar(score)


def _extract_observed_time_sig(obs: dict[str, Any]) -> TimeSignatureIR | None:
    """Parse an explicitly observed ``state.time`` from one Observation JSON dict."""
    state = obs.get("state") if isinstance(obs.get("state"), dict) else {}
    time_fact = state.get("time") if isinstance(state.get("time"), dict) else None
    if time_fact and time_fact.get("status") == "observed" and isinstance(time_fact.get("value"), str):
        tm = _TIME_RE.match(time_fact["value"].strip())
        if tm:
            num, den = int(tm.group(1)), int(tm.group(2))
            if 1 <= num <= 32 and den in (1, 2, 4, 8, 16, 32):
                return TimeSignatureIR(numerator=num, denominator=cast(Any, den))
    return None


def _estimate_obs_precise_duration(obs: dict[str, Any]) -> int | None:
    """Estimate total precise duration of primary voice events in one raw observation."""
    _, raw_events = _select_primary_voice(obs)
    if not raw_events:
        return None
    total = 0
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        dur_raw = ev.get("duration")
        if not isinstance(dur_raw, str):
            continue
        total += duration_to_precise(parse_observation_duration(dur_raw))
    return total if total > 0 else None


_STANDARD_METERS_PRECISE: list[tuple[int, TimeSignatureIR]] = [
    (num * (WHOLE_PRECISE_DURATION // den), TimeSignatureIR(numerator=num, denominator=cast(Any, den)))
    for num, den in (
        (1, 4),
        (2, 4),
        (3, 4),
        (4, 4),
        (5, 4),
        (6, 4),
        (3, 8),
        (5, 8),
        (6, 8),
        (7, 8),
        (9, 8),
        (12, 8),
    )
]


def _infer_meter_from_precise_duration(est_p: int) -> TimeSignatureIR | None:
    """Map an exact measure precise duration back to a standard time signature (preferring /4 meters)."""
    for p_val, ts in _STANDARD_METERS_PRECISE:
        if est_p == p_val:
            return ts.model_copy()
    return None


def _resolve_multitrack_time_signatures(
    tracks_items: list[list[MeasureOcrInput]],
    num_measures: int,
) -> list[TimeSignatureIR]:
    """Compute a unified per-measure time-signature timeline using cross-track consensus."""
    resolved: list[TimeSignatureIR] = []
    cur_ts = TimeSignatureIR(numerator=4, denominator=4)

    for m_idx in range(num_measures):
        cands: list[tuple[TimeSignatureIR, int | None, bool]] = []
        saw_invalid_observed_time = False
        non_empty_est_ps: list[int] = []
        for t_items in tracks_items:
            if m_idx >= len(t_items):
                continue
            item = t_items[m_idx]
            obs = item.observation or {}
            est_p = None if item.is_empty_tab else _estimate_obs_precise_duration(obs)
            if est_p is not None:
                non_empty_est_ps.append(est_p)
            ts = _extract_observed_time_sig(obs)
            if ts is not None:
                if ts.denominator in (2, 4, 8) and 1 <= ts.numerator <= 12:
                    cands.append((ts, est_p, item.is_empty_tab))
                else:
                    saw_invalid_observed_time = True
            else:
                state = obs.get("state") if isinstance(obs.get("state"), dict) else {}
                tf = state.get("time") if isinstance(state.get("time"), dict) else None
                if tf and tf.get("status") in ("observed", "unknown"):
                    saw_invalid_observed_time = True

        if cands:
            # Vote by (numerator, denominator), rewarding agreement across tracks and duration fit
            votes: dict[tuple[int, int], float] = {}
            for ts, est_p, is_empty in cands:
                key = (ts.numerator, ts.denominator)
                ts_len = ts.numerator * (WHOLE_PRECISE_DURATION // ts.denominator)
                weight = 1.0
                if not is_empty:
                    weight += 0.35
                if est_p is not None:
                    if est_p == ts_len:
                        weight += 0.90
                    elif abs(est_p - ts_len) <= WHOLE_PRECISE_DURATION // 8:
                        weight += 0.30
                votes[key] = votes.get(key, 0.0) + weight

            best_key = max(votes, key=lambda k: votes[k])
            best_ts = TimeSignatureIR(numerator=best_key[0], denominator=cast(Any, best_key[1]))
            cur_ts = best_ts
        elif saw_invalid_observed_time and non_empty_est_ps:
            # A time signature was visibly printed on this bar, but OCR misread an invalid denominator
            # (e.g. '7/1' for '2/4'). Recover the exact meter from the bar's non-empty beat duration sum.
            cur_len = cur_ts.numerator * (WHOLE_PRECISE_DURATION // cur_ts.denominator)
            for ep in non_empty_est_ps:
                inferred = _infer_meter_from_precise_duration(ep)
                if inferred is not None and ep != cur_len:
                    cur_ts = inferred
                    break

        resolved.append(cur_ts.model_copy())

    return resolved


_DEFAULT_TRACK_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0),
    (0, 128, 255),
    (0, 180, 80),
    (200, 100, 255),
)


def assemble_multitrack_observations_to_score(
    tracks_items: list[list[MeasureOcrInput]],
    metadata: SongMetadata,
    track_configs: list[TrackAssemblyConfig],
    bpm: float = 120.0,
    include_chords: bool = False,
) -> ScoreIR:
    """Assemble synchronized multi-track GuitarOCR observations into one valid TuxGuitar 2.0 ScoreIR.

    Features:
    - Cross-track time-signature consensus so odd-meter changes (1/4, 2/4, 3/4, 4/4, ...) stay
      100% synchronized across all tracks even when one track is resting.
    - Real-fret Capo normalization: keeps ``TrackIR.capo == 0``, shifts every non-dead note's fret
      by ``+capo``, and annotates ``Capo N`` as beat text on the track's opening measure.
    - Separate MIDI ``ChannelIR`` and color per track for clean independent playback in TuxGuitar.
    """
    if not tracks_items or not track_configs:
        raise ValueError("tracks_items and track_configs must be non-empty")

    num_measures = max((len(ti) for ti in tracks_items), default=0)
    if num_measures == 0:
        channels = [
            ChannelIR(
                id=idx + 1,
                bank=0,
                program=cfg.channel_program,
                name=cfg.channel_name,
            )
            for idx, cfg in enumerate(track_configs)
        ]
        tracks = [
            TrackIR(
                name=cfg.name,
                channel_id=idx + 1,
                strings=list(cfg.tuning_midi),
                capo=0,
                max_fret=cfg.max_fret,
                color=cfg.color,
                measures=[TrackMeasureIR()],
            )
            for idx, cfg in enumerate(track_configs)
        ]
        return sanitize_score_for_tuxguitar(
            ScoreIR(
                metadata=metadata,
                channels=channels,
                measure_headers=[MeasureHeaderIR(number=1, tempo=TempoIR(bpm=bpm))],
                tracks=tracks,
            )
        )

    consensus_ts = _resolve_multitrack_time_signatures(tracks_items, num_measures)

    channels: list[ChannelIR] = []
    assembled_tracks: list[TrackIR] = []
    shared_headers: list[MeasureHeaderIR] | None = None

    for t_idx, (t_items, cfg) in enumerate(zip(tracks_items, track_configs)):
        padded_items: list[MeasureOcrInput] = []
        for m_idx in range(num_measures):
            if m_idx < len(t_items):
                src_item = t_items[m_idx]
                padded_items.append(
                    MeasureOcrInput(
                        observation=src_item.observation,
                        source_start_sec=src_item.source_start_sec,
                        source_end_sec=src_item.source_end_sec,
                        crop_image_name=src_item.crop_image_name,
                        visual_bend=src_item.visual_bend,
                        visual_bends=src_item.visual_bends,
                        visual_tremolos=src_item.visual_tremolos,
                        visual_glyphs=src_item.visual_glyphs,
                        visual_ties=src_item.visual_ties,
                        visual_stroke_arrows=src_item.visual_stroke_arrows,
                        printed_bar_number=src_item.printed_bar_number,
                        mode=src_item.mode,
                        is_empty_tab=src_item.is_empty_tab,
                        forced_time_signature=consensus_ts[m_idx],
                        visual_beat_dots=src_item.visual_beat_dots,
                        visual_both_features=src_item.visual_both_features,
                    )
                )
            else:
                padded_items.append(
                    MeasureOcrInput(
                        observation={"state": {}, "voices": [], "relations": []},
                        mode="both",
                        is_empty_tab=True,
                        forced_time_signature=consensus_ts[m_idx],
                    )
                )

        single_score = assemble_observations_to_score(
            items=padded_items,
            metadata=metadata,
            tuning_midi=cfg.tuning_midi,
            bpm=bpm,
            include_chords=include_chords,
            max_fret=cfg.max_fret,
        )

        if shared_headers is None:
            shared_headers = [h.model_copy(deep=True) for h in single_score.measure_headers]
        else:
            for m_idx, h in enumerate(single_score.measure_headers):
                if m_idx < len(shared_headers):
                    if shared_headers[m_idx].source_start_sec is None:
                        shared_headers[m_idx].source_start_sec = h.source_start_sec
                    if shared_headers[m_idx].source_end_sec is None:
                        shared_headers[m_idx].source_end_sec = h.source_end_sec

        tr = single_score.tracks[0].model_copy(deep=True)
        tr.name = cfg.name
        tr.channel_id = t_idx + 1
        tr.capo = 0  # Always real-fret notation!
        tr.color = cfg.color if cfg.color else _DEFAULT_TRACK_COLORS[t_idx % len(_DEFAULT_TRACK_COLORS)]

        # Apply real-fret Capo shift (+capo) and annotate "Capo N" text at opening measure
        if cfg.capo > 0:
            max_seen_fret = cfg.max_fret
            for meas in tr.measures:
                for beat in meas.beats:
                    if beat.is_rest:
                        continue
                    for note in beat.notes:
                        if not note.effects.dead_note:
                            note.fret = min(29, note.fret + cfg.capo)
                            if note.fret > max_seen_fret:
                                max_seen_fret = note.fret
            tr.max_fret = min(29, max(cfg.max_fret, max_seen_fret))
            if tr.measures and tr.measures[0].beats:
                capo_label = f"Capo {cfg.capo}"
                existing_txt = tr.measures[0].beats[0].text
                tr.measures[0].beats[0].text = (
                    f"{capo_label} ({existing_txt})" if existing_txt else capo_label
                )

        channels.append(
            ChannelIR(
                id=t_idx + 1,
                bank=0,
                program=cfg.channel_program,
                name=cfg.channel_name or f"{cfg.name}",
            )
        )
        assembled_tracks.append(tr)

    score = ScoreIR(
        metadata=metadata,
        channels=channels,
        measure_headers=shared_headers or [],
        tracks=assembled_tracks,
    )
    return sanitize_score_for_tuxguitar(score)
