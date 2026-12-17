"""Observation JSON duration, effect token, string disambiguation, and event parsing."""

from __future__ import annotations

import re
from typing import Any, Literal, cast
from urllib.parse import unquote

from video_to_tg.ir.schema import (
    BeatIR,
    BendPointIR,
    DurationIR,
    DurationValue,
    GraceNoteIR,
    GraceTransitionName,
    HarmonicIR,
    HarmonicTypeName,
    NoteEffectIR,
    NoteIR,
    StrokeIR,
    TrillIR,
)
from video_to_tg.ocr.bend_detector import DetectedVisualBend
from video_to_tg.ocr.postprocess.context import MeasureContext
from video_to_tg.tg_io.chords import build_chord_ir, is_valid_chord_symbol
from video_to_tg.tg_io.validator import duration_to_precise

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


def parse_observation_duration(raw: str | None) -> DurationIR:
    """Parse GuitarOCR duration strings like ``q``, ``e.``, ``s[3:2]``, ``h..``."""
    if not raw or not isinstance(raw, str):
        return DurationIR(value=4)
    s = raw.strip().lower()
    m = _DURATION_RE.match(s)
    if not m:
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
        parts = t.split(":")
        val_raw = 4
        if len(parts) >= 3:
            try:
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
    """Repair top-to-bottom duplicate or +1 overflow string indices in VLM chord output."""
    cleaned: list[dict[str, Any]] = [dict(rn) for rn in raw_notes if isinstance(rn, dict)]
    if len(cleaned) < 2:
        return cleaned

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


def parse_measure_events(ctx: MeasureContext) -> None:
    """Parse primary voice events (with 'both'-mode multi-voice tail recovery) into ``ctx.beats``."""
    item = ctx.item
    obs = ctx.obs
    primary_voice_id, raw_events = _select_primary_voice(obs)

    # In 'both' mode, if VLM split the tail of a single-voice measure into a secondary voice,
    # recover the missing tail events when they complete BOTH meas_precise_len and visual tab_beat_count.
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
            if 0 < v0_p < ctx.meas_precise_len and v0_nr < vb_mv.tab_beat_count:
                rem_p = ctx.meas_precise_len - v0_p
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

    ctx.primary_voice_id = primary_voice_id
    ctx.raw_events = raw_events

    cum_parsed_precise = 0
    for ev_idx, ev in enumerate(raw_events):
        if not isinstance(ev, dict):
            continue
        dur = parse_observation_duration(ev.get("duration"))
        status = str(ev.get("status") or "normal").lower()
        raw_notes = ev.get("notes") if isinstance(ev.get("notes"), list) else []
        start_tick = ev.get("start") if isinstance(ev.get("start"), int) else None

        if (
            ctx.beats
            and start_tick is not None
            and start_tick >= ctx.meas_ticks_for_x
            and cum_parsed_precise >= ctx.meas_precise_len
            and status != "rest"
        ):
            has_valid_printed = any(
                isinstance(rn, dict)
                and (
                    rn.get("fret") == "x"
                    or (isinstance(rn.get("fret"), int) and 0 <= rn["fret"] <= ctx.max_fret)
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
            disambig_notes = _disambiguate_raw_note_strings(raw_notes, ctx.num_strings)
            ev_had_explicit_dead = False
            ev_had_null_fret = False
            for n_idx, rn in enumerate(disambig_notes):
                raw_str = rn.get("string")
                if not isinstance(raw_str, int) or not (1 <= raw_str <= ctx.num_strings):
                    continue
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
                    if raw_fret < 0 or raw_fret > ctx.max_fret:
                        ctx.warnings.append(
                            f"Dropped out-of-range fret {raw_fret} (max_fret={ctx.max_fret}) on string {raw_str}."
                        )
                        continue
                    fret_val = raw_fret
                else:
                    fret_val = 0
                    ctx.null_fret_notes.add((ev_idx, n_idx))
                    ev_had_null_fret = True

                for ef_tok in rn.get("effects") or []:
                    if isinstance(ef_tok, str):
                        _apply_note_effect_token(eff, ef_tok)

                if eff.dead_note:
                    ctx.null_fret_notes.discard((ev_idx, n_idx))
                    ev_had_explicit_dead = True

                note_ir = NoteIR(string=raw_str, fret=fret_val, effects=eff, confidence=0.95)
                notes.append(note_ir)
                ctx.note_lookup[(ev_idx, n_idx)] = note_ir

            if item.mode == "both" and notes:
                not_notes = ev.get("notation_notes") if isinstance(ev.get("notation_notes"), list) else []
                for n_idx, n_ir in enumerate(notes):
                    if n_ir.effects.harmonic is not None or n_ir.effects.dead_note:
                        continue
                    matched_not = (
                        not_notes[n_idx]
                        if n_idx < len(not_notes) and isinstance(not_notes[n_idx], dict)
                        else (
                            not_notes[0]
                            if len(not_notes) == 1 and len(notes) == 1 and isinstance(not_notes[0], dict)
                            else None
                        )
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
                ctx.explicit_dead_evs.add(ev_idx)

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
                ctx.dropped_invalid_string_beat_ids.add(id(beat))

        for ev_eff in ev.get("effects") or []:
            if isinstance(ev_eff, str):
                _apply_event_effect_token(
                    beat, ev_eff, ctx.num_strings, include_chords=ctx.include_chords
                )

        ctx.beats.append(beat)
        cum_parsed_precise += duration_to_precise(dur)

    # Pre-compute printed integer-fret events, visual bends list, and stem X mapping
    for (ev_i, n_i), n_obj in ctx.note_lookup.items():
        if (ev_i, n_i) not in ctx.null_fret_notes and not n_obj.effects.dead_note:
            ctx.printed_int_evs.add(ev_i)

    ctx.all_visual_bends = (
        list(item.visual_bends)
        if item.visual_bends
        else ([item.visual_bend] if item.visual_bend is not None else [])
    )

    if item.visual_glyphs is not None and item.visual_glyphs.stem_x_ratios:
        _t_sxs = item.visual_glyphs.stem_x_ratios
        _t_nrb = [bi for bi, b in enumerate(ctx.beats) if not b.is_rest and b.notes]
        if len(_t_sxs) == len(_t_nrb):
            ctx.tie_stem_x_for_bi = {bi: _t_sxs[k] for k, bi in enumerate(_t_nrb)}
        elif len(_t_sxs) == len(ctx.beats):
            ctx.tie_stem_x_for_bi = {bi: _t_sxs[bi] for bi in range(len(ctx.beats))}
