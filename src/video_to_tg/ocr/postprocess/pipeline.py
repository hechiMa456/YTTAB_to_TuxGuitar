"""Ordered measure post-processing pass pipeline with optional trace & pass-disable hooks."""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any, cast

from video_to_tg.ir.schema import (
    BeatIR,
    ChannelIR,
    MeasureHeaderIR,
    ScoreIR,
    SongMetadata,
    TempoIR,
    TimeSignatureIR,
    TrackIR,
    TrackMeasureIR,
)
from video_to_tg.ocr.postprocess.both_passes import (
    pass_both_brush_stroke_align,
    pass_both_brushing_dead_notes,
    pass_both_drop_trailing_null_rests,
    pass_both_fade_in_verify,
    pass_both_outgoing_tie_complete,
    pass_both_overflow_dup_chord_remove,
    pass_both_overflow_dup_slide_remove,
    pass_both_parenthesized_ties,
    pass_both_pinch_harmonic_align,
    pass_both_single_chord_collapse,
    pass_both_tied_whole_note_recover,
    pass_both_visual_duration_repair,
    pass_both_visual_x_rescue,
)
from video_to_tg.ocr.postprocess.context import (
    MeasureContext,
    MeasureOcrInput,
    OpenSpanState,
    PassTraceEntry,
    format_beats_compact,
)
from video_to_tg.ocr.postprocess.parser import (
    _TIME_RE,
    _signed_key_to_tg,
    parse_measure_events,
)
from video_to_tg.ocr.postprocess.relations import (
    pass_cleanup_null_frets,
    pass_cross_bar_tie_string_align,
    pass_hidden_fret_tie_propagation,
    pass_resolve_relations,
    pass_visual_arc_tie_recovery,
)
from video_to_tg.ocr.postprocess.tab_passes import (
    pass_chord_staccato_propagate,
    pass_tab_cross_bar_chord_ties,
    pass_tab_ink_chord_complete,
    pass_tab_single_string_shift,
    pass_tab_stem_timeline_reconcile,
    pass_tab_stroke_arrow_verify,
    pass_tab_visual_bends,
    pass_tab_visual_tremolos,
    pass_tab_visual_x_verify,
    pass_tab_x_vs_zero,
)
from video_to_tg.tg_io.constants import WHOLE_PRECISE_DURATION
from video_to_tg.tg_io.validator import decompose_precise_duration, sanitize_score_for_tuxguitar

MeasurePassFn = Callable[[MeasureContext], None]

MEASURE_PASSES: tuple[tuple[str, MeasurePassFn], ...] = (
    ("resolve_relations", pass_resolve_relations),
    ("cross_bar_tie_string_align", pass_cross_bar_tie_string_align),
    ("tab_stroke_arrow_verify", pass_tab_stroke_arrow_verify),
    ("tab_visual_x_verify", pass_tab_visual_x_verify),
    ("hidden_fret_tie_propagation", pass_hidden_fret_tie_propagation),
    ("visual_arc_tie_recovery", pass_visual_arc_tie_recovery),
    ("cleanup_null_frets", pass_cleanup_null_frets),
    ("tab_ink_chord_complete", pass_tab_ink_chord_complete),
    ("tab_single_string_shift", pass_tab_single_string_shift),
    ("tab_x_vs_zero", pass_tab_x_vs_zero),
    ("tab_cross_bar_chord_ties", pass_tab_cross_bar_chord_ties),
    ("tab_visual_tremolos", pass_tab_visual_tremolos),
    ("tab_visual_bends", pass_tab_visual_bends),
    ("tab_stem_timeline_reconcile", pass_tab_stem_timeline_reconcile),
    ("chord_staccato_propagate", pass_chord_staccato_propagate),
    ("both_brushing_dead_notes", pass_both_brushing_dead_notes),
    ("both_tied_whole_note_recover", pass_both_tied_whole_note_recover),
    ("both_single_chord_collapse", pass_both_single_chord_collapse),
    ("both_drop_trailing_null_rests", pass_both_drop_trailing_null_rests),
    ("both_overflow_dup_chord_remove", pass_both_overflow_dup_chord_remove),
    ("both_overflow_dup_slide_remove", pass_both_overflow_dup_slide_remove),
    ("both_visual_x_rescue", pass_both_visual_x_rescue),
    ("both_fade_in_verify", pass_both_fade_in_verify),
    ("both_brush_stroke_align", pass_both_brush_stroke_align),
    ("both_pinch_harmonic_align", pass_both_pinch_harmonic_align),
    ("both_parenthesized_ties", pass_both_parenthesized_ties),
    ("both_visual_duration_repair", pass_both_visual_duration_repair),
    ("both_outgoing_tie_complete", pass_both_outgoing_tie_complete),
)

KNOWN_PASS_NAMES: frozenset[str] = frozenset(name for name, _ in MEASURE_PASSES)


def assemble_observations_to_score(
    items: list[MeasureOcrInput],
    metadata: SongMetadata,
    tuning_midi: list[int],
    bpm: float = 120.0,
    include_chords: bool = False,
    max_fret: int = 24,
    disabled_passes: Collection[str] | None = None,
    trace_sink: list[PassTraceEntry] | None = None,
    track_index: int = 0,
) -> ScoreIR:
    """Assemble a chronological sequence of GuitarOCR Observation JSON dicts into a valid ScoreIR."""
    disabled = frozenset(disabled_passes) if disabled_passes else frozenset()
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
    pre_sanitize_summaries: list[str] = []

    cur_ts = TimeSignatureIR(numerator=4, denominator=4)
    cur_key = 0
    open_state = OpenSpanState()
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

        meas_precise_len = cur_ts.numerator * (WHOLE_PRECISE_DURATION // cur_ts.denominator)
        if item.is_empty_tab:
            rest_beats = [
                BeatIR(duration=d, is_rest=True, notes=[], confidence=0.98)
                for d in decompose_precise_duration(meas_precise_len)
            ]
            if trace_sink is not None:
                rest_s = format_beats_compact(rest_beats)
                trace_sink.append(
                    PassTraceEntry(
                        bar_number=bar_idx + 1,
                        track_index=track_index,
                        pass_name="empty_tab_short_circuit",
                        before="<raw>",
                        after=rest_s,
                    )
                )
                pre_sanitize_summaries.append(rest_s)
            open_state = OpenSpanState(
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

        # 2. Initialize measure context and parse primary voice events
        ctx = MeasureContext(
            bar_idx=bar_idx,
            item=item,
            obs=obs,
            cur_ts=cur_ts,
            cur_key=cur_key,
            meas_precise_len=meas_precise_len,
            meas_ticks_for_x=max(1, cur_ts.measure_ticks()),
            num_strings=num_strings,
            max_fret=max_fret,
            include_chords=include_chords,
            open_state=open_state,
            next_open=OpenSpanState(),
            track_measures=track_measures,
            warnings=warnings,
        )
        parse_measure_events(ctx)
        if trace_sink is not None:
            parsed_s = format_beats_compact(ctx.beats)
            trace_sink.append(
                PassTraceEntry(
                    bar_number=bar_idx + 1,
                    track_index=track_index,
                    pass_name="parse_measure_events",
                    before="<raw>",
                    after=parsed_s,
                )
            )
            cur_summary = parsed_s
        else:
            cur_summary = ""

        # 3. Execute ordered post-processing passes
        for pass_name, pass_fn in MEASURE_PASSES:
            if pass_name in disabled:
                continue
            pass_fn(ctx)
            if trace_sink is not None:
                after_s = format_beats_compact(ctx.beats)
                if after_s != cur_summary:
                    trace_sink.append(
                        PassTraceEntry(
                            bar_number=bar_idx + 1,
                            track_index=track_index,
                            pass_name=pass_name,
                            before=cur_summary,
                            after=after_s,
                        )
                    )
                    cur_summary = after_s

        if trace_sink is not None:
            pre_sanitize_summaries.append(cur_summary)

        # 4. Record outgoing tie and last-beat note state for the next measure
        beats = ctx.beats
        if beats and not beats[-1].is_rest and beats[-1].notes:
            ctx.next_open.last_beat_notes_by_string = {
                n.string: (n.fret, n.effects.dead_note) for n in beats[-1].notes
            }
            if not ctx.next_open.outgoing_ties_by_string:
                for n in beats[-1].notes:
                    ctx.next_open.outgoing_ties_by_string[n.string] = n.fret
        if item.visual_ties is not None:
            ctx.next_open.right_tie_strings = item.visual_ties.right_tie_strings
        open_state = ctx.next_open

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
    sanitized = sanitize_score_for_tuxguitar(score)
    if trace_sink is not None:
        for bar_idx, meas in enumerate(sanitized.tracks[0].measures):
            after_san = format_beats_compact(meas.beats)
            if bar_idx < len(pre_sanitize_summaries) and after_san != pre_sanitize_summaries[bar_idx]:
                trace_sink.append(
                    PassTraceEntry(
                        bar_number=bar_idx + 1,
                        track_index=track_index,
                        pass_name="sanitize_score_for_tuxguitar",
                        before=pre_sanitize_summaries[bar_idx],
                        after=after_san,
                    )
                )
    return sanitized
