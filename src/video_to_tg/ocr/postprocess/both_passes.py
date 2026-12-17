"""Notation+TAB ('both' mode) visual verification, tie, effect, and duration repair passes."""

from __future__ import annotations

from typing import Any

from video_to_tg.ir.schema import BeatIR, DurationIR, HarmonicIR, NoteEffectIR, NoteIR, StrokeIR
from video_to_tg.ocr.postprocess.context import MeasureContext
from video_to_tg.tg_io.constants import WHOLE_PRECISE_DURATION
from video_to_tg.tg_io.validator import decompose_precise_duration, duration_to_precise


def pass_both_brushing_dead_notes(ctx: MeasureContext) -> None:
    """0-dead: Recover dead-note ('X') brushing chords that collapsed into rests from string=null."""
    if ctx.item.mode != "both" or not ctx.beats or ctx.item.is_empty_tab:
        return
    vb_feat = ctx.item.visual_both_features
    if not (ctx.dropped_invalid_string_beat_ids and vb_feat is not None and vb_feat.beat_dead_note_strings):
        return
    cand_nr_bis = [
        bi
        for bi, b in enumerate(ctx.beats)
        if (not b.is_rest and b.notes) or id(b) in ctx.dropped_invalid_string_beat_ids
    ]
    if (
        len(cand_nr_bis) == len(vb_feat.beat_dead_note_strings)
        and len(cand_nr_bis) == vb_feat.tab_beat_count
    ):
        for nr_i, bi in enumerate(cand_nr_bis):
            b_dead = ctx.beats[bi]
            dead_strs = [
                s for s in vb_feat.beat_dead_note_strings[nr_i] if 1 <= s <= ctx.num_strings
            ]
            if id(b_dead) in ctx.dropped_invalid_string_beat_ids and dead_strs:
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


def pass_both_tied_whole_note_recover(ctx: MeasureContext) -> None:
    """0-pre: Recover tied full-measure whole-note continuation chords misclassified as full rests."""
    if ctx.item.mode != "both" or not ctx.beats or ctx.item.is_empty_tab:
        return
    vb_feat = ctx.item.visual_both_features
    if not (
        vb_feat is not None
        and len(ctx.beats) == 1
        and ctx.beats[0].is_rest
        and vb_feat.tab_beat_count == 1
        and vb_feat.beat_hollow_noteheads == (True,)
        and not vb_feat.has_right_notation_rest
        and vb_feat.has_left_notation_tie_arcs
        and (not vb_feat.beat_stroke_directions or vb_feat.beat_stroke_directions == ("",))
        and ctx.open_state.last_beat_notes_by_string
    ):
        return
    prev_non_dead = sorted(
        (s, f)
        for s, (f, is_dead) in ctx.open_state.last_beat_notes_by_string.items()
        if not is_dead
    )
    full_tie_parts = decompose_precise_duration(ctx.meas_precise_len)
    if (
        len(prev_non_dead) >= 2
        and len(full_tie_parts) == 1
        and duration_to_precise(full_tie_parts[0]) == ctx.meas_precise_len
    ):
        ctx.beats = [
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


def pass_both_single_chord_collapse(ctx: MeasureContext) -> None:
    """0: Collapse phantom extra beats/rests inside a visually single-chord full-measure bar."""
    if ctx.item.mode != "both" or not ctx.beats:
        return
    vb_feat = ctx.item.visual_both_features
    if not (vb_feat is not None and vb_feat.tab_beat_count == 1 and not vb_feat.has_right_notation_rest):
        return
    full_parts = decompose_precise_duration(ctx.meas_precise_len)
    if not (len(full_parts) == 1 and duration_to_precise(full_parts[0]) == ctx.meas_precise_len):
        return

    beats = ctx.beats
    if not beats[0].is_rest and beats[0].notes:
        if vb_feat.notation_stem_count == 0 and (
            len(beats) > 1 or duration_to_precise(beats[0].duration) != ctx.meas_precise_len
        ):
            beats = [beats[0]]
            beats[0].duration = full_parts[0]
        elif len(beats) > 1 and duration_to_precise(beats[0].duration) == ctx.meas_precise_len:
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
    ctx.beats = beats


def pass_both_drop_trailing_null_rests(ctx: MeasureContext) -> None:
    """0a-2: Drop trailing phantom rests originating from all-null-fret tie-arc events."""
    if ctx.item.mode != "both" or len(ctx.beats) < 2:
        return
    vb_feat = ctx.item.visual_both_features
    if (
        vb_feat is not None
        and not vb_feat.has_trailing_notation_rest
        and id(ctx.beats[-1]) in ctx.null_rest_beat_ids
    ):
        while len(ctx.beats) >= 2 and id(ctx.beats[-1]) in ctx.null_rest_beat_ids:
            ctx.beats.pop()


def pass_both_overflow_dup_chord_remove(ctx: MeasureContext) -> None:
    """0b: Remove one overflowing phantom duplicate chord when TAB & notation stems confirm K beats."""
    if ctx.item.mode != "both" or not ctx.beats:
        return
    vb_feat = ctx.item.visual_both_features
    beats = ctx.beats
    if not (
        vb_feat is not None
        and vb_feat.tab_beat_count >= 2
        and sum(duration_to_precise(b.duration) for b in beats) > ctx.meas_precise_len
    ):
        return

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
            if sum(duration_to_precise(b.duration) for b in rem_beats) != ctx.meas_precise_len:
                continue
            dots_match = len(vb_feat.beat_dots) == len(rem_beats) and all(
                (b.duration.dotted or b.duration.double_dotted) == d
                for b, d in zip(rem_beats, vb_feat.beat_dots)
            )
            is_strict_overflow_tail = (
                k_dup == len(beats) - 1
                and beats[k_dup].start_tick_in_measure is not None
                and beats[k_dup].start_tick_in_measure >= ctx.meas_ticks_for_x
                and not any(b.duration.dotted or b.duration.double_dotted for b in rem_beats)
            )
            if dots_match or is_strict_overflow_tail:
                dup_drop_cands.append(k_dup)

        if len(dup_drop_cands) > 1:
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
            overflow_cands = [
                k
                for k in dup_drop_cands
                if beats[k].start_tick_in_measure is not None
                and beats[k].start_tick_in_measure >= ctx.meas_ticks_for_x
            ]
            if len(overflow_cands) == 1:
                dup_drop_cands = overflow_cands

        if len(dup_drop_cands) == 1:
            drop_i = dup_drop_cands[0]
            ctx.beats = beats[:drop_i] + beats[drop_i + 1 :]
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
                if sum(duration_to_precise(b.duration) for b in rem_beats) == ctx.meas_precise_len:
                    ctx.beats = rem_beats


def pass_both_overflow_dup_slide_remove(ctx: MeasureContext) -> None:
    """0b-2: Remove overflowing impossible same-string same-fret duplicate slide beat."""
    if ctx.item.mode != "both" or len(ctx.beats) < 3:
        return
    beats = ctx.beats
    if sum(duration_to_precise(b.duration) for b in beats) <= ctx.meas_precise_len:
        return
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
            if sum(duration_to_precise(b.duration) for b in rem_sd) == ctx.meas_precise_len:
                slide_dup_cands.append(k_sd)
    if len(slide_dup_cands) == 1:
        d_sd = slide_dup_cands[0]
        ctx.beats = beats[:d_sd] + beats[d_sd + 1 :]


def pass_both_visual_x_rescue(ctx: MeasureContext) -> None:
    """0b-3: Restore missing dead-note 'X' glyphs and rescue displaced frets onto adjacent strings."""
    if ctx.item.mode != "both" or not ctx.beats:
        return
    vb_feat = ctx.item.visual_both_features
    if not (vb_feat is not None and vb_feat.beat_dead_note_strings and any(vb_feat.beat_dead_note_strings)):
        return
    non_rest_bis_x = [bi for bi, b in enumerate(ctx.beats) if not b.is_rest and b.notes]
    if not (
        vb_feat.tab_beat_count == len(non_rest_bis_x)
        and len(vb_feat.beat_dead_note_strings) == len(non_rest_bis_x)
    ):
        return

    for nr_i, bi in enumerate(non_rest_bis_x):
        dead_strs = vb_feat.beat_dead_note_strings[nr_i]
        if not dead_strs:
            continue
        b_x = ctx.beats[bi]
        non_x_strs = (
            vb_feat.beat_non_x_strings[nr_i]
            if nr_i < len(vb_feat.beat_non_x_strings)
            else ()
        )
        changed_x = False
        for s_idx in dead_strs:
            if not (1 <= s_idx <= ctx.num_strings):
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
                            1 <= adj_s <= ctx.num_strings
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


def pass_both_fade_in_verify(ctx: MeasureContext) -> None:
    """0c: Reject hallucinated VLM fade_in tokens when no '<' hairpin is visually present."""
    if ctx.item.mode != "both" or not ctx.beats:
        return
    vb_feat = ctx.item.visual_both_features
    if vb_feat is None or not any(n.effects.fade_in for b in ctx.beats for n in b.notes):
        return
    non_rest_bis_fade = [bi for bi, b in enumerate(ctx.beats) if not b.is_rest and b.notes]
    if vb_feat.tab_beat_count == len(non_rest_bis_fade) and non_rest_bis_fade:
        valid_fade_bis = {
            non_rest_bis_fade[fi]
            for fi in vb_feat.fade_in_beat_indices
            if 0 <= fi < len(non_rest_bis_fade)
        }
        for bi, b in enumerate(ctx.beats):
            if bi not in valid_fade_bis:
                for n in b.notes:
                    n.effects.fade_in = False
    elif vb_feat.tab_beat_count == 1 and not vb_feat.fade_in_beat_indices:
        for b in ctx.beats:
            for n in b.notes:
                n.effects.fade_in = False


def pass_both_brush_stroke_align(ctx: MeasureContext) -> None:
    """0d: Align visually detected wavy TAB brush/arpeggio arrows 1:1 onto multi-note chords."""
    if ctx.item.mode != "both" or not ctx.beats:
        return
    vb_feat = ctx.item.visual_both_features
    if vb_feat is None or not vb_feat.beat_stroke_directions:
        return
    non_rest_bis_str = [bi for bi, b in enumerate(ctx.beats) if not b.is_rest and b.notes]
    if (
        vb_feat.tab_beat_count == len(non_rest_bis_str)
        and len(vb_feat.beat_stroke_directions) == len(non_rest_bis_str)
    ):
        for nr_i, bi in enumerate(non_rest_bis_str):
            vis_dir = vb_feat.beat_stroke_directions[nr_i]
            b_str = ctx.beats[bi]
            if (
                vis_dir in ("down", "up")
                and len(b_str.notes) >= 2
                and not all(n.tied for n in b_str.notes)
            ):
                b_str.stroke = StrokeIR(direction=vis_dir, value=16)  # type: ignore[arg-type]
            elif b_str.stroke is not None:
                b_str.stroke = None


def pass_both_pinch_harmonic_align(ctx: MeasureContext) -> None:
    """0e: Align above-TAB 'PH -----|' spans and '<N>' node frets to TuxGuitar P.H indices."""
    if ctx.item.mode != "both" or not ctx.beats:
        return
    vb_feat = ctx.item.visual_both_features
    if vb_feat is None or not vb_feat.pinch_harmonic_spans:
        return
    non_rest_bis_ph = [bi for bi, b in enumerate(ctx.beats) if not b.is_rest and b.notes]
    if vb_feat.tab_beat_count == len(non_rest_bis_ph) and non_rest_bis_ph:
        _tg_harm_offset_to_data = {12: 0, 9: 1, 5: 2, 7: 3, 4: 4, 3: 5}
        for ps, pe in vb_feat.pinch_harmonic_spans:
            for nr_i in range(max(0, ps), min(len(non_rest_bis_ph), pe + 1)):
                b_ph = ctx.beats[non_rest_bis_ph[nr_i]]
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


def pass_both_parenthesized_ties(ctx: MeasureContext) -> None:
    """1a & 1b: Promote parenthesized ghost-note continuations to tied=True across & within bars."""
    if ctx.item.mode != "both" or not ctx.beats:
        return
    beats = ctx.beats

    # 1a. Cross-barline parenthesized / tied chord continuation on beat 0
    b0 = beats[0]
    if not b0.is_rest and b0.notes and ctx.open_state.last_beat_notes_by_string:
        has_tie_evidence = bool(ctx.incoming_tie_notes_b0) or bool(
            ctx.open_state.outgoing_ties_by_string
        )
        all_ghost_matching = all(
            n.effects.ghost_note
            and not n.effects.dead_note
            and ctx.open_state.last_beat_notes_by_string.get(n.string) == (n.fret, False)
            for n in b0.notes
        )
        for n in b0.notes:
            if n.effects.dead_note:
                continue
            prev_nf = ctx.open_state.last_beat_notes_by_string.get(n.string)
            if prev_nf is None or prev_nf[1]:
                continue
            prev_fret = prev_nf[0]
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
                elif has_tie_evidence and len(ctx.incoming_tie_notes_b0) >= 1 and len(b0.notes) >= 2:
                    if all(
                        ctx.open_state.last_beat_notes_by_string.get(cn.string) == (cn.fret, False)
                        for cn in b0.notes
                        if not cn.effects.dead_note
                    ):
                        n.tied = True
                        n.effects.ghost_note = False

        non_dead_b0 = [n for n in b0.notes if not n.effects.dead_note]
        if (
            len(non_dead_b0) >= 3
            and len(ctx.incoming_tie_notes_b0) >= 2
            and all(
                n.string in ctx.open_state.last_beat_notes_by_string
                and not ctx.open_state.last_beat_notes_by_string[n.string][1]
                for n in non_dead_b0
            )
        ):
            untied_b0 = [n for n in non_dead_b0 if not n.tied]
            if len(untied_b0) == 1:
                target_n = untied_b0[0]
                target_n.fret = ctx.open_state.last_beat_notes_by_string[target_n.string][0]
                target_n.tied = True
                target_n.effects.ghost_note = False

    # 1b. In-measure parenthesized tie continuation
    for bi in range(1, len(beats)):
        prev_b = beats[bi - 1]
        cur_b = beats[bi]
        if prev_b.is_rest or not prev_b.notes or cur_b.is_rest or not cur_b.notes:
            continue
        prev_map = {n.string: (n.fret, n.effects.dead_note) for n in prev_b.notes}
        has_local_tie = bi in ctx.local_tie_sources
        for n in cur_b.notes:
            if n.tied or n.effects.dead_note:
                continue
            if n.effects.ghost_note and prev_map.get(n.string) == (n.fret, False):
                if has_local_tie or all(cn.effects.ghost_note for cn in cur_b.notes):
                    n.tied = True
                    n.effects.ghost_note = False


def pass_both_visual_duration_repair(ctx: MeasureContext) -> None:
    """2a & 2b: Visual dot/double-dot repair, hollow notehead q->h promotion, and start-tick deltas."""
    if ctx.item.mode != "both" or not ctx.beats:
        return
    vb_feat = ctx.item.visual_both_features
    beats = ctx.beats

    eff_dot_counts: tuple[int, ...] | None = None
    if vb_feat is not None and vb_feat.beat_dot_counts:
        eff_dot_counts = vb_feat.beat_dot_counts
    elif ctx.item.visual_beat_dots is not None:
        eff_dot_counts = tuple(1 if d else 0 for d in ctx.item.visual_beat_dots)
    elif vb_feat is not None:
        eff_dot_counts = tuple(1 if d else 0 for d in vb_feat.beat_dots)

    # 2a-i. Double-dotted beat with phantom trailing rest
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
            if sum(duration_to_precise(d) for d in cand_dd) == ctx.meas_precise_len:
                for b, cd in zip(nr_prefix, cand_dd):
                    b.duration = cd
                beats = nr_prefix
                ctx.beats = beats

    # 2a-ii. Non-rest 1:1 visual dot-count repair
    cur_p_both = sum(duration_to_precise(b.duration) for b in beats)
    if (
        cur_p_both != ctx.meas_precise_len
        and eff_dot_counts is not None
        and len(eff_dot_counts) == len(beats)
        and all(not b.is_rest and b.notes for b in beats)
        and all(b.duration.tuplet_enters == 1 and b.duration.tuplet_times == 1 for b in beats)
    ):
        cand_durs = [
            DurationIR(
                value=b.duration.value,
                dotted=(dc == 1),
                double_dotted=(dc == 2),
            )
            for b, dc in zip(beats, eff_dot_counts)
        ]
        if sum(duration_to_precise(d) for d in cand_durs) == ctx.meas_precise_len:
            for b, cd in zip(beats, cand_durs):
                b.duration = cd
            cur_p_both = ctx.meas_precise_len

    # 2a-iii. Visual hollow-notehead quarter-to-half promotion
    if (
        cur_p_both < ctx.meas_precise_len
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
            if promoted_any and sum(duration_to_precise(d) for d in cand_hol_durs) == ctx.meas_precise_len:
                for bi, cd in enumerate(cand_hol_durs):
                    beats[bi].duration = cd
                cur_p_both = ctx.meas_precise_len

    # 2b. Start-tick delta duration repair (never stretch across a visually confirmed trailing rest)
    has_confirmed_trailing_rest = (
        cur_p_both < ctx.meas_precise_len
        and vb_feat is not None
        and vb_feat.has_trailing_notation_rest
        and not beats[-1].is_rest
    )
    if (
        not has_confirmed_trailing_rest
        and cur_p_both != ctx.meas_precise_len
        and all(b.start_tick_in_measure is not None for b in beats)
    ):
        starts = [int(b.start_tick_in_measure) for b in beats if b.start_tick_in_measure is not None]
        if (
            len(starts) == len(beats)
            and starts[0] == 0
            and starts[-1] < ctx.meas_ticks_for_x
            and all(starts[k] < starts[k + 1] for k in range(len(starts) - 1))
        ):
            tick_deltas = [starts[k + 1] - starts[k] for k in range(len(starts) - 1)] + [
                ctx.meas_ticks_for_x - starts[-1]
            ]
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
                and sum(duration_to_precise(d) for d in repaired_durs) == ctx.meas_precise_len
            ):
                for b, rd in zip(beats, repaired_durs):
                    b.duration = rd


def pass_both_outgoing_tie_complete(ctx: MeasureContext) -> None:
    """3: Complete duration of a solitary non-rest beat that ties across the right barline."""
    if ctx.item.mode != "both" or len(ctx.beats) != 1:
        return
    b0 = ctx.beats[0]
    if (
        not b0.is_rest
        and b0.notes
        and ctx.next_open.outgoing_ties_by_string
        and duration_to_precise(b0.duration) < ctx.meas_precise_len
    ):
        full_parts = decompose_precise_duration(ctx.meas_precise_len)
        if len(full_parts) == 1 and duration_to_precise(full_parts[0]) == ctx.meas_precise_len:
            b0.duration = full_parts[0]
