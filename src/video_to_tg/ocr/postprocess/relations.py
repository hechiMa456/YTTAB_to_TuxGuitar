"""Relation resolution passes (ties, hammer/slide, palm mute, let ring, hidden-fret recovery)."""

from __future__ import annotations

from video_to_tg.ir.schema import NoteEffectIR, NoteIR
from video_to_tg.ocr.postprocess.context import MeasureContext


def pass_resolve_relations(ctx: MeasureContext) -> None:
    """Resolve local & cross-measure relations (tie, hammer, slide, pm, let)."""
    obs = ctx.obs
    item = ctx.item
    beats = ctx.beats
    raw_rels = obs.get("relations") if isinstance(obs.get("relations"), list) else []

    for rel in raw_rels:
        if not isinstance(rel, dict):
            continue
        kind = rel.get("kind")
        r_start = rel.get("start")
        r_end = rel.get("end")

        is_curve_tie = kind is None and rel.get("shape") == "curve"
        if kind in ("tie", "hammer", "sl", "ss") or is_curve_tie:
            eff_note_kind = "tie" if is_curve_tie else kind
            if eff_note_kind == "tie" and r_start == "left" and isinstance(r_end, list) and len(r_end) == 3:
                v, ev_i, n_i = r_end
                if (v is None or v == ctx.primary_voice_id) and (ev_i, n_i) in ctx.note_lookup:
                    target_note = ctx.note_lookup[(ev_i, n_i)]
                    if ev_i == 0:
                        ctx.incoming_tie_notes_b0.add(n_i)
                    if (
                        (ev_i, n_i) in ctx.null_fret_notes
                        and target_note.string in ctx.open_state.outgoing_ties_by_string
                    ):
                        target_note.fret = ctx.open_state.outgoing_ties_by_string[target_note.string]
                        target_note.tied = True
                        target_note.effects.dead_note = False
                        target_note.effects.ghost_note = False
                    elif eff_note_kind == "tie" and not is_curve_tie:
                        target_note.tied = True
                        target_note.effects.dead_note = False
                        target_note.effects.ghost_note = False
            elif eff_note_kind == "tie" and r_end == "right" and isinstance(r_start, list) and len(r_start) == 3:
                v, ev_i, n_i = r_start
                if (v is None or v == ctx.primary_voice_id) and (ev_i, n_i) in ctx.note_lookup:
                    src_note = ctx.note_lookup[(ev_i, n_i)]
                    ctx.next_open.outgoing_ties_by_string[src_note.string] = src_note.fret
            elif isinstance(r_start, list) and len(r_start) == 3 and isinstance(r_end, list) and len(r_end) == 3:
                v1, e1, n1 = r_start
                v2, e2, n2 = r_end
                src = ctx.note_lookup.get((e1, n1)) if (v1 is None or v1 == ctx.primary_voice_id) else None
                dst = ctx.note_lookup.get((e2, n2)) if (v2 is None or v2 == ctx.primary_voice_id) else None
                if eff_note_kind == "tie" and dst is not None:
                    if src is not None and src.string != dst.string:
                        alt_match: tuple[int, NoteIR] | None = None
                        for (lk_e, lk_n), lk_obj in ctx.note_lookup.items():
                            if lk_e == e2 and lk_obj.string == src.string:
                                if (lk_e, lk_n) in ctx.null_fret_notes:
                                    alt_match = (lk_n, lk_obj)
                                    break
                                if alt_match is None:
                                    alt_match = (lk_n, lk_obj)
                        if alt_match is None:
                            continue
                        n2, dst = alt_match

                    if e2 in ctx.explicit_dead_evs:
                        continue
                    if e1 not in ctx.printed_int_evs and e2 in ctx.printed_int_evs:
                        continue

                    if (e2, n2) in ctx.null_fret_notes and src is not None:
                        dst.fret = src.fret
                        dst.tied = True
                        dst.effects.dead_note = False
                        dst.effects.ghost_note = False
                        dst.effects.hammer = False
                        if e2 > e1:
                            ctx.local_tie_sources[e2] = e1
                    elif not is_curve_tie:
                        allow_printed_local_tie = True
                        if e2 in ctx.printed_int_evs and item.visual_ties is not None:
                            gap_x = 0.5 * (ctx.beat_x_est(e1) + ctx.beat_x_est(e2))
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
                                ctx.local_tie_sources[e2] = e1
                elif eff_note_kind == "hammer" and src is not None:
                    src.effects.hammer = True
                elif eff_note_kind in ("sl", "ss") and src is not None:
                    src.effects.slide = True

        elif kind in ("pm", "let") or (
            kind is None and (ctx.open_state.pm_active or ctx.open_state.let_ring_active)
        ):
            eff_kind = kind
            if eff_kind is None:
                eff_kind = "pm" if ctx.open_state.pm_active else "let"

            ev_from = 0
            ev_to = len(beats) - 1
            if isinstance(r_start, list) and len(r_start) >= 2 and isinstance(r_start[1], int):
                ev_from = max(0, r_start[1])
            elif r_start == "left":
                ev_from = 0

            if r_end == "right":
                ev_to = len(beats) - 1
                if eff_kind == "pm":
                    ctx.next_open.pm_active = True
                elif eff_kind == "let":
                    ctx.next_open.let_ring_active = True
            elif r_end is None:
                ev_to = ev_from
            elif isinstance(r_end, list) and len(r_end) >= 2 and isinstance(r_end[1], int):
                ev_to = min(len(beats) - 1, r_end[1])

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
                                        ctx.next_open.pm_active = False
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


def pass_cross_bar_tie_string_align(ctx: MeasureContext) -> None:
    """Realign incoming cross-bar tied chords that slipped vertically by +-1 string."""
    beats = ctx.beats
    if (
        beats
        and not beats[0].is_rest
        and len(beats[0].notes) >= 2
        and len(ctx.incoming_tie_notes_b0) == len(beats[0].notes)
        and len(ctx.open_state.outgoing_ties_by_string) == len(beats[0].notes)
    ):
        cur_notes_sorted = sorted(beats[0].notes, key=lambda n: n.string)
        prev_items = sorted(ctx.open_state.outgoing_ties_by_string.items())
        cur_strs = [n.string for n in cur_notes_sorted]
        prev_strs = [s for s, _ in prev_items]
        deltas = {c - p for c, p in zip(cur_strs, prev_strs)}
        if len(deltas) == 1 and next(iter(deltas)) in (-1, 1):
            if all(n.fret == pf for n, (_, pf) in zip(cur_notes_sorted, prev_items)):
                for n, (ps, pf) in zip(cur_notes_sorted, prev_items):
                    n.string = ps
                    n.fret = pf
                    n.tied = True
                if len(beats) == 1 and ctx.next_open.outgoing_ties_by_string:
                    ctx.next_open.outgoing_ties_by_string = {ps: pf for ps, pf in prev_items}


def pass_hidden_fret_tie_propagation(ctx: MeasureContext) -> None:
    """Propagate all valid chord strings onto pure hidden-fret in-measure tied beats."""
    beats = ctx.beats
    for e2, e1 in sorted(ctx.local_tie_sources.items()):
        if (
            0 <= e1 < e2 < len(beats)
            and e2 not in ctx.printed_int_evs
            and e2 not in ctx.explicit_dead_evs
            and not beats[e1].is_rest
            and beats[e1].notes
        ):
            valid_src_notes = [
                src_n for src_n in beats[e1].notes if not ctx.is_unresolved_null_note(e1, src_n)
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
            for key in [k for k in ctx.null_fret_notes if k[0] == e2]:
                ctx.null_fret_notes.discard(key)


def pass_visual_arc_tie_recovery(ctx: MeasureContext) -> None:
    """Recover null-fret ties from immediately preceding beat when OpenCV confirms interior tie arcs."""
    item = ctx.item
    beats = ctx.beats
    if item.visual_ties is None or not item.visual_ties.interior_arc_x_ratios or len(beats) < 2:
        return

    stem_x_for_bi: dict[int, float] = {}
    if item.visual_glyphs is not None and item.visual_glyphs.stem_x_ratios:
        sxs = item.visual_glyphs.stem_x_ratios
        nrb = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
        if len(sxs) == len(nrb):
            stem_x_for_bi = {bi: sxs[k] for k, bi in enumerate(nrb)}
        elif len(sxs) == len(beats):
            stem_x_for_bi = {bi: sxs[bi] for bi in range(len(beats))}

    for ev_i in range(1, len(beats)):
        if ev_i in ctx.printed_int_evs:
            continue
        prev_b = beats[ev_i - 1]
        cur_b = beats[ev_i]
        if prev_b.is_rest or not prev_b.notes or cur_b.is_rest or not cur_b.notes:
            continue
        unres_keys = [
            (ev_i, n_i)
            for (e_k, n_i) in ctx.null_fret_notes
            if e_k == ev_i
            and (ev_i, n_i) in ctx.note_lookup
            and not ctx.note_lookup[(ev_i, n_i)].tied
            and not ctx.note_lookup[(ev_i, n_i)].effects.dead_note
        ]
        if not unres_keys:
            continue
        x1 = stem_x_for_bi.get(ev_i - 1, ctx.beat_x_est(ev_i - 1))
        x2 = stem_x_for_bi.get(ev_i, ctx.beat_x_est(ev_i))
        mid_x = 0.5 * (x1 + x2)
        has_arc = any(
            abs(ax - mid_x) <= 0.14 or (x1 - 0.03 <= ax <= x2 + 0.06)
            for ax in item.visual_ties.interior_arc_x_ratios
        )
        if not has_arc:
            continue
        prev_valid_by_str = {
            n.string: n
            for n in prev_b.notes
            if not any(
                ctx.note_lookup.get((ev_i - 1, lk_n)) is n
                and (ev_i - 1, lk_n) in ctx.null_fret_notes
                and not n.tied
                and not n.effects.dead_note
                for lk_e, lk_n in ctx.null_fret_notes
                if lk_e == ev_i - 1
            )
        }
        recovered_strings: set[int] = set()
        for key in unres_keys:
            n_obj = ctx.note_lookup[key]
            if n_obj.string in prev_valid_by_str:
                src_p = prev_valid_by_str[n_obj.string]
                n_obj.fret = src_p.fret
                n_obj.tied = True
                n_obj.effects.dead_note = False
                n_obj.effects.ghost_note = False
                n_obj.effects.hammer = False
                ctx.null_fret_notes.discard(key)
                recovered_strings.add(n_obj.string)

        if (
            ev_i not in ctx.printed_int_evs
            and ev_i not in ctx.explicit_dead_evs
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


def pass_cleanup_null_frets(ctx: MeasureContext) -> None:
    """Resolve remaining null-fret notes (convert inside dead-note chords to 'X', else drop)."""
    for ev_i, n_i in sorted(ctx.null_fret_notes):
        note_ir = ctx.note_lookup.get((ev_i, n_i))
        if note_ir is None or note_ir.tied or note_ir.effects.dead_note:
            continue
        beat = ctx.beats[ev_i]
        dead_mates = sum(1 for n in beat.notes if n is not note_ir and n.effects.dead_note)
        if dead_mates >= 2:
            note_ir.effects.dead_note = True
            note_ir.fret = 0
        else:
            if note_ir in beat.notes:
                beat.notes.remove(note_ir)
            if not beat.notes:
                beat.is_rest = True
                ctx.null_rest_beat_ids.add(id(beat))
