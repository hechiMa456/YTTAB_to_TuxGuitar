"""Visual verification and rhythm reconciliation passes (primarily TAB-only visual cues + shared)."""

from __future__ import annotations

from typing import Any

from video_to_tg.ir.schema import BeatIR, BendPointIR, NoteEffectIR, NoteIR
from video_to_tg.ocr.postprocess.context import MeasureContext
from video_to_tg.tg_io.constants import WHOLE_PRECISE_DURATION
from video_to_tg.tg_io.validator import decompose_precise_duration, duration_to_precise


def pass_tab_stroke_arrow_verify(ctx: MeasureContext) -> None:
    """Reject hallucinated stroke_down/up effects when no brush-stroke arrow exists in the crop."""
    item = ctx.item
    if item.visual_stroke_arrows is None or not ctx.beats:
        return
    for bi, b in enumerate(ctx.beats):
        if b.stroke is not None:
            bx = ctx.beat_x_est(bi)
            has_arrow = any(abs(ax - bx) <= 0.14 for ax in item.visual_stroke_arrows)
            if not has_arrow:
                b.stroke = None


def pass_tab_visual_x_verify(ctx: MeasureContext) -> None:
    """Beat-aligned visual 'X' dead-note verification (runs before hidden-fret tie propagation)."""
    item = ctx.item
    beats = ctx.beats
    if item.visual_glyphs is None or not beats:
        return
    x_map = item.visual_glyphs.x_ratios_by_string
    stem_xs = item.visual_glyphs.stem_x_ratios
    non_x_per_stem = item.visual_glyphs.non_x_strings_by_stem
    if not x_map or not stem_xs:
        return

    non_rest_bis = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
    bi_to_stem: dict[int, int] = {}
    if len(stem_xs) == len(non_rest_bis):
        bi_to_stem = {bi: k for k, bi in enumerate(non_rest_bis)}
    elif len(stem_xs) == len(beats):
        bi_to_stem = {bi: bi for bi in range(len(beats))}
    elif len(stem_xs) >= 2 and non_rest_bis:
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

    if not bi_to_stem:
        return

    tol = min(0.04, 0.40 / max(2, len(stem_xs)))
    for s_idx, xrs in sorted(x_map.items()):
        if not (1 <= s_idx <= ctx.num_strings):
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
                if len(b.notes) == 1 and existing.fret > 0 and stem_k < len(non_x_per_stem):
                    occ_neighbors = non_x_per_stem[stem_k]
                    for adj_s in (s_idx + 1, s_idx - 1):
                        if 1 <= adj_s <= ctx.num_strings and adj_s in occ_neighbors:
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


def pass_tab_ink_chord_complete(ctx: MeasureContext) -> None:
    """Restore dropped chord strings from an identical-chord neighbor when OpenCV confirms digit ink."""
    item = ctx.item
    beats = ctx.beats
    if item.visual_glyphs is None or len(beats) < 2:
        return
    stem_xs_ink = item.visual_glyphs.stem_x_ratios
    non_x_ink = item.visual_glyphs.non_x_strings_by_stem
    if not stem_xs_ink or not non_x_ink:
        return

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


def pass_tab_single_string_shift(ctx: MeasureContext) -> None:
    """Correct 1-line vertical string slips on single notes when OpenCV confirms ink on adjacent string."""
    item = ctx.item
    beats = ctx.beats
    if item.visual_glyphs is None or not beats:
        return
    s_xs = item.visual_glyphs.stem_x_ratios
    non_x_ink_shift = item.visual_glyphs.non_x_strings_by_stem
    non_rest_bis_shift = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
    if not (s_xs and len(s_xs) == len(non_rest_bis_shift) and len(non_x_ink_shift) == len(s_xs)):
        return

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
            if 1 <= adj_s <= ctx.num_strings and adj_s in ink_strs
        ]
        if len(adj_hits) == 1 and len(ink_strs) == 1:
            old_s, new_s = note_s.string, adj_hits[0]
            note_s.string = new_s
            shifted_src = {bi}
            for dst_e, src_e in sorted(ctx.local_tie_sources.items()):
                if src_e in shifted_src and 0 <= dst_e < len(beats):
                    for dn in beats[dst_e].notes:
                        if dn.string == old_s and dn.tied:
                            dn.string = new_s
                    shifted_src.add(dst_e)
            if old_s in ctx.next_open.outgoing_ties_by_string and (len(beats) - 1) in shifted_src:
                fret_out = ctx.next_open.outgoing_ties_by_string.pop(old_s)
                ctx.next_open.outgoing_ties_by_string[new_s] = fret_out


def pass_tab_x_vs_zero(ctx: MeasureContext) -> None:
    """Correct dead-note 'X' misread as open-string fret 0 (and restore omitted whole-bar 'X')."""
    item = ctx.item
    beats = ctx.beats
    if item.visual_glyphs is None:
        return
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
                1 <= s_idx <= ctx.num_strings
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


def pass_tab_cross_bar_chord_ties(ctx: MeasureContext) -> None:
    """Verify, back-fill, reconcile, and complete cross-measure full-chord incoming ties."""
    item = ctx.item
    beats = ctx.beats
    visual_cross_strings = ctx.open_state.right_tie_strings | (
        item.visual_ties.left_tie_strings if item.visual_ties is not None else frozenset()
    )
    if not (beats and not beats[0].is_rest and beats[0].notes and ctx.open_state.last_beat_notes_by_string):
        return

    if visual_cross_strings:
        for n in beats[0].notes:
            if n.string in visual_cross_strings and n.string in ctx.open_state.last_beat_notes_by_string:
                prev_fret, prev_dead = ctx.open_state.last_beat_notes_by_string[n.string]
                if (n.effects.dead_note and (prev_dead or prev_fret == 0)) or (
                    not n.effects.dead_note and n.fret == prev_fret
                ):
                    n.fret = prev_fret
                    n.tied = True
                    n.effects.dead_note = False
                    n.effects.ghost_note = False
        if (
            ctx.track_measures
            and ctx.track_measures[-1].beats
            and not ctx.track_measures[-1].beats[-1].is_rest
            and sum(1 for n in beats[0].notes if n.tied) >= 2
        ):
            prev_last_beat = ctx.track_measures[-1].beats[-1]
            prev_strs = {pn.string for pn in prev_last_beat.notes}
            backfilled = False
            for n in beats[0].notes:
                if n.string in visual_cross_strings and n.string not in prev_strs:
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
        if (
            ctx.track_measures
            and ctx.track_measures[-1].beats
            and not ctx.track_measures[-1].beats[-1].is_rest
        ):
            prev_last_b = ctx.track_measures[-1].beats[-1]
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
                        or (len(ctx.track_measures[-1].beats) == 1 and len(common_s) >= 4)
                    )
                ):
                    ms = mismatched_s[0]
                    if len(ctx.track_measures[-1].beats) == 1 and not prev_by_s[ms].tied:
                        prev_by_s[ms].fret = cur_by_s[ms].fret
                    else:
                        cur_by_s[ms].fret = prev_by_s[ms].fret
                    cur_by_s[ms].tied = True
                    cur_by_s[ms].effects.dead_note = False
                    cur_by_s[ms].effects.ghost_note = False
        if all(n.tied for n in beats[0].notes):
            cur_b0_strings = {n.string for n in beats[0].notes}
            restored = False
            for s_idx in sorted(visual_cross_strings):
                if (
                    1 <= s_idx <= ctx.num_strings
                    and s_idx not in cur_b0_strings
                    and s_idx in ctx.open_state.last_beat_notes_by_string
                ):
                    prev_fret, _ = ctx.open_state.last_beat_notes_by_string[s_idx]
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
    elif item.visual_ties is None and len(ctx.incoming_tie_notes_b0) >= 2:
        for n in beats[0].notes:
            if n.string in ctx.open_state.last_beat_notes_by_string:
                prev_fret, prev_dead = ctx.open_state.last_beat_notes_by_string[n.string]
                if (n.effects.dead_note and (prev_dead or prev_fret == 0)) or (
                    not n.effects.dead_note and n.fret == prev_fret
                ):
                    n.fret = prev_fret
                    n.tied = True
                    n.effects.dead_note = False
                    n.effects.ghost_note = False


def pass_tab_visual_tremolos(ctx: MeasureContext) -> None:
    """Attach visually detected tremolo picking slashes and strip occluded duplicate bottom notes."""
    item = ctx.item
    beats = ctx.beats
    if not item.visual_tremolos or not beats:
        return
    meas_ticks = max(1, ctx.cur_ts.measure_ticks())
    for trem in item.visual_tremolos:
        origin_cands = [
            (bi, b)
            for bi, b in enumerate(beats)
            if not b.is_rest and b.notes and any(not n.tied for n in b.notes)
        ]
        if not origin_cands:
            origin_cands = [(bi, b) for bi, b in enumerate(beats) if not b.is_rest and b.notes]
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
                        if occ in ctx.next_open.outgoing_ties_by_string:
                            ctx.next_open.outgoing_ties_by_string.pop(occ, None)
                            ctx.next_open.outgoing_ties_by_string[occ - 1] = real_fret

        for n in target_beat.notes:
            if n.effects.tremolo_picking is None:
                n.effects.tremolo_picking = trem.tremolo_duration


def pass_tab_visual_bends(ctx: MeasureContext) -> None:
    """Attach visually detected bend arrows (including multi-bend, unison bends, cross-bar holds)."""
    item = ctx.item
    beats = ctx.beats
    if not ctx.all_visual_bends or not beats:
        return
    if any(bool(n.effects.bend) for b in beats for n in b.notes):
        return

    bend_stem_x: dict[int, float] = {}
    if item.visual_glyphs is not None and item.visual_glyphs.stem_x_ratios:
        b_sxs = item.visual_glyphs.stem_x_ratios
        b_nrb = [bi for bi, b in enumerate(beats) if not b.is_rest and b.notes]
        if len(b_sxs) == len(b_nrb):
            bend_stem_x = {bi: b_sxs[k] for k, bi in enumerate(b_nrb)}
        elif len(b_sxs) == len(beats):
            bend_stem_x = {bi: b_sxs[bi] for bi in range(len(beats))}

    used_bend_bis: set[int] = set()
    for vb in ctx.all_visual_bends:
        tip_x = vb.tip_x_ratio
        start_x = vb.start_x_ratio
        cand_beats = [
            (bi, b)
            for bi, b in enumerate(beats)
            if bi not in used_bend_bis
            and not b.is_rest
            and bend_stem_x.get(bi, ctx.beat_x_est(bi)) <= tip_x + 0.05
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

        if len(ctx.all_visual_bends) == 1:
            target_bi, target_b = cand_beats[0]
        else:
            target_bi, target_b = min(
                cand_beats,
                key=lambda pair: abs(bend_stem_x.get(pair[0], ctx.beat_x_est(pair[0])) - start_x)
                + (0.0 if bend_stem_x.get(pair[0], ctx.beat_x_est(pair[0])) <= start_x + 0.04 else 0.12),
            )
        used_bend_bis.add(target_bi)

        non_dead = [n for n in target_b.notes if not n.effects.dead_note]
        if not non_dead:
            continue
        if len(non_dead) == 1:
            origin_note = non_dead[0]
        elif len(non_dead) == 2:
            n_hi, n_lo = sorted(non_dead, key=lambda n: n.string)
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
        if origin_note.effects.hammer:
            origin_note.effects.hammer = False

        if (
            target_bi == 0
            and origin_note.tied
            and ctx.track_measures
            and len(ctx.track_measures[-1].beats) == 1
            and not ctx.track_measures[-1].beats[0].is_rest
        ):
            prev_origin = next(
                (
                    pn
                    for pn in ctx.track_measures[-1].beats[0].notes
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


def pass_tab_stem_timeline_reconcile(ctx: MeasureContext) -> None:
    """Reconcile duration/beat-count mismatches against OpenCV TAB stems (half-notes, triplets, +/-1 beat)."""
    item = ctx.item
    beats = ctx.beats
    if item.visual_glyphs is None or not item.visual_glyphs.stem_x_ratios or not beats:
        return

    m_len_precise = ctx.cur_ts.numerator * (WHOLE_PRECISE_DURATION // ctx.cur_ts.denominator)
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
            prev_match = i >= 2 and (_beat_sig(beats[i - 2]), _beat_sig(beats[i - 1])) == sig_pair
            next_match = (
                i + 3 < len(beats)
                and (_beat_sig(beats[i + 2]), _beat_sig(beats[i + 3])) == sig_pair
            )
            if prev_match or next_match:
                dropped_slice = (i, i + 2)
                break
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
            ctx.warnings.append(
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
                        err = sum(((st / float(t_span)) - xn) ** 2 for st, xn in zip(starts, x_norm))
                        return (tie_pen, err)

                    ins_idx = min(valid_cands, key=_cand_cost)
            if ins_idx is not None:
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
                    ctx.warnings.append(
                        f"Auto-corrected missing OCR beat using visual stem/rest timeline "
                        f"({len(ocr_stemmed_bis)} -> {n_vis_stems})."
                    )


def pass_chord_staccato_propagate(ctx: MeasureContext) -> None:
    """Propagate staccato on any note of a multi-note chord to all non-tied, non-dead chord notes."""
    for b in ctx.beats:
        if not b.is_rest and len(b.notes) >= 2 and any(n.effects.staccato for n in b.notes):
            for n in b.notes:
                if not n.tied and not n.effects.dead_note:
                    n.effects.staccato = True
