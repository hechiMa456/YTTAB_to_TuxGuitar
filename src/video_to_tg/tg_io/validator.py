"""TuxGuitar 2.0 structural validator and automatic sanitizer.

Enforces every invariant checked by TuxGuitar 2.0's ``TGMeasureManager.getMeasureErrors``:
1. Exact voice duration fit per measure (no VOICE_TOO_LONG, VOICE_TOO_SHORT, VOICE_OVERLAP,
   VOICE_DISCONTINUOUS, or VOICE_EARLY_START).
2. Valid tied notes only (no TYPE_TIED_NOTE_ERROR: a tied note must immediately follow a
   non-dead note on the exact same string and fret in the same voice).
"""

from __future__ import annotations

from video_to_tg.ir.schema import BeatIR, DurationIR, MeasureHeaderIR, ScoreIR, TrackIR
from video_to_tg.tg_io.constants import WHOLE_PRECISE_DURATION

# Smallest non-tuplet unit: 64th note = 180,180 precise units
UNIT_64 = WHOLE_PRECISE_DURATION // 64

# Canonical non-tuplet durations in descending order of precise length
_STANDARD_PRECISE_DURATIONS: list[tuple[int, DurationIR]] = [
    (WHOLE_PRECISE_DURATION, DurationIR(value=1)),
    ((WHOLE_PRECISE_DURATION * 3) // 4, DurationIR(value=2, dotted=True)),
    (WHOLE_PRECISE_DURATION // 2, DurationIR(value=2)),
    ((WHOLE_PRECISE_DURATION * 3) // 8, DurationIR(value=4, dotted=True)),
    (WHOLE_PRECISE_DURATION // 4, DurationIR(value=4)),
    ((WHOLE_PRECISE_DURATION * 3) // 16, DurationIR(value=8, dotted=True)),
    (WHOLE_PRECISE_DURATION // 8, DurationIR(value=8)),
    ((WHOLE_PRECISE_DURATION * 3) // 32, DurationIR(value=16, dotted=True)),
    (WHOLE_PRECISE_DURATION // 16, DurationIR(value=16)),
    ((WHOLE_PRECISE_DURATION * 3) // 64, DurationIR(value=32, dotted=True)),
    (WHOLE_PRECISE_DURATION // 32, DurationIR(value=32)),
    (WHOLE_PRECISE_DURATION // 64, DurationIR(value=64)),
]


def duration_to_precise(duration: DurationIR) -> int:
    """Convert a DurationIR into TuxGuitar 2.0 exact integer precise time."""
    base = WHOLE_PRECISE_DURATION // duration.value
    if duration.dotted:
        base = (base * 3) // 2
    elif duration.double_dotted:
        base = (base * 7) // 4
    if duration.tuplet_enters != duration.tuplet_times:
        base = (base * duration.tuplet_times) // duration.tuplet_enters
    return max(1, base)


def measure_precise_length(header: MeasureHeaderIR) -> int:
    """Exact TuxGuitar 2.0 precise length of a measure."""
    return header.time_signature.numerator * (
        WHOLE_PRECISE_DURATION // header.time_signature.denominator
    )


def decompose_precise_duration(precise_len: int) -> list[DurationIR]:
    """Decompose any positive multiple of UNIT_64 into minimal exact standard DurationIRs."""
    rem = precise_len
    out: list[DurationIR] = []
    for p_val, dur in _STANDARD_PRECISE_DURATIONS:
        while rem >= p_val:
            out.append(dur.model_copy())
            rem -= p_val
    return out


def _shorter_duration(dur: DurationIR) -> DurationIR | None:
    """Return the next shorter valid standard DurationIR, or None if already at 64th note."""
    cur_p = duration_to_precise(dur)
    for p_val, cand in _STANDARD_PRECISE_DURATIONS:
        if p_val < cur_p:
            return cand.model_copy()
    return None


def _nearest_standard_duration(precise_val: int) -> DurationIR:
    best = _STANDARD_PRECISE_DURATIONS[-1][1]
    best_err = abs(_STANDARD_PRECISE_DURATIONS[-1][0] - precise_val)
    for p_val, cand in _STANDARD_PRECISE_DURATIONS:
        err = abs(p_val - precise_val)
        if err < best_err:
            best_err = err
            best = cand
    return best.model_copy()


def fit_measure_beats(beats: list[BeatIR], measure_len: int) -> list[BeatIR]:
    """Adjust *beats* so ``sum(duration_to_precise(b.duration)) == measure_len`` exactly.

    Preserves already-valid measures (including valid tuplets) verbatim.
    """
    if not beats:
        return [BeatIR(duration=d, is_rest=True) for d in decompose_precise_duration(measure_len)]

    cloned = [b.model_copy(deep=True) for b in beats]
    total = sum(duration_to_precise(b.duration) for b in cloned)
    if total == measure_len:
        return cloned

    # If remaining delta isn't divisible by UNIT_64 (e.g. incomplete tuplet), normalize lone tuplets
    if abs(measure_len - total) % UNIT_64 != 0:
        for b in cloned:
            if b.duration.tuplet_enters != b.duration.tuplet_times:
                b.duration = _nearest_standard_duration(duration_to_precise(b.duration))
        total = sum(duration_to_precise(b.duration) for b in cloned)

    # 1. Shrink overlong measures (prevents TuxGuitar VOICE_TOO_LONG)
    if total > measure_len:
        # First drop or shorten trailing rest beats if present
        while total > measure_len and len(cloned) > 1 and (cloned[-1].is_rest or not cloned[-1].notes):
            excess = total - measure_len
            last_p = duration_to_precise(cloned[-1].duration)
            if last_p <= excess:
                cloned.pop()
                total -= last_p
            else:
                shorter = _shorter_duration(cloned[-1].duration)
                if shorter is None:
                    cloned.pop()
                    total -= last_p
                else:
                    cloned[-1].duration = shorter
                    total = sum(duration_to_precise(b.duration) for b in cloned)

        # Next shorten the longest non-64th beat step by step (preserves all notes!)
        guard = 0
        while total > measure_len and guard < 256:
            guard += 1
            best_idx = -1
            best_p = 0
            # Prefer shortening beats whose duration can shrink cleanly without overshooting too far
            for idx, b in enumerate(cloned):
                p = duration_to_precise(b.duration)
                if p > UNIT_64 and p > best_p:
                    best_p = p
                    best_idx = idx
            if best_idx < 0:
                break
            shorter = _shorter_duration(cloned[best_idx].duration)
            if shorter is None:
                break
            cloned[best_idx].duration = shorter
            total = sum(duration_to_precise(b.duration) for b in cloned)

        # Last resort if a measure somehow contains >64 notes: trim trailing beats past measure_len
        while total > measure_len and len(cloned) > 1:
            removed = cloned.pop()
            total -= duration_to_precise(removed.duration)

        if total > measure_len:
            # Single beat still longer than measure (e.g. whole note in 3/4) -> replace with max fit
            parts = decompose_precise_duration(measure_len)
            cloned[0].duration = parts[0]
            total = duration_to_precise(cloned[0].duration)

    # 2. Pad short measures with exact rests (prevents TuxGuitar VOICE_TOO_SHORT)
    if total < measure_len:
        gap = measure_len - total
        if gap % UNIT_64 != 0:
            # Normalize any remaining tuplet so gap is guaranteed divisible by UNIT_64
            for b in cloned:
                if b.duration.tuplet_enters != b.duration.tuplet_times:
                    b.duration = _nearest_standard_duration(duration_to_precise(b.duration))
            return fit_measure_beats(cloned, measure_len)

        rest_durs = decompose_precise_duration(gap)
        for rd in rest_durs:
            cloned.append(BeatIR(duration=rd, is_rest=True, notes=[]))

    return cloned


def sanitize_track_ties(track: TrackIR) -> None:
    """Enforce TuxGuitar 2.0 tie validity (mirroring TGTrackManager.getPreviousNoteForTie).

    In TuxGuitar 2.0, a tied note is valid iff the immediately preceding non-empty voice has a note
    on the exact same string and fret value (including a preceding dead note at fret 0). When a note
    is validly tied, TuxGuitar's ``TGMeasureManager.changeTieNote`` clears ``deadNote`` (and we also
    clear ``ghostNote`` so ties take precedence cleanly with 0 Measure errors).
    """
    prev_notes: dict[int, int] = {}  # string -> fret (includes dead notes at fret 0)
    for measure in track.measures:
        for beat in measure.beats:
            effective_notes = [] if beat.is_rest else beat.notes
            if not effective_notes:
                prev_notes = {}
                continue
            cur_notes: dict[int, int] = {}
            for note in effective_notes:
                if note.tied:
                    prev_fret = prev_notes.get(note.string)
                    if prev_fret is None or prev_fret != note.fret:
                        note.tied = False
                    else:
                        note.effects.dead_note = False
                        note.effects.ghost_note = False
                cur_notes[note.string] = note.fret
            prev_notes = cur_notes


def sanitize_score_for_tuxguitar(score: ScoreIR) -> ScoreIR:
    """Return a sanitized copy of *score* guaranteed to pass TuxGuitar 2.0's measure validator."""
    clean = score.model_copy(deep=True)
    n_headers = len(clean.measure_headers)
    for track in clean.tracks:
        # Ensure track measure count matches measure_headers count
        while len(track.measures) < n_headers:
            from video_to_tg.ir.schema import TrackMeasureIR

            track.measures.append(TrackMeasureIR())
        if len(track.measures) > n_headers:
            track.measures = track.measures[:n_headers]

        for idx, header in enumerate(clean.measure_headers):
            m_len = measure_precise_length(header)
            track.measures[idx].beats = fit_measure_beats(track.measures[idx].beats, m_len)

        sanitize_track_ties(track)
    return clean


def validate_score_for_tuxguitar(score: ScoreIR) -> list[str]:
    """Mirror TuxGuitar 2.0's ``TGMeasureManager.getMeasureErrors`` and return any violations."""
    errors: list[str] = []
    for t_idx, track in enumerate(score.tracks, start=1):
        if len(track.measures) != len(score.measure_headers):
            errors.append(
                f"Track {t_idx}: measure count {len(track.measures)} != header count {len(score.measure_headers)}"
            )
            continue

        prev_notes: dict[int, int] = {}
        for m_idx, (header, measure) in enumerate(zip(score.measure_headers, track.measures), start=1):
            m_len = measure_precise_length(header)
            if not measure.beats:
                errors.append(f"Track {t_idx}, measure {m_idx}, voice 1 has no beats")
                prev_notes = {}
                continue

            total = sum(duration_to_precise(b.duration) for b in measure.beats)
            if total > m_len:
                errors.append(f"Track {t_idx}, measure {m_idx}, voice 1 is too long ({total} > {m_len})")
            elif total < m_len:
                errors.append(f"Track {t_idx}, measure {m_idx}, voice 1 is too short ({total} < {m_len})")

            for beat in measure.beats:
                effective_notes = [] if beat.is_rest else beat.notes
                if not effective_notes:
                    prev_notes = {}
                    continue
                cur_notes: dict[int, int] = {}
                for note in effective_notes:
                    if note.tied:
                        prev_fret = prev_notes.get(note.string)
                        if note.effects.dead_note or prev_fret is None or prev_fret != note.fret:
                            errors.append(
                                f"Track {t_idx}, measure {m_idx}, voice 1, invalid tied note "
                                f"(S{note.string}:F{note.fret}, prev={prev_fret})"
                            )
                    cur_notes[note.string] = note.fret
                prev_notes = cur_notes

    return errors
