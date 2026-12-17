"""Multi-track time-signature consensus and synchronized ScoreIR assembly."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, cast

from video_to_tg.ir.schema import (
    ChannelIR,
    MeasureHeaderIR,
    ScoreIR,
    SongMetadata,
    TempoIR,
    TimeSignatureIR,
    TrackIR,
    TrackMeasureIR,
)
from video_to_tg.ocr.postprocess.context import (
    MeasureOcrInput,
    PassTraceEntry,
    TrackAssemblyConfig,
)
from video_to_tg.ocr.postprocess.parser import (
    _TIME_RE,
    _select_primary_voice,
    parse_observation_duration,
)
from video_to_tg.ocr.postprocess.pipeline import assemble_observations_to_score
from video_to_tg.tg_io.constants import WHOLE_PRECISE_DURATION
from video_to_tg.tg_io.validator import duration_to_precise, sanitize_score_for_tuxguitar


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
    disabled_passes: Collection[str] | None = None,
    trace_sink: list[PassTraceEntry] | None = None,
) -> ScoreIR:
    """Assemble synchronized multi-track GuitarOCR observations into one valid TuxGuitar 2.0 ScoreIR."""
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
            disabled_passes=disabled_passes,
            trace_sink=trace_sink,
            track_index=t_idx,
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
        tr.capo = 0
        tr.color = cfg.color if cfg.color else _DEFAULT_TRACK_COLORS[t_idx % len(_DEFAULT_TRACK_COLORS)]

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
