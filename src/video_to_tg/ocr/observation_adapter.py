"""Backward-compatible facade for GuitarOCR Observation JSON -> ScoreIR assembly.

All post-processing passes now live in ``video_to_tg.ocr.postprocess``:
- ``context.py``: MeasureOcrInput, TrackAssemblyConfig, OpenSpanState, MeasureContext, PassTraceEntry
- ``parser.py``: duration/effect parsing, string disambiguation, primary-voice event parsing
- ``relations.py``: tie/hammer/slide/PM/let-ring resolution & hidden-fret tie recovery
- ``tab_passes.py``: TAB-mode visual verification (X, ink, bends, tremolos, stems)
- ``both_passes.py``: notation+TAB ('both'-mode) visual verification & duration repair
- ``pipeline.py``: explicit ``MEASURE_PASSES`` registry & ``assemble_observations_to_score``
- ``multitrack.py``: multi-track time-signature consensus & ``assemble_multitrack_observations_to_score``
"""

from __future__ import annotations

from video_to_tg.ocr.postprocess import (
    KNOWN_PASS_NAMES,
    MEASURE_PASSES,
    MeasureContext,
    MeasureOcrInput,
    OpenSpanState as _OpenSpanState,
    PassTraceEntry,
    TrackAssemblyConfig,
    _apply_event_effect_token,
    _apply_note_effect_token,
    _disambiguate_raw_note_strings,
    _estimate_obs_precise_duration,
    _extract_observed_time_sig,
    _infer_meter_from_precise_duration,
    _resolve_multitrack_time_signatures,
    _select_primary_voice,
    _signed_key_to_tg,
    assemble_multitrack_observations_to_score,
    assemble_observations_to_score,
    format_beats_compact,
    parse_observation_duration,
)

__all__ = [
    "KNOWN_PASS_NAMES",
    "MEASURE_PASSES",
    "MeasureContext",
    "MeasureOcrInput",
    "PassTraceEntry",
    "TrackAssemblyConfig",
    "assemble_multitrack_observations_to_score",
    "assemble_observations_to_score",
    "format_beats_compact",
    "parse_observation_duration",
    "_OpenSpanState",
    "_apply_event_effect_token",
    "_apply_note_effect_token",
    "_disambiguate_raw_note_strings",
    "_estimate_obs_precise_duration",
    "_extract_observed_time_sig",
    "_infer_meter_from_precise_duration",
    "_resolve_multitrack_time_signatures",
    "_select_primary_voice",
    "_signed_key_to_tg",
]
