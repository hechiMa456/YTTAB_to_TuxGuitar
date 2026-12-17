"""Modular OCR post-processing pass pipeline."""

from video_to_tg.ocr.postprocess.context import (
    MeasureContext,
    MeasureOcrInput,
    OpenSpanState,
    PassTraceEntry,
    TrackAssemblyConfig,
    format_beats_compact,
)
from video_to_tg.ocr.postprocess.multitrack import (
    _estimate_obs_precise_duration,
    _extract_observed_time_sig,
    _infer_meter_from_precise_duration,
    _resolve_multitrack_time_signatures,
    assemble_multitrack_observations_to_score,
)
from video_to_tg.ocr.postprocess.parser import (
    _apply_event_effect_token,
    _apply_note_effect_token,
    _disambiguate_raw_note_strings,
    _select_primary_voice,
    _signed_key_to_tg,
    parse_observation_duration,
)
from video_to_tg.ocr.postprocess.pipeline import (
    KNOWN_PASS_NAMES,
    MEASURE_PASSES,
    assemble_observations_to_score,
)

__all__ = [
    "KNOWN_PASS_NAMES",
    "MEASURE_PASSES",
    "MeasureContext",
    "MeasureOcrInput",
    "OpenSpanState",
    "PassTraceEntry",
    "TrackAssemblyConfig",
    "assemble_multitrack_observations_to_score",
    "assemble_observations_to_score",
    "format_beats_compact",
    "parse_observation_duration",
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
