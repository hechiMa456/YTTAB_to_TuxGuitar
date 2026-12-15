"""Standalone TuxGuitar 2.0 (.tg) native reader/writer library."""

from video_to_tg.tg_io.chords import build_chord_ir, is_valid_chord_symbol
from video_to_tg.tg_io.constants import (
    CONTENT_FILE_NAME,
    PRECISE_STARTING_POINT,
    QUARTER_PRECISE_DURATION,
    VERSION_FILE_NAME,
    VERSION_TEXT,
    WHOLE_PRECISE_DURATION,
)
from video_to_tg.tg_io.reader import read_tg, read_tg_bytes
from video_to_tg.tg_io.validator import (
    fit_measure_beats,
    sanitize_score_for_tuxguitar,
    validate_score_for_tuxguitar,
)
from video_to_tg.tg_io.writer import (
    build_content_xml,
    duration_to_precise,
    measure_precise_length,
    write_tg,
    write_tg_bytes,
)

__all__ = [
    "CONTENT_FILE_NAME",
    "PRECISE_STARTING_POINT",
    "QUARTER_PRECISE_DURATION",
    "VERSION_FILE_NAME",
    "VERSION_TEXT",
    "WHOLE_PRECISE_DURATION",
    "build_chord_ir",
    "build_content_xml",
    "duration_to_precise",
    "fit_measure_beats",
    "is_valid_chord_symbol",
    "measure_precise_length",
    "read_tg",
    "read_tg_bytes",
    "sanitize_score_for_tuxguitar",
    "validate_score_for_tuxguitar",
    "write_tg",
    "write_tg_bytes",
]
