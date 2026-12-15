"""TuxGuitar 2.0 (.tg) format constants verified against helge17/tuxguitar source."""

from __future__ import annotations

from math import gcd

VERSION_FILE_NAME = "version.txt"
CONTENT_FILE_NAME = "content.xml"
VERSION_TEXT = "TuxGuitar_file_format 2.0"

TG_APP_MAJOR = 2
TG_APP_MINOR = 0
TG_APP_REVISION = 0

# Legacy tick resolution (ticks per quarter note)
QUARTER_TIME = 960

# TuxGuitar 2.0 exact integer precise duration system (see TGDuration.java)
SHORTEST_DURATION = 64
DIVISION_TYPES: tuple[tuple[int, int], ...] = (
    (1, 1),
    (3, 2),
    (5, 4),
    (6, 4),
    (7, 4),
    (9, 8),
    (10, 8),
    (11, 8),
    (12, 8),
    (13, 8),
)


def _lcm(a: int, b: int) -> int:
    return (a // gcd(a, b)) * b


def _compute_whole_precise_duration() -> int:
    val = SHORTEST_DURATION
    for enters, _times in DIVISION_TYPES:
        val = _lcm(val, enters)
    # Factor of 4 for dotted (3/2) and double-dotted (7/4) subdivisions
    return val * 4


# 11,531,520 precise units per whole note; 2,882,880 per quarter note
WHOLE_PRECISE_DURATION = _compute_whole_precise_duration()
QUARTER_PRECISE_DURATION = WHOLE_PRECISE_DURATION // 4
PRECISE_STARTING_POINT = QUARTER_PRECISE_DURATION  # 2,882,880

MAX_VOICES = 2
DEFAULT_VELOCITY = 95

# Harmonic type strings used in content.xml <harmonic type="..."/>
HARMONIC_TYPES = ("N.H", "A.H", "P.H", "S.H", "T.H")
