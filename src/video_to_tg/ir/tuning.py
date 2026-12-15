"""Guitar tuning presets and parser (MIDI note numbers, high string 1 -> low string N)."""

from __future__ import annotations

import re

# TuxGuitar convention: string 1 = highest-pitched string (index 0), string 6 = lowest (index 5).
# MIDI note numbers: E4=64, B3=59, G3=55, D3=50, A2=45, E2=40.
TUNING_PRESETS: dict[str, list[int]] = {
    "standard": [64, 59, 55, 50, 45, 40],
    "standard_e": [64, 59, 55, 50, 45, 40],
    "e_standard": [64, 59, 55, 50, 45, 40],
    "drop_d": [64, 59, 55, 50, 45, 38],
    "half_step_down": [63, 58, 54, 49, 44, 39],
    "eb_standard": [63, 58, 54, 49, 44, 39],
    "d_sharp_standard": [63, 58, 54, 49, 44, 39],
    "drop_c_sharp": [63, 58, 54, 49, 44, 37],
    "drop_db": [63, 58, 54, 49, 44, 37],
    "d_standard": [62, 57, 53, 48, 43, 38],
    "whole_step_down": [62, 57, 53, 48, 43, 38],
    "drop_c": [62, 57, 53, 48, 43, 36],
    "dadgad": [62, 57, 55, 50, 45, 38],
    "open_g": [62, 59, 55, 50, 43, 38],
    "open_d": [62, 57, 54, 50, 45, 38],
    "7_standard": [64, 59, 55, 50, 45, 40, 35],
    "bass_4": [43, 38, 33, 28],
    "bass_5": [43, 38, 33, 28, 23],
}

_PITCH_CLASS: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
}

_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_NOTE_WITH_OCTAVE_RE = re.compile(r"^([A-Ga-g][#bB]?)(-?\d)$")
_NOTE_NO_OCTAVE_RE = re.compile(r"^([A-Ga-g][#bB]?)$")

# Default octaves when user supplies bare note names low-to-high like "D A D G B E"
_DEFAULT_LOW_TO_HIGH_OCTAVES = [2, 2, 3, 3, 3, 4]


def _normalize_key(spec: str) -> str:
    return (
        spec.strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
        .replace("#", "_sharp")
        .replace("♭", "b")
    )


def _note_to_midi(name: str, octave: int) -> int:
    key = name.upper()
    if key not in _PITCH_CLASS:
        raise ValueError(f"Unknown pitch name: {name!r}")
    return (octave + 1) * 12 + _PITCH_CLASS[key]


def parse_tuning(spec: str | None) -> list[int]:
    """Parse a tuning preset name or note list into TuxGuitar MIDI notes (string 1 high -> string N low).

    Supported formats:
    - Preset names: ``standard``, ``drop-d``, ``half-step-down``, ``eb-standard``, ``drop-c``, ``dadgad``...
    - Explicit high-to-low with octaves: ``E4,B3,G3,D3,A2,E2``
    - Explicit low-to-high with octaves: ``D2,A2,D3,G3,B3,E4`` (auto-detected by pitch direction)
    - Bare low-to-high note names: ``D A D G B E`` or ``Eb Ab Db Gb Bb Eb``
    - Raw MIDI integers: ``64,59,55,50,45,40``
    """
    if not spec or not spec.strip():
        return list(TUNING_PRESETS["standard"])

    norm = _normalize_key(spec)
    if norm in TUNING_PRESETS:
        return list(TUNING_PRESETS[norm])

    # Split on comma, whitespace, or hyphen between notes
    tokens = [t.strip() for t in re.split(r"[\s,]+", spec.strip()) if t.strip()]
    if len(tokens) < 4:
        raise ValueError(
            f"Unsupported tuning specification {spec!r}. "
            f"Use a preset ({', '.join(sorted(TUNING_PRESETS))}) or 4+ notes like 'E4,B3,G3,D3,A2,E2' or 'D A D G B E'."
        )

    # Raw MIDI integers?
    if all(t.isdigit() for t in tokens):
        vals = [int(t) for t in tokens]
        return list(reversed(vals)) if vals[0] < vals[-1] else vals

    # Notes with explicit octaves?
    if all(_NOTE_WITH_OCTAVE_RE.match(t) for t in tokens):
        vals = []
        for t in tokens:
            m = _NOTE_WITH_OCTAVE_RE.match(t)
            assert m is not None
            vals.append(_note_to_midi(m.group(1), int(m.group(2))))
        # TuxGuitar stores highest string (string 1) first
        return list(reversed(vals)) if vals[0] < vals[-1] else vals

    # Bare note names (assume standard guitar notation: low-to-high, e.g. "D A D G B E")
    if all(_NOTE_NO_OCTAVE_RE.match(t) for t in tokens):
        n = len(tokens)
        vals_low_to_high: list[int] = []
        base_octaves = (
            _DEFAULT_LOW_TO_HIGH_OCTAVES
            if n == 6
            else [2] * max(1, n - 4) + [2, 3, 3, 4][: min(4, n)]
        )
        prev_midi = -1
        for idx, tok in enumerate(tokens):
            octv = base_octaves[idx] if idx < len(base_octaves) else 4
            midi = _note_to_midi(tok, octv)
            while prev_midi >= 0 and midi <= prev_midi:
                midi += 12
            vals_low_to_high.append(midi)
            prev_midi = midi
        return list(reversed(vals_low_to_high))

    raise ValueError(f"Could not parse tuning specification: {spec!r}")


def format_tuning(strings_high_to_low: list[int]) -> str:
    """Format MIDI string values (high->low) as human-readable low-to-high string names."""
    parts = []
    for midi in reversed(strings_high_to_low):
        note = _NOTE_NAMES[midi % 12]
        octave = (midi // 12) - 1
        parts.append(f"{note}{octave}")
    return " ".join(parts)
