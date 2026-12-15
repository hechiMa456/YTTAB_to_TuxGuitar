"""Chord name normalization and standard guitar chord voicing lookup for TuxGuitar TGChord."""

from __future__ import annotations

import re

from video_to_tg.ir.schema import ChordIR

# Regex matching standard guitar chord symbols (e.g. C, Am7, F#m7b5, Gadd9, D/F#, Bsus4, E5)
CHORD_SYMBOL_RE = re.compile(
    r"^(?P<root>[A-G][#b]?)"
    r"(?P<quality>(?:maj|min|dim|aug|sus|add|m|M|°|\+|Δ)?\d*"
    r"(?:(?:add|sus|maj|min|dim|aug|[#b+-])\d+)*)"
    r"(?:/(?P<bass>[A-G][#b]?))?$"
)

# Common open/barre guitar voicings in TuxGuitar string order:
# index 0 = string 1 (high E), ..., index 5 = string 6 (low E); None = muted string.
STANDARD_CHORD_VOICINGS: dict[str, tuple[int, list[int | None]]] = {
    "C": (1, [0, 1, 0, 2, 3, None]),
    "Cm": (3, [3, 4, 5, 5, 3, None]),
    "C7": (1, [0, 1, 3, 2, 3, None]),
    "Cmaj7": (1, [0, 0, 0, 2, 3, None]),
    "Cm7": (3, [3, 4, 3, 5, 3, None]),
    "Cadd9": (1, [3, 3, 0, 2, 3, None]),
    "D": (1, [2, 3, 2, 0, None, None]),
    "Dm": (1, [1, 3, 2, 0, None, None]),
    "D7": (1, [2, 1, 2, 0, None, None]),
    "Dmaj7": (1, [2, 2, 2, 0, None, None]),
    "Dm7": (1, [1, 1, 2, 0, None, None]),
    "Dsus2": (1, [0, 3, 2, 0, None, None]),
    "Dsus4": (1, [3, 3, 2, 0, None, None]),
    "D/F#": (1, [2, 3, 2, 0, 0, 2]),
    "E": (1, [0, 0, 1, 2, 2, 0]),
    "Em": (1, [0, 0, 0, 2, 2, 0]),
    "E7": (1, [0, 0, 1, 0, 2, 0]),
    "Em7": (1, [0, 0, 0, 0, 2, 0]),
    "Emaj7": (1, [0, 0, 1, 1, 2, 0]),
    "F": (1, [1, 1, 2, 3, 3, 1]),
    "Fm": (1, [1, 1, 1, 3, 3, 1]),
    "Fmaj7": (1, [0, 1, 2, 3, None, None]),
    "F7": (1, [1, 1, 2, 1, 3, 1]),
    "F#": (2, [2, 2, 3, 4, 4, 2]),
    "F#m": (2, [2, 2, 2, 4, 4, 2]),
    "F#m7": (2, [2, 2, 2, 2, 4, 2]),
    "F#7": (2, [2, 2, 3, 2, 4, 2]),
    "G": (1, [3, 0, 0, 0, 2, 3]),
    "Gm": (3, [3, 3, 3, 5, 5, 3]),
    "G7": (1, [1, 0, 0, 0, 2, 3]),
    "Gmaj7": (1, [2, 0, 0, 0, 2, 3]),
    "G/B": (1, [3, 0, 0, 0, 2, None]),
    "A": (1, [0, 2, 2, 2, 0, None]),
    "Am": (1, [0, 1, 2, 2, 0, None]),
    "A7": (1, [0, 2, 0, 2, 0, None]),
    "Am7": (1, [0, 1, 0, 2, 0, None]),
    "Amaj7": (1, [0, 2, 1, 2, 0, None]),
    "Asus2": (1, [0, 0, 2, 2, 0, None]),
    "Asus4": (1, [0, 3, 2, 2, 0, None]),
    "Bb": (1, [1, 3, 3, 3, 1, None]),
    "Bbm": (1, [1, 2, 3, 3, 1, None]),
    "B": (2, [2, 4, 4, 4, 2, None]),
    "Bm": (2, [2, 3, 4, 4, 2, None]),
    "B7": (1, [2, 0, 2, 1, 2, None]),
    "Bm7": (2, [2, 3, 2, 4, 2, None]),
    "C#m": (4, [4, 5, 6, 6, 4, None]),
    "C#m7": (4, [4, 5, 4, 6, 4, None]),
    "G#m": (4, [4, 4, 4, 6, 6, 4]),
    "Eb": (3, [3, 4, 3, 5, 6, None]),
    "Ab": (4, [4, 4, 5, 6, 6, 4]),
}


def is_valid_chord_symbol(text: str) -> bool:
    """Return True if *text* looks like a valid guitar chord name."""
    cleaned = text.strip().replace("♯", "#").replace("♭", "b")
    if not cleaned or len(cleaned) > 14:
        return False
    return CHORD_SYMBOL_RE.match(cleaned) is not None


def build_chord_ir(name: str, num_strings: int = 6) -> ChordIR:
    """Build a ChordIR with known voicing when available, or empty diagram strings otherwise."""
    cleaned = name.strip().replace("♯", "#").replace("♭", "b")
    if num_strings == 6 and cleaned in STANDARD_CHORD_VOICINGS:
        first_fret, strings = STANDARD_CHORD_VOICINGS[cleaned]
        return ChordIR(name=cleaned, first_fret=first_fret, strings=list(strings))
    return ChordIR(name=cleaned, first_fret=1, strings=[None] * num_strings)
