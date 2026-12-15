"""Pydantic v2 schema for ScoreIR (score_ir.json)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

DurationValue = Literal[1, 2, 4, 8, 16, 32, 64]
ClefName = Literal["treble", "bass", "tenor", "alto"]
TripletFeelName = Literal["none", "eighth", "sixteenth"]
StrokeDirection = Literal["none", "up", "down"]
HarmonicTypeName = Literal["N.H", "A.H", "P.H", "S.H", "T.H"]
GraceTransitionName = Literal["none", "slide", "bend", "hammer"]

PPQ = 960


class BendPointIR(BaseModel):
    """Bend / tremolo-bar control point in TuxGuitar units.

    - position: 0..12 (12ths of the note duration)
    - value: 0..12 for bend (quarter-tones: 2=half-step, 4=full-step); -12..12 for tremolo bar
    """

    position: int = Field(ge=0, le=12)
    value: int = Field(ge=-12, le=12)


class HarmonicIR(BaseModel):
    type: HarmonicTypeName = "N.H"
    data: int = 0


class GraceNoteIR(BaseModel):
    fret: int = Field(ge=0, le=29)
    duration: Literal[16, 32, 64] = 32
    dynamic: int = Field(default=95, ge=15, le=127)
    transition: GraceTransitionName = "none"
    on_beat: bool = False
    dead: bool = False


class TrillIR(BaseModel):
    fret: int = Field(ge=0, le=29)
    duration: Literal[16, 32, 64] = 16


class NoteEffectIR(BaseModel):
    vibrato: bool = False
    dead_note: bool = False
    slide: bool = False
    hammer: bool = False
    ghost_note: bool = False
    accentuated: bool = False
    heavy_accentuated: bool = False
    palm_mute: bool = False
    staccato: bool = False
    tapping: bool = False
    slapping: bool = False
    popping: bool = False
    fade_in: bool = False
    let_ring: bool = False
    alt_enharmonic: bool = False
    bend: list[BendPointIR] | None = None
    tremolo_bar: list[BendPointIR] | None = None
    harmonic: HarmonicIR | None = None
    grace: GraceNoteIR | None = None
    trill: TrillIR | None = None
    tremolo_picking: Literal[8, 16, 32] | None = None

    def has_any(self) -> bool:
        return any(
            [
                self.vibrato,
                self.dead_note,
                self.slide,
                self.hammer,
                self.ghost_note,
                self.accentuated,
                self.heavy_accentuated,
                self.palm_mute,
                self.staccato,
                self.tapping,
                self.slapping,
                self.popping,
                self.fade_in,
                self.let_ring,
                self.alt_enharmonic,
                bool(self.bend),
                bool(self.tremolo_bar),
                self.harmonic is not None,
                self.grace is not None,
                self.trill is not None,
                self.tremolo_picking is not None,
            ]
        )


class NoteIR(BaseModel):
    """Single guitar note on a string (1 = highest string, 6 = lowest string)."""

    string: int = Field(ge=1, le=12)
    fret: int = Field(ge=0, le=29)
    velocity: int = Field(default=95, ge=1, le=127)
    tied: bool = False
    effects: NoteEffectIR = Field(default_factory=NoteEffectIR)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source_bbox: tuple[int, int, int, int] | None = None


class DurationIR(BaseModel):
    value: DurationValue = 4
    dotted: bool = False
    double_dotted: bool = False
    tuplet_enters: int = Field(default=1, ge=1, le=13)
    tuplet_times: int = Field(default=1, ge=1, le=13)

    @field_validator("double_dotted")
    @classmethod
    def _no_both_dots(cls, v: bool, info) -> bool:
        if v and info.data.get("dotted"):
            raise ValueError("Duration cannot be both dotted and double_dotted")
        return v

    def to_ticks(self, ppq: int = PPQ) -> int:
        """Approximate duration in standard MIDI ticks (960 PPQ)."""
        base = (ppq * 4) / self.value
        if self.dotted:
            base *= 1.5
        elif self.double_dotted:
            base *= 1.75
        if self.tuplet_enters != self.tuplet_times:
            base = base * self.tuplet_times / self.tuplet_enters
        return max(1, round(base))


class ChordIR(BaseModel):
    """TuxGuitar native chord diagram/name attached to a beat."""

    name: str
    first_fret: int = Field(default=1, ge=0, le=24)
    # High string (1) to low string (N). None or -1 indicates muted/unplayed string.
    strings: list[int | None] = Field(default_factory=list)


class StrokeIR(BaseModel):
    direction: StrokeDirection = "none"
    value: int = Field(default=0, ge=0, le=64)


class BeatIR(BaseModel):
    """A rhythmic event (chord/note/rest) within a measure."""

    duration: DurationIR = Field(default_factory=DurationIR)
    notes: list[NoteIR] = Field(default_factory=list)
    is_rest: bool = False
    chord: ChordIR | None = None
    text: str | None = None
    stroke: StrokeIR | None = None
    pick_stroke: StrokeDirection = "none"
    voice_direction: StrokeDirection = "none"
    # Optional timing / provenance metadata from video-to-tg extraction
    start_tick_in_measure: int | None = None
    audio_time_sec: float | None = None
    source_x: float | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class MarkerIR(BaseModel):
    title: str
    color: tuple[int, int, int] = (255, 0, 0)


class TimeSignatureIR(BaseModel):
    numerator: int = Field(default=4, ge=1, le=32)
    denominator: Literal[1, 2, 4, 8, 16, 32] = 4

    def measure_ticks(self, ppq: int = PPQ) -> int:
        return int(self.numerator * (ppq * 4) // self.denominator)


class TempoIR(BaseModel):
    bpm: float = Field(default=120.0, ge=20.0, le=400.0)
    base: Literal[1, 2, 4, 8, 16] = 4
    dotted: bool = False

    def quarter_bpm(self) -> float:
        factor = (4.0 / self.base) * (1.5 if self.dotted else 1.0)
        return self.bpm * factor


class MeasureHeaderIR(BaseModel):
    number: int = Field(ge=1)
    time_signature: TimeSignatureIR = Field(default_factory=TimeSignatureIR)
    tempo: TempoIR = Field(default_factory=TempoIR)
    repeat_open: bool = False
    repeat_close: int = Field(default=0, ge=0, le=99)
    repeat_alternatives: list[int] = Field(default_factory=list)
    marker: MarkerIR | None = None
    triplet_feel: TripletFeelName = "none"
    line_break: bool = False
    source_start_sec: float | None = None
    source_end_sec: float | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)


class TrackMeasureIR(BaseModel):
    clef: ClefName = "treble"
    key_signature: int = Field(default=0, ge=0, le=14)
    beats: list[BeatIR] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source_timestamp_sec: float | None = None
    warnings: list[str] = Field(default_factory=list)


class ChannelIR(BaseModel):
    id: int = Field(default=1, ge=1)
    bank: int = Field(default=0, ge=0, le=128)
    program: int = Field(default=27, ge=0, le=127)
    volume: int = Field(default=127, ge=0, le=127)
    balance: int = Field(default=64, ge=0, le=127)
    chorus: int = Field(default=0, ge=0, le=127)
    reverb: int = Field(default=0, ge=0, le=127)
    phaser: int = Field(default=0, ge=0, le=127)
    tremolo: int = Field(default=0, ge=0, le=127)
    name: str = "Electric Guitar"
    parameters: dict[str, str] = Field(default_factory=dict)


class TrackIR(BaseModel):
    name: str = "Guitar"
    channel_id: int = Field(default=1, ge=1)
    strings: list[int] = Field(default_factory=lambda: [64, 59, 55, 50, 45, 40])
    capo: int = Field(default=0, ge=0, le=24)
    max_fret: int = Field(default=24, ge=12, le=29)
    color: tuple[int, int, int] = (255, 0, 0)
    solo: bool = False
    mute: bool = False
    is_percussion: bool = False
    lyrics_from: int = Field(default=1, ge=1)
    lyrics: str = ""
    measures: list[TrackMeasureIR] = Field(default_factory=list)


class SongMetadata(BaseModel):
    title: str = ""
    artist: str = ""
    album: str = ""
    author: str = ""
    date: str = ""
    copyright: str = ""
    writer: str = ""
    transcriber: str = "video-to-tg"
    comments: str = ""
    source_url: str | None = None
    source_file: str | None = None


class ScoreIR(BaseModel):
    """Canonical score intermediate representation saved as score_ir.json."""

    version: int = 1
    ppq: int = PPQ
    metadata: SongMetadata = Field(default_factory=SongMetadata)
    channels: list[ChannelIR] = Field(default_factory=lambda: [ChannelIR()])
    measure_headers: list[MeasureHeaderIR] = Field(default_factory=list)
    tracks: list[TrackIR] = Field(default_factory=list)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> ScoreIR:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
