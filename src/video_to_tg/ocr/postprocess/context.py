"""Shared data models and per-measure context for OCR post-processing passes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from video_to_tg.ir.schema import (
    BeatIR,
    NoteIR,
    TimeSignatureIR,
    TrackMeasureIR,
)
from video_to_tg.ocr.bend_detector import DetectedVisualBend
from video_to_tg.ocr.both_features import BothModeVisualFeatures
from video_to_tg.ocr.symbol_helpers import (
    DetectedVisualTies,
    DetectedVisualTremolo,
    StringGlyphSummary,
)


@dataclass
class MeasureOcrInput:
    """One cropped measure image's OCR output plus optional source video timing & visual cues."""

    observation: dict[str, Any]
    source_start_sec: float | None = None
    source_end_sec: float | None = None
    crop_image_name: str | None = None
    visual_bend: DetectedVisualBend | None = None
    visual_bends: list[DetectedVisualBend] = field(default_factory=list)
    visual_tremolos: list[DetectedVisualTremolo] = field(default_factory=list)
    visual_glyphs: StringGlyphSummary | None = None
    visual_ties: DetectedVisualTies | None = None
    visual_stroke_arrows: tuple[float, ...] | None = None
    printed_bar_number: int | None = None
    mode: Literal["tab", "both"] = "tab"
    is_empty_tab: bool = False
    forced_time_signature: TimeSignatureIR | None = None
    visual_beat_dots: tuple[bool, ...] | None = None
    visual_both_features: BothModeVisualFeatures | None = None


@dataclass(frozen=True)
class TrackAssemblyConfig:
    """Per-track configuration when assembling a multi-track ScoreIR."""

    name: str = "Guitar"
    tuning_midi: list[int] = field(default_factory=lambda: [64, 59, 55, 50, 45, 40])
    capo: int = 0
    max_fret: int = 24
    color: tuple[int, int, int] = (255, 0, 0)
    channel_program: int = 29
    channel_name: str = "Overdriven Guitar"


@dataclass
class OpenSpanState:
    """Cross-measure state carried from measure ``i`` to measure ``i + 1``."""

    pm_active: bool = False
    let_ring_active: bool = False
    outgoing_ties_by_string: dict[int, int] = field(default_factory=dict)  # string -> fret
    last_beat_notes_by_string: dict[int, tuple[int, bool]] = field(
        default_factory=dict
    )  # string -> (fret, was_dead_note)
    right_tie_strings: frozenset[int] = field(default_factory=frozenset)


@dataclass(frozen=True)
class PassTraceEntry:
    """Record of one post-processing pass modifying a measure's beats."""

    bar_number: int
    track_index: int
    pass_name: str
    before: str
    after: str


def format_beats_compact(beats: list[BeatIR]) -> str:
    """Compact deterministic summary of a measure's beats for pass-trace diffs."""
    parts: list[str] = []
    for b in beats:
        d = str(b.duration.value)
        if b.duration.double_dotted:
            d += ".."
        elif b.duration.dotted:
            d += "."
        if b.duration.tuplet_enters != 1 or b.duration.tuplet_times != 1:
            d += f"[{b.duration.tuplet_enters}:{b.duration.tuplet_times}]"
        if b.is_rest or not b.notes:
            parts.append(f"R/{d}")
            continue
        ns = []
        for n in b.notes:
            effs: list[str] = []
            if n.tied:
                effs.append("T")
            if n.effects.dead_note:
                effs.append("X")
            if n.effects.ghost_note:
                effs.append("G")
            if n.effects.palm_mute:
                effs.append("PM")
            if n.effects.let_ring:
                effs.append("LR")
            if n.effects.bend:
                effs.append(f"B{max(p.value for p in n.effects.bend)}")
            if n.effects.hammer:
                effs.append("H")
            if n.effects.slide:
                effs.append("S")
            if n.effects.staccato:
                effs.append(".")
            if n.effects.fade_in:
                effs.append("FI")
            if n.effects.tremolo_picking:
                effs.append(f"TR{n.effects.tremolo_picking}")
            if n.effects.harmonic:
                effs.append(f"{n.effects.harmonic.type}:{n.effects.harmonic.data}")
            ef_s = "".join(f"({e})" for e in effs)
            ns.append(f"S{n.string}:{n.fret}{ef_s}")
        st = f"^{b.stroke.direction[0]}" if b.stroke else ""
        parts.append(f"[{','.join(ns)}]/{d}{st}")
    return " ".join(parts) if parts else "<empty>"


@dataclass
class MeasureContext:
    """Mutable working context passed through every post-processing pass for one measure."""

    bar_idx: int
    item: MeasureOcrInput
    obs: dict[str, Any]
    cur_ts: TimeSignatureIR
    cur_key: int
    meas_precise_len: int
    meas_ticks_for_x: int
    num_strings: int
    max_fret: int
    include_chords: bool
    open_state: OpenSpanState
    next_open: OpenSpanState
    track_measures: list[TrackMeasureIR]
    warnings: list[str]
    primary_voice_id: int = 0
    raw_events: list[dict[str, Any]] = field(default_factory=list)
    beats: list[BeatIR] = field(default_factory=list)
    note_lookup: dict[tuple[int, int], NoteIR] = field(default_factory=dict)
    null_fret_notes: set[tuple[int, int]] = field(default_factory=set)
    explicit_dead_evs: set[int] = field(default_factory=set)
    dropped_invalid_string_beat_ids: set[int] = field(default_factory=set)
    incoming_tie_notes_b0: set[int] = field(default_factory=set)
    local_tie_sources: dict[int, int] = field(default_factory=dict)
    printed_int_evs: set[int] = field(default_factory=set)
    null_rest_beat_ids: set[int] = field(default_factory=set)
    all_visual_bends: list[DetectedVisualBend] = field(default_factory=list)
    tie_stem_x_for_bi: dict[int, float] = field(default_factory=dict)

    def beat_x_est(self, ev_i: int) -> float:
        if ev_i in self.tie_stem_x_for_bi:
            return self.tie_stem_x_for_bi[ev_i]
        if 0 <= ev_i < len(self.beats) and self.beats[ev_i].start_tick_in_measure is not None:
            return float(self.beats[ev_i].start_tick_in_measure) / float(self.meas_ticks_for_x)
        return (ev_i + 0.5) / max(1, len(self.beats))

    def is_unresolved_null_note(self, ev_idx: int, n_obj: NoteIR) -> bool:
        if n_obj.tied or n_obj.effects.dead_note:
            return False
        return any(
            self.note_lookup.get((lk_e, lk_n)) is n_obj
            for lk_e, lk_n in self.null_fret_notes
            if lk_e == ev_idx
        )
