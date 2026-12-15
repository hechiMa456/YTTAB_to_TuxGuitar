"""Build tg-to-video compatible sync_points.json v1 from a finalized ScoreIR and optional audio."""

from __future__ import annotations

import numpy as np

from video_to_tg.ir.schema import PPQ, ScoreIR
from video_to_tg.ir.sync_schema import SyncPoint, SyncPointsFile
from video_to_tg.rhythm.audio_beats import AudioBeatAnalysis


def build_sync_points_from_score(
    score: ScoreIR,
    audio_analysis: AudioBeatAnalysis | None = None,
    source_score_name: str = "output.tg",
    audio_source_name: str = "audio.wav",
    video_duration_sec: float = 0.0,
) -> SyncPointsFile:
    """Build strictly monotonic 960 PPQ sync_points.json v1 from ScoreIR & playhead bar times."""
    if not score.measure_headers or not score.tracks:
        return SyncPointsFile(
            version=1,
            sourceScore=source_score_name,
            audioSource=audio_source_name,
            leadInSec=0.0,
            totalDurationSec=max(0.5, video_duration_sec),
            points=[],
        )

    track = score.tracks[0]
    first_start = next(
        (h.source_start_sec for h in score.measure_headers if h.source_start_sec is not None),
        0.0,
    )
    lead_in_sec = max(0.0, float(first_start or 0.0))

    points: list[SyncPoint] = []
    abs_tick = 0
    ref_time_sec = 0.0
    prev_audio_sec = -1.0

    for bar_idx, header in enumerate(score.measure_headers):
        measure = track.measures[bar_idx] if bar_idx < len(track.measures) else None
        bar_ticks = header.time_signature.measure_ticks(PPQ)
        bpm = header.tempo.quarter_bpm()
        sec_per_tick = 60.0 / (bpm * PPQ)

        bar_start_audio = (
            header.source_start_sec
            if header.source_start_sec is not None
            else (lead_in_sec + ref_time_sec)
        )
        bar_dur_audio = (
            max(0.15, header.source_end_sec - header.source_start_sec)
            if (
                header.source_start_sec is not None
                and header.source_end_sec is not None
                and header.source_end_sec > header.source_start_sec + 0.10
            )
            else bar_ticks * sec_per_tick
        )
        bar_bpm = float(np.clip((bar_ticks / float(PPQ)) * 60.0 / bar_dur_audio, 30.0, 300.0))

        beats = measure.beats if measure is not None else []
        local_tick = 0
        for beat_idx, beat in enumerate(beats):
            b_tick = abs_tick + local_tick
            frac = local_tick / max(1.0, float(bar_ticks))
            b_ref = ref_time_sec + local_tick * sec_per_tick
            b_audio = bar_start_audio + frac * bar_dur_audio
            if audio_analysis is not None:
                b_audio = audio_analysis.snap_time_to_onset(b_audio, max_delta_sec=0.05)

            if prev_audio_sec >= 0.0 and b_audio <= prev_audio_sec:
                b_audio = prev_audio_sec + 0.005
            prev_audio_sec = b_audio

            points.append(
                SyncPoint(
                    barIndex=bar_idx,
                    displayBarNumber=bar_idx + 1,
                    beatIndex=beat_idx,
                    tick=int(b_tick),
                    refTimeSec=round(b_ref, 4),
                    audioTimeSec=round(b_audio, 4),
                    bpm=round(bar_bpm, 2),
                )
            )
            local_tick += beat.duration.to_ticks(PPQ)

        abs_tick += bar_ticks
        ref_time_sec += bar_ticks * sec_per_tick

    last_t = points[-1].audioTimeSec + 0.5 if points else 0.5
    audio_dur = audio_analysis.duration_sec if audio_analysis is not None else 0.0
    total_dur = max(video_duration_sec, audio_dur, last_t)

    return SyncPointsFile(
        version=1,
        sourceScore=source_score_name,
        audioSource=audio_source_name,
        leadInSec=round(lead_in_sec, 4),
        totalDurationSec=round(total_dur, 4),
        points=points,
    )
