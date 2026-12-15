"""librosa-based audio beat tracking, onset detection, and tempo estimation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class AudioBeatAnalysis:
    """Extracted rhythmic landmarks from the video's audio track."""

    duration_sec: float = 0.0
    estimated_bpm: float = 120.0
    beat_times_sec: list[float] = field(default_factory=list)
    onset_times_sec: list[float] = field(default_factory=list)
    confidence: float = 0.0

    def snap_time_to_onset(self, target_sec: float, max_delta_sec: float = 0.075) -> float:
        """Snap *target_sec* to the nearest audio onset if within *max_delta_sec*."""
        if not self.onset_times_sec:
            return target_sec
        arr = np.asarray(self.onset_times_sec, dtype=np.float64)
        idx = int(np.argmin(np.abs(arr - target_sec)))
        if abs(float(arr[idx]) - target_sec) <= max_delta_sec:
            return float(arr[idx])
        return target_sec

    def local_bpm_in_window(self, start_sec: float, end_sec: float) -> float | None:
        """Estimate local BPM from beat intervals overlapping [start_sec, end_sec]."""
        if len(self.beat_times_sec) < 3:
            return self.estimated_bpm if self.confidence > 0.2 else None
        beats = [t for t in self.beat_times_sec if start_sec - 0.5 <= t <= end_sec + 0.5]
        if len(beats) < 2:
            return self.estimated_bpm if self.confidence > 0.2 else None
        ibis = np.diff(beats)
        ibis = ibis[(ibis >= 0.20) & (ibis <= 1.50)]
        if len(ibis) == 0:
            return self.estimated_bpm if self.confidence > 0.2 else None
        bpm = 60.0 / float(np.median(ibis))
        return float(np.clip(bpm, 40.0, 260.0))


def analyze_audio_beats(audio_path: Path | None, sr: int = 22050) -> AudioBeatAnalysis:
    """Run librosa onset & beat tracking on *audio_path* (CPU, zero CUDA)."""
    if audio_path is None or not audio_path.exists():
        return AudioBeatAnalysis()

    import librosa

    y, sr_loaded = librosa.load(str(audio_path), sr=sr, mono=True)
    duration = float(len(y) / sr_loaded) if sr_loaded > 0 else 0.0
    if len(y) < sr_loaded // 4 or float(np.max(np.abs(y))) < 1e-4:
        return AudioBeatAnalysis(duration_sec=duration, estimated_bpm=120.0, confidence=0.0)

    hop_length = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr_loaded, hop_length=hop_length)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr_loaded,
        hop_length=hop_length,
        backtrack=True,
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr_loaded, hop_length=hop_length).tolist()

    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr_loaded,
        hop_length=hop_length,
    )
    beat_times = librosa.frames_to_time(beat_frames, sr=sr_loaded, hop_length=hop_length).tolist()

    bpm_val = float(np.asarray(tempo).reshape(-1)[0]) if np.size(tempo) > 0 else 120.0
    if not np.isfinite(bpm_val) or bpm_val < 30.0 or bpm_val > 300.0:
        bpm_val = 120.0

    # Refine BPM using median inter-beat interval when beats are consistent
    conf = 0.0
    if len(beat_times) >= 4:
        ibis = np.diff(beat_times)
        med_ibi = float(np.median(ibis))
        cv = float(np.std(ibis) / max(1e-6, med_ibi))
        conf = float(np.clip(1.0 - cv * 2.5, 0.15, 0.98))
        if med_ibi > 0.15:
            bpm_val = float(np.clip(60.0 / med_ibi, 40.0, 260.0))
    elif len(onset_times) >= 2:
        conf = 0.3

    return AudioBeatAnalysis(
        duration_sec=duration,
        estimated_bpm=bpm_val,
        beat_times_sec=[float(t) for t in beat_times],
        onset_times_sec=[float(t) for t in onset_times],
        confidence=conf,
    )
