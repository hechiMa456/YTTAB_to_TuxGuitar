"""Optional audio beat analysis and sync_points.json v1 builder (enabled via --with-sync)."""

from video_to_tg.rhythm.audio_beats import AudioBeatAnalysis, analyze_audio_beats
from video_to_tg.rhythm.sync_builder import build_sync_points_from_score

__all__ = [
    "AudioBeatAnalysis",
    "analyze_audio_beats",
    "build_sync_points_from_score",
]
