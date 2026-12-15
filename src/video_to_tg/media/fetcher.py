"""YouTube (yt-dlp) and local video fetcher with local cache & ffmpeg audio extraction."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True)
class MediaBundle:
    """Resolved local video & extracted audio paths plus optional source metadata."""

    video_path: Path
    audio_path: Path | None
    title: str
    source_url: str | None = None
    source_file: str | None = None


def is_url(source: str) -> bool:
    parsed = urlparse(source.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _default_cache_root() -> Path:
    return Path.home() / ".cache" / "video-to-tg"


def _download_youtube(url: str, cache_dir: Path) -> tuple[Path, str]:
    """Download video via yt-dlp into *cache_dir*, reusing cached file if already present."""
    import yt_dlp

    url_hash = hashlib.sha256(url.strip().encode("utf-8")).hexdigest()[:16]
    entry_dir = cache_dir / url_hash
    entry_dir.mkdir(parents=True, exist_ok=True)

    meta_file = entry_dir / "title.txt"
    for ext in (".mp4", ".mkv", ".webm"):
        existing = entry_dir / f"video{ext}"
        if existing.exists() and existing.stat().st_size > 0:
            title = meta_file.read_text(encoding="utf-8").strip() if meta_file.exists() else url_hash
            return existing, title

    ydl_opts = {
        "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
        "outtmpl": str(entry_dir / "video.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = str(info.get("title") or url_hash)
        prepared = Path(ydl.prepare_filename(info))
        if not prepared.exists():
            mp4_candidate = prepared.with_suffix(".mp4")
            if mp4_candidate.exists():
                prepared = mp4_candidate
            else:
                matches = sorted(entry_dir.glob("video.*"))
                if not matches:
                    raise FileNotFoundError(f"yt-dlp finished but no video file found in {entry_dir}")
                prepared = matches[0]

    meta_file.write_text(title, encoding="utf-8")
    return prepared, title


def extract_audio_wav(
    video_path: Path,
    audio_out: Path,
    start_sec: float | None = None,
    end_sec: float | None = None,
    sample_rate: int = 22050,
) -> Path | None:
    """Extract mono PCM WAV audio from *video_path* using ffmpeg. Returns None if video has no audio."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg executable not found in PATH.")

    audio_out.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    if start_sec is not None and start_sec > 0:
        cmd += ["-ss", f"{start_sec:.3f}"]
    cmd += ["-i", str(video_path)]
    if end_sec is not None:
        if start_sec is not None and start_sec > 0:
            dur = max(0.1, end_sec - start_sec)
            cmd += ["-t", f"{dur:.3f}"]
        else:
            cmd += ["-to", f"{end_sec:.3f}"]
    cmd += [
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(audio_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        # Video might have no audio stream (e.g. silent synthetic video)
        if audio_out.exists():
            audio_out.unlink()
        return None
    if not audio_out.exists() or audio_out.stat().st_size <= 44:
        return None
    return audio_out


def fetch_media(
    source: str,
    output_dir: Path,
    cache_dir: Path | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    extract_audio: bool = True,
) -> MediaBundle:
    """Resolve a YouTube URL or local video file and optionally extract its audio track."""
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_path = output_dir / "audio.wav"

    if is_url(source):
        cdir = cache_dir if cache_dir is not None else _default_cache_root()
        video_path, title = _download_youtube(source, cdir)
        extracted = (
            extract_audio_wav(video_path, audio_path, start_sec=start_sec, end_sec=end_sec)
            if extract_audio
            else None
        )
        return MediaBundle(
            video_path=video_path,
            audio_path=extracted,
            title=title,
            source_url=source,
            source_file=str(video_path),
        )

    local_path = Path(source).expanduser().resolve()
    if not local_path.exists():
        raise FileNotFoundError(f"Video file not found: {local_path}")

    extracted = (
        extract_audio_wav(local_path, audio_path, start_sec=start_sec, end_sec=end_sec)
        if extract_audio
        else None
    )
    return MediaBundle(
        video_path=local_path,
        audio_path=extracted,
        title=local_path.stem,
        source_url=None,
        source_file=str(local_path),
    )
