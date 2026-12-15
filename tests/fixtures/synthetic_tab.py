"""Synthetic digital guitar TAB video & audio renderer for deterministic E2E testing.

Generates realistic 1280x720 YouTube-style TAB overlay videos in both:
- Page-switching mode (moving playhead cursor, multi-page)
- Horizontal-scrolling mode (fixed playhead at left 25%, continuous scroll + synced audio WAV)
in both light and dark themes.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from video_to_tg.ir.schema import BeatIR, ScoreIR

Theme = Literal["light", "dark"]


@dataclass(frozen=True)
class SyntheticVideoResult:
    video_path: Path
    audio_path: Path | None
    expected_roi: tuple[int, int, int, int]
    beat_times_sec: list[float]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\segoeuib.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ):
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _theme_colors(theme: Theme) -> dict[str, tuple[int, int, int]]:
    if theme == "dark":
        return {
            "bg": (24, 26, 30),
            "line": (150, 155, 165),
            "ink": (242, 244, 248),
            "cursor": (255, 110, 60),
            "chord": (120, 210, 255),
        }
    return {
        "bg": (250, 250, 252),
        "line": (110, 110, 115),
        "ink": (18, 18, 22),
        "cursor": (40, 120, 255),
        "chord": (20, 60, 160),
    }


def render_measures_strip(
    score: ScoreIR,
    measure_indices: list[int],
    theme: Theme = "light",
    bar_width: int = 440,
    strip_height: int = 240,
    line_spacing: int = 22,
    include_tab_clef: bool = True,
) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    """Render a horizontal TAB strip for *measure_indices*.

    Returns ``(bgr_image, beat_x_records)`` where each record is ``(measure_idx, beat_idx, x_center)``.
    """
    colors = _theme_colors(theme)
    left_margin = 54 if include_tab_clef else 24
    right_margin = 24
    total_w = left_margin + len(measure_indices) * bar_width + right_margin

    img = Image.new("RGB", (total_w, strip_height), colors["bg"])
    draw = ImageDraw.Draw(img)

    track = score.tracks[0]
    num_strings = len(track.strings)
    top_string_y = 64
    string_ys = [top_string_y + i * line_spacing for i in range(num_strings)]

    # Draw 6 horizontal string lines
    x_staff_start = 12
    x_staff_end = total_w - 12
    for sy in string_ys:
        draw.line([(x_staff_start, sy), (x_staff_end, sy)], fill=colors["line"], width=2)

    # Optional TAB clef
    clef_font = _load_font(20)
    if include_tab_clef:
        for ch, cy in zip(["T", "A", "B"], [string_ys[0] + 10, string_ys[2] + 6, string_ys[4] + 2]):
            draw.text((22, cy), ch, fill=colors["ink"], font=clef_font)

    fret_font = _load_font(18)
    chord_font = _load_font(20)
    tech_font = _load_font(13)

    beat_positions: list[tuple[int, int, float]] = []

    # Draw opening barline
    draw.line([(left_margin, string_ys[0]), (left_margin, string_ys[-1])], fill=colors["ink"], width=2)

    for slot_idx, m_idx in enumerate(measure_indices):
        bx_left = left_margin + slot_idx * bar_width
        bx_right = bx_left + bar_width

        # Closing barline
        draw.line([(bx_right, string_ys[0]), (bx_right, string_ys[-1])], fill=colors["ink"], width=2)

        header = score.measure_headers[m_idx]
        measure = track.measures[m_idx]
        m_ticks = max(1, header.time_signature.measure_ticks())

        # Marker / section name above left of measure
        if header.marker is not None:
            draw.text((bx_left + 4, 6), f"[{header.marker.title}]", fill=colors["chord"], font=tech_font)

        # Compute beat X positions proportionally to tick offset
        cur_tick = 0
        inner_pad = 36
        usable_w = bar_width - 2 * inner_pad
        beat_xs: list[float] = []

        for b_idx, beat in enumerate(measure.beats):
            frac = cur_tick / float(m_ticks)
            cx = bx_left + inner_pad + frac * usable_w
            beat_xs.append(cx)
            beat_positions.append((m_idx, b_idx, cx))
            _draw_beat(draw, beat, cx, string_ys, line_spacing, colors, fret_font, chord_font, tech_font)
            cur_tick += beat.duration.to_ticks()

        # Draw beams connecting consecutive 8th / 16th beats
        _draw_stems_and_beams(draw, measure.beats, beat_xs, string_ys[-1], line_spacing, colors)

    rgb = np.array(img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), beat_positions


def _draw_beat(
    draw: ImageDraw.ImageDraw,
    beat: BeatIR,
    cx: float,
    string_ys: list[int],
    line_spacing: int,
    colors: dict[str, tuple[int, int, int]],
    fret_font,
    chord_font,
    tech_font,
) -> None:
    if beat.chord is not None:
        draw.text((int(cx) - 10, 24), beat.chord.name, fill=colors["chord"], font=chord_font)

    if beat.is_rest:
        return

    any_pm = any(n.effects.palm_mute for n in beat.notes)
    if any_pm:
        draw.text((int(cx) - 12, string_ys[0] - 24), "P.M.", fill=colors["ink"], font=tech_font)

    for note in beat.notes:
        s_idx = note.string - 1
        if not (0 <= s_idx < len(string_ys)):
            continue
        sy = string_ys[s_idx]
        label = "x" if note.effects.dead_note else str(note.fret)
        bbox = draw.textbbox((0, 0), label, font=fret_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = int(round(cx - tw / 2))
        ty = int(round(sy - th / 2 - bbox[1]))
        # Clean background knockout box behind the fret number (standard digital TAB rendering!)
        draw.rectangle(
            [tx - 3, sy - line_spacing // 2 + 2, tx + tw + 3, sy + line_spacing // 2 - 2],
            fill=colors["bg"],
        )
        draw.text((tx, ty), label, fill=colors["ink"], font=fret_font)

        # Inline technique markers immediately to the right of the fret digit
        right_x = tx + tw + 5
        if note.effects.hammer:
            draw.text((right_x, sy - 9), "h", fill=colors["ink"], font=tech_font)
        elif note.effects.slide:
            draw.text((right_x, sy - 9), "/", fill=colors["ink"], font=tech_font)
        elif note.effects.bend:
            draw.text((right_x, sy - 9), "b", fill=colors["ink"], font=tech_font)


def _draw_stems_and_beams(
    draw: ImageDraw.ImageDraw,
    beats: list[BeatIR],
    beat_xs: list[float],
    bottom_string_y: int,
    line_spacing: int,
    colors: dict[str, tuple[int, int, int]],
) -> None:
    stem_top = bottom_string_y + 10
    stem_bot = bottom_string_y + int(line_spacing * 1.65)
    for beat, cx in zip(beats, beat_xs):
        if beat.is_rest:
            continue
        if beat.duration.value >= 4:
            draw.line([(int(cx), stem_top), (int(cx), stem_bot)], fill=colors["ink"], width=2)

    # Connect adjacent beamed notes (8th = 1 beam, 16th = 2 beams, 32nd = 3 beams)
    for i in range(len(beats) - 1):
        b1, b2 = beats[i], beats[i + 1]
        if b1.is_rest or b2.is_rest:
            continue
        min_val = min(b1.duration.value, b2.duration.value)
        beams = 0
        if min_val >= 8:
            beams = 1
        if min_val >= 16:
            beams = 2
        if min_val >= 32:
            beams = 3
        for k in range(beams):
            by = stem_bot - k * 5
            draw.line([(int(beat_xs[i]), by), (int(beat_xs[i + 1]), by)], fill=colors["ink"], width=3)


def synthesize_click_audio(
    score: ScoreIR,
    wav_path: Path,
    lead_in_sec: float = 0.25,
    sample_rate: int = 22050,
) -> tuple[Path, list[float], float]:
    """Synthesize a crisp plucked-tone + click WAV synchronized with *score* beats."""
    beat_times: list[float] = []
    cur_t = lead_in_sec
    events: list[tuple[float, float, bool]] = []  # (time_sec, freq_hz, is_bar_start)

    track = score.tracks[0]
    for m_idx, header in enumerate(score.measure_headers):
        bpm = header.tempo.quarter_bpm()
        sec_per_tick = 60.0 / (bpm * score.ppq)
        measure = track.measures[m_idx]
        m_start_t = cur_t
        local_tick = 0
        for b_idx, beat in enumerate(measure.beats):
            t_beat = m_start_t + local_tick * sec_per_tick
            beat_times.append(t_beat)
            if not beat.is_rest and beat.notes:
                note = beat.notes[0]
                open_midi = track.strings[note.string - 1]
                midi_pitch = open_midi + note.fret
                freq = 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))
                events.append((t_beat, freq, b_idx == 0))
            local_tick += beat.duration.to_ticks(score.ppq)
        cur_t = m_start_t + header.time_signature.measure_ticks(score.ppq) * sec_per_tick

    total_dur = cur_t + 0.5
    n_samples = int(round(total_dur * sample_rate))
    buf = np.zeros(n_samples, dtype=np.float32)

    for t_sec, freq, is_downbeat in events:
        idx0 = int(round(t_sec * sample_rate))
        dur_s = int(round(0.22 * sample_rate))
        idx1 = min(n_samples, idx0 + dur_s)
        if idx1 <= idx0:
            continue
        t = np.arange(idx1 - idx0, dtype=np.float32) / sample_rate
        # Sharp percussive attack + decaying guitar harmonic tone
        env = np.exp(-t * 14.0)
        click = np.exp(-t * 180.0) * (0.45 if is_downbeat else 0.25)
        tone = 0.45 * np.sin(2.0 * np.pi * freq * t) + 0.18 * np.sin(4.0 * np.pi * freq * t)
        buf[idx0:idx1] += (tone * env + click * np.sin(2.0 * np.pi * 1200.0 * t))

    peak = float(np.max(np.abs(buf)))
    if peak > 0.95:
        buf *= 0.9 / peak

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_path), buf, sample_rate, subtype="PCM_16")
    return wav_path, beat_times, total_dur


def _mux_video_and_audio(video_silent: Path, audio_wav: Path, out_mp4: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        shutil.copy2(video_silent, out_mp4)
        return out_mp4
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_silent),
        "-i",
        str(audio_wav),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-c:a",
        "aac",
        "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        shutil.copy2(video_silent, out_mp4)
    return out_mp4


def render_page_video(
    score: ScoreIR,
    out_mp4: Path,
    theme: Theme = "light",
    bars_per_page: int = 2,
    fps: int = 12,
    with_audio: bool = True,
) -> SyntheticVideoResult:
    """Render a 1280x720 page-switching TAB video with moving playhead cursor."""
    frame_w, frame_h = 1280, 720
    strip_h = 240
    strip_y = frame_h - strip_h - 30
    bar_w = 540
    colors = _theme_colors(theme)

    audio_path: Path | None = None
    beat_times: list[float] = []
    if with_audio:
        wav_path = out_mp4.with_suffix(".wav")
        audio_path, beat_times, total_dur = synthesize_click_audio(score, wav_path, lead_in_sec=0.2)
    else:
        total_dur = len(score.measure_headers) * 2.0 + 0.5

    # Compute exact start/end times for each measure
    measure_windows: list[tuple[float, float]] = []
    cur_t = 0.2 if with_audio else 0.0
    for header in score.measure_headers:
        sec_per_tick = 60.0 / (header.tempo.quarter_bpm() * score.ppq)
        dur = header.time_signature.measure_ticks(score.ppq) * sec_per_tick
        measure_windows.append((cur_t, cur_t + dur))
        cur_t += dur

    # Pre-render pages
    n_bars = len(score.measure_headers)
    pages: list[tuple[list[int], np.ndarray, list[tuple[int, int, float]], float, float]] = []
    for p_start in range(0, n_bars, bars_per_page):
        idxs = list(range(p_start, min(n_bars, p_start + bars_per_page)))
        strip_bgr, bpos = render_measures_strip(
            score, idxs, theme=theme, bar_width=bar_w, strip_height=strip_h
        )
        t0 = 0.0 if p_start == 0 else measure_windows[idxs[0]][0]
        t1 = total_dur if idxs[-1] == n_bars - 1 else measure_windows[idxs[-1]][1]
        pages.append((idxs, strip_bgr, bpos, t0, t1))

    strip_w = pages[0][1].shape[1]
    strip_x = max(0, (frame_w - strip_w) // 2)

    silent_path = out_mp4.with_name(out_mp4.stem + "_silent.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(silent_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (frame_w, frame_h),
    )

    total_frames = max(1, int(round(total_dur * fps)))
    # Top half simulated video backdrop
    backdrop = np.full((frame_h, frame_w, 3), (35, 38, 46), dtype=np.uint8)
    cv2.putText(backdrop, "Synthetic Cover Video", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (190, 195, 210), 2)

    for f_idx in range(total_frames):
        t = f_idx / float(fps)
        # Find active page
        page = pages[-1]
        for p in pages:
            if p[3] <= t < p[4]:
                page = p
                break
        idxs, strip_bgr, bpos, t0, t1 = page

        frame = backdrop.copy()
        sh, sw = strip_bgr.shape[:2]
        frame[strip_y : strip_y + sh, strip_x : strip_x + sw] = strip_bgr

        # Draw moving playhead cursor across the active page
        if bpos:
            x_min = bpos[0][2]
            x_max = bpos[-1][2] + 60.0
            frac = np.clip((t - t0) / max(0.05, t1 - t0), 0.0, 1.0)
            cursor_x = int(round(strip_x + x_min + frac * (x_max - x_min)))
            bgr_cursor = (colors["cursor"][2], colors["cursor"][1], colors["cursor"][0])
            cv2.line(frame, (cursor_x, strip_y + 42), (cursor_x, strip_y + sh - 30), bgr_cursor, 4)

        writer.write(frame)

    writer.release()

    if with_audio and audio_path is not None:
        _mux_video_and_audio(silent_path, audio_path, out_mp4)
        silent_path.unlink(missing_ok=True)
    else:
        silent_path.replace(out_mp4)

    return SyntheticVideoResult(
        video_path=out_mp4,
        audio_path=audio_path,
        expected_roi=(strip_x, strip_y, strip_w, strip_h),
        beat_times_sec=beat_times,
    )


def render_scroll_video(
    score: ScoreIR,
    out_mp4: Path,
    theme: Theme = "dark",
    bar_width: int = 460,
    fps: int = 15,
    with_audio: bool = True,
) -> SyntheticVideoResult:
    """Render a 1280x720 horizontal-scrolling TAB video with fixed playhead at x = 25%."""
    frame_w, frame_h = 1280, 720
    strip_h = 240
    strip_y = frame_h - strip_h - 40
    colors = _theme_colors(theme)

    all_idxs = list(range(len(score.measure_headers)))
    full_strip, bpos = render_measures_strip(
        score,
        all_idxs,
        theme=theme,
        bar_width=bar_width,
        strip_height=strip_h,
        include_tab_clef=False,
    )
    sh, sw = full_strip.shape[:2]

    wav_path = out_mp4.with_suffix(".wav")
    audio_path: Path | None = None
    beat_times: list[float] = []
    if with_audio:
        audio_path, beat_times, total_dur = synthesize_click_audio(score, wav_path, lead_in_sec=0.3)
    else:
        total_dur = len(score.measure_headers) * 2.0 + 0.6

    # Map time -> strip X linearly across measures
    playhead_screen_x = frame_w // 4
    t_start = 0.3 if with_audio else 0.0
    total_music_dur = 0.0
    for header in score.measure_headers:
        sec_per_tick = 60.0 / (header.tempo.quarter_bpm() * score.ppq)
        total_music_dur += header.time_signature.measure_ticks(score.ppq) * sec_per_tick

    # Strip start/end X corresponding to bar 1 beat 0 -> end of last bar
    strip_x0 = 24.0
    strip_x1 = 24.0 + len(score.measure_headers) * bar_width

    # Pad strip left and right with background color & extended string lines so viewport never clips
    pad_l = frame_w
    pad_r = frame_w
    bg_bgr = (colors["bg"][2], colors["bg"][1], colors["bg"][0])
    line_bgr = (colors["line"][2], colors["line"][1], colors["line"][0])
    padded = np.full((sh, sw + pad_l + pad_r, 3), bg_bgr, dtype=np.uint8)
    for s in range(len(score.tracks[0].strings)):
        sy = 64 + s * 22
        cv2.line(padded, (0, sy), (padded.shape[1] - 1, sy), line_bgr, 2)
    padded[:, pad_l : pad_l + sw] = full_strip

    silent_path = out_mp4.with_name(out_mp4.stem + "_silent.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(silent_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (frame_w, frame_h),
    )

    backdrop = np.full((frame_h, frame_w, 3), (20, 22, 28), dtype=np.uint8)
    cv2.putText(backdrop, "Synthetic Scrolling TAB", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (190, 195, 210), 2)
    bgr_cursor = (colors["cursor"][2], colors["cursor"][1], colors["cursor"][0])

    total_frames = max(1, int(round(total_dur * fps)))
    for f_idx in range(total_frames):
        t = f_idx / float(fps)
        frac = np.clip((t - t_start) / max(0.1, total_music_dur), 0.0, 1.0)
        cur_strip_x = strip_x0 + frac * (strip_x1 - strip_x0)
        # Place cur_strip_x at playhead_screen_x
        crop_x0 = int(round(pad_l + cur_strip_x - playhead_screen_x))
        crop_x0 = max(0, min(padded.shape[1] - frame_w, crop_x0))
        view = padded[:, crop_x0 : crop_x0 + frame_w]

        frame = backdrop.copy()
        frame[strip_y : strip_y + sh, 0:frame_w] = view
        # Fixed playhead line at x = 25%
        cv2.line(frame, (playhead_screen_x, strip_y + 42), (playhead_screen_x, strip_y + sh - 30), bgr_cursor, 3)
        writer.write(frame)

    writer.release()

    if with_audio and audio_path is not None:
        _mux_video_and_audio(silent_path, audio_path, out_mp4)
        silent_path.unlink(missing_ok=True)
    else:
        silent_path.replace(out_mp4)

    return SyntheticVideoResult(
        video_path=out_mp4,
        audio_path=audio_path,
        expected_roi=(0, strip_y, frame_w, strip_h),
        beat_times_sec=beat_times,
    )
