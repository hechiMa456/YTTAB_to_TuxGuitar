"""Self-contained side-by-side HTML review report (cropped measure image vs recognized TAB/rhythm)."""

from __future__ import annotations

import html
from pathlib import Path

from video_to_tg.ir.schema import BeatIR, DurationIR, ScoreIR, TrackMeasureIR
from video_to_tg.ir.tuning import format_tuning

_DUR_SHORT = {1: "w", 2: "h", 4: "q", 8: "e", 16: "16", 32: "32", 64: "64"}


def _fmt_dur(d: DurationIR) -> str:
    s = _DUR_SHORT.get(d.value, str(d.value))
    if d.dotted:
        s += "."
    elif d.double_dotted:
        s += ".."
    if d.tuplet_enters != d.tuplet_times:
        s += f"[{d.tuplet_enters}:{d.tuplet_times}]"
    return s


def _fmt_time(sec: float | None) -> str:
    if sec is None:
        return "-"
    total = max(0.0, float(sec))
    mins = int(total // 60)
    rem = total - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


def _render_ascii_tab(measure: TrackMeasureIR, num_strings: int = 6) -> str:
    """Render a compact 6-string ASCII TAB + rhythm row for quick visual auditing."""
    if not measure.beats:
        return "(empty measure)"

    cols: list[tuple[str, dict[int, str], str]] = []
    for beat in measure.beats:
        dur_str = _fmt_dur(beat.duration)
        chord_str = beat.chord.name if beat.chord else ""
        cell_map: dict[int, str] = {}
        if beat.is_rest or not beat.notes:
            cell_map[max(1, num_strings // 2)] = "R"
        else:
            for n in beat.notes:
                lbl = "X" if n.effects.dead_note else str(n.fret)
                if n.effects.harmonic is not None:
                    lbl = f"<{lbl}>"
                if n.tied:
                    lbl = f"({lbl})"
                if n.effects.hammer:
                    lbl += "h"
                elif n.effects.slide:
                    lbl += "/"
                elif n.effects.bend:
                    lbl += "b"
                if n.effects.vibrato:
                    lbl += "~"
                cell_map[n.string] = lbl
        label_top = chord_str or (beat.text or "")
        cols.append((dur_str, cell_map, label_top))

    col_widths = [
        max(3, len(dur), len(ch), *(len(v) for v in cmap.values())) + 1
        for dur, cmap, ch in cols
    ]

    lines: list[str] = []
    if any(ch for _, _, ch in cols):
        chord_line = "   " + "".join(ch.ljust(w) for (_, _, ch), w in zip(cols, col_widths))
        lines.append(chord_line.rstrip())

    for s in range(1, num_strings + 1):
        row = f"S{s}|"
        for (_, cmap, _), w in zip(cols, col_widths):
            tok = cmap.get(s, "")
            row += tok.ljust(w, "-")
        row += "|"
        lines.append(row)

    rhythm_line = "   " + "".join(dur.ljust(w) for (dur, _, _), w in zip(cols, col_widths))
    lines.append(rhythm_line.rstrip())
    return "\n".join(lines)


def generate_review_html(
    score: ScoreIR,
    debug_dir: Path,
    measure_image_relpaths: list[str | None],
    mode: str,
    theme: str,
    using_gpu: bool,
    per_track_image_relpaths: list[list[str | None]] | None = None,
) -> Path:
    """Write ``debug/review.html`` showing each cropped measure PNG next to recognized TAB & rhythm."""
    debug_dir.mkdir(parents=True, exist_ok=True)
    tracks = score.tracks
    n_tracks = len(tracks)
    total_bars = len(score.measure_headers)
    total_notes = sum(len(b.notes) for tr in tracks for m in tr.measures for b in m.beats)

    if per_track_image_relpaths is None:
        per_track_image_relpaths = [measure_image_relpaths] + [[None] * total_bars for _ in range(max(0, n_tracks - 1))]

    rows_html: list[str] = []
    for idx, header in enumerate(score.measure_headers):
        ts_str = f"{header.time_signature.numerator}/{header.time_signature.denominator}"
        all_warns: list[str] = list(header.warnings)
        crops_blocks: list[str] = []
        tabs_blocks: list[str] = []

        for ti, tr in enumerate(tracks):
            measure = tr.measures[idx] if idx < len(tr.measures) else TrackMeasureIR()
            all_warns.extend(measure.warnings)
            rel_list = per_track_image_relpaths[ti] if ti < len(per_track_image_relpaths) else []
            rel_img = rel_list[idx] if idx < len(rel_list) else None
            prefix = f'<div class="tr-lbl">{html.escape(tr.name)}</div>' if n_tracks > 1 else ""
            if rel_img:
                crops_blocks.append(
                    f'{prefix}<img src="{html.escape(rel_img)}" alt="T{ti + 1} Bar {header.number}" loading="lazy">'
                )
            else:
                crops_blocks.append(f'{prefix}<div class="no-img">No crop image</div>')
            ascii_tab = html.escape(_render_ascii_tab(measure, num_strings=len(tr.strings)))
            tabs_blocks.append(f"{prefix}<pre>{ascii_tab}</pre>")

        warns = list(dict.fromkeys(all_warns))
        warn_html = (
            f'<div class="warn">{html.escape("; ".join(warns))}</div>'
            if warns
            else ""
        )
        rows_html.append(
            f"""
            <tr class="{'has-warn' if warns else ''}">
              <td class="meta">
                <div class="bar-num">Bar {header.number}</div>
                <div class="sub">{ts_str} · {_fmt_time(header.source_start_sec)}</div>
                {warn_html}
              </td>
              <td class="crop">{"".join(crops_blocks)}</td>
              <td class="tab">{"".join(tabs_blocks)}</td>
            </tr>
            """
        )

    title = html.escape(score.metadata.title or "Untitled")
    accel = "GPU" if using_gpu else "CPU"
    track = tracks[0]
    page_html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>video-to-tg Review: {title}</title>
<style>
  body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 20px; background: #14161a; color: #e6e8ee; }}
  h1 {{ font-size: 20px; margin-bottom: 6px; }}
  .summary {{ color: #a7b0c0; margin-bottom: 18px; font-size: 14px; }}
  table {{ width: 100%; border-collapse: collapse; background: #1c1f26; }}
  th, td {{ border: 1px solid #2e3440; padding: 10px; vertical-align: middle; }}
  th {{ background: #232833; text-align: left; font-size: 13px; color: #c4ccdc; }}
  tr.has-warn {{ background: #2a211f; }}
  td.meta {{ width: 130px; }}
  .bar-num {{ font-weight: 700; font-size: 15px; color: #7cc4ff; }}
  .sub {{ font-size: 12px; color: #9aa4b4; margin-top: 4px; }}
  .warn {{ font-size: 11px; color: #ff8e72; margin-top: 6px; }}
  .tr-lbl {{ font-size: 11px; font-weight: 600; color: #9ec5fe; margin: 6px 0 3px 0; }}
  td.crop img {{ max-width: 560px; max-height: 240px; background: #fff; border-radius: 4px; display: block; margin-bottom: 6px; }}
  td.tab pre {{ margin: 0 0 8px 0; font-family: "Consolas", "Cascadia Mono", monospace; font-size: 13px; line-height: 1.35; color: #d8f3dc; overflow-x: auto; }}
</style>
</head>
<body>
  <h1>video-to-tg Review Report: {title}</h1>
  <div class="summary">
    Engine: <b>GuitarOCR ({accel})</b> |
    Mode/Theme: <b>{html.escape(mode)} / {html.escape(theme)}</b> |
    Tracks: <b>{n_tracks}</b> |
    Tuning: <b>{html.escape(format_tuning(track.strings))}</b> |
    Bars: <b>{total_bars}</b> |
    Notes: <b>{total_notes}</b>
  </div>
  <table>
    <thead>
      <tr><th>Bar</th><th>Original Measure Crop</th><th>Recognized TAB &amp; Rhythm</th></tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
</body>
</html>
"""
    out_path = debug_dir / "review.html"
    out_path.write_text(page_html, encoding="utf-8")
    return out_path
