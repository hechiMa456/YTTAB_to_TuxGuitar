"""Low-confidence measure & timestamp review report generator (Markdown + JSON)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from video_to_tg.ir.schema import ScoreIR
from video_to_tg.ir.tuning import format_tuning


def _fmt_timestamp(sec: float | None) -> str:
    if sec is None:
        return "-"
    total = max(0.0, float(sec))
    mins = int(total // 60)
    rem = total - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


def generate_low_confidence_report(
    score: ScoreIR,
    debug_dir: Path,
    mode: str,
    theme: str,
    low_conf_threshold: float = 0.78,
) -> tuple[Path, Path]:
    """Write ``low_confidence_report.md`` and ``low_confidence_report.json`` under *debug_dir*."""
    debug_dir.mkdir(parents=True, exist_ok=True)

    track = score.tracks[0]
    total_bars = len(score.measure_headers)
    total_notes = sum(len(b.notes) for m in track.measures for b in m.beats)
    bar_confs = [h.confidence for h in score.measure_headers]
    mean_conf = sum(bar_confs) / len(bar_confs) if bar_confs else 0.0
    first_bpm = score.measure_headers[0].tempo.bpm if score.measure_headers else 120.0

    flagged: list[dict[str, Any]] = []
    for idx, header in enumerate(score.measure_headers):
        tm = track.measures[idx] if idx < len(track.measures) else None
        low_notes: list[dict[str, Any]] = []
        if tm is not None:
            for b_idx, beat in enumerate(tm.beats):
                for note in beat.notes:
                    if note.confidence < low_conf_threshold:
                        low_notes.append(
                            {
                                "beatIndex": b_idx,
                                "string": note.string,
                                "fret": note.fret,
                                "confidence": round(note.confidence, 3),
                            }
                        )

        warnings = list(dict.fromkeys(header.warnings + (tm.warnings if tm else [])))
        if header.confidence < low_conf_threshold or low_notes or warnings:
            flagged.append(
                {
                    "barNumber": header.number,
                    "timestampSec": header.source_start_sec,
                    "timestampFormatted": _fmt_timestamp(header.source_start_sec),
                    "confidence": round(header.confidence, 3),
                    "lowConfidenceNotes": low_notes,
                    "warnings": warnings,
                }
            )

    flagged.sort(key=lambda item: (item["confidence"], item["barNumber"]))

    report_data = {
        "title": score.metadata.title,
        "mode": mode,
        "theme": theme,
        "tuning": format_tuning(track.strings),
        "initialBpm": first_bpm,
        "totalBars": total_bars,
        "totalNotes": total_notes,
        "meanConfidence": round(mean_conf, 3),
        "lowConfidenceThreshold": low_conf_threshold,
        "flaggedBars": flagged,
    }

    json_path = debug_dir / "low_confidence_report.json"
    json_path.write_text(json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        f"# video-to-tg Review Report: {score.metadata.title or 'Untitled'}",
        "",
        "## Summary",
        f"- **Mode / Theme**: `{mode}` / `{theme}`",
        f"- **Tuning**: `{format_tuning(track.strings)}`",
        f"- **Initial BPM**: `{first_bpm:.1f}`",
        f"- **Bars / Notes**: `{total_bars}` bars, `{total_notes}` notes",
        f"- **Mean Confidence**: `{mean_conf:.3f}`",
        f"- **Bars Flagged for Review (`< {low_conf_threshold:.2f}` or warnings)**: `{len(flagged)}`",
        "",
        "## Bars to Review in TuxGuitar 2.0",
        "",
    ]

    if not flagged:
        md_lines.append("All measures passed the confidence threshold with no warnings.")
    else:
        md_lines.append("| Bar # | Video Time | Confidence | Low-Conf Notes | Warnings |")
        md_lines.append("| ---: | :---: | ---: | --- | --- |")
        for item in flagged:
            note_desc = ", ".join(
                f"B{n['beatIndex'] + 1} S{n['string']}:F{n['fret']} ({n['confidence']:.2f})"
                for n in item["lowConfidenceNotes"]
            ) or "-"
            warn_desc = "; ".join(item["warnings"]) or "-"
            md_lines.append(
                f"| {item['barNumber']} | {item['timestampFormatted']} | {item['confidence']:.2f} | {note_desc} | {warn_desc} |"
            )

    md_path = debug_dir / "low_confidence_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return md_path, json_path
