"""Fast replay & full-measure diff tool for regression-free OCR algorithm development.

Replays ``<out_dir>/debug/raw_observations.json`` + ``<out_dir>/debug/measures/bar_XXXX.png``
through the current OpenCV helpers, bend detector, and observation adapter (~2 seconds per song),
validates TuxGuitar 2.0 round-trip integrity (0 errors), and prints EVERY measure whose output
changed compared to the saved ``<out_dir>/score_ir.json``.

Usage:
    uv run python scripts/replay_diff.py out_song1 out_song2 out_song3
    uv run python scripts/replay_diff.py out_song3 --bars 147 215 216 --trace
    uv run python scripts/replay_diff.py out_song3 --disable-pass both_visual_x_rescue
    uv run python scripts/replay_diff.py --list-passes
    uv run python scripts/replay_diff.py out_song2 --update
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2

from video_to_tg.debug.review_html import generate_review_html
from video_to_tg.ir.schema import SongMetadata
from video_to_tg.ir.tuning import parse_tuning
from video_to_tg.ocr.bend_detector import detect_visual_bends_in_crop
from video_to_tg.ocr.multi_rest import (
    BothModeVisualFeatures,
    detect_both_mode_visual_features,
    detect_is_empty_tab_in_both_crop_auto,
)
from video_to_tg.ocr.observation_adapter import (
    KNOWN_PASS_NAMES,
    MEASURE_PASSES,
    MeasureOcrInput,
    PassTraceEntry,
    TrackAssemblyConfig,
    assemble_multitrack_observations_to_score,
    assemble_observations_to_score,
)
from video_to_tg.ocr.symbol_helpers import (
    detect_visual_stroke_arrows_in_crop,
    detect_visual_ties_in_crop,
    detect_visual_tremolos_in_crop,
    detect_x_and_zero_strings_in_crop,
)
from video_to_tg.tg_io import read_tg, validate_score_for_tuxguitar, write_tg


def _fmt_measure(m_dict: dict) -> str:
    parts: list[str] = []
    for b in m_dict.get("beats", []):
        d = b["duration"]
        dot = ".." if d.get("double_dotted") else ("." if d.get("dotted") else "")
        tup = (
            f"[{d['tuplet_enters']}:{d['tuplet_times']}]"
            if d.get("tuplet_enters", 1) != 1 or d.get("tuplet_times", 1) != 1
            else ""
        )
        ds = f"{d['value']}{dot}{tup}"
        if b.get("is_rest"):
            parts.append(f"R/{ds}")
        else:
            ns: list[str] = []
            for n in b.get("notes", []):
                ef = n.get("effects", {})
                tag = ""
                if n.get("tied"):
                    tag += "(T)"
                if ef.get("dead_note"):
                    tag += "(X)"
                if ef.get("staccato"):
                    tag += "(ST)"
                if ef.get("bend"):
                    tag += f"(B{[p['value'] for p in ef['bend']]})"
                if ef.get("hammer"):
                    tag += "(H)"
                if ef.get("slide"):
                    tag += "(S)"
                if ef.get("tremolo_picking"):
                    tag += f"(TR{ef['tremolo_picking']})"
                if ef.get("harmonic"):
                    ht = ef["harmonic"].get("type", "N.H")
                    hd = ef["harmonic"].get("data", 0)
                    tag += "(NH)" if ht == "N.H" and hd == 0 else f"({ht}:{hd})"
                if ef.get("let_ring"):
                    tag += "(LR)"
                if ef.get("palm_mute"):
                    tag += "(PM)"
                if ef.get("fade_in"):
                    tag += "(FI)"
                ns.append(f"S{n['string']}:{n['fret']}{tag}")
            st_tag = ""
            if b.get("stroke") and b["stroke"].get("direction") in ("down", "up"):
                st_tag = "(SD)" if b["stroke"]["direction"] == "down" else "(SU)"
            parts.append("[" + ",".join(ns) + f"]/{ds}{st_tag}")
    return " ".join(parts)


def _print_traces(
    traces: list[PassTraceEntry],
    target_bars: set[int] | None,
    multitrack: bool,
) -> None:
    filtered = [t for t in traces if target_bars is None or t.bar_number in target_bars]
    if not filtered:
        print("  Trace: (no pass mutations recorded for selected bars)")
        return
    print("  Pass trace:")
    by_bar_track: dict[tuple[int, int], list[PassTraceEntry]] = {}
    for entry in filtered:
        by_bar_track.setdefault((entry.bar_number, entry.track_index), []).append(entry)
    for (bar_num, t_idx), entries in sorted(by_bar_track.items()):
        hdr = f"Bar {bar_num:3d} T{t_idx + 1}" if multitrack else f"Bar {bar_num:3d}"
        print(f"    {hdr}:")
        for e in entries:
            if e.before == "<raw>":
                print(f"      [{e.pass_name}] {e.after}")
            else:
                print(f"      [{e.pass_name}]")
                print(f"        before: {e.before}")
                print(f"        after : {e.after}")


def _replay_multitrack(
    out_dir: Path,
    raw: dict,
    old_ir: dict | None,
    meta: SongMetadata,
    bars: list[int] | None,
    update: bool,
    trace: bool = False,
    disabled_passes: set[str] | None = None,
) -> tuple[int, int]:
    """Replay a multitrack_v1 raw_observations.json directory and diff all tracks & time signatures."""
    tracks_raw = raw.get("tracks", [])
    bpm = float(raw.get("bpm", 120.0))
    include_chords = bool(raw.get("include_chords", False))
    max_fret = int(raw.get("max_fret", 24))

    tracks_items: list[list[MeasureOcrInput]] = []
    per_track_relpaths: list[list[str | None]] = []
    track_configs: list[TrackAssemblyConfig] = []
    colors = [(255, 0, 0), (0, 128, 255), (0, 180, 80), (200, 100, 255)]

    feats_cache: dict[str, BothModeVisualFeatures | None] = {}
    empty_cache: dict[str, bool] = {}
    for ti, tr in enumerate(tracks_raw):
        t_mode = tr.get("mode", "both")
        t_items: list[MeasureOcrInput] = []
        t_rels: list[str | None] = []
        for entry in tr.get("measures", []):
            rel = entry.get("crop_relpath")
            t_rels.append(rel)
            is_emp = bool(entry.get("is_empty_tab", False))
            if t_mode == "both" and is_emp and int(entry.get("multi_rest_count", 1)) == 1 and rel:
                if rel not in empty_cache:
                    img_bgr_e = cv2.imread(str(out_dir / "debug" / rel))
                    empty_cache[rel] = (
                        detect_is_empty_tab_in_both_crop_auto(cv2.cvtColor(img_bgr_e, cv2.COLOR_BGR2RGB))
                        if img_bgr_e is not None
                        else True
                    )
                is_emp = empty_cache[rel]
            vis_feats: BothModeVisualFeatures | None = None
            if t_mode == "both" and not is_emp and rel:
                if rel not in feats_cache:
                    img_bgr = cv2.imread(str(out_dir / "debug" / rel))
                    feats_cache[rel] = (
                        detect_both_mode_visual_features(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
                        if img_bgr is not None
                        else None
                    )
                vis_feats = feats_cache[rel]
            obs = entry.get("observation") or {
                "state": {},
                "voices": [{"voice": 0, "events": [{"start": 0, "duration": "w", "status": "rest", "notes": []}]}],
                "relations": [],
            }
            t_items.append(
                MeasureOcrInput(
                    observation=obs,
                    source_start_sec=entry.get("start_sec"),
                    source_end_sec=entry.get("end_sec"),
                    crop_image_name=rel,
                    mode=t_mode,
                    is_empty_tab=is_emp,
                    visual_both_features=vis_feats,
                )
            )
        tracks_items.append(t_items)
        per_track_relpaths.append(t_rels)
        track_configs.append(
            TrackAssemblyConfig(
                name=str(tr.get("name") or f"Guitar {ti + 1}"),
                tuning_midi=list(tr.get("tuning_midi") or parse_tuning("standard")),
                capo=int(tr.get("capo", 0)),
                max_fret=max_fret,
                color=colors[ti % len(colors)],
                channel_program=29,
                channel_name=f"Electric Guitar {ti + 1}",
            )
        )

    trace_sink: list[PassTraceEntry] | None = [] if trace else None
    score = assemble_multitrack_observations_to_score(
        tracks_items=tracks_items,
        metadata=meta,
        track_configs=track_configs,
        bpm=bpm,
        include_chords=include_chords,
        disabled_passes=disabled_passes,
        trace_sink=trace_sink,
    )

    ir_errs = validate_score_for_tuxguitar(score)
    with tempfile.TemporaryDirectory() as td:
        tmp_tg = Path(td) / "roundtrip.tg"
        write_tg(score, tmp_tg, include_let_ring=False)
        tg_errs = validate_score_for_tuxguitar(read_tg(tmp_tg))

    total = len(score.measure_headers)
    print(
        f"=== {out_dir} ({total} measures, {len(score.tracks)} tracks) "
        f"| IR errors: {len(ir_errs)} | TG errors: {len(tg_errs)} ==="
    )
    if ir_errs or tg_errs:
        for err in ir_errs + tg_errs:
            print(f"  ERROR: {err}")
        raise SystemExit(1)

    new_ir = json.loads(score.model_dump_json())

    def _fmt_bar_all_tracks(ir_dict: dict, bar_i: int) -> str:
        hdr = ir_dict["measure_headers"][bar_i]
        ts = hdr["time_signature"]
        ts_s = f"{ts['numerator']}/{ts['denominator']}"
        parts = [f"[{ts_s}]"]
        for ti, tr in enumerate(ir_dict["tracks"]):
            parts.append(f"T{ti + 1}:{_fmt_measure(tr['measures'][bar_i])}")
        return " | ".join(parts)

    if bars:
        print("  Requested bars:")
        for bnum in bars:
            if 1 <= bnum <= total:
                print(f"    Bar {bnum:3d}: {_fmt_bar_all_tracks(new_ir, bnum - 1)}")

    changed = 0
    changed_bars: set[int] = set()
    if old_ir is not None and len(old_ir.get("tracks", [])) == len(new_ir["tracks"]):
        n_cmp = min(len(old_ir["measure_headers"]), len(new_ir["measure_headers"]))
        for i in range(n_cmp):
            s_old = _fmt_bar_all_tracks(old_ir, i)
            s_new = _fmt_bar_all_tracks(new_ir, i)
            if s_old != s_new:
                changed += 1
                changed_bars.add(i + 1)
                print(f"  DIFF Bar {i + 1:3d}:")
                print(f"    OLD: {s_old}")
                print(f"    NEW: {s_new}")
        print(f"  Changed bars vs saved score_ir.json: {changed}/{total}")

    if trace_sink is not None:
        target_bars = set(bars) if bars else (changed_bars if changed_bars else None)
        _print_traces(trace_sink, target_bars, multitrack=True)

    if update:
        ir_path = out_dir / "score_ir.json"
        tg_files = list(out_dir.glob("*.tg"))
        tg_path = tg_files[0] if tg_files else (out_dir / "output.tg")
        write_tg(score, tg_path, include_let_ring=False)
        score.save_json(ir_path)
        generate_review_html(
            score=score,
            debug_dir=out_dir / "debug",
            measure_image_relpaths=per_track_relpaths[0],
            per_track_image_relpaths=per_track_relpaths,
            mode="page",
            theme="light",
            using_gpu=True,
        )
        print(f"  Updated: {tg_path}, {ir_path}, {out_dir / 'debug' / 'review.html'}")

    return total, changed


def replay_directory(
    out_dir: Path,
    bars: list[int] | None = None,
    update: bool = False,
    trace: bool = False,
    disabled_passes: set[str] | None = None,
) -> tuple[int, int]:
    """Replay one debug output directory and return (total_measures, changed_measures)."""
    raw_path = out_dir / "debug" / "raw_observations.json"
    ir_path = out_dir / "score_ir.json"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing {raw_path} (run video-to-tg with --debug first).")

    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    old_ir = json.loads(ir_path.read_text(encoding="utf-8")) if ir_path.exists() else None
    meta = (
        SongMetadata.model_validate(old_ir["metadata"])
        if old_ir and "metadata" in old_ir
        else SongMetadata(title=out_dir.name)
    )

    if isinstance(raw, dict) and raw.get("format") == "multitrack_v1":
        return _replay_multitrack(
            out_dir,
            raw,
            old_ir,
            meta,
            bars,
            update,
            trace=trace,
            disabled_passes=disabled_passes,
        )

    items: list[MeasureOcrInput] = []
    relpaths: list[str] = []
    for entry in raw:
        idx = int(entry["bar_index"])
        rel = f"measures/bar_{idx + 1:04d}.png"
        relpaths.append(rel)
        img_bgr = cv2.imread(str(out_dir / "debug" / rel))
        if img_bgr is None:
            raise FileNotFoundError(f"Missing measure image: {out_dir / 'debug' / rel}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        obs = entry.get("observation")
        if entry.get("is_whole_rest") or obs is None:
            obs = {
                "state": {},
                "voices": [
                    {"voice": 0, "events": [{"start": 0, "duration": "w", "status": "rest", "notes": []}]}
                ],
                "relations": [],
            }
        items.append(
            MeasureOcrInput(
                observation=obs,
                source_start_sec=entry.get("start_sec"),
                source_end_sec=entry.get("end_sec"),
                crop_image_name=rel,
                visual_bends=detect_visual_bends_in_crop(img_rgb),
                visual_tremolos=detect_visual_tremolos_in_crop(img_rgb),
                visual_glyphs=detect_x_and_zero_strings_in_crop(img_rgb),
                visual_ties=detect_visual_ties_in_crop(img_rgb),
                visual_stroke_arrows=detect_visual_stroke_arrows_in_crop(img_rgb),
                printed_bar_number=entry.get("printed_bar_number"),
            )
        )

    trace_sink: list[PassTraceEntry] | None = [] if trace else None
    score = assemble_observations_to_score(
        items=items,
        metadata=meta,
        tuning_midi=parse_tuning("standard"),
        bpm=120.0,
        disabled_passes=disabled_passes,
        trace_sink=trace_sink,
    )

    # Validate both IR and TuxGuitar 2.0 binary round-trip
    ir_errs = validate_score_for_tuxguitar(score)
    with tempfile.TemporaryDirectory() as td:
        tmp_tg = Path(td) / "roundtrip.tg"
        write_tg(score, tmp_tg, include_let_ring=False)
        tg_errs = validate_score_for_tuxguitar(read_tg(tmp_tg))

    total = len(score.measure_headers)
    print(f"=== {out_dir} ({total} measures) | IR errors: {len(ir_errs)} | TG errors: {len(tg_errs)} ===")
    if ir_errs or tg_errs:
        for err in ir_errs + tg_errs:
            print(f"  ERROR: {err}")
        raise SystemExit(1)

    new_ir = json.loads(score.model_dump_json())
    new_measures = new_ir["tracks"][0]["measures"]

    if bars:
        print("  Requested bars:")
        for bnum in bars:
            if 1 <= bnum <= total:
                print(f"    Bar {bnum:3d}: {_fmt_measure(new_measures[bnum - 1])}")

    changed = 0
    changed_bars: set[int] = set()
    if old_ir is not None:
        old_measures = old_ir["tracks"][0]["measures"]
        for i in range(min(len(old_measures), len(new_measures))):
            s_old = _fmt_measure(old_measures[i])
            s_new = _fmt_measure(new_measures[i])
            if s_old != s_new:
                changed += 1
                changed_bars.add(i + 1)
                print(f"  DIFF Bar {i + 1:3d}:")
                print(f"    OLD: {s_old}")
                print(f"    NEW: {s_new}")
        print(f"  Changed bars vs saved score_ir.json: {changed}/{total}")

    if trace_sink is not None:
        target_bars = set(bars) if bars else (changed_bars if changed_bars else None)
        _print_traces(trace_sink, target_bars, multitrack=False)

    if update:
        tg_files = list(out_dir.glob("*.tg"))
        tg_path = tg_files[0] if tg_files else (out_dir / "output.tg")
        write_tg(score, tg_path)
        score.save_json(ir_path)
        generate_review_html(
            score=score,
            debug_dir=out_dir / "debug",
            measure_image_relpaths=relpaths,
            mode="page",
            theme="light",
            using_gpu=True,
        )
        print(f"  Updated: {tg_path}, {ir_path}, {out_dir / 'debug' / 'review.html'}")

    return total, changed


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay OCR observations and diff against saved score_ir.json.")
    parser.add_argument("dirs", nargs="*", type=Path, help="Output directories containing debug/raw_observations.json")
    parser.add_argument("--bars", nargs="*", type=int, default=None, help="Optional 1-based bar numbers to display")
    parser.add_argument("--update", action="store_true", help="Overwrite *.tg, score_ir.json, and debug/review.html")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print every post-processing pass that mutated beats (scoped to --bars or changed bars)",
    )
    parser.add_argument(
        "--disable-pass",
        nargs="+",
        default=None,
        metavar="PASS",
        help="Disable one or more named passes from MEASURE_PASSES for A/B ablation",
    )
    parser.add_argument(
        "--list-passes",
        action="store_true",
        help="List all registered post-processing pass names in execution order and exit",
    )
    args = parser.parse_args()

    if args.list_passes:
        for idx, (name, _) in enumerate(MEASURE_PASSES, 1):
            print(f"{idx:2d}. {name}")
        return 0

    if not args.dirs:
        parser.error("Provide at least one output directory (or use --list-passes).")

    disabled: set[str] | None = None
    if args.disable_pass:
        unknown = [p for p in args.disable_pass if p not in KNOWN_PASS_NAMES]
        if unknown:
            parser.error(f"Unknown pass name(s): {', '.join(unknown)}. Run --list-passes to inspect valid names.")
        disabled = set(args.disable_pass)

    for d in args.dirs:
        replay_directory(
            d,
            bars=args.bars,
            update=args.update,
            trace=args.trace,
            disabled_passes=disabled,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
