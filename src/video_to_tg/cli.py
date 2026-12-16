"""Command-line interface for video-to-tg (GuitarOCR-powered)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import typer
from rich.console import Console

from video_to_tg.ir.schema import ScoreIR
from video_to_tg.tg_io import write_tg

app = typer.Typer(
    name="video-to-tg",
    help="Convert YouTube/local guitar TAB videos into TuxGuitar 2.0 (.tg) via local GuitarOCR (CUDA/Vulkan/DirectML).",
    add_completion=False,
)
console = Console()


@app.command()
def main(
    source: Optional[str] = typer.Argument(
        None,
        help="YouTube URL or local video file path (.mp4, .mkv, .webm). Omit when using --from-ir.",
    ),
    output: Path = typer.Option(
        Path("output"),
        "-o",
        "--output",
        help="Output directory (or .tg file path when using --from-ir).",
    ),
    from_ir: Optional[Path] = typer.Option(
        None,
        "--from-ir",
        help="Fast-regenerate a TuxGuitar 2.0 .tg file directly from an existing score_ir.json.",
    ),
    mode: Literal["auto", "page", "scroll"] = typer.Option(
        "auto",
        "--mode",
        help="TAB video progression mode (auto, page, or scroll).",
    ),
    roi: Optional[str] = typer.Option(
        None,
        "--roi",
        help="Manual TAB crop rectangle as x,y,w,h (pixels).",
    ),
    start: Optional[float] = typer.Option(
        None,
        "--start",
        help="Start time in seconds.",
    ),
    end: Optional[float] = typer.Option(
        None,
        "--end",
        help="End time in seconds.",
    ),
    tuning: str = typer.Option(
        "standard",
        "--tuning",
        help="Guitar tuning preset or notes (e.g. standard, drop-d, half-step-down, 'D A D G B E').",
    ),
    bpm: float = typer.Option(
        120.0,
        "--bpm",
        help="Score tempo in BPM (default 120; easily changed later in TuxGuitar).",
    ),
    with_sync: bool = typer.Option(
        False,
        "--with-sync",
        help="Also extract audio.wav and generate tg-to-video compatible sync_points.json.",
    ),
    debug: bool = typer.Option(
        False,
        "--debug",
        help="Save per-measure crops (debug/measures/) and side-by-side HTML review report (debug/review.html).",
    ),
    models_dir: Optional[Path] = typer.Option(
        None,
        "--models-dir",
        help="Local cache directory for GuitarOCR models and llama.cpp runtime.",
    ),
    llama_server: Optional[Path] = typer.Option(
        None,
        "--llama-server",
        help="Optional path to a custom llama-server executable.",
    ),
    parallel: int = typer.Option(
        2,
        "--parallel",
        help="Concurrent inference slots for llama-server (1-8; default 2; auto-selects CUDA on NVIDIA or Vulkan on AMD).",
    ),
    include_chords: bool = typer.Option(
        False,
        "--include-chords",
        help="Include printed chord symbols detected above the TAB staff (off by default to avoid false positives).",
    ),
    include_let_ring: bool = typer.Option(
        False,
        "--include-let-ring",
        help="Write letRing note effects into the .tg file (off by default; still preserved in score_ir.json).",
    ),
    max_fret: int = typer.Option(
        24,
        "--max-fret",
        help="Maximum valid fret number (default 24; higher OCR hallucinations are dropped with a warning).",
    ),
    capo: Optional[str] = typer.Option(
        None,
        "--capo",
        help="Optional per-track Capo override (e.g. '0,4' or '4'); frets shift to real-fret notation + 'Capo N' text.",
    ),
    cache_dir: Optional[Path] = typer.Option(
        None,
        "--cache-dir",
        help="Directory for caching downloaded YouTube videos.",
    ),
) -> None:
    """Convert a guitar TAB video (or ScoreIR JSON) to TuxGuitar 2.0 (.tg)."""
    if from_ir is not None:
        score = ScoreIR.load_json(from_ir)
        tg_path = output if output.suffix.lower() == ".tg" else output / f"{from_ir.stem}.tg"
        write_tg(score, tg_path, include_let_ring=include_let_ring)
        console.print(f"[green]Generated TuxGuitar 2.0 file:[/green] {tg_path}")
        return

    if not source:
        console.print("[red]Error:[/red] Provide a YouTube URL / video file, or --from-ir score_ir.json.")
        raise typer.Exit(code=2)

    from video_to_tg.pipeline import PipelineConfig, run_pipeline

    roi_tuple: tuple[int, int, int, int] | None = None
    if roi:
        parts = [int(p.strip()) for p in roi.split(",")]
        if len(parts) != 4:
            console.print("[red]Error:[/red] --roi must be formatted as x,y,w,h")
            raise typer.Exit(code=2)
        roi_tuple = (parts[0], parts[1], parts[2], parts[3])

    capo_list: list[int] | None = None
    if capo:
        try:
            capo_list = [int(p.strip()) for p in capo.split(",") if p.strip() != ""]
        except ValueError:
            console.print("[red]Error:[/red] --capo must be comma-separated integers (e.g. 0,4)")
            raise typer.Exit(code=2)

    cfg = PipelineConfig(
        source=source,
        output_dir=output,
        mode=mode,
        roi=roi_tuple,
        start_sec=start,
        end_sec=end,
        tuning=tuning,
        bpm=bpm,
        with_sync=with_sync,
        debug=debug,
        cache_dir=cache_dir,
        models_dir=models_dir,
        llama_server=llama_server,
        parallel=parallel,
        include_chords=include_chords,
        include_let_ring=include_let_ring,
        max_fret=max_fret,
        capo=capo_list,
    )
    result = run_pipeline(cfg)
    console.print(f"[green]Done![/green] TG: {result.tg_path}")
    console.print(f"  IR:     {result.ir_path}")
    if result.sync_path:
        console.print(f"  Sync:   {result.sync_path}")
    if result.review_html_path:
        console.print(f"  Review: {result.review_html_path}")
    if result.debug_report_path:
        console.print(f"  Report: {result.debug_report_path}")


if __name__ == "__main__":
    app()
