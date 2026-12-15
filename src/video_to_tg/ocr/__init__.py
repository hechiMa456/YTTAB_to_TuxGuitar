"""GuitarOCR-powered layout detection (PP-DocLayoutV3 ONNX) and measure OCR (llama.cpp Vulkan)."""

from video_to_tg.ocr.assets import ModelAssets, ensure_model_assets
from video_to_tg.ocr.bar_number import read_printed_bar_number
from video_to_tg.ocr.bend_detector import DetectedVisualBend, detect_visual_bend_in_crop
from video_to_tg.ocr.layout_onnx import LayoutMeasureBox, OnnxLayoutDetector
from video_to_tg.ocr.llama_engine import ScoreOcrEngine
from video_to_tg.ocr.observation_adapter import MeasureOcrInput, assemble_observations_to_score

__all__ = [
    "DetectedVisualBend",
    "LayoutMeasureBox",
    "MeasureOcrInput",
    "ModelAssets",
    "OnnxLayoutDetector",
    "ScoreOcrEngine",
    "assemble_observations_to_score",
    "detect_visual_bend_in_crop",
    "ensure_model_assets",
    "read_printed_bar_number",
]
