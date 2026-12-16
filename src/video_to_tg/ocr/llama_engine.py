"""Local llama-server (Vulkan on AMD RX 7600 / CPU fallback) runner for GuitarOCR score_ocr GGUF."""

from __future__ import annotations

import base64
import json
import os
import re
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, IO

import cv2
import numpy as np
from PIL import Image

from video_to_tg.ocr.assets import ModelAssets

# Exact score_image_policy.json from Flurry-L/guitarOCR
_MIN_PIXELS = 65_536
_MAX_PIXELS = 589_824
_MAX_UPSCALE = 2.5
_PATCH_MULTIPLE = 28

# Byte-for-byte prompt from Flurry-L/guitarOCR scorelib/src/observation.rs
_OBSERVATION_PROMPT_TEMPLATE = (
    "Read the visible contents of this {mode} measure image. "
    "Return one JSON object with state, voices and relations. "
    "Do not infer information outside the image. "
    "state contains printed changes: each field has status observed, absent, or unknown and value. "
    "absent means clearly not printed; unknown means unreadable. Omitted state fields describe no local change; use explicit unknown for an unreadable printed mark. "
    "State fields are time (N/D), key (signed number of sharps or flats, -7..7), clef (G2, F4, C3, C4, percussion or tab), and clef_octave (0, -12, 12, -24 or 24, from the small printed clef modifier). "
    "voices contains local voice groups with voice and events. "
    "Each event has start (ticks, quarter=960), duration (w,h,q,e,s,t,f, optional dots or [3:2]), status (normal or rest), notes and effects. "
    "Use null for an unreadable start or duration. "
    "Read string and fret from TAB; use null for an unprinted fret, never x unless a dead-note cross is visible. "
    "Read the target measure between its barlines; neighbouring music in the crop margin does not belong to it. "
    "Chord fingering grids, their dots, finger numbers, starting frets and mute/open-string symbols are annotations, never played notes or rhythmic events. "
    "For a visible chord name aligned with an event in this measure, put chord:NAME in that event's effects; percent-encode reserved characters, for example chord:F%23 or chord:B/F%23. "
    "Read the printed name, not a name inferred from the played notes or fingering. A grid without a readable name does not justify a chord name. "
    "Do not attach a neighbouring measure's chord or a page-top chord dictionary to an event. Never add notes or change their frets to match a chord diagram. "
    "Do not output diagram effects: the separate diagram reader supplies fingering geometry. "
    "Read staff_position from notation: bottom line=0, one step per line or space upwards. "
    "In both mode, each event has two independent arrays: notes contains only TAB string/fret/effects, and notation_notes contains only notation staff_position/accidental/notehead/effects. Read each array from top to bottom on its own staff; never pair notes across the two representations, and never create a duplicate voice or event for the second staff. Include both arrays even for rests. State clef and key refer to the notation staff, not the TAB letters. "
    "The two arrays need not have equal length. Omit a note from a representation when neither its glyph nor a connection endpoint is visible there. Use a null fret only for an otherwise visibly located TAB note. Count a completely overlapping notation head once; do not invent hidden copies. "
    "accidental is null if not printed, an integer -2..2 if printed, or unknown if unreadable. "
    "For percussion, retain staff_position and the visible notehead shape: normal, x, circle-x, circle-slash, diamond, heavy-x, heavy-x-hat or triangle-up. Use null for an unreadable shape; a percussion x is an instrument notehead, not a muted guitar note. "
    "Do not output MIDI pitch or a global voice identity. "
    "Include only visible effects using IR names. "
    "A printed H/P curve uses hammer on its origin note. "
    "A fully visible local H/P connection already recorded as a note effect does not need a duplicate relation. "
    "A downstroke staple uses event effect pick_down; an upstroke V uses pick_up. These picking signs are not chord names or dynamics. "
    "A slide between two notes uses sl when a legato arc is printed, or ss for a plain shift slide. "
    "A short diagonal entering a note from below uses sib, entering from above sia; leaving a note downwards uses sod, leaving upwards sou. "
    "Place these on the note they touch; an entering or leaving slide need not connect to another note. "
    "When an H/P or between-note slide crosses the crop edge, describe its visible fragment as a relation with kind hammer, sl or ss instead of assigning an effect to a hidden origin note. "
    "Keep kind null when the fragment does not identify the technique. "
    "Use stacc for a staccato dot, accent for an accent mark, heavy for a strong accent and vib for a vibrato mark. "
    "H/P, slides and sustain ties are different visible marks and can coexist with a technique extension line. "
    "relations describes visible tie curves, technique labels and extension lines. "
    "Each has kind (tie, hammer, sl, ss, pm, let, ottava, or null when its label/type is not visible), start and end. "
    "A note endpoint is [voice,event_index,note_index]; a span endpoint is [voice,event_index]. "
    "Indices are zero-based and refer to the events and notes you output. "
    "In both mode, a note connection also has representation tab or notation, identifying the staff where its visible mark is drawn; its note_index addresses notes or notation_notes respectively. Keep marks on each staff independent even when their music appears equivalent. Event-only spans need no representation. "
    "Rests and tied continuations with hidden frets also count as events; note_index is the position in that event's notes array, not a string number or staff position. "
    "Include a relation only when its curve, technique label or extension line is visible. "
    "A PM/let label without a visible extension line identifies its marked start event; its end is null. "
    "For a labelled extension, its start is the event marked by the label, not the event under the first dash after the text. "
    "Count each visible line once; separate lines require separate visible evidence. "
    "Use shape curve, diagonal or extension when visible to distinguish unnamed note connections from scope lines. "
    "If a label or line has ambiguous voice or endpoint ownership, retain the mark with null ownership; do not choose using an unseen measure. "
    "List incoming relations first, then local relations in event/note order, then outgoing relations. "
    "Follow the visible geometry: use left or right where a line continues beyond the image; use an event endpoint where the line ends visibly inside it. "
    "For an open endpoint, include the local voice and visible lane when known (top staff line=0, bottom line=1; lines above the staff have negative lane). "
    "ottava value is the printed semitone shift. "
    "Preserve continuations without guessing their hidden origin or type. "
    "Do not copy a tied note's missing fret or an earlier technique label. "
    "Omit properties that do not apply. "
    "No explanatory text."
)

# Exact constrained JSON schema from Flurry-L/guitarOCR scorelib/src/observation/schema.rs
# Prevents out-of-vocabulary tokens like "effects": ["x"] or "effects": ["tend"] at GBNF decode time.
_WS_CLASS = r"\x09-\x0D\x20\x85\xA0\u1680\u2000-\u200A\u2028\u2029\u202F\u205F\u3000"
_NOTE_EFFECTS: list[str] = [
    "accent", "dead", "ghost", "grace", "hammer", "heavy", "sia", "sib", "sl", "sod", "sou", "ss",
    "stacc", "tap", "trem", "trill", "vib",
]
_EVENT_EFFECTS: list[str] = [
    "fade", "pick_down", "pick_up", "rasg", "stroke_down", "stroke_up",
]
_NOTE_EFFECT_PATTERN = (
    r"^(?:harm:[^" + _WS_CLASS + r",{}|#()<>\[\]]+"
    r"|bend:[^" + _WS_CLASS + r":,{}|#()<>\[\]]+:-?[0-9]+"
    r"|trem:(?:8|16|32)"
    r"|trill:(?:f(?:[0-9]|[12][0-9]|3[0-6])(?:p(?:[0-9]|[1-9][0-9]|1[01][0-9]|12[0-7]))?|p(?:[0-9]|[1-9][0-9]|1[01][0-9]|12[0-7]))(?::(?:16|32|64))?"
    r"|grace:(?:f(?:[0-9]|[12][0-9]|3[0-6])(?:p(?:[0-9]|[1-9][0-9]|1[01][0-9]|12[0-7]))?|p(?:[0-9]|[1-9][0-9]|1[01][0-9]|12[0-7]))(?::(?:8|16|32|64|128))?:(?:none|slide|bend|hammer):(?:0|1|-):(?:0|1)"
    r"|grace:x(?::(?:8|16|32|64|128))?:(?:none|slide|bend|hammer):(?:0|1|-):1)$"
)
_EVENT_EFFECT_PATTERN = (
    r"^(?:slap:(?:none|tapping|slapping|popping)"
    r"|tempo:[1-9][0-9]{0,2}"
    r"|dyn:(?:[0-9]|[1-9][0-9]|1[01][0-9]|12[0-7])"
    r"|(?:chord|text):[^" + _WS_CLASS + r",{}|#()<>\[\]]{1,24})$"
)

_TAB_OBSERVATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["state", "voices", "relations"],
    "properties": {
        "state": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "time": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["status"],
                    "properties": {
                        "status": {"enum": ["observed", "absent", "unknown"]},
                        "value": {
                            "anyOf": [
                                {"type": "string", "pattern": r"^(?:[1-9]|[12][0-9]|3[0-2])/(?:1|2|4|8|16|32|64)$"},
                                {"type": "null"},
                            ]
                        },
                    },
                },
                "key": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["status"],
                    "properties": {
                        "status": {"enum": ["observed", "absent", "unknown"]},
                        "value": {"anyOf": [{"type": "integer", "minimum": -7, "maximum": 7}, {"type": "null"}]},
                    },
                },
                "clef": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["status"],
                    "properties": {
                        "status": {"enum": ["observed", "absent", "unknown"]},
                        "value": {"enum": ["G2", "F4", "C3", "C4", "percussion", "tab", None]},
                    },
                },
                "clef_octave": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["status"],
                    "properties": {
                        "status": {"enum": ["observed", "absent", "unknown"]},
                        "value": {"enum": [-24, -12, 0, 12, 24, None]},
                    },
                },
            },
        },
        "voices": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["voice", "events"],
                "properties": {
                    "voice": {"type": "integer"},
                    "events": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["start", "duration", "status", "notes"],
                            "properties": {
                                "start": {"type": ["integer", "null"]},
                                "duration": {
                                    "anyOf": [
                                        {
                                            "type": "string",
                                            "pattern": r"^[whqestf]\.{0,2}(?:\[[1-9][0-9]?:[1-9][0-9]?\])?$",
                                        },
                                        {"type": "null"},
                                    ]
                                },
                                "status": {"enum": ["normal", "rest", None]},
                                "notes": {
                                    "anyOf": [
                                        {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "additionalProperties": False,
                                                "required": ["string", "fret"],
                                                "properties": {
                                                    "string": {"type": ["integer", "null"]},
                                                    "fret": {"anyOf": [{"type": "integer"}, {"enum": ["x", None]}]},
                                                    "effects": {
                                                        "type": "array",
                                                        "items": {
                                                            "anyOf": [
                                                                {"enum": _NOTE_EFFECTS},
                                                                {"type": "string", "pattern": _NOTE_EFFECT_PATTERN},
                                                            ]
                                                        },
                                                    },
                                                },
                                            },
                                        },
                                        {"type": "null"},
                                    ]
                                },
                                "effects": {
                                    "type": "array",
                                    "items": {
                                        "anyOf": [
                                            {"enum": _EVENT_EFFECTS},
                                            {"type": "string", "pattern": _EVENT_EFFECT_PATTERN},
                                        ]
                                    },
                                },
                            },
                        },
                    },
                },
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["kind", "start", "end"],
                "properties": {
                    "kind": {"enum": ["tie", "hammer", "sl", "ss", "pm", "let", "ottava", None]},
                    "start": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3},
                            {"enum": ["left", "right", None]},
                        ]
                    },
                    "end": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3},
                            {"enum": ["left", "right", None]},
                        ]
                    },
                    "shape": {"enum": ["curve", "diagonal", "extension"]},
                    "voice": {"type": ["integer", "null"]},
                    "lane": {"type": ["number", "null"]},
                    "value": {"type": ["integer", "null"]},
                },
            },
        },
    },
}

_BOTH_OBSERVATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["state", "voices", "relations"],
    "properties": {
        "state": _TAB_OBSERVATION_SCHEMA["properties"]["state"],
        "voices": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["voice", "events"],
                "properties": {
                    "voice": {"type": "integer"},
                    "events": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["start", "duration", "status", "notes", "notation_notes"],
                            "properties": {
                                "start": {"type": ["integer", "null"]},
                                "duration": {
                                    "anyOf": [
                                        {
                                            "type": "string",
                                            "pattern": r"^[whqestf]\.{0,2}(?:\[[1-9][0-9]?:[1-9][0-9]?\])?$",
                                        },
                                        {"type": "null"},
                                    ]
                                },
                                "status": {"enum": ["normal", "rest", None]},
                                "notes": _TAB_OBSERVATION_SCHEMA["properties"]["voices"]["items"]["properties"]["events"]["items"]["properties"]["notes"],
                                "notation_notes": {
                                    "anyOf": [
                                        {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "additionalProperties": False,
                                                "required": ["staff_position"],
                                                "properties": {
                                                    "staff_position": {"type": ["integer", "null"]},
                                                    "accidental": {
                                                        "anyOf": [
                                                            {"type": "integer", "minimum": -2, "maximum": 2},
                                                            {"enum": ["unknown", None]},
                                                        ]
                                                    },
                                                    "notehead": {
                                                        "enum": [
                                                            "normal",
                                                            "x",
                                                            "circle-x",
                                                            "circle-slash",
                                                            "diamond",
                                                            "heavy-x",
                                                            "heavy-x-hat",
                                                            "triangle-up",
                                                            None,
                                                        ]
                                                    },
                                                    "effects": {
                                                        "type": "array",
                                                        "items": {
                                                            "anyOf": [
                                                                {"enum": _NOTE_EFFECTS},
                                                                {"type": "string", "pattern": _NOTE_EFFECT_PATTERN},
                                                            ]
                                                        },
                                                    },
                                                },
                                            },
                                        },
                                        {"type": "null"},
                                    ]
                                },
                                "effects": _TAB_OBSERVATION_SCHEMA["properties"]["voices"]["items"]["properties"]["events"]["items"]["properties"]["effects"],
                            },
                        },
                    },
                },
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["kind", "start", "end"],
                "properties": {
                    **(_TAB_OBSERVATION_SCHEMA["properties"]["relations"]["items"]["properties"]),
                    "representation": {"enum": ["tab", "notation", None]},
                },
            },
        },
    },
}


def prepare_measure_png_b64(rgb: np.ndarray) -> str:
    """Apply GuitarOCR's exact score_image_policy (aspect-preserving Lanczos + 28px white pad)."""
    orig_h, orig_w = rgb.shape[:2]
    area = max(1, orig_w * orig_h)
    scale = 1.0
    if area < _MIN_PIXELS:
        scale = min(_MAX_UPSCALE, (_MIN_PIXELS / float(area)) ** 0.5)
    scale = min(scale, (_MAX_PIXELS / float(area)) ** 0.5)

    while True:
        w = max(1, int(round(orig_w * scale)))
        h = max(1, int(round(orig_h * scale)))
        pw = ((w + _PATCH_MULTIPLE - 1) // _PATCH_MULTIPLE) * _PATCH_MULTIPLE
        ph = ((h + _PATCH_MULTIPLE - 1) // _PATCH_MULTIPLE) * _PATCH_MULTIPLE
        if pw * ph <= _MAX_PIXELS:
            break
        scale *= 0.98
        if scale < 1e-4:
            break

    while pw * ph < 112 * 112:
        pw += _PATCH_MULTIPLE

    pil_img = Image.fromarray(rgb, mode="RGB")
    if (orig_w, orig_h) != (w, h):
        pil_img = pil_img.resize((w, h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (pw, ph), (255, 255, 255))
    canvas.paste(pil_img, ((pw - w) // 2, (ph - h) // 2))

    # Encode PNG via OpenCV (fast, lossless)
    bgr = cv2.cvtColor(np.asarray(canvas, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode measure image to PNG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


_IGPU_HINT_RE = re.compile(
    r"(?:radeon\(tm\)\s+graphics|uhd\s+graphics|iris|integrated|microsoft\s+basic|llvmpipe)",
    re.IGNORECASE,
)


def _select_best_gpu_device(llama_server: Path) -> tuple[str | None, str]:
    """Probe ``llama-server --list-devices`` and pin to the best discrete GPU (CUDA0 or Vulkan0).

    Prefers NVIDIA CUDA devices when available, otherwise picks the first discrete Vulkan GPU
    (avoiding integrated GPUs like ``AMD Radeon(TM) Graphics`` on hybrid Windows machines).
    """
    creation_flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    try:
        res = subprocess.run(
            [str(llama_server), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=10.0,
            creationflags=creation_flags,
        )
    except Exception:
        return None, "GPU"

    output = (res.stdout or "") + "\n" + (res.stderr or "")
    devices: list[tuple[str, str]] = []
    for line in output.splitlines():
        m = re.match(r"^\s*((?:CUDA|Vulkan)\d+)\s*:\s*(.+?)\s*$", line)
        if m:
            devices.append((m.group(1), m.group(2)))

    if not devices:
        return None, "GPU"

    # Prefer CUDA discrete GPUs first, then discrete non-iGPU Vulkan GPUs
    for dev_id, desc in devices:
        if dev_id.startswith("CUDA") and not _IGPU_HINT_RE.search(desc):
            short_name = desc.split("(")[0].strip()
            return dev_id, f"{dev_id} ({short_name})"

    for dev_id, desc in devices:
        if not _IGPU_HINT_RE.search(desc):
            short_name = desc.split("(")[0].strip()
            return dev_id, f"{dev_id} ({short_name})"

    dev_id, desc = devices[0]
    short_name = desc.split("(")[0].strip()
    return dev_id, f"{dev_id} ({short_name})"


_select_best_vulkan_device = _select_best_gpu_device


class ScoreOcrEngine:
    """Managed local llama-server sidecar running GuitarOCR's fine-tuned score_ocr GGUF."""

    def __init__(
        self,
        assets: ModelAssets,
        parallel: int = 2,
        context_per_slot: int = 4096,
        startup_timeout_sec: float = 90.0,
        request_timeout_sec: float = 90.0,
        vulkan_device: str | None = None,
    ) -> None:
        self.assets = assets
        self.parallel = max(1, min(8, parallel))
        self.context_per_slot = context_per_slot
        self.startup_timeout_sec = startup_timeout_sec
        self.request_timeout_sec = request_timeout_sec
        self.vulkan_device = vulkan_device
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file: IO[bytes] | None = None
        self._log_path: Path | None = None
        self._port: int = 0
        self._base_url: str = ""
        self.using_gpu: bool = False
        self.device_label: str = "CPU"

    def __enter__(self) -> ScoreOcrEngine:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def _spawn(self, use_gpu: bool, device_id: str | None = None) -> subprocess.Popen[bytes]:
        self._port = _find_free_port()
        self._base_url = f"http://127.0.0.1:{self._port}"
        threads = max(1, min(8, (os.cpu_count() or 4) // 2))
        cmd = [
            str(self.assets.llama_server),
            "-m",
            str(self.assets.score_ocr_model),
            "--mmproj",
            str(self.assets.score_ocr_vision),
            "--host",
            "127.0.0.1",
            "--port",
            str(self._port),
            "-c",
            str(self.context_per_slot * self.parallel),
            "-np",
            str(self.parallel),
            "-t",
            str(threads),
            "-ngl",
            "99" if use_gpu else "0",
            "-fa",
            "on",
            "--no-webui",
        ]
        if use_gpu and device_id:
            cmd.extend(["--device", device_id])
        # Redirect stdout/stderr to a temp log file (NEVER subprocess.PIPE, which deadlocks on Windows
        # once the 64KB pipe buffer fills up during long 100+ bar runs!)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
        tf = tempfile.NamedTemporaryFile(prefix="video_to_tg_llama_", suffix=".log", delete=False)
        self._log_file = tf
        self._log_path = Path(tf.name)

        # Clean environment to avoid inheriting stale LLAMA_ARG_* vars
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
        creation_flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
        return subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=tf,
            env=env,
            creationflags=creation_flags,
        )

    def _wait_ready(self, proc: subprocess.Popen[bytes]) -> bool:
        deadline = time.monotonic() + self.startup_timeout_sec
        health_url = f"{self._base_url}/health"
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                pass
            time.sleep(0.25)
        return False

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return

        # Try discrete GPU (CUDA0 on NVIDIA or Vulkan0 on AMD RX 7600) first, fall back cleanly to CPU (-ngl 0)
        attempts: list[tuple[bool, str | None, str]] = []
        if self.assets.vulkan_enabled or self.assets.backend in ("cuda", "vulkan"):
            if self.vulkan_device:
                attempts.append((True, self.vulkan_device, self.vulkan_device))
            else:
                dev_id, dev_label = _select_best_gpu_device(self.assets.llama_server)
                attempts.append((True, dev_id, dev_label))
        attempts.append((False, None, "CPU"))

        last_err = ""
        for use_gpu, dev_id, dev_label in attempts:
            proc = self._spawn(use_gpu=use_gpu, device_id=dev_id)
            if self._wait_ready(proc):
                self._proc = proc
                self.using_gpu = use_gpu
                self.device_label = dev_label
                return
            stderr_tail = ""
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            if self._log_path is not None and self._log_path.exists():
                try:
                    stderr_tail = self._log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                except Exception:
                    pass
            last_err = stderr_tail

        raise RuntimeError(f"Failed to start local llama-server for score_ocr.\n{last_err}")

    def stop(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        if self._log_path is not None:
            try:
                self._log_path.unlink(missing_ok=True)
            except Exception:
                pass
            self._log_path = None

    @staticmethod
    def _parse_json_object(content: str) -> dict[str, Any]:
        """Parse a JSON object from model output, tolerating surrounding whitespace or fences."""
        text = content.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 2 and lines[-1].strip().startswith("```"):
                text = "\n".join(lines[1:-1]).strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        raise json.JSONDecodeError("Could not parse JSON object from OCR output", text, max(0, len(text) - 1))

    def _call_chat_completion(self, body: dict[str, Any]) -> tuple[str, str]:
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.request_timeout_sec) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        choice = result["choices"][0]
        return str(choice["message"]["content"]), str(choice.get("finish_reason") or "")

    def recognize_measure(
        self,
        measure_rgb: np.ndarray,
        mode: str = "tab",
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        """Run score_ocr on a single white-background RGB measure image and return Observation JSON."""
        if self._proc is None or self._proc.poll() is not None:
            self.start()

        b64_png = prepare_measure_png_b64(measure_rgb)
        prompt = _OBSERVATION_PROMPT_TEMPLATE.replace("{mode}", mode)
        schema = _BOTH_OBSERVATION_SCHEMA if mode == "both" else _TAB_OBSERVATION_SCHEMA
        base_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        primary_body: dict[str, Any] = {
            "messages": base_messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "cache_prompt": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "score_annotation",
                    "schema": schema,
                },
            },
        }
        try:
            content, _ = self._call_chat_completion(primary_body)
            return self._parse_json_object(content)
        except (urllib.error.HTTPError, json.JSONDecodeError):
            # Fallback retry: disable strict peg json_schema and add mild repeat_penalty to break
            # token-repetition loops (e.g. runaway "chord:x-x-x-...") or server-side peg errors.
            retry_body: dict[str, Any] = {
                "messages": base_messages,
                "max_tokens": max_tokens,
                "temperature": 0,
                "repeat_penalty": 1.18,
                "cache_prompt": False,
            }
            content, _ = self._call_chat_completion(retry_body)
            return self._parse_json_object(content)

    def recognize_batch(
        self,
        measure_rgbs: list[np.ndarray],
        mode: str = "tab",
        on_progress=None,
    ) -> list[dict[str, Any]]:
        """Recognize multiple measure crops concurrently across llama-server parallel slots."""
        if not measure_rgbs:
            return []
        if self._proc is None or self._proc.poll() is not None:
            self.start()

        results: list[dict[str, Any] | None] = [None] * len(measure_rgbs)

        def _worker(idx_img: tuple[int, np.ndarray]) -> tuple[int, dict[str, Any]]:
            idx, img = idx_img
            try:
                obs = self.recognize_measure(img, mode=mode)
            except Exception as exc:
                obs = {"state": {}, "voices": [], "relations": [], "_error": str(exc)}
            return idx, obs

        with ThreadPoolExecutor(max_workers=self.parallel) as pool:
            for done_count, (idx, obs) in enumerate(
                pool.map(_worker, enumerate(measure_rgbs)), start=1
            ):
                results[idx] = obs
                if on_progress is not None:
                    on_progress(done_count, len(measure_rgbs))

        return [r if r is not None else {"state": {}, "voices": [], "relations": []} for r in results]
