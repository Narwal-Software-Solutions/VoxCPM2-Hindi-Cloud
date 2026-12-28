from __future__ import annotations

import argparse
import array
from http.client import IncompleteRead
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import venv
import wave
import zipfile
from pathlib import Path
from typing import TextIO
from urllib import error, request

from word_alignment import (
    align_word_timestamps,
    download_alignment_model,
    write_words_json,
)

# ===================== USER SETTINGS =====================
BASE_DIR = Path(__file__).resolve().parent
ENGINE_DIR = BASE_DIR / "engine"
PREBUILT_DIR = BASE_DIR / "prebuilt"
CLOUD_RELEASE_REPO = "Narwal-Software-Solutions/VoxCPM2-Hindi-Cloud"
PREBUILT_CUDA_ASSET_NAME = "voxcpm2-cuda-linux-x86_64.tar.gz"

REPO_OWNER = "tc-mb"
REPO_NAME = "llama.cpp-omni"
REPO_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}.git"
CMAKE_TARGET = "voxcpm2-cli"
HF_BASE_URL = "https://huggingface.co/DennisHuang648/VoxCPM2-GGUF/resolve/main"

PREFERRED_BASELM = "VoxCPM2-BaseLM-Q8_0.gguf"
PREFERRED_ACOUSTIC = "VoxCPM2-Acoustic-F16.gguf"
SCRIPT_FILE = BASE_DIR / "script.txt"
DEFAULT_OUTPUT = BASE_DIR / "narration.wav"
DEFAULT_PROMPT_TEXT = BASE_DIR / "default.txt"
CUSTOM_VOICE_AUDIO = BASE_DIR / "custom_voice.wav"
CUSTOM_VOICE_TEXT = BASE_DIR / "custom_voice.txt"
DEFAULT_RECORDING_PROMPT_PLAIN = (
    "सर्दियों में घर ठंडा, गर्मियों में तंदूर, और बिल हर महीने पहले से ऊंचा। "
    "वजह आपकी दीवारें और छत हैं, जो गर्मी को आने-जाने से रोक ही नहीं पातीं।"
)
RECORDING_PROMPT_WITH_CUES = (
    "[calm & clear] सर्दियों में घर ठंडा, "
    "[emphasis] गर्मियों में तंदूर, "
    "[light laugh / sigh] और बिल हर महीने पहले से ऊंचा। "
    "[steady pitch] वजह आपकी दीवारें और छत हैं, "
    "[clear & firm] जो गर्मी को आने-जाने से रोक ही नहीं पातीं।"
)


def get_recording_prompt_with_cues() -> str:
    """Return the default.txt text formatted with speaking/expression cues."""
    if DEFAULT_PROMPT_TEXT.is_file():
        plain = " ".join(
            DEFAULT_PROMPT_TEXT.read_text(encoding="utf-8-sig").split()
        ).strip()
        if plain and plain != DEFAULT_RECORDING_PROMPT_PLAIN:
            return f"[steady & clear, single pitch] {plain}"
    return RECORDING_PROMPT_WITH_CUES

BUILD_JOBS = max(2, min(4, (os.cpu_count() or 4) // 2))
PAUSE_BETWEEN_LINES_SEC = 0.25
# =========================================================

USER_AGENT = "voxcpm2-hindi-runner/4.0"
MIN_MODEL_BYTES = 10 * 1024 * 1024
GGUF_MAGIC = b"GGUF"
MIN_RECOMMENDED_DISK_BYTES = 6 * 1024 * 1024 * 1024
NON_EXE_SUFFIXES = {
    ".py", ".cpp", ".cc", ".c", ".h", ".hpp", ".o", ".obj",
    ".txt", ".md", ".gguf", ".json", ".yaml", ".yml", ".zip",
    ".tar", ".gz", ".tgz", ".7z", ".wav", ".dll", ".so", ".dylib",
    ".lib", ".a", ".cmake", ".sh", ".bat", ".ps1",
}
SKIP_DIRS = {".git", ".venv", "CMakeFiles", "temp_segments", "__pycache__"}


def configure_console_utf8() -> None:
    """Prevent Devanagari corruption in terminal input/output."""
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def is_kaggle_env() -> bool:
    """Return True when executing inside a Kaggle notebook environment."""
    return bool(
        os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
        or Path("/kaggle").exists()
    )


def is_managed_cloud_env() -> bool:
    """Return True on Kaggle or Colab notebooks where a managed Python exists."""
    return bool(
        is_kaggle_env()
        or os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_GPU")
    )


def notify_gpu_required(message: str) -> None:
    """Show a prominent terminal banner and an IPython popup/banner if in a notebook."""
    border = "=" * 72
    print(f"\n{border}\n[GPU ज़रूरी है] {message}\n{border}\n", file=sys.stderr, flush=True)
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            from IPython.display import HTML, display
            import html as _html

            escaped = _html.escape(message)
            display(HTML(
                "<div style='border:2px solid #dc2626;background:#fef2f2;"
                "color:#991b1b;padding:14px 16px;border-radius:8px;font-family:sans-serif;'>"
                "<strong>GPU नहीं मिला — Kaggle में GPU सेलेक्ट करें:</strong><br/>"
                f"{escaped}</div>"
                f"<script>try{{if(window.alert){{alert({json.dumps('GPU नहीं मिला! ' + message)});}}}}catch(e){{}}</script>"
            ))
    except Exception:
        pass


def preflight_gpu_check(requested_device: str) -> str:
    """Check GPU readiness before installing requirements or downloading models."""
    if requested_device == "cpu":
        print("  [✓] CPU मोड चुना गया (--device cpu)", flush=True)
        return "cpu"

    if has_nvidia_gpu():
        print("  [✓] NVIDIA GPU मिला — सेटअप आगे बढ़ रहा है।", flush=True)
        return "cuda"

    if requested_device == "cuda" or is_kaggle_env():
        msg = (
            "कोई NVIDIA GPU डिटेक्ट नहीं हुआ। Kaggle Notebook में दाईं तरफ़ "
            "Settings → Accelerator में 'GPU T4 x2' (या 'GPU P100') सेलेक्ट करें, "
            "सेशन रीस्टार्ट होने के बाद दोबारा रन करें। "
            "(बिना GPU केवल CPU पर चलाने के लिए `--device cpu` दें।)"
        )
        notify_gpu_required(msg)
        raise RuntimeError(msg)

    print("  [!] NVIDIA GPU नहीं मिला; CPU मोड से आगे बढ़ेंगे।", flush=True)
    return "cpu"


def ensure_python_environment() -> int | None:
    # Managed cloud notebooks (Kaggle/Colab) already provide a Python
    # environment with CUDA-enabled PyTorch; avoid creating a nested venv.
    if is_managed_cloud_env():
        return None
    if sys.prefix != sys.base_prefix:
        return None

    environment_dir = BASE_DIR / ".venv"
    python_path = (
        environment_dir / "Scripts" / "python.exe"
        if sys.platform.startswith("win")
        else environment_dir / "bin" / "python"
    )
    if not python_path.is_file():
        if environment_dir.exists():
            raise RuntimeError(
                f"Python environment is incomplete: {environment_dir}. "
                "Remove that .venv folder and run this script again."
            )
        print("प्रोजेक्ट का Python environment बनाया जा रहा है...", flush=True)
        try:
            venv.EnvBuilder(
                with_pip=True,
                system_site_packages=True
            ).create(environment_dir)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(
                f"Python environment नहीं बन पाया: {exc}"
            ) from exc

    print(
        "सेटअप जारी रखने के लिए प्रोजेक्ट Python environment शुरू हो रहा है...",
        flush=True
    )
    result = subprocess.run(
        [
            str(python_path),
            str(Path(__file__).resolve()),
            *sys.argv[1:]
        ],
        cwd=BASE_DIR
    )
    return result.returncode


def _pinned_whisperx_version(requirements: Path) -> str | None:
    if not requirements.is_file():
        return None
    for line in requirements.read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if clean.startswith("whisperx=="):
            return clean.split("==", 1)[1].split()[0]
    return None


def _missing_runtime_modules() -> list[str]:
    required_modules = ["whisperx", "numpy", "torch", "torchaudio", "huggingface_hub"]
    if is_managed_cloud_env():
        required_modules.append("jupyter_ui_poll")

    missing = [
        mod for mod in required_modules
        if importlib.util.find_spec(mod) is None
    ]

    pinned = _pinned_whisperx_version(BASE_DIR / "requirements-alignment.txt")
    if pinned and "whisperx" not in missing:
        try:
            installed = importlib.metadata.version("whisperx")
            if installed != pinned:
                missing.append("whisperx")
        except importlib.metadata.PackageNotFoundError:
            missing.append("whisperx")

    return missing


def runtime_requirements_satisfied() -> bool:
    """Check whether required alignment and PyTorch packages are already present."""
    return not _missing_runtime_modules()


def install_runtime_requirements(force: bool = False) -> None:
    requirements = BASE_DIR / "requirements-alignment.txt"
    if not requirements.is_file():
        raise RuntimeError(
            f"Requirements file नहीं मिली: {requirements}"
        )

    if sys.version_info < (3, 10) or sys.version_info >= (3, 14):
        print(
            f"चेतावनी: Python {sys.version_info.major}.{sys.version_info.minor} "
            "डिटेक्ट हुआ; अनुशंसित संस्करण Python 3.10–3.13 है।",
            flush=True,
        )

    print(
        "Python requirements जाँची/इंस्टॉल की जा रही हैं...",
        flush=True
    )
    missing = [] if force else _missing_runtime_modules()
    # In managed kernels (e.g. Kaggle), numpy is already loaded in memory; if only
    # jupyter_ui_poll is missing, install it without touching numpy or its deps.
    if not force and missing == ["jupyter_ui_poll"]:
        pip_args = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-deps",
            "jupyter-ui-poll>=1.0.0",
        ]
    else:
        pip_args = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--upgrade-strategy",
            "only-if-needed",
            "-r",
            str(requirements),
        ]

    try:
        result = subprocess.run(
            pip_args,
            cwd=BASE_DIR,
        )
    except OSError as exc:
        raise RuntimeError(
            f"Python requirements installer शुरू नहीं हो पाया: {exc}"
        ) from exc

    if result.returncode != 0:
        raise RuntimeError(
            f"Python requirements install नहीं हो पाईं "
            f"(exit code {result.returncode}). "
            "इंटरनेट और Python pip उपलब्ध होने की जाँच करें।"
        )

    importlib.invalidate_caches()


def _alignment_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def prefetch_alignment_in_subprocess() -> None:
    """Download/verify the alignment model in a fresh Python process.

    Running in a child process avoids C-extension ABI mismatches when pip has
    updated packages (such as numpy) inside an already-running notebook kernel.
    """
    proc = subprocess.run(
        [
            sys.executable,
            str(BASE_DIR / "word_alignment.py"),
            "--prefetch-only",
        ],
        cwd=BASE_DIR,
        env=_alignment_subprocess_env(),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Hindi alignment model prefetch failed (exit code {proc.returncode})."
        )


def align_words_in_subprocess(
    audio_path: Path,
    script_path: Path,
    words_path: Path,
    narration: str,
    device: str,
) -> int:
    """Run word-level alignment in a fresh Python process and return word count."""
    with tempfile.TemporaryDirectory(prefix="voxcpm2_align_") as tmp_dir:
        narration_file = Path(tmp_dir) / "narration.txt"
        narration_file.write_text(narration, encoding="utf-8")

        proc = subprocess.run(
            [
                sys.executable,
                str(BASE_DIR / "word_alignment.py"),
                "--audio",
                str(audio_path),
                "--script",
                str(script_path),
                "--output",
                str(words_path),
                "--narration-file",
                str(narration_file),
                "--device",
                device,
            ],
            cwd=BASE_DIR,
            env=_alignment_subprocess_env(),
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Word-level alignment failed (exit code {proc.returncode})."
            )

    try:
        payload = json.loads(words_path.read_text(encoding="utf-8"))
        words = payload.get("words")
        return len(words) if isinstance(words, list) else 0
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Alignment completed but could not read {words_path}: {exc}"
        ) from exc


def has_nvidia_gpu() -> bool:
    """Detect whether an NVIDIA GPU device appears attached to the host."""
    if Path("/dev/nvidia0").exists():
        return True
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            res = subprocess.run(
                [nvidia_smi, "-L"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return res.returncode == 0 and "GPU " in (res.stdout or "")
        except (OSError, subprocess.SubprocessError):
            return False
    return False


def resolve_device(requested_device: str) -> str:
    if requested_device == "cpu":
        return "cpu"

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "GPU जाँचने के लिए PyTorch उपलब्ध नहीं है; "
            "requirements install नहीं हुईं।"
        ) from exc

    try:
        gpu_available = torch.cuda.is_available()
    except RuntimeError as exc:
        if requested_device == "cuda" or has_nvidia_gpu():
            raise RuntimeError(
                f"CUDA GPU detected or requested, but PyTorch could not inspect CUDA devices: {exc}"
            ) from exc

        print(
            f"GPU जाँच नहीं हो पाई ({exc}); CPU इस्तेमाल होगा।",
            flush=True
        )
        return "cpu"

    if gpu_available:
        return "cuda"

    gpu_present = has_nvidia_gpu()
    if requested_device == "cuda" or gpu_present:
        hint = (
            " NVIDIA GPU hardware appears present, so check that your "
            "PyTorch build has CUDA support and matches the NVIDIA driver."
            if gpu_present
            else ""
        )
        raise RuntimeError(
            "CUDA GPU required/requested, but PyTorch reports that "
            "CUDA is not available. Refusing to fall back to CPU silently."
            + hint
        )

    print("CUDA GPU उपलब्ध नहीं है; CPU इस्तेमाल होगा।", flush=True)
    return "cpu"


def prepare_engine(
    requested_device: str,
    rebuild_engine: bool = False,
) -> tuple[str, Path]:
    device = resolve_device(requested_device)

    # Once CUDA has been selected, never silently downgrade a failed CUDA
    # build to the CPU engine. Users can still request --device cpu explicitly.
    exe = (
        ensure_engine(device, rebuild=True)
        if rebuild_engine
        else ensure_engine(device)
    )
    return device, exe


TARGET_REF_SAMPLE_RATE = 16000


def _is_valid_pcm16_wav(path: Path) -> bool:
    try:
        with wave.open(str(path), "rb") as audio_file:
            return (
                audio_file.getcomptype() == "NONE"
                and audio_file.getsampwidth() == 2
                and audio_file.getframerate() >= 16000
                and audio_file.getnframes() > 0
            )
    except (OSError, wave.Error, EOFError):
        return False


def _wav_needs_ref_tuning(path: Path) -> bool:
    """Return True if a readable PCM WAV is not yet 16 kHz mono."""
    try:
        with wave.open(str(path), "rb") as audio_file:
            return (
                audio_file.getcomptype() != "NONE"
                or audio_file.getsampwidth() != 2
                or audio_file.getnchannels() != 1
                or audio_file.getframerate() != TARGET_REF_SAMPLE_RATE
            )
    except (OSError, wave.Error, EOFError):
        return False


def _resample_bandlimited(
    samples: list[float],
    src_sr: int,
    dst_sr: int = TARGET_REF_SAMPLE_RATE,
) -> list[float]:
    """Resample mono audio cleanly with a Blackman-windowed sinc lowpass FIR."""
    if not samples or src_sr <= 0 or dst_sr <= 0 or src_sr == dst_sr:
        return samples

    n_in = len(samples)
    n_out = max(1, int(round(n_in * dst_sr / src_sr)))
    ratio = src_sr / dst_sr
    cutoff = min(0.92, 0.92 * dst_sr / src_sr) if dst_sr < src_sr else 0.92
    half_width = 16
    scale = cutoff

    out: list[float] = []
    for i in range(n_out):
        center = i * ratio
        j_start = max(0, int(math.floor(center - half_width)))
        j_end = min(n_in - 1, int(math.ceil(center + half_width)))
        acc = 0.0
        w_sum = 0.0
        for j in range(j_start, j_end + 1):
            dx = center - j
            u = dx / half_width
            if abs(u) > 1.0:
                continue
            sinc = (
                1.0
                if abs(dx) < 1e-8
                else math.sin(math.pi * cutoff * dx) / (math.pi * cutoff * dx)
            )
            win = (
                0.42
                + 0.50 * math.cos(math.pi * u)
                + 0.08 * math.cos(2.0 * math.pi * u)
            )
            w = sinc * win * scale
            acc += samples[j] * w
            w_sum += w
        out.append(acc / w_sum if w_sum > 1e-9 else 0.0)
    return out


def _trim_silence_edges(
    samples: list[float],
    sample_rate: int,
    threshold: float = 0.012,
    pad_ms: float = 25.0,
) -> list[float]:
    """Trim leading and trailing silence while preserving small speech margins."""
    if not samples:
        return samples
    peak = max(abs(x) for x in samples)
    gate = max(threshold, peak * 0.025)
    active = [idx for idx, x in enumerate(samples) if abs(x) >= gate]
    if not active:
        return samples
    pad = max(0, int(sample_rate * pad_ms / 1000.0))
    start = max(0, active[0] - pad)
    end = min(len(samples), active[-1] + 1 + pad)
    return samples[start:end] if end > start else samples


def normalize_pcm16_wav(
    wav_path: Path,
    target_dbfs: float = -20.0,
    max_gain_db: float = 24.0,
    target_sr: int = TARGET_REF_SAMPLE_RATE,
) -> Path:
    """
    Tune a 16-bit PCM WAV cleanly for VoxCPM2 AudioVAE (16 kHz) without distorting timbre:
    - Downmix stereo/multi-channel audio to mono
    - Remove DC offset
    - Trim leading/trailing silence so prompt/reference edges stay clean
    - Resample cleanly with anti-aliasing to 16,000 Hz
    - Normalize loudness toward target_dbfs with smooth peak limiting
    """
    with wave.open(str(wav_path), "rb") as audio_file:
        if audio_file.getcomptype() != "NONE" or audio_file.getsampwidth() != 2:
            raise RuntimeError(f"WAV normalization requires 16-bit PCM: {wav_path}")
        channels = audio_file.getnchannels()
        sample_rate = audio_file.getframerate()
        n_frames = audio_file.getnframes()
        raw = audio_file.readframes(n_frames)

    if channels <= 0 or sample_rate <= 0 or n_frames <= 0:
        raise RuntimeError(f"Invalid WAV parameters in {wav_path}")

    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()

    if channels == 1:
        floats = [s / 32768.0 for s in samples]
    else:
        floats = []
        for idx in range(0, len(samples) - (len(samples) % channels), channels):
            total = 0.0
            for ch in range(channels):
                total += samples[idx + ch]
            floats.append((total / channels) / 32768.0)

    if not floats:
        raise RuntimeError(f"Audio file has no samples: {wav_path}")

    mean = sum(floats) / len(floats)
    centered = [x - mean for x in floats]
    if target_sr > 0 and sample_rate != target_sr:
        centered = _resample_bandlimited(centered, sample_rate, target_sr)
        out_sr = target_sr
    else:
        out_sr = sample_rate
    centered = _trim_silence_edges(centered, out_sr)
    rms = math.sqrt(sum(x * x for x in centered) / len(centered))

    if rms > 1e-6:
        target_rms = 10.0 ** (target_dbfs / 20.0)
        max_gain = 10.0 ** (max_gain_db / 20.0)
        gain = min(target_rms / rms, max_gain)
    else:
        gain = 1.0

    knee = 0.85
    headroom = 0.91 - knee
    out = array.array("h")
    for x in centered:
        y = x * gain
        ay = abs(y)
        if ay > knee:
            sign = 1.0 if y >= 0 else -1.0
            y = sign * (knee + headroom * math.tanh((ay - knee) / headroom))
        out.append(max(-32767, min(32767, int(round(y * 32767.0)))))

    if sys.byteorder != "little":
        out.byteswap()

    tmp_wav = wav_path.with_name(wav_path.name + ".norm.tmp")
    with wave.open(str(tmp_wav), "wb") as out_file:
        out_file.setnchannels(1)
        out_file.setsampwidth(2)
        out_file.setframerate(out_sr)
        out_file.writeframes(out.tobytes())
    tmp_wav.replace(wav_path)
    return wav_path


def prepare_custom_voice_wav(
    src_path: Path,
    dest_wav: Path = CUSTOM_VOICE_AUDIO,
) -> Path:
    """Convert to 16 kHz mono 16-bit PCM WAV, trim silence edges, and normalize."""
    source = src_path.expanduser().resolve()
    if not source.is_file() or source.stat().st_size == 0:
        raise RuntimeError(f"चुनी गई वॉइस फ़ाइल नहीं मिली या खाली है: {src_path}")

    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        tmp_ff = dest_wav.with_name(dest_wav.name + ".ff.tmp.wav")
        res = subprocess.run(
            [
                ffmpeg_bin, "-y", "-i", str(source),
                "-ac", "1", "-ar", str(TARGET_REF_SAMPLE_RATE), "-sample_fmt", "s16",
                str(tmp_ff),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode == 0 and tmp_ff.is_file() and _is_valid_pcm16_wav(tmp_ff):
            tmp_ff.replace(dest_wav)
            return normalize_pcm16_wav(dest_wav, target_sr=TARGET_REF_SAMPLE_RATE)
        tmp_ff.unlink(missing_ok=True)
        if source.suffix.lower() != ".wav" or not _is_valid_pcm16_wav(source):
            raise RuntimeError(f"वॉइस फ़ाइल को WAV में बदला नहीं जा सका: {res.stderr.strip()}")

    if source.suffix.lower() == ".wav" and _is_valid_pcm16_wav(source):
        if source != dest_wav.resolve():
            shutil.copy2(source, dest_wav)
        return normalize_pcm16_wav(dest_wav, target_sr=TARGET_REF_SAMPLE_RATE)

    raise RuntimeError(
        "अपलोड की गई फ़ाइल 16-bit PCM WAV नहीं है और ffmpeg उपलब्ध नहीं है। "
        "कृपया .wav (16-bit PCM) फ़ाइल अपलोड करें।"
    )


def _has_gui_display() -> bool:
    if sys.platform.startswith("win") or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def open_voice_upload_dialog() -> tuple[Path | None, str | None]:
    """Open a desktop popup window (with browse and drag-and-drop when available)."""
    if not _has_gui_display():
        return None, None

    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None, None

    selected_path: list[Path | None] = [None]
    selected_text: list[str | None] = [None]

    try:
        try:
            from tkinterdnd2 import DND_FILES, TkinterDnD  # type: ignore[import-not-found]
            root = TkinterDnD.Tk()
            has_dnd = True
        except Exception:
            root = tk.Tk()
            DND_FILES = None
            has_dnd = False

        root.title("VoxCPM2 — Upload Mandatory Reference Voice")
        root.geometry("640x430")
        root.resizable(False, False)

        path_var = tk.StringVar()

        tk.Label(
            root,
            text=(
                "आगे बढ़ने के लिए अपनी आवाज़ रिकॉर्ड करके अपलोड करें "
                "(साफ़ शांत कमरा + एक ही पिच बनाए रखें):"
            ),
            font=("Sans", 9, "bold"),
            pady=6,
        ).pack()
        tk.Label(
            root,
            text=get_recording_prompt_with_cues(),
            wraplength=600,
            justify="left",
            bg="#f8fafc",
            fg="#0f172a",
            relief="solid",
            bd=1,
            padx=8,
            pady=6,
        ).pack(padx=20, fill="x")

        tk.Label(
            root,
            text="अब अपनी रिकॉर्ड की गई फ़ाइल (.wav / .mp3 / .m4a) चुनें या यहाँ Drag & Drop करें:",
            font=("Sans", 9, "bold"),
            pady=6,
        ).pack()

        drop_frame = tk.Frame(root, relief="groove", bd=2, padx=10, pady=10)
        drop_frame.pack(fill="x", padx=20)

        drop_hint = (
            "यहाँ ऑडियो फ़ाइल Drag & Drop करें या नीचे Browse दबाएँ"
            if has_dnd
            else "नीचे Browse से ऑडियो फ़ाइल चुनें या फ़ाइल पाथ पेस्ट करें"
        )
        drop_label = tk.Label(drop_frame, text=drop_hint, fg="#1d4ed8", pady=8)
        drop_label.pack()

        path_entry = tk.Entry(drop_frame, textvariable=path_var, width=58)
        path_entry.pack(pady=4)

        def browse() -> None:
            chosen = filedialog.askopenfilename(
                title="Select Reference Voice Audio",
                filetypes=[
                    ("Audio files", "*.wav *.mp3 *.m4a *.ogg *.flac"),
                    ("All files", "*.*"),
                ],
            )
            if chosen:
                path_var.set(chosen)

        tk.Button(drop_frame, text="Browse Audio File...", command=browse).pack(pady=4)

        if has_dnd and DND_FILES is not None:
            def on_drop(event: object) -> None:
                raw = str(getattr(event, "data", "")).strip()
                if raw.startswith("{") and raw.endswith("}"):
                    raw = raw[1:-1]
                path_var.set(raw)

            for widget in (drop_frame, drop_label, path_entry):
                widget.drop_target_register(DND_FILES)  # type: ignore[attr-defined]
                widget.dnd_bind("<<Drop>>", on_drop)  # type: ignore[attr-defined]

        btn_frame = tk.Frame(root, pady=14)
        btn_frame.pack()

        def confirm() -> None:
            raw = path_var.get().strip()
            if raw:
                selected_path[0] = Path(raw)
                selected_text[0] = None
            root.destroy()

        def cancel() -> None:
            selected_path[0] = None
            selected_text[0] = None
            root.destroy()

        tk.Button(btn_frame, text="Use This Voice", command=confirm, bg="#2563eb", fg="white", padx=12).pack(side="left", padx=8)
        tk.Button(btn_frame, text="Cancel", command=cancel, padx=12).pack(side="left", padx=8)

        root.mainloop()
    except Exception:
        return None, None

    return selected_path[0], selected_text[0]


def _in_notebook_kernel() -> bool:
    """Return True when running directly inside an active Jupyter/Kaggle IPython kernel."""
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and hasattr(ip, "kernel")
    except Exception:
        return False


def _extract_uploaded_audio(val: object) -> tuple[str, bytes] | None:
    """Extract (filename, raw_bytes) from ipywidgets v7 dict or v8 tuple/list FileUpload.value."""
    if not val:
        return None
    if isinstance(val, dict):
        name, info = next(iter(val.items()))
        raw = info["content"]
        return str(name), (raw.tobytes() if isinstance(raw, memoryview) else bytes(raw))
    if isinstance(val, (tuple, list)) and len(val) > 0:
        first = val[0]
        name = str(first["name"])
        raw = first["content"]
        return name, (raw.tobytes() if isinstance(raw, memoryview) else bytes(raw))
    return None


def _spinner_html(message: str, state: str = "loading") -> str:
    import html as _html
    escaped = _html.escape(message)
    if state == "loading":
        return (
            "<style>"
            "@keyframes voxcpm2-spin{0%{transform:rotate(0deg)}100%{transform:rotate(360deg)}}"
            ".voxcpm2-spinner{display:inline-block;width:18px;height:18px;border:3px solid #bfdbfe;"
            "border-top:3px solid #2563eb;border-radius:50%;animation:voxcpm2-spin 0.8s linear infinite;"
            "vertical-align:middle;margin-right:8px;}"
            "</style>"
            "<div style='padding:10px 12px;border-radius:6px;background:#eff6ff;color:#1e3a8a;"
            "border:1px solid #93c5fd;font-weight:600;'>"
            f"<span class='voxcpm2-spinner'></span>{escaped}</div>"
        )
    if state == "success":
        return (
            "<div style='padding:10px 12px;border-radius:6px;background:#f0fdf4;color:#166534;"
            f"border:1px solid #86efac;font-weight:600;'>✓ {escaped}</div>"
        )
    return (
        "<div style='padding:10px 12px;border-radius:6px;background:#fef2f2;color:#991b1b;"
        f"border:1px solid #fecaca;font-weight:600;'>✗ {escaped}</div>"
    )


def kaggle_voice_uploader(blocking: bool = False) -> bool:
    """
    Display the mandatory Drag-and-Drop reference voice uploader in Kaggle/Jupyter.
    There is no bundled default voice: the user must upload a clean recording of
    `default.txt` (or continue with a previously uploaded `custom_voice.wav`).
    """
    try:
        import ipywidgets as widgets  # type: ignore[import-not-found]
        from IPython.display import display
    except ImportError as exc:
        raise RuntimeError(
            "Notebook drag-and-drop uploader requires ipywidgets and IPython."
        ) from exc

    import html as _html

    done_state: dict[str, bool] = {"finished": False, "use_custom": False}

    existing_custom = CUSTOM_VOICE_AUDIO.is_file()
    btn_keep = widgets.Button(
        description="Continue with Uploaded Voice",
        button_style="success",
        layout=widgets.Layout(
            width="260px",
            height="38px",
            display="inline-flex" if existing_custom else "none",
        ),
    )

    uploader = widgets.FileUpload(
        accept="audio/*,.wav,.mp3,.m4a,.ogg,.flac",
        multiple=False,
        description="Drop / Select Audio",
        layout=widgets.Layout(width="280px", height="40px"),
    )
    uploader.add_class("voxcpm2-upload-btn")

    status_widget = widgets.HTML(value="")
    cues_escaped = _html.escape(get_recording_prompt_with_cues())

    upload_panel = widgets.VBox(
        [
            widgets.HTML(
                "<div style='padding:12px 14px;border:1px solid #cbd5e1;border-radius:8px;"
                "background:#f8fafc;color:#0f172a;margin:8px 0;line-height:1.55;font-family:sans-serif;'>"
                "<strong>अनिवार्य रेफ़रेंस वॉइस रिकॉर्डिंग निर्देश:</strong><br/>"
                "<ul style='margin:6px 0 10px 18px;padding:0;font-size:13px;'>"
                "<li><b>साफ़ व शांत कमरा (Clean Room):</b> बैकग्राउंड में पंखे, ट्रैफिक, संगीत या कोई बाहरी शोर बिल्कुल न हो।</li>"
                "<li><b>एक ही पिच बनाए रखें (Consistent Pitch):</b> शुरुआत से अंत तक आवाज़ की पिच, वॉल्यूम और गति स्थिर रखें ताकि जनरेशन के समय आवाज़ बीच-बीच में अपने-आप न बदले।</li>"
                "<li><b>टैग्स गाइड:</b> कोष्ठक <code>[...]</code> में लिखे भाव केवल आपके अंदाज़ के लिए हैं (जैसे हल्की हँसी/आह <code>[light laugh / sigh]</code>, ज़ोर <code>[emphasis]</code>, स्थिर टोन <code>[steady pitch]</code>) — <b>टैग्स मुँह से मत बोलें</b>, सिर्फ़ हिंदी वाक्य बोलें।</li>"
                "</ul>"
                "<strong>नीचे दिए गए <code>default.txt</code> के ठीक यही वाक्य रिकॉर्ड करें:</strong><br/>"
                f"<div style='margin-top:6px;background:#ffffff;padding:10px 12px;border-left:4px solid #2563eb;font-size:14.5px;'>{cues_escaped}</div>"
                "</div>"
                "<div style='padding:10px 12px;border:2px dashed #2563eb;border-radius:8px;"
                "background:#eff6ff;color:#1e3a8a;margin-bottom:8px;font-family:sans-serif;'>"
                "रिकॉर्डिंग तैयार होने पर अपनी ऑडियो फ़ाइल (<b>.wav / .mp3 / .m4a</b>) को नीचे बटन पर "
                "<b>Drag &amp; Drop</b> करें या क्लिक करके चुनें (इसके बिना आगे जनरेशन शुरू नहीं होगी):"
                "</div>"
            ),
            uploader,
        ],
        layout=widgets.Layout(display="flex"),
    )

    js_hook = widgets.HTML(
        "<div id='voxcpm2-js-status'></div>"
        "<script>"
        "(function(){"
        "  function showSpin(fname){"
        "    var host = document.getElementById('voxcpm2-js-status');"
        "    if(!host) return;"
        "    host.innerHTML = \"<style>@keyframes voxcpm2-spin{0%{transform:rotate(0deg)}100%{transform:rotate(360deg)}}</style>"
        "<div style='margin-top:8px;padding:10px 12px;border-radius:6px;background:#eff6ff;color:#1e3a8a;border:1px solid #93c5fd;font-weight:600;'>"
        "<span style='display:inline-block;width:18px;height:18px;border:3px solid #bfdbfe;border-top:3px solid #2563eb;border-radius:50%;animation:voxcpm2-spin 0.8s linear infinite;vertical-align:middle;margin-right:8px;'></span>"
        "वॉइस अपलोड हो रही है (\" + String(fname).replace(/[<>&\\\"']/g, '') + \")... कृपया प्रतीक्षा करें।</div>\";"
        "  }"
        "  function attach(){"
        "    document.querySelectorAll('.voxcpm2-upload-btn input[type=file]').forEach(function(inp){"
        "      if(inp.dataset.voxBound) return;"
        "      inp.dataset.voxBound='1';"
        "      inp.addEventListener('change', function(){"
        "        if(inp.files && inp.files.length > 0){ showSpin(inp.files[0].name); }"
        "      });"
        "    });"
        "    document.querySelectorAll('.voxcpm2-upload-btn').forEach(function(btn){"
        "      if(btn.dataset.voxDropBound) return;"
        "      btn.dataset.voxDropBound='1';"
        "      btn.addEventListener('drop', function(ev){"
        "        var f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];"
        "        if(f){ showSpin(f.name); }"
        "      });"
        "    });"
        "  }"
        "  attach();"
        "  setTimeout(attach, 400);"
        "  setTimeout(attach, 1200);"
        "})();"
        "</script>"
    )

    def clear_js_banner() -> None:
        js_hook.value = ""

    def on_keep_uploaded(_btn: object) -> None:
        clear_js_banner()
        status_widget.value = _spinner_html(
            f"पहले से अपलोड की गई वॉइस ({CUSTOM_VOICE_AUDIO.name}) चुनी गई — जनरेशन शुरू हो रही है...",
            "success",
        )
        done_state["use_custom"] = True
        done_state["finished"] = True

    def on_upload(_change: dict[str, object]) -> None:
        extracted = _extract_uploaded_audio(uploader.value)
        if not extracted:
            return
        name, raw_bytes = extracted
        clear_js_banner()
        status_widget.value = _spinner_html(
            f"फ़ाइल मिली ({name}) — मोनो/नॉर्मलाइज़ और ट्यून की जा रही है...",
            "loading",
        )
        suffix = Path(name).suffix or ".wav"
        tmp_src = BASE_DIR / f".uploaded_voice_tmp{suffix}"
        try:
            tmp_src.write_bytes(raw_bytes)
            prepare_custom_voice_wav(tmp_src, CUSTOM_VOICE_AUDIO)
            CUSTOM_VOICE_TEXT.unlink(missing_ok=True)
            status_widget.value = _spinner_html(
                f"वॉइस अपलोड और ट्यून हो गई ({name} -> {CUSTOM_VOICE_AUDIO.name})! अब जनरेशन शुरू हो रही है...",
                "success",
            )
            done_state["use_custom"] = True
            done_state["finished"] = True
        except Exception as exc:
            status_widget.value = _spinner_html(f"अपलोड एरर: {exc}", "error")
        finally:
            tmp_src.unlink(missing_ok=True)
            try:
                uploader.value = ()
            except Exception:
                try:
                    uploader.value.clear()  # type: ignore[attr-defined]
                except Exception:
                    pass

    btn_keep.on_click(on_keep_uploaded)
    uploader.observe(on_upload, names="value")

    buttons_row = widgets.HBox([btn_keep])
    header = widgets.HTML(
        "<div style='font-family:sans-serif;margin:6px 0;'>"
        "<h4 style='margin:0 0 4px 0;'>Step: Upload Your Reference Voice (Required)</h4>"
        "<span style='color:#475569;font-size:13px;'>"
        "इस प्रोजेक्ट में कोई डिफ़ॉल्ट वॉइस नहीं है — आगे बढ़ने के लिए अपनी आवाज़ रिकॉर्ड करके अपलोड करें।"
        "</span></div>"
    )
    display(header, buttons_row, upload_panel, js_hook, status_widget)

    if not blocking:
        return CUSTOM_VOICE_AUDIO.is_file()

    try:
        from jupyter_ui_poll import ui_events  # type: ignore[import-not-found]
        with ui_events() as poll:
            while not done_state["finished"]:
                poll(10)
                time.sleep(0.05)
    except ImportError:
        from IPython import get_ipython
        ip = get_ipython()
        kernel = getattr(ip, "kernel", None) if ip is not None else None
        if kernel is None or not hasattr(kernel, "do_one_iteration"):
            raise RuntimeError(
                "Interactive widget polling requires `jupyter-ui-poll`. "
                "Run with `--reinstall-requirements`."
            )
        while not done_state["finished"]:
            kernel.do_one_iteration()
            time.sleep(0.05)

    time.sleep(0.35)
    return done_state["use_custom"]


def _extract_tk_or_path_prompt() -> None:
    """Placeholder removed — kept for backwards signature notes."""


def resolve_voice_selection(
    args: argparse.Namespace,
    stream: TextIO | None = None,
) -> tuple[bool, Path | None, Path | None, str | None]:
    """
    Resolve which reference voice to use:
    1. Explicit CLI flags (--ref / --prompt-wav / --prompt-text)
    2. Uploaded custom_voice.wav paired strictly with default.txt
    Note: No default reference WAV is bundled; uploading a reference voice is required.
    """
    if args.ref is not None or args.prompt_wav is not None or args.prompt_text is not None:
        use_default = False
        prompt_wav = args.prompt_wav.resolve() if args.prompt_wav else None
        prompt_text = args.prompt_text
        ref_audio = args.ref.resolve() if args.ref else None
        return use_default, ref_audio, prompt_wav, prompt_text

    if not DEFAULT_PROMPT_TEXT.is_file():
        raise RuntimeError(
            f"रेफ़रेंस टेक्स्ट फ़ाइल {DEFAULT_PROMPT_TEXT} नहीं मिली।"
        )
    default_txt = DEFAULT_PROMPT_TEXT.read_text(encoding="utf-8-sig").strip()
    if not default_txt:
        raise RuntimeError(
            f"रेफ़रेंस टेक्स्ट फ़ाइल {DEFAULT_PROMPT_TEXT} खाली है।"
        )

    def _pair_custom_with_default_txt(wav_path: Path) -> tuple[bool, Path | None, Path | None, str | None]:
        CUSTOM_VOICE_TEXT.unlink(missing_ok=True)
        if _wav_needs_ref_tuning(wav_path):
            wav_path = prepare_custom_voice_wav(wav_path, wav_path)
        print(
            f"  [✓] रेफ़रेंस वॉइस ({wav_path.name}) को Reference-Isolation (-r) मोड से लॉक किया जा रहा है।",
            flush=True,
        )
        return False, wav_path.resolve(), None, None

    def _print_recording_guide() -> None:
        print(
            "\n==================== अनिवार्य रेफ़रेंस वॉइस निर्देश ====================\n"
            "कोई डिफ़ॉल्ट वॉइस शामिल नहीं है — आगे बढ़ने के लिए अपनी आवाज़ रिकॉर्ड करके अपलोड करें:\n"
            "  1. साफ़ व शांत कमरे में रिकॉर्ड करें (बैकग्राउंड में पंखा, शोर या संगीत बिल्कुल न हो)।\n"
            "  2. पूरी रिकॉर्डिंग में एक ही पिच, वॉल्यूम और गति बनाए रखें ताकि आवाज़ बीच में न बदले।\n"
            "  3. नीचे [...] में दिए गए भाव सिर्फ़ समझाने के लिए हैं (हल्की हँसी/ज़ोर/स्थिर टोन); "
            "[...] वाले शब्द मुँह से मत बोलें, केवल हिंदी वाक्य बोलें:\n\n"
            f"  {get_recording_prompt_with_cues()}\n"
            "==========================================================================",
            flush=True,
        )

    if stream is None and _in_notebook_kernel():
        used_custom = kaggle_voice_uploader(blocking=True)
        if not used_custom or not CUSTOM_VOICE_AUDIO.is_file():
            raise RuntimeError(
                "रेफ़रेंस वॉइस अपलोड नहीं हुई। आगे बढ़ने के लिए default.txt बोलते हुए "
                "अपनी वॉइस रिकॉर्डिंग अपलोड करना अनिवार्य है।"
            )
        return _pair_custom_with_default_txt(CUSTOM_VOICE_AUDIO)

    if CUSTOM_VOICE_AUDIO.is_file():
        if args.non_interactive or not (sys.stdin.isatty() or stream is not None):
            return _pair_custom_with_default_txt(CUSTOM_VOICE_AUDIO)
        print(f"\nपहले से अपलोड की गई कस्टम वॉइस मिली: {CUSTOM_VOICE_AUDIO.name}", flush=True)
        ans = (
            input("क्या इसी कस्टम वॉइस को यूज़ करें? [Y/n]: ")
            if stream is None
            else stream.readline()
        ).strip().lower()
        if ans in ("", "y", "yes", "हाँ"):
            return _pair_custom_with_default_txt(CUSTOM_VOICE_AUDIO)
        CUSTOM_VOICE_AUDIO.unlink(missing_ok=True)
        CUSTOM_VOICE_TEXT.unlink(missing_ok=True)

    if not args.non_interactive and (sys.stdin.isatty() or stream is not None):
        _print_recording_guide()
        chosen_path, _ = open_voice_upload_dialog()
        if chosen_path is None:
            print(
                "\nअपनी रिकॉर्ड की गई ऑडियो फ़ाइल (.wav / .mp3 / .m4a) का पाथ पेस्ट करें "
                "(फ़ाइल देना अनिवार्य है):",
                flush=True,
            )
            raw_path = (
                input("Audio file path: ")
                if stream is None
                else stream.readline()
            ).strip().strip('"').strip("'")
            if raw_path:
                chosen_path = Path(raw_path)

        if chosen_path is None:
            raise RuntimeError(
                "रेफ़रेंस वॉइस नहीं दी गई। कोई डिफ़ॉल्ट वॉइस मौजूद नहीं है, "
                "इसलिए अपनी आवाज़ अपलोड करना ज़रूरी है।"
            )

        saved_wav = prepare_custom_voice_wav(chosen_path, CUSTOM_VOICE_AUDIO)
        return _pair_custom_with_default_txt(saved_wav)

    raise RuntimeError(
        "कोई डिफ़ॉल्ट रेफ़रेंस वॉइस उपलब्ध नहीं है। अपनी रिकॉर्डिंग देने के लिए:\n"
        "  • Kaggle/Jupyter में `%run run.py --non-interactive` चलाकर Drag & Drop अपलोडर से वॉइस दें, या\n"
        "  • `custom_voice.wav` (default.txt बोलते हुए रिकॉर्ड की गई) फ़ोल्डर में रखें, या\n"
        "  • `--prompt-wav my.wav --prompt-text \"...\"` / `--ref my.wav` पास करें।"
    )


def read_pasted_script(
    script_path: Path,
    stream: TextIO | None = None
) -> str:
    print(
        "\nपूरी हिंदी स्क्रिप्ट paste करें। कई पंक्तियाँ दे सकते हैं; "
        "समाप्त करने के लिए अलग पंक्ति में ### लिखकर Enter दबाएँ।",
        flush=True,
    )

    lines: list[str] = []

    while True:
        try:
            line = input() if stream is None else stream.readline()
        except EOFError:
            break

        if line == "":
            break

        line = line.rstrip("\r\n")

        if line.strip() == "###":
            break

        lines.append(line)

    script = "\n".join(lines).strip()

    if not script:
        raise RuntimeError(
            "स्क्रिप्ट खाली है। कम-से-कम एक हिंदी पंक्ति paste करें।"
        )

    if not re.search(r"[\u0900-\u097F]", script):
        raise RuntimeError(
            "स्क्रिप्ट में हिंदी (देवनागरी) टेक्स्ट नहीं मिला।"
        )

    try:
        script_path.write_text(
            script + "\n",
            encoding="utf-8"
        )
    except OSError as exc:
        raise RuntimeError(
            f"स्क्रिप्ट {script_path} में सेव नहीं हो सकी: {exc}"
        ) from exc

    return script


def http_get_json(url: str) -> object:
    req = request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/vnd.github+json",
        },
    )

    with request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path, max_attempts: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".part")

    print(f"\nडाउनलोड हो रहा है: {dest.name}", flush=True)
    print(f"स्रोत: {url}", flush=True)

    last_exc: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        req = request.Request(
            url,
            headers={"User-Agent": USER_AGENT}
        )

        try:
            with request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                chunk_size = 1024 * 1024

                with open(tmp_path, "wb") as f:
                    while True:
                        chunk = resp.read(chunk_size)

                        if not chunk:
                            break

                        f.write(chunk)
                        downloaded += len(chunk)

                        mb_done = downloaded / (1024 * 1024)

                        if total > 0:
                            mb_total = total / (1024 * 1024)
                            pct = (downloaded / total) * 100

                            print(
                                f"\r  प्रगति: {pct:5.1f}% "
                                f"({mb_done:.1f} / {mb_total:.1f} MB)",
                                end="",
                                flush=True,
                            )
                        else:
                            print(
                                f"\r  डाउनलोड: {mb_done:.1f} MB",
                                end="",
                                flush=True
                            )

            print(flush=True)

            if total > 0 and downloaded != total:
                raise RuntimeError(
                    f"अधूरा डाउनलोड ({downloaded} / {total} bytes)"
                )

            tmp_path.replace(dest)
            return

        except error.HTTPError as exc:
            tmp_path.unlink(missing_ok=True)
            if 400 <= exc.code < 500 and exc.code != 429:
                raise
            last_exc = exc

        except (
            error.URLError,
            TimeoutError,
            IncompleteRead,
            OSError,
            RuntimeError,
        ) as exc:
            tmp_path.unlink(missing_ok=True)
            last_exc = exc

        if attempt < max_attempts:
            wait_sec = attempt * 2
            print(
                f"  डाउनलोड प्रयास {attempt}/{max_attempts} असफल रहा "
                f"({last_exc}); {wait_sec}s में पुनः प्रयास...",
                flush=True,
            )
            time.sleep(wait_sec)

    assert last_exc is not None
    raise last_exc


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_resolved / member.filename).resolve()

            if (
                dest_resolved not in target.parents
                and target != dest_resolved
            ):
                raise RuntimeError(
                    f"असुरक्षित zip पाथ मिला: {member.filename}"
                )

        zf.extractall(dest_resolved)


def safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()

    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            target = (dest_resolved / member.name).resolve()

            if (
                dest_resolved not in target.parents
                and target != dest_resolved
            ):
                raise RuntimeError(
                    f"असुरक्षित tar पाथ मिला: {member.name}"
                )

        tf.extractall(dest_resolved)


def find_model_file(
    base_dir: Path,
    preferred: str,
    keyword: str
) -> Path | None:
    exact = base_dir / preferred

    if exact.is_file():
        return exact

    matches = sorted(
        (
            p for p in base_dir.glob("*.gguf")
            if p.is_file()
            and keyword.lower() in p.name.lower()
        ),
        key=lambda p: p.name.lower(),
    )

    return matches[0] if matches else None


def ensure_models(allow_download: bool) -> tuple[Path, Path]:
    base_lm = find_model_file(
        BASE_DIR,
        PREFERRED_BASELM,
        "baselm"
    )
    acoustic = find_model_file(
        BASE_DIR,
        PREFERRED_ACOUSTIC,
        "acoustic"
    )

    missing: list[tuple[str, str]] = []

    if base_lm is None:
        missing.append(("BaseLM", PREFERRED_BASELM))

    if acoustic is None:
        missing.append(("Acoustic", PREFERRED_ACOUSTIC))

    if missing:
        print(
            "ये मॉडल फ़ाइलें run.py वाले फ़ोल्डर में नहीं मिलीं:"
        )

        for label, fname in missing:
            print(f"  - {label}: {fname}")

        should_dl = allow_download

        if not should_dl and sys.stdin.isatty():
            ans = input(
                "\nक्या इन्हें Hugging Face से ऑटो-डाउनलोड करूँ? "
                "(~3.56 GB) [y/N]: "
            ).strip().lower()

            should_dl = ans in {"y", "yes", "हाँ"}

        if not should_dl:
            raise RuntimeError(
                "कृपया BaseLM और Acoustic .gguf फ़ाइलों को "
                "run.py वाले फ़ोल्डर में रखें "
                "(या --download-models फ्लैग के साथ चलाएँ)।"
            )

        for _, fname in missing:
            download_file(
                f"{HF_BASE_URL}/{fname}",
                BASE_DIR / fname
            )

        base_lm = find_model_file(
            BASE_DIR,
            PREFERRED_BASELM,
            "baselm"
        )
        acoustic = find_model_file(
            BASE_DIR,
            PREFERRED_ACOUSTIC,
            "acoustic"
        )

        if base_lm is None or acoustic is None:
            raise RuntimeError(
                "मॉडल डाउनलोड के बाद भी फ़ाइलें नहीं मिलीं।"
            )

    for label, path in (
        ("BaseLM", base_lm),
        ("Acoustic", acoustic)
    ):
        size = path.stat().st_size

        if size < MIN_MODEL_BYTES:
            raise RuntimeError(
                f"{label} फ़ाइल ({path.name}) बहुत छोटी है "
                f"({size} bytes)। "
                "शायद डाउनलोड अधूरा रह गया है—कृपया दोबारा डाउनलोड करें।"
            )

        with open(path, "rb") as model_file:
            magic = model_file.read(4)

        if magic != GGUF_MAGIC:
            raise RuntimeError(
                f"{label} फ़ाइल ({path.name}) मान्य GGUF फ़ाइल नहीं है "
                f"(header={magic!r})। कृपया इसे हटाकर दोबारा डाउनलोड करें।"
            )

    return base_lm, acoustic


def is_candidate_executable(path: Path) -> bool:
    if not path.is_file():
        return False

    if sys.platform.startswith("win"):
        return path.suffix.lower() == ".exe"

    return (
        path.suffix.lower() not in NON_EXE_SUFFIXES
        and os.access(path, os.X_OK)
    )


def find_engine_exe(
    base_dir: Path,
    device: str = "cpu"
) -> Path | None:
    exe_name = (
        "voxcpm2-cli.exe"
        if sys.platform.startswith("win")
        else "voxcpm2-cli"
    )

    build_dir_name = (
        "build-cuda"
        if device == "cuda"
        else "build"
    )

    direct_paths = [
        PREBUILT_DIR / (f"linux-{platform.machine().lower()}-{device}" if not sys.platform.startswith("win") else f"win-{device}") / exe_name,
        PREBUILT_DIR / device / exe_name,
        ENGINE_DIR / f"prebuilt-{device}" / exe_name,
        ENGINE_DIR / "src" / build_dir_name / "bin" / exe_name,
        ENGINE_DIR / "src" / build_dir_name / "bin" / "Release" / exe_name,
        ENGINE_DIR / exe_name,
        base_dir / exe_name,
    ]

    for p in direct_paths:
        if is_candidate_executable(p):
            return p

    if device == "cuda":
        return None

    search_roots = (
        [ENGINE_DIR, base_dir]
        if ENGINE_DIR.exists()
        else [base_dir]
    )

    seen: set[Path] = set()
    candidates: list[tuple[int, Path]] = []

    for root in search_roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames
                if d not in SKIP_DIRS
            ]

            for fname in filenames:
                low = fname.lower()

                if "voxcpm" not in low:
                    continue

                p = Path(dirpath) / fname
                rp = p.resolve()

                if (
                    rp in seen
                    or not is_candidate_executable(p)
                ):
                    continue

                seen.add(rp)
                score = 0

                if "voxcpm2-cli" in low:
                    score += 100
                elif "voxcpm2" in low:
                    score += 80

                if "cli" in low:
                    score += 20

                if ENGINE_DIR in p.parents:
                    score += 10

                candidates.append((score, p))

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: (-item[0], item[1].name.lower())
    )

    return candidates[0][1]


def score_release_asset(asset_name: str) -> int | None:
    low = asset_name.lower()
    is_win = sys.platform.startswith("win")
    is_mac = sys.platform == "darwin"
    machine = platform.machine().lower()
    is_arm = "arm" in machine or "aarch64" in machine

    supported_ext = (
        low.endswith(".zip")
        or low.endswith(".tar.gz")
        or low.endswith(".tgz")
        or (is_win and low.endswith(".exe"))
    )

    if not supported_ext:
        return None

    gpu_tokens = (
        "cuda", "cu11", "cu12", "cu13", "vulkan", "rocm", "hip",
        "sycl", "opencl", "android", "ios",
    )

    if any(tok in low for tok in gpu_tokens):
        return None

    if is_win:
        if any(
            tok in low
            for tok in (
                "linux", "ubuntu", "debian",
                "macos", "darwin", "osx", "metal"
            )
        ):
            return None

        if (
            not any(
                tok in low
                for tok in ("win", "windows", "msvc", "mingw")
            )
            and not low.endswith(".exe")
        ):
            return None

    elif is_mac:
        if any(
            tok in low
            for tok in ("win", "windows", "msvc", "linux", "ubuntu")
        ):
            return None

        if not any(
            tok in low
            for tok in ("mac", "macos", "darwin", "osx")
        ):
            return None

    else:
        if any(
            tok in low
            for tok in (
                "win", "windows", "msvc",
                "macos", "darwin", "osx"
            )
        ):
            return None

        if not any(
            tok in low
            for tok in ("linux", "ubuntu")
        ):
            return None

    if not is_arm and any(
        tok in low
        for tok in ("arm64", "aarch64")
    ):
        return None

    if is_arm and any(
        tok in low
        for tok in ("x86_64", "x64", "amd64", "win64")
    ):
        return None

    score = 10

    if "cpu" in low:
        score += 20

    if "avx2" in low:
        score += 10

    if (
        "x64" in low
        or "x86_64" in low
        or "amd64" in low
        or "win64" in low
    ):
        score += 8

    if "voxcpm" in low:
        score += 25

    if (
        low.endswith(".zip")
        or low.endswith(".tar.gz")
        or low.endswith(".tgz")
    ):
        score += 5

    return score


def try_download_release(engine_dir: Path) -> Path | None:
    api_url = (
        f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}"
        "/releases?per_page=10"
    )

    print(
        f"\nGitHub Releases पर तैयार CPU इंजन खोजा जा रहा है "
        f"({REPO_OWNER}/{REPO_NAME})...",
        flush=True
    )

    try:
        releases = http_get_json(api_url)

    except (
        error.URLError,
        error.HTTPError,
        TimeoutError,
        json.JSONDecodeError
    ) as exc:
        print(f"GitHub Releases चेक नहीं हो पाया: {exc}")
        return None

    if not isinstance(releases, list) or not releases:
        return None

    best_choice: tuple[int, str, str] | None = None

    for rel in releases:
        if not isinstance(rel, dict):
            continue

        is_pre = bool(rel.get("prerelease"))

        for asset in rel.get("assets") or []:
            name = str(asset.get("name") or "")
            url = str(asset.get("browser_download_url") or "")

            if not name or not url:
                continue

            score = score_release_asset(name)

            if score is None:
                continue

            if not is_pre:
                score += 5

            if (
                best_choice is None
                or score > best_choice[0]
            ):
                best_choice = (score, name, url)

    if best_choice is None:
        return None

    _, asset_name, download_url = best_choice

    engine_dir.mkdir(parents=True, exist_ok=True)
    archive_path = engine_dir / asset_name

    try:
        download_file(download_url, archive_path)
        low = asset_name.lower()

        if low.endswith(".zip"):
            safe_extract_zip(archive_path, engine_dir)
            archive_path.unlink(missing_ok=True)

        elif low.endswith(".tar.gz") or low.endswith(".tgz"):
            safe_extract_tar(archive_path, engine_dir)
            archive_path.unlink(missing_ok=True)

        elif not sys.platform.startswith("win"):
            archive_path.chmod(
                archive_path.stat().st_mode | 0o111
            )

    except Exception as exc:
        print(
            f"Release डाउनलोड/एक्सट्रैक्ट करने में दिक्कत आई: {exc}"
        )
        return None

    return find_engine_exe(BASE_DIR)


CUDA_DRIVER_FIX_MARKER = "VOXCPM2_CUDA_DRIVER_FIX"
VOXCPM2_LOCENC_CHUNK_FIX_MARKER = "VOXCPM2_LOCENC_CHUNK_FIX"
VOXCPM2_MINICPM_N_BATCH_FIX_MARKER = "VOXCPM2_MINICPM_N_BATCH_FIX"
VOXCPM2_QUANT_CXX20_FIX_MARKER = "VOXCPM2_QUANT_CXX20_FIX"
CUDA_DRIVER_FIX_BLOCK = """find_package(CUDAToolkit)

# VOXCPM2_CUDA_DRIVER_FIX
# Some CUDA installations (e.g. Kaggle T4) keep libcuda.so outside CMake's
# default search paths, so FindCUDAToolkit leaves CUDA::cuda_driver undefined.
if (CUDAToolkit_FOUND AND NOT TARGET CUDA::cuda_driver)
    find_library(VOXCPM2_CUDA_DRIVER_LIBRARY
        NAMES cuda
        PATHS
            /usr/local/nvidia/lib64
            /usr/local/cuda/lib64/stubs
            /usr/local/cuda/lib64
        NO_DEFAULT_PATH
    )
    if (NOT VOXCPM2_CUDA_DRIVER_LIBRARY)
        find_library(VOXCPM2_CUDA_DRIVER_LIBRARY NAMES cuda)
    endif()
    if (NOT VOXCPM2_CUDA_DRIVER_LIBRARY)
        message(FATAL_ERROR "CUDA driver library libcuda.so not found")
    endif()
    add_library(CUDA::cuda_driver UNKNOWN IMPORTED)
    set_target_properties(CUDA::cuda_driver PROPERTIES
        IMPORTED_LOCATION "${VOXCPM2_CUDA_DRIVER_LIBRARY}"
    )
endif()
"""


def _apply_text_patch(
    path: Path,
    backup_suffix: str,
    updated: str,
) -> None:
    backup = path.with_name(path.name + backup_suffix)
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(updated, encoding="utf-8")


def patch_engine_source(src_dir: Path) -> None:
    cmake_file = (
        src_dir / "ggml" / "src" / "ggml-cuda" / "CMakeLists.txt"
    )

    if cmake_file.is_file():
        text = cmake_file.read_text(encoding="utf-8")

        if (
            "CUDA::cuda_driver" in text
            and CUDA_DRIVER_FIX_MARKER not in text
            and "VOXCPM2_CUDA_DRIVER_LIBRARY" not in text
        ):
            anchor = "find_package(CUDAToolkit)\n"

            if anchor not in text:
                raise RuntimeError(
                    f"Compatibility patch failed for {cmake_file}: "
                    "expected 'find_package(CUDAToolkit)' anchor not found."
                )

            _apply_text_patch(
                cmake_file,
                ".before_voxcpm2_cuda_driver_fix.bak",
                text.replace(anchor, CUDA_DRIVER_FIX_BLOCK, 1),
            )

    # Upstream HEAD (410b7f1) explicitly instantiates get_key_or_arr for
    # std::array<uint32_t, LLAMA_MAX_LAYERS> and std::array<uint32_t, 512>.
    # LLAMA_MAX_LAYERS is 512, so GCC rejects the second as a duplicate.
    loader_file = src_dir / "src" / "llama-model-loader.cpp"

    if loader_file.is_file():
        loader_text = loader_file.read_text(encoding="utf-8")
        duplicate_line = (
            "    template bool llama_model_loader::get_key_or_arr"
            "<std::array<uint32_t, 512>>(enum llm_kv kid, "
            "std::array<uint32_t, 512> & result, uint32_t n, "
            "bool required);\n"
        )
        max_layers_line = (
            "    template bool llama_model_loader::get_key_or_arr"
            "<std::array<uint32_t, LLAMA_MAX_LAYERS>>(enum llm_kv kid, "
            "std::array<uint32_t, LLAMA_MAX_LAYERS> & result, "
            "uint32_t n, bool required);\n"
        )

        if duplicate_line in loader_text and max_layers_line in loader_text:
            _apply_text_patch(
                loader_file,
                ".before_voxcpm2_duplicate_instantiation_fix.bak",
                loader_text.replace(duplicate_line, "", 1),
            )

    # VoxCPM2Runtime::run_locenc_sequence() builds one ggml graph containing
    # one independent transformer pass per sequence position.  With a full
    # reference prompt plus a long Hindi chunk this exceeds kLargeGraphNodes
    # (262144) and aborts in ggml_visit_parents_graph.  Bound each graph to
    # kLocEncChunk positions; forward_sequence has no cross-position
    # interaction, so chunk results concatenate identically.
    runtime_file = (
        src_dir
        / "tools"
        / "omni"
        / "voxcpm2"
        / "voxcpm2_runtime.cpp"
    )

    if runtime_file.is_file():
        runtime_text = runtime_file.read_text(encoding="utf-8")
        locenc_original = '''std::vector<float> VoxCPM2Runtime::run_locenc_sequence(const std::vector<float> & feat, int seq_len) {
    GgmlContextGuard ctx_guard(kLargeGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        return {};
    }

    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, feat_dim(), patch_size(), seq_len);
    ggml_set_input(input);
    ggml_tensor * output = loc_enc.forward_sequence(ctx, input);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kLargeGraphNodes, false);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);

    BackendBufferGuard buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer.buffer) {
        return {};
    }

    ggml_backend_tensor_set(input, feat.data(), 0, feat.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return {};
    }
    return tensor_to_vector(output);
}'''
        locenc_fixed_v1 = '''        ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, fdim, psize, chunk_len);
        ggml_set_input(input);
        ggml_tensor * output = loc_enc.forward_sequence(ctx, input);'''
        locenc_fixed = '''std::vector<float> VoxCPM2Runtime::run_locenc_sequence(const std::vector<float> & feat, int seq_len) {
    // VOXCPM2_LOCENC_CHUNK_FIX
    // LocEncModel::forward_sequence unrolls one independent transformer pass
    // per sequence position.  With a full reference prompt plus long target
    // text, one graph exceeds kLargeGraphNodes (262144) and aborts in
    // ggml_visit_parents_graph.  Process bounded chunks; each chunk produces
    // the same per-position transformer result, so concatenated output is
    // numerically identical without overflowing the graph capacity.
    // Note: when chunk_len == 1, ggml_new_tensor_3d(..., 1) has ggml_n_dims == 2,
    // so call forward_patch(ctx, 2d_input) instead of forward_sequence().
    const int    fdim   = feat_dim();
    const int    psize  = patch_size();
    const int    hidden = loc_enc.config.transformer.hidden_size;
    const size_t stride = static_cast<size_t>(fdim) * static_cast<size_t>(psize);
    if (seq_len <= 0 || fdim <= 0 || psize <= 0 || hidden <= 0 ||
        feat.size() != static_cast<size_t>(seq_len) * stride) {
        fail("LocEnc sequence: invalid input shape");
        return {};
    }

    constexpr int kLocEncChunk = 32;
    std::vector<float> result(static_cast<size_t>(seq_len) * static_cast<size_t>(hidden), 0.0f);

    for (int start = 0; start < seq_len; start += kLocEncChunk) {
        const int chunk_len = std::min(kLocEncChunk, seq_len - start);
        GgmlContextGuard ctx_guard(kLargeGraphMem, true);
        ggml_context *   ctx = ctx_guard.get();
        if (!ctx) {
            return {};
        }

        ggml_tensor * input  = nullptr;
        ggml_tensor * output = nullptr;
        if (chunk_len == 1) {
            input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fdim, psize);
            ggml_set_input(input);
            output = loc_enc.forward_patch(ctx, input);
        } else {
            input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, fdim, psize, chunk_len);
            ggml_set_input(input);
            output = loc_enc.forward_sequence(ctx, input);
        }

        ggml_cgraph * graph = ggml_new_graph_custom(ctx, kLargeGraphNodes, false);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);

        BackendBufferGuard buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
        if (!buffer.buffer) {
            return {};
        }

        ggml_backend_tensor_set(input, feat.data() + static_cast<size_t>(start) * stride, 0,
                                static_cast<size_t>(chunk_len) * stride * sizeof(float));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            return {};
        }

        std::vector<float> chunk_out = tensor_to_vector(output);
        const size_t       chunk_elems = static_cast<size_t>(chunk_len) * static_cast<size_t>(hidden);
        if (chunk_out.size() != chunk_elems) {
            return {};
        }
        std::copy(chunk_out.begin(), chunk_out.end(),
                  result.begin() + static_cast<size_t>(start) * static_cast<size_t>(hidden));
    }

    return result;
}'''
        locenc_fixed_v2_tail = '''        ggml_tensor * input  = nullptr;
        ggml_tensor * output = nullptr;
        if (chunk_len == 1) {
            input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fdim, psize);
            ggml_set_input(input);
            output = loc_enc.forward_patch(ctx, input);
        } else {
            input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, fdim, psize, chunk_len);
            ggml_set_input(input);
            output = loc_enc.forward_sequence(ctx, input);
        }'''

        if (
            VOXCPM2_LOCENC_CHUNK_FIX_MARKER not in runtime_text
            and "kLocEncChunk" not in runtime_text
        ):
            if locenc_original not in runtime_text:
                raise RuntimeError(
                    f"Compatibility patch failed for {runtime_file}: "
                    "run_locenc_sequence() changed upstream."
                )

            _apply_text_patch(
                runtime_file,
                ".before_voxcpm2_locenc_chunk_fix.bak",
                runtime_text.replace(locenc_original, locenc_fixed, 1),
            )
        elif locenc_fixed_v1 in runtime_text and "loc_enc.forward_patch(ctx, input)" not in runtime_text:
            _apply_text_patch(
                runtime_file,
                ".before_voxcpm2_locenc_single_patch_fix.bak",
                runtime_text.replace(locenc_fixed_v1, locenc_fixed_v2_tail, 1),
            )

    # Continuation prefill feeds prompt text + target chunk tokens + every
    # reference-audio prompt frame in a single llama_decode() call.  The
    # default n_batch=1024 aborts (GGML_ASSERT(n_tokens_all <= cparams.n_batch))
    # on longer chunks.  MiniCPM still processes 512-token ubatches, so a
    # larger decode batch limit does not enlarge the Compute graph.
    llm_file = (
        src_dir / "tools" / "omni" / "voxcpm2" / "voxcpm2_llm.cpp"
    )

    if llm_file.is_file():
        llm_text = llm_file.read_text(encoding="utf-8")
        n_batch_original = "    cparams_local.n_batch     = 1024;\n"
        n_batch_fixed = (
            "    // VOXCPM2_MINICPM_N_BATCH_FIX\n"
            "    // Continuation prefill (prompt text + target + prompt audio\n"
            "    // frames) can exceed 1024 tokens in a single llama_decode().\n"
            "    // Keep the 512-token ubatch graph size while lifting the batch\n"
            "    // admission limit so long target chunks do not abort.\n"
            "    cparams_local.n_batch     = 4096;\n"
        )

        if (
            VOXCPM2_MINICPM_N_BATCH_FIX_MARKER not in llm_text
            and "cparams_local.n_batch     = 4096;" not in llm_text
        ):
            if n_batch_original not in llm_text:
                raise RuntimeError(
                    f"Compatibility patch failed for {llm_file}: "
                    "expected cparams_local.n_batch = 1024 not found."
                )

            _apply_text_patch(
                llm_file,
                ".before_voxcpm2_minicpm_n_batch_fix.bak",
                llm_text.replace(n_batch_original, n_batch_fixed, 1),
            )

    # Upstream src/llama-quant.cpp names a local variable `requires`, which is
    # a reserved keyword under C++20 (default on GCC 16+ / modern toolchains).
    quant_file = src_dir / "src" / "llama-quant.cpp"

    if quant_file.is_file():
        quant_text = quant_file.read_text(encoding="utf-8")
        quant_original = (
            '            static const char * requires[] = { "moe.expert_major_packed_v1" };\n'
            '            gguf_set_arr_str(ctx_outs[0].get(), "les.moe.requires", requires, 1);\n'
        )
        quant_fixed = (
            '            // VOXCPM2_QUANT_CXX20_FIX\n'
            '            static const char * les_requires[] = { "moe.expert_major_packed_v1" };\n'
            '            gguf_set_arr_str(ctx_outs[0].get(), "les.moe.requires", les_requires, 1);\n'
        )

        if (
            VOXCPM2_QUANT_CXX20_FIX_MARKER not in quant_text
            and quant_original in quant_text
        ):
            _apply_text_patch(
                quant_file,
                ".before_voxcpm2_quant_cxx20_fix.bak",
                quant_text.replace(quant_original, quant_fixed, 1),
            )


def cuda_architectures() -> str:
    """Pick real CUDA architectures for the local GPUs (T4 -> 75-real)."""
    override = os.environ.get("VOXCPM2_CUDA_ARCHITECTURES", "").strip()

    if override:
        return override

    try:
        import torch
        from torch import cuda

        if cuda.is_available():
            capabilities = sorted({
                tuple(cuda.get_device_capability(index))
                for index in range(cuda.device_count())
            })
            if capabilities:
                return ";".join(
                    f"{major}{minor}-real"
                    for major, minor in capabilities
                )
    except Exception:
        pass

    # This project's default cloud target is Kaggle GPU T4 (compute 7.5).
    return "75-real"


def find_cuda_compiler() -> Path | None:
    """Locate nvcc on PATH or standard CUDA toolkit directories."""
    exe_name = "nvcc.exe" if sys.platform.startswith("win") else "nvcc"
    on_path = shutil.which(exe_name)
    if on_path:
        return Path(on_path)

    candidate_bins: list[Path] = []
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        env_dir = os.environ.get(env_var, "").strip()
        if env_dir:
            candidate_bins.append(Path(env_dir) / "bin" / exe_name)

    if not sys.platform.startswith("win"):
        candidate_bins.append(Path("/usr/local/cuda/bin") / exe_name)
        candidate_bins.extend(
            sorted(Path("/usr/local").glob(f"cuda-*/bin/{exe_name}"), reverse=True)
        )

    for cand in candidate_bins:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    return None


def build_subprocess_env(
    extra_lib_dir: Path | None = None,
    nvcc_path: Path | None = None,
) -> dict[str, str]:
    """Build subprocess environment with CUDA compiler and runtime library paths."""
    env = os.environ.copy()

    if nvcc_path is not None:
        nvcc_dir = str(nvcc_path.parent)
        current_path = env.get("PATH", "")
        parts = [p for p in current_path.split(os.pathsep) if p]
        if nvcc_dir not in parts:
            env["PATH"] = (
                f"{nvcc_dir}{os.pathsep}{current_path}"
                if current_path
                else nvcc_dir
            )

    if not sys.platform.startswith("win") and sys.platform != "darwin":
        lib_dirs: list[str] = []
        candidates: list[Path | None] = [
            extra_lib_dir,
            Path("/usr/local/nvidia/lib64"),
            Path("/usr/local/cuda/lib64"),
            *sorted(Path("/usr/local").glob("cuda-12*/lib64"), reverse=True),
        ]
        try:
            nvidia_spec = importlib.util.find_spec("nvidia")
            if nvidia_spec and nvidia_spec.submodule_search_locations:
                for nv_root in nvidia_spec.submodule_search_locations:
                    for sub_lib in sorted(Path(nv_root).glob("*/lib")):
                        candidates.append(sub_lib)
        except Exception:
            pass

        for candidate in candidates:
            if candidate and candidate.is_dir():
                lib_dirs.append(str(candidate))
        existing = [
            p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p
        ]
        merged: list[str] = []
        for entry in [*lib_dirs, *existing]:
            if entry not in merged:
                merged.append(entry)
        if merged:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(merged)

    return env


def try_clone_and_build(
    engine_dir: Path,
    device: str = "cpu",
    rebuild: bool = False,
) -> Path:
    git_bin = shutil.which("git")
    cmake_bin = shutil.which("cmake")

    if not git_bin or not cmake_bin:
        raise RuntimeError(
            "प्री-बिल्ट CPU इंजन नहीं मिला, और ऑटो-बिल्ड के लिए "
            "Git व CMake दोनों ज़रूरी हैं।"
        )

    if not sys.platform.startswith("win") and not any(
        shutil.which(cc) for cc in ("c++", "g++", "clang++")
    ):
        raise RuntimeError(
            "C++ compiler (g++ / clang++) नहीं मिला; इंजन compile करने के लिए इसे install करें।"
        )

    nvcc_path: Path | None = None
    if device == "cuda":
        nvcc_path = find_cuda_compiler()
        if nvcc_path is None:
            raise RuntimeError(
                "CUDA Toolkit (nvcc) नहीं मिला। GPU इंजन compile करने के लिए "
                "CUDA Toolkit install करें या CPU मोड के लिए --device cpu चलाएँ।"
            )

    engine_dir.mkdir(parents=True, exist_ok=True)
    src_dir = engine_dir / "src"

    build_dir = src_dir / (
        "build-cuda"
        if device == "cuda"
        else "build"
    )

    if rebuild and build_dir.exists():
        print(f"साफ़ रीबिल्ड के लिए पुराना बिल्ड हटाया जा रहा है: {build_dir}", flush=True)
        shutil.rmtree(build_dir)

    if src_dir.exists() and not (src_dir / "CMakeLists.txt").is_file():
        print("अधूरा इंजन सोर्स फ़ोल्डर साफ़ किया जा रहा है...", flush=True)
        shutil.rmtree(src_dir)

    if not src_dir.exists():
        print(
            f"\nरिपो क्लोन हो रहा है: {REPO_URL}",
            flush=True
        )

        res = subprocess.run(
            [
                git_bin,
                "clone",
                "--depth",
                "1",
                REPO_URL,
                str(src_dir)
            ]
        )

        if res.returncode != 0:
            shutil.rmtree(src_dir, ignore_errors=True)
            raise RuntimeError("git clone फेल हो गया।")

    if (src_dir / ".gitmodules").is_file():
        sub_res = subprocess.run(
            [
                git_bin,
                "-C",
                str(src_dir),
                "submodule",
                "update",
                "--init",
                "--recursive",
                "--depth",
                "1"
            ]
        )
        if sub_res.returncode != 0:
            raise RuntimeError("git submodule update फेल हो गया।")

    patch_engine_source(src_dir)
    build_env = build_subprocess_env(nvcc_path=nvcc_path)

    configure_cmd = [
        cmake_bin,
        "-S", str(src_dir),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DGGML_CUDA={'ON' if device == 'cuda' else 'OFF'}",
    ]

    if device == "cuda":
        architectures = cuda_architectures()
        print(
            f"CUDA compiler: {nvcc_path} | architectures: {architectures}",
            flush=True,
        )
        configure_cmd.extend([
            f"-DCMAKE_CUDA_ARCHITECTURES={architectures}",
            f"-DCMAKE_CUDA_COMPILER={nvcc_path}",
        ])

    had_cached_cmake = (build_dir / "CMakeCache.txt").is_file()
    cfg = subprocess.run(configure_cmd, env=build_env)

    if cfg.returncode != 0 and had_cached_cmake:
        print("CMake configure दोबारा साफ़ cache के साथ चलाया जा रहा है...", flush=True)
        shutil.rmtree(build_dir, ignore_errors=True)
        cfg = subprocess.run(configure_cmd, env=build_env)

    if cfg.returncode != 0:
        raise RuntimeError(
            f"{device.upper()} इंजन के लिए CMake configure फेल हो गया।"
        )

    bld = subprocess.run(
        [
            cmake_bin,
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--target",
            CMAKE_TARGET,
            "--parallel",
            str(BUILD_JOBS),
        ],
        env=build_env,
    )

    if bld.returncode != 0:
        raise RuntimeError(
            f"{device.upper()} CMake build ({CMAKE_TARGET}) फेल हो गया।"
        )

    exe = find_engine_exe(BASE_DIR, device)

    if exe is None:
        raise RuntimeError(
            f"बिल्ड के बाद '{build_dir}' में {CMAKE_TARGET} नहीं मिला।"
        )

    return exe


def verify_engine_exe(exe: Path, device: str) -> bool:
    """Smoke-test voxcpm2-cli and verify required CUDA shared libraries."""
    if not is_candidate_executable(exe):
        return False

    if device == "cuda" and not sys.platform.startswith("win") and sys.platform != "darwin":
        has_cuda_lib = any(
            exe.parent.glob("libggml-cuda*.so*")
        )
        if not has_cuda_lib:
            return False

    env = build_subprocess_env(extra_lib_dir=exe.parent)
    try:
        proc = subprocess.run(
            [str(exe), "--help"],
            cwd=str(exe.parent),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return False

    output = (proc.stdout or "") + (proc.stderr or "")
    if "error while loading shared libraries" in output.lower():
        return False
    return "VoxCPM2 CLI" in output and proc.returncode in (0, 1)


def try_download_prebuilt_cuda_engine(engine_dir: Path) -> Path | None:
    """Fetch a prebuilt Linux x86_64 CUDA engine bundle from this repo's GitHub Releases."""
    if sys.platform != "linux":
        return None
    machine = platform.machine().lower()
    if machine not in ("x86_64", "amd64"):
        return None

    api_url = f"https://api.github.com/repos/{CLOUD_RELEASE_REPO}/releases?per_page=5"
    print(
        f"  प्री-कम्पाइल्ड CUDA इंजन चेक किया जा रहा है ({CLOUD_RELEASE_REPO})...",
        flush=True,
    )
    try:
        releases = http_get_json(api_url)
    except (error.URLError, error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"  प्री-कम्पाइल्ड रिलीज़ चेक नहीं हो पाया ({exc}); सोर्स से बिल्ड होगा।", flush=True)
        return None

    if not isinstance(releases, list) or not releases:
        return None

    download_url = ""
    asset_name = ""
    for rel in releases:
        if not isinstance(rel, dict):
            continue
        for asset in rel.get("assets") or []:
            name = str(asset.get("name") or "")
            url = str(asset.get("browser_download_url") or "")
            low = name.lower()
            if name == PREBUILT_CUDA_ASSET_NAME or (
                "cuda" in low and "linux" in low and ("x86_64" in low or "amd64" in low)
                and (low.endswith(".tar.gz") or low.endswith(".tgz") or low.endswith(".zip"))
            ):
                asset_name = name
                download_url = url
                break
        if download_url:
            break

    if not download_url:
        return None

    dest_dir = engine_dir / "prebuilt-cuda"
    shutil.rmtree(dest_dir, ignore_errors=True)
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_path = dest_dir / asset_name

    try:
        download_file(download_url, archive_path)
        low = asset_name.lower()
        if low.endswith(".zip"):
            safe_extract_zip(archive_path, dest_dir)
        else:
            safe_extract_tar(archive_path, dest_dir)
        archive_path.unlink(missing_ok=True)

        exe = dest_dir / "voxcpm2-cli"
        if not exe.is_file():
            found = list(dest_dir.rglob("voxcpm2-cli"))
            exe = found[0] if found else exe
        if exe.is_file():
            exe.chmod(exe.stat().st_mode | 0o111)
        if verify_engine_exe(exe, "cuda"):
            return exe
    except Exception as exc:
        print(f"  प्री-कम्पाइल्ड CUDA इंजन वेरिफ़ाई नहीं हो पाया ({exc}); सोर्स से बिल्ड होगा।", flush=True)

    shutil.rmtree(dest_dir, ignore_errors=True)
    return None


def ensure_engine(device: str = "cpu", rebuild: bool = False) -> Path:
    if not rebuild:
        exe = find_engine_exe(BASE_DIR, device)
        if exe and verify_engine_exe(exe, device):
            print(f"  [✓] प्री-कम्पाइल्ड {device.upper()} इंजन मिला और वेरिफ़ाई हो गया: {exe}", flush=True)
            return exe
        if exe:
            print(f"  [!] मिला हुआ इंजन ({exe}) इस सिस्टम पर चल नहीं पाया; नया तैयार किया जा रहा है...", flush=True)

    if device == "cuda":
        if not rebuild:
            exe = try_download_prebuilt_cuda_engine(ENGINE_DIR)
            if exe:
                print(f"  [✓] प्री-कम्पाइल्ड CUDA इंजन तैयार और वेरिफ़ाई हो गया: {exe}", flush=True)
                return exe
        print(
            "\nCUDA इंजन सोर्स से बिल्ड हो रहा है "
            "(पहली बार में कुछ मिनट लग सकते हैं)...",
            flush=True
        )
        return try_clone_and_build(ENGINE_DIR, device, rebuild=rebuild)

    if not rebuild:
        exe = try_download_release(ENGINE_DIR)
        if exe and verify_engine_exe(exe, device):
            return exe

    return try_clone_and_build(ENGINE_DIR, device, rebuild=rebuild)


def parse_script_lines(
    raw_text: str
) -> list[tuple[str | None, str]]:
    """
    Use every non-empty, non-comment line from script.txt:
    - '(tag) text' -> mood='tag', speech='text'
    - '(tag)' alone -> applies to the very next speech line
    - plain text without leading '(tag)' -> passed verbatim
    """
    items: list[tuple[str | None, str]] = []

    only_tag_re = re.compile(r"^\s*\(([^)]+)\)\s*$")
    tag_and_text_re = re.compile(r"^\s*\(([^)]+)\)\s*(.+)$")

    pending_mood: str | None = None

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()

        if not line or line.startswith("#"):
            continue

        # Remove simple Markdown emphasis markers without changing spoken words.
        line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
        line = re.sub(r"__(.*?)__", r"\1", line)

        m_only = only_tag_re.match(line)

        if m_only:
            pending_mood = m_only.group(1).strip()
            continue

        m_both = tag_and_text_re.match(line)

        if m_both:
            mood = m_both.group(1).strip()
            speech = m_both.group(2).strip()

            if speech:
                items.append((mood, speech))

            pending_mood = None
            continue

        items.append((pending_mood, line))
        pending_mood = None

    if pending_mood is not None:
        print(
            f"चेतावनी: आख़िरी टैग '({pending_mood})' के बाद "
            "कोई टेक्स्ट नहीं मिला, इसलिए इसे छोड़ दिया गया।",
            flush=True,
        )

    return items


def _pack_units(units: list[str], max_chars: int) -> list[str]:
    packed: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        sep = 1 if buf else 0
        if buf and buf_len + sep + len(unit) > max_chars:
            packed.append(" ".join(buf))
            buf = [unit]
            buf_len = len(unit)
        else:
            buf.append(unit)
            buf_len += sep + len(unit)
    if buf:
        packed.append(" ".join(buf))
    return packed


def _split_long_speech(text: str, max_chars: int) -> list[str]:
    """Split a long line at sentence/clause/word boundaries without altering words."""
    clean = " ".join(text.split())
    if not clean or len(clean) <= max_chars:
        return [clean] if clean else []

    sentences = re.split(r"(?<=[।॥.!?])\s+", clean)
    refined: list[str] = []
    for sentence in sentences:
        if len(sentence) <= max_chars:
            refined.append(sentence)
            continue
        clauses = re.split(r"(?<=[;,:\u2014\u2013])\s+", sentence)
        for clause in clauses:
            if len(clause) <= max_chars:
                refined.append(clause)
            else:
                refined.extend(_pack_units(clause.split(), max_chars))

    return _pack_units(refined, max_chars)


def group_script_lines(
    items: list[tuple[str | None, str]],
    max_chars: int = 260,
) -> list[tuple[str | None, str]]:
    """
    Combine adjacent speech lines into moderate-sized synthesis chunks,
    and split overly long single lines so chunks stay within decoder limits.
    Text and punctuation are preserved; mood changes always start a new chunk.
    """
    if max_chars < 80:
        raise ValueError("max_chars must be at least 80.")

    grouped: list[tuple[str | None, str]] = []
    current_mood: str | None = None
    current_parts: list[str] = []
    current_length = 0

    def flush() -> None:
        nonlocal current_parts, current_length, current_mood

        if current_parts:
            grouped.append(
                (current_mood, " ".join(current_parts))
            )

        current_parts = []
        current_length = 0
        current_mood = None

    for mood, raw_speech in items:
        for speech in _split_long_speech(raw_speech, max_chars):
            proposed_length = (
                current_length
                + (1 if current_parts else 0)
                + len(speech)
            )

            if current_parts and (
                mood != current_mood
                or proposed_length > max_chars
            ):
                flush()

            if not current_parts:
                current_mood = mood

            current_parts.append(speech)

            current_length += (
                (1 if len(current_parts) > 1 else 0)
                + len(speech)
            )

    flush()

    return grouped


def build_command(
    exe: Path,
    device: str,
    base_lm: Path,
    acoustic: Path,
    text: str,
    mood: str | None,
    output_wav: Path,
    ref_audio: Path | None,
    prompt_wav: Path | None,
    prompt_text: str | None,
    steps: int | None,
    timesteps: int | None,
    cfg: float | None,
    temperature: float | None,
    seed: int | None,
    keep_mood_tags: bool = False,
) -> list[str]:
    # In voice-cloning mode, Voice-Design parentheticals "(...)" (such as
    # "(gentle voice)" or "(whispering)") can override speaker gender/timbre
    # and cause voices to switch between chunks. Strip them unless the user
    # explicitly opted in via --keep-mood-tags.
    effective_ref = ref_audio
    effective_prompt_wav = prompt_wav
    effective_prompt_text = prompt_text
    cloning = effective_ref is not None or effective_prompt_wav is not None
    active_mood = mood if (keep_mood_tags or not cloning) else None

    if active_mood and effective_ref is None and effective_prompt_wav is not None:
        effective_ref = effective_prompt_wav
        effective_prompt_wav = None
        effective_prompt_text = None

    final_text = f"({active_mood}){text}" if active_mood else text
    if (
        not active_mood
        and effective_prompt_wav
        and effective_prompt_text
        and final_text
        and not final_text[0].isspace()
    ):
        # Ensure clean word boundary after prompt_text in continuation mode.
        final_text = " " + final_text

    effective_steps = (
        steps
        if steps is not None
        else max(45, min(200, int(len(text) * 0.85) + 30))
    )
    effective_cfg = cfg if cfg is not None else (2.5 if cloning else None)
    effective_seed = seed if seed is not None else (42 if cloning else None)

    cmd = [
        str(exe),
        "-t", final_text,
        "-o", str(output_wav.resolve()),
    ]

    if device == "cpu":
        cmd.append("--cpu")

    if effective_ref:
        cmd.extend(["-r", str(effective_ref.resolve())])

    if effective_prompt_wav:
        cmd.extend(["--prompt-wav", str(effective_prompt_wav.resolve())])

    if effective_prompt_text:
        cmd.extend(["--prompt-text", effective_prompt_text])

    cmd.extend(["--steps", str(effective_steps)])

    if timesteps is not None:
        cmd.extend(["--timesteps", str(timesteps)])

    if effective_cfg is not None:
        cmd.extend(["--cfg", str(effective_cfg)])

    if temperature is not None:
        cmd.extend(["--temperature", str(temperature)])

    if effective_seed is not None:
        cmd.extend(["--seed", str(effective_seed)])

    # Required positional arguments at the end
    cmd.extend([
        str(base_lm.resolve()),
        str(acoustic.resolve())
    ])

    return cmd


def stitch_wavs(
    segment_paths: list[Path],
    output_path: Path,
    pause_sec: float
) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(segment_paths) == 1:
        shutil.copy2(segment_paths[0], output_path)
        return True

    try:
        with wave.open(str(segment_paths[0]), "rb") as first:
            params = first.getparams()

            nchannels = params.nchannels
            sampwidth = params.sampwidth
            framerate = params.framerate

        silence_frames = max(
            0,
            int(framerate * pause_sec)
        )

        silence_bytes = (
            b"\x00"
            * silence_frames
            * nchannels
            * sampwidth
        )

        with wave.open(str(output_path), "wb") as out_w:
            out_w.setnchannels(nchannels)
            out_w.setsampwidth(sampwidth)
            out_w.setframerate(framerate)

            for idx, seg in enumerate(segment_paths):
                with wave.open(str(seg), "rb") as w:
                    cur = w.getparams()

                    if (
                        cur.nchannels,
                        cur.sampwidth,
                        cur.framerate
                    ) != (
                        nchannels,
                        sampwidth,
                        framerate
                    ):
                        raise wave.Error(
                            "सेगमेंट्स के sample rate/channels अलग-अलग हैं।"
                        )

                    out_w.writeframes(
                        w.readframes(w.getnframes())
                    )

                if (
                    idx < len(segment_paths) - 1
                    and silence_bytes
                ):
                    out_w.writeframes(silence_bytes)

        return True

    except wave.Error as exc:
        print(
            f"\nPython wave मर्ज नहीं कर पाया ({exc})।"
        )

        ffmpeg_bin = shutil.which("ffmpeg")

        if ffmpeg_bin:
            list_file = (
                segment_paths[0].parent
                / "concat_list.txt"
            )

            lines = []

            for p in segment_paths:
                escaped = (
                    p.resolve()
                    .as_posix()
                    .replace("'", "'\\''")
                )
                lines.append(f"file '{escaped}'")

            list_file.write_text(
                "\n".join(lines),
                encoding="utf-8"
            )

            print(
                "ffmpeg से जोड़ने की कोशिश की जा रही है...",
                flush=True
            )

            res = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(list_file),
                    "-c",
                    "copy",
                    str(output_path)
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            if res.returncode == 0 and output_path.is_file():
                return True

            print(
                f"ffmpeg मर्ज भी फेल रहा:\n{res.stderr}"
            )

        return False


def describe_returncode(returncode: int) -> str:
    if returncode < 0:
        try:
            signal_name = signal.Signals(-returncode).name
        except ValueError:
            signal_name = f"signal {-returncode}"
        return f"exit code {returncode}, {signal_name}"

    return f"exit code {returncode}"


def get_wav_duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as w:
            fr = w.getframerate()

            return (
                w.getnframes() / fr
                if fr > 0
                else None
            )

    except wave.Error:
        return None


def print_environment_summary(device: str) -> None:
    """Print concise runtime, disk, and GPU diagnostics."""
    free_gb = shutil.disk_usage(BASE_DIR).free / (1024 ** 3)
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(f"Python:   {py_ver} | Free disk: {free_gb:.1f} GB", flush=True)

    missing_models = (
        find_model_file(BASE_DIR, PREFERRED_BASELM, "baselm") is None
        or find_model_file(BASE_DIR, PREFERRED_ACOUSTIC, "acoustic") is None
    )
    if missing_models and shutil.disk_usage(BASE_DIR).free < MIN_RECOMMENDED_DISK_BYTES:
        print(
            "चेतावनी: उपलब्ध डिस्क स्पेस 6 GB से कम है; "
            "मॉडल और इंजन डाउनलोड के लिए ~6+ GB खाली जगह अनुशंसित है।",
            flush=True,
        )

    if device == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                gpus = []
                for idx in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(idx)
                    vram_gb = props.total_memory / (1024 ** 3)
                    gpus.append(f"{props.name} ({vram_gb:.1f} GB)")
                cuda_ver = getattr(torch.version, "cuda", None) or "unknown"
                print(
                    f"CUDA:     PyTorch CUDA {cuda_ver} | GPUs: {', '.join(gpus)}",
                    flush=True,
                )
        except Exception:
            pass


def diagnose_engine_failure(
    idx: int,
    returncode: int,
    log_text: str,
    device: str,
) -> str:
    summary = describe_returncode(returncode)
    low = log_text.lower()
    hints: list[str] = []

    if returncode == -6 or "sigabrt" in summary.lower() or "ggml_assert" in low:
        hints.append(
            "Native engine aborted (SIGABRT). Run with `--rebuild-engine --verbose` "
            "to ensure compatibility patches are active and inspect the full trace."
        )
    if "out of memory" in low or "cuda_error_out_of_memory" in low:
        hints.append(
            "GPU VRAM exhausted. Close other GPU processes or test with smaller chunks."
        )
    if device == "cuda" and ("libcuda" in low or "libcudart" in low or "error while loading shared libraries" in low):
        hints.append(
            "CUDA shared library loading failed. Check NVIDIA driver / CUDA Toolkit "
            "installation or rebuild with `--rebuild-engine`."
        )
    if not hints:
        hints.append("Re-run with `--verbose` to inspect live voxcpm2-cli logs.")

    return f"लाइन {idx} जनरेट करते समय एरर आया ({summary})। " + " ".join(hints)


def synthesize_chunk_with_recovery(
    *,
    idx_label: str,
    chunk_num: int,
    speech: str,
    mood: str | None,
    seg_base_path: Path,
    exe: Path,
    device: str,
    base_lm: Path,
    acoustic: Path,
    ref_audio: Path | None,
    prompt_wav: Path | None,
    prompt_text: str | None,
    steps: int | None,
    timesteps: int | None,
    cfg: float | None,
    temperature: float | None,
    seed: int | None,
    keep_mood_tags: bool,
    engine_env: dict[str, str],
    verbose: bool,
    _depth: int = 0,
) -> list[tuple[Path, float]]:
    """Run voxcpm2-cli for one chunk, recovering if an older prebuilt binary hits
    LocEnc's seq_len % 32 == 1 tensor-dim assert by splitting at sentence/word boundaries."""
    cmd = build_command(
        exe=exe,
        device=device,
        base_lm=base_lm,
        acoustic=acoustic,
        text=speech,
        mood=mood,
        output_wav=seg_base_path,
        ref_audio=ref_audio,
        prompt_wav=prompt_wav,
        prompt_text=prompt_text,
        steps=steps,
        timesteps=timesteps,
        cfg=cfg,
        temperature=temperature,
        seed=seed,
        keep_mood_tags=keep_mood_tags,
    )

    line_start = time.monotonic()
    if verbose:
        proc = subprocess.run(
            cmd,
            cwd=str(exe.parent),
            env=engine_env,
        )
        stdout_txt = ""
        stderr_txt = ""
    else:
        proc = subprocess.run(
            cmd,
            cwd=str(exe.parent),
            env=engine_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        stdout_txt = proc.stdout or ""
        stderr_txt = proc.stderr or ""

    line_elapsed = time.monotonic() - line_start
    combined_log = stdout_txt + "\n" + stderr_txt

    if (
        proc.returncode != 0
        or not seg_base_path.is_file()
        or seg_base_path.stat().st_size <= 44
    ):
        is_locenc_ndim_bug = (
            proc.returncode == -6
            and "ggml_n_dims(input) == 3" in combined_log
            and _depth < 2
        )
        if is_locenc_ndim_bug:
            pieces = _split_long_speech(speech, max(60, len(speech) // 2))
            if len(pieces) > 1:
                print(
                    f"    [!] भाग {idx_label} में LocEnc 1-patch सीमा (seq_len%32==1) आई; "
                    f"{len(pieces)} उप-भागों में बाँटकर फिर से जनरेट हो रहा है...",
                    flush=True,
                )
                seg_base_path.unlink(missing_ok=True)
                recovered: list[tuple[Path, float]] = []
                for sub_i, sub_text in enumerate(pieces, start=1):
                    sub_path = seg_base_path.with_name(
                        f"{seg_base_path.stem}_p{sub_i}{seg_base_path.suffix}"
                    )
                    recovered.extend(
                        synthesize_chunk_with_recovery(
                            idx_label=f"{idx_label}.{sub_i}",
                            chunk_num=chunk_num,
                            speech=sub_text,
                            mood=mood,
                            seg_base_path=sub_path,
                            exe=exe,
                            device=device,
                            base_lm=base_lm,
                            acoustic=acoustic,
                            ref_audio=ref_audio,
                            prompt_wav=prompt_wav,
                            prompt_text=prompt_text,
                            steps=steps,
                            timesteps=timesteps,
                            cfg=cfg,
                            temperature=temperature,
                            seed=seed,
                            keep_mood_tags=keep_mood_tags,
                            engine_env=engine_env,
                            verbose=verbose,
                            _depth=_depth + 1,
                        )
                    )
                return recovered

        if stdout_txt:
            print("\n--- इंजन stdout ---\n" + stdout_txt)
        if stderr_txt:
            print("--- इंजन stderr ---\n" + stderr_txt)

        raise RuntimeError(
            diagnose_engine_failure(
                chunk_num,
                proc.returncode,
                combined_log,
                device,
            )
        )

    audio_match = re.search(r"Audio:\s*([0-9.]+)s[^\n]*", combined_log)
    elapsed_match = re.search(r"Elapsed:\s*[^\n]*", combined_log)
    seg_dur = (
        float(audio_match.group(1))
        if audio_match
        else (get_wav_duration(seg_base_path) or 0.0)
    )
    if audio_match and elapsed_match:
        print(f"    -> {audio_match.group(0)} | {elapsed_match.group(0)}\n", flush=True)
    else:
        print(f"    -> ऑडियो: {seg_dur:.2f}s | समय: {line_elapsed:.1f}s\n", flush=True)

    return [(seg_base_path, seg_dur)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "VoxCPM2 runner — script.txt to narration.wav and "
            "forced-aligned words.json; requires user-uploaded reference audio "
            "matching default.txt."
        )
    )

    parser.add_argument(
        "-t",
        "--text",
        default=None,
        help="Optional: synthesize a single text instead of script.txt."
    )

    parser.add_argument(
        "-f",
        "--file",
        "--script",
        dest="script_file",
        type=Path,
        default=None,
        help="Narration TXT file (default: script.txt).",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output WAV path."
    )

    parser.add_argument(
        "-r",
        "--ref",
        type=Path,
        default=None,
        help="Reference WAV for voice cloning."
    )

    parser.add_argument(
        "--prompt-wav",
        type=Path,
        default=None,
        help="Reference WAV matching --prompt-text (when bypassing default.txt upload)."
    )

    parser.add_argument(
        "--prompt-text",
        type=str,
        default=None,
        help="Exact transcript of --prompt-wav (defaults to default.txt for uploaded voices)."
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Max decode steps (CLI default: 200)."
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="CFM inference timesteps (CLI default: 10)."
    )

    parser.add_argument(
        "--cfg",
        type=float,
        default=None,
        help="CFG guidance scale (CLI default: 2.0)."
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Noise temperature (CLI default: 1.0)."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (CLI default: 42)."
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Default auto uses a CUDA GPU when available, otherwise CPU.",
    )

    parser.add_argument(
        "--pause",
        type=float,
        default=PAUSE_BETWEEN_LINES_SEC,
        help="Silence seconds between lines."
    )

    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Legacy option; models now download automatically when missing.",
    )

    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Read script.txt instead of prompting to paste narration.",
    )

    parser.add_argument(
        "--keep-segments",
        action="store_true",
        help="Keep per-line WAV files in temp_segments/."
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print full voxcpm2-cli logs live."
    )

    parser.add_argument(
        "--check-engine",
        action="store_true",
        help="Show engine path and --help only."
    )

    parser.add_argument(
        "--rebuild-engine",
        action="store_true",
        help="Force a clean rebuild of voxcpm2-cli before running."
    )

    parser.add_argument(
        "--reinstall-requirements",
        action="store_true",
        help="Force pip install of requirements-alignment.txt even if already present."
    )

    parser.add_argument(
        "--line-by-line",
        action="store_true",
        help="Synthesize each non-empty script line separately instead of grouping lines."
    )

    parser.add_argument(
        "--max-chunk-chars",
        type=int,
        default=260,
        help="Maximum character length when grouping lines (default: 260)."
    )

    parser.add_argument(
        "--keep-mood-tags",
        action="store_true",
        help="Pass (mood) style tags to the synthesizer even during voice cloning (may alter voice timbre/gender)."
    )

    return parser.parse_args()


def main() -> int:
    configure_console_utf8()
    args = parse_args()

    try:
        environment_result = ensure_python_environment()

        if environment_result is not None:
            return environment_result

        print("\n[1/5] एनवायरनमेंट और GPU जाँच...", flush=True)
        preflight_gpu_check(args.device)

        print("\n[2/5] Python requirements जाँच/इंस्टॉल...", flush=True)
        if args.reinstall_requirements or not runtime_requirements_satisfied():
            install_runtime_requirements(force=args.reinstall_requirements)
        else:
            print("  [✓] Python requirements पहले से तैयार हैं।", flush=True)

        print("\n[3/5] VoxCPM2 इंजन की जाँच/तैयारी...", flush=True)
        device, exe = prepare_engine(
            args.device,
            rebuild_engine=args.rebuild_engine,
        )
        args.device = device
        engine_env = build_subprocess_env(extra_lib_dir=exe.parent)

        print(
            f"\nइस्तेमाल होने वाला डिवाइस: {device.upper()}",
            flush=True
        )
        print_environment_summary(device)

        print(
            f"  [✓] इंजन तैयार है: {exe}",
            flush=True
        )

        if args.check_engine:
            proc = subprocess.run(
                [str(exe), "--help"],
                cwd=str(exe.parent),
                env=engine_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            combined_help = (proc.stdout or "") + (proc.stderr or "")
            if combined_help:
                print(combined_help, end="" if combined_help.endswith("\n") else "\n", flush=True)
            if proc.returncode == 1 and "VoxCPM2 CLI" in combined_help:
                return 0
            return proc.returncode

        print("\n[4/5] VoxCPM2 और Hindi alignment मॉडल जाँच/डाउनलोड...", flush=True)
        base_lm, acoustic = ensure_models(
            allow_download=True
        )

        print(
            f"BaseLM:   {base_lm.name}",
            flush=True
        )

        print(
            f"Acoustic: {acoustic.name}",
            flush=True
        )

        (
            use_default_prompt,
            ref_audio,
            prompt_wav,
            prompt_text,
        ) = resolve_voice_selection(args)

        if (
            not use_default_prompt
            and (args.prompt_wav is not None or args.prompt_text is not None)
            and bool(args.prompt_wav) != bool(args.prompt_text)
        ):
            raise RuntimeError(
                "--prompt-wav और --prompt-text दोनों "
                "एक साथ देना ज़रूरी है।"
            )

        if prompt_wav and not prompt_wav.is_file():
            raise RuntimeError(
                f"प्रॉम्प्ट WAV फ़ाइल नहीं मिली: {prompt_wav}"
            )

        if ref_audio and not ref_audio.is_file():
            raise RuntimeError(
                f"रेफरेंस ऑडियो फ़ाइल नहीं मिली: {ref_audio}"
            )

        print(
            "Hindi alignment model तैयार/डाउनलोड हो रहा है...",
            flush=True
        )

        prefetch_alignment_in_subprocess()

        if use_default_prompt:
            prompt_text_path = DEFAULT_PROMPT_TEXT

            try:
                prompt_text = prompt_text_path.read_text(
                    encoding="utf-8-sig"
                ).strip()

            except (OSError, UnicodeError) as exc:
                raise RuntimeError(
                    f"प्रॉम्प्ट टेक्स्ट पढ़ा नहीं जा सका: "
                    f"{prompt_text_path}\n{exc}"
                ) from exc

            if not prompt_text:
                raise RuntimeError(
                    f"प्रॉम्प्ट टेक्स्ट खाली है: {prompt_text_path}"
                )

            # Keep the full prompt transcript: it must match default.wav.
            # Truncating it creates an audio/transcript mismatch in voice cloning.

        else:
            prompt_text = args.prompt_text

        if use_default_prompt:
            print(
                f"वॉइस रेफरेंस: {DEFAULT_PROMPT_AUDIO.name} + "
                f"{DEFAULT_PROMPT_TEXT.name}",
                flush=True
            )

        print(
            "\n[5/5] सेटअप पूरा है — अब स्क्रिप्ट इनपुट और जनरेशन...",
            flush=True
        )

        if args.text is not None:
            script_path = SCRIPT_FILE
            raw_text = args.text

            print(
                "स्रोत: CLI --text",
                flush=True
            )

        elif args.script_file is not None:
            script_path = args.script_file.resolve()

            try:
                raw_text = script_path.read_text(
                    encoding="utf-8-sig"
                )

            except (OSError, UnicodeError) as exc:
                raise RuntimeError(
                    f"स्क्रिप्ट फ़ाइल पढ़ी नहीं जा सकी: "
                    f"{script_path}\n{exc}"
                ) from exc

            print(
                f"स्रोत: {script_path}",
                flush=True
            )

        elif not args.non_interactive:
            script_path = SCRIPT_FILE
            raw_text = read_pasted_script(script_path)

            print(
                f"स्क्रिप्ट सेव हुई: {script_path}",
                flush=True
            )

        else:
            script_path = SCRIPT_FILE

            if not script_path.is_file():
                raise RuntimeError(
                    f"स्क्रिप्ट फ़ाइल नहीं मिली: {script_path}. "
                    "पहले script.txt रखें या interactive terminal "
                    "में run.py चलाएँ।"
                )

            try:
                raw_text = script_path.read_text(
                    encoding="utf-8-sig"
                )

            except (OSError, UnicodeError) as exc:
                raise RuntimeError(
                    f"स्क्रिप्ट फ़ाइल पढ़ी नहीं जा सकी: "
                    f"{script_path}\n{exc}"
                ) from exc

            print(
                f"स्रोत: {script_path}",
                flush=True
            )

        if not re.search(r"[\u0900-\u097F]", raw_text):
            raise RuntimeError(
                "स्क्रिप्ट में हिंदी (देवनागरी) टेक्स्ट नहीं मिला।"
            )

        parsed_lines = parse_script_lines(raw_text)

        if not parsed_lines:
            raise RuntimeError(
                "स्क्रिप्ट में कोई मान्य हिंदी टेक्स्ट लाइन नहीं मिली।"
            )

        if args.max_chunk_chars < 80:
            raise RuntimeError("--max-chunk-chars कम-से-कम 80 होना चाहिए।")

        if args.line_by_line:
            lines: list[tuple[str | None, str]] = []
            for mood, raw_speech in parsed_lines:
                for piece in _split_long_speech(raw_speech, max(80, args.max_chunk_chars)):
                    lines.append((mood, piece))
            print(
                f"Line-by-line मोड: {len(parsed_lines)} पंक्तियाँ -> "
                f"{len(lines)} synthesis chunks।",
                flush=True,
            )
        else:
            lines = group_script_lines(
                parsed_lines,
                max_chars=args.max_chunk_chars
            )
            print(
                f"{len(parsed_lines)} मूल पंक्तियों को "
                f"{len(lines)} synthesis chunks में समूहित किया गया।",
                flush=True,
            )

        narration = " ".join(
            speech for _, speech in lines
        )

        word_count = len(narration.split())

        estimated_seconds = (
            word_count / 150.0
        ) * 60.0

        print(
            f"स्क्रिप्ट: {word_count} शब्द | "
            f"150 शब्द/मिनट की औसत गति पर अनुमानित अवधि: "
            f"{estimated_seconds / 60.0:.1f} मिनट "
            f"(यह अनुमान है, hard limit नहीं)।",
            flush=True,
        )

        out_path = (
            args.output.resolve()
            if args.output
            else DEFAULT_OUTPUT.resolve()
        )

        words_path = out_path.parent / "words.json"

        if out_path.suffix.lower() != ".wav":
            raise RuntimeError(
                "Output path must end in .wav."
            )

        collisions = {script_path.resolve()}.intersection(
            {out_path, words_path.resolve()}
        )

        if collisions:
            raise RuntimeError(
                "Output path would overwrite the script input: "
                + ", ".join(
                    str(path)
                    for path in sorted(collisions)
                )
            )

        temp_dir = BASE_DIR / "temp_segments"
        temp_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for old in temp_dir.glob("seg_*.wav"):
            old.unlink(missing_ok=True)

        try:
            words_path.unlink(missing_ok=True)

        except OSError as exc:
            raise RuntimeError(
                f"Could not replace previous word timestamps "
                f"at {words_path}: {exc}"
            ) from exc

        segment_paths: list[Path] = []
        total_start = time.monotonic()
        total_audio_sec = 0.0

        print(
            f"\nकुल {len(lines)} भाग लोड हुए — "
            f"जनरेशन शुरू ({args.device.upper()} mode)...\n",
            flush=True,
        )

        for idx, (mood, speech) in enumerate(
            lines,
            start=1
        ):
            seg_wav = temp_dir / f"seg_{idx:03d}.wav"

            tag_label = f"({mood}) " if mood else ""

            print(
                f"[{idx}/{len(lines)}] {tag_label}{speech}",
                flush=True
            )

            produced = synthesize_chunk_with_recovery(
                idx_label=str(idx),
                chunk_num=idx,
                speech=speech,
                mood=mood,
                seg_base_path=seg_wav,
                exe=exe,
                device=args.device,
                base_lm=base_lm,
                acoustic=acoustic,
                ref_audio=ref_audio,
                prompt_wav=prompt_wav,
                prompt_text=prompt_text,
                steps=args.steps,
                timesteps=args.timesteps,
                cfg=args.cfg,
                temperature=args.temperature,
                seed=args.seed,
                keep_mood_tags=args.keep_mood_tags,
                engine_env=engine_env,
                verbose=args.verbose,
            )
            for part_path, part_dur in produced:
                total_audio_sec += part_dur
                segment_paths.append(part_path)

        if not stitch_wavs(
            segment_paths,
            out_path,
            args.pause
        ):
            print(
                f"सभी अलग-अलग लाइन WAV फ़ाइलें सुरक्षित हैं यहाँ: "
                f"{temp_dir}\n"
                "इन्हें सीधे वीडियो एडिटर में रख सकते हैं।",
                flush=True,
            )

            raise RuntimeError(
                "Narration WAV could not be assembled; "
                "word alignment was not run."
            )

        if (
            not out_path.is_file()
            or out_path.stat().st_size <= 44
        ):
            raise RuntimeError(
                f"Generated narration WAV is missing or empty: "
                f"{out_path}"
            )

        print(
            "\nनरेशन WAV बन गया है; अब वास्तविक word-level "
            "alignment हो रहा है...",
            flush=True
        )

        word_count = align_words_in_subprocess(
            out_path,
            script_path,
            words_path,
            narration,
            args.device,
        )

        final_dur = get_wav_duration(out_path)

        if final_dur is None:
            raise RuntimeError(
                f"Could not read generated narration duration: "
                f"{out_path}"
            )

        total_elapsed = (
            time.monotonic() - total_start
        )

        print(
            f"हो गया! आउटपुट WAV: {out_path}"
        )

        print(
            f"Word timestamps: {words_path} "
            f"({word_count} शब्द)"
        )

        print(
            f"कुल ऑडियो: {final_dur:.2f}s | "
            f"कुल लगा समय: {total_elapsed:.1f}s"
        )

        if not args.keep_segments:
            shutil.rmtree(
                temp_dir,
                ignore_errors=True
            )

        return 0

    except RuntimeError as exc:
        print(
            f"\n[ERROR] {exc}",
            file=sys.stderr
        )
        return 1

    except KeyboardInterrupt:
        print("\nयूज़र द्वारा रोका गया।")
        return 130


if __name__ == "__main__":
    exit_code = main()
    if exit_code != 0:
        raise SystemExit(exit_code)