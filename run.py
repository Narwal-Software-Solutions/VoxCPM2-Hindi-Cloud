from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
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

REPO_OWNER = "tc-mb"
REPO_NAME = "llama.cpp-omni"
REPO_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}.git"
CMAKE_TARGET = "voxcpm2-cli"
HF_BASE_URL = "https://huggingface.co/DennisHuang648/VoxCPM2-GGUF/resolve/main"

PREFERRED_BASELM = "VoxCPM2-BaseLM-Q8_0.gguf"
PREFERRED_ACOUSTIC = "VoxCPM2-Acoustic-F16.gguf"
SCRIPT_FILE = BASE_DIR / "script.txt"
DEFAULT_OUTPUT = BASE_DIR / "narration.wav"
DEFAULT_PROMPT_AUDIO = BASE_DIR / "default.wav"
DEFAULT_PROMPT_TEXT = BASE_DIR / "default.txt"

BUILD_JOBS = max(2, min(4, (os.cpu_count() or 4) // 2))
PAUSE_BETWEEN_LINES_SEC = 0.25
# =========================================================

USER_AGENT = "voxcpm2-hindi-runner/4.0"
MIN_MODEL_BYTES = 10 * 1024 * 1024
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


def ensure_python_environment() -> int | None:
    # Kaggle notebooks already provide a managed Python environment.
    # Avoid creating a nested venv that can hide CUDA-enabled system packages.
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle").exists():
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


def install_runtime_requirements() -> None:
    requirements = BASE_DIR / "requirements-alignment.txt"
    if not requirements.is_file():
        raise RuntimeError(
            f"Requirements file नहीं मिली: {requirements}"
        )

    print(
        "Python requirements जाँची/इंस्टॉल की जा रही हैं...",
        flush=True
    )
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "-r",
                str(requirements),
            ],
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
        print(
            f"GPU जाँच नहीं हो पाई ({exc}); CPU इस्तेमाल होगा।",
            flush=True
        )
        return "cpu"

    if gpu_available:
        return "cuda"

    print("CUDA GPU उपलब्ध नहीं है; CPU इस्तेमाल होगा।", flush=True)
    return "cpu"


def prepare_engine(requested_device: str) -> tuple[str, Path]:
    device = resolve_device(requested_device)

    try:
        return device, ensure_engine(device)
    except RuntimeError as exc:
        if device != "cuda":
            raise

        print(
            f"CUDA engine तैयार नहीं हो पाया ({exc}); "
            "CPU पर fallback हो रहा है।",
            flush=True
        )
        return "cpu", ensure_engine("cpu")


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


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".part")

    print(f"\nडाउनलोड हो रहा है: {dest.name}", flush=True)
    print(f"स्रोत: {url}", flush=True)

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
        tmp_path.replace(dest)

    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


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


def try_clone_and_build(
    engine_dir: Path,
    device: str = "cpu"
) -> Path:
    git_bin = shutil.which("git")
    cmake_bin = shutil.which("cmake")

    if not git_bin or not cmake_bin:
        raise RuntimeError(
            "प्री-बिल्ट CPU इंजन नहीं मिला, और ऑटो-बिल्ड के लिए "
            "Git व CMake दोनों ज़रूरी हैं।"
        )

    engine_dir.mkdir(parents=True, exist_ok=True)
    src_dir = engine_dir / "src"

    build_dir = src_dir / (
        "build-cuda"
        if device == "cuda"
        else "build"
    )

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
            raise RuntimeError("git clone फेल हो गया।")

    if (src_dir / ".gitmodules").is_file():
        subprocess.run(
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

    cfg = subprocess.run(
        [
            cmake_bin,
            "-S", str(src_dir),
            "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DGGML_CUDA={'ON' if device == 'cuda' else 'OFF'}",
        ]
    )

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
        ]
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


def ensure_engine(device: str = "cpu") -> Path:
    exe = find_engine_exe(BASE_DIR, device)

    if exe:
        return exe

    if device == "cuda":
        print(
            "\nCUDA इंजन बिल्ड हो रहा है "
            "(पहली बार में कुछ मिनट लग सकते हैं)...",
            flush=True
        )
        return try_clone_and_build(ENGINE_DIR, device)

    exe = try_download_release(ENGINE_DIR)

    if exe:
        return exe

    return try_clone_and_build(ENGINE_DIR, device)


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


def group_script_lines(
    items: list[tuple[str | None, str]],
    max_chars: int = 360,
) -> list[tuple[str | None, str]]:
    """
    Combine adjacent speech lines into moderate-sized synthesis chunks.
    Text and punctuation are preserved; mood changes always start a new chunk.
    This avoids launching the TTS engine once for every short script line.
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

    for mood, speech in items:
        speech = speech.strip()

        if not speech:
            continue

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
) -> list[str]:
    # Matches voxcpm2-cli --help example:
    # "(A young woman, gentle voice)Hello there!"
    final_text = f"({mood}){text}" if mood else text

    cmd = [
        str(exe),
        "-t", final_text,
        "-o", str(output_wav.resolve()),
    ]

    if device == "cpu":
        cmd.append("--cpu")

    if ref_audio:
        cmd.extend(["-r", str(ref_audio.resolve())])

    if prompt_wav:
        cmd.extend(["--prompt-wav", str(prompt_wav.resolve())])

    if prompt_text:
        cmd.extend(["--prompt-text", prompt_text])

    if steps is not None:
        cmd.extend(["--steps", str(steps)])

    if timesteps is not None:
        cmd.extend(["--timesteps", str(timesteps)])

    if cfg is not None:
        cmd.extend(["--cfg", str(cfg)])

    if temperature is not None:
        cmd.extend(["--temperature", str(temperature)])

    if seed is not None:
        cmd.extend(["--seed", str(seed)])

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "VoxCPM2 runner — script.txt to narration.wav and "
            "forced-aligned words.json; uses default.wav/default.txt "
            "for voice cloning by default."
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
        help="Prompt WAV for ultimate cloning (default: default.wav)."
    )

    parser.add_argument(
        "--prompt-text",
        type=str,
        default=None,
        help="Transcript of --prompt-wav (default: default.txt)."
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

    return parser.parse_args()


def main() -> int:
    configure_console_utf8()
    args = parse_args()

    try:
        environment_result = ensure_python_environment()

        if environment_result is not None:
            return environment_result

        install_runtime_requirements()

        device, exe = prepare_engine(args.device)
        args.device = device

        print(
            f"\nइस्तेमाल होने वाला डिवाइस: {device.upper()}",
            flush=True
        )

        print(
            f"इंजन तैयार है: {exe}",
            flush=True
        )

        if args.check_engine:
            proc = subprocess.run(
                [str(exe), "--help"],
                cwd=str(exe.parent)
            )
            return proc.returncode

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

        use_default_prompt = (
            args.prompt_wav is None
            and args.prompt_text is None
        )

        if (
            not use_default_prompt
            and bool(args.prompt_wav) != bool(args.prompt_text)
        ):
            raise RuntimeError(
                "--prompt-wav और --prompt-text दोनों "
                "एक साथ देना ज़रूरी है।"
            )

        if use_default_prompt and (
            not DEFAULT_PROMPT_AUDIO.is_file()
            or not DEFAULT_PROMPT_TEXT.is_file()
        ):
            raise RuntimeError(
                f"वॉइस रेफरेंस {DEFAULT_PROMPT_AUDIO.name} और "
                f"{DEFAULT_PROMPT_TEXT.name} "
                f"{BASE_DIR} में होने चाहिए।"
            )

        prompt_wav = (
            DEFAULT_PROMPT_AUDIO.resolve()
            if use_default_prompt
            else (
                args.prompt_wav.resolve()
                if args.prompt_wav
                else None
            )
        )

        if prompt_wav and not prompt_wav.is_file():
            raise RuntimeError(
                f"प्रॉम्प्ट WAV फ़ाइल नहीं मिली: {prompt_wav}"
            )

        if args.ref:
            ref_audio = args.ref.resolve()

            if not ref_audio.is_file():
                raise RuntimeError(
                    f"रेफरेंस ऑडियो फ़ाइल नहीं मिली: {ref_audio}"
                )
        else:
            ref_audio = None

        print(
            "Hindi alignment model तैयार/डाउनलोड हो रहा है...",
            flush=True
        )

        download_alignment_model()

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

            # Previously tested workaround for the GGML graph-size failure
            # seen with long target text + long default prompt transcript.
            prompt_text = re.split(
                r"(?<=[।!?])\s+",
                prompt_text,
                maxsplit=1
            )[0].strip()

            if not prompt_text:
                raise RuntimeError(
                    "छोटा voice prompt text खाली हो गया। "
                    "default.txt जाँचें।"
                )

            print(
                "छोटा default voice-prompt transcript इस्तेमाल होगा।",
                flush=True
            )

        else:
            prompt_text = args.prompt_text

        if use_default_prompt:
            print(
                f"वॉइस रेफरेंस: {DEFAULT_PROMPT_AUDIO.name} + "
                f"{DEFAULT_PROMPT_TEXT.name}",
                flush=True
            )

        print(
            "\nसेटअप पूरा है। अब स्क्रिप्ट इनपुट दें।",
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

        lines = group_script_lines(
            parsed_lines,
            max_chars=360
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

            cmd = build_command(
                exe=exe,
                device=args.device,
                base_lm=base_lm,
                acoustic=acoustic,
                text=speech,
                mood=mood,
                output_wav=seg_wav,
                ref_audio=ref_audio,
                prompt_wav=prompt_wav,
                prompt_text=prompt_text,
                steps=args.steps,
                timesteps=args.timesteps,
                cfg=args.cfg,
                temperature=args.temperature,
                seed=args.seed,
            )

            line_start = time.monotonic()

            if args.verbose:
                proc = subprocess.run(
                    cmd,
                    cwd=str(exe.parent)
                )

                stdout_txt = ""
                stderr_txt = ""

            else:
                proc = subprocess.run(
                    cmd,
                    cwd=str(exe.parent),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )

                stdout_txt = proc.stdout or ""
                stderr_txt = proc.stderr or ""

            line_elapsed = (
                time.monotonic() - line_start
            )

            if (
                proc.returncode != 0
                or not seg_wav.is_file()
                or seg_wav.stat().st_size <= 44
            ):
                if stdout_txt:
                    print(
                        "\n--- इंजन stdout ---\n"
                        + stdout_txt
                    )

                if stderr_txt:
                    print(
                        "--- इंजन stderr ---\n"
                        + stderr_txt
                    )

                raise RuntimeError(
                    f"लाइन {idx} जनरेट करते समय एरर आया "
                    f"(exit code {proc.returncode})।"
                )

            combined_log = (
                stdout_txt + "\n" + stderr_txt
            )

            audio_match = re.search(
                r"Audio:\s*([0-9.]+)s[^\n]*",
                combined_log
            )

            elapsed_match = re.search(
                r"Elapsed:\s*[^\n]*",
                combined_log
            )

            seg_dur = (
                float(audio_match.group(1))
                if audio_match
                else (
                    get_wav_duration(seg_wav)
                    or 0.0
                )
            )

            total_audio_sec += seg_dur

            if audio_match and elapsed_match:
                print(
                    f"    -> {audio_match.group(0)} | "
                    f"{elapsed_match.group(0)}\n",
                    flush=True
                )

            else:
                print(
                    f"    -> ऑडियो: {seg_dur:.2f}s | "
                    f"समय: {line_elapsed:.1f}s\n",
                    flush=True
                )

            segment_paths.append(seg_wav)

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

        words = align_word_timestamps(
            out_path,
            narration,
            args.device
        )

        final_dur = get_wav_duration(out_path)

        if final_dur is None:
            raise RuntimeError(
                f"Could not read generated narration duration: "
                f"{out_path}"
            )

        last_word_end = (
            float(words[-1]["end"])
            if words
            else 0.0
        )

        unaligned_tail = (
            final_dur - last_word_end
        )

        if unaligned_tail > max(
            8.0,
            final_dur * 0.08
        ):
            raise RuntimeError(
                f"ऑडियो स्क्रिप्ट-alignment से "
                f"{unaligned_tail:.1f}s आगे तक चलता है "
                f"(WAV {final_dur:.1f}s, आखिरी aligned शब्द "
                f"{last_word_end:.1f}s)। "
                "गलत/अधूरा words.json नहीं बनाया गया। "
                "ऑडियो में अतिरिक्त speech/audio या alignment "
                "की समस्या जाँचें।"
            )

        write_words_json(
            words_path,
            out_path,
            script_path,
            words
        )

        total_elapsed = (
            time.monotonic() - total_start
        )

        print(
            f"हो गया! आउटपुट WAV: {out_path}"
        )

        print(
            f"Word timestamps: {words_path} "
            f"({len(words)} शब्द)"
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
    raise SystemExit(main())