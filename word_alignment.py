from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import wave
from typing import Any


ALIGN_LANGUAGE = "hi"
ALIGN_MODEL = "theainerd/Wav2Vec2-large-xlsr-hindi"


def _audio_duration(audio_path: Path) -> float:
    try:
        with wave.open(str(audio_path), "rb") as audio:
            if audio.getcomptype() != "NONE" or audio.getframerate() <= 0:
                raise RuntimeError(
                    f"Unsupported narration WAV format: {audio_path}"
                )
            duration = audio.getnframes() / audio.getframerate()

    except (OSError, wave.Error) as exc:
        raise RuntimeError(
            f"Cannot read narration WAV {audio_path}: {exc}"
        ) from exc

    if duration <= 0 or not math.isfinite(duration):
        raise RuntimeError(
            f"Narration WAV is empty or has an invalid duration: {audio_path}"
        )

    return duration


def _text_mismatch(
    expected: list[str],
    actual: list[str],
) -> str | None:
    if expected == actual:
        return None

    matcher = SequenceMatcher(
        a=expected,
        b=actual,
        autojunk=False,
    )

    for (
        operation,
        expected_start,
        expected_end,
        actual_start,
        actual_end,
    ) in matcher.get_opcodes():

        if operation == "equal":
            continue

        expected_words = (
            " ".join(expected[expected_start:expected_end])
            or "(none)"
        )
        actual_words = (
            " ".join(actual[actual_start:actual_end])
            or "(none)"
        )

        if operation == "delete":
            return (
                f"Alignment missed narration words: {expected_words}"
            )

        if operation == "insert":
            return (
                "Alignment returned words not present in the narration: "
                f"{actual_words}"
            )

        return (
            "Alignment text differs from script: "
            f"expected [{expected_words}], got [{actual_words}]"
        )

    return "Aligned words do not match the narration."


def download_alignment_model() -> None:
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import (
            HfHubHTTPError,
            LocalEntryNotFoundError,
        )

    except ImportError as exc:
        raise RuntimeError(
            "Alignment dependencies are not installed. "
            "Run `python run.py` to install them."
        ) from exc

    try:
        snapshot_download(
            repo_id=ALIGN_MODEL,
            local_files_only=True,
        )

    except LocalEntryNotFoundError:
        try:
            snapshot_download(repo_id=ALIGN_MODEL)

        except (
            HfHubHTTPError,
            OSError,
            ValueError,
        ) as exc:
            raise RuntimeError(
                f"Could not download the Hindi alignment model "
                f"{ALIGN_MODEL}: {exc}"
            ) from exc

    except (
        HfHubHTTPError,
        OSError,
        ValueError,
    ) as exc:
        raise RuntimeError(
            f"Could not load the cached Hindi alignment model "
            f"{ALIGN_MODEL}: {exc}"
        ) from exc


def _load_audio_16khz(audio_path: Path) -> Any:
    try:
        import numpy as np
        import torch
        import torchaudio

    except ImportError as exc:
        raise RuntimeError(
            "Audio alignment dependencies are missing. "
            "Run `python run.py` to install them."
        ) from exc

    try:
        with wave.open(str(audio_path), "rb") as audio_file:
            if (
                audio_file.getcomptype() != "NONE"
                or audio_file.getsampwidth() != 2
            ):
                raise RuntimeError(
                    "VoxCPM2 narration must be uncompressed "
                    "16-bit PCM WAV."
                )

            sample_rate = audio_file.getframerate()
            channels = audio_file.getnchannels()
            pcm = audio_file.readframes(
                audio_file.getnframes()
            )

    except (OSError, wave.Error) as exc:
        raise RuntimeError(
            f"Could not decode narration WAV {audio_path}: {exc}"
        ) from exc

    if sample_rate <= 0 or channels <= 0:
        raise RuntimeError(
            f"Narration WAV has invalid sample rate or channel count: "
            f"{audio_path}"
        )

    samples = np.frombuffer(
        pcm,
        dtype="<i2",
    ).astype(
        np.int16,
        copy=True,
    )

    waveform = torch.from_numpy(samples).to(
        dtype=torch.float32
    )

    if channels > 1:
        waveform = waveform.reshape(
            -1,
            channels,
        ).mean(dim=1)

    waveform = (
        waveform / 32768.0
    ).unsqueeze(0)

    if sample_rate != 16000:
        waveform = torchaudio.functional.resample(
            waveform,
            sample_rate,
            16000,
        )

    return waveform.squeeze(0).numpy()


def align_word_timestamps(
    audio_path: Path,
    narration: str,
    device: str,
) -> list[dict[str, Any]]:

    transcript = " ".join(narration.split())
    expected_words = transcript.split()

    if not expected_words:
        raise RuntimeError(
            "Cannot align an empty narration."
        )

    if not audio_path.is_file():
        raise RuntimeError(
            f"Narration WAV is missing: {audio_path}"
        )

    try:
        import whisperx

    except ImportError as exc:
        raise RuntimeError(
            "Word-level alignment requires WhisperX. "
            "Install it with "
            "`python -m pip install -r requirements-alignment.txt` "
            "and run again."
        ) from exc

    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA alignment was requested, but PyTorch "
                "cannot access a CUDA GPU."
            )

    duration = _audio_duration(audio_path)
    audio = _load_audio_16khz(audio_path)

    align_model, align_metadata = whisperx.load_align_model(
        language_code=ALIGN_LANGUAGE,
        device=device,
        model_name=ALIGN_MODEL,
    )

    aligned = whisperx.align(
        [
            {
                "start": 0.0,
                "end": duration,
                "text": transcript,
            }
        ],
        align_model,
        align_metadata,
        audio,
        device,
        return_char_alignments=False,
    )

    if (
        not isinstance(aligned, dict)
        or not isinstance(aligned.get("segments"), list)
    ):
        raise RuntimeError(
            "WhisperX returned an invalid alignment result."
        )

    raw_words: list[dict[str, Any]] = []

    for segment_index, segment in enumerate(
        aligned["segments"]
    ):
        if not isinstance(segment, dict):
            raise RuntimeError(
                "WhisperX returned an invalid aligned segment "
                f"at index {segment_index}."
            )

        segment_words = segment.get("words")

        if not isinstance(segment_words, list):
            raise RuntimeError(
                "WhisperX returned no word timings for "
                f"aligned segment {segment_index}."
            )

        for word_index, word in enumerate(segment_words):
            if not isinstance(word, dict):
                raise RuntimeError(
                    "WhisperX returned an invalid word at "
                    f"segment {segment_index}, index {word_index}."
                )

            raw_words.append(word)

    actual_words = [
        str(word.get("word", "")).strip()
        for word in raw_words
    ]

    mismatch = _text_mismatch(
        expected_words,
        actual_words,
    )

    if mismatch:
        raise RuntimeError(
            f"{mismatch} "
            "Refusing to write unverified word timestamps."
        )

    verified: list[dict[str, Any]] = []
    previous_end = 0.0

    for index, (text, word) in enumerate(
        zip(expected_words, raw_words),
        start=1,
    ):
        start = word.get("start")
        end = word.get("end")

        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
        ):
            raise RuntimeError(
                "WhisperX did not produce start/end times "
                f"for word {index}: {text}"
            )

        start = float(start)
        end = float(end)

        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end <= start
            or start < previous_end
            or end > duration + 0.02
        ):
            raise RuntimeError(
                "WhisperX returned invalid/out-of-order timing "
                f"for word {index} ({text}): "
                f"{start!r}–{end!r}s."
            )

        entry: dict[str, Any] = {
            "text": text,
            "start": round(start, 3),
            "end": round(end, 3),
        }

        score = word.get("score")

        if (
            isinstance(score, (int, float))
            and math.isfinite(float(score))
        ):
            entry["score"] = round(
                float(score),
                4,
            )

        verified.append(entry)
        previous_end = end

    if not verified:
        raise RuntimeError(
            "WhisperX returned no verified word timestamps."
        )

    # Forced alignment uses the supplied script; it does NOT transcribe audio.
    # Refuse to create misleading JSON if a substantial part of the WAV remains
    # after the last aligned script word.
    unaligned_tail = duration - previous_end
    allowed_tail = max(
        8.0,
        duration * 0.08,
    )

    if unaligned_tail > allowed_tail:
        raise RuntimeError(
            f"Forced alignment covered words only through "
            f"{previous_end:.1f}s, but the WAV is {duration:.1f}s long "
            f"({unaligned_tail:.1f}s unaligned at the end). "
            "The WAV may contain extra speech/audio; "
            "words.json was not written."
        )

    return verified


def write_words_json(
    output_path: Path,
    audio_path: Path,
    script_path: Path,
    words: list[dict[str, Any]],
) -> None:

    data = {
        "language": ALIGN_LANGUAGE,
        "audio_file": audio_path.name,
        "script_file": script_path.name,
        "alignment": {
            "method": (
                "WhisperX forced alignment "
                "(wav2vec2 CTC; not speech transcription)"
            ),
            "model": ALIGN_MODEL,
            "word_count": len(words),
        },
        "words": words,
    }

    temporary_name: str | None = None

    try:
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            dir=output_path.parent,
        )

        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8",
        ) as temporary_file:

            json.dump(
                data,
                temporary_file,
                ensure_ascii=False,
                indent=2,
            )

            temporary_file.write("\n")

        Path(temporary_name).replace(output_path)

    except OSError as exc:
        if temporary_name is not None:
            Path(temporary_name).unlink(
                missing_ok=True
            )

        raise RuntimeError(
            f"Could not write word timestamps to "
            f"{output_path}: {exc}"
        ) from exc


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hindi word-level alignment helper for VoxCPM2."
    )
    parser.add_argument(
        "--prefetch-only",
        action="store_true",
        help="Download/verify the Hindi alignment model and exit.",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        help="Path to the generated narration WAV file.",
    )
    parser.add_argument(
        "--script",
        type=Path,
        help="Path to the input script text file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output path for words.json.",
    )
    parser.add_argument(
        "--narration-file",
        type=Path,
        help="UTF-8 text file containing the clean narration string.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device for alignment (cpu or cuda).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run alignment model prefetch or word-level alignment in a clean process."""
    args = _parse_cli_args(argv)
    try:
        if args.prefetch_only:
            download_alignment_model()
            return 0

        if not (
            args.audio
            and args.script
            and args.output
            and args.narration_file
        ):
            raise ValueError(
                "--audio, --script, --output, and --narration-file are required "
                "unless --prefetch-only is specified."
            )

        narration = args.narration_file.read_text(encoding="utf-8")
        words = align_word_timestamps(
            args.audio,
            narration,
            args.device,
        )
        write_words_json(
            args.output,
            args.audio,
            args.script,
            words,
        )
        return 0
    except Exception as exc:
        print(f"Alignment error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())