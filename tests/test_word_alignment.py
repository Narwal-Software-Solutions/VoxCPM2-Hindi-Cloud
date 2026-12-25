import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
import wave
from unittest.mock import patch

from word_alignment import ALIGN_MODEL, align_word_timestamps, write_words_json


def create_test_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 16000)


def fake_whisperx(aligned_words: list[dict[str, object]]) -> types.ModuleType:
    whisperx = types.ModuleType("whisperx")
    whisperx.load_audio = lambda _: object()
    whisperx.load_align_model = lambda **kwargs: (kwargs, {"language": "hi"})
    whisperx.align = lambda *_args, **_kwargs: {
        "segments": [{"words": aligned_words}],
    }
    return whisperx


class WordAlignmentTests(unittest.TestCase):
    def test_aligns_all_words_in_script_order(self) -> None:
        aligned_words = [
            {"word": "नमस्ते", "start": 0.1, "end": 0.4, "score": 0.9},
            {"word": "दुनिया।", "start": 0.5, "end": 0.9, "score": 0.8},
        ]
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "narration.wav"
            create_test_wav(audio_path)
            with (
                patch("word_alignment._load_audio_16khz", return_value=object()),
                patch.dict(sys.modules, {"whisperx": fake_whisperx(aligned_words)}),
            ):
                result = align_word_timestamps(audio_path, "नमस्ते दुनिया।", "cpu")

        self.assertEqual([word["text"] for word in result], ["नमस्ते", "दुनिया।"])
        self.assertEqual(result[0]["start"], 0.1)
        self.assertEqual(result[1]["end"], 0.9)

    def test_rejects_missing_or_unaligned_words(self) -> None:
        aligned_words = [{"word": "नमस्ते", "start": 0.1, "end": 0.4}]
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "narration.wav"
            create_test_wav(audio_path)
            with (
                patch("word_alignment._load_audio_16khz", return_value=object()),
                patch.dict(sys.modules, {"whisperx": fake_whisperx(aligned_words)}),
            ):
                with self.assertRaisesRegex(RuntimeError, "missed narration words"):
                    align_word_timestamps(audio_path, "नमस्ते दुनिया।", "cpu")

                aligned_words[0]["word"] = "अलग"
                with self.assertRaisesRegex(RuntimeError, "text differs"):
                    align_word_timestamps(audio_path, "नमस्ते", "cpu")

    def test_rejects_words_without_real_timestamps(self) -> None:
        aligned_words = [{"word": "नमस्ते"}]
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "narration.wav"
            create_test_wav(audio_path)
            with (
                patch("word_alignment._load_audio_16khz", return_value=object()),
                patch.dict(sys.modules, {"whisperx": fake_whisperx(aligned_words)}),
            ):
                with self.assertRaisesRegex(RuntimeError, "did not produce start/end times"):
                    align_word_timestamps(audio_path, "नमस्ते", "cpu")

    def test_rejects_substantial_unaligned_audio_tail(self) -> None:
        # 20s WAV where aligned words end at 1.0s (19s unaligned tail > max(8, 1.6))
        aligned_words = [{"word": "नमस्ते", "start": 0.1, "end": 1.0, "score": 0.9}]
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "narration.wav"
            with wave.open(str(audio_path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\0\0" * (16000 * 20))
            with (
                patch("word_alignment._load_audio_16khz", return_value=object()),
                patch.dict(sys.modules, {"whisperx": fake_whisperx(aligned_words)}),
            ):
                with self.assertRaisesRegex(RuntimeError, "unaligned at the end"):
                    align_word_timestamps(audio_path, "नमस्ते", "cpu")

    def test_writes_machine_readable_words_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_path = root / "words.json"
            words = [{"text": "नमस्ते", "start": 0.1, "end": 0.4}]
            write_words_json(output_path, root / "narration.wav", root / "script.txt", words)
            data = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(data["audio_file"], "narration.wav")
        self.assertEqual(data["script_file"], "script.txt")
        self.assertEqual(data["alignment"]["model"], ALIGN_MODEL)
        self.assertEqual(data["words"], words)


if __name__ == "__main__":
    unittest.main()
