from io import StringIO
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, call, patch

import run
from word_alignment import ALIGN_MODEL, download_alignment_model


class RunnerSetupTests(unittest.TestCase):
    def test_pasted_multiline_script_is_saved_until_marker(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            script_path = Path(directory) / "script.txt"
            source = StringIO("पहली पंक्ति।\n\nदूसरी पंक्ति।\n###\nअतिरिक्त टेक्स्ट\n")
            result = run.read_pasted_script(script_path, source)

            self.assertEqual(result, "पहली पंक्ति।\n\nदूसरी पंक्ति।")
            self.assertEqual(script_path.read_text(encoding="utf-8"), result + "\n")

    def test_pasted_script_requires_devanagari(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            script_path = Path(directory) / "script.txt"
            with self.assertRaisesRegex(RuntimeError, "हिंदी"):
                run.read_pasted_script(script_path, StringIO("English only\n###\n"))
            self.assertFalse(script_path.exists())

    def test_auto_device_uses_cuda_when_torch_reports_it(self) -> None:
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertEqual(run.resolve_device("auto"), "cuda")

    def test_auto_device_falls_back_to_cpu_without_cuda(self) -> None:
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertEqual(run.resolve_device("auto"), "cpu")

    def test_cuda_engine_failure_falls_back_to_cpu_engine(self) -> None:
        cuda_error = RuntimeError("CUDA toolkit unavailable")
        with (
            patch.object(run, "resolve_device", return_value="cuda"),
            patch.object(run, "ensure_engine", side_effect=[cuda_error, Path("cpu-engine")]) as ensure_engine,
        ):
            device, executable = run.prepare_engine("auto")

        self.assertEqual(device, "cpu")
        self.assertEqual(executable, Path("cpu-engine"))
        self.assertEqual([call.args[0] for call in ensure_engine.call_args_list], ["cuda", "cpu"])

    def test_runtime_requirements_are_installed_from_project_manifest(self) -> None:
        with patch.object(run.subprocess, "run", return_value=types.SimpleNamespace(returncode=0)) as installer:
            run.install_runtime_requirements()

        command = installer.call_args.args[0]
        self.assertEqual(command[0:3], [sys.executable, "-m", "pip"])
        self.assertEqual(command[-2:], ["-r", str(run.BASE_DIR / "requirements-alignment.txt")])

    def test_hindi_alignment_model_is_prefetched(self) -> None:
        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = Mock()
        errors = types.ModuleType("huggingface_hub.errors")
        errors.HfHubHTTPError = type("HfHubHTTPError", (Exception,), {})
        errors.LocalEntryNotFoundError = type("LocalEntryNotFoundError", (errors.HfHubHTTPError,), {})
        with patch.dict(
            sys.modules,
            {"huggingface_hub": hub, "huggingface_hub.errors": errors},
        ):
            download_alignment_model()

        hub.snapshot_download.assert_called_once_with(repo_id=ALIGN_MODEL, local_files_only=True)

    def test_hindi_alignment_model_downloads_on_cache_miss(self) -> None:
        hub = types.ModuleType("huggingface_hub")
        cache_miss = type("LocalEntryNotFoundError", (Exception,), {})
        hub.snapshot_download = Mock(side_effect=[cache_miss(), None])
        errors = types.ModuleType("huggingface_hub.errors")
        errors.HfHubHTTPError = type("HfHubHTTPError", (Exception,), {})
        errors.LocalEntryNotFoundError = cache_miss
        with patch.dict(
            sys.modules,
            {"huggingface_hub": hub, "huggingface_hub.errors": errors},
        ):
            download_alignment_model()

        self.assertEqual(
            hub.snapshot_download.call_args_list,
            [
                call(repo_id=ALIGN_MODEL, local_files_only=True),
                call(repo_id=ALIGN_MODEL),
            ],
        )


if __name__ == "__main__":
    unittest.main()
