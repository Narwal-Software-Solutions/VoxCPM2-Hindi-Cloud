from io import StringIO
import json
import os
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

    def test_cuda_engine_failure_does_not_fall_back_to_cpu(self) -> None:
        cuda_error = RuntimeError("CUDA toolkit unavailable")
        with (
            patch.object(run, "resolve_device", return_value="cuda"),
            patch.object(run, "ensure_engine", side_effect=cuda_error) as ensure_engine,
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA toolkit unavailable"):
                run.prepare_engine("auto")

        ensure_engine.assert_called_once_with("cuda")

    def test_explicit_cuda_request_fails_when_cuda_unavailable(self) -> None:
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaisesRegex(RuntimeError, "Refusing to fall back to CPU"):
                run.resolve_device("cuda")

    def test_cuda_architectures_uses_t4_real_arch(self) -> None:
        fake_torch = types.ModuleType("torch")
        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_capability=lambda _index: (7, 5),
        )
        fake_torch.cuda = fake_cuda
        with (
            patch.dict(sys.modules, {"torch": fake_torch}),
            patch.dict(run.os.environ, {}, clear=False),
        ):
            run.os.environ.pop("VOXCPM2_CUDA_ARCHITECTURES", None)
            self.assertEqual(run.cuda_architectures(), "75-real")

    def test_engine_source_cuda_driver_patch_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cmake_file = root / "ggml/src/ggml-cuda/CMakeLists.txt"
            cmake_file.parent.mkdir(parents=True)
            cmake_file.write_text(
                "cmake_minimum_required(VERSION 3.18)\n"
                "find_package(CUDAToolkit)\n"
                "target_link_libraries(ggml-cuda PRIVATE CUDA::cuda_driver)\n",
                encoding="utf-8",
            )

            run.patch_engine_source(root)
            first = cmake_file.read_text(encoding="utf-8")
            run.patch_engine_source(root)

            self.assertEqual(cmake_file.read_text(encoding="utf-8"), first)
            self.assertIn("VOXCPM2_CUDA_DRIVER_FIX", first)
            self.assertIn("VOXCPM2_CUDA_DRIVER_LIBRARY", first)
            self.assertTrue(
                (cmake_file.parent / (cmake_file.name + ".before_voxcpm2_cuda_driver_fix.bak")).is_file()
            )

    def test_engine_source_removes_duplicate_get_key_or_arr_instantiation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            loader = root / "src/llama-model-loader.cpp"
            loader.parent.mkdir(parents=True)
            max_layers = (
                "    template bool llama_model_loader::get_key_or_arr"
                "<std::array<uint32_t, LLAMA_MAX_LAYERS>>(enum llm_kv kid, "
                "std::array<uint32_t, LLAMA_MAX_LAYERS> & result, "
                "uint32_t n, bool required);\n"
            )
            duplicate = (
                "    template bool llama_model_loader::get_key_or_arr"
                "<std::array<uint32_t, 512>>(enum llm_kv kid, "
                "std::array<uint32_t, 512> & result, uint32_t n, "
                "bool required);\n"
            )
            loader.write_text(
                "namespace {\n" + max_layers + duplicate + "}\n",
                encoding="utf-8",
            )

            run.patch_engine_source(root)
            first = loader.read_text(encoding="utf-8")
            run.patch_engine_source(root)

            self.assertEqual(loader.read_text(encoding="utf-8"), first)
            self.assertIn("LLAMA_MAX_LAYERS>>", first)
            self.assertNotIn("std::array<uint32_t, 512>>", first)
            self.assertTrue(
                (loader.parent / (loader.name + ".before_voxcpm2_duplicate_instantiation_fix.bak")).is_file()
            )

    def test_engine_source_chunks_locenc_sequence_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / "tools/omni/voxcpm2/voxcpm2_runtime.cpp"
            runtime.parent.mkdir(parents=True)
            original = '''std::vector<float> VoxCPM2Runtime::run_locenc_sequence(const std::vector<float> & feat, int seq_len) {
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
            runtime.write_text(original + "\n", encoding="utf-8")

            run.patch_engine_source(root)
            first = runtime.read_text(encoding="utf-8")
            run.patch_engine_source(root)

            self.assertEqual(runtime.read_text(encoding="utf-8"), first)
            self.assertIn("VOXCPM2_LOCENC_CHUNK_FIX", first)
            self.assertIn("kLocEncChunk", first)
            self.assertIn("loc_enc.forward_patch(ctx, input)", first)
            self.assertIn("for (int start = 0; start < seq_len; start += kLocEncChunk)", first)
            self.assertTrue(
                (runtime.parent / (runtime.name + ".before_voxcpm2_locenc_chunk_fix.bak")).is_file()
            )

    def test_engine_source_raises_minicpm_prefill_batch_limit_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            llm = root / "tools/omni/voxcpm2/voxcpm2_llm.cpp"
            llm.parent.mkdir(parents=True)
            llm.write_text(
                "struct llama_context_params cparams_local = llama_context_default_params();\n"
                "    cparams_local.n_ctx       = 32768;\n"
                "    cparams_local.n_batch     = 1024;\n"
                "    cparams_local.embeddings  = true;\n",
                encoding="utf-8",
            )

            run.patch_engine_source(root)
            first = llm.read_text(encoding="utf-8")
            run.patch_engine_source(root)

            self.assertEqual(llm.read_text(encoding="utf-8"), first)
            self.assertIn("VOXCPM2_MINICPM_N_BATCH_FIX", first)
            self.assertIn("cparams_local.n_batch     = 4096;", first)
            self.assertNotIn("cparams_local.n_batch     = 1024;", first)
            self.assertTrue(
                (llm.parent / (llm.name + ".before_voxcpm2_minicpm_n_batch_fix.bak")).is_file()
            )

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

    def test_group_script_lines_splits_long_single_line_preserving_words(self) -> None:
        long_line = " ".join(
            [f"यह वाक्य संख्या {idx} है जो हिंदी में लिखा गया है।" for idx in range(1, 20)]
        )
        chunks = run.group_script_lines([(None, long_line)], max_chars=120)

        self.assertGreater(len(chunks), 3)
        for mood, chunk_text in chunks:
            self.assertIsNone(mood)
            self.assertLessEqual(len(chunk_text), 120)
        reconstructed = " ".join(chunk for _, chunk in chunks)
        self.assertEqual(reconstructed.split(), long_line.split())

    def test_patch_engine_source_fails_loudly_on_upstream_drift(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            llm = root / "tools/omni/voxcpm2/voxcpm2_llm.cpp"
            llm.parent.mkdir(parents=True)
            llm.write_text("    cparams_local.n_batch = 999;\n", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "Compatibility patch failed"):
                run.patch_engine_source(root)

    def test_ensure_models_rejects_corrupt_non_gguf_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_lm = root / run.PREFERRED_BASELM
            acoustic = root / run.PREFERRED_ACOUSTIC
            bad_bytes = b"<html>error</html>" + (b"\x00" * run.MIN_MODEL_BYTES)
            base_lm.write_bytes(bad_bytes)
            acoustic.write_bytes(b"GGUF" + (b"\x00" * run.MIN_MODEL_BYTES))

            with patch.object(run, "BASE_DIR", root):
                with self.assertRaisesRegex(RuntimeError, "मान्य GGUF फ़ाइल नहीं है"):
                    run.ensure_models(allow_download=False)

    def test_find_cuda_compiler_falls_back_to_cuda_home(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cuda_home = Path(directory)
            nvcc = cuda_home / "bin" / ("nvcc.exe" if sys.platform.startswith("win") else "nvcc")
            nvcc.parent.mkdir(parents=True)
            nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
            nvcc.chmod(0o755)

            with (
                patch.object(run.shutil, "which", return_value=None),
                patch.dict(run.os.environ, {"CUDA_HOME": str(cuda_home)}, clear=False),
            ):
                self.assertEqual(run.find_cuda_compiler(), nvcc)

    def test_describe_returncode_and_diagnose_sigabrt(self) -> None:
        self.assertIn("SIGABRT", run.describe_returncode(-6))
        diag = run.diagnose_engine_failure(9, -6, "GGML_ASSERT failed", "cuda")
        self.assertIn("SIGABRT", diag)
        self.assertIn("--rebuild-engine", diag)

    def test_engine_source_renames_cpp20_requires_keyword_idempotently(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            quant = root / "src/llama-quant.cpp"
            quant.parent.mkdir(parents=True)
            quant.write_text(
                '            static const char * requires[] = { "moe.expert_major_packed_v1" };\n'
                '            gguf_set_arr_str(ctx_outs[0].get(), "les.moe.requires", requires, 1);\n',
                encoding="utf-8",
            )

            run.patch_engine_source(root)
            first = quant.read_text(encoding="utf-8")
            run.patch_engine_source(root)

            self.assertEqual(quant.read_text(encoding="utf-8"), first)
            self.assertIn("VOXCPM2_QUANT_CXX20_FIX", first)
            self.assertIn("les_requires", first)
            self.assertTrue(
                (quant.parent / (quant.name + ".before_voxcpm2_quant_cxx20_fix.bak")).is_file()
            )

    def test_download_file_retries_after_incomplete_transfer(self) -> None:
        class FakeResp:
            def __init__(self, payload: bytes, total: int) -> None:
                self._payload = payload
                self._offset = 0
                self.headers = {"Content-Length": str(total)}

            def read(self, size: int) -> bytes:
                chunk = self._payload[self._offset : self._offset + size]
                self._offset += len(chunk)
                return chunk

            def __enter__(self) -> "FakeResp":
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        responses = [FakeResp(b"abc", 6), FakeResp(b"abcdef", 6)]
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "model.gguf"
            with (
                patch.object(run.request, "urlopen", side_effect=responses),
                patch.object(run.time, "sleep"),
            ):
                run.download_file("https://example.com/model.gguf", dest, max_attempts=2)

            self.assertEqual(dest.read_bytes(), b"abcdef")

    def test_build_command_locks_cloning_and_handles_mood_safely(self) -> None:
        exe = Path("/tmp/voxcpm2-cli")
        base = Path("/tmp/base.gguf")
        ac = Path("/tmp/ac.gguf")
        prompt_wav = Path("/tmp/default.wav")

        plain_cmd = run.build_command(
            exe=exe, device="cuda", base_lm=base, acoustic=ac,
            text="नमस्ते दुनिया।", mood=None, output_wav=Path("/tmp/out.wav"),
            ref_audio=None, prompt_wav=prompt_wav, prompt_text="रेफरेंस।",
            steps=None, timesteps=None, cfg=None, temperature=None, seed=None,
        )
        self.assertEqual(plain_cmd[plain_cmd.index("-t") + 1], " नमस्ते दुनिया।")
        self.assertIn("--prompt-wav", plain_cmd)
        self.assertEqual(plain_cmd[plain_cmd.index("--cfg") + 1], "2.5")
        self.assertEqual(plain_cmd[plain_cmd.index("--seed") + 1], "42")
        self.assertEqual(plain_cmd[plain_cmd.index("--steps") + 1], "45")

        # By default, voice-cloning mode strips (mood) tags so Voice-Design descriptors
        # cannot override the reference speaker's voice/gender.
        stripped_mood_cmd = run.build_command(
            exe=exe, device="cuda", base_lm=base, acoustic=ac,
            text="नमस्ते दुनिया।", mood="calm voice", output_wav=Path("/tmp/out.wav"),
            ref_audio=prompt_wav, prompt_wav=None, prompt_text=None,
            steps=None, timesteps=None, cfg=None, temperature=None, seed=None,
        )
        self.assertEqual(stripped_mood_cmd[stripped_mood_cmd.index("-t") + 1], "नमस्ते दुनिया।")
        self.assertIn("-r", stripped_mood_cmd)

        opt_in_mood_cmd = run.build_command(
            exe=exe, device="cuda", base_lm=base, acoustic=ac,
            text="नमस्ते दुनिया।", mood="calm voice", output_wav=Path("/tmp/out.wav"),
            ref_audio=None, prompt_wav=prompt_wav, prompt_text="रेफरेंस।",
            steps=None, timesteps=None, cfg=None, temperature=None, seed=None,
            keep_mood_tags=True,
        )
        self.assertEqual(opt_in_mood_cmd[opt_in_mood_cmd.index("-t") + 1], "(calm voice)नमस्ते दुनिया।")
        self.assertIn("-r", opt_in_mood_cmd)
        self.assertNotIn("--prompt-wav", opt_in_mood_cmd)
        self.assertNotIn("--prompt-text", opt_in_mood_cmd)

    def test_preflight_gpu_check_stops_early_on_kaggle_without_gpu(self) -> None:
        with (
            patch.object(run, "has_nvidia_gpu", return_value=False),
            patch.object(run, "is_kaggle_env", return_value=True),
            patch.object(run, "notify_gpu_required") as notify_mock,
        ):
            with self.assertRaisesRegex(RuntimeError, "Accelerator"):
                run.preflight_gpu_check("auto")
        notify_mock.assert_called_once()

    def test_preflight_gpu_check_passes_when_gpu_present(self) -> None:
        with patch.object(run, "has_nvidia_gpu", return_value=True):
            self.assertEqual(run.preflight_gpu_check("auto"), "cuda")

    def test_ensure_engine_prefers_verified_prebuilt_without_compiling(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prebuilt_dir = root / "prebuilt" / "cuda"
            prebuilt_dir.mkdir(parents=True)
            exe = prebuilt_dir / ("voxcpm2-cli.exe" if sys.platform.startswith("win") else "voxcpm2-cli")
            exe.write_text("#!/bin/sh\necho 'VoxCPM2 CLI'\n", encoding="utf-8")
            exe.chmod(0o755)
            if not sys.platform.startswith("win") and sys.platform != "darwin":
                (prebuilt_dir / "libggml-cuda.so.0").write_bytes(b"ELF")

            with (
                patch.object(run, "BASE_DIR", root),
                patch.object(run, "PREBUILT_DIR", root / "prebuilt"),
                patch.object(run, "ENGINE_DIR", root / "engine"),
                patch.object(run, "try_clone_and_build") as build_mock,
                patch.object(run, "try_download_prebuilt_cuda_engine") as dl_mock,
                patch.object(
                    run.subprocess,
                    "run",
                    return_value=types.SimpleNamespace(returncode=1, stdout="VoxCPM2 CLI", stderr=""),
                ),
            ):
                found = run.ensure_engine("cuda")

            self.assertEqual(found, exe)
            build_mock.assert_not_called()
            dl_mock.assert_not_called()

    def test_repo_includes_prebuilt_kaggle_cuda_engine(self) -> None:
        prebuilt = run.PREBUILT_DIR / "linux-x86_64-cuda"
        self.assertTrue((prebuilt / "voxcpm2-cli").is_file())
        self.assertTrue(any(prebuilt.glob("libggml-cuda*.so*")))

    def test_build_subprocess_env_discovers_nvidia_pip_lib_dirs(self) -> None:
        if sys.platform.startswith("win") or sys.platform == "darwin":
            return
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nv_root = root / "nvidia"
            cublas_lib = nv_root / "cublas" / "lib"
            cublas_lib.mkdir(parents=True)
            fake_spec = types.SimpleNamespace(submodule_search_locations=[str(nv_root)])
            with patch.object(run.importlib.util, "find_spec", return_value=fake_spec):
                env = run.build_subprocess_env(extra_lib_dir=root)
            ld_parts = env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
            self.assertIn(str(root), ld_parts)
            self.assertIn(str(cublas_lib), ld_parts)

    def test_resolve_voice_selection_requires_reference_voice_paired_with_default_txt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            default_txt = root / "default.txt"
            default_txt.write_text("सैंपल रेफरेंस।", encoding="utf-8")
            custom_wav = root / "custom_voice.wav"
            custom_txt = root / "custom_voice.txt"

            with (
                patch.object(run, "DEFAULT_PROMPT_TEXT", default_txt),
                patch.object(run, "CUSTOM_VOICE_AUDIO", custom_wav),
                patch.object(run, "CUSTOM_VOICE_TEXT", custom_txt),
                patch.object(run, "_in_notebook_kernel", return_value=False),
            ):
                base_args = types.SimpleNamespace(
                    ref=None,
                    prompt_wav=None,
                    prompt_text=None,
                    non_interactive=True,
                )

                # No custom upload and non-interactive -> must fail (no default voice bundled)
                with self.assertRaisesRegex(RuntimeError, "डिफ़ॉल्ट रेफ़रेंस वॉइस उपलब्ध नहीं है"):
                    run.resolve_voice_selection(base_args)

                # Uploaded custom_voice.wav -> locks speaker with -r reference-isolation mode
                custom_wav.write_bytes(b"RIFF")
                custom_txt.write_text("स्टेल टेक्स्ट।", encoding="utf-8")
                use_def, ref, pwav, ptxt = run.resolve_voice_selection(base_args)
                self.assertFalse(use_def)
                self.assertEqual(ref, custom_wav.resolve())
                self.assertIsNone(pwav)
                self.assertIsNone(ptxt)
                self.assertFalse(custom_txt.exists())

                # Interactive prompt without path -> must fail instead of falling back to default
                custom_wav.unlink()
                inter_args = types.SimpleNamespace(**{**vars(base_args), "non_interactive": False})
                with (
                    patch.object(run, "open_voice_upload_dialog", return_value=(None, None)),
                    self.assertRaisesRegex(RuntimeError, "रेफ़रेंस वॉइस नहीं दी गई"),
                ):
                    run.resolve_voice_selection(inter_args, stream=StringIO("\n"))

    def test_get_recording_prompt_with_cues_matches_default_txt(self) -> None:
        cues = run.get_recording_prompt_with_cues()
        self.assertIn("[", cues)
        self.assertIn("सर्दियों में घर ठंडा", cues)
        self.assertNotIn("[", run.DEFAULT_PROMPT_TEXT.read_text(encoding="utf-8"))

    def test_prepare_custom_voice_wav_resamples_to_16k_trims_silence_and_normalizes(self) -> None:
        import array, math, wave
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / "src_stereo_32k.wav"
            dest = root / "custom_voice.wav"
            sr = 32000
            frames = array.array("h")
            # 0.25s silence + 0.30s tone + 0.35s trailing silence
            for _ in range(int(sr * 0.25)):
                frames.extend([0, 0])
            for i in range(int(sr * 0.30)):
                sample = int(900 * math.sin(2.0 * math.pi * 220.0 * i / sr))
                frames.extend([sample, sample])
            for _ in range(int(sr * 0.35)):
                frames.extend([0, 0])
            with wave.open(str(src), "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(frames.tobytes())

            out = run.prepare_custom_voice_wav(src, dest)
            self.assertEqual(out, dest)
            self.assertTrue(run._is_valid_pcm16_wav(dest))
            with wave.open(str(dest), "rb") as w:
                self.assertEqual(w.getnchannels(), 1)
                self.assertEqual(w.getsampwidth(), 2)
                self.assertEqual(w.getframerate(), 16000)
                dur = w.getnframes() / w.getframerate()
                out_samples = array.array("h")
                out_samples.frombytes(w.readframes(w.getnframes()))
            self.assertLess(dur, 0.45)
            self.assertGreater(dur, 0.28)
            peak = max(abs(x) for x in out_samples) / 32768.0
            self.assertGreater(peak, 0.08)
            self.assertLessEqual(peak, 0.92)

    def test_extract_uploaded_audio_supports_ipywidgets_v7_and_v8(self) -> None:
        v7 = {"voice.wav": {"content": b"RIFFDATA"}}
        self.assertEqual(run._extract_uploaded_audio(v7), ("voice.wav", b"RIFFDATA"))

        v8 = ({"name": "voice.mp3", "content": memoryview(b"MP3DATA")},)
        self.assertEqual(run._extract_uploaded_audio(v8), ("voice.mp3", b"MP3DATA"))

        self.assertIsNone(run._extract_uploaded_audio(()))

    def test_resolve_voice_selection_uses_notebook_blocking_uploader(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            default_txt = root / "default.txt"
            custom_wav = root / "custom_voice.wav"
            custom_txt = root / "custom_voice.txt"
            default_txt.write_text("रेफरेंस टेक्स्ट", encoding="utf-8")
            custom_wav.write_bytes(b"RIFF")

            args = types.SimpleNamespace(
                ref=None,
                prompt_wav=None,
                prompt_text=None,
                non_interactive=True,
            )

            with (
                patch.object(run, "DEFAULT_PROMPT_TEXT", default_txt),
                patch.object(run, "CUSTOM_VOICE_AUDIO", custom_wav),
                patch.object(run, "CUSTOM_VOICE_TEXT", custom_txt),
                patch.object(run, "_in_notebook_kernel", return_value=True),
                patch.object(run, "kaggle_voice_uploader", return_value=True) as uploader_mock,
            ):
                use_def, ref, pwav, ptxt = run.resolve_voice_selection(args)

            uploader_mock.assert_called_once_with(blocking=True)
            self.assertFalse(use_def)
            self.assertEqual(ref, custom_wav.resolve())
            self.assertIsNone(pwav)
            self.assertIsNone(ptxt)

    def test_install_runtime_requirements_only_installs_missing_ui_poll_without_deps(self) -> None:
        with (
            patch.object(run, "_missing_runtime_modules", return_value=["jupyter_ui_poll"]),
            patch.object(run.subprocess, "run", return_value=types.SimpleNamespace(returncode=0)) as installer,
        ):
            run.install_runtime_requirements()

        command = installer.call_args.args[0]
        self.assertIn("--no-deps", command)
        self.assertIn("jupyter-ui-poll>=1.0.0", command)
        self.assertNotIn("-r", command)

    def test_prefetch_and_align_run_in_isolated_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio_path = root / "narration.wav"
            script_path = root / "script.txt"
            words_path = root / "words.json"
            audio_path.write_bytes(b"RIFF")
            script_path.write_text("नमस्ते दुनिया", encoding="utf-8")

            def fake_subproc(cmd, **kwargs):
                if "--output" in cmd:
                    narration_idx = cmd.index("--narration-file") + 1
                    self.assertEqual(
                        Path(cmd[narration_idx]).read_text(encoding="utf-8"),
                        "नमस्ते दुनिया",
                    )
                    out_idx = cmd.index("--output") + 1
                    Path(cmd[out_idx]).write_text(
                        json.dumps({"words": [{"text": "नमस्ते"}, {"text": "दुनिया"}]}),
                        encoding="utf-8",
                    )
                return types.SimpleNamespace(returncode=0)

            with patch.object(run.subprocess, "run", side_effect=fake_subproc) as runner:
                run.prefetch_alignment_in_subprocess()
                count = run.align_words_in_subprocess(
                    audio_path,
                    script_path,
                    words_path,
                    "नमस्ते दुनिया",
                    "cuda",
                )

            self.assertEqual(count, 2)
            self.assertEqual(runner.call_count, 2)
            self.assertIn("--prefetch-only", runner.call_args_list[0].args[0])
            self.assertIn("--audio", runner.call_args_list[1].args[0])

    def test_synthesize_chunk_recovers_from_locenc_ndim_abort_by_splitting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seg_wav = root / "seg_005.wav"
            calls: list[str] = []

            def fake_cli(cmd, **kwargs):
                txt = cmd[cmd.index("-t") + 1]
                out = Path(cmd[cmd.index("-o") + 1])
                calls.append(txt)
                if len(calls) == 1:
                    return types.SimpleNamespace(
                        returncode=-6,
                        stdout="",
                        stderr="GGML_ASSERT(ggml_n_dims(input) == 3) failed",
                    )
                out.write_bytes(b"RIFF" + b"\x00" * 60)
                return types.SimpleNamespace(
                    returncode=0,
                    stdout="",
                    stderr="Audio: 1.50s, 72000 samples, 48000 Hz\nElapsed: 1.0s\n",
                )

            speech = (
                "दोनों भागते हुए टावर की छत पर पहुँचे। "
                "नीचे पूरी खाई में सैकड़ों चमकती आँखें दिखाई दे रही थीं। "
                "तभी रेडियो से आवाज़ आई।"
            )
            with patch.object(run.subprocess, "run", side_effect=fake_cli):
                parts = run.synthesize_chunk_with_recovery(
                    idx_label="5",
                    chunk_num=5,
                    speech=speech,
                    mood=None,
                    seg_base_path=seg_wav,
                    exe=root / "voxcpm2-cli",
                    device="cuda",
                    base_lm=root / "base.gguf",
                    acoustic=root / "ac.gguf",
                    ref_audio=root / "custom_voice.wav",
                    prompt_wav=None,
                    prompt_text=None,
                    steps=None,
                    timesteps=None,
                    cfg=None,
                    temperature=None,
                    seed=None,
                    keep_mood_tags=False,
                    engine_env={},
                    verbose=False,
                )

            self.assertGreaterEqual(len(parts), 2)
            self.assertEqual(" ".join(calls[1:]), speech)


if __name__ == "__main__":
    unittest.main()
