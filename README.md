
# VoxCPM2 Hindi Cloud — Hindi Narration & Word-Timestamp Runner

A lightweight, cloud-ready **Hindi (Devanagari) text-to-speech narration and forced word-alignment runner** powered by **OpenBMB VoxCPM2**.

Designed for **Kaggle GPUs**, **Google Cloud (GCP)**, and local machines. The project automatically prepares the inference engine, downloads the required models, generates Hindi narration, and creates word-level timestamps.

The repository includes the precompiled Linux x86_64 CUDA engine (`prebuilt/linux-x86_64-cuda/`) so Kaggle users skip CMake compilation, while multi-gigabyte GGUF models are downloaded automatically at runtime.

---

## Features

- **Powered by VoxCPM2:** Generates natural Hindi speech using `VoxCPM2-BaseLM-Q8_0.gguf` and `VoxCPM2-Acoustic-F16.gguf` through `llama.cpp-omni` (`voxcpm2-cli`).
- **GPU Acceleration:** Detects CUDA availability and builds the inference engine with `-DGGML_CUDA=ON` for the detected GPU architecture (Kaggle T4: `75-real`). When NVIDIA GPU hardware is present, CUDA is treated as a hard requirement and failures are reported clearly instead of silently falling back to CPU; CPU is used only when no GPU is available or `--device cpu` is requested. The runner automatically applies all upstream compatibility fixes (`CUDA::cuda_driver`, duplicate template instantiation, LocEnc graph chunking, MiniCPM `n_batch = 4096`, and C++20 `requires` keyword fix).
- **Cloud-Ready Setup:** Supports Kaggle, Google Cloud, and local Python environments.
- **Automatic Dependencies:** Installs dependencies from `requirements-alignment.txt` and prepares the inference engine.
- **Automatic Model Downloads:** Downloads the approximately 3.56 GB GGUF models and the Hindi alignment model from Hugging Face.
- **Hindi Word-Level Timestamps:** Generates `narration.wav` and `words.json` using WhisperX forced alignment with `theainerd/Wav2Vec2-large-xlsr-hindi`.
- **Script Chunking:** Groups adjacent script lines into larger chunks (approximately 360 characters) to reduce repeated inference overhead while preserving the original script text.
- **Mood / Style Tags:** Supports inline and standalone voice-style instructions, such as `(calm, gentle voice)`.
- **Alignment Safety Checks:** Checks for substantial unaligned audio at the end of the recording instead of silently accepting potentially incomplete timestamps.
- **Mandatory User Reference Voice Cloning:** No default voice audio is bundled; users record the short script in `default.txt` once and upload it via the built-in Drag & Drop uploader (automatically tuned and normalized).

---

## Quick Start: Kaggle (Free GPU — Recommended)

### 1. Create a Kaggle Notebook

Create a new notebook on Kaggle.

In the right-hand **Settings** panel, configure:

- **Accelerator:** GPU T4 x2 or GPU P100.
- **Internet:** ON (required for downloading models, dependencies, and engine sources).

Always work inside `/kaggle/working`. Do not run the project directly inside `/kaggle/input`, because it is read-only.

### 2. Cell 1 — Clone the Repository

Run this in your first Kaggle notebook cell:

```bash
!git clone https://github.com/Narwal-Software-Solutions/VoxCPM2-Hindi-Cloud.git /kaggle/working/VoxCPM2
%cd /kaggle/working/VoxCPM2
```

### 3. Cell 2 — Generate `script.txt` (Paste Your Story Inside the Triple Quotes)

Copy this cell, replace the Hindi text inside `story = """ ... """` with your full story, and run it:

```python
from pathlib import Path

story = """
# अपनी पूरी हिंदी कहानी नीचे पेस्ट करें (लाइनें अपने-आप क्रम से बोली जाएँगी)

नमस्ते! यह वॉक्स-सीपीएम 2 का हिंदी नरेशन टेस्ट है।
आज हम देखेंगे कि क्लाउड जीपीयू पर यह कितनी तेज़ी से काम करता है।
"""

Path("/kaggle/working/VoxCPM2/script.txt").write_text(
    story.strip() + "\n",
    encoding="utf-8",
)
print("script.txt saved successfully!")
```

> **Tip:** To run another story later in the same session, just edit the text inside `story = """ ... """`, re-run Cell 2, and re-run Cell 3. Models and the precompiled CUDA engine are already ready.

### 4. Cell 3 — Run Automatic Setup, Upload Reference Voice & Generate

Run this single command (`%run` runs inside the notebook kernel so the mandatory Drag & Drop reference voice uploader appears automatically inside the same cell):

```python
%run run.py --non-interactive
```

`run.py` automatically executes everything in order:

1. **Environment & GPU Check (First Step):** Checks immediately whether an NVIDIA GPU is attached. On Kaggle, if Accelerator is still `None`, it displays a clear alert asking you to select a GPU (`T4 x2` / `P100`) and stops before wasting time downloading packages or models.
2. **Python Requirements:** Installs/verifies `requirements-alignment.txt` (including `jupyter-ui-poll`) and confirms PyTorch CUDA works.
3. **Precompiled Engine Ready:** Uses the precompiled CUDA `voxcpm2-cli` already included inside `prebuilt/linux-x86_64-cuda/` (and published in GitHub Releases) and smoke-tests it (`--help` + `libggml-cuda`) immediately—**no CMake compilation required**.
4. **Model Downloads:** Downloads the ~3.56 GB VoxCPM2 GGUF models and the Hindi alignment model.
5. **Mandatory Reference Voice Upload (Drag & Drop):**
   There is **no default voice WAV** in this repository, so generation will wait here until you upload your own reference voice recorded from `default.txt` (unless a previously uploaded `custom_voice.wav` already exists in the current session, in which case you can click **Continue with Uploaded Voice** or drop a new file):
   - **Recording Rules Shown in the UI:**
     1. **Clean, Quiet Room:** Record in a silent room with zero background noise (no fan, AC, traffic, echo, or music).
     2. **Single Steady Pitch:** Maintain one consistent vocal pitch, volume, and speaking pace from start to end so the cloned voice does not shift mid-story.
     3. **Speak Exact `default.txt` Lines Using Expression Cues** *(do NOT speak the `[...]` tags aloud)*:
        ```text
        [calm & clear] सर्दियों में घर ठंडा, [emphasis] गर्मियों में तंदूर, [light laugh / sigh] और बिल हर महीने पहले से ऊंचा। [steady pitch] वजह आपकी दीवारें और छत हैं, [clear & firm] जो गर्मी को आने-जाने से रोक ही नहीं पातीं।
        ```
   - As soon as you drop/select your `.wav` / `.mp3` / `.m4a` file, a **loading spinner** shows upload & tuning progress (mono 16-bit PCM WAV + DC-offset removal + loudness normalization), pairs it with `default.txt`, and **narration generation starts automatically**.
6. **Generation & Alignment:** Synthesizes `script.txt` on GPU in exact line order and writes `narration.wav` and `words.json` in an isolated alignment process.

**Kaggle note:** The runner detects Kaggle/Colab automatically and uses the notebook's existing CUDA-enabled Python environment instead of creating a nested `.venv`.

### 5. Cell 4 — Play & Check Your Generated Audio

```python
from IPython.display import Audio, display

display(Audio("/kaggle/working/VoxCPM2/narration.wav"))
```

### First Run vs Subsequent Runs

On a fresh Kaggle session, the first run only installs Python requirements, verifies the prebuilt CUDA engine, and downloads the ~3.56 GB GGUF models + Hindi alignment model (no engine compilation wait). Subsequent runs in the same session reuse the cached models and dependencies immediately.

---

## Saving Outputs on Kaggle

After successful execution, the output files are saved in:

```text
/kaggle/working/VoxCPM2/
```

| File | Description |
|---|---|
| `narration.wav` | Final stitched Hindi narration audio |
| `words.json` | Word-level timestamps |
| `temp_segments/` | Intermediate audio segments, if retained |

### Check Audio Duration

```python
import soundfile as sf

audio_path = "/kaggle/working/VoxCPM2/narration.wav"

audio, sample_rate = sf.read(audio_path)

duration = len(audio) / sample_rate

print(f"Sample rate: {sample_rate} Hz")
print(f"Duration: {duration:.2f} seconds")
print(f"Duration: {duration / 60:.2f} minutes")
```

---

## Quick Start: Google Cloud (GCP) or Local Machine

### 1. Prerequisites

- Python 3.10–3.13.
- `pip` and `venv`.
- Git.
- CMake.
- A C/C++ compiler.
- NVIDIA driver and CUDA Toolkit, including `nvcc`, for CUDA acceleration.

On Google Cloud, a Deep Learning VM with a compatible PyTorch and CUDA image is recommended.

### 2. Clone the Repository

```bash
git clone https://github.com/Narwal-Software-Solutions/VoxCPM2-Hindi-Cloud.git

cd VoxCPM2-Hindi-Cloud
```

### 3. Run the Project

**Option A — Interactive Terminal Mode**

```bash
python3 run.py
```

Paste your Hindi narration into the terminal. Type `###` on a new line and press Enter to finish.

**Option B — Script File Mode**

Place your Hindi narration in `script.txt` and run:

```bash
python3 run.py --non-interactive
```

---

## Writing `script.txt`

The runner supports Hindi narration written in Devanagari.

### Script Rules

- Blank lines are ignored.
- Lines beginning with `#` are treated as comments.
- Markdown emphasis markers such as `**text**` and `__text__` are removed before synthesis.
- Mood/style instructions can be written inline or on a separate line.
- Adjacent lines are grouped into chunks of approximately 360 characters to reduce repeated inference overhead.
- Original narration text is preserved during grouping.
- A short pause is inserted between generated chunks.

### Example

```text
# Hindi narration example

(calm, gentle voice)
नमस्ते दोस्तों! आपका स्वागत है।

(excited, energetic voice)
आज हम एक बेहद रहस्यमयी जगह की कहानी सुनने वाले हैं।

(whispering, suspenseful voice)
लेकिन इस जगह पर एक ऐसा राज़ छिपा है, जिसे जानकर आप हैरान रह जाएंगे।
```

### Chunking Behavior

The runner groups adjacent script lines into moderate chunks, with a default target size of approximately 260 characters.

This reduces speaker drift on long generations while keeping synthesis fast.

Note on `(mood)` tags: when cloning your uploaded reference voice, parenthetical Voice-Design descriptions such as `(gentle voice)` are stripped automatically by default so the cloned speaker's identity and gender never drift mid-story (pass `--keep-mood-tags` if you intentionally want style control).

Important:

- Chunking does not shorten the script.
- Chunking does not guarantee a specific narration duration.
- Actual audio duration depends on the model, speaking rate, pauses, and generated output.
- The runner provides an approximate duration estimate based on the script's word count. This is an estimate, not a guaranteed final WAV duration.

---

## Custom Reference Voice (Required)

This repository does **not** include any default reference audio (`default.wav` is excluded via `.gitignore`). Before narration starts, you must upload your own recorded voice paired with:

```text
default.txt
```

### How to Record Your Reference Voice

1. **Clean, Quiet Room:** Record in a silent room with no fan, AC, traffic, background noise, or music.
2. **Maintain One Steady Pitch:** Keep your voice pitch, tone, and speaking pace steady from start to finish so the synthesized voice stays consistent across long scripts.
3. **Follow the Expression Tags (Do Not Speak `[...]` Words Aloud):** Speak the exact text of `default.txt` with these cues:

```text
[calm & clear] सर्दियों में घर ठंडा, [emphasis] गर्मियों में तंदूर, [light laugh / sigh] और बिल हर महीने पहले से ऊंचा। [steady pitch] वजह आपकी दीवारें और छत हैं, [clear & firm] जो गर्मी को आने-जाने से रोक ही नहीं पातीं।
```

Uploaded recordings are automatically tuned (mono 16-bit PCM WAV, DC-offset removal, and clean loudness normalization) and paired with `default.txt` before voice cloning.

If you are using CLI flags with a completely different audio/transcript pair:

**Method 1 — Reference WAV + Exact Transcript (CLI Override)**

```bash
python run.py --non-interactive \
  --prompt-wav my_voice.wav \
  --prompt-text "यह मेरी रिकॉर्ड की गई आवाज़ का सटीक टेक्स्ट है।"
```

**Method 2 — Reference WAV Only (CLI Override)**

```bash
python run.py --non-interactive --ref my_voice.wav
```

### Important Voice Prompt Note

The runner preserves the complete `default.txt` transcript and sends it together with your uploaded `custom_voice.wav`. Do not upload an audio clip saying different words while keeping `default.txt`: mismatched reference text and audio will corrupt voice cloning consistency. If you record custom lines, pass them explicitly via `--prompt-wav` + `--prompt-text`.

For best voice-cloning results:

- Use a clean reference recording.
- Avoid background music and noise.
- Provide an accurate transcript.
- Keep the reference audio and transcript synchronized.
- Prefer a natural, clearly spoken sample.

---

## All CLI Commands & Options

| Command / Flag | Description |
|---|---|
| `python run.py` | Interactive mode: paste Hindi text and finish with `###`. |
| `python run.py --non-interactive` | Read narration from `script.txt`. |
| `python run.py -f my_script.txt` | Read narration from a custom text file. |
| `python run.py --file my_script.txt` | Same as `-f`. |
| `python run.py -t "हिंदी पाठ"` | Synthesize text supplied directly through CLI. |
| `python run.py --text "हिंदी पाठ"` | Same as `-t`. |
| `python run.py -o out.wav` | Save audio to a custom WAV path. |
| `python run.py --output out.wav` | Same as `-o`. |
| `python run.py --device auto` | Automatically select CUDA or CPU. |
| `python run.py --device cuda` | Request CUDA acceleration. |
| `python run.py --device cpu` | Use CPU inference. |
| `python run.py --pause 0.35` | Set silence duration between generated chunks. |
| `python run.py --prompt-wav a.wav --prompt-text "..."` | Use custom voice reference audio and transcript (bypasses `default.txt` uploader). |
| `python run.py -r a.wav` | Use a reference WAV directly for voice cloning. |
| `python run.py --ref a.wav` | Same as `-r`. |
| `python run.py --steps 200 --timesteps 10` | Override decoding steps and CFM timesteps. |
| `python run.py --cfg 2.0 --temperature 1.0 --seed 42` | Configure CFG scale, noise temperature, and seed. |
| `python run.py --keep-segments` | Keep intermediate WAV segments in `temp_segments/`. |
| `python run.py --verbose` | Print detailed inference engine logs. |
| `python run.py --check-engine` | Verify the inference engine and display its help information. |
| `python run.py --rebuild-engine` | Force a clean rebuild of `voxcpm2-cli` from source. |
| `python run.py --reinstall-requirements` | Force re-installation of `requirements-alignment.txt`. |
| `python run.py --line-by-line` | Synthesize each script line separately with `--pause` between lines. |
| `python run.py --max-chunk-chars 260` | Set maximum chunk size when grouping adjacent lines (default: `260`). |
| `python run.py --keep-mood-tags` | Keep `(mood)` tags in text during voice cloning (disabled by default to prevent voice/gender switching). |

Run:

```bash
python run.py --help
```

to see the available options in your installed version.

---

## Output Format: `words.json`

The runner generates a JSON file containing the audio filename, script filename, alignment model information, and word-level timestamps.

### Example

```json
{
  "language": "hi",
  "audio_file": "narration.wav",
  "script_file": "script.txt",
  "alignment": {
    "method": "WhisperX forced alignment (wav2vec2 CTC; not speech transcription)",
    "model": "theainerd/Wav2Vec2-large-xlsr-hindi",
    "word_count": 2
  },
  "words": [
    {
      "text": "नमस्ते!",
      "start": 0.12,
      "end": 0.68,
      "score": 0.92
    },
    {
      "text": "दोस्तों!",
      "start": 0.70,
      "end": 1.05,
      "score": 0.88
    }
  ]
}
```

### Timestamp Information

Each word contains:

- `text`: The aligned word.
- `start`: Word start time in seconds.
- `end`: Word end time in seconds.
- `score`: Forced-alignment confidence score for that token (lower values are common for very short function words).

Timestamps are measured relative to the beginning of the final audio file.

### Forced Alignment Safety

The project uses WhisperX forced alignment with the Hindi wav2vec2 alignment model.

Forced alignment matches the supplied script against the audio to estimate word boundaries. It is **not an independent speech-recognition system** and does not verify that the generated audio actually contains the supplied words.

The updated alignment code includes safety checks:

- It checks whether the alignment produced usable word timestamps.
- It checks whether the final aligned word is reasonably close to the end of the audio.
- It raises an error if a substantial audio tail remains unaligned.
- It avoids silently writing apparently complete timestamps when alignment is incomplete.

These checks improve reliability but cannot guarantee that every spoken word is correct. For independent verification of spoken content, use an ASR transcription system.

---

## Troubleshooting

### 1. CUDA Is Not Available

Check CUDA availability:

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
```

If CUDA is unavailable, verify that the NVIDIA driver, CUDA-compatible PyTorch build, and CUDA Toolkit are installed correctly.

You can also try:

```bash
python run.py --device cpu
```

### 2. Engine Build Failure

Make sure the following tools are available:

```bash
git --version
cmake --version
nvcc --version
```

For CUDA builds, verify that your CUDA Toolkit and NVIDIA driver are compatible.

### 3. Kaggle Virtual Environment Errors

Kaggle environments may not support creating a nested Python virtual environment in the usual way.

The updated runner includes a Kaggle environment check to bypass unnecessary `.venv` creation.

### 4. GGML Graph or Inference Failure

The runner automatically applies idempotent compatibility patches to the cloned engine source before building:

- `CUDA::cuda_driver` imported target fallback for CUDA images where `libcuda.so` is outside CMake's default search paths.
- Removal of the duplicate `get_key_or_arr<std::array<uint32_t, 512>>` explicit instantiation that GCC rejects.
- Bounded LocEnc sequence chunking so long prompts plus long target chunks do not overflow the ggml graph node limit.
- MiniCPM llama context `n_batch = 4096` for continuation prefill while keeping the 512-token ubatch graph size.

Keep `custom_voice.wav` and `default.txt` complete and matching; record in a clean room with a steady pitch so the spoken audio matches `default.txt`. If a graph or CUDA error is still reported, keep the full error log and rebuild with `--verbose`. CUDA failures are intentionally not hidden behind a silent CPU fallback.

### 5. Alignment Fails

If alignment fails or the runner reports a substantial unaligned audio tail:

- Check that the generated WAV is valid.
- Check that the script matches the intended spoken narration.
- Inspect the generated audio.
- Consider using an independent ASR transcription to identify mismatches.

The runner intentionally avoids producing misleading timestamps when its alignment safety check fails.

### 6. Audio Is Longer Than Expected

The estimated duration is based on script word count and an approximate speaking rate.

The final WAV duration may differ because of:

- Model speaking speed.
- Pauses and chunk boundaries.
- Generated audio characteristics.
- Voice-reference influence.

Chunking reduces repeated inference overhead but does not enforce a fixed speech rate or exact duration.

---

## Credits & Third-Party Attributions

This project builds on and gives full credit to the original creators of the underlying AI models, inference engine, and alignment tools:

- **Original TTS Model Creators:** [**OpenBMB Team — VoxCPM / VoxCPM2**](https://github.com/OpenBMB/VoxCPM) (Apache License 2.0) — creators of the VoxCPM2 speech synthesis architecture and weights used by this runner.
- **GGUF Model Conversion:** [**DennisHuang648/VoxCPM2-GGUF**](https://huggingface.co/DennisHuang648/VoxCPM2-GGUF) — quantized GGUF weights downloaded at runtime, subject to OpenBMB VoxCPM2 Apache License 2.0 terms.
- **Native Inference Engine:** [**tc-mb/llama.cpp-omni**](https://github.com/tc-mb/llama.cpp-omni) & `llama.cpp` contributors (MIT License) — C++/GGML runtime and `voxcpm2-cli`.
- **Word-Level Forced Alignment:** [**WhisperX**](https://github.com/m-bain/whisperX) & [**theainerd/Wav2Vec2-large-xlsr-hindi**](https://huggingface.co/theainerd/Wav2Vec2-large-xlsr-hindi).

### Reference Voice & Cloning Responsibility (Important)

- **No Default Voice Bundled:** This repository does not include a pre-recorded default voice. Every user must record or supply their own reference voice matching `default.txt` (or supply `--prompt-wav` / `--prompt-text` / `--ref`).
- **Using Your Own Custom Reference Voice:**
  - If you record and clone **your own voice**, no third-party voice credit is needed.
  - If you upload or clone **someone else's voice**, **you (the user) are solely responsible** for obtaining proper permission/consent, giving credit to the voice owner, and complying with applicable laws. Neither Narwal Software Solutions nor the upstream model authors are responsible for unauthorized voice cloning by end users.

---

## License & Usage Terms

Copyright 2026 **Narwal Software Solutions**.

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)):

- **Free to Use:** Anyone may freely use, run, and adapt this project for personal or commercial work without fee.
- **Attribution Required & No Re-Copyrighting Original Work:** You **must preserve** all original copyright, upstream VoxCPM2/engine credits, and [NOTICE](NOTICE) attributions. You may **not** remove original attribution notices or claim/assert your own copyright ownership over this original runner, its prebuilt engine, or the underlying VoxCPM2 models.
