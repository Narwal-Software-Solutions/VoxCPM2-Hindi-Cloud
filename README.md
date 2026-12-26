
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
- **Custom Voice Cloning:** Supports a custom reference WAV and its corresponding transcript.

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

> **Tip:** To run another story later in the same session, just edit the text inside `story = """ ... """`, re-run Cell 2, and re-run Cell 4. Models and the precompiled CUDA engine are already ready.

### 4. Cell 3 (Optional) — Upload Your Own Reference Voice (Drag & Drop)

If you want to use the built-in default voice, you can **skip this cell**.

> **Important Condition for Custom Voice Recording:**
> To clone your own voice accurately, you **must record yourself speaking the exact text from `default.txt`** using the expression cues shown below (so the audio matches the expected tone, pauses, and laugh):
>
> ```text
> [surprised] अरे रुकिए! [thoughtful] क्या आपने सच में उस तूफ़ानी रात के शोर में किसी की दबी हुई आह सुनी, या बस घबराकर आँखें मूँद लीं? [sighs] सच कहूँ तो... यह कोई मज़ाक नहीं है; ज़िंदगी के सबसे कठिन मोड़ पर भी, [excited] एक गहरा भरोसा और खुलकर की गई हँसी... [laughing] सब कुछ बदल सकती है!
> ```
>
> *(Do not speak the bracketed words like `[surprised]` or `[laughing]` aloud—use them as acting cues while reading the Hindi text.)*

To choose **Yes (Upload Custom Voice)** with a browser **Drag & Drop** box or **No (Use Default Voice)**, run:

```python
import run
run.kaggle_voice_uploader()
```

- Select **Yes — Upload Custom Voice** and drag & drop your `.wav` / `.mp3` / `.m4a` recording onto the box. The runner automatically converts stereo → mono (16-bit PCM WAV), removes DC offset, normalizes volume without altering your voice, saves `custom_voice.wav`, and pairs it with `default.txt`.
- Select **No — Use Default Voice** (or skip this cell) to continue with `default.wav`.

### 5. Cell 4 — Run Automatic Setup, GPU Check & Generation

```bash
!python run.py --non-interactive
```

*(If you prefer pasting the script interactively at runtime instead of running Cell 2, run `!python run.py`, wait for setup + model downloads to finish, paste your Hindi text when prompted, and type `###` on a new line to start generation.)*

`run.py` automatically executes these 5 steps in order:

1. **Environment & GPU Check (First Step):** Checks immediately whether an NVIDIA GPU is attached. On Kaggle, if Accelerator is still `None`, it displays a clear alert asking you to select a GPU (`T4 x2` / `P100`) and stops before wasting time downloading packages or models.
2. **Python Requirements:** Installs/verifies `requirements-alignment.txt` and confirms PyTorch CUDA works.
3. **Precompiled Engine Ready:** Uses the precompiled CUDA `voxcpm2-cli` already included inside `prebuilt/linux-x86_64-cuda/` (and published in GitHub Releases) and smoke-tests it (`--help` + `libggml-cuda`) immediately—**no CMake compilation required**.
4. **Model Downloads:** Downloads the ~3.56 GB VoxCPM2 GGUF models and the Hindi alignment model.
5. **Script & Generation:** Reads `script.txt` (or prompts you to paste your story), synthesizes each chunk on GPU in exact line order, joins segments, and writes `narration.wav` and `words.json`.

**Kaggle note:** The runner detects Kaggle/Colab automatically and uses the notebook's existing CUDA-enabled Python environment instead of creating a nested `.venv`.

### 6. Cell 5 — Play & Check Your Generated Audio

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

The runner groups adjacent script lines into larger chunks, with a target size of approximately 360 characters.

This helps reduce the number of separate synthesis operations.

Important:

- Chunking does not shorten the script.
- Chunking does not guarantee a specific narration duration.
- Actual audio duration depends on the model, speaking rate, pauses, and generated output.
- The runner provides an approximate duration estimate based on the script's word count. This is an estimate, not a guaranteed final WAV duration.

---

## Custom Voice Cloning

By default, the runner uses:

```text
default.wav
default.txt
```

These files should be located beside `run.py`.

### Use Your Own Voice

**Important:** When recording your own reference audio for `custom_voice.wav` (via `run.kaggle_voice_uploader()` or interactive prompt), speak the exact text in `default.txt` using these expression cues:

```text
[surprised] अरे रुकिए! [thoughtful] क्या आपने सच में उस तूफ़ानी रात के शोर में किसी की दबी हुई आह सुनी, या बस घबराकर आँखें मूँद लीं? [sighs] सच कहूँ तो... यह कोई मज़ाक नहीं है; ज़िंदगी के सबसे कठिन मोड़ पर भी, [excited] एक गहरा भरोसा और खुलकर की गई हँसी... [laughing] सब कुछ बदल सकती है!
```

Uploaded recordings are automatically tuned (mono 16-bit PCM WAV, DC-offset removal, and clean loudness normalization) before voice cloning.

If you are using CLI flags with a completely different script/audio pair:

**Method 1 — Reference WAV + Exact Transcript (Recommended)**

```bash
python run.py --non-interactive \
  --prompt-wav my_voice.wav \
  --prompt-text "यह मेरी रिकॉर्ड की गई आवाज़ का सटीक टेक्स्ट है।"
```

**Method 2 — Reference WAV Only**

```bash
python run.py --non-interactive --ref my_voice.wav
```

You can also replace `default.wav` and `default.txt` with your own reference recording and its matching transcript.

### Important Voice Prompt Note

The runner preserves the complete `default.txt` transcript and sends it together with `default.wav`. Do not shorten the transcript: truncating it would no longer match the reference audio and would corrupt voice cloning consistency. Replace both files together only when you have a matching recording and exact transcript.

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
| `python run.py --prompt-wav a.wav --prompt-text "..."` | Use custom voice reference audio and transcript. |
| `python run.py -r a.wav` | Use a reference WAV for voice cloning. |
| `python run.py --ref a.wav` | Same as `-r`. |
| `python run.py --default-voice` | Force `default.wav` / `default.txt` without prompting or using `custom_voice.wav`. |
| `python run.py --steps 200 --timesteps 10` | Override decoding steps and CFM timesteps. |
| `python run.py --cfg 2.0 --temperature 1.0 --seed 42` | Configure CFG scale, noise temperature, and seed. |
| `python run.py --keep-segments` | Keep intermediate WAV segments in `temp_segments/`. |
| `python run.py --verbose` | Print detailed inference engine logs. |
| `python run.py --check-engine` | Verify the inference engine and display its help information. |
| `python run.py --rebuild-engine` | Force a clean rebuild of `voxcpm2-cli` from source. |
| `python run.py --reinstall-requirements` | Force re-installation of `requirements-alignment.txt`. |
| `python run.py --line-by-line` | Synthesize each script line separately with `--pause` between lines. |
| `python run.py --max-chunk-chars 260` | Set maximum chunk size when grouping adjacent lines (default: `360`). |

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

Keep `default.wav` and `default.txt` complete and matching; do not truncate the reference transcript. If a graph or CUDA error is still reported, keep the full error log and rebuild with `--verbose`. CUDA failures are intentionally not hidden behind a silent CPU fallback.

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

- **Default Voice (`default.wav` / `default.txt`) — Conditional ElevenLabs Credit:**
  The included sample reference voice (`default.wav`) was generated using **[ElevenLabs](https://elevenlabs.io/)**.
  - **If you use `default.wav`** to generate audio, **you MUST credit ElevenLabs** and follow ElevenLabs' Terms of Service.
  - **If you do NOT use `default.wav`** (and instead upload your own voice), ElevenLabs credit is **not required**.
- **Using Your Own Custom Reference Voice:**
  - If you upload and clone **your own voice**, no third-party voice credit is needed.
  - If you upload or clone **someone else's voice**, **you (the user) are solely responsible** for obtaining proper permission/consent, giving credit to the voice owner, and complying with applicable laws. Neither Narwal Software Solutions nor the upstream model authors are responsible for unauthorized voice cloning by end users.

---

## License & Usage Terms

Copyright 2026 **Narwal Software Solutions**.

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)):

- **Free to Use:** Anyone may freely use, run, and adapt this project for personal or commercial work without fee.
- **Attribution Required & No Re-Copyrighting Original Work:** You **must preserve** all original copyright, upstream VoxCPM2/engine credits, and [NOTICE](NOTICE) attributions. You may **not** remove original attribution notices or claim/assert your own copyright ownership over this original runner, its prebuilt engine, or the underlying VoxCPM2 models.
