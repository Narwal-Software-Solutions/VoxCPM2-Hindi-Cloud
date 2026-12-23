# VoxCPM2 Hindi Cloud — Hindi Narration & Word-Timestamp Runner

A lightweight, cloud-ready **Hindi (Devanagari) text-to-speech narration and forced word-alignment runner** powered by **OpenBMB VoxCPM2**.

Designed specifically to run smoothly on **Kaggle GPUs**, **Google Cloud (GCP)**, or local machines—without bloating your Git repository with multi-gigabyte model weights or OS-specific compiled binaries.

---

## Features

- **Powered by VoxCPM2:** Synthesizes natural Hindi speech using `VoxCPM2-BaseLM-Q8_0.gguf` and `VoxCPM2-Acoustic-F16.gguf` via `llama.cpp-omni` (`voxcpm2-cli`).
- **Cloud & GPU Ready:** Automatically detects CUDA GPUs, builds `voxcpm2-cli` with `-DGGML_CUDA=ON`, and falls back to CPU cleanly if CUDA is unavailable.
- **Zero-Bloat Setup:** First run automatically creates a local `.venv`, installs dependencies (`requirements-alignment.txt`), builds/fetches the engine, and downloads the ~3.56 GB GGUF models + Hindi alignment model from Hugging Face.
- **Exact Word-Level Timestamps:** Generates `narration.wav` alongside `words.json` containing word-by-word `start` and `end` times (in seconds) using WhisperX forced alignment (`theainerd/Wav2Vec2-large-xlsr-hindi`).
- **Mood / Style Tags:** Supports inline or per-line style/emotion tags in your script (e.g., `(calm voice)`).

---

## Quick Start: Kaggle (Free GPU — Recommended)

1. Create a new **Kaggle Notebook**.
2. In the right-hand **Settings** panel, configure:
   - **Accelerator:** `GPU T4 x2` or `GPU P100`
   - **Internet:** `ON` *(required on first run to download models & build the CUDA engine)*
3. Always work inside `/kaggle/working` (do **not** run inside `/kaggle/input`, which is read-only). Run these commands in notebook cells:

```bash
# 1. Clone the repository
!git clone https://github.com/Narwal-Software-Solutions/VoxCPM2-Hindi-Cloud.git /kaggle/working/VoxCPM2
%cd /kaggle/working/VoxCPM2
```

```python
# 2. Create your Hindi narration script (script.txt)
%%writefile /kaggle/working/VoxCPM2/script.txt
# Lines starting with # are comments and are ignored.
नमस्ते! यह वॉक्स-सीपीएम 2 का हिंदी नरेशन टेस्ट है।
(calm, gentle voice) आज हम देखेंगे कि क्लाउड जीपीयू पर यह कितनी तेज़ी से काम करता है।
```

```bash
# 3. Run setup + generation + word alignment
!python run.py --non-interactive
```

> **First run note:** On a fresh Kaggle session, the first run takes a few minutes to install `whisperx`/PyTorch alignment dependencies, compile `voxcpm2-cli` with CUDA, and download the ~3.56 GB GGUF models + alignment model. Subsequent runs in the same session reuse everything immediately.

### Saving Outputs on Kaggle

After completion, your files are saved in `/kaggle/working/VoxCPM2/`:
- `narration.wav` — final stitched audio
- `words.json` — word-level timestamps

You can preview the audio directly inside a Kaggle cell:

```python
from IPython.display import Audio
Audio("/kaggle/working/VoxCPM2/narration.wav")
```

---

## Quick Start: Google Cloud (GCP) or Local Machine

### 1. Prerequisites
- **Python:** 3.10–3.13 (with `pip` and `venv`)
- **For CUDA GPU acceleration:** NVIDIA driver, CUDA Toolkit (including `nvcc`), `git`, and `cmake`
  - On **Google Cloud**, create a **Deep Learning VM** (PyTorch + CUDA image) so drivers and `nvcc` are pre-installed.

### 2. Clone & Run

```bash
git clone https://github.com/Narwal-Software-Solutions/VoxCPM2-Hindi-Cloud.git
cd VoxCPM2-Hindi-Cloud
```

**Option A — Interactive Terminal Mode** (paste multi-line Hindi text, type `###` on a new line, and press Enter):

```bash
python3 run.py
```

**Option B — Script File Mode** (put your text in `script.txt` and run):

```bash
python3 run.py --non-interactive
```

---

## Writing `script.txt`

- Must contain **Hindi (Devanagari)** text.
- Blank lines and lines starting with `#` are ignored.
- Each non-empty line is synthesized as a segment and stitched together with a short pause (`--pause`, default `0.25`s).
- **Optional mood/style tags** in parentheses:

```text
# Style tag on the same line:
(excited, energetic) स्वागत है आपका हमारे नए वीडियो में!

# Or style tag on its own line (applies to the next line):
(soft, thoughtful voice)
कभी-कभी शांत मन से सोचना सबसे अच्छा होता है।
```

---

## Custom Voice Cloning

By default, `run.py` uses `default.wav` and `default.txt` located beside `run.py`.

To use **your own voice**:

```bash
# Method 1: Prompt WAV + its exact transcript (recommended)
python run.py --non-interactive --prompt-wav my_voice.wav --prompt-text "मेरी आवाज़ का सैंपल टेक्स्ट।"

# Method 2: Reference WAV only
python run.py --non-interactive --ref my_voice.wav
```

Or simply replace `default.wav` and `default.txt` in the project folder with your own recording and its transcript.

---

## All CLI Commands & Options

| Command / Flag | Description |
| :--- | :--- |
| `python run.py` | Interactive mode: paste Hindi text and end with `###`. |
| `python run.py --non-interactive` | Read narration from `script.txt` without prompting. |
| `python run.py -f my_script.txt` / `--file` | Read narration from a custom `.txt` file. |
| `python run.py -t "हिंदी पाठ"` / `--text` | Synthesize a single text string directly from CLI. |
| `python run.py -o out.wav` / `--output` | Custom output WAV path (`words.json` is saved beside it). |
| `python run.py --device auto\|cuda\|cpu` | Device selection (default: `auto`, uses CUDA if available). |
| `python run.py --pause 0.35` | Silence duration (seconds) between lines (default: `0.25`). |
| `python run.py --prompt-wav a.wav --prompt-text "..."` | Custom voice cloning prompt WAV + transcript. |
| `python run.py -r a.wav` / `--ref` | Reference audio WAV for voice cloning. |
| `python run.py --steps 200 --timesteps 10` | Override VoxCPM2 decode steps / CFM timesteps. |
| `python run.py --cfg 2.0 --temperature 1.0 --seed 42` | Override CFG scale, noise temperature, or seed. |
| `python run.py --keep-segments` | Keep per-line WAVs in `temp_segments/`. |
| `python run.py --verbose` | Print full `voxcpm2-cli` logs live. |
| `python run.py --check-engine` | Verify the engine binary and print `voxcpm2-cli --help`. |

### Output Format (`words.json`)

```json
{
  "audio_file": "narration.wav",
  "script_file": "script.txt",
  "alignment": {
    "model": "theainerd/Wav2Vec2-large-xlsr-hindi"
  },
  "words": [
    { "text": "नमस्ते!", "start": 0.12, "end": 0.68 }
  ]
}
```

> Forced alignment validates that aligned words match the script and refuses to fabricate timestamps if alignment fails.

---

## Credits & Third-Party Attributions

- **Synthesis Model:** [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM) (Apache License 2.0)
- **GGUF Weights:** [`DennisHuang648/VoxCPM2-GGUF`](https://huggingface.co/DennisHuang648/VoxCPM2-GGUF) (subject to OpenBMB VoxCPM2 Apache-2.0 terms)
- **Inference Engine:** [`tc-mb/llama.cpp-omni`](https://github.com/tc-mb/llama.cpp-omni) (MIT License)
- **Word Alignment:** [WhisperX](https://github.com/m-bain/whisperX) & [`theainerd/Wav2Vec2-large-xlsr-hindi`](https://huggingface.co/theainerd/Wav2Vec2-large-xlsr-hindi)
- **Default Reference Voice (`default.wav` / `default.txt`):** The included default reference audio clip was generated using **[ElevenLabs](https://elevenlabs.io/)** and is provided solely as an out-of-the-box sample reference. Any use or redistribution of `default.wav` is subject to ElevenLabs' Terms of Service; for production or commercial use, replace it with your own voice sample.

---

## License

Copyright 2026 **Narwal Software Solutions**.

Licensed under the **Apache License 2.0** — free to use, modify, and distribute for personal or commercial purposes. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full details.
