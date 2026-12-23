
# VoxCPM2 Hindi Cloud — Hindi Narration & Word-Timestamp Runner

A lightweight, cloud-ready **Hindi (Devanagari) text-to-speech narration and forced word-alignment runner** powered by **OpenBMB VoxCPM2**.

Designed for **Kaggle GPUs**, **Google Cloud (GCP)**, and local machines. The project automatically prepares the inference engine, downloads the required models, generates Hindi narration, and creates word-level timestamps.

The repository does not need to contain multi-gigabyte model weights or OS-specific compiled binaries.

---

## Features

- **Powered by VoxCPM2:** Generates natural Hindi speech using `VoxCPM2-BaseLM-Q8_0.gguf` and `VoxCPM2-Acoustic-F16.gguf` through `llama.cpp-omni` (`voxcpm2-cli`).
- **GPU Acceleration:** Detects CUDA availability and builds the inference engine with `-DGGML_CUDA=ON` when supported. CPU fallback is available.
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

### 2. Clone the Repository

Run this in a notebook cell:

```bash
!git clone https://github.com/Narwal-Software-Solutions/VoxCPM2-Hindi-Cloud.git /kaggle/working/VoxCPM2
%cd /kaggle/working/VoxCPM2
```

### 3. Create Your Hindi Script

Create `script.txt`:

```python
%%writefile /kaggle/working/VoxCPM2/script.txt
# Lines starting with # are comments and are ignored.

नमस्ते! यह वॉक्स-सीपीएम 2 का हिंदी नरेशन टेस्ट है।
(calm, gentle voice) आज हम देखेंगे कि क्लाउड जीपीयू पर यह कितनी तेज़ी से काम करता है।
```

You can replace this example with your own Hindi narration.

The runner reads the existing `script.txt` file. It does not require you to rewrite your script when running the project again.

### 4. Run the Project

```bash
!python run.py --non-interactive
```

The runner will:

1. Prepare the Python environment and required dependencies.
2. Detect the available GPU.
3. Download the required VoxCPM2 models if they are missing.
4. Build or locate the `voxcpm2-cli` inference engine.
5. Read `script.txt`.
6. Group adjacent narration lines into manageable chunks.
7. Generate audio for each chunk.
8. Join the generated audio segments with the configured pauses.
9. Run Hindi forced word alignment.
10. Save `narration.wav` and `words.json`.

**Kaggle note:** The code includes a Kaggle-specific environment check to avoid unnecessarily creating a nested `.venv`, which can fail in some Kaggle Python environments.

### First Run

On a fresh Kaggle session, the first run can take several minutes or longer because it may need to:

- Install Python dependencies.
- Download approximately 3.56 GB of GGUF model weights.
- Download the Hindi alignment model.
- Compile the inference engine with CUDA.

Subsequent runs in the same session can reuse downloaded models, installed dependencies, and compiled engine files.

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

### Preview the Audio

Use this notebook cell:

```python
from IPython.display import Audio, display

audio_path = "/kaggle/working/VoxCPM2/narration.wav"

display(Audio(audio_path))
```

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

The default prompt transcript is shortened to its first sentence in the updated runner to reduce the risk of inference graph failures with longer generation requests.

The reference audio file itself is not automatically shortened by this transcript operation.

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
| `python run.py --steps 200 --timesteps 10` | Override decoding steps and CFM timesteps. |
| `python run.py --cfg 2.0 --temperature 1.0 --seed 42` | Configure CFG scale, noise temperature, and seed. |
| `python run.py --keep-segments` | Keep intermediate WAV segments in `temp_segments/`. |
| `python run.py --verbose` | Print detailed inference engine logs. |
| `python run.py --check-engine` | Verify the inference engine and display its help information. |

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
  "audio_file": "narration.wav",
  "script_file": "script.txt",
  "alignment": {
    "model": "theainerd/Wav2Vec2-large-xlsr-hindi"
  },
  "words": [
    {
      "text": "नमस्ते!",
      "start": 0.12,
      "end": 0.68
    },
    {
      "text": "दोस्तों!",
      "start": 0.70,
      "end": 1.05
    }
  ]
}
```

### Timestamp Information

Each word contains:

- `text`: The aligned word.
- `start`: Word start time in seconds.
- `end`: Word end time in seconds.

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

Some long text and reference-prompt combinations can trigger inference graph errors.

Try:

- Using a shorter voice-reference transcript.
- Using a clean and appropriately sized reference recording.
- Keeping the original narration script intact.
- Running a smaller test script to isolate the issue.

Do not assume that reducing the script itself is necessary.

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

- **Synthesis Model:** [OpenBMB VoxCPM](https://github.com/OpenBMB/VoxCPM) — Apache License 2.0.
- **GGUF Weights:** [DennisHuang648/VoxCPM2-GGUF](https://huggingface.co/DennisHuang648/VoxCPM2-GGUF) — subject to the applicable model terms.
- **Inference Engine:** [tc-mb/llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni) — MIT License.
- **Word Alignment:** [WhisperX](https://github.com/m-bain/whisperX).
- **Hindi Alignment Model:** [theainerd/Wav2Vec2-large-xlsr-hindi](https://huggingface.co/theainerd/Wav2Vec2-large-xlsr-hindi).
- **Default Reference Voice:** The included `default.wav` / `default.txt` sample was generated using [ElevenLabs](https://elevenlabs.io/). Its use and redistribution are subject to ElevenLabs' applicable Terms of Service. Replace it with your own reference recording for production or commercial use.

---

## License

Copyright 2026 **Narwal Software Solutions**.

Licensed under the **Apache License 2.0**.

Free to use, modify, and distribute for personal or commercial purposes, subject to the license terms.

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full details.
