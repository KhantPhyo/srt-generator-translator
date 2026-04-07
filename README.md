# SRT Generator and Translator (Offline Speaker Detection)

This project uses **WhisperX** (locally) to generate SRT files from videos with speaker detection and a local LLM via **LM Studio** (Gemma 4) to translate those SRT files into Myanmar (or any other language).

## Features
- **Local Transcription**: Uses OpenAI Whisper Large-v3.
- **Speaker Detection**: Accurate speaker diarization (works offline).
- **Professional Translation**: Myanmar translation via local LLM (LM Studio).
- **Offline Support**: Instructions provided for downloading models for air-gapped use.

---

## Prerequisites

### 1. FFmpeg (Required for audio processing)
- **macOS**: `brew install ffmpeg`
- **Linux (Ubuntu/Debian)**: `sudo apt update && sudo apt install ffmpeg`
- **Windows**: 
  1. Download from [ffmpeg.org](https://ffmpeg.org/download.html).
  2. Extract and add the `bin` folder to your System PATH.

### 2. Python 3.9 - 3.12
Ensure you have Python installed. Check with `python --version`.

### 3. LM Studio
- [Download LM Studio](https://lmstudio.ai/).
- Search for and download `google/gemma-4-26b-a4b`.
- Go to the **Local Server** tab and click **Start Server** (Port 1234).

---

## Installation

### macOS / Linux
1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd srt_generatorTranslator
   ```
2. Create a virtual environment (optional but recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Windows
1. Clone the repository:
   ```powershell
   git clone <your-repo-url>
   cd srt_generatorTranslator
   ```
2. Create a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

---

## Setup for Offline Speaker Detection

To use speaker detection offline, you need to download the gated models from Hugging Face once:

1. Create a `.env` file in the project root.
2. Add your Hugging Face token: `HF_TOKEN=your_token_here`.
3. Accept the terms for these models on Hugging Face:
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
   - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - [pyannote/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM)
4. Run the download script:
   ```bash
   python download_models.py
   ```

---

## Usage

1. Place your video files in `~/Desktop/testing/` (or change `SOURCE_DIR` in `main.py`).
2. Ensure LM Studio server is running.
3. Run the script:
   ```bash
   python main.py
   ```

The script will generate two files in `~/Desktop/testing/output/`:
- `video_name.srt` (Original English/Detected Language)
- `video_name_myanmar.srt` (Translated Myanmar)

---

## Troubleshooting
- **Weights only load failed**: This project includes a patch for PyTorch 2.6+ to allow loading trusted local models.
- **CUDA/GPU**: If you have an NVIDIA GPU, the script will automatically detect it. On macOS, it uses the CPU (or MPS if configured).
