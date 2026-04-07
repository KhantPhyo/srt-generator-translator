import os
# --- ULTIMATE PyTorch 2.6+ FIX ---
# Must be set before any other imports
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "0"

import torch
import omegaconf
import typing
import collections

# 1. Monkeypatch torch.load globally to force weights_only=False
_original_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load

# 2. Add as many common globals as possible to the safe list just in case
safe_types = [
    omegaconf.listconfig.ListConfig,
    omegaconf.dictconfig.DictConfig,
    omegaconf.nodes.AnyNode,
    omegaconf.nodes.StringNode,
    omegaconf.nodes.IntegerNode,
    omegaconf.nodes.FloatNode,
    omegaconf.nodes.BooleanNode,
    omegaconf.nodes.Node,
    omegaconf.base.ContainerMetadata,
    omegaconf.base.Metadata,
    typing.Any,
    collections.OrderedDict,
]
# Add these only if they exist to avoid import errors
try:
    import pyannote.audio
    safe_types.append(pyannote.audio.core.model.Model)
except: pass

torch.serialization.add_safe_globals(safe_types)

import whisperx
import srt
import yaml
from openai import OpenAI
from tqdm import tqdm
import argparse
from datetime import timedelta
from dotenv import load_dotenv
from pyannote.audio import Pipeline

load_dotenv()

# --- Configuration ---
LM_STUDIO_URL = "http://localhost:1234/v1"
MODEL_NAME = "google/gemma-4-26b-a4b"
SOURCE_DIR = os.path.expanduser("~/Desktop/testing/")
OUTPUT_DIR = os.path.expanduser("~/Desktop/testing/output/")
HF_TOKEN = os.getenv("HF_TOKEN")

# Offline Model Paths
LOCAL_DIARIZE_MODEL_PATH = "models/speaker-diarization-3.1/config.yaml"
LOCAL_SEGMENT_MODEL_PATH = "models/segmentation-3.0/pytorch_model.bin"

# Initialize OpenAI client for LM Studio
client = OpenAI(base_url=LM_STUDIO_URL, api_key="lm-studio")

def setup_offline_config():
    if not os.path.exists(LOCAL_DIARIZE_MODEL_PATH):
        return False
        
    try:
        with open(LOCAL_DIARIZE_MODEL_PATH, "r") as f:
            config = yaml.safe_load(f)
        
        local_segment_folder = os.path.abspath("models/segmentation-3.0")
        local_embedding_folder = os.path.abspath("models/wespeaker-voxceleb-resnet34-LM")
        
        if "pipeline" in config and "params" in config["pipeline"]:
            if "segmentation" in config["pipeline"]["params"]:
                config["pipeline"]["params"]["segmentation"] = local_segment_folder
            if "embedding" in config["pipeline"]["params"]:
                config["pipeline"]["params"]["embedding"] = local_embedding_folder
        
        local_config_path = "models/local_config.yaml"
        with open(local_config_path, "w") as f:
            yaml.dump(config, f)
            
        return local_config_path
    except Exception as e:
        print(f"Error setting up offline config: {e}")
        return False

def transcribe_with_speakers(video_path, device="cpu", compute_type="float32"):
    print(f"--- Transcribing: {video_path} (Device: {device}) ---")
    
    model = whisperx.load_model("large-v3", device, compute_type=compute_type)
    audio = whisperx.load_audio(video_path)
    result = model.transcribe(audio, batch_size=16)

    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)

    diarize_segments = None
    local_config = setup_offline_config()
    
    if local_config:
        print("--- Using Local/Offline Diarization Models ---")
        try:
            pipeline = Pipeline.from_pretrained(local_config).to(torch.device(device))
            diarize_segments = pipeline(audio)
            result = whisperx.assign_word_speakers(diarize_segments, result)
        except Exception as e:
            print(f"Failed to use local diarization: {e}")

    if diarize_segments is None and HF_TOKEN:
        print("--- Running Speaker Diarization (via HF Token) ---")
        try:
            diarize_model = whisperx.DiarizationPipeline(use_auth_token=HF_TOKEN, device=device)
            diarize_segments = diarize_model(audio)
            result = whisperx.assign_word_speakers(diarize_segments, result)
        except Exception as e:
            print(f"Failed diarization via token: {e}")

    subs = []
    for i, segment in enumerate(result["segments"]):
        speaker = segment.get("speaker", "Unknown")
        start = timedelta(seconds=segment["start"])
        end = timedelta(seconds=segment["end"])
        content = f"[{speaker}] {segment['text'].strip()}"
        sub = srt.Subtitle(index=i+1, start=start, end=end, content=content)
        subs.append(sub)

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_srt = os.path.join(OUTPUT_DIR, f"{base_name}.srt")
    
    with open(output_srt, "w", encoding="utf-8") as f:
        f.write(srt.compose(subs))
    
    print(f"Original SRT saved to: {output_srt}")
    return output_srt

def translate_text(text, target_language="Myanmar"):
    if not text.strip():
        return ""
        
    prompt = f"""
You are a professional subtitle translator and subtitle formatter.

Translate the following text into natural, fluent {target_language} for video subtitles.

Rules:
- Output ONLY the translated subtitle text.
- Use natural, conversational Myanmar suitable for subtitles.
- Preserve meaning, tone, and intent.
- Do not translate word-for-word if unnatural.
- Keep names, brands, and technical terms accurate.
- Keep different speakers separated.
- Do not merge dialogue from different speakers.
- Keep subtitles short, clear, and easy to read quickly.
- Maximum 2 lines per subtitle block.
- Prefer each line to stay reasonably short.
- Split long dialogue into multiple subtitle blocks.
- Break lines at natural pauses and meaning boundaries.
- No explanations, labels, notes, or extra text.

Important:
- If the input already contains speaker labels or separated dialogue lines, preserve that structure.
- If one speaker speaks for too long, shorten and split into subtitle-friendly chunks.
- Keep the translated result smooth and natural in Myanmar.

Text:
{text}
""".strip()
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a professional translator and subtitle specialist."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error translating: {e}")
        return text

def translate_srt(srt_path, target_language="Myanmar"):
    print(f"--- Translating SRT to {target_language} ---")
    with open(srt_path, "r", encoding="utf-8") as f:
        content = f.read()
    subs = list(srt.parse(content))
    for sub in tqdm(subs, desc="Translating"):
        sub.content = translate_text(sub.content, target_language)
    translated_srt_path = srt_path.replace(".srt", f"_{target_language.lower()}.srt")
    with open(translated_srt_path, "w", encoding="utf-8") as f:
        f.write(srt.compose(subs))
    print(f"Translated SRT saved to: {translated_srt_path}")
    return translated_srt_path

def main():
    parser = argparse.ArgumentParser(description="WhisperX Transcribe with Speakers and Local LLM Translate")
    parser.add_argument("--video", help="Path to specific video file (optional)")
    parser.add_argument("--lang", default="Myanmar", help="Target language for translation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run WhisperX (cuda/cpu)")
    args = parser.parse_args()

    compute_type = "float16" if args.device == "cuda" else "float32"

    if args.video:
        video_files = [args.video]
    else:
        video_exts = ('.mp4', '.mkv', '.avi', '.mov', '.flv')
        video_files = [os.path.join(SOURCE_DIR, f) for f in os.listdir(SOURCE_DIR) if f.lower().endswith(video_exts)]

    if not video_files:
        print(f"No video files found in {SOURCE_DIR}")
        return

    for video_path in video_files:
        try:
            srt_path = transcribe_with_speakers(video_path, device=args.device, compute_type=compute_type)
            translate_srt(srt_path, args.lang)
        except Exception as e:
            print(f"Failed to process {video_path}: {e}")

if __name__ == "__main__":
    main()
