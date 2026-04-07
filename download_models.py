import os
from huggingface_hub import snapshot_download
from dotenv import load_dotenv

load_dotenv()

def download_offline_models():
    token = os.getenv("HF_TOKEN")
    if not token:
        print("Error: HF_TOKEN not found in .env file.")
        print("You need the token once to download these gated models.")
        return

    models = [
        "pyannote/segmentation-3.0",
        "pyannote/speaker-diarization-3.1",
        "pyannote/wespeaker-voxceleb-resnet34-LM"
    ]

    for model_id in models:
        print(f"Downloading {model_id}...")
        local_dir = os.path.join("models", model_id.split("/")[-1])
        snapshot_download(
            repo_id=model_id,
            local_dir=local_dir,
            use_auth_token=token
        )
        print(f"Saved to {local_dir}")

    print("\nDownload complete! You can now use these models offline.")
    print("Ensure you update the 'config.yaml' in models/speaker-diarization-3.1 to point to the local segmentation model.")

if __name__ == "__main__":
    download_offline_models()
