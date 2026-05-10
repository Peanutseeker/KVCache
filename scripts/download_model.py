"""
下载 Pythia-70M 权重、配置和 tokenizer 到本地 checkpoints/ 目录。
运行: uv run python scripts/download_model.py
"""

from pathlib import Path

from huggingface_hub import snapshot_download

CHECKPOINT_DIR = Path(__file__).parent.parent / "checkpoints" / "pythia-70m"
MODEL_ID = "EleutherAI/pythia-70m"


def download():
    print(f"Downloading {MODEL_ID} → {CHECKPOINT_DIR}")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=CHECKPOINT_DIR,
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
    )
    print("Done! Checkpoint at:", CHECKPOINT_DIR)


if __name__ == "__main__":
    download()
