"""
下载 Pythia-70M checkpoint 到本地 checkpoints/ 目录。
运行: uv run python scripts/download_model.py
"""

from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

CHECKPOINT_DIR = Path(__file__).parent.parent / "checkpoints" / "pythia-70m"
MODEL_ID = "EleutherAI/pythia-70m"


def download():
    print(f"Downloading {MODEL_ID} → {CHECKPOINT_DIR}")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.save_pretrained(str(CHECKPOINT_DIR))
    print("  tokenizer saved.")

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    model.save_pretrained(str(CHECKPOINT_DIR))
    print("  model saved.")
    print("Done! Checkpoint at:", CHECKPOINT_DIR)


if __name__ == "__main__":
    download()
