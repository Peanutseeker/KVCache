"""
模型加载工具。
优先从本地 checkpoints/ 目录加载；若不存在则从 HuggingFace 拉取。
"""

from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_ID = "EleutherAI/pythia-70m"
# src/kvcache/methods/base.py → .parent×4 → project root
CHECKPOINT_DIR = Path(__file__).parent.parent.parent.parent / "checkpoints" / "pythia-70m"


def load_model(
    model_id: str = DEFAULT_MODEL_ID,
    device: str | None = None,
    dtype: torch.dtype = torch.float32,
):
    """
    返回 (model, tokenizer)。
    - 优先加载 checkpoints/pythia-70m（离线）
    - 不存在时自动从 HuggingFace 下载
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    local = str(CHECKPOINT_DIR) if CHECKPOINT_DIR.exists() else model_id
    print(f"[load_model] source={local}, device={device}, dtype={dtype}")

    tokenizer = AutoTokenizer.from_pretrained(local)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        local,
        torch_dtype=dtype,
        device_map=device,
    )
    model.eval()
    return model, tokenizer
