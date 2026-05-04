"""
Perplexity 评测。
支持 wikitext-2 和 pg19（取单条 sample）。
"""

import math
from pathlib import Path
from typing import Optional

import torch
from torch.nn import CrossEntropyLoss
from datasets import load_dataset, load_from_disk
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DATASETS_DIR = _PROJECT_ROOT / "datasets"


def _get_text(dataset_name: str, split: str = "test") -> str:
    """加载数据集，优先从本地 datasets/ 读取，缺失时回退到 HF Hub。"""
    if dataset_name in ("wikitext2", "wikitext-2"):
        local = _DATASETS_DIR / "wikitext2"
        if local.exists():
            ds = load_from_disk(str(local))
        else:
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        return "\n\n".join(ds["text"])
    elif dataset_name == "pg19":
        local = _DATASETS_DIR / "pg19" / "test_sample.txt"
        if local.exists():
            return local.read_text(encoding="utf-8")
        # pg19 每条是一本书，只取第一条即可
        ds = load_dataset("pg19", split=split, streaming=True, trust_remote_code=True)
        sample = next(iter(ds))
        return sample["text"]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose wikitext2 or pg19.")


@torch.no_grad()
def compute_ppl(
    model,
    tokenizer,
    dataset_name: str = "wikitext2",
    max_length: int = 2048,
    stride: int = 512,
    device: Optional[str] = None,
) -> float:
    """
    使用滑动窗口计算 perplexity。

    Args:
        model: HuggingFace CausalLM
        tokenizer: 对应的 tokenizer
        dataset_name: "wikitext2" 或 "pg19"
        max_length: 每个 chunk 的最大 token 数
        stride: 滑动步长（stride < max_length 时会有 overlap）
        device: 若为 None 则自动检测

    Returns:
        float: perplexity
    """
    if device is None:
        device = next(model.parameters()).device

    text = _get_text(dataset_name)
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings["input_ids"]

    seq_len = input_ids.size(1)
    loss_fn = CrossEntropyLoss(reduction="sum")

    nlls = []
    prev_end_loc = 0

    for begin_loc in tqdm(
        range(0, seq_len, stride),
        desc=f"PPL [{dataset_name}]",
        leave=False,
    ):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc  # 仅计算新 token 的 loss

        input_chunk = input_ids[:, begin_loc:end_loc].to(device)
        target_ids = input_chunk.clone()
        target_ids[:, :-trg_len] = -100  # overlap 部分不计入 loss

        outputs = model(input_chunk, labels=target_ids)
        nlls.append(outputs.loss * trg_len)

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    total_nll = torch.stack(nlls).sum()
    ppl = math.exp(total_nll / prev_end_loc)
    return ppl
