"""
Perplexity 评测 —— Auto-regressive KV cache 方式。

核心思路：
  把序列切成若干 chunk，chunk 之间传递 past_key_values。
  这样 KV cache 随序列增长而积累，StreamingLLM / SnapKV / PyramidKV 等
  压缩方法的 monkey-patch 才会真正触发，PPL 结果才能反映压缩带来的精度损失。

  旧的 "一次 forward + labels" 做法走 prefill 模式（past=None），
  压缩逻辑永远不触发，所有方法 PPL 完全一致。
"""

import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from datasets import load_dataset, load_from_disk
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DATASETS_DIR = _PROJECT_ROOT / "datasets"


# --------------------------------------------------------------------------- #
# 数据集加载
# --------------------------------------------------------------------------- #

def _get_text(dataset_name: str, split: str = "test") -> str:
    """优先从本地 datasets/ 读取，缺失时回退到 HF Hub。"""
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
        ds = load_dataset("pg19", split=split, streaming=True, trust_remote_code=True)
        sample = next(iter(ds))
        return sample["text"]

    else:
        raise ValueError(
            f"Unknown dataset: {dataset_name!r}. Choose 'wikitext2' or 'pg19'."
        )


# --------------------------------------------------------------------------- #
# Auto-regressive PPL（主函数）
# --------------------------------------------------------------------------- #

@torch.no_grad()
def compute_ppl(
    model,
    tokenizer,
    dataset_name: str = "wikitext2",
    max_tokens: int = 2048,
    chunk_size: int = 256,
    device: Optional[str] = None,
) -> float:
    """
    Auto-regressive 方式计算 perplexity。

    序列被分成若干大小为 chunk_size 的块，块之间传递 past_key_values，
    KV cache 随序列增长持续积累。压缩方法的 monkey-patch 在 cache 超过
    预设 budget 后触发，PPL 才能体现压缩带来的精度变化。

    Args:
        model:        HuggingFace CausalLM（可已被 wrapper 包装）
        tokenizer:    对应的 tokenizer
        dataset_name: "wikitext2" 或 "pg19"
        max_tokens:   最多评测多少个 token（控制速度）
        chunk_size:   每次 forward 处理的 token 数。
                      越小 KV cache 积累越细粒度，但速度越慢。建议 128–512。
        device:       None 则自动从 model 参数推断

    Returns:
        float: perplexity
    """
    if device is None:
        device = next(model.parameters()).device

    # ---- tokenize ----
    text = _get_text(dataset_name)
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"][0]  # (seq,)

    # +1 是为了让最后一个 chunk 也有 target token
    total = min(len(input_ids) - 1, max_tokens)
    input_ids = input_ids[: total + 1].to(device)

    total_nll = 0.0
    n_tokens = 0
    past_key_values = None

    num_chunks = math.ceil(total / chunk_size)

    for step in tqdm(range(num_chunks), desc=f"PPL [{dataset_name}]", leave=False):
        start = step * chunk_size
        end = min(start + chunk_size, total)

        # 输入：tokens[start .. end-1]
        # 目标：tokens[start+1 .. end]（预测下一个 token）
        x = input_ids[start:end].unsqueeze(0)             # (1, L)
        y = input_ids[start + 1 : end + 1].unsqueeze(0)  # (1, L)

        chunk_len = x.shape[1]
        if chunk_len == 0:
            break

        # ---- forward，传入并更新 KV cache ----
        # 显式传入 position_ids，防止模型用 past_kv 长度推断位置
        # 压缩方法（SnapKV/PyramidKV/StreamingLLM）会缩短 past_kv，
        # 若不显式指定，position_ids 会从压缩后长度起算，导致 RoPE 错位
        position_ids = torch.arange(
            start, start + chunk_len, dtype=torch.long, device=device
        ).unsqueeze(0)
        outputs = model(x, past_key_values=past_key_values, use_cache=True,
                        position_ids=position_ids)
        past_key_values = outputs.past_key_values

        # ---- 计算这个 chunk 的 NLL ----
        logits = outputs.logits  # (1, L, vocab)
        valid = min(chunk_len, y.shape[1])
        if valid == 0:
            break

        nll = F.cross_entropy(
            logits[:, :valid].reshape(-1, logits.shape[-1]),
            y[:, :valid].reshape(-1),
            reduction="sum",
        )
        total_nll += nll.item()
        n_tokens += valid

    if n_tokens == 0:
        raise RuntimeError("No tokens were evaluated — check max_tokens / chunk_size.")

    return math.exp(total_nll / n_tokens)
