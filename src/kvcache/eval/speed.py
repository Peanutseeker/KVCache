"""
速度基准测试：TTFT, TPOT, Throughput。

默认使用长文本数据集截取固定 token 数作为 prompt。KV cache 压缩方法
主要影响长上下文 decode 阶段；如果只用十几个 token 的短 prompt，
TTFT/TPOT 往往和 dense baseline 几乎一样。
"""

import time
from dataclasses import dataclass
from typing import Optional

import torch

from .ppl import _get_text


@dataclass
class SpeedResult:
    ttft_ms: float          # Time To First Token (ms)
    tpot_ms: float          # Time Per Output Token (ms)
    throughput_tps: float   # tokens / second (output)
    total_tokens: int
    prompt_tokens: int
    generated_tokens: int
    total_time_s: float


@torch.no_grad()
def benchmark_speed(
    model,
    tokenizer,
    prompt: str | None = None,
    dataset_name: str = "pg19",
    prompt_tokens: int = 1024,
    max_new_tokens: int = 128,
    warmup_runs: int = 1,
    num_runs: int = 3,
    device: Optional[str] = None,
) -> SpeedResult:
    """
    测量 TTFT、TPOT 和 Throughput。

    - TTFT: 长 prompt prefill + 第一个 token 的时间
    - TPOT: 后续每个 token 的平均生成时间
    - Throughput: 总 output tokens / 总时间
    """
    if device is None:
        device = next(model.parameters()).device

    inputs = _build_speed_inputs(
        tokenizer=tokenizer,
        prompt=prompt,
        dataset_name=dataset_name,
        prompt_tokens=prompt_tokens,
        max_new_tokens=max_new_tokens,
        model=model,
        device=device,
    )
    prompt_len = inputs["input_ids"].shape[1]

    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    warmup_tokens = min(max_new_tokens, 8)
    for _ in range(warmup_runs):
        model.generate(
            **inputs,
            max_new_tokens=warmup_tokens,
            do_sample=False,
            use_cache=True,
        )
    _sync()

    # TTFT: 只生成 1 个 token
    ttft_times = []
    for _ in range(num_runs):
        _sync()
        t0 = time.perf_counter()
        model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            use_cache=True,
        )
        _sync()
        ttft_times.append((time.perf_counter() - t0) * 1000)
    ttft_ms = sum(ttft_times) / len(ttft_times)

    # 完整生成：计算 TPOT 和 Throughput
    total_times = []
    out = None
    for _ in range(num_runs):
        _sync()
        t0 = time.perf_counter()
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        _sync()
        total_times.append(time.perf_counter() - t0)

    avg_total = sum(total_times) / len(total_times)
    generated_tokens = out.shape[1] - prompt_len
    tpot_ms = (avg_total * 1000 - ttft_ms) / max(generated_tokens - 1, 1)
    throughput = generated_tokens / avg_total

    return SpeedResult(
        ttft_ms=round(ttft_ms, 3),
        tpot_ms=round(tpot_ms, 3),
        throughput_tps=round(throughput, 3),
        total_tokens=out.shape[1],
        prompt_tokens=prompt_len,
        generated_tokens=generated_tokens,
        total_time_s=round(avg_total, 4),
    )


def _build_speed_inputs(
    tokenizer,
    prompt: str | None,
    dataset_name: str,
    prompt_tokens: int,
    max_new_tokens: int,
    model,
    device,
):
    if prompt is None:
        text = _get_text(dataset_name)
    else:
        text = prompt

    input_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if input_ids.shape[1] == 0:
        raise RuntimeError("Speed prompt is empty.")

    requested_prompt_tokens = max(1, prompt_tokens)
    model_limit = getattr(model.config, "max_position_embeddings", None)
    if model_limit is not None:
        requested_prompt_tokens = min(
            requested_prompt_tokens,
            max(1, model_limit - max_new_tokens),
        )

    input_ids = input_ids[:, :requested_prompt_tokens].to(device)
    attention_mask = torch.ones_like(input_ids, device=device)
    return {"input_ids": input_ids, "attention_mask": attention_mask}
