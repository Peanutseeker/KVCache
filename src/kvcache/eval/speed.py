"""
速度基准测试：TTFT, TPOT, Throughput。
"""

import time
from dataclasses import dataclass
from typing import Optional

import torch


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
    prompt: str = "Once upon a time in a land far away,",
    max_new_tokens: int = 128,
    warmup_runs: int = 1,
    num_runs: int = 3,
    device: Optional[str] = None,
) -> SpeedResult:
    """
    测量 TTFT、TPOT 和 Throughput。

    - TTFT: 从输入到第一个 token 输出的时间
    - TPOT: 后续每个 token 的平均生成时间
    - Throughput: 总 output tokens / 总时间
    """
    if device is None:
        device = next(model.parameters()).device

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    for _ in range(warmup_runs):
        model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    _sync()

    # TTFT: 只生成 1 个 token
    ttft_times = []
    for _ in range(num_runs):
        _sync()
        t0 = time.perf_counter()
        model.generate(**inputs, max_new_tokens=1, do_sample=False, use_cache=True)
        _sync()
        ttft_times.append((time.perf_counter() - t0) * 1000)
    ttft_ms = sum(ttft_times) / len(ttft_times)

    # 完整生成：计算 TPOT 和 Throughput
    total_times = []
    out = None
    for _ in range(num_runs):
        _sync()
        t0 = time.perf_counter()
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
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
