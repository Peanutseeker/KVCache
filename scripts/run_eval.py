"""
一键运行所有方法的 PPL + 速度评测，结果保存到 results/。

用法示例:
    # 全部方法，全部数据集
    uv run python scripts/run_eval.py

    # 只跑 SnapKV，只测 pg19
    uv run python scripts/run_eval.py --methods snapkv --datasets pg19

    # HybridKV ablation
    uv run python scripts/run_eval.py --methods dense recent_window streaming_llm layer_window_kv hybrid_kv --datasets pg19
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoTokenizer

from kvcache.eval import compute_ppl, benchmark_speed
from kvcache.model import (
    HeadAdaptiveKVCachePolicy,
    HybridKVCachePolicy,
    PythiaConfig,
    PythiaForCausalLM,
    PyramidKVCachePolicy,
    SnapKVCachePolicy,
    StreamingLLMCachePolicy,
)

ROOT = Path(__file__).parent.parent
CHECKPOINT_DIR = ROOT / "checkpoints" / "pythia-70m"
SUPPORTED_METHODS = (
    "dense",
    "recent_window",
    "streaming_llm",
    "snapkv",
    "pyramidkv",
    "head_adaptive_kv",
    "layer_window_kv",
    "hybrid_kv",
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+",
                   default=list(SUPPORTED_METHODS),
                   help="要评测的方法列表")
    p.add_argument("--datasets", nargs="+",
                   default=["wikitext2", "pg19"],
                   help="要评测的数据集")
    p.add_argument("--max_tokens", type=int, default=2048,
                   help="PPL 评测最多使用的 token 数（越大越准但越慢）")
    p.add_argument("--chunk_size", type=int, default=256,
                   help="每次 forward 的 token 数，KV cache 在 chunk 间传递")
    p.add_argument("--max_new_tokens", type=int, default=64,
                   help="速度测试中生成的最大 token 数")
    p.add_argument("--speed_dataset", type=str, default="pg19",
                   help="速度测试使用的数据集文本：wikitext2 或 pg19")
    p.add_argument("--speed_prompt_tokens", type=int, default=1024,
                   help="速度测试 prompt token 数；长 prompt 更能体现 KV cache 压缩收益")
    p.add_argument("--speed_runs", type=int, default=3,
                   help="速度测试重复次数")
    p.add_argument("--speed_warmup_runs", type=int, default=2,
                   help="速度测试 warmup 次数")
    p.add_argument("--skip_ppl", action="store_true",
                   help="跳过 PPL，只运行速度测试")
    p.add_argument("--skip_speed", action="store_true",
                   help="跳过速度测试，只运行 PPL")

    # StreamingLLM
    p.add_argument("--sink_tokens", type=int, default=4)
    p.add_argument("--window_size", type=int, default=256)

    # SnapKV
    p.add_argument("--snapkv_budget", type=int, default=256)
    p.add_argument("--snapkv_obs", type=int, default=16)

    # PyramidKV
    p.add_argument("--pyramid_max", type=int, default=512)
    p.add_argument("--pyramid_min", type=int, default=64)
    p.add_argument("--pyramid_obs", type=int, default=16)

    # HeadAdaptiveKV
    p.add_argument("--head_global_heads", type=int, default=2)
    p.add_argument("--head_tiny_heads", type=int, default=2)
    p.add_argument("--head_global_window", type=int, default=256)
    p.add_argument("--head_local_window", type=int, default=128)
    p.add_argument("--head_tiny_window", type=int, default=32)

    # HybridKV
    p.add_argument("--hybrid_max_window", type=int, default=256)
    p.add_argument("--hybrid_min_window", type=int, default=64)

    p.add_argument("--output_dir", type=str, default="results")
    args = p.parse_args()
    unknown = sorted(set(args.methods) - set(SUPPORTED_METHODS))
    if unknown:
        raise SystemExit(
            f"Unsupported methods: {unknown}. Choose from {list(SUPPORTED_METHODS)}."
        )
    return args


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_custom_model(method: str, args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = PythiaConfig.from_json(CHECKPOINT_DIR / "config.json")
    cache_policy = None
    if method == "recent_window":
        cache_policy = StreamingLLMCachePolicy(
            num_sink=0,
            window_size=args.window_size,
        )
    elif method == "streaming_llm":
        cache_policy = StreamingLLMCachePolicy(
            num_sink=args.sink_tokens,
            window_size=args.window_size,
        )
    elif method == "snapkv":
        cache_policy = SnapKVCachePolicy(
            max_capacity_prompt=args.snapkv_budget,
            observation_window=args.snapkv_obs,
        )
    elif method == "pyramidkv":
        cache_policy = PyramidKVCachePolicy(
            num_layers=config.num_hidden_layers,
            max_budget=args.pyramid_max,
            min_budget=args.pyramid_min,
            observation_window=args.pyramid_obs,
        )
    elif method == "head_adaptive_kv":
        cache_policy = HeadAdaptiveKVCachePolicy(
            num_heads=config.num_attention_heads,
            num_sink=args.sink_tokens,
            global_window=args.head_global_window,
            local_window=args.head_local_window,
            tiny_window=args.head_tiny_window,
            global_heads=args.head_global_heads,
            tiny_heads=args.head_tiny_heads,
        )
    elif method == "layer_window_kv":
        cache_policy = HybridKVCachePolicy(
            num_layers=config.num_hidden_layers,
            num_sink=0,
            max_window=args.hybrid_max_window,
            min_window=args.hybrid_min_window,
        )
    elif method == "hybrid_kv":
        cache_policy = HybridKVCachePolicy(
            num_layers=config.num_hidden_layers,
            num_sink=args.sink_tokens,
            max_window=args.hybrid_max_window,
            min_window=args.hybrid_min_window,
        )
    print(f"[load_model] backend=custom, source={CHECKPOINT_DIR}, device={device}, method={method}")
    return PythiaForCausalLM.from_pretrained(
        CHECKPOINT_DIR,
        device=device,
        dtype=torch.float32,
        cache_policy=cache_policy,
    )


def main():
    args = parse_args()
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(exist_ok=True)

    results = {}
    tokenizer = load_tokenizer()

    for method in args.methods:
        print(f"\n{'='*60}")
        print(f"  Method: {method}")
        print(f"{'='*60}")

        model = load_custom_model(method, args)

        method_results = {}

        if not args.skip_ppl:
            for ds in args.datasets:
                print(f"\n  [PPL] {ds} ...")
                try:
                    ppl = compute_ppl(
                        model, tokenizer,
                        dataset_name=ds,
                        max_tokens=args.max_tokens,
                        chunk_size=args.chunk_size,
                    )
                    print(f"  PPL ({ds}): {ppl:.4f}")
                    method_results[f"ppl_{ds}"] = round(ppl, 4)
                except Exception as e:
                    print(f"  ERROR: {e}")
                    method_results[f"ppl_{ds}"] = None

        if not args.skip_speed:
            print(f"\n  [Speed] ...")
            try:
                speed = benchmark_speed(
                    model,
                    tokenizer,
                    dataset_name=args.speed_dataset,
                    prompt_tokens=args.speed_prompt_tokens,
                    max_new_tokens=args.max_new_tokens,
                    warmup_runs=args.speed_warmup_runs,
                    num_runs=args.speed_runs,
                )
                print(f"  Prompt:     {speed.prompt_tokens} tokens")
                print(f"  Generated:  {speed.generated_tokens} tokens")
                print(f"  TTFT:       {speed.ttft_ms:.1f} ms (median, std={speed.ttft_ms_std:.2f})")
                print(f"  TPOT:       {speed.tpot_ms:.1f} ms (median, std={speed.tpot_ms_std:.2f})")
                print(f"  Throughput: {speed.throughput_tps:.1f} tok/s (median, std={speed.throughput_tps_std:.2f})")
                method_results["speed_dataset"] = args.speed_dataset
                method_results["speed_prompt_tokens"] = speed.prompt_tokens
                method_results["generated_tokens"] = speed.generated_tokens
                method_results["ttft_ms"] = speed.ttft_ms
                method_results["tpot_ms"] = speed.tpot_ms
                method_results["throughput_tps"] = speed.throughput_tps
                method_results["ttft_ms_mean"] = speed.ttft_ms_mean
                method_results["ttft_ms_std"] = speed.ttft_ms_std
                method_results["tpot_ms_mean"] = speed.tpot_ms_mean
                method_results["tpot_ms_std"] = speed.tpot_ms_std
                method_results["throughput_tps_mean"] = speed.throughput_tps_mean
                method_results["throughput_tps_std"] = speed.throughput_tps_std
                method_results["speed_runs"] = speed.run_details
            except Exception as e:
                print(f"  ERROR: {e}")

        results[method] = method_results

        del model
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"eval_{ts}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n\nResults saved to: {out_path}")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
