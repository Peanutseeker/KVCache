"""
一键运行所有方法的 PPL + 速度评测，结果保存到 results/。

用法示例:
    # 全部方法，全部数据集
    uv run python scripts/run_eval.py

    # 只跑 baseline 和 snapkv，只测 wikitext2
    uv run python scripts/run_eval.py --methods dense snapkv --datasets wikitext2

    # 自定义 SnapKV 压缩预算
    uv run python scripts/run_eval.py --methods snapkv --snapkv_budget 128
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from kvcache.methods import load_model, METHOD_REGISTRY
from kvcache.eval import compute_ppl, benchmark_speed

ROOT = Path(__file__).parent.parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+",
                   default=["dense", "streaming_llm", "snapkv", "pyramidkv"],
                   help="要评测的方法列表")
    p.add_argument("--datasets", nargs="+",
                   default=["wikitext2", "pg19"],
                   help="要评测的数据集")
    p.add_argument("--max_length", type=int, default=2048,
                   help="PPL 滑动窗口大小")
    p.add_argument("--stride", type=int, default=512)
    p.add_argument("--max_new_tokens", type=int, default=64,
                   help="速度测试中生成的最大 token 数")

    # StreamingLLM
    p.add_argument("--sink_tokens", type=int, default=4)
    p.add_argument("--window_size", type=int, default=256)

    # SnapKV
    p.add_argument("--snapkv_budget", type=int, default=256)
    p.add_argument("--snapkv_obs", type=int, default=16)

    # PyramidKV
    p.add_argument("--pyramid_max", type=int, default=512)
    p.add_argument("--pyramid_min", type=int, default=64)

    p.add_argument("--output_dir", type=str, default="results")
    return p.parse_args()


def build_wrapper(method, model, args):
    if method == "dense" or METHOD_REGISTRY[method] is None:
        return model
    cls = METHOD_REGISTRY[method]
    if method == "streaming_llm":
        return cls(model, num_sink=args.sink_tokens, window_size=args.window_size)
    elif method == "snapkv":
        return cls(model, max_capacity_prompt=args.snapkv_budget, observation_window=args.snapkv_obs)
    elif method == "pyramidkv":
        return cls(model, max_budget=args.pyramid_max, min_budget=args.pyramid_min)
    return cls(model)


def main():
    args = parse_args()
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(exist_ok=True)

    results = {}

    for method in args.methods:
        print(f"\n{'='*60}")
        print(f"  Method: {method}")
        print(f"{'='*60}")

        model, tokenizer = load_model()
        wrapped = build_wrapper(method, model, args)

        method_results = {}

        for ds in args.datasets:
            print(f"\n  [PPL] {ds} ...")
            try:
                ppl = compute_ppl(
                    wrapped, tokenizer,
                    dataset_name=ds,
                    max_length=args.max_length,
                    stride=args.stride,
                )
                print(f"  PPL ({ds}): {ppl:.4f}")
                method_results[f"ppl_{ds}"] = round(ppl, 4)
            except Exception as e:
                print(f"  ERROR: {e}")
                method_results[f"ppl_{ds}"] = None

        print(f"\n  [Speed] ...")
        try:
            speed = benchmark_speed(wrapped, tokenizer, max_new_tokens=args.max_new_tokens)
            print(f"  TTFT:       {speed.ttft_ms:.1f} ms")
            print(f"  TPOT:       {speed.tpot_ms:.1f} ms")
            print(f"  Throughput: {speed.throughput_tps:.1f} tok/s")
            method_results["ttft_ms"] = speed.ttft_ms
            method_results["tpot_ms"] = speed.tpot_ms
            method_results["throughput_tps"] = speed.throughput_tps
        except Exception as e:
            print(f"  ERROR: {e}")

        results[method] = method_results

        del wrapped, model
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
