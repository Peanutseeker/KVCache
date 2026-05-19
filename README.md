# KV Cache 高效推理 — NLP 大作业

---

## 当前实现

本项目已经去掉旧的 HuggingFace `AutoModelForCausalLM` monkey-patch 方案。现在模型 forward、KV cache、greedy generation 都在 `src/kvcache/model/` 内部实现，HuggingFace 只用于：

- 下载 checkpoint 文件
- 加载 tokenizer
- 加载评测数据集

目前支持的方法：

| 方法 | 核心思路 |
|------|---------|
| `dense` | 标准 full KV cache，不做压缩 |
| `recent_window` | Ablation：只保留最近窗口，不保留 attention sink |
| `streaming_llm` | 保留 attention sink tokens + 最近窗口 KV |
| `snapkv` | 用 observation window 的 attention score 选择重要 KV |
| `pyramidkv` | 不同层使用不同 KV budget，底层保留更多，高层保留更少 |
| `head_adaptive_kv` | 不同 attention head 使用不同 KV 感受野 |
| `layer_window_kv` | Ablation：分层 recent window，但不保留 attention sink |
| `hybrid_kv` | StreamingLLM 的 sink+recent 与 PyramidKV 的分层窗口融合 |

所有 KV 方法都在自定义模型写回 `past_key_values` 时执行，避免依赖 HuggingFace 内部 cache 结构。

---

## 个人作业对应关系


| 方法 | 对应个人作业 / 负责人 | 说明 |
|------|----------------------|------|
| `streaming_llm` | 姜宇宸 | 复现 StreamingLLM：attention sink tokens + recent window |
| `snapkv` | 徐颢文 | 复现 SnapKV：基于 observation window 的 attention score 选择 KV |
| `pyramidkv` | 王佳俊 | 复现 PyramidKV：分层 KV budget + attention score 选择 |
| `head_adaptive_kv` | 徐颢文 | 探索不同 attention head 使用不同 KV 感受野 |
| `recent_window` / `layer_window_kv` | 公共 ablation | 用于验证 sink tokens 和 layer-wise budget 的贡献 |
| `hybrid_kv` | 小组共同方案 | 融合 StreamingLLM 的 sink+recent 和 PyramidKV 的 layer-wise budget |
| `dense` | 公共 baseline | 标准 full KV cache，用于对照 |

大作业分工：
徐颢文：负责 codebase + 写 intro 和 related works 部分
王佳俊：提出了 hybrid kv idea 并且写了 method 部分
姜宇宸：跑实验，写 results and experiments 部分

---

## 项目结构

```text
KVCache/
├── src/kvcache/
│   ├── model/
│   │   ├── config.py      # 读取 Pythia config.json
│   │   ├── cache.py       # 多种 KV cache policy
│   │   └── modeling.py    # 自定义 Pythia-70M / GPT-NeoX 推理实现
│   └── eval/
│       ├── ppl.py         # Auto-regressive PPL 评测
│       └── speed.py       # TTFT / TPOT / Throughput
├── scripts/
│   ├── download_model.py      # 下载权重、配置、tokenizer 文件
│   ├── download_datasets.py   # 下载评测数据集到本地
│   └── run_eval.py            # 一键评测入口
├── checkpoints/               # 模型文件，本地生成，不入库
├── datasets/                  # 评测数据集，本地生成，不入库
├── results/                   # 评测结果 JSON，本地生成，不入库
├── pyproject.toml
└── uv.lock
```

---

## 快速开始

### 1. 安装依赖

项目使用 `uv` 管理 Python 版本和依赖。

```bash
uv sync
```

项目固定使用 Python `<3.14`，避免老版本 `transformers` / `tokenizers` 在 Python 3.14 下构建失败。

### 2. 下载 Pythia-70M 文件

```bash
uv run python scripts/download_model.py
```

下载后会生成：

```text
checkpoints/pythia-70m/
├── config.json
├── generation_config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── special_tokens_map.json
```

### 3. 下载评测数据集

```bash
uv run python scripts/download_datasets.py
```

本地数据：

- `datasets/wikitext2/`：wikitext-2-raw-v1 test split
- `datasets/pg19/test_sample.txt`：pg19 第一条测试书籍

### 4. 运行评测

```bash
# 默认：dense + recent_window + streaming_llm + snapkv + pyramidkv + head_adaptive_kv + layer_window_kv + hybrid_kv
uv run python scripts/run_eval.py

# 只跑 StreamingLLM
uv run python scripts/run_eval.py \
    --methods streaming_llm \
    --datasets pg19

# 长 prompt 速度测试
uv run python scripts/run_eval.py \
    --methods dense streaming_llm snapkv pyramidkv head_adaptive_kv hybrid_kv \
    --datasets pg19 \
    --speed_dataset pg19 \
    --speed_prompt_tokens 1024 \
    --max_new_tokens 128 \
    --speed_runs 5 \
    --speed_warmup_runs 2 \
    --sink_tokens 4 \
    --window_size 128 \
    --snapkv_budget 128 \
    --pyramid_max 256 \
    --pyramid_min 64 \
    --head_global_window 128 \
    --head_local_window 64 \
    --head_tiny_window 16 \
    --hybrid_max_window 256 \
    --hybrid_min_window 64
```

结果会保存到：

```text
results/eval_YYYYMMDD_HHMMSS.json
```

---

## 主要参数

| 参数 | 默认值 | 说明 |
|------|------:|------|
| `--methods` | `dense recent_window streaming_llm snapkv pyramidkv head_adaptive_kv layer_window_kv hybrid_kv` | 要评测的方法 |
| `--datasets` | `wikitext2 pg19` | PPL 评测数据集 |
| `--max_tokens` | `2048` | PPL 最多评测 token 数 |
| `--chunk_size` | `256` | PPL auto-regressive chunk 大小 |
| `--speed_prompt_tokens` | `1024` | 速度测试 prompt token 数 |
| `--max_new_tokens` | `64` | 速度测试生成 token 数 |
| `--speed_runs` | `3` | 速度测试重复次数；正式结果建议设为 5 或更高 |
| `--speed_warmup_runs` | `2` | 速度测试 warmup 次数 |
| `--skip_ppl` | `False` | 跳过 PPL，只做速度测试 |
| `--skip_speed` | `False` | 跳过速度测试，只做 PPL |
| `--sink_tokens` | `4` | StreamingLLM attention sink 数量 |
| `--window_size` | `256` | StreamingLLM recent window 大小 |
| `--snapkv_budget` | `256` | SnapKV 保留 KV 数量 |
| `--snapkv_obs` | `16` | SnapKV 用于打分的尾部 query 数量 |
| `--pyramid_max` | `512` | PyramidKV 底层最大 KV budget |
| `--pyramid_min` | `64` | PyramidKV 顶层最小 KV budget |
| `--pyramid_obs` | `16` | PyramidKV 用于打分的尾部 query 数量 |
| `--head_global_heads` | `2` | HeadAdaptiveKV 中使用 sink + 大窗口的 head 数 |
| `--head_tiny_heads` | `2` | HeadAdaptiveKV 中使用小窗口的 head 数 |
| `--head_global_window` | `256` | HeadAdaptiveKV global heads 的 recent window |
| `--head_local_window` | `128` | HeadAdaptiveKV local heads 的 recent window |
| `--head_tiny_window` | `32` | HeadAdaptiveKV tiny heads 的 recent window |
| `--hybrid_max_window` | `256` | HybridKV 底层 recent window |
| `--hybrid_min_window` | `64` | HybridKV 顶层 recent window |

---

## 评测指标

- **PPL**：auto-regressive 方式计算 perplexity，chunk 间传递 KV cache。
- **TTFT**：Time To First Token，包含长 prompt prefill 和第一个 token decode。
- **TPOT**：Time Per Output Token，后续 token 平均生成时间。
- **Throughput**：output tokens / second。

---

## 参考文献

1. Xiao et al., *Efficient Streaming Language Models with Attention Sinks*, 2023. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
2. Li et al., *SnapKV: LLM Knows What You are Looking for Before Generation*, 2024. [arXiv:2404.14469](https://arxiv.org/abs/2404.14469)
3. Cai et al., *PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling*, 2024. [arXiv:2406.02069](https://arxiv.org/abs/2406.02069)
4. Biderman et al., *Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling*, 2023. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373)
