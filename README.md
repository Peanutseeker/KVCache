# KV Cache 高效推理 — NLP 大作业

> 语言模型高效推理：在 Pythia-70M 上复现并对比多种 KV Cache 压缩方法

---

## 项目结构

```
KVCache/
├── src/kvcache/
│   ├── methods/
│   │   ├── base.py            # 模型加载
│   │   ├── streaming_llm.py   # StreamingLLM
│   │   ├── snapkv.py          # SnapKV
│   │   └── pyramidkv.py       # PyramidKV
│   └── eval/
│       ├── ppl.py             # Perplexity 评测
│       └── speed.py           # TTFT / TPOT / Throughput
├── scripts/
│   ├── download_model.py      # 下载模型 checkpoint
│   ├── download_datasets.py   # 下载评测数据集
│   └── run_eval.py            # 一键评测入口
├── checkpoints/               # 模型权重（运行 download_model.py 后生成）
├── datasets/                  # 评测数据集（运行 download_datasets.py 后生成）
│   ├── wikitext2/             # wikitext-2-raw-v1 test split（HF Arrow 格式）
│   └── pg19/test_sample.txt   # pg19 第一条测试书籍（纯文本）
├── results/                   # 评测结果 JSON
├── paper/                     # NeurIPS 论文
└── pyproject.toml
```

---

## 快速开始

### 1. 安装依赖

项目使用 [uv](https://docs.astral.sh/uv/) 管理环境和依赖。

```bash
# 安装 uv（如尚未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 创建虚拟环境并安装所有依赖
uv sync
```

### 2. 下载模型 checkpoint

```bash
uv run python scripts/download_model.py
```

下载后会在 `checkpoints/pythia-70m/` 保存模型（约 150 MB）。

### 3. 下载评测数据集

```bash
uv run python scripts/download_datasets.py
```

- `datasets/wikitext2/` — wikitext-2-raw-v1 test split（约 2 MB）
- `datasets/pg19/test_sample.txt` — pg19 第一条测试书籍（约 0.5 MB）

数据集只需下载一次，后续评测直接从本地读取，无需联网。

### 4. 运行评测

```bash
# 全量评测：baseline + 3 种压缩方法，wikitext2 + pg19
uv run python scripts/run_eval.py

# 快速验证（只跑 wikitext2，生成 32 tokens）
uv run python scripts/run_eval.py \
    --methods dense snapkv \
    --datasets wikitext2 \
    --max_new_tokens 32

# 自定义参数示例
uv run python scripts/run_eval.py \
    --methods dense streaming_llm snapkv pyramidkv \
    --datasets wikitext2 pg19 \
    --snapkv_budget 128 \
    --window_size 512
```

结果会保存到 `results/eval_YYYYMMDD_HHMMSS.json`。

---

## 实现的方法

| 方法 | 类别 | 核心思路 |
|------|------|---------|
| Dense (Baseline) | — | 标准 full-attention + KV Cache |
| **StreamingLLM** | 序列压缩 | 保留 sink tokens + recent window |
| **SnapKV** | 序列压缩 | 用最后几个 query 的 attention 分数选重要 KV |
| **PyramidKV** | 跨层压缩 | 底层多保留、顶层少保留的金字塔预算分配 |

---

## 评测指标

- **PPL (Perplexity)**：在 wikitext-2 和 pg-19 上使用滑动窗口评测
- **TTFT**：Time To First Token（ms）
- **TPOT**：Time Per Output Token（ms）
- **Throughput**：output tokens / second

---

## 参考文献

1. Xiao et al., *Efficient Streaming Language Models with Attention Sinks*, 2023. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
2. Li et al., *SnapKV: LLM Knows What You are Looking for Before Generation*, 2024. [arXiv:2404.14469](https://arxiv.org/abs/2404.14469)
3. Cai et al., *PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling*, 2024. [arXiv:2406.02069](https://arxiv.org/abs/2406.02069)
4. Biderman et al., *Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling*, 2023. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373)
