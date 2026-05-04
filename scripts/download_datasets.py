"""
下载评测数据集到本地 datasets/ 目录，避免每次运行重复从 HF 拉取。
运行: uv run python scripts/download_datasets.py
"""

from pathlib import Path

DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"


def download_wikitext2():
    from datasets import load_dataset

    out = DATASETS_DIR / "wikitext2"
    if out.exists():
        print(f"  wikitext2 already exists at {out}, skipping.")
        return
    print("Downloading wikitext-2-raw-v1 (test split) ...")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    ds.save_to_disk(str(out))
    print(f"  saved → {out}")


def download_pg19():
    from datasets import load_dataset

    out = DATASETS_DIR / "pg19" / "test_sample.txt"
    if out.exists():
        print(f"  pg19 sample already exists at {out}, skipping.")
        return
    print("Downloading pg19 (first test book, streaming) ...")
    out.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("pg19", split="test", streaming=True, trust_remote_code=True)
    sample = next(iter(ds))
    out.write_text(sample["text"], encoding="utf-8")
    print(f"  saved → {out}  ({len(sample['text']) // 1000}k chars)")


if __name__ == "__main__":
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    download_wikitext2()
    download_pg19()
    print("Done!")
