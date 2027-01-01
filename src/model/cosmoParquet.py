import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "src/model")

import pyarrow.parquet as pq
import rigel_cpp
import torch
from huggingface_hub import hf_hub_download, list_repo_files

REPO_ID = "HuggingFaceTB/smollm-corpus"
SUBDIR = "cosmopedia-v2/"
TOKENIZER_PATH = Path("rigel_5_tokenizer.bin")
OUTPUT_PATH = Path("cosmopedia_shard_1.pt")
DOWNLOAD_DIR = Path("cosmo_parquet_cache")

BLOCK_SIZE = 2048
VOCAB_SIZE = 8195
TARGET_TOKENS = 120_726_066
VAL_RATIO = 0.05
NUM_THREADS = 8

# Skip the first few parquet shards so we don't overlap Session 1 (~120M tokens).
# Adjust if your Session 1 cache used a different starting shard.
START_SHARD_IDX = 3


def main():
    t_start = time.perf_counter()
    DOWNLOAD_DIR.mkdir(exist_ok=True)

    print("Listing Cosmopedia v2 parquet files...")
    all_files = sorted(
        f for f in list_repo_files(REPO_ID, repo_type="dataset")
        if f.startswith(SUBDIR) and f.endswith(".parquet")
    )
    print(f"Found {len(all_files)} parquet files. Starting at index {START_SHARD_IDX}.")

    tok = rigel_cpp.Tokenizer()
    tok.load(str(TOKENIZER_PATH))

    train_seqs = []
    val_seqs = []
    train_tokens = 0
    val_tokens = 0
    target_val = int(TARGET_TOKENS * VAL_RATIO)
    target_train = TARGET_TOKENS - target_val

    def encode_doc(text: str):
        return tok.encode(text, True, True)

    with ThreadPoolExecutor(max_workers=NUM_THREADS) as pool:
        for file_idx in range(START_SHARD_IDX, len(all_files)):
            if train_tokens >= target_train and val_tokens >= target_val:
                break

            remote_path = all_files[file_idx]
            print(f"\n[{file_idx}] Downloading {remote_path}...")
            local_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=remote_path,
                repo_type="dataset",
                local_dir=str(DOWNLOAD_DIR),
            )

            table = pq.read_table(local_path, columns=["text"])
            texts = table["text"].to_pylist()
            print(f"[{file_idx}] Tokenizing {len(texts):,} docs with {NUM_THREADS} threads...")

            t0 = time.perf_counter()
            buf = []
            for ids in pool.map(encode_doc, texts, chunksize=64):
                buf.extend(ids)

                while len(buf) >= BLOCK_SIZE:
                    chunk = torch.tensor(buf[:BLOCK_SIZE], dtype=torch.long)
                    buf = buf[BLOCK_SIZE:]

                    if val_tokens < target_val:
                        val_seqs.append(chunk)
                        val_tokens += BLOCK_SIZE
                    elif train_tokens < target_train:
                        train_seqs.append(chunk)
                        train_tokens += BLOCK_SIZE
                    else:
                        break

                if train_tokens >= target_train and val_tokens >= target_val:
                    break

            dt = time.perf_counter() - t0
            total = train_tokens + val_tokens
            print(
                f"[{file_idx}] Done in {dt:.1f}s | "
                f"Total: {total:,}/{TARGET_TOKENS:,} "
                f"(train {train_tokens:,}, val {val_tokens:,})"
            )

    payload = {
        "train_sequences": train_seqs,
        "val_sequences": val_seqs,
        "block_size": BLOCK_SIZE,
        "vocab_size": VOCAB_SIZE,
        "token_budget": TARGET_TOKENS,
        "shard_id": 1,
        "source": "cosmopedia-v2",
    }

    tmp_path = OUTPUT_PATH.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(OUTPUT_PATH)

    elapsed = time.perf_counter() - t_start
    print(f"\nSaved {OUTPUT_PATH} in {elapsed:.1f}s!")
    print(f"Train seqs: {len(train_seqs):,} ({train_tokens:,} tokens)")
    print(f"Val seqs:   {len(val_seqs):,} ({val_tokens:,} tokens)")

    # Built-in BPE sanity check
    seq = val_seqs[0]
    print("Sanity check -> len:", len(seq), "max<8192:", int(seq[seq < 8192].max()), "first 15:", seq[:15].tolist())


if __name__ == "__main__":
    main()