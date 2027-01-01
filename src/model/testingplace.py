# from model import Rigel

# model = Rigel()

# print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

from pathlib import Path
import cosmopediaBuilder
import rigel_cpp
import torch

# Adjust these paths if your files live in a subfolder (e.g. Path("data"))
CACHE_DIR = Path(".")
OUTPUT_DIR = Path(".")
TOKENIZER_PATH = Path("rigel_5_tokenizer.bin")

BLOCK_SIZE = 2048
VOCAB_SIZE = 8195

SESSION1_COSMO = CACHE_DIR / "rigel_5_cosmopedia_token_cache.pt"
SESSION1_CODE = CACHE_DIR / "rigel_5_python_edu_token_cache.pt"


def get_actual_token_count(cache_path: Path) -> tuple[int, int]:
    """Return (actual_total_tokens, saved_budget) from a Session 1 cache."""
    if not cache_path.is_file():
        raise FileNotFoundError(f"Session 1 cache not found: {cache_path}")
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    train_t = sum(len(s) for s in cache["train_sequences"])
    val_t = sum(len(s) for s in cache["val_sequences"])
    total = train_t + val_t
    budget = cache.get("token_budget") or total
    print(
        f"{cache_path.name}: actual={total:,} (train={train_t:,}, val={val_t:,}), "
        f"saved_budget={budget:,}"
    )
    return total, budget

def make_tokenizer():
    return rigel_cpp.Tokenizer()

def main():
    cosmo_skip, cosmo_budget = get_actual_token_count(SESSION1_COSMO)
    code_skip, code_budget = get_actual_token_count(SESSION1_CODE)

    print("\nBuilding Cosmopedia shard 1...")
    cosmopediaBuilder.load_or_build_cache(
        cache_paths=[],
        output_path=OUTPUT_DIR / "cosmopedia_shard_1.pt",
        tokenizer_path=TOKENIZER_PATH,
        tokenizer_factory=make_tokenizer,
        block_size=BLOCK_SIZE,
        vocab_size=VOCAB_SIZE,
        token_budget=cosmo_budget,
        shard_id=1,
        skip_tokens=cosmo_skip,
    )

    print("\nBuilding Python-edu shard 1...")
    cosmopediaBuilder.load_or_build_cache(
        cache_paths=[],
        output_path=OUTPUT_DIR / "python-edu_shard_1.pt",
        tokenizer_path=TOKENIZER_PATH,
        tokenizer_factory=make_tokenizer,
        block_size=BLOCK_SIZE,
        vocab_size=VOCAB_SIZE,
        token_budget=code_budget,
        dataset_config=cosmopediaBuilder.CODE_CONFIG,
        source_name="Python-edu",
        shard_id=1,
        skip_tokens=code_skip,
    )

    print("\nDone. Upload cosmopedia_shard_1.pt and python-edu_shard_1.pt to Kaggle.")

if __name__ == "__main__":
    main()

import torch
for name in ["cosmopedia_shard_1.pt", "python-edu_shard_1.pt"]:
    c = torch.load(name, map_location="cpu", weights_only=True)
    seq = c["val_sequences"][0]
    print(name, "len:", len(seq), "max<8192:", int(seq[seq < 8192].max()), "first 15:", seq[:15].tolist())
