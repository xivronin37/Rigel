import random
from pathlib import Path
import torch
from datasets import load_dataset

TOKENIZER_PATH = Path("rigel_5_tokenizer.bin")
OUTPUT_CACHE = Path("rigel_5_sft_cache.pt")
BLOCK_SIZE = 512        # Match Rigel 5's context window (model.block_size)
MAX_GENERAL = 15000     # Short/medium general instructions
MAX_CODE = 10000        # Short/medium Python & coding tasks
VAL_RATIO = 0.05
SEED = 42

BASE_VOCAB_SIZE = 8192
BOS_ID = BASE_VOCAB_SIZE        # 8192
EOS_ID = BASE_VOCAB_SIZE + 1    # 8193
PAD_ID = BASE_VOCAB_SIZE + 2    # 8194

BAD_PATTERNS = ("![", "http://", "https://", "In conclusion", "Lesson ", "Footnote")

def is_clean_pair(out: str) -> bool:
    if len(out.split()) < 10:
        return False
    return not any(p in out for p in BAD_PATTERNS)

def load_tokenizer(path: Path):
    """
    Return an object with:
      - encode(text: str) -> list[int]
      - eos_id: int
      - pad_id: int  (can equal eos_id if no dedicated pad token exists)
    """
    try:
        import rigel_cpp
    except ImportError as e:
        raise RuntimeError(
            "The rigel_cpp tokenizer extension is required to start up sft cache. "
            "Provide a matching token cache or build rigel_cpp for this platform."
        ) from e

    return rigel_cpp.Tokenizer()

def format_prompt(instruction: str, inp: str = "") -> str:
    instruction = instruction.strip()
    inp = inp.strip()
    if inp:
        return f"### User:\n{instruction}\n\n{inp}\n\n### Assistant:\n"
    return f"### User:\n{instruction}\n\n### Assistant:\n"

def tokenize_and_mask(tok, prompt_text: str, response_text: str, block_size: int):
    prompt_ids = tok.encode(prompt_text)
    resp_ids = tok.encode(response_text.strip()) + [EOS_ID]

    full_ids = prompt_ids + resp_ids
    if len(full_ids) > block_size + 1 or len(resp_ids) < 2: return None

    input_ids = full_ids[:-1]
    labels = full_ids[1:]

    mask_len = max(0, len(prompt_ids) - 1)
    for i in range(mask_len):
        labels[i] = -100

    pad_len = block_size - len(input_ids)
    if pad_len > 0:
        input_ids = input_ids + [PAD_ID] * pad_len
        labels = labels + [-100] * pad_len

    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )

def main():
    random.seed(SEED)
    tok = load_tokenizer(TOKENIZER_PATH)
    raw_pairs = []

    print("Loading yahma/alpaca-cleaned...")
    alpaca = load_dataset("yahma/alpaca-cleaned", split="train").shuffle(seed=SEED)
    count = 0
    for row in alpaca:
        out = (row.get("output") or "").strip()
        inst = (row.get("instruction") or "").strip()
        if not inst or not out or not is_clean_pair(out):
            continue
        raw_pairs.append((format_prompt(inst, row.get("input") or ""), out))
        count += 1
        if count >= MAX_GENERAL:
            break

    print("Loading sahil2801/CodeAlpaca-20k...")
    code = load_dataset("sahil2801/CodeAlpaca-20k", split="train").shuffle(seed=SEED)
    count = 0
    for row in code:
        out = (row.get("output") or "").strip()
        inst = (row.get("instruction") or "").strip()
        if not inst or not out:
            continue
        raw_pairs.append((format_prompt(inst, row.get("input") or ""), out))
        count += 1
        if count >= MAX_CODE:
            break

    random.shuffle(raw_pairs)
    print(f"Tokenizing {len(raw_pairs)} candidate pairs...")

    inputs, targets = [], []
    dropped = 0
    for prompt_text, resp_text in raw_pairs:
        res = tokenize_and_mask(tok, prompt_text, resp_text, BLOCK_SIZE)
        if res is None:
            dropped += 1
            continue
        x, y = res
        inputs.append(x)
        targets.append(y)

    n_total = len(inputs)
    n_val = max(1, int(n_total * VAL_RATIO))
    n_train = n_total - n_val

    all_x = torch.stack(inputs)
    all_y = torch.stack(targets)

    cache = {
        "train_inputs": all_x[:n_train],
        "train_labels": all_y[:n_train],
        "val_inputs": all_x[n_train:],
        "val_labels": all_y[n_train:],
        "block_size": BLOCK_SIZE,
    }
    torch.save(cache, OUTPUT_CACHE)
    print(f"Saved {OUTPUT_CACHE} | train={n_train}, val={n_val}, dropped_too_long={dropped}")

if __name__ == "__main__":
    main()