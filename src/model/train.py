import math
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "model"))

from model import MAX_SEQ_LEN, PADDED_VOCAB_SIZE, Rigel

CKPT_PATH = PROJECT_ROOT / "rigel_5_soup_70_30.pt"

CACHE_PATHS = {
    "literary": PROJECT_ROOT / "rigel_5_token_cache.pt",
    "cosmopedia": PROJECT_ROOT / "rigel_5_cosmopedia_token_cache.pt",
    "python_edu": PROJECT_ROOT / "rigel_5_python_edu_token_cache.pt",
}

BLOCK_SIZE = MAX_SEQ_LEN
LITERARY_FRACTION = 0.20
COSMOPEDIA_FRACTION = 0.35
CODE_FRACTION = 0.45

if torch.cuda.is_available():
    device = torch.device("cuda")
    BATCH_SIZE = 16
    EVAL_BATCHES = 26
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    device = torch.device("xpu")
    BATCH_SIZE = 2
    EVAL_BATCHES = 50
else:
    device = torch.device("cpu")
    BATCH_SIZE = 1
    EVAL_BATCHES = 100


def autocast_context():
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    if device.type == "xpu":
        return torch.amp.autocast("xpu", dtype=torch.bfloat16)
    return nullcontext()


def load_val_batches(cache_path: Path):
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing cache file: {cache_path}")

    obj = torch.load(cache_path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        if "val_tokens" in obj:
            data = obj["val_tokens"]
        elif "val" in obj:
            data = obj["val"]
        elif "tokens" in obj:
            data = obj["tokens"]
        else:
            # Grab the first tensor-like value if keyed differently
            data = next(iter(obj.values()))
    else:
        data = obj

    data = torch.as_tensor(data, dtype=torch.long).reshape(-1)

    seq_len = BLOCK_SIZE + 1
    needed = EVAL_BATCHES * BATCH_SIZE * seq_len
    tail = data[-needed:] if data.numel() >= needed else data
    n_seqs = tail.numel() // seq_len
    seqs = tail[: n_seqs * seq_len].view(n_seqs, seq_len)

    batches = [
        seqs[i : i + BATCH_SIZE]
        for i in range(0, len(seqs) - BATCH_SIZE + 1, BATCH_SIZE)
    ]
    return batches[:EVAL_BATCHES]

@torch.no_grad()
def calculateLoss(model, literary_val_batches, cosmopedia_val_batches, code_val_batches):
    model.eval()
    try:
        results = {}

        for split_name, batches in [
            ("literary", literary_val_batches),
            ("cosmopedia", cosmopedia_val_batches),
            ("python_edu", code_val_batches),
        ]:
            total_loss = torch.zeros((), device=device)

            with autocast_context():
                for batch in batches:
                    batch = batch.to(device, non_blocking=device.type == "cuda")
                    logits = model(batch[:, :-1])
                    loss = F.cross_entropy(
                        logits.reshape(-1, PADDED_VOCAB_SIZE),
                        batch[:, 1:].reshape(-1),
                    )
                    total_loss += loss

            results[f"{split_name}_val_loss"] = (total_loss / len(batches)).item()

        results["combined_val_loss"] = (
            LITERARY_FRACTION * results["literary_val_loss"]
            + COSMOPEDIA_FRACTION * results["cosmopedia_val_loss"]
            + CODE_FRACTION * results["python_edu_val_loss"]
        )
        return results
    finally:
        model.train()


def main():
    print(f"Using device: {device} | BATCH_SIZE={BATCH_SIZE} | EVAL_BATCHES={EVAL_BATCHES}")
    print(f"Checkpoint: {CKPT_PATH}")

    literary_val_batches = load_val_batches(CACHE_PATHS["literary"])
    cosmopedia_val_batches = load_val_batches(CACHE_PATHS["cosmopedia"])
    code_val_batches = load_val_batches(CACHE_PATHS["python_edu"])

    model = Rigel().to(device)
    state = torch.load(CKPT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state["model"] if "model" in state else state)

    losses = calculateLoss(
        model, literary_val_batches, cosmopedia_val_batches, code_val_batches
    )

    print("=" * 60)
    for k in (
        "literary_val_loss",
        "cosmopedia_val_loss",
        "python_edu_val_loss",
        "combined_val_loss",
    ):
        v = losses[k]
        print(f"{k:22s}: {v:.4f} (ppl: {math.exp(v):.2f})")


if __name__ == "__main__":
    main()