import math
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "model"))

from model import MAX_SEQ_LEN, PADDED_VOCAB_SIZE, Rigel

CKPT_PATH = PROJECT_ROOT / "rigelC_1.pt" 

CACHE_PATHS = {
    "literary": PROJECT_ROOT / "rigel_5_token_cache.pt",
    "cosmopedia": PROJECT_ROOT / "rigel_5_cosmopedia_token_cache.pt",
    "python_edu": PROJECT_ROOT / "rigel_5_python_edu_token_cache.pt",
}

BLOCK_SIZE = MAX_SEQ_LEN
OFFSETS = torch.arange(BLOCK_SIZE + 1, dtype=torch.long)

LITERARY_FRACTION = 0.20
COSMOPEDIA_FRACTION = 0.35
CODE_FRACTION = 0.45

EXACT_SAMPLE_COUNT = 416

if torch.cuda.is_available():
    device = torch.device("cuda")
    BATCH_SIZE = 16
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    device = torch.device("xpu")
    BATCH_SIZE = 2
else:
    device = torch.device("cpu")
    BATCH_SIZE = 1


def autocast_context():
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    if device.type == "xpu":
        return torch.amp.autocast("xpu", dtype=torch.bfloat16)
    return nullcontext()


def build_flat_split(sequences):
    document_offsets = []
    valid_counts = []
    offset = 0

    for sequence in sequences:
        valid_count = len(sequence) - BLOCK_SIZE
        if valid_count <= 0:
            raise RuntimeError(
                "A document is too short for the configured context length."
            )

        document_offsets.append(offset)
        valid_counts.append(valid_count)
        offset += len(sequence)

    return (
        torch.cat(sequences),
        torch.tensor(document_offsets, dtype=torch.long),
        torch.tensor(valid_counts, dtype=torch.long),
    )


def build_fixed_eval_batches(data, document_offsets, valid_counts, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    sample_count = EXACT_SAMPLE_COUNT

    document_indices = torch.multinomial(
        valid_counts.to(dtype=torch.float),
        sample_count,
        replacement=True,
        generator=generator,
    )
    selected_counts = valid_counts[document_indices]
    local_starts = (
        torch.rand(sample_count, generator=generator) * selected_counts
    ).to(dtype=torch.long)
    local_starts = torch.minimum(local_starts, selected_counts - 1)
    starts = document_offsets[document_indices] + local_starts
    windows = data[starts.unsqueeze(1) + OFFSETS]
    batches = list(windows.split(BATCH_SIZE))

    if device.type == "cuda":
        batches = [batch.pin_memory() for batch in batches]

    return batches


def load_split_batches(cache_path: Path, seed: int):
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing cache file: {cache_path}")

    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    data, doc_offsets, valid_counts = build_flat_split(cache["val_sequences"])
    return build_fixed_eval_batches(data, doc_offsets, valid_counts, seed=seed)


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
    print(f"Using device: {device} | BATCH_SIZE={BATCH_SIZE} | SAMPLE_COUNT={EXACT_SAMPLE_COUNT}")
    print(f"Checkpoint: {CKPT_PATH}")

    literary_val_batches = load_split_batches(CACHE_PATHS["literary"], seed=42)
    cosmopedia_val_batches = load_split_batches(CACHE_PATHS["cosmopedia"], seed=43)
    code_val_batches = load_split_batches(CACHE_PATHS["python_edu"], seed=44)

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