

import torch
import torch.nn.functional as F
from pathlib import Path
from contextlib import nullcontext
import random
import math
import hashlib
from concurrent.futures import ThreadPoolExecutor
import os

from model import Rigel
from dataBuilder import loadCorpus
import rigel_cpp

import time

TOKENIZER_PATH = Path("rigel_tokenizer.bin")
CHECKPOINT_PATH = Path("rigel_checkpoint.pt")
CACHE_PATH = Path("rigel_token_cache.pt")

BATCH_SIZE = 8
BLOCK_SIZE = 512
VOCAB_SIZE = 4099

RETRAIN_BPE = False

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.xpu.is_available():
    device = torch.device("xpu")
else:
    device = torch.device("cpu")

print(f"Training device: {device}")

USE_XPU_FP16 = device.type == "xpu"

def autocast_context(enabled=True):
    if USE_XPU_FP16:
        return torch.autocast(
            device_type="xpu",
            dtype=torch.float16,
            enabled=enabled
        )

    return nullcontext()

corpus = loadCorpus()

if len(corpus) < 7:
    raise RuntimeError("At least 7 books are required.")

rng = random.Random(42)
rng.shuffle(corpus)

val_books = corpus[:6]
train_books = corpus[6:]

print("\nTraining books:")
for book in train_books:
    print(f"  {book['metadata']['filename']}")

print("\nValidation books:")
for book in val_books:
    print(f"  {book['metadata']['filename']}")

train_documents = [
    book["text"]
    for book in train_books
]

val_documents = [
    book["text"]
    for book in val_books
]

def calculate_fingerprint():
    hasher = hashlib.sha256()

    hasher.update(b"RIGEL_DATASET_CACHE_V2")
    hasher.update(str(BLOCK_SIZE).encode())
    hasher.update(str(VOCAB_SIZE).encode())

    for split_name, books, documents in [
        ("train", train_books, train_documents),
        ("validation", val_books, val_documents),
    ]:
        hasher.update(split_name.encode())

        for book, document in zip(books, documents):
            metadata = book["metadata"]

            hasher.update(
                metadata["filename"].encode("utf-8")
            )

            hasher.update(
                metadata["sha256"].encode("utf-8")
            )

            hasher.update(document.encode("utf-8"))

    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError(TOKENIZER_PATH)

    hasher.update(TOKENIZER_PATH.read_bytes())

    return hasher.hexdigest()

def encode_one(document):
    return torch.tensor(
        tokenizer.encode(document, True, True),
        dtype=torch.long
    )

def encode_documents(documents):
    workers = min(8, os.cpu_count() or 4)

    print(f"Encoding with {workers} threads...")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        sequences = list(
            executor.map(encode_one, documents)
        )

    for sequence in sequences:
        if len(sequence) <= BLOCK_SIZE:
            raise RuntimeError(
                "A document is too short for the configured context length."
            )

    return sequences

def initialize_dataset(retrain_bpe=False):
    global tokenizer, train_sequences, val_sequences
    global train_token_count, val_token_count
    global train_weights, val_weights

    tokenizer = rigel_cpp.Tokenizer()

    if retrain_bpe:
        print("\nTraining BPE tokenizer...")

        tokenizer.train(train_documents, 4096)
        tokenizer.save(str(TOKENIZER_PATH))

        print("Tokenizer saved.")

    else:
        print(f"\nLoading BPE tokenizer: {TOKENIZER_PATH}")
        tokenizer.load(str(TOKENIZER_PATH))

    fingerprint = calculate_fingerprint()

    cache_valid = False

    if not retrain_bpe and CACHE_PATH.is_file():
        print("\nChecking tokenization cache...")

        try:
            cache = torch.load(
                CACHE_PATH,
                map_location="cpu",
                weights_only=True
            )

            if cache["fingerprint"] == fingerprint:
                train_sequences = cache["train_sequences"]
                val_sequences = cache["val_sequences"]

                cache_valid = True
                print("Valid cache found. Skipping tokenization.")

            else:
                print("Cache fingerprint mismatch. Rebuilding.")

        except (OSError, RuntimeError, KeyError, TypeError, ValueError) as error:
            print(f"Cache could not be loaded: {error}")
            print("Rebuilding cache.")

    if not cache_valid:
        print("\nEncoding training documents...")

        train_sequences = encode_documents(train_documents)

        print("Encoding validation documents...")

        val_sequences = encode_documents(val_documents)

        print("Saving tokenization cache...")

        temporary_path = CACHE_PATH.with_suffix(".tmp")

        torch.save(
            {
                "fingerprint": fingerprint,
                "train_sequences": train_sequences,
                "val_sequences": val_sequences,
            },
            temporary_path
        )

        temporary_path.replace(CACHE_PATH)

        print("Cache saved.")

    train_token_count = sum(len(s) for s in train_sequences)
    val_token_count = sum(len(s) for s in val_sequences)

    train_weights = torch.tensor(
        [len(s) - BLOCK_SIZE for s in train_sequences],
        dtype=torch.float
    )

    val_weights = torch.tensor(
        [len(s) - BLOCK_SIZE for s in val_sequences],
        dtype=torch.float
    )

initialize_dataset(retrain_bpe=RETRAIN_BPE)

print("\nDataset statistics:")
print(f"Training documents: {len(train_sequences)}")
print(f"Validation documents: {len(val_sequences)}")
print(f"Training tokens: {train_token_count:,}")
print(f"Validation tokens: {val_token_count:,}")
print(f"Total tokens: {train_token_count + val_token_count:,}")

def getBatch(split):
    if split == "train":
        sequences = train_sequences
        weights = train_weights
    else:
        sequences = val_sequences
        weights = val_weights

    selected = torch.multinomial(
        weights,
        BATCH_SIZE,
        replacement=True
    )

    x_batch = []
    y_batch = []

    for document_index in selected.tolist():
        source = sequences[document_index]

        start = torch.randint(
            0,
            len(source) - BLOCK_SIZE,
            (1,)
        ).item()

        x_batch.append(source[start:start + BLOCK_SIZE])
        y_batch.append(source[start + 1:start + BLOCK_SIZE + 1])

    x = torch.stack(x_batch).to(device)
    y = torch.stack(y_batch).to(device)

    return x, y

@torch.no_grad()
def calculateLoss(model):
    model.eval()
    results = {}

    for split in ["train", "val"]:
        total_loss = torch.zeros((), device=device)

        with autocast_context():
            for k in range(50):
                x, y = getBatch(split)

                logits = model(x)

                loss = F.cross_entropy(
                    logits.reshape(-1, VOCAB_SIZE),
                    y.reshape(-1)
                )

                total_loss += loss

        results[split] = (total_loss / 50).item()

    model.train()
    return results

MAX_STEPS = 6000
EVAL_INTERVAL = 250
PATIENCE = 12
LEARNING_RATE = 5e-4

GRAD_ACCUM_STEPS = 4

def main():
    model = Rigel().to(device)
    model.loadModel(CHECKPOINT_PATH, device=device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    scaler = torch.amp.GradScaler(
        device.type,
        enabled=USE_XPU_FP16
    )

    TOTAL_STEPS = MAX_STEPS
    WARMUP_STEPS = int(TOTAL_STEPS * 0.03)
    MIN_LR_RATIO = 0.1

    def lr_lambda(step):
        if step < WARMUP_STEPS:
            return (step + 1) / WARMUP_STEPS

        progress = (step - WARMUP_STEPS) / (
            TOTAL_STEPS - WARMUP_STEPS
        )
        progress = min(progress, 1.0)

        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

        return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda
    )

    best_val_loss = float("inf")
    bad_evals = 0

    print(
        f"Model parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    print(f"Microbatch size: {BATCH_SIZE}")
    print(f"Gradient accumulation: {GRAD_ACCUM_STEPS}")
    print(f"Effective batch size: {BATCH_SIZE * GRAD_ACCUM_STEPS}")

    for step in range(MAX_STEPS + 1):
        if step % EVAL_INTERVAL == 0:
            losses = calculateLoss(model)
            train_loss = losses["train"]
            val_loss = losses["val"]
            if not math.isfinite(val_loss):
                raise RuntimeError("Validation loss is not finite.")

            current_lr = scheduler.get_last_lr()[0]

            print(
                f"Step {step}: "
                f"LR {current_lr:.7g}, "
                f"train loss {train_loss:.4f}, "
                f"val loss {val_loss:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                bad_evals = 0

                torch.save(
                    model.state_dict(),
                    "rigel_best.pt"
                )

                print("New best checkpoint saved.")
            else:
                bad_evals += 1

            if bad_evals >= PATIENCE:
                print("Early stopping triggered.")
                break

        if step == MAX_STEPS: break

        optimizer.zero_grad(set_to_none=True)

        with autocast_context():
            for micro_step in range(GRAD_ACCUM_STEPS):
                x, y = getBatch("train")

                logits = model(x)

                loss = F.cross_entropy(
                    logits.reshape(-1, VOCAB_SIZE),
                    y.reshape(-1)
                )

                with autocast_context(enabled=False):
                    scaler.scale(
                        loss / GRAD_ACCUM_STEPS
                    ).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        if scaler.get_scale() >= previous_scale:
            scheduler.step()

    model.load_state_dict(
        torch.load(
            "rigel_best.pt",
            map_location=device,
            weights_only=True
        )
    )

    torch.save(
        model.state_dict(),
        "rigel_checkpoint.pt"
    )

    print(f"Training complete. Best validation loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()
