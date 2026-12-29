

import torch
import torch.nn.functional as F
from pathlib import Path
from contextlib import nullcontext
import random
import math
import hashlib
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import dataBuilder

from model import Rigel

import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = Path(os.environ.get("RIGEL_INPUT_DIR", PROJECT_ROOT))
KAGGLE_WORKING_DIR = Path("/kaggle/working")
OUTPUT_DIR = Path(
    os.environ.get(
        "RIGEL_OUTPUT_DIR",
        KAGGLE_WORKING_DIR if KAGGLE_WORKING_DIR.is_dir() else PROJECT_ROOT
    )
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_CHECKPOINT_DIR = (
    Path("/content")
    if Path("/content").is_dir()
    else OUTPUT_DIR
)

TOKENIZER_PATH = INPUT_DIR / "rigel_tokenizer.bin"
CHECKPOINT_PATH = INPUT_DIR / "rigel_checkpoint.pt"
CACHE_PATH = INPUT_DIR / "rigel_token_cache.pt"
OUTPUT_CACHE_PATH = OUTPUT_DIR / "rigel_token_cache.pt"
BEST_CHECKPOINT_PATH = LOCAL_CHECKPOINT_DIR / "rigel_best.pt"
FINAL_CHECKPOINT_PATH = OUTPUT_DIR / "rigel_3_4.pt"

BLOCK_SIZE = 512
VOCAB_SIZE = 4099
EVAL_BATCHES = 25

RETRAIN_BPE = False

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.xpu.is_available():
    device = torch.device("xpu")
else:
    device = torch.device("cpu")

if device.type == "cuda":
    BATCH_SIZE = 16
    GRAD_ACCUM_STEPS = 2
else:
    BATCH_SIZE = 8
    GRAD_ACCUM_STEPS = 4

MAX_STEPS = 6000
EVAL_INTERVAL = 250
PATIENCE = 24
LEARNING_RATE = 1e-4

DEFAULT_CORPUS_PATH = INPUT_DIR / "data" / "rigel_corpus.bin"
if not DEFAULT_CORPUS_PATH.is_file():
    DEFAULT_CORPUS_PATH = INPUT_DIR / "rigel_corpus.bin"

CORPUS_PATH = Path(
    os.environ.get("RIGEL_CORPUS_PATH", DEFAULT_CORPUS_PATH)
)
dataBuilder.CORPUS_PATH = CORPUS_PATH

print(f"Training device: {device}")

USE_FP16 = device.type in ("cuda", "xpu")

def autocast_context(enabled=True):
    if USE_FP16:
        return torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=enabled
        )

    return nullcontext()

corpus = dataBuilder.loadCorpus()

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

    hasher.update(b"RIGEL_DATASET_CACHE_V3")
    hasher.update(str(BLOCK_SIZE).encode())
    hasher.update(str(VOCAB_SIZE).encode())

    for split_name, books in [
        ("train", train_books),
        ("validation", val_books),
    ]:
        hasher.update(split_name.encode())

        for book in books:
            metadata = book["metadata"]
            hasher.update(
                metadata["filename"].encode("utf-8")
            )
            hasher.update(
                metadata["sha256"].encode("utf-8")
            )

    tokenizer_path = (
        OUTPUT_DIR / TOKENIZER_PATH.name
        if RETRAIN_BPE
        else TOKENIZER_PATH
    )
    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)

    hasher.update(tokenizer_path.read_bytes())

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

def create_tokenizer():
    try:
        import rigel_cpp
    except ImportError as error:
        raise RuntimeError(
            "The rigel_cpp tokenizer extension is required to encode documents. "
            "Provide a matching token cache or build rigel_cpp for this platform."
        ) from error

    return rigel_cpp.Tokenizer()

def initialize_dataset(retrain_bpe=False):
    global tokenizer, train_sequences, val_sequences
    global train_token_count, val_token_count
    global train_weights, val_weights
    global train_max_starts, val_max_starts

    tokenizer = None

    if retrain_bpe:
        print("\nTraining BPE tokenizer...")

        tokenizer = create_tokenizer()
        tokenizer.train(train_documents, 4096)
        tokenizer.save(str(OUTPUT_DIR / TOKENIZER_PATH.name))

        print("Tokenizer saved.")

    fingerprint = calculate_fingerprint()

    cache_valid = False

    cache_paths = [CACHE_PATH]
    if OUTPUT_CACHE_PATH != CACHE_PATH:
        cache_paths.append(OUTPUT_CACHE_PATH)

    if not retrain_bpe:
        for cache_path in cache_paths:
            if not cache_path.is_file():
                continue

            print(f"\nChecking tokenization cache: {cache_path}")

            try:
                cache = torch.load(
                    cache_path,
                    map_location="cpu",
                    weights_only=True
                )

                if cache["fingerprint"] == fingerprint:
                    train_sequences = cache["train_sequences"]
                    val_sequences = cache["val_sequences"]

                    cache_valid = True
                    print("Valid cache found. Skipping tokenization.")
                    break

                print("Cache fingerprint mismatch.")

            except (OSError, RuntimeError, KeyError, TypeError, ValueError) as error:
                print(f"Cache could not be loaded: {error}")

        if not cache_valid:
            print("No valid tokenization cache found. Rebuilding.")

    if not cache_valid:
        if tokenizer is None:
            tokenizer = create_tokenizer()
            print(f"\nLoading BPE tokenizer: {TOKENIZER_PATH}")
            tokenizer.load(str(TOKENIZER_PATH))

        print("\nEncoding training documents...")

        train_sequences = encode_documents(train_documents)

        print("Encoding validation documents...")

        val_sequences = encode_documents(val_documents)

        print("Saving tokenization cache...")

        temporary_path = OUTPUT_CACHE_PATH.with_suffix(".tmp")

        torch.save(
            {
                "fingerprint": fingerprint,
                "train_sequences": train_sequences,
                "val_sequences": val_sequences,
            },
            temporary_path
        )

        temporary_path.replace(OUTPUT_CACHE_PATH)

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
    train_max_starts = [len(s) - BLOCK_SIZE for s in train_sequences]
    val_max_starts = [len(s) - BLOCK_SIZE for s in val_sequences]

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
        max_starts = train_max_starts
    else:
        sequences = val_sequences
        weights = val_weights
        max_starts = val_max_starts

    selected = torch.multinomial(
        weights,
        BATCH_SIZE,
        replacement=True
    )

    x_batch = []
    y_batch = []

    for document_index in selected.tolist():
        source = sequences[document_index]
        start = random.randrange(max_starts[document_index])

        x_batch.append(source[start:start + BLOCK_SIZE])
        y_batch.append(source[start + 1:start + BLOCK_SIZE + 1])

    x = torch.stack(x_batch)
    y = torch.stack(y_batch)

    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)

    return x, y

@torch.no_grad()
def calculateLoss(model):
    model.eval()
    results = {}

    for split in ["train", "val"]:
        total_loss = torch.zeros((), device=device)

        with autocast_context():
            for _ in range(EVAL_BATCHES):
                x, y = getBatch(split)

                logits = model(x)

                loss = F.cross_entropy(
                    logits.reshape(-1, VOCAB_SIZE),
                    y.reshape(-1)
                )

                total_loss += loss

        results[split] = (total_loss / EVAL_BATCHES).item()

    model.train()
    return results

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
        enabled=USE_FP16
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
    best_checkpoint_saved = False

    print(
        f"Model parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    print(f"Microbatch size: {BATCH_SIZE}")
    print(f"Gradient accumulation: {GRAD_ACCUM_STEPS}")
    print(f"Effective batch size: {BATCH_SIZE * GRAD_ACCUM_STEPS}")

    try:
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

                    checkpoint_model = getattr(model, "_orig_mod", model)
                    torch.save(
                        checkpoint_model.state_dict(),
                        BEST_CHECKPOINT_PATH
                    )
                    best_checkpoint_saved = True

                    print(f"New best checkpoint saved locally: {BEST_CHECKPOINT_PATH}")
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
    finally:
        if best_checkpoint_saved and BEST_CHECKPOINT_PATH.is_file():
            temporary_path = FINAL_CHECKPOINT_PATH.with_suffix(
                FINAL_CHECKPOINT_PATH.suffix + ".tmp"
            )
            shutil.copyfile(BEST_CHECKPOINT_PATH, temporary_path)
            os.replace(temporary_path, FINAL_CHECKPOINT_PATH)
            print(
                "Best checkpoint copied to "
                f"{FINAL_CHECKPOINT_PATH}"
            )

    if not best_checkpoint_saved:
        raise RuntimeError("Training ended without producing a best checkpoint.")

    print(
        f"Training complete. Best validation loss: {best_val_loss:.4f}. "
        f"Checkpoint saved to {FINAL_CHECKPOINT_PATH}"
    )

if __name__ == "__main__":
    main()
