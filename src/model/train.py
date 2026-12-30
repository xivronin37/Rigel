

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
import cosmopediaBuilder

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
DEFAULT_CHECKPOINT_PATH = INPUT_DIR / "rigel_4.pt"
if not DEFAULT_CHECKPOINT_PATH.is_file():
    DEFAULT_CHECKPOINT_PATH = INPUT_DIR / "rigel_checkpoint.pt"

CHECKPOINT_PATH = Path(
    os.environ.get("RIGEL_CHECKPOINT_PATH", DEFAULT_CHECKPOINT_PATH)
)
CACHE_PATH = INPUT_DIR / "rigel_token_cache.pt"
OUTPUT_CACHE_PATH = OUTPUT_DIR / "rigel_token_cache.pt"
COSMOPEDIA_CACHE_PATH = OUTPUT_DIR / "rigel_cosmopedia_token_cache.pt"
BEST_CHECKPOINT_PATH = LOCAL_CHECKPOINT_DIR / "rigel_best.pt"
FINAL_CHECKPOINT_PATH = OUTPUT_DIR / "rigel_4.1.pt"

BLOCK_SIZE = 512
VOCAB_SIZE = 4099

RETRAIN_BPE = False

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.xpu.is_available():
    device = torch.device("xpu")
else:
    device = torch.device("cpu")

if device.type == "cuda":
    BATCH_SIZE = 32
    GRAD_ACCUM_STEPS = 1
    EVAL_BATCHES = 13
else:
    BATCH_SIZE = 8
    GRAD_ACCUM_STEPS = 4
    EVAL_BATCHES = 25

MAX_STEPS = 6000
EVAL_INTERVAL = 250
PATIENCE = 24
LEARNING_RATE = 1e-4
LITERARY_FRACTION = 0.65
COSMOPEDIA_FRACTION = 0.35
COSMOPEDIA_TOKEN_BUDGET = 72_000_000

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

if len(corpus) < 7: raise RuntimeError("At least 7 books are required.")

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

def calculate_fingerprint(version=b"RIGEL_DATASET_CACHE_V2"):
    hasher = hashlib.sha256()

    hasher.update(version)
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
        torch.tensor(valid_counts, dtype=torch.long)
    )

def initialize_dataset(retrain_bpe=False):
    global tokenizer, train_sequences, val_sequences
    global train_token_count, val_token_count
    global train_data, val_data
    global train_doc_offsets, val_doc_offsets
    global train_valid_counts, val_valid_counts

    tokenizer = None

    if retrain_bpe:
        print("\nTraining BPE tokenizer...")

        tokenizer = create_tokenizer()
        tokenizer.train(train_documents, 4096)
        tokenizer.save(str(OUTPUT_DIR / TOKENIZER_PATH.name))

        print("Tokenizer saved.")

    valid_fingerprints = {
        calculate_fingerprint(b"RIGEL_DATASET_CACHE_V3"),
        calculate_fingerprint(b"RIGEL_DATASET_CACHE_V2"),
        calculate_fingerprint(b"RIGEL_DATASET_CACHE_V1"),
    }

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

                if cache["fingerprint"] in valid_fingerprints:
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

    train_data, train_doc_offsets, train_valid_counts = build_flat_split(
        train_sequences
    )
    val_data, val_doc_offsets, val_valid_counts = build_flat_split(
        val_sequences
    )

initialize_dataset(retrain_bpe=RETRAIN_BPE)

del corpus, train_books, val_books, train_documents, val_documents
del train_sequences, val_sequences

cosmopedia_train_sequences, cosmopedia_val_sequences = (
    cosmopediaBuilder.load_or_build_cache(
        cache_paths=[
            INPUT_DIR / COSMOPEDIA_CACHE_PATH.name,
            COSMOPEDIA_CACHE_PATH
        ],
        output_path=COSMOPEDIA_CACHE_PATH,
        tokenizer_path=TOKENIZER_PATH,
        tokenizer_factory=create_tokenizer,
        block_size=BLOCK_SIZE,
        vocab_size=VOCAB_SIZE,
        token_budget=COSMOPEDIA_TOKEN_BUDGET
    )
)
cosmopedia_train_token_count = sum(
    len(sequence) for sequence in cosmopedia_train_sequences
)
cosmopedia_val_token_count = sum(
    len(sequence) for sequence in cosmopedia_val_sequences
)

(
    cosmopedia_train_data,
    cosmopedia_train_doc_offsets,
    cosmopedia_train_valid_counts
) = build_flat_split(cosmopedia_train_sequences)
(
    cosmopedia_val_data,
    cosmopedia_val_doc_offsets,
    cosmopedia_val_valid_counts
) = build_flat_split(cosmopedia_val_sequences)

del cosmopedia_train_sequences, cosmopedia_val_sequences

print("\nDataset statistics:")
print(f"Training documents: {len(train_doc_offsets)}")
print(f"Validation documents: {len(val_doc_offsets)}")
print(f"Training tokens: {train_token_count:,}")
print(f"Validation tokens: {val_token_count:,}")
print(f"Total tokens: {train_token_count + val_token_count:,}")
print(f"Cosmopedia training tokens: {cosmopedia_train_token_count:,}")
print(f"Cosmopedia validation tokens: {cosmopedia_val_token_count:,}")
print(f"Cosmopedia token budget: {COSMOPEDIA_TOKEN_BUDGET:,}")

OFFSETS = torch.arange(BLOCK_SIZE + 1, dtype=torch.long).unsqueeze(0)
MIXTURE_CYCLE = (
    ([0] * 21 + [1] * 11) * 4
    + [0] * 20
    + [1] * 12
)
training_sample_cursor = 0

def sample_flat_windows(data, document_offsets, valid_counts, count):
    if count == 0:
        return torch.empty((0, BLOCK_SIZE + 1), dtype=torch.long)

    document_indices = torch.multinomial(
        valid_counts.to(dtype=torch.float),
        count,
        replacement=True
    )
    selected_counts = valid_counts[document_indices]
    local_starts = (
        torch.rand(count) * selected_counts
    ).to(dtype=torch.long)
    local_starts = torch.minimum(local_starts, selected_counts - 1)
    starts = document_offsets[document_indices] + local_starts
    return data[starts.unsqueeze(1) + OFFSETS]

def build_fixed_eval_batches(
    data,
    document_offsets,
    valid_counts,
    seed
):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    sample_count = BATCH_SIZE * EVAL_BATCHES

    document_indices = torch.multinomial(
        valid_counts.to(dtype=torch.float),
        sample_count,
        replacement=True,
        generator=generator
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

def getBatch(split):
    global training_sample_cursor

    if split != "train":
        raise ValueError(f"Unsupported training split: {split}")

    selected_sources = [
        MIXTURE_CYCLE[(training_sample_cursor + index) % len(MIXTURE_CYCLE)]
        for index in range(BATCH_SIZE)
    ]
    training_sample_cursor = (
        training_sample_cursor + BATCH_SIZE
    ) % len(MIXTURE_CYCLE)

    literary_count = selected_sources.count(0)
    cosmopedia_count = BATCH_SIZE - literary_count

    literary_batch = sample_flat_windows(
        train_data,
        train_doc_offsets,
        train_valid_counts,
        literary_count
    )
    cosmopedia_batch = sample_flat_windows(
        cosmopedia_train_data,
        cosmopedia_train_doc_offsets,
        cosmopedia_train_valid_counts,
        cosmopedia_count
    )
    batch = torch.cat((literary_batch, cosmopedia_batch))
    batch = batch[torch.randperm(BATCH_SIZE)]

    if device.type == "cuda":
        batch = batch.pin_memory().to(device, non_blocking=True)
    else:
        batch = batch.to(device)

    return batch[:, :-1], batch[:, 1:]

literary_val_batches = build_fixed_eval_batches(
    val_data,
    val_doc_offsets,
    val_valid_counts,
    seed=42
)
cosmopedia_val_batches = build_fixed_eval_batches(
    cosmopedia_val_data,
    cosmopedia_val_doc_offsets,
    cosmopedia_val_valid_counts,
    seed=43
)

@torch.no_grad()
def calculateLoss(model):
    model.eval()
    try:
        results = {}

        for split_name, batches in [
            ("literary", literary_val_batches),
            ("cosmopedia", cosmopedia_val_batches)
        ]:
            total_loss = torch.zeros((), device=device)

            with autocast_context():
                for batch in batches:
                    batch = batch.to(
                        device,
                        non_blocking=device.type == "cuda"
                    )
                    logits = model(batch[:, :-1])
                    loss = F.cross_entropy(
                        logits.reshape(-1, VOCAB_SIZE),
                        batch[:, 1:].reshape(-1)
                    )
                    total_loss += loss

            results[f"{split_name}_val_loss"] = (
                total_loss / len(batches)
            ).item()

        results["combined_val_loss"] = (
            LITERARY_FRACTION * results["literary_val_loss"]
            + COSMOPEDIA_FRACTION * results["cosmopedia_val_loss"]
        )
        return results
    finally:
        model.train()

def main():
    model = Rigel().to(device)
    print(f"Initialization checkpoint: {CHECKPOINT_PATH}")
    model.loadModel(CHECKPOINT_PATH, device=device)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01,
        fused=(device.type == "cuda")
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
                literary_val_loss = losses["literary_val_loss"]
                cosmopedia_val_loss = losses["cosmopedia_val_loss"]
                combined_val_loss = losses["combined_val_loss"]
                if not math.isfinite(combined_val_loss):
                    raise RuntimeError("Validation loss is not finite.")

                current_lr = scheduler.get_last_lr()[0]

                print(
                    f"Step {step}: "
                    f"LR {current_lr:.7g}, "
                    f"literary val loss {literary_val_loss:.4f}, "
                    f"Cosmopedia val loss {cosmopedia_val_loss:.4f}, "
                    f"combined val loss {combined_val_loss:.4f}"
                )

                if combined_val_loss < best_val_loss:
                    best_val_loss = combined_val_loss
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

            for micro_step in range(GRAD_ACCUM_STEPS):
                x, y = getBatch("train")
                with autocast_context():
                    logits = model(x)

                    loss = F.cross_entropy(
                        logits.reshape(-1, VOCAB_SIZE),
                        y.reshape(-1)
                    )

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
