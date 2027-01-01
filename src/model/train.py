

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

from model import (
    ACTUAL_VOCAB_SIZE,
    BASE_VOCAB_SIZE,
    MAX_SEQ_LEN,
    PADDED_VOCAB_SIZE,
    Rigel
)

import time
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
IS_DDP = WORLD_SIZE > 1
IS_MAIN_PROCESS = RANK == 0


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

RETRAIN_BPE = False
TOKENIZER_PATH = INPUT_DIR / "rigel_5_tokenizer.bin"
ACTIVE_TOKENIZER_PATH = (
    OUTPUT_DIR / TOKENIZER_PATH.name
    if RETRAIN_BPE
    else TOKENIZER_PATH
)
CACHE_PATH = INPUT_DIR / "rigel_5_token_cache.pt"
OUTPUT_CACHE_PATH = OUTPUT_DIR / "rigel_5_token_cache.pt"
COSMOPEDIA_CACHE_PATH = OUTPUT_DIR / "rigel_5_cosmopedia_token_cache.pt"
CODE_CACHE_PATH = OUTPUT_DIR / "rigel_5_python_edu_token_cache.pt"
BEST_CHECKPOINT_PATH = LOCAL_CHECKPOINT_DIR / "rigel_5_best.pt"
FINAL_CHECKPOINT_PATH = OUTPUT_DIR / "rigel_5.pt"

BLOCK_SIZE = MAX_SEQ_LEN
VOCAB_SIZE = ACTUAL_VOCAB_SIZE

if IS_DDP:
    torch.cuda.set_device(LOCAL_RANK)
    dist.init_process_group(backend="nccl")
    device = torch.device("cuda", LOCAL_RANK)
elif torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.xpu.is_available():
    device = torch.device("xpu")
else:
    device = torch.device("cpu")

if device.type == "cuda":
    BATCH_SIZE = 16
    GRAD_ACCUM_STEPS = max(1, 2 // WORLD_SIZE)
    EVAL_BATCHES = 26
elif device.type == "xpu":
    BATCH_SIZE = 2
    GRAD_ACCUM_STEPS = 16
    EVAL_BATCHES = 50
else:
    BATCH_SIZE = 1
    GRAD_ACCUM_STEPS = 32
    EVAL_BATCHES = 100


MAX_STEPS = int(os.environ.get("RIGEL_MAX_STEPS", 10000))
EVAL_INTERVAL = 250
PATIENCE = 24
LEARNING_RATE = float(os.environ.get("RIGEL_LEARNING_RATE", 5e-4))


CODE_FRACTION = 0.45
COSMOPEDIA_FRACTION = 0.35
LITERARY_FRACTION = 0.20
TOKENIZER_SAMPLE_BYTES = 2_000_000
CODE_TOKENIZER_SAMPLE_BYTES = int(TOKENIZER_SAMPLE_BYTES * CODE_FRACTION)
COSMOPEDIA_TOKENIZER_SAMPLE_BYTES = int(
    TOKENIZER_SAMPLE_BYTES * COSMOPEDIA_FRACTION
)
LITERARY_TOKENIZER_SAMPLE_BYTES = (
    TOKENIZER_SAMPLE_BYTES
    - CODE_TOKENIZER_SAMPLE_BYTES
    - COSMOPEDIA_TOKENIZER_SAMPLE_BYTES
)
CODE_TOKEN_BUDGET = min(
    120_000_000,
    max(
        100_000_000,
        math.ceil(
            MAX_STEPS
            * BATCH_SIZE
            * GRAD_ACCUM_STEPS
            * BLOCK_SIZE
            * CODE_FRACTION
            / (1 - cosmopediaBuilder.VALIDATION_FRACTION)
        )
    )
)
COSMOPEDIA_TOKEN_BUDGET = max(
    cosmopediaBuilder.TOKEN_BUDGET,
    math.ceil(
        MAX_STEPS
        * BATCH_SIZE
        * GRAD_ACCUM_STEPS
        * BLOCK_SIZE
        * COSMOPEDIA_FRACTION
        / (1 - cosmopediaBuilder.VALIDATION_FRACTION)
    )
)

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

    if not ACTIVE_TOKENIZER_PATH.is_file():
        raise FileNotFoundError(ACTIVE_TOKENIZER_PATH)

    hasher.update(ACTIVE_TOKENIZER_PATH.read_bytes())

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
        code_bpe_documents = cosmopediaBuilder.collect_text_sample(
            cosmopediaBuilder.stream_dataset(cosmopediaBuilder.CODE_CONFIG),
            CODE_TOKENIZER_SAMPLE_BYTES,
            "Python-edu",
            training_only=True
        )
        cosmopedia_bpe_documents = cosmopediaBuilder.collect_text_sample(
            cosmopediaBuilder.stream_dataset(cosmopediaBuilder.DATASET_CONFIG),
            COSMOPEDIA_TOKENIZER_SAMPLE_BYTES,
            "Cosmopedia",
            training_only=True
        )
        literary_bpe_documents = cosmopediaBuilder.collect_text_sample(
            ({"text": document} for document in train_documents),
            LITERARY_TOKENIZER_SAMPLE_BYTES,
            "Literary",
            training_only=False
        )
        bpe_documents = (
            code_bpe_documents
            + cosmopedia_bpe_documents
            + literary_bpe_documents
        )
        print(
            f"Training BPE on {TOKENIZER_SAMPLE_BYTES:,} balanced "
            "UTF-8 bytes (45% code, 35% Cosmopedia, 20% literary)."
        )
        tokenizer.train(bpe_documents, BASE_VOCAB_SIZE)
        tokenizer.save(str(ACTIVE_TOKENIZER_PATH))
        del bpe_documents, code_bpe_documents
        del cosmopedia_bpe_documents, literary_bpe_documents

        print("Tokenizer saved.")

    fingerprint = calculate_fingerprint(b"RIGEL5_DATASET_CACHE_V2")
    valid_fingerprints = {fingerprint}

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
            print(f"\nLoading BPE tokenizer: {ACTIVE_TOKENIZER_PATH}")
            tokenizer.load(str(ACTIVE_TOKENIZER_PATH))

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
            INPUT_DIR / "cosmopedia_shard_1.pt",
            OUTPUT_DIR / "cosmopedia_shard_1.pt",
        ],
        output_path=OUTPUT_DIR / "cosmopedia_shard_1.pt",
        tokenizer_path=ACTIVE_TOKENIZER_PATH,
        tokenizer_factory=create_tokenizer,
        block_size=BLOCK_SIZE,
        vocab_size=VOCAB_SIZE,
        token_budget=COSMOPEDIA_TOKEN_BUDGET,
        shard_id=1,
        skip_tokens=COSMOPEDIA_TOKEN_BUDGET,
    )
)

python_edu_train_sequences, python_edu_val_sequences = (
    cosmopediaBuilder.load_or_build_cache(
        cache_paths=[
            INPUT_DIR / "python-edu_shard_1.pt",
            OUTPUT_DIR / "python-edu_shard_1.pt",
        ],
        output_path=OUTPUT_DIR / "python-edu_shard_1.pt",
        tokenizer_path=ACTIVE_TOKENIZER_PATH,
        tokenizer_factory=create_tokenizer,
        block_size=BLOCK_SIZE,
        vocab_size=VOCAB_SIZE,
        token_budget=CODE_TOKEN_BUDGET,
        dataset_config=cosmopediaBuilder.CODE_CONFIG,
        source_name="Python-edu",
        shard_id=1,
        skip_tokens=CODE_TOKEN_BUDGET,
    )
)

cosmopedia_train_token_count = sum(
    len(sequence) for sequence in cosmopedia_train_sequences
)

cosmopedia_val_token_count = sum(
    len(sequence) for sequence in cosmopedia_val_sequences
)

code_train_token_count = sum(
    len(sequence) for sequence in python_edu_train_sequences
)

code_val_token_count = sum(
    len(sequence) for sequence in python_edu_val_sequences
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
(
    code_train_data,
    code_train_doc_offsets,
    code_train_valid_counts
) = build_flat_split(python_edu_train_sequences)
(
    code_val_data,
    code_val_doc_offsets,
    code_val_valid_counts
) = build_flat_split(python_edu_val_sequences)

del cosmopedia_train_sequences, cosmopedia_val_sequences
del python_edu_train_sequences, python_edu_val_sequences

print("\nDataset statistics:")
print(f"Python-edu training tokens: {code_train_token_count:,}")
print(f"Python-edu validation tokens: {code_val_token_count:,}")
print(f"Python-edu token budget: {CODE_TOKEN_BUDGET:,}")
print(f"Training documents: {len(train_doc_offsets)}")
print(f"Validation documents: {len(val_doc_offsets)}")
print(f"Training tokens: {train_token_count:,}")
print(f"Validation tokens: {val_token_count:,}")
print(f"Total tokens: {train_token_count + val_token_count:,}")
print(f"Cosmopedia training tokens: {cosmopedia_train_token_count:,}")
print(f"Cosmopedia validation tokens: {cosmopedia_val_token_count:,}")
print(f"Cosmopedia token budget: {COSMOPEDIA_TOKEN_BUDGET:,}")

OFFSETS = torch.arange(BLOCK_SIZE + 1, dtype=torch.long).unsqueeze(0)
_mixture_targets = (
    round(160 * LITERARY_FRACTION),
    round(160 * COSMOPEDIA_FRACTION),
    round(160 * CODE_FRACTION)
)
_mixture_counts = [0, 0, 0]
MIXTURE_CYCLE = []
for _position in range(sum(_mixture_targets)):
    _source = max(
        range(len(_mixture_targets)),
        key=lambda source: (
            (_position + 1) * _mixture_targets[source]
            / sum(_mixture_targets)
            - _mixture_counts[source]
        )
    )
    MIXTURE_CYCLE.append(_source)
    _mixture_counts[_source] += 1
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

    source_counts = [
        selected_sources.count(source)
        for source in range(3)
    ]
    literary_batch = sample_flat_windows(
        train_data,
        train_doc_offsets,
        train_valid_counts,
        source_counts[0]
    )
    cosmopedia_batch = sample_flat_windows(
        cosmopedia_train_data,
        cosmopedia_train_doc_offsets,
        cosmopedia_train_valid_counts,
        source_counts[1]
    )
    code_batch = sample_flat_windows(
        code_train_data,
        code_train_doc_offsets,
        code_train_valid_counts,
        source_counts[2]
    )
    batch = torch.cat((literary_batch, cosmopedia_batch, code_batch))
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

code_val_batches = build_fixed_eval_batches(
    code_val_data,
    code_val_doc_offsets,
    code_val_valid_counts,
    seed=44
)

@torch.no_grad()
def calculateLoss(model):
    model.eval()
    try:
        results = {}

        for split_name, batches in [
            ("literary", literary_val_batches),
            ("cosmopedia", cosmopedia_val_batches),
            ("python_edu", code_val_batches)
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
                        logits.reshape(-1, PADDED_VOCAB_SIZE),
                        batch[:, 1:].reshape(-1)
                    )
                    total_loss += loss

            results[f"{split_name}_val_loss"] = (
                total_loss / len(batches)
            ).item()

        results["combined_val_loss"] = (
            LITERARY_FRACTION * results["literary_val_loss"]
            + COSMOPEDIA_FRACTION * results["cosmopedia_val_loss"]
            + CODE_FRACTION * results["python_edu_val_loss"]
        )
        return results
    finally:
        model.train()

def main():
    torch.manual_seed(42 + RANK)
    model = Rigel().to(device)

    resume_path = os.environ.get("RIGEL_RESUME_CHECKPOINT")
    if resume_path:
        if IS_MAIN_PROCESS:
            print(f"Resuming Rigel 5 weights from {resume_path} (world_size={WORLD_SIZE}).")
        model.loadModel(resume_path, device=device)
    elif IS_MAIN_PROCESS:
        print(f"Initializing Rigel 5 from scratch (world_size={WORLD_SIZE}).")

    if IS_DDP:
        model = DDP(model, device_ids=[LOCAL_RANK])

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
                python_edu_val_loss = losses["python_edu_val_loss"]
                combined_val_loss = losses["combined_val_loss"]
                if not math.isfinite(combined_val_loss):
                    raise RuntimeError("Validation loss is not finite.")

                current_lr = scheduler.get_last_lr()[0]

                print(
                    f"Step {step}: "
                    f"LR {current_lr:.7g}, "
                    f"literary val loss {literary_val_loss:.4f}, "
                    f"Cosmopedia val loss {cosmopedia_val_loss:.4f}, "
                    f"Python-edu val loss {python_edu_val_loss:.4f}, "
                    f"combined val loss {combined_val_loss:.4f}"
                )

                if combined_val_loss < best_val_loss:
                    best_val_loss = combined_val_loss
                    bad_evals = 0

                    if IS_MAIN_PROCESS:
                        raw_model = getattr(model, "_orig_mod", model)
                        raw_model = getattr(raw_model, "module", raw_model)
                        tmp_path = BEST_CHECKPOINT_PATH.with_suffix(
                            BEST_CHECKPOINT_PATH.suffix + ".tmp"
                        )
                        torch.save(raw_model.state_dict(), tmp_path)
                        os.replace(tmp_path, BEST_CHECKPOINT_PATH)
                        best_checkpoint_saved = True
                        print(f"New best checkpoint saved locally: {BEST_CHECKPOINT_PATH}", flush=True)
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
                        logits.reshape(-1, PADDED_VOCAB_SIZE),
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
        if IS_MAIN_PROCESS and best_checkpoint_saved and BEST_CHECKPOINT_PATH.is_file():
            temporary_path = FINAL_CHECKPOINT_PATH.with_suffix(
                FINAL_CHECKPOINT_PATH.suffix + ".tmp"
            )
            shutil.copyfile(BEST_CHECKPOINT_PATH, temporary_path)
            os.replace(temporary_path, FINAL_CHECKPOINT_PATH)
            print(f"Best checkpoint copied to {FINAL_CHECKPOINT_PATH}")
        if IS_DDP and dist.is_initialized():
            dist.destroy_process_group()

    if not best_checkpoint_saved:
        raise RuntimeError("Training ended without producing a best checkpoint.")

    print(
        f"Training complete. Best validation loss: {best_val_loss:.4f}. "
        f"Checkpoint saved to {FINAL_CHECKPOINT_PATH}"
    )

if __name__ == "__main__":
    main()
