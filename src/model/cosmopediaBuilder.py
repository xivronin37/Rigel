import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch


DATASET_ID = "HuggingFaceTB/smollm-corpus"
DATASET_CONFIG = "cosmopedia-v2"
DATASET_REVISION = os.environ.get("RIGEL_COSMOPEDIA_REVISION", "main")
SPLIT_SEED = 42
TOKEN_BUDGET = 72_000_000
VALIDATION_FRACTION = 0.05
PROGRESS_INTERVAL_TOKENS = 5_000_000


def _fingerprint(
    tokenizer_path: Path,
    block_size: int,
    vocab_size: int,
    token_budget: int
) -> str:
    hasher = hashlib.sha256()
    hasher.update(b"RIGEL_COSMOPEDIA_CACHE_V2")
    hasher.update(DATASET_ID.encode())
    hasher.update(DATASET_CONFIG.encode())
    hasher.update(DATASET_REVISION.encode())
    hasher.update(str(SPLIT_SEED).encode())
    hasher.update(str(token_budget).encode())
    hasher.update(str(VALIDATION_FRACTION).encode())
    hasher.update(str(block_size).encode())
    hasher.update(str(vocab_size).encode())
    hasher.update(tokenizer_path.read_bytes())
    return hasher.hexdigest()


def _is_validation_document(index: int) -> bool:
    digest = hashlib.sha256(
        f"{SPLIT_SEED}:{index}".encode()
    ).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    return value < VALIDATION_FRACTION


def collect_tokens(
    examples,
    tokenizer,
    block_size: int,
    token_budget: int = TOKEN_BUDGET
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    validation_budget = int(token_budget * VALIDATION_FRACTION)
    train_budget = token_budget - validation_budget
    train_sequences = []
    val_sequences = []
    train_tokens = 0
    val_tokens = 0
    next_progress_tokens = PROGRESS_INTERVAL_TOKENS
    workers = min(8, os.cpu_count() or 4)
    pending_documents = []

    print(f"Tokenizing Cosmopedia with {workers} threads...")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        def collect_pending_documents():
            nonlocal train_tokens, val_tokens, next_progress_tokens

            encoded_documents = executor.map(
                lambda document: tokenizer.encode(document[1], True, True),
                pending_documents
            )

            for (is_validation, _), tokens in zip(
                pending_documents,
                encoded_documents
            ):
                if train_tokens >= train_budget and val_tokens >= validation_budget:
                    break

                current_tokens = val_tokens if is_validation else train_tokens
                target_tokens = validation_budget if is_validation else train_budget
                if current_tokens >= target_tokens:
                    continue
                if len(tokens) <= block_size:
                    continue

                remaining = target_tokens - current_tokens
                if len(tokens) > remaining and remaining > block_size:
                    tokens = tokens[:remaining]

                sequence = torch.tensor(tokens, dtype=torch.long)
                if is_validation:
                    val_sequences.append(sequence)
                    val_tokens += len(sequence)
                else:
                    train_sequences.append(sequence)
                    train_tokens += len(sequence)

                total_tokens = train_tokens + val_tokens
                if total_tokens >= next_progress_tokens:
                    print(
                        f"Cosmopedia tokenized {total_tokens:,}/"
                        f"{token_budget:,} tokens "
                        f"(train {train_tokens:,}, validation {val_tokens:,})."
                    )
                    next_progress_tokens = (
                        total_tokens // PROGRESS_INTERVAL_TOKENS + 1
                    ) * PROGRESS_INTERVAL_TOKENS

        for index, example in enumerate(examples):
            if train_tokens >= train_budget and val_tokens >= validation_budget:
                break
            if not isinstance(example, dict):
                continue

            text = example.get("text")
            if not isinstance(text, str) or not text.strip():
                continue

            is_validation = _is_validation_document(index)
            current_tokens = val_tokens if is_validation else train_tokens
            target_tokens = validation_budget if is_validation else train_budget
            if current_tokens >= target_tokens:
                continue

            pending_documents.append((is_validation, text))
            if len(pending_documents) >= workers:
                collect_pending_documents()
                pending_documents.clear()

        if pending_documents:
            collect_pending_documents()

    if train_tokens < train_budget or val_tokens < validation_budget:
        raise RuntimeError(
            "Cosmopedia stream ended before reaching the token targets: "
            f"train {train_tokens:,}/{train_budget:,}, "
            f"validation {val_tokens:,}/{validation_budget:,}."
        )

    return train_sequences, val_sequences


def load_or_build_cache(
    cache_paths: list[Path],
    output_path: Path,
    tokenizer_path: Path,
    tokenizer_factory,
    block_size: int,
    vocab_size: int,
    token_budget: int = TOKEN_BUDGET
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    fingerprint = _fingerprint(
        tokenizer_path,
        block_size,
        vocab_size,
        token_budget
    )

    checked_paths = []
    for cache_path in [*cache_paths, output_path]:
        if cache_path not in checked_paths:
            checked_paths.append(cache_path)

    for cache_path in checked_paths:
        if not cache_path.is_file():
            continue

        print(f"Checking Cosmopedia token cache: {cache_path}")
        try:
            cache = torch.load(
                cache_path,
                map_location="cpu",
                weights_only=True
            )
            if cache["fingerprint"] == fingerprint:
                print("Valid Cosmopedia cache found.")
                return cache["train_sequences"], cache["val_sequences"]

            print("Cosmopedia cache fingerprint mismatch.")
        except (OSError, RuntimeError, KeyError, TypeError, ValueError) as error:
            print(f"Cosmopedia cache could not be loaded: {error}")

    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "The 'datasets' package is required to stream Cosmopedia. "
            "Install it with 'pip install datasets'."
        ) from error

    tokenizer = tokenizer_factory()
    tokenizer.load(str(tokenizer_path))

    print(
        f"Streaming {DATASET_ID} ({DATASET_CONFIG}) "
        f"at revision {DATASET_REVISION}..."
    )
    examples = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split="train",
        streaming=True,
        revision=DATASET_REVISION
    )
    train_sequences, val_sequences = collect_tokens(
        examples,
        tokenizer,
        block_size,
        token_budget
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )
    torch.save(
        {
            "fingerprint": fingerprint,
            "train_sequences": train_sequences,
            "val_sequences": val_sequences
        },
        temporary_path
    )
    os.replace(temporary_path, output_path)

    print(f"Cosmopedia token cache saved: {output_path}")
    return train_sequences, val_sequences
