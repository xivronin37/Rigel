
import hashlib
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch


DATASET_ID = "HuggingFaceTB/smollm-corpus"
DATASET_CONFIG = "cosmopedia-v2"
CODE_CONFIG = "python-edu"

DATASET_REVISION = os.environ.get(
    "RIGEL_SMOLLM_REVISION",
    os.environ.get("RIGEL_COSMOPEDIA_REVISION", "main")
)

PYTHON_PARQUET_DIR = Path("C:/Projects/Rigel/data/python-edu/data")

SPLIT_SEED = 42
TOKEN_BUDGET = 72_000_000
VALIDATION_FRACTION = 0.05

PROGRESS_INTERVAL_TOKENS = 5_000_000
CHECKPOINT_INTERVAL_TOKENS = 5_000_000
PACK_TARGET = 4096


def _python_parquet_files() -> list[Path]:
    files = sorted(PYTHON_PARQUET_DIR.glob("*.parquet"))

    if len(files) != 4:
        raise FileNotFoundError(
            f"Expected 4 Python Parquet shards in "
            f"{PYTHON_PARQUET_DIR}, found {len(files)}."
        )

    return files

def _fingerprint(
    tokenizer_path: Path,
    block_size: int,
    vocab_size: int,
    token_budget: int,
    dataset_config: str,
    cache_version: bytes = b"RIGEL_TOKEN_CACHE_V5",
) -> str:
    hasher = hashlib.sha256()

    hasher.update(cache_version)
    hasher.update(DATASET_ID.encode())
    hasher.update(dataset_config.encode())
    hasher.update(DATASET_REVISION.encode())
    hasher.update(str(SPLIT_SEED).encode())
    hasher.update(str(token_budget).encode())
    hasher.update(str(VALIDATION_FRACTION).encode())
    hasher.update(str(block_size).encode())
    hasher.update(str(vocab_size).encode())

    if dataset_config == CODE_CONFIG:
        hasher.update(b"Nan-Do/code-search-net-python")

        for path in _python_parquet_files():
            stat = path.stat()
            hasher.update(path.name.encode())
            hasher.update(str(stat.st_size).encode())
            hasher.update(str(stat.st_mtime_ns).encode())

    hasher.update(tokenizer_path.read_bytes())

    return hasher.hexdigest()

def _is_validation_document(index: int) -> bool:
    digest = hashlib.sha256(
        f"{SPLIT_SEED}:{index}".encode()
    ).digest()

    value = int.from_bytes(digest[:8], "big") / 2**64
    return value < VALIDATION_FRACTION

def stream_dataset(dataset_config: str):
    from datasets import load_dataset

    if dataset_config == CODE_CONFIG:
        parquet_files = _python_parquet_files()

        print(
            f"Loading {len(parquet_files)} local Python shards...",
            flush=True
        )

        records = load_dataset(
            "parquet",
            data_files=[str(path) for path in parquet_files],
            split="train",
            streaming=True
        )

        return (
            {
                "text": record.get("whole_func_string")
                or record.get("code")
                or ""
            }
            for record in records
        )

    return load_dataset(
        DATASET_ID,
        dataset_config,
        split="train",
        streaming=True,
        revision=DATASET_REVISION
    )

def collect_text_sample(
    examples,
    byte_budget: int,
    source_name: str,
    training_only: bool = True
) -> list[str]:
    documents = []
    collected_bytes = 0

    for index, example in enumerate(examples):
        if training_only and _is_validation_document(index):
            continue

        if isinstance(example, str):
            text = example
        elif isinstance(example, dict):
            text = example.get("text")
        else:
            continue

        if not isinstance(text, str) or not text.strip():
            continue

        encoded = text.encode("utf-8")
        remaining = byte_budget - collected_bytes

        if len(encoded) > remaining:
            text = encoded[:remaining].decode(
                "utf-8",
                errors="ignore"
            )

            if not text:
                continue

            encoded = text.encode("utf-8")

        documents.append(text)
        collected_bytes += len(encoded)

        if collected_bytes >= byte_budget:
            break

    if collected_bytes < byte_budget:
        raise RuntimeError(
            f"{source_name} provided only {collected_bytes:,}/"
            f"{byte_budget:,} UTF-8 bytes for tokenizer training."
        )

    print(
        f"Collected {collected_bytes:,} UTF-8 bytes for "
        f"{source_name} tokenizer sample."
    )

    return documents

def _atomic_torch_save(data, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(path.name + ".tmp")

    torch.save(data, temporary_path)
    os.replace(temporary_path, path)

def _load_partial_checkpoint(
    partial_dir: Path,
    fingerprint: str
):
    manifest_path = partial_dir / "manifest.pt"

    if not manifest_path.is_file(): return None

    try:
        manifest = torch.load(
            manifest_path,
            map_location="cpu",
            weights_only=True
        )

        if manifest["fingerprint"] != fingerprint:
            print("Partial checkpoint fingerprint mismatch.")
            return None

        train_sequences = []
        val_sequences = []

        for shard_name in manifest["shards"]:
            shard_path = partial_dir / shard_name

            shard = torch.load(
                shard_path,
                map_location="cpu",
                weights_only=True
            )

            train_sequences.extend(shard["train_sequences"])
            val_sequences.extend(shard["val_sequences"])

        state = {
            "next_record_index": manifest["next_record_index"],
            "train_tokens": manifest["train_tokens"],
            "val_tokens": manifest["val_tokens"],
            "train_pack": manifest["train_pack"],
            "val_pack": manifest["val_pack"],
            "train_sequences": train_sequences,
            "val_sequences": val_sequences,
            "shards": manifest["shards"],
            "next_shard_index": manifest["next_shard_index"],
            "next_checkpoint_tokens": manifest[
                "next_checkpoint_tokens"
            ]
        }

        print(
            f"Resuming {partial_dir.name}: "
            f"{state['train_tokens'] + state['val_tokens']:,} "
            f"tokens already processed."
        )

        return state

    except (
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        ValueError
    ) as error:
        raise RuntimeError(
            f"Could not restore partial tokenization checkpoint "
            f"{partial_dir}: {error}"
        ) from error

def _save_partial_checkpoint(
    partial_dir: Path,
    fingerprint: str,
    state: dict,
    new_train_sequences: list,
    new_val_sequences: list
):
    partial_dir.mkdir(parents=True, exist_ok=True)

    shards = list(state["shards"])
    next_shard_index = state["next_shard_index"]

    if new_train_sequences or new_val_sequences:
        shard_name = f"shard_{next_shard_index:06d}.pt"

        _atomic_torch_save(
            {
                "train_sequences": new_train_sequences,
                "val_sequences": new_val_sequences
            },
            partial_dir / shard_name
        )

        shards.append(shard_name)
        next_shard_index += 1

    manifest = {
        "fingerprint": fingerprint,
        "next_record_index": state["next_record_index"],
        "train_tokens": state["train_tokens"],
        "val_tokens": state["val_tokens"],
        "train_pack": state["train_pack"],
        "val_pack": state["val_pack"],
        "shards": shards,
        "next_shard_index": next_shard_index,
        "next_checkpoint_tokens": state["next_checkpoint_tokens"]
    }

    _atomic_torch_save(
        manifest,
        partial_dir / "manifest.pt"
    )

    state["shards"] = shards
    state["next_shard_index"] = next_shard_index

def collect_tokens(
    examples,
    tokenizer,
    block_size: int,
    token_budget: int = TOKEN_BUDGET,
    source_name: str = "Cosmopedia",
    partial_dir: Path | None = None,
    fingerprint: str | None = None
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    validation_budget = int(token_budget * VALIDATION_FRACTION)
    train_budget = token_budget - validation_budget

    workers = min(8, os.cpu_count() or 4)
    is_python = source_name == "Python-edu"

    state = None

    if partial_dir is not None and fingerprint is not None:
        state = _load_partial_checkpoint(
            partial_dir,
            fingerprint
        )

    if state is None:
        state = {
            "next_record_index": 0,
            "train_tokens": 0,
            "val_tokens": 0,
            "train_pack": [],
            "val_pack": [],
            "train_sequences": [],
            "val_sequences": [],
            "shards": [],
            "next_shard_index": 0,
            "next_checkpoint_tokens": CHECKPOINT_INTERVAL_TOKENS
        }

    train_sequences = state["train_sequences"]
    val_sequences = state["val_sequences"]

    train_tokens = state["train_tokens"]
    val_tokens = state["val_tokens"]

    train_pack = state["train_pack"]
    val_pack = state["val_pack"]

    saved_train_count = len(train_sequences)
    saved_val_count = len(val_sequences)

    pending_documents = []
    next_record_index = state["next_record_index"]

    next_progress_tokens = (
        (train_tokens + val_tokens) // PROGRESS_INTERVAL_TOKENS + 1
    ) * PROGRESS_INTERVAL_TOKENS

    print(
        f"Tokenizing {source_name} with {workers} threads...",
        flush=True
    )

    if next_record_index:
        print(
            f"Skipping {next_record_index:,} previously processed records...",
            flush=True
        )

        examples = examples.skip(next_record_index)

    def update_state():
        state["next_record_index"] = next_record_index
        state["train_tokens"] = train_tokens
        state["val_tokens"] = val_tokens
        state["train_pack"] = train_pack
        state["val_pack"] = val_pack
        state["train_sequences"] = train_sequences
        state["val_sequences"] = val_sequences

    def save_checkpoint():
        nonlocal saved_train_count, saved_val_count

        if partial_dir is None or fingerprint is None: return

        new_train = train_sequences[saved_train_count:]
        new_val = val_sequences[saved_val_count:]

        update_state()

        _save_partial_checkpoint(
            partial_dir,
            fingerprint,
            state,
            new_train,
            new_val
        )

        saved_train_count = len(train_sequences)
        saved_val_count = len(val_sequences)

        print(
            f"{source_name} checkpoint saved: "
            f"{train_tokens + val_tokens:,} tokens "
            f"(train {train_tokens:,}, validation {val_tokens:,}).",
            flush=True
        )

    def append_tokens(tokens, is_validation):
        nonlocal train_tokens, val_tokens

        pack = val_pack if is_validation else train_pack

        current_tokens = val_tokens if is_validation else train_tokens
        target_tokens = (
            validation_budget if is_validation else train_budget
        )

        remaining = target_tokens - current_tokens - len(pack)

        if remaining <= 0: return

        tokens = tokens[:remaining]
        pack.extend(tokens)

        while len(pack) >= PACK_TARGET:
            sequence_tokens = pack[:PACK_TARGET]
            del pack[:PACK_TARGET]

            sequence = torch.tensor(
                sequence_tokens,
                dtype=torch.long
            )

            if is_validation:
                val_sequences.append(sequence)
                val_tokens += len(sequence)
            else:
                train_sequences.append(sequence)
                train_tokens += len(sequence)

    def collect_pending_documents(executor):
        nonlocal next_record_index
        nonlocal next_progress_tokens
        nonlocal train_tokens
        nonlocal val_tokens

        if not pending_documents: return

        encoded_documents = executor.map(
            lambda document: tokenizer.encode(
                document[2],
                True,
                True
            ),
            pending_documents
        )

        for (index, is_validation, _), tokens in zip(
            pending_documents,
            encoded_documents
        ):
            next_record_index = index + 1

            if is_validation:
                if val_tokens + len(val_pack) >= validation_budget:continue
            else:
                if train_tokens + len(train_pack) >= train_budget: continue

            if is_python:
                append_tokens(tokens, is_validation)

            elif len(tokens) > block_size:
                current_tokens = (
                    val_tokens if is_validation else train_tokens
                )

                target_tokens = (
                    validation_budget if is_validation else train_budget
                )

                remaining = target_tokens - current_tokens

                if remaining > block_size:
                    tokens = tokens[:remaining]

                    sequence = torch.tensor(
                        tokens,
                        dtype=torch.long
                    )

                    if is_validation:
                        val_sequences.append(sequence)
                        val_tokens += len(sequence)
                    else:
                        train_sequences.append(sequence)
                        train_tokens += len(sequence)

        total_tokens = (
            train_tokens + val_tokens + len(train_pack) + len(val_pack)
        )

        if total_tokens >= next_progress_tokens:
            print(
                f"{source_name} tokenized {total_tokens:,}/"
                f"{token_budget:,} tokens "
                f"(train {train_tokens + len(train_pack):,}, "
                f"validation {val_tokens + len(val_pack):,}).",
                flush=True
            )

            next_progress_tokens = (
                total_tokens // PROGRESS_INTERVAL_TOKENS + 1
            ) * PROGRESS_INTERVAL_TOKENS

        if total_tokens >= state["next_checkpoint_tokens"]:
            state["next_checkpoint_tokens"] = (
                total_tokens // CHECKPOINT_INTERVAL_TOKENS + 1
            ) * CHECKPOINT_INTERVAL_TOKENS

            save_checkpoint()

        pending_documents.clear()

    exhausted = False

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, example in enumerate(examples, start=next_record_index):
            if (
                train_tokens + len(train_pack) >= train_budget
                and val_tokens + len(val_pack) >= validation_budget
            ):
                break

            if not isinstance(example, dict):
                next_record_index = index + 1
                continue

            text = example.get("text")

            if not isinstance(text, str) or not text.strip():
                next_record_index = index + 1
                continue

            is_validation = _is_validation_document(index)

            current_tokens = (
                val_tokens + len(val_pack)
                if is_validation
                else train_tokens + len(train_pack)
            )

            target_tokens = (
                validation_budget if is_validation else train_budget
            )

            if current_tokens >= target_tokens:
                next_record_index = index + 1
                continue

            pending_documents.append(
                (index, is_validation, text)
            )

            if len(pending_documents) >= workers: collect_pending_documents(executor)

        else: exhausted = True

        if pending_documents: collect_pending_documents(executor)

    if is_python:
        if len(train_pack) > block_size:
            train_sequences.append(
                torch.tensor(train_pack, dtype=torch.long)
            )
            train_tokens += len(train_pack)
            train_pack.clear()

        if len(val_pack) > block_size:
            val_sequences.append(
                torch.tensor(val_pack, dtype=torch.long)
            )
            val_tokens += len(val_pack)
            val_pack.clear()

    total_tokens = train_tokens + val_tokens

    if exhausted and (
        train_tokens < train_budget or val_tokens < validation_budget
    ):
        print(
            f"{source_name} source exhausted before reaching the "
            f"requested budget. Saving available data: "
            f"train {train_tokens:,}/{train_budget:,}, "
            f"validation {val_tokens:,}/{validation_budget:,}.",
            flush=True
        )

    update_state()
    save_checkpoint()

    print(
        f"{source_name} tokenization finished: "
        f"{total_tokens:,} tokens "
        f"(train {train_tokens:,}, validation {val_tokens:,}).",
        flush=True
    )

    return train_sequences, val_sequences

def load_or_build_cache(
    cache_paths: list[Path],
    output_path: Path,
    tokenizer_path: Path,
    tokenizer_factory,
    block_size: int,
    vocab_size: int,
    token_budget: int = TOKEN_BUDGET,
    dataset_config: str = DATASET_CONFIG,
    source_name: str = "Cosmopedia"
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    fingerprint = _fingerprint(
        tokenizer_path,
        block_size,
        vocab_size,
        token_budget,
        dataset_config
    )

    checked_paths = []

    for cache_path in [*cache_paths, output_path]:
        if cache_path not in checked_paths:
            checked_paths.append(cache_path)

    for cache_path in checked_paths:
        if not cache_path.is_file():
            continue

        print(f"Checking {source_name} token cache: {cache_path}")

        try:
            cache = torch.load(
                cache_path,
                map_location="cpu",
                weights_only=True
            )

            cached_total = sum(len(s) for s in cache["train_sequences"]) + sum(
                len(s) for s in cache["val_sequences"]
            )
            valid_fingerprints = {
                fingerprint,
            }

            if dataset_config != CODE_CONFIG:
                valid_fingerprints.add(
                    _fingerprint(
                        tokenizer_path,
                        block_size,
                        vocab_size,
                        72_000_000,
                        dataset_config,
                        b"RIGEL_SMOLLM_CACHE_V4",
                    )
                )

            if cache["fingerprint"] in valid_fingerprints:
                print(f"Valid {source_name} cache found.")

                return (
                    cache["train_sequences"],
                    cache["val_sequences"]
                )
            if (
                dataset_config == DATASET_CONFIG
                and source_name == "Cosmopedia"
                and cache_path == output_path
            ):
                print("Using existing Cosmopedia cache (legacy fingerprint).")

                return (
                    cache["train_sequences"],
                    cache["val_sequences"]
                )

            print(f"{source_name} cache fingerprint mismatch.")

        except (
            OSError,
            RuntimeError,
            KeyError,
            TypeError,
            ValueError
        ) as error:
            print(
                f"{source_name} cache could not be loaded: {error}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    partial_dir = output_path.with_name(
        output_path.name + ".partial"
    )
    manifest_path = partial_dir / "manifest.pt"

    if manifest_path.is_file():
        try:
            manifest = torch.load(
                manifest_path,
                map_location="cpu",
                weights_only=True
            )

            if manifest.get("fingerprint") != fingerprint:
                print(
                    f"Removing outdated {source_name} partial checkpoint."
                )
                shutil.rmtree(partial_dir)

        except (
            OSError,
            RuntimeError,
            KeyError,
            TypeError,
            ValueError
        ):
            raise RuntimeError(
                f"The {source_name} partial checkpoint manifest is "
                f"corrupt: {manifest_path}. Remove the partial directory "
                f"manually before rebuilding."
            )

    tokenizer = tokenizer_factory()
    tokenizer.load(str(tokenizer_path))

    examples = stream_dataset(dataset_config)

    train_sequences, val_sequences = collect_tokens(
        examples,
        tokenizer,
        block_size,
        token_budget,
        source_name,
        partial_dir=partial_dir,
        fingerprint=fingerprint
    )

    train_tokens = sum(len(sequence) for sequence in train_sequences)
    val_tokens = sum(len(sequence) for sequence in val_sequences)

    _atomic_torch_save(
        {
            "fingerprint": fingerprint,
            "train_sequences": train_sequences,
            "val_sequences": val_sequences,
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
            "token_budget": token_budget,
            "exhausted_early": (
                train_tokens + val_tokens < token_budget
            )
        },
        output_path
    )

    print(f"{source_name} token cache saved: {output_path}")

    if partial_dir.exists():
        shutil.rmtree(partial_dir)

    return train_sequences, val_sequences
