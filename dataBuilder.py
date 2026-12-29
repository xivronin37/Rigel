
from pathlib import Path
import hashlib
import json
import random
import re
import struct
import time
import zlib

import truststore
truststore.inject_into_ssl()

import gutenbergpy.textget
from gutenbergpy.gutenbergcache import GutenbergCache


# Configuration
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BOOK_DIR = DATA_DIR / "books"

CORPUS_PATH = DATA_DIR / "rigel_corpus.bin"
MANIFEST_PATH = BOOK_DIR / "manifest.json"

TARGET_NEW_BOOKS = 750
MIN_CHARS = 300000
DOWNLOAD_DELAY = 1.0
SAVE_INTERVAL = 25
RANDOM_SEED = 42

# Binary format
MAGIC = b"RIGELCB1"
VERSION = 1
HEADER = struct.Struct(">8sII")
RECORD_HEADER = struct.Struct(">IQ")

SUBJECTS = [
    "Fiction",
    "Adventure stories",
    "Science fiction",
    "Detective and mystery stories",
    "Historical fiction",
    "Short stories",
]

def removeFront(text: str) -> str:
    lines = text.splitlines()
    chapter_pattern = re.compile(
        r"^\s*CHAPTER\s+(?:I|1)\b",
        re.IGNORECASE
    )

    occurrences = [
        i for i, line in enumerate(lines)
        if chapter_pattern.match(line)
    ]

    if len(occurrences) >= 2:
        text = "\n".join(lines[occurrences[1]:])

    text = re.sub(
        r"(?im)^\s*\[Illustration(?:[^\]]*)\]\s*$",
        "",
        text
    )

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def cleanText(raw_bytes: bytes) -> str:
    """Remove Gutenberg boilerplate and normalize text."""

    text = gutenbergpy.textget.strip_headers(raw_bytes)
    text = text.decode("utf-8", errors="replace")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "").replace("\f", "\n")
    text = re.sub(r"\n[ \t]+\n", "\n\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return removeFront(text).strip()

def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def createBook(book_id: int, text: str, filename: str) -> dict:
    """Create an in-memory corpus record."""

    digest = sha256(text)

    return {
        "metadata": {
            "id": book_id,
            "filename": filename,
            "characters": len(text),
            "sha256": digest,
            "url": (
                f"https://www.gutenberg.org/ebooks/{book_id}"
                if book_id else None
            ),
        },
        "text": text,
    }

def saveCorpus(books: list[dict]):
    """Write the entire corpus atomically."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    temp_path = CORPUS_PATH.with_suffix(".tmp")

    with temp_path.open("wb") as file:
        file.write(
            HEADER.pack(MAGIC, VERSION, len(books))
        )

        for book in books:
            metadata = json.dumps(
                book["metadata"],
                ensure_ascii=False
            ).encode("utf-8")

            text_bytes = book["text"].encode("utf-8")
            compressed = zlib.compress(text_bytes, level=6)

            file.write(
                RECORD_HEADER.pack(
                    len(metadata),
                    len(compressed)
                )
            )

            file.write(metadata)
            file.write(compressed)

        file.flush()
        import os
        os.fsync(file.fileno())

    temp_path.replace(CORPUS_PATH)


def loadCorpus() -> list[dict]:
    """Read and validate the binary corpus."""

    books = []

    with CORPUS_PATH.open("rb") as file:
        header = file.read(HEADER.size)

        if len(header) != HEADER.size:
            raise ValueError("Invalid corpus header.")

        magic, version, book_count = HEADER.unpack(header)

        if magic != MAGIC:
            raise ValueError("Invalid corpus magic header.")

        if version != VERSION:
            raise ValueError(
                f"Unsupported corpus version: {version}"
            )

        for index in range(book_count):
            record_header = file.read(RECORD_HEADER.size)

            if len(record_header) != RECORD_HEADER.size:
                raise ValueError(
                    f"Truncated record header at book {index}."
                )

            metadata_size, compressed_size = (
                RECORD_HEADER.unpack(record_header)
            )

            metadata_bytes = file.read(metadata_size)
            compressed = file.read(compressed_size)

            if (
                len(metadata_bytes) != metadata_size
                or len(compressed) != compressed_size
            ):
                raise ValueError(
                    f"Truncated book data at record {index}."
                )

            metadata = json.loads(metadata_bytes)

            text_bytes = zlib.decompress(compressed)
            text = text_bytes.decode("utf-8")

            if sha256(text) != metadata["sha256"]:
                raise ValueError(
                    f"Hash mismatch: {metadata['filename']}"
                )

            if len(text) != metadata["characters"]:
                raise ValueError(
                    f"Character count mismatch: "
                    f"{metadata['filename']}"
                )

            books.append({
                "metadata": metadata,
                "text": text,
            })

        if file.read(1):
            raise ValueError("Unexpected trailing corpus data.")

    return books

def migrateExistingBooks() -> list[dict]:
    """Import the existing TXT collection into the binary format."""

    if not BOOK_DIR.exists():
        return []

    manifest = {"books": []}

    if MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

    manifest_by_filename = {
        entry["filename"]: entry
        for entry in manifest.get("books", [])
    }

    books = []

    paths = sorted(BOOK_DIR.glob("*.txt"))

    print(f"Migrating {len(paths)} existing text files...")

    for path in paths:
        try:
            text = path.read_text(encoding="utf-8").strip()

            if not text:
                continue

            entry = manifest_by_filename.get(path.name, {})

            match = re.fullmatch(r"pg_(\d+)", path.stem)

            book_id = entry.get(
                "id",
                int(match.group(1)) if match else 0
            )

            books.append(
                createBook(book_id, text, path.name)
            )

            print(f"  Imported: {path.name}")

        except Exception as error:
            print(f"  Failed to import {path.name}: {error}")

    return books

def initializeCorpus() -> list[dict]:
    """Load the binary corpus or migrate the old TXT collection."""

    if CORPUS_PATH.exists():
        print("Loading existing binary corpus...")

        books = loadCorpus()

        print(f"Loaded {len(books)} books.")
        return books

    print("No binary corpus found.")

    books = migrateExistingBooks()

    if books:
        saveCorpus(books)
        print(f"Migrated {len(books)} books into the binary corpus.")

    return books

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    BOOK_DIR.mkdir(parents=True, exist_ok=True)

    books = initializeCorpus()

    existing_ids = {
        book["metadata"]["id"]
        for book in books
        if book["metadata"]["id"]
    }

    existing_hashes = {
        book["metadata"]["sha256"]
        for book in books
    }

    print("\nInitializing Project Gutenberg catalog...")

    if not GutenbergCache.exists():
        GutenbergCache.create(source="csv")

    cache = GutenbergCache.get_cache()

    print("Searching for English books...")

    book_ids = cache.query(
        subjects=SUBJECTS,
        languages=["en"],
        types=["Text"],
    )

    book_ids = sorted(set(book_ids))

    print(f"Found {len(book_ids):,} candidate books.")

    candidates = [
        book_id for book_id in book_ids
        if book_id not in existing_ids
    ]

    random.Random(RANDOM_SEED).shuffle(candidates)

    downloaded = 0
    skipped = 0
    failed = 0
    pending_saves = 0

    print(
        f"\nAttempting to download "
        f"{TARGET_NEW_BOOKS} new books.\n"
    )

    for book_id in candidates:
        if downloaded >= TARGET_NEW_BOOKS:
            break

        try:
            print(f"Downloading Gutenberg book {book_id}...")

            raw = gutenbergpy.textget.get_text_by_id(book_id)
            text = cleanText(raw)

            if len(text) < MIN_CHARS:
                print("  Skipped: text too short.")
                skipped += 1
                continue

            digest = sha256(text)

            if digest in existing_hashes:
                print("  Skipped: duplicate content.")
                skipped += 1
                continue

            book = createBook(
                book_id,
                text,
                f"pg_{book_id}.txt"
            )

            books.append(book)

            existing_ids.add(book_id)
            existing_hashes.add(digest)

            downloaded += 1
            pending_saves += 1

            if pending_saves >= SAVE_INTERVAL:
                saveCorpus(books)
                pending_saves = 0
                print("  Corpus checkpoint saved.")

            print(
                f"  Added: Gutenberg {book_id} "
                f"({len(text):,} characters)"
            )

        except Exception as error:
            failed += 1
            print(f"  Failed: {error}")

        finally:
            time.sleep(DOWNLOAD_DELAY)

    if pending_saves > 0:
        saveCorpus(books)
        print("Final corpus checkpoint saved.")

    print("\nCorpus expansion complete.")
    print(f"Downloaded: {downloaded}")
    print(f"Skipped: {skipped}")
    print(f"Failed: {failed}")
    print(f"Total books: {len(books)}")
    print(f"Corpus size: {CORPUS_PATH.stat().st_size / (1024**2):.2f} MB")
    print(f"Output: {CORPUS_PATH}")

if __name__ == "__main__":
    main()
