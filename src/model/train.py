
import torch
import torch.nn.functional as F
from pathlib import Path
import random

from model import Rigel
import rigel_cpp


TOKENIZER_PATH = "rigel_tokenizer.bin"
CHECKPOINT_PATH = "rigel_checkpoint.pt"

BATCH_SIZE = 8
BLOCK_SIZE = 256
VOCAB_SIZE = 4099

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.xpu.is_available():
    device = torch.device("xpu")
else:
    device = torch.device("cpu")

print(f"Training device: {device}")

book_paths = sorted(Path("data/books").glob("*.txt"))

if len(book_paths) < 3:
    raise RuntimeError("At least 3 book files are required.")

rng = random.Random(42)
rng.shuffle(book_paths)

val_paths = book_paths[:1]
train_paths = book_paths[1:]

print("\nTraining books:")
for path in train_paths:
    print(f"  {path.name}")

print("\nValidation books:")
for path in val_paths:
    print(f"  {path.name}")

train_documents = [
    path.read_text(encoding="utf-8")
    for path in train_paths
]

val_documents = [
    path.read_text(encoding="utf-8")
    for path in val_paths
]


tokenizer = rigel_cpp.Tokenizer()

print("\nTraining BPE...")
tokenizer.train(train_documents, 4096)
tokenizer.save("rigel_tokenizer.bin")

def encode_documents(documents):
    sequences = [
        torch.tensor(
            tokenizer.encode(document, True, True),
            dtype=torch.long
        )
        for document in documents
    ]

    for sequence in sequences:
        if len(sequence) <= BLOCK_SIZE:
            raise RuntimeError(
                "A document is too short for the configured context length."
            )

    return sequences

train_sequences = encode_documents(train_documents)
val_sequences = encode_documents(val_documents)

print("\nDataset statistics:")
print(f"Training documents: {len(train_sequences)}")
print(f"Validation documents: {len(val_sequences)}")

train_token_count = sum(len(s) for s in train_sequences)
val_token_count = sum(len(s) for s in val_sequences)

print(f"Training tokens: {train_token_count:,}")
print(f"Validation tokens: {val_token_count:,}")
print(f"Total tokens: {train_token_count + val_token_count:,}")

train_weights = torch.tensor(
    [len(s) - BLOCK_SIZE for s in train_sequences],
    dtype=torch.float
)

val_weights = torch.tensor(
    [len(s) - BLOCK_SIZE for s in val_sequences],
    dtype=torch.float
)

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

        x_batch.append(
            source[start:start + BLOCK_SIZE]
        )

        y_batch.append(
            source[start + 1:start + BLOCK_SIZE + 1]
        )

    x = torch.stack(x_batch).to(device)
    y = torch.stack(y_batch).to(device)

    return x, y

@torch.no_grad()
def calculateLoss(model):
    model.eval()
    results = {}

    for split in ["train", "val"]:
        losses = torch.zeros(50)

        for k in range(50):
            x, y = getBatch(split)

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                y.reshape(-1)
            )

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()
    return results

model = Rigel().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    weight_decay=0.01
)

MAX_STEPS = 5000
EVAL_INTERVAL = 250
PATIENCE = 4
LEARNING_RATE = 3e-4

best_val_loss = float("inf")
bad_evals = 0

print(
    f"Model parameters: "
    f"{sum(p.numel() for p in model.parameters()):,}"
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)


for step in range(MAX_STEPS + 1):
    if step % EVAL_INTERVAL == 0:
        losses = calculateLoss(model)
        train_loss = losses["train"]
        val_loss = losses["val"]

        print(
            f"Step {step}: "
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

    x, y = getBatch("train")

    logits = model(x)

    loss = F.cross_entropy(
        logits.reshape(-1, VOCAB_SIZE),
        y.reshape(-1)
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()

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
