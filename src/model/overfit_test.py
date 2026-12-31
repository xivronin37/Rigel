from pathlib import Path
import random

import torch
import torch.nn.functional as F
import rigel_cpp

from model import PADDED_VOCAB_SIZE, Rigel

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.xpu.is_available():
    device = torch.device("xpu")
else:
    device = torch.device("cpu")

BATCH_SIZE = 8
BLOCK_SIZE = 256
tokenizer = rigel_cpp.Tokenizer()
tokenizer.load("rigel_5_tokenizer.bin")

book_paths = sorted(Path("data/books").glob("*.txt"))
if len(book_paths) < 7:
    raise RuntimeError("At least 7 book files are required.")

random.Random(42).shuffle(book_paths)
with book_paths[6].open(encoding="utf-8") as book:
    sample_text = book.read(4096)

tokens = torch.tensor(
    tokenizer.encode(sample_text, True, True),
    dtype=torch.long
)
if len(tokens) <= BLOCK_SIZE:
    raise RuntimeError("The selected text sample is too short.")

starts = torch.randint(0, len(tokens) - BLOCK_SIZE, (BATCH_SIZE,))
x = torch.stack([
    tokens[start:start + BLOCK_SIZE]
    for start in starts.tolist()
]).to(device)
y = torch.stack([
    tokens[start + 1:start + BLOCK_SIZE + 1]
    for start in starts.tolist()
]).to(device)

# Initialize a fresh model
model = Rigel().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    weight_decay=0.0
)

print("Initial loss:")

with torch.no_grad():
    logits = model(x)
    loss = F.cross_entropy(
        logits.reshape(-1, PADDED_VOCAB_SIZE),
        y.reshape(-1)
    )
    print(loss.item())

# Repeatedly train on exactly the same batch
for step in range(2001):
    logits = model(x)

    loss = F.cross_entropy(
        logits.reshape(-1, PADDED_VOCAB_SIZE),
        y.reshape(-1)
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0
    )

    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step}: loss = {loss.item():.4f}")