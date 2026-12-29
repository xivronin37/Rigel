
import torch
from model import Rigel, generate
import rigel_cpp

from pathlib import Path
import random


if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.xpu.is_available():
    device = torch.device("xpu")
else:
    device = torch.device("cpu")

# book_paths = sorted(Path("data/books").glob("*.txt"))

# random.seed(42)
# random.shuffle(book_paths)

# val_paths = book_paths[:6]
# train_paths = book_paths[6:]

# train_documents = [
#     path.read_text(encoding="utf-8")
#     for path in train_paths
# ]

model = Rigel().to(device)
Rigel.loadModel(model, "rigel_checkpoint.pt")

tokenizer = rigel_cpp.Tokenizer()
tokenizer.load("rigel_tokenizer.bin")

while True:
    prompt = input("You: ")

    if prompt.lower() in ("exit", "quit"):
        break

    tokens = torch.tensor(
        [tokenizer.encode(prompt, addBos=True)],
        dtype=torch.long,
        device=device
    )


    result = generate(
        model,
        tokens,
        maxNewTokens=256,
        temperature=0.8,
        top_k=50
    )

    response = tokenizer.decode(
        result[0].tolist()[len(tokens[0]):]
    ).decode("utf-8", errors="replace")

    print("Rigel:", response)


# random.seed(42)
# document = random.choice(train_documents)

# start = random.randint(0, len(document) - 1000)

# prompt = document[start:start + 200]
# actual = document[start + 200:start + 500]


# prompt_tokens = tokenizer.encode(prompt, addBos=True)

# tokens = torch.tensor(
#     [prompt_tokens],
#     dtype=torch.long,
#     device=device
# )

# model = model.to(device)

# result = generate(
#     model,
#     tokens,
#     maxNewTokens=100,
#     argmax=True
# )

# generated_tokens = result[0, len(prompt_tokens):].tolist()
# generated = tokenizer.decode(generated_tokens).decode(
#     "utf-8", errors="replace"
# )

# print("\nPROMPT:")
# print(prompt)

# print("\nACTUAL CONTINUATION:")
# print(actual)

# print("\nRIGEL'S CONTINUATION:")
# print(generated)
