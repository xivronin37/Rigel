
import torch
from model import Rigel, generate
import rigel_cpp

model = Rigel()
Rigel.loadModel(model, "rigel_checkpoint.pt")

tokenizer = rigel_cpp.Tokenizer()
tokenizer.load("rigel_tokenizer.bin")

while True:
    prompt = input("You: ")

    if prompt.lower() in ("exit", "quit"):
        break

    tokens = torch.tensor(
        [tokenizer.encode(prompt, addBos=True)],
        dtype=torch.long
    )

    result = generate(
        model,
        tokens,
        maxNewTokens=100,
        temperature=1.0
    )

    response = tokenizer.decode(
        result[0].tolist()[len(tokens[0]):]
    ).decode("utf-8", errors="replace")

    print("Rigel:", response)
