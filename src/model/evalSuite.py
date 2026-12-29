import torch
from pathlib import Path

from model import Rigel, generate
import rigel_cpp

CHECKPOINT_PATH = "rigel_checkpoint.pt"
TOKENIZER_PATH = "rigel_tokenizer.bin"
OUTPUT_PATH = "evaluation_results.txt"

MAX_NEW_TOKENS = 160
SEED = 42


if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.xpu.is_available():
    device = torch.device("xpu")
else:
    device = torch.device("cpu")

print(f"Evaluation device: {device}")

model = Rigel().to(device)
model.loadModel(CHECKPOINT_PATH, device=device)
model.eval()

tokenizer = rigel_cpp.Tokenizer()
tokenizer.load(TOKENIZER_PATH)


PROMPTS = [
    "You said the eastern gate was locked,\" Margaret whispered. \"Then explain why there are fresh footprints leading through it.\" Thomas looked down at his boots and ",

    "The expedition had been travelling north for three days when the compass suddenly began pointing south. At first, nobody considered it unusual, until ",

    "The abandoned railway station stood at the edge of the forest, its platform covered in fallen leaves. Somewhere beneath the floorboards came ",

    "The horse bolted before Daniel could secure the reins. He stumbled against the fence, recovered his balance, and ",

    "\"I'm glad you came,\" Eleanor said, carefully folding the letter and placing it beneath the teacup. Her brother noticed that ",

    "Nobody in the village remembered when the old clock had stopped. It stood above the town hall, its hands fixed at eleven minutes past three, and every year ",
]


# Sampling configurations
CONFIGS = [
    {
        "name": "Top-k 15 (T=0.8)",
        "temperature": 0.8,
        "top_k": 15
    }
]


def evaluate():
    results = []

    total = len(PROMPTS) * len(CONFIGS)
    completed = 0

    for config in CONFIGS:
        results.append("=" * 80)
        results.append(config["name"])
        results.append("=" * 80)

        for prompt_index, prompt in enumerate(PROMPTS):
            completed += 1

            print(
                f"[{completed}/{total}] "
                f"{config['name']} | Prompt {prompt_index + 1}"
            )

            prompt_tokens = tokenizer.encode(
                prompt,
                addBos=True
            )

            tokens = torch.tensor(
                [prompt_tokens],
                dtype=torch.long,
                device=device
            )

            torch.manual_seed(
                SEED + prompt_index
            )

            generated = generate(
                model,
                tokens,
                maxNewTokens=MAX_NEW_TOKENS,
                temperature=config["temperature"],
                top_k=config["top_k"]
            )

            new_tokens = generated[
                0, len(prompt_tokens):
            ].tolist()

            response = tokenizer.decode(
                new_tokens
            ).decode("utf-8", errors="replace")

            results.append(f"\nPROMPT {prompt_index + 1}:")
            results.append(prompt)

            results.append("\nRIGEL:")
            results.append(response)
            results.append("\n")

    Path(OUTPUT_PATH).write_text(
        "\n".join(results),
        encoding="utf-8"
    )

    print("\nEvaluation complete.")
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    evaluate()