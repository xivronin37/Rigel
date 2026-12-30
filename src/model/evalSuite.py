import torch
from pathlib import Path

from model import Rigel, generate
import rigel_cpp

CHECKPOINT_PATH = "rigel_4.2.pt"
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
    # ============================================================
    # LITERARY GENERATION
    # ============================================================

    # 1. Dialogue and character consistency
    (
        '"You told me the eastern gate had been sealed for twenty years," '
        "Margaret said, setting the photograph on the desk. "
        '"Then perhaps you can explain why the man standing beside it '
        'is wearing your coat." Thomas studied the photograph carefully, '
        "but his expression did not change. "
    ),

    # 2. Narrative continuity and mystery
    (
        "The expedition had been travelling north for three days when "
        "the compass began pointing south. They checked it against the "
        "spare instruments, examined the map, and even retraced their "
        "steps. Every instrument gave the same result. Then the radio "
        "operator reported that "
    ),

    # 3. Atmospheric description and scene development
    (
        "By the time Eleanor reached the abandoned railway station, "
        "the last light had disappeared behind the hills. The platform "
        "was covered in leaves, and the station clock had stopped. "
        "She was certain the building had been empty for decades, "
        "until she noticed "
    ),

    # 4. Action and physical continuity
    (
        "Daniel heard the stable door slam behind him. Before he could "
        "turn, the frightened horse tore across the yard, dragging the "
        "broken reins behind it. He climbed over the fence and ran "
        "towards the road, where "
    ),

    # 5. Character psychology and subtext
    (
        '"I am glad you came," Eleanor said, carefully folding the '
        "letter and placing it beneath her teacup. Her brother had "
        "known her for thirty years, and he recognized the gesture "
        "immediately. She only hid letters when "
    ),

    # 6. Long-range narrative development
    (
        "Nobody in the village remembered when the old clock had "
        "stopped. Its hands remained fixed at eleven minutes past "
        "three, and every year on the anniversary, the villagers "
        "heard it strike once. This year, however, "
    ),

    # ============================================================
    # EDUCATIONAL / COSMOPEDIA-STYLE GENERATION
    # ============================================================

    # 7. Scientific explanation
    (
        "A common misconception about the human brain is that it "
        "simply stores memories like files on a computer. In reality, "
        "memory formation is a dynamic biological process involving "
        "several interconnected regions. One particularly important "
        "role is played by "
    ),

    # 8. Technical explanation
    (
        "In computer science, a hash table is a data structure that "
        "allows values to be retrieved using keys rather than "
        "searching through every stored element. Its efficiency "
        "comes from a process known as hashing, in which "
    ),

    # 9. Historical exposition
    (
        "The development of the printing press transformed European "
        "society in ways that extended far beyond the production of "
        "books. Before its widespread adoption, written works were "
        "expensive and laborious to reproduce. The introduction of "
        "movable type made it possible to "
    ),

    # 10. Educational prose and causal reasoning
    (
        "Renewable energy sources are often described as alternatives "
        "to fossil fuels, but their integration into an electrical "
        "grid presents several engineering challenges. Solar and "
        "wind power are variable sources, meaning that electricity "
        "production depends partly on "
    ),

    # 11. Structured explanatory writing
    (
        "Learning a new programming language involves more than "
        "memorizing its syntax. A programmer must also understand "
        "how the language organizes data, handles errors, and "
        "executes instructions. One effective way to develop this "
        "understanding is to "
    ),

    # 12. Analytical essay continuation
    (
        "Technological progress is frequently measured by the "
        "efficiency of new inventions, but efficiency alone does "
        "not determine whether a technology benefits society. "
        "To understand its broader consequences, it is necessary "
        "to consider "
    ),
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