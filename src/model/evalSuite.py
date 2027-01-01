import torch
from pathlib import Path

from model import Rigel, generate
import rigel_cpp

CHECKPOINT_PATH = "rigel_5.1.pt"
TOKENIZER_PATH = "rigel_5_tokenizer.bin"
OUTPUT_PATH = "evaluation_results.txt"

path = Path(CHECKPOINT_PATH)

print("Exists:", path.exists())
print("Size:", path.stat().st_size / (1024**2), "MB")
print("Modified:", path.stat().st_mtime)

import zipfile

print("Valid ZIP:", zipfile.is_zipfile(CHECKPOINT_PATH))

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

print("Checkpoint loaded successfully")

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

    # 1. Dialogue, characterization, and subtext
    (
        '"You said the laboratory had been empty since the evacuation," '
        'Miriam said, placing a dust-covered photograph on the table. '
        '"Then why are there three cups of fresh coffee in the room?" '
        'Dr. Hale looked at the photograph, then quietly closed the door. '
    ),

    # 2. Narrative continuity, mystery, and causal development
    (
        "The research vessel had received no transmissions for eleven "
        "days when its instruments suddenly detected a signal from "
        "beneath the ocean floor. The signal repeated at precisely "
        "seventeen-second intervals, and its structure appeared "
        "remarkably similar to the vessel's own communications. "
        "When the crew transmitted a response, "
    ),

    # 3. Atmospheric description and scene development
    (
        "Rain had been falling over the city since before sunrise. "
        "Inside the railway terminal, the departure boards flickered "
        "between destinations, although no trains had arrived for "
        "hours. A young woman stood alone beside platform six, "
        "holding a ticket dated forty years earlier. "
        "When the station clock began moving backwards, "
    ),

    # 4. Character psychology and long-range narrative tension
    (
        '"You have spent twenty years preparing for this," Adrian said. '
        '"I assumed you would be pleased." Clara examined the sealed '
        'envelope in front of her. Everything they had planned depended '
        'on what was written inside, yet she seemed reluctant to open it. '
        'At last, she asked him a question he had never considered: '
    ),

    # ============================================================
    # EDUCATIONAL / GENERAL KNOWLEDGE GENERATION
    # ============================================================

    # 5. Scientific explanation and causal reasoning
    (
        "A planet's atmosphere does considerably more than provide "
        "the gases necessary for certain forms of life. It also "
        "influences surface temperature, regulates the transfer of "
        "energy, and protects the surface from some forms of radiation. "
        "These effects depend on the atmosphere's composition and "
        "structure. For example, "
    ),

    # 6. Mathematics and logical development
    (
        "A sequence is defined by the recurrence relation "
        "a(n+1) = 3a(n) + 2, with an initial value of a(0) = 1. "
        "The first few terms can be calculated by repeatedly applying "
        "the recurrence relation. However, a more useful approach "
        "is to derive an explicit formula for the nth term. "
        "The recurrence can be rewritten by "
    ),

    # 7. Computer science and algorithmic explanation
    (
        "Consider a directed graph in which each vertex represents "
        "a computer in a network and each edge represents a possible "
        "communication path. Determining whether one computer can "
        "reach another is a fundamental graph problem. Two common "
        "approaches are breadth-first search and depth-first search. "
        "Although both can traverse every reachable vertex, "
    ),

    # 8. Analytical exposition and technical trade-offs
    (
        "Modern distributed systems are designed to operate across "
        "multiple machines, allowing applications to handle workloads "
        "that would overwhelm a single computer. However, distributing "
        "computation introduces additional challenges involving "
        "communication, synchronization, and failure recovery. "
        "One particularly important consequence is "
    ),

    # ============================================================
    # PROGRAMMING / CODE GENERATION
    # ============================================================

    # 9. Algorithms and dynamic programming
    (
        "def longest_increasing_subsequence(nums):\n"
        "    if not nums:\n"
        "        return 0\n"
        "\n"
        "    tails = []\n"
        "    for num in nums:\n"
        "        left, right = 0, len(tails)\n"
        "        while left < right:\n"
        "            mid = (left + right) // 2\n"
        "            if tails[mid] < num:\n"
        "                left = mid + 1\n"
        "            else:\n"
        "                right = mid\n"
    ),

    # 10. Data processing and algorithm implementation
    (
        "def merge_intervals(intervals):\n"
        "    intervals.sort(key=lambda interval: interval[0])\n"
        "    merged = []\n"
        "\n"
        "    for start, end in intervals:\n"
        "        if not merged or merged[-1][1] < start:\n"
        "            merged.append([start, end])\n"
        "        else:\n"
        "            merged[-1][1] = max(merged[-1][1], end)\n"
        "\n"
        "    return merged\n"
        "\n"
        "def normalize_intervals(intervals):\n"
        "    "
    ),

    # 11. Object-oriented programming and data structures
    (
        "from collections import OrderedDict\n"
        "\n"
        "class LRUCache:\n"
        "    def __init__(self, capacity):\n"
        "        self.capacity = capacity\n"
        "        self.cache = OrderedDict()\n"
        "\n"
        "    def get(self, key):\n"
        "        if key not in self.cache:\n"
        "            return -1\n"
        "\n"
        "        self.cache.move_to_end(key)\n"
        "        return self.cache[key]\n"
        "\n"
        "    def put(self, key, value):\n"
        "        "
    ),

    # 12. Multi-component software design
    (
        "from dataclasses import dataclass\n"
        "from typing import Optional\n"
        "import heapq\n"
        "\n"
        "@dataclass\n"
        "class Task:\n"
        "    task_id: int\n"
        "    priority: int\n"
        "    description: str\n"
        "\n"
        "class TaskScheduler:\n"
        "    def __init__(self):\n"
        "        self.tasks = {}\n"
        "        self.queue = []\n"
        "\n"
        "    def add_task(self, task: Task) -> None:\n"
        "        "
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