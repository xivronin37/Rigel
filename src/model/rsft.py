import ast
import random
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

ROOT = Path("C:\\Projects\\Rigel")
sys.path.insert(0, str(ROOT / "src" / "model"))

import rigel_cpp
from model import Rigel

INIT_CKPT = ROOT / "rigel_5_sft_expanded.pt"      
TOK_PATH = ROOT / "rigel_5_tokenizer.bin"
OUT_CKPT = ROOT / "rigel_5_sft_expanded_v2.pt"

EOS_ID = 8193
PAD_ID = 8194

MAX_MBPP_EXAMPLES = 300
MAX_INSTRUCT_EXAMPLES = 900
MAX_LINES = 12
SFT_EPOCHS = 1
BATCH_SIZE = 4
LR = 4e-6
SEED = 42

BANNED_PATTERNS = (
    "import numpy", "import scipy", "import pandas", "import torch",
    "import tensorflow", "import sklearn", "import matplotlib", "import requests",
    "import six", "from six", "xrange(", "raw_input(", "urllib", "open(",
    "np.", "scipy.", "pd.", "plt.", "utils.", "ctypes", "re.sub", "print(",
)

# Diverse core Python idioms (varied names/docstrings + multiple implementation styles)
CORE_ANCHORS = [
    # Addition
    '''def sum_two(x, y):
    """Calculate the total of two numbers."""
    return x + y''',
    '''def combine_values(num1, num2):
    """Add two integers and return the result."""
    total = num1 + num2
    return total''',
    # Even check
    '''def is_multiple_of_two(num):
    """Check whether an integer is divisible by 2."""
    return num % 2 == 0''',
    # String reversal
    '''def invert_text(text):
    """Return text with its characters in reverse order."""
    return text[::-1]''',
    '''def flip_string(word):
    """Reverse the characters of the input string."""
    return "".join(reversed(word))''',
    # Max of list
    '''def largest_value(values):
    """Find the maximum element in a non-empty sequence."""
    return max(values)''',
    # Filter positive
    '''def keep_positives(items):
    """Return a list with only elements greater than zero."""
    return [item for item in items if item > 0]''',
    # Count vowels (generator + loop styles)
    '''def tally_vowels(word):
    """Count how many vowels appear in the given string."""
    return sum(1 for ch in word.lower() if ch in "aeiou")''',
    '''def vowel_total(text):
    """Return the count of a, e, i, o, u characters in text."""
    count = 0
    for ch in text.lower():
        if ch in "aeiou":
            count += 1
    return count''',
    # Factorial (recursive + iterative styles)
    '''def compute_factorial(k):
    """Return the factorial of a non-negative integer k."""
    if k <= 1:
        return 1
    return k * compute_factorial(k - 1)''',
    '''def iter_factorial(num):
    """Calculate num! using a loop."""
    res = 1
    for i in range(2, num + 1):
        res *= i
    return res''',
    # Palindrome (slice + cleaned styles)
    '''def check_palindrome(phrase):
    """Return True if phrase is identical forwards and backwards."""
    cleaned = phrase.lower()
    return cleaned == cleaned[::-1]''',
    '''def mirrors_itself(token):
    """Return True if token reads the same from left and right."""
    return token == token[::-1]''',
]


def is_clean_function(code: str) -> bool:
    code = code.strip()
    if not code.startswith("def "):
        return False
    if any(b in code for b in BANNED_PATTERNS):
        return False
    lines = code.splitlines()
    if len(lines) < 2 or len(lines) > MAX_LINES:
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    # Keep single top-level function definitions only
    return len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)


def collect_mbpp(max_count: int) -> list[str]:
    ds = load_dataset("google-research-datasets/mbpp", "full", split="train+validation+test")
    items = []
    for row in ds:
        code = row["code"].strip()
        match = re.match(r"^(def\s+\w+\s*\([^)]*\)\s*:)\s*\n(.*)$", code, re.DOTALL)
        if not match:
            continue
        header, body = match.group(1), match.group(2)
        prompt_text = row["text"].strip().replace('"""', "'")
        full_code = f'{header}\n    """{prompt_text}"""\n{body}'
        if is_clean_function(full_code):
            items.append(full_code)
    random.shuffle(items)
    return items[:max_count]


def collect_instruct_python(max_count: int) -> list[str]:
    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    items = []
    for row in ds:
        out = (row.get("output") or "").strip()
        inst = (row.get("instruction") or "").strip().replace('"""', "'")
        # Strip markdown fences if present
        out = re.sub(r"^```python\s*|\s*```$", "", out, flags=re.IGNORECASE).strip()
        match = re.match(r"^(def\s+\w+\s*\([^)]*\)\s*:)\s*\n(.*)$", out, re.DOTALL)
        if not match:
            continue
        header, body = match.group(1), match.group(2)
        # Skip if the function already has a triple-quoted docstring
        if body.lstrip().startswith(('"""', "'''")):
            full_code = out
        else:
            full_code = f'{header}\n    """{inst}"""\n{body}'
        if is_clean_function(full_code):
            items.append(full_code)
    random.shuffle(items)
    return items[:max_count]


def build_dataset(tok) -> list[list[int]]:
    random.seed(SEED)
    mbpp_items = collect_mbpp(MAX_MBPP_EXAMPLES)
    instruct_items = collect_instruct_python(MAX_INSTRUCT_EXAMPLES)

    print(f"Collected {len(mbpp_items)} MBPP + {len(instruct_items)} instruct Python examples.")

    # ~10% anchors keeps core idioms sharp without drowning out generalization
    all_code = mbpp_items + instruct_items + (CORE_ANCHORS * 8)

    tokenized = []
    for snippet in all_code:
        ids = tok.encode(snippet) + [EOS_ID]
        if len(ids) <= 256:
            tokenized.append(ids)
    return tokenized


def make_batch(examples, device):
    max_len = max(len(e) for e in examples)
    x_rows, y_rows = [], []
    for seq in examples:
        pad_n = max_len - len(seq)
        x_rows.append(seq[:-1] + [PAD_ID] * pad_n)
        y_rows.append(seq[1:] + [-100] * pad_n)
    return (
        torch.tensor(x_rows, dtype=torch.long, device=device),
        torch.tensor(y_rows, dtype=torch.long, device=device),
    )


def main():
    device = torch.device(
        "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Using device: {device}")

    tok = rigel_cpp.Tokenizer()
    tok.load(str(TOK_PATH))

    dataset = build_dataset(tok)
    print(f"Prepared {len(dataset)} expanded SFT examples.")

    model = Rigel().to(device)
    state = torch.load(INIT_CKPT, map_location=device, weights_only=True)
    model.load_state_dict(state["model"] if "model" in state else state)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    for epoch in range(1, SFT_EPOCHS + 1):
        random.shuffle(dataset)
        running_loss = 0.0
        steps = 0
        for i in range(0, len(dataset), BATCH_SIZE):
            batch = dataset[i:i + BATCH_SIZE]
            if len(batch) < 2 and len(dataset) > 1:
                continue
            xb, yb = make_batch(batch, device)
            logits = model(xb)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                yb.view(-1),
                ignore_index=-100,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += loss.item()
            steps += 1

        avg_loss = running_loss / max(steps, 1)
        print(f"Epoch {epoch}/{SFT_EPOCHS} | loss {avg_loss:.4f}")

    torch.save(model.state_dict(), OUT_CKPT)
    print(f"Saved expanded SFT checkpoint: {OUT_CKPT}")


if __name__ == "__main__":
    main()