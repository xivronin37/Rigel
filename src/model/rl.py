import ast
import copy
import random
import re
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

ROOT = Path("C:\\Projects\\Rigel")
sys.path.insert(0, str(ROOT / "src" / "model"))

import rigel_cpp
from model import Rigel, generate

INIT_CKPT = ROOT / "rigel_5_sft_balanced_v2.pt"
TOK_PATH = ROOT / "rigel_5_tokenizer.bin"
OUT_CKPT = ROOT / "rigel_5_grpo_code.pt"

EOS_ID = 8193
PAD_ID = 8194

STEPS = 200
GROUP_SIZE = 8          # rollouts per prompt
ACCUM_TASKS = 4         # accumulate gradients across N active (variance > 0) tasks before stepping
REPLAY_WEIGHT = 0.10    # SFT anchor weight to prevent forgetting core Python idioms
MAX_NEW_TOKENS = 64
TEMP = 0.8
TOP_K = 30
LR = 2e-6               # slightly lower for smoother multi-task updates
KL_BETA = 0.10          # tighter KL leash
SEED = 42

BANNED_PATTERNS = (
    "import numpy", "import scipy", "import pandas", "import torch",
    "import six", "from six", "xrange(", "raw_input(", "urllib",
    "np.", "scipy.", "pd.", "plt.", "utils.",
)

CORE_ANCHORS = [
    '''def sum_two(x, y):
    """Calculate the total of two numbers."""
    return x + y''',
    '''def is_multiple_of_two(num):
    """Check whether an integer is divisible by 2."""
    return num % 2 == 0''',
    '''def invert_text(text):
    """Return text with its characters in reverse order."""
    return text[::-1]''',
    '''def largest_value(values):
    """Find the maximum element in a non-empty sequence."""
    return max(values)''',
    '''def keep_positives(items):
    """Return a list with only elements greater than zero."""
    return [item for item in items if item > 0]''',
    '''def tally_vowels(word):
    """Count how many vowels appear in the given string."""
    return sum(1 for ch in word.lower() if ch in "aeiou")''',
    '''def compute_factorial(k):
    """Return the factorial of a non-negative integer k."""
    if k <= 1:
        return 1
    return k * compute_factorial(k - 1)''',
    '''def check_palindrome(phrase):
    """Return True if phrase is identical forwards and backwards."""
    cleaned = phrase.lower()
    return cleaned == cleaned[::-1]''',
]

def build_tasks(max_tasks=400):
    ds = load_dataset("google-research-datasets/mbpp", "full", split="train+validation+test")
    tasks = []

    for row in ds:
        code = row["code"].strip()
        if any(b in code for b in BANNED_PATTERNS):
            continue
        if len(code.splitlines()) > 8:
            continue

        match = re.match(r"^(def\s+\w+\s*\([^)]*\)\s*:)\s*\n", code)
        if not match:
            continue

        header = match.group(1)
        prompt_text = row["text"].strip().replace('"""', "'")
        prompt = f'{header}\n    """{prompt_text}"""\n    '
        tests = row["test_list"]

        if tests:
            tasks.append({"prompt": prompt, "tests": tests})

    random.seed(SEED)
    random.shuffle(tasks)
    return tasks[:max_tasks]


def trim_to_function(prompt: str, completion: str) -> str:
    lines = completion.splitlines()
    kept = []
    for i, line in enumerate(lines):
        if i == 0 or line.strip() == "":
            kept.append(line)
            continue
        if not line.startswith((" ", "\t")):
            break
        kept.append(line)
    return prompt + "\n".join(kept) + "\n"

def score_completion(prompt: str, completion: str, tests: list[str], timeout: float = 1.5) -> float:
    code = trim_to_function(prompt, completion)
    try:
        ast.parse(code)
    except SyntaxError:
        return 0.0

    # Run all assertions together; 1.0 only if every single test passes
    full_script = code + "\n" + "\n".join(tests) + "\n"
    try:
        res = subprocess.run(
            [sys.executable, "-c", full_script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return 1.0 if res.returncode == 0 else 0.0
    except subprocess.TimeoutExpired:
        return 0.0

def seq_logprobs(model, prompt_ids: list[int], comp_ids: list[int], device) -> torch.Tensor:
    """Returns per-token log-probabilities for comp_ids given prompt_ids."""
    full = prompt_ids + comp_ids
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor(full[1:], dtype=torch.long, device=device)

    logits = model(x)[0]  # [seq-1, vocab]
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(1, y.unsqueeze(1)).squeeze(1)

    start = len(prompt_ids) - 1
    return token_lp[start:]

def replay_sft_loss(model, anchor_ids_list: list[list[int]], device) -> torch.Tensor:
    """Computes light SFT cross-entropy loss on 2 random replay anchors."""
    batch = random.sample(anchor_ids_list, k=min(2, len(anchor_ids_list)))
    max_len = max(len(seq) for seq in batch)
    x_rows, y_rows = [], []
    for seq in batch:
        pad_n = max_len - len(seq)
        x_rows.append(seq[:-1] + [PAD_ID] * pad_n)
        y_rows.append(seq[1:] + [-100] * pad_n)
    xb = torch.tensor(x_rows, dtype=torch.long, device=device)
    yb = torch.tensor(y_rows, dtype=torch.long, device=device)
    logits = model(xb)
    return F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), ignore_index=-100)

def main():
    device = torch.device(
        "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Using device: {device}")

    tok = rigel_cpp.Tokenizer()
    tok.load(str(TOK_PATH))

    tasks = build_tasks()
    print(f"Loaded {len(tasks)} verifiable MBPP tasks.")

    anchor_ids_list = [tok.encode(code) + [EOS_ID] for code in CORE_ANCHORS]

    model = Rigel().to(device)
    state = torch.load(INIT_CKPT, map_location=device, weights_only=True)
    model.load_state_dict(state["model"] if "model" in state else state)

    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    optimizer.zero_grad(set_to_none=True)

    pass_hits = 0
    accum_count = 0
    opt_steps = 0
    accum_loss = 0.0

    for step in range(1, STEPS + 1):
        task = tasks[(step - 1) % len(tasks)]
        prompt = task["prompt"]
        prompt_ids = tok.encode(prompt)
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        comp_ids_list = []
        rewards = []

        model.eval()
        with torch.no_grad():
            for _ in range(GROUP_SIZE):
                out = generate(
                    model,
                    prompt_tensor,
                    maxNewTokens=MAX_NEW_TOKENS,
                    temperature=TEMP,
                    eos=EOS_ID,
                    top_k=TOP_K,
                    repetition_penalty=1.0,
                )
                comp_ids = out[0, len(prompt_ids):].tolist()
                if not comp_ids:
                    comp_ids = [EOS_ID]
                decoded = tok.decode(comp_ids[:-1] if comp_ids[-1] == EOS_ID else comp_ids)
                text = decoded.decode("utf-8", errors="ignore") if isinstance(decoded, (bytes, bytearray)) else decoded

                r = score_completion(prompt, text, task["tests"])
                comp_ids_list.append(comp_ids)
                rewards.append(r)

        if any(r == 1.0 for r in rewards):
            pass_hits += 1

        r_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
        std = r_tensor.std()
        if std < 1e-6:
            if step % 10 == 0:
                print(
                    f"Step {step}/{STEPS} | mean_r={r_tensor.mean():.2f} (skipped, no variance) | "
                    f"pass_tasks={pass_hits} | opt_steps={opt_steps}"
                )
            continue

        advs = (r_tensor - r_tensor.mean()) / (std + 1e-6)
        model.train()
        task_loss = 0.0

        for comp_ids, adv in zip(comp_ids_list, advs):
            lp = seq_logprobs(model, prompt_ids, comp_ids, device)
            with torch.no_grad():
                ref_lp = seq_logprobs(ref_model, prompt_ids, comp_ids, device)

            kl = torch.exp(ref_lp - lp) - (ref_lp - lp) - 1.0
            pg_loss = -(adv * lp).mean() + KL_BETA * kl.mean()
            (pg_loss / (GROUP_SIZE * ACCUM_TASKS)).backward()
            task_loss += pg_loss.item() / GROUP_SIZE

        accum_loss += task_loss / ACCUM_TASKS
        accum_count += 1

        # Step optimizer once ACCUM_TASKS active tasks have been accumulated
        if accum_count >= ACCUM_TASKS:
            r_loss = replay_sft_loss(model, anchor_ids_list, device)
            (REPLAY_WEIGHT * r_loss).backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            opt_steps += 1
            print(
                f"Step {step}/{STEPS} | OPT #{opt_steps} | grpo_loss={accum_loss:.4f} | "
                f"replay_loss={r_loss.item():.4f} | pass_tasks={pass_hits}"
            )
            accum_count = 0
            accum_loss = 0.0

    # Flush any remaining accumulated gradients at the end
    if accum_count > 0:
        r_loss = replay_sft_loss(model, anchor_ids_list, device)
        (REPLAY_WEIGHT * r_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_steps += 1

    torch.save(model.state_dict(), OUT_CKPT)
    print(f"Saved GRPO checkpoint: {OUT_CKPT} (total opt_steps={opt_steps}, pass_tasks={pass_hits})")


if __name__ == "__main__":
    main()