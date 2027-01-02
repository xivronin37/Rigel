import ast
import subprocess
import sys

CODE_SMOKE_TESTS = [
    # 1. Trivial arithmetic
    {
        "name": "add",
        "prompt": "def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n    ",
        "tests": [
            "assert add(2, 3) == 5",
            "assert add(-1, 1) == 0",
            "assert add(0, 0) == 0",
        ],
    },
    # 2. Simple boolean check
    {
        "name": "is_even",
        "prompt": "def is_even(n):\n    \"\"\"Return True if n is even, otherwise False.\"\"\"\n    ",
        "tests": [
            "assert is_even(4) is True",
            "assert is_even(7) is False",
            "assert is_even(0) is True",
        ],
    },
    # 3. String slicing / reversal
    {
        "name": "reverse_string",
        "prompt": "def reverse_string(s):\n    \"\"\"Return the reversed version of string s.\"\"\"\n    ",
        "tests": [
            "assert reverse_string('abc') == 'cba'",
            "assert reverse_string('') == ''",
            "assert reverse_string('rigel') == 'legir'",
        ],
    },
    # 4. Basic list aggregation
    {
        "name": "max_of_list",
        "prompt": "def max_of_list(nums):\n    \"\"\"Return the largest number in a non-empty list.\"\"\"\n    ",
        "tests": [
            "assert max_of_list([1, 5, 3]) == 5",
            "assert max_of_list([-10, -2, -7]) == -2",
            "assert max_of_list([42]) == 42",
        ],
    },
    # 5. List filtering
    {
        "name": "filter_positive",
        "prompt": "def filter_positive(nums):\n    \"\"\"Return a new list containing only numbers greater than 0.\"\"\"\n    ",
        "tests": [
            "assert filter_positive([-2, 0, 3, -1, 5]) == [3, 5]",
            "assert filter_positive([-5, -1]) == []",
            "assert filter_positive([1, 2]) == [1, 2]",
        ],
    },
    # 6. Counting loop / dict or comprehension
    {
        "name": "count_vowels",
        "prompt": "def count_vowels(s):\n    \"\"\"Return the number of vowels (a, e, i, o, u) in string s.\"\"\"\n    ",
        "tests": [
            "assert count_vowels('hello') == 2",
            "assert count_vowels('AEIOU') == 5",
            "assert count_vowels('xyz') == 0",
        ],
    },
    # 7. Recursion or iterative loop
    {
        "name": "factorial",
        "prompt": "def factorial(n):\n    \"\"\"Return n! for non-negative integer n.\"\"\"\n    ",
        "tests": [
            "assert factorial(0) == 1",
            "assert factorial(1) == 1",
            "assert factorial(5) == 120",
        ],
    },
    # 8. Two-pointer / palindrome check
    {
        "name": "is_palindrome",
        "prompt": "def is_palindrome(s):\n    \"\"\"Return True if string s reads the same forwards and backwards.\"\"\"\n    ",
        "tests": [
            "assert is_palindrome('racecar') is True",
            "assert is_palindrome('hello') is False",
            "assert is_palindrome('') is True",
        ],
    },
]


def trim_to_function(prompt: str, completion: str) -> str:
    """Keep only the body of the first function (stops at next top-level def/class/text)."""
    lines = completion.splitlines()
    kept = []
    for i, line in enumerate(lines):
        if i == 0:
            kept.append(line)
            continue
        if line.strip() == "":
            kept.append(line)
            continue
        if not line.startswith((" ", "\t")):
            break
        kept.append(line)
    return prompt + "\n".join(kept) + "\n"


def check_candidate(code: str, tests: list[str], timeout: float = 2.0) -> tuple[bool, bool, str]:
    """Returns (ast_valid, passed_all_tests, status_msg)."""
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, False, f"SyntaxError: {e.msg}"

    full_script = code + "\n" + "\n".join(tests) + "\n"
    try:
        res = subprocess.run(
            [sys.executable, "-c", full_script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if res.returncode == 0:
            return True, True, "PASS"
        err = (res.stderr or "").strip().splitlines()
        return True, False, err[-1] if err else "FAIL"
    except subprocess.TimeoutExpired:
        return True, False, "TIMEOUT"


def run_smoke_test(generate_fn, n_samples: int = 8):
    """
    generate_fn(prompt: str) -> str
    Should sample one raw completion at T=0.8, max_new_tokens=96, stop on EOS=8193.
    """
    total_passed_prompts = 0

    for item in CODE_SMOKE_TESTS:
        ast_ok = 0
        passed = 0
        best_sample = None

        for _ in range(n_samples):
            comp = generate_fn(item["prompt"])
            code = trim_to_function(item["prompt"], comp)
            is_valid, is_pass, msg = check_candidate(code, item["tests"])

            if is_valid:
                ast_ok += 1
            if is_pass:
                passed += 1
                best_sample = (code, msg)
            elif best_sample is None:
                best_sample = (code, msg)

        if passed > 0:
            total_passed_prompts += 1

        print("=" * 70)
        print(f"{item['name']:18s} | ast_ok: {ast_ok}/{n_samples} | pass: {passed}/{n_samples}")
        print(f"Sample ({best_sample[1]}):\n{best_sample[0].rstrip()}")

    print("=" * 70)
    print(f"TOTAL pass@{n_samples}: {total_passed_prompts}/{len(CODE_SMOKE_TESTS)}")

import sys
from pathlib import Path
import torch

# Add local model directory (where rigel_cpp and model.py live)
ROOT = Path("C:\\Projects\\Rigel")
sys.path.insert(0, str(ROOT / "src" / "model"))

import rigel_cpp
from model import Rigel, generate 

device = torch.device("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

tok = rigel_cpp.Tokenizer()
tok.load(str(ROOT / "rigel_5_tokenizer.bin"))

ckpt_path = ROOT / "rigel_5_soup_70_30.pt"
model = Rigel().to(device)
state = torch.load(ckpt_path, map_location=device, weights_only=True)
model.load_state_dict(state["model"] if "model" in state else state)
model.eval()

def generate_fn(prompt: str) -> str:
    ids = tok.encode(prompt)
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = generate(
            model,
            tokens,
            maxNewTokens=64,
            temperature=0.5,
            eos=8193,
            top_k=20,
            repetition_penalty=1.0,
        )
    new_ids = out[0, len(ids):].tolist()
    if new_ids and new_ids[-1] == 8193:
        new_ids = new_ids[:-1]
    decoded = tok.decode(new_ids)
    return decoded.decode("utf-8", errors="ignore") if isinstance(decoded, (bytes, bytearray)) else decoded

run_smoke_test(generate_fn, n_samples=8)