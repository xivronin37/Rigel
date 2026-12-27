import re
from pathlib import Path

path = Path("data/books/LittleWomen.txt")
raw = path.read_text(encoding="utf-8")

# 1. Start directly at the actual novel ("CHAPTER I.")
novel_start = raw.find("CHAPTER I.")
if novel_start != -1:
    raw = raw[novel_start:]

# 2. Cut off everything from the Gutenberg footer onward
end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"
if end_marker in raw:
    raw = raw.split(end_marker, 1)[0]

# 3. Clean up any stray bracketed notes or excess blank lines
raw = re.sub(r"\[[^\]]*\]", "", raw)
raw = re.sub(r"\n{3,}", "\n\n", raw).strip()

path.write_text(raw, encoding="utf-8")
print(f"Final novel size: {len(raw):,} characters")
print("Starts with:", repr(raw[:80]))
print("Ends with:", repr(raw[-80:]))
