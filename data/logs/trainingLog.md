> [NOTE]: Performance noted based off of training sessions, check archives for more accurate data.

# Rigel Training Log & Progression

This log tracks the end-to-end development of **Rigel**, from a 125K-parameter byte-level baseline trained on the first page of *1984* to a 63.6M-parameter literary transformer trained from scratch on integrated Intel Arc graphics (`PyTorch XPU`) and later on Nvidia T4 (`cloud computing`)

## Master Progression Table

| Version | Params | Corpus | Train Loss | Val Loss | Key Architectural & Training Milestone | Perplexity (val loss) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Rigel 1** | 125K | Page 1 of *1984* | — | — | Raw byte-level baseline (`\x85\xb3` UTF-8 output) | — |
| **Rigel 1.3** | 125K | Page 1 of *1984* | — | — | Early subword & punctuation emergence | — |
| **Rigel 2** | 5.3M | 1 book (*Pride & Prejudice*) | — | — | Scaled to 5.3M params + BPE tokenizer (`4,099` vocab); dialogue formatting learned | — |
| **Rigel 2.1** | 5.3M | 8 books (~870K tok) | `4.7899` | `5.5688` | Expanded multi-book corpus | **262.12** |
| **Rigel 2.2** | 5.3M | 48 books | `4.3000` | `5.0500` | Improved sentence cadence; prone to repetition loops | **156.02** |
| **Rigel 2.3** | 5.3M | 48 books | `4.2209` | `4.9055` | Refined training schedule; first named character consistency | **135.03** |
| **Rigel 2.4** | 5.3M | 48 books | `4.1366` | `4.8805` | Added cosine scheduling & Top-k sampling (`T=0.8`) | **131.7** |
| **Rigel 3** | 31.7M | 72 books | — | — | Scaled to 31.7M params | — |
| **Rigel 3.1** | 31.7M | 250 books (19.7M tok) | `3.8321` | `4.0733` | Cut train/val overfitting gap from `0.74` down to `0.24` | **58.75** |
| **Rigel 3.2** | 31.7M | 1,000 books (127M tok) | `3.8167` | `3.8961` | Added gradient accumulation (`3e-4` peak LR); `0.08` train/val gap | **49.21** |
| **Rigel 3.3** | 31.7M | 1,000 books (127M tok) | `3.5497` | `3.6927` | Fine-tuning `6e-4` peak LR (best @ step 5,250); `-0.20` val loss  | **40.15** |
| **Rigel 4** | 63.6M | 1,000 books (127M tok) |`3.1883` | `3.3952` | Scaled to 63.6M params and trained from scratch on Nvidia T4; reworked model architecture with RoPE, SwiGLU, RMSNorm, SDPA, and tied embeddings | **29.82** |
| **Rigel 4.1** | 63.6M | 1,000 books (127M tok) + 72M tokens (Cosmopedia) | — |`Literary: 3.3893; Cosmopedia: 2.3356; Combined: 3.0205`  | Integrated Cosmopedia (72M tokens) at a 65/35 split | **Literary: 29.64; Cosmopedia: 10.34; Combined: 20.50** |
| **Rigel 4.2** | 63.6M | 1,000 books (127M tok) + 72M tokens (Cosmopedia) | — | `Literary: 3.3672; Cosmopedia: 2.2417; Combined: 2.9733` | Continued 65/35 pretraining for 6,000 steps (`7.5e-5` peak LR cosine decay) | **Literary: 29.00; Cosmopedia: 9.41; Combined: 19.56** |
| **Rigel 5** | 119.61M | 655.36M tokens (Gutenberg Literary + Cosmopedia + Python-edu; 8,195 BPE vocab) | — | `Literary: 3.5327; Cosmopedia: 2.3331; Python-edu: 2.0679; Combined: 2.4537` | Scaled to 119.61M parameters; 3-domain DDP pretraining on 2× T4 for 10,000 steps (5e-4 peak LR cosine decay, 65,536 tok/step) | **Literary: 34.22; Cosmopedia: 10.31; Python-edu: 7.91; Combined: 11.63** |
| **Rigel 5.1** | 119.61M | Round 2 | — | `Literary: 3.4373; Cosmopedia 2.2332; Python-edu 1.9834; Combined: 2.3616` | Continued training | **Literary: 31.10; Cosmopedia: 9.33; Python-edu: 7.27; Combined: 10.61** |
| **Rigel 5.2** | 119.61M | Round 3 | — | `Literary: 3.3952; Cosmopedia: 2.1760; Python-edu: 1.9699; Combined: 2.3271` | Continued training | **Literary: 29.82; Cosmopedia: 8.81; Python-edu: 7.17; Combined: 10.25** |
| **RigelC 1** | 119.61M | Expanded Python SFT (~1.2K: MBPP + `python_code_instructions_18k_alpaca` + Core Anchors) | `~0.49–0.64` (SFT) | `Literary: 3.4217; Cosmopedia: 2.2118; Python-edu: 2.0615; Combined: 2.3861` | Code-specialized branch off Rigel 5.2: balanced SFT (2 epochs, `8e-6` → `3–4e-6` LR) + **70/30 model soup** (`rigelC_1.pt`). Smoke: **7/8 pass@8** (20/64 passes, **98.4% AST**); Held-out MBPP: **6/30 pass@4 (20.0%)**, **93.3% AST** (112/120). *(+0.0588 combined vs. 5.2 on calibrated 416-seq eval)* | **Literary: 30.62; Cosmopedia: 9.13; Python-edu: 7.86; Combined: 10.87** |

---

## Detailed Generation Archives
Full standardized prompt evaluations (`src/model/evalSuite.py`) for every checkpoint are archived by generation:

* **[Generation 1 Archive](../logs/gen1.md)** — Rigel 1.0 to 1.3 (125K params, byte-level experiments)
* **[Generation 2 Archive](../logs/gen2.md)** — Rigel 2.0 to 2.4 (5.3M params, C++ BPE tokenizer, 1 to 48 books)
* **[Generation 3 Archive](../logs/gen3.md)** — Rigel 3.0 to 3.3 (31.7M params, 1,000 books)
* **[Generation 4 Archive](../logs/gen4.md)** — Rigel 4.0-4.2 (63.6M params, 1,000 books + Cosmopedia 72M tokens)
* **[Generation 5 Archive](../logs/gen5.md)** — Rigel 5.0+ (119.61M params, 655.36M tokens (Gutenberg Literary + Cosmopedia + Python-edu))

---

## Latest Benchmark: Rigel 5.2
* **Configuration:** 119.61M parameters | 8,195 C++ BPE vocab | 1,000 books + Cosmopedia + Python-edu
* **Metrics:** `Train Loss: —` | `Val loss -> Literary: 3.3952; Cosmopedia: 2.1760; Python-edu: 1.9699; Combined: 2.3271` | `Perplexity -> *Literary: 29.82; Cosmopedia: 8.81; Python-edu: 7.17; Combined: 10.25` | `Perplexity reduction: 3.39%`


>[NOTE]: The following is the evaluation suite testing Rigel 5.2.

**PROMPT 1**:
"You said the laboratory had been empty since the evacuation," Miriam said, placing a dust-covered photograph on the table. "Then why are there three cups of fresh coffee in the room?" Dr. Hale looked at the photograph, then quietly closed the door. 

**RIGEL**:
"Sure thing," said Miriam. She was still intent on her research, and she realized that this was simply a matter of inheritance to her own community. She wanted to learn more about science and technology in Singapore and to explore these possibilities. But she wasn't sure if this could have any effect on people's bodies.

Her colleague Katy Miranda. They were talking about the possibility of a scientist living in a factory in Sweden where they could study and use chemical treatments to treat diseases. One day, while they were discussing different types of cancer, they decided to investigate whether certain chemicals could have changed over time.

As they walked towards the workplace, Dr. Hale noticed that 

**PROMPT 2**:
The research vessel had received no transmissions for eleven days when its instruments suddenly detected a signal from beneath the ocean floor. The signal repeated at precisely seventeen-second intervals, and its structure appeared remarkably similar to the vessel's own communications. When the crew transmitted a response, 

**RIGEL**:
their eyes widened as it slipped away into a chair and began to read.

It wasn’t long before they began exploring more intricate processes until finally, a group of engineers discovered the mysterious signals. An elderly man named Mr. Liner had recently moved to Santa Claus in 1871. He was known for being incredibly skilled and experts in various fields like astronomy, physics, meteorology, and biology.

The next day, when Mr. Liner’s and Mr. Van Houten arrived on a new planet called Earth, his friend Sarah decided to conduct the experiment, explaining everything from the observation bell to a simple transmission. She showed him the sign



**PROMPT 3**:
Rain had been falling over the city since before sunrise. Inside the railway terminal, the departure boards flickered between destinations, although no trains had arrived for hours. A young woman stood alone beside platform six, holding a ticket dated forty years earlier. When the station clock began moving backwards, 

**RIGEL**:
she noticed a small button inside her door. It read:

"Melodious vanilla! Whispering, my lady wants to marry!"

This unexpected event brought a sudden resolution into their lives. As they walked down the street, they couldn't help but feel disappointed. Suddenly, two strangers appeared in front of them, clad in a costume set out to attend their very first night at work.

They were not particularly interested in this particular exhibit since their last meal. Excited, they continued discussing it further. During those evenings, Sarah revealed an intriguing question about human interaction in the past.

"Why do people call them 'hide' here and now some



**PROMPT 4**:
"You have spent twenty years preparing for this," Adrian said. "I assumed you would be pleased." Clara examined the sealed envelope in front of her. Everything they had planned depended on what was written inside, yet she seemed reluctant to open it. At last, she asked him a question he had never considered: 

**RIGEL**:
How could I possibly get back to the next big event? And why did the entire system still have its place, as long as I lived, before I could reach my destination home?

A couple of days later, when suddenly, the door closed behind him, leaving me to admit that it was safe to enter into any suggestion that would make me feel uneasy. Of course, things weren't perfect; sometimes, we must find ways to cope before we even realize how much progress we can achieve together.

This time, however, life took an unexpected turn. While the journey was unexpected, I learned that there were several miles of busy road construction activities for us that made traveling without any extra training. With these new experiences, however, people began to understand and appreciate the value of their 

**PROMPT 5**:
A planet's atmosphere does considerably more than provide the gases necessary for certain forms of life. It also influences surface temperature, regulates the transfer of energy, and protects the surface from some forms of radiation. These effects depend on the atmosphere's composition and structure. For example, 

**RIGEL**:
red oxides are highly concentrated particles with fewer minerals than red minerals, making them more susceptible to cold temperatures.

Another important concept in atmospherics is the "stellar cylinder," which describes a continuous curvature of solids (or planes) of rock, along with internal orbital elements like water, air, and soil. Solids, on the other hand, are closely associated with gravitational waves or other astronomical phenomena that propagate through space.

Surface temperatures vary greatly; however, many scientists argue they differ significantly in their geographic location and overall distribution, leading to unique physical properties unseen 

**PROMPT 6**:
A sequence is defined by the recurrence relation a(n+1) = 3a(n) + 2, with an initial value of a(0) = 1. The first few terms can be calculated by repeatedly applying the recurrence relation. However, a more useful approach is to derive an explicit formula for the nth term. The recurrence can be rewritten by 

**RIGEL**:
multiplying each term by the recurrence:
```
$$\psi(a, a) = (1/2)^n$$

Where $a$ is a constant vector and $b$ is the recurrence. This formula is given by:

$$
\psi(a|a) = (2a - b) \times (b - c)^{-1}$$

The recurrence relation is then computed using the following formula:

$$
\psi(a|a) = \frac{1}{1 + e^{-b^2}}, \quad u^{-1} = 1
$$

where $e^{(b^2))$ is the initial value. The recurrence relation can be expressed as:

$$
\psi(A
```
**PROMPT 7**:
Consider a directed graph in which each vertex represents a computer in a network and each edge represents a possible communication path. Determining whether one computer can reach another is a fundamental graph problem. Two common approaches are breadth-first search and depth-first search. Although both can traverse every reachable vertex, 

**RIGEL**:
depth-first search relies on several algorithms that account for both its complexity and inherent connection to the computational system. One popular method is called 'depth theory: Breadth-First Search for Computation.'

Let's explore depth theory using our beloved graph:

```markdown
Dimension: 0 - 10
Max: 100 * 50
Max: 100
```

In depth-first search, we are generating a single node based on its edge, starting from the initial node, connecting two edges, and moving from left to right. We also calculate the depth of the two nodes since they share exactly the same edge.

![Graph of a directed graph with vertices](https://i.imgur.com/7YWnZKQW

**PROMPT 8**:
Modern distributed systems are designed to operate across multiple machines, allowing applications to handle workloads that would overwhelm a single computer. However, distributing computation introduces additional challenges involving communication, synchronization, and failure recovery. One particularly important consequence is 

**RIGEL**:
memory hierarchy, which plays a crucial role in distributing computational tasks across different nodes. These hierarchical structures allow multiple nodes within a single computation to share the same data and make it easier to process.

Let's take a closer look at how this works. Imagine you want to build an entire household using Google. To do this, you would need to create a series of concurrent links for each node, like connecting a computer to a central hub. By doing so, your computer can quickly access information about their resources and share them with others.

To ensure smooth operation, the built system uses a series or loop that retains the same set of concurrent links. This process is called a "memory hierarchy," which allows users to store multiple node

**PROMPT 9**:
```python
def longest_increasing_subsequence(nums):
    if not nums:
        return 0

    tails = []
    for num in nums:
        left, right = 0, len(tails)
        while left < right:
            mid = (left + right) // 2
            if tails[mid] < num:
                left = mid + 1
            else:
                right = mid
```

**RIGEL**:
```python
        if mid > max(self.min(), max(self.min(), mid)):
            return 0 - mid - 1

    return 0
```

**PROMPT 10**:
```python
def merge_intervals(intervals):
    intervals.sort(key=lambda interval: interval[0])
    merged = []

    for start, end in intervals:
        if not merged or merged[-1][1] < start:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)

    return merged

def normalize_intervals(intervals):

``` 

**RIGEL**:
```python
normalized = list(itertools.chain.from_iterable(intervals))

    # Remove all non-blank intervals
    unique_intervals = [[] for i in range(0, len(intervals), 2)] + [[-i + 1:]]
    if unique:
        def _replace_empty_intervals(interval):
            if interval[0] > interval[0]:
                # Here the interval is blanded
                return interval[0]
            return interval

    return _replace(intervals, null, null=False)
```


**PROMPT 11**:
```python
from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.cache = OrderedDict()

    def get(self, key):
        if key not in self.cache:
            return -1

        self.cache.move_to_end(key)
        return self.cache[key]

    def put(self, key, value):
        
```

**RIGEL**:
```python
# TODO: Implement the filter for remove the old key
        return value, self.caches[key].delete()
    if hasattr(self, 'cache') and self.cache is not None:
        return self._cache.get(key)

    def get(self, key):
        if not self.cache:
            # TODO: Implement the filter for
            # "delete the old key"
            if self.cache[key] is None:
                self.cache.pop(key)
                return True

    self.setup(capacity=capacity, cache=cache, delay=1)
    return True
```

**PROMPT 12**:
```python
from dataclasses import dataclass
from typing import Optional
import heapq

@dataclass
class Task:
    task_id: int
    priority: int
    description: str

class TaskScheduler:
    def __init__(self):
        self.tasks = {}
        self.queue = []

    def add_task(self, task: Task) -> None:
        
```

**RIGEL**:
```python
if not self.queue:
            return

        for task_id in self.tasks.values():
            task.set_running_task(wait=False)

        task.tasks_added = True
        task.add_task(self.tasks[task_id])

    def setup_tasks(self):
        # Add tasks to Tasks
        for task in sorted(tasks, key=lambda x: x.task_id):
            tasks.append(task)
        # Ensure that any tasks which have no task defined in their
        # tasks list are already defined in them
        if not tasks:
            self.tasks['run_tasks'] = []
    tasks = list(itertools.chain(*tasks))

    # Add task scheduler if necessary
    # This is the first step in the same task list so the scheduler
    self.tasks.update()

    return tasks
```

