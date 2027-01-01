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
| **Rigel 5.1** | 119.61M | 655.36M tokens (Gutenberg Literary + Cosmopedia + Python-edu; 8,195 BPE vocab) | — | `Literary: 3.4373; Cosmopedia 2.2332; Python-edu 1.9834; Combined: 2.3616` | Continued training | **Literary: 31.10; Cosmopedia: 9.33; Python-edu: 7.27; Combined: 10.61** |

---

## Detailed Generation Archives
Full standardized prompt evaluations (`src/model/evalSuite.py`) for every checkpoint are archived by generation:

* **[Generation 1 Archive](../logs/gen1.md)** — Rigel 1.0 to 1.3 (125K params, byte-level experiments)
* **[Generation 2 Archive](../logs/gen2.md)** — Rigel 2.0 to 2.4 (5.3M params, C++ BPE tokenizer, 1 to 48 books)
* **[Generation 3 Archive](../logs/gen3.md)** — Rigel 3.0 to 3.3 (31.7M params, 1,000 books)
* **[Generation 4 Archive](../logs/gen4.md)** — Rigel 4.0-4.2 (63.6M params, 1,000 books + Cosmopedia 72M tokens)
* **[Generation 5 Archive](../logs/gen5.md)** — Rigel 5.0+ (119.61M params, 655.36M tokens (Gutenberg Literary + Cosmopedia + Python-edu))

---

## Latest Benchmark: Rigel 5.1
* **Configuration:** 119.61M parameters | 8,195 C++ BPE vocab | 1,000 books + Cosmopedia + Python-edu
* **Metrics:** `Train Loss: —` | `Val loss -> Literary: 3.4373; Cosmopedia 2.2332; Python-edu 1.9834; Combined: 2.3616` | `Perplexity -> *Literary: 31.10; Cosmopedia: 9.33; Python-edu: 7.27; Combined: 10.61` | `Perplexity reduction: 8.77%`


>[NOTE]: The following is the evaluation suite testing Rigel 5.1.

**PROMPT 1:**
"You said the laboratory had been empty since the evacuation," Miriam said, placing a dust-covered photograph on the table. "Then why are there three cups of fresh coffee in the room?" Dr. Hale looked at the photograph, then quietly closed the door.

**RIGEL:**
Gradually the photograph was touched, revealing something extraordinary. "It's not exactly a tiny coffee, nor can I tell you what it is." Then, without further ado, she asked, "How did that happen?"

Dr. Hale nodded assent.

"Something wrong," she said thoughtfully. "But if not, then I'm not. I couldn't possibly see the photograph, but the photograph was just the same."

"That's a fact, Miriam," I answered. "It seems just as though some one had been looking for an unknown specimen of criminal activity in itself. If I only had my eyes, or my throat and ears, I'd been talking to one of these people. But now I can't help wonder

**PROMPT 2:**
The research vessel had received no transmissions for eleven days when its instruments suddenly detected a signal from beneath the ocean floor. The signal repeated at precisely seventeen-second intervals, and its structure appeared remarkably similar to the vessel's own communications. When the crew transmitted a response,  

**RIGEL:**
they would transmit signals back to the ship and transmit them to the ship, providing crucial information about the vessel's progress, length, and timing. This discovery led to breakthroughs in fields ranging from mechanical engineering to biologics, paving the way for further developments in materials science.

Fast forward several centuries later, during the late nineteenth and early twentieth centuries, significant advances in semiconductor technology, including optical fiber optics (OFC), electrohydrodynamics (EPD), and even computational modeling. One of the earliest experiments by Smith-Power Glass and others in the United States was in 1865, when Hollywood Warr

**PROMPT 3:**
Rain had been falling over the city since before sunrise. Inside the railway terminal, the departure boards flickered between destinations, although no trains had arrived for hours. A young woman stood alone beside platform six, holding a ticket dated forty years earlier. When the station clock began moving backwards,  

**RIGEL:**
she noticed a small button on the front door, signifying the arrival of the police officer at the front door. During their interview, they discovered the opportunity to examine a closely held card with her own hand.

Background and facial features: Did you know that the police had been unable to reach the front door when they saw the suspect approaching at a safe distance from another person? That would have helped them find the guillotine for their own protection if it could reach their destination. Among other things, the death would likely have caused a sudden startling and disappointment. The sudden shift towards the suspected police had lasted, leading to a sudden revelation of both the detective's officer's identi

**Prompt 4:**
"You have spent twenty years preparing for this," Adrian said. "I assumed you would be pleased." Clara examined the sealed envelope in front of her. Everything they had planned depended on what was written inside, yet she seemed reluctant to open it. At last, she asked him a question he had never considered:  

**RIGEL:**
How did he remain on the bright day of the storm? And how did he know where it was now?

She nodded to admit. "Did you notice anything so important as that when you were sitting on a table with something?"

"That I didn't!" answered Adrian.

Adrian nodded. Then she hesitated: "You mean, do you remember how much you saved my life?"

"Well, you say," she answered, laughing softly. "I believe you did." Again she admitted this: “It would seem unnatural to be the first time I was here. If you were to tell me all about this matter already, then you might be able to understand it. I know that you have got a little more serious than I ever knew about. It is

> **PROMPT 5:**
A planet's atmosphere does considerably more than provide the gases necessary for certain forms of life. It also influences surface temperature, regulates the transfer of energy, and protects the surface from some forms of radiation. These effects depend on the atmosphere's composition and structure. For example,  

**RIGEL:**
in a planet with water ($1 - \epsilon$), the humidity of the planet is relatively equivalent to being around 275°C (~1095°F). Vital energy arises due to various interactions between the atmosphere and the surrounding environment, leading to phenomena such as wind and solar irradiance. However, when a material is concentrated or expanded to absorb heat through mechanical forces, it may become more difficult to generate sufficiently high temperatures. Therefore, accurate measurement of both the atmosphere and the surface temperature becomes critical to optimize performance and reduce waste.

Another important aspect of planetary atmospher

**PROMPT 6:**
A sequence is defined by the recurrence relation `a(n+1) = 3a(n) + 2`, with an initial value of `a(0) = 1`. The first few terms can be calculated by repeatedly applying the recurrence relation. However, a more useful approach is to derive an explicit formula for the nth term. The recurrence can be rewritten by  

**RIGEL:**
multiplying each term by the recurrence:

$$\psi(a, a) = (1/2)^{n-1}\left( -b+a\theta\right)^2$$

where $a$ is the term's constant value, which represents the constant of $a$, and $b$ is the inverse of the recurrence of $a$.

#### Properties of Literary Critics

To solve the partial differential equation numerically, we need to define a method called the Literal Equation or Random Forest. These functions take as input a sequence of numbers $a$ and $b$ that corresponds to a particular value of the recurrence relationship ($a$).

First, we need to import the necessary libraries

**PROMPT 7:**
Consider a directed graph in which each vertex represents a computer in a network and each edge represents a possible communication path. Determining whether one computer can reach another is a fundamental graph problem. Two common approaches are breadth-first search and depth-first search. Although both can traverse every reachable vertex,

**RIGEL:**
depth-first search relies on several algorithms that compute maximum distances and minimum distance coverages.

To solve an image problem, we must first define the problem statement and then substitute a function that computes the maximum distance between two points. If no value is provided, the corresponding solution will be the minimum distance covered with the maximum distance. This allows us to solve the equation using the following equation:

```python
import numpy as np

class VertexPartition:
    def __init__(self, height, width):
        self.height = height
        self.height = height
        self.breadth_first = breadth_first
        return self

```

Here, we create a `VertexPartition` object and fit it to an existing graph and apply a `breadth_first` and `breadth

**PROMPT 8:**
Modern distributed systems are designed to operate across multiple machines, allowing applications to handle workloads that would overwhelm a single computer. However, distributing computation introduces additional challenges involving communication, synchronization, and failure recovery. One particularly important consequence is  

**RIGEL:**
resource allocation and management, which can be broadly categorized into two categories: allocator and managerial.

Allocating Computation with Static vs. Clustering (SVT): A Single-Dimensional Classifier

Before diving deeper into the specifics of SVT techniques, let's briefly touch upon allocating computation with cluster members. In essence, clusters are groups of nodes connected by a node called `_nodes`. These groups are responsible for performing updates on each node in the cluster. The `_nodes` attribute represents the set of nodes in this cluster, which represent the names of the nodes in the cluster, and nodes represent any subset of the cluster associated with the


**PROMPT 9:**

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

**RIGEL:**

```python
        if top > max(self.min(), mid):
            end = min(mid, self.max())
            if end >= max(self.min(), mid):
                raise IndexError("Invalid subsequence length")
        if not num > 0:
            return num

```

**PROMPT 10:**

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

**RIGEL:**

```python
norms = {
        'd':  1.0*(intervals[0]+1),
        'd':  1.0 / (intervals[-1] + 1)
    }
    transformed_intervals =  {
        [intervals[-1]:],   # [intervals]
        [intervals[-2]:],   # [intervals]
        [intervals[-2]:],  # [intervals]
        [intervals[-5:], intervals[-5]]]
    }

    return transformed_intervals

```

**PROMPT 11:**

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

**RIGEL:**

```python
# TODO: Implement the retrieval method
        def get(self, key):
            return value[0] or key
        return -1

    if not hasattr(self, 'capacity') and not self.capacity:
      return self.capacity

    @property
    def getter(self):
      return getter

    @property
    def get(self, *args):
      # TODO: Use decorator with args as argparse
      # TODO: Add additional argument for funcs to be passed to decorators
      # TODO: Implement args as argparse to use funcs to be passed to decorators
      # TODO: Implement args as argparse to use funcs to be passed to decorators
      # TODO: Make this functional
      # TODO: implement function

```

**PROMPT 12:**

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

**RIGEL:**

```python
""" Add a new task to the queue.

        Args:
            task: The name of the task to add to the queue.
        """
        self.tasks.update({task.task_name: task})

    def add_items(self, queue, items, labels):
      for name, task_names in list(set(queue + labels)):
        name = "%s_%d" % (name, len(task_names) - 1)
        task_id = self.tasks[name].get_value(items[0])
        if label not in self._labels:
          task_id.append(name)

      for name, task_label in list(self._labels.values()):
        self._labels[name] = task_label

    if self.task_type:
      self.task_types.add(task_type=TaskType.MANAGE)
    self.task_types[TaskType.P

```