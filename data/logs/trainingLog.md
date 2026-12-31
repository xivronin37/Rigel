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

---

## Detailed Generation Archives
Full standardized prompt evaluations (`src/model/evalSuite.py`) for every checkpoint are archived by generation:

* **[Generation 1 Archive](../logs/gen1.md)** — Rigel 1.0 to 1.3 (125K params, byte-level experiments)
* **[Generation 2 Archive](../logs/gen2.md)** — Rigel 2.0 to 2.4 (5.3M params, C++ BPE tokenizer, 1 to 48 books)
* **[Generation 3 Archive](../logs/gen3.md)** — Rigel 3.0 to 3.3 (31.7M params, 1,000 books)
* **[Generation 4 Archive](../logs/gen4.md)** — Rigel 4.0-4.2 (63.6M params, 1,000 books + Cosmopedia 72M tokens)
* **[Generation 5 Archive](../logs/gen5.md)** — Rigel 5.0+ (119.61M params, 655.36M tokens (Gutenberg Literary + Cosmopedia + Python-edu))

---

## Latest Benchmark: Rigel 5
* **Configuration:** 119.61M parameters | 8,195 C++ BPE vocab | 1,000 books + Cosmopedia + Python-edu
* **Metrics:** `Train Loss: —` | `Val loss -> Literary: 3.5327; Cosmopedia: 2.3331; Python-edu: 2.0679; Combined: 2.4537` | `Perplexity -> Literary: 34.22; Cosmopedia: 10.31; Python-edu: 7.91; Combined: 11.63` | `Perplexity reduction: —`


>[NOTE]: The following is the evaluation suite testing Rigel 5.

**PROMPT 1**:
"You said the laboratory had been empty since the evacuation," Miriam said, placing a dust-covered photograph on the table. "Then why are there three cups of fresh coffee in the room?" Dr. Hale looked at the photograph, then quietly closed the door. 

**RIGEL**:
Gradually the photograph was removed, revealing the same color as the drummer-covered photograph. It was all very close to it!

"Did you see any paper that might have been stored in the photograph?"

Again they both stood up and looked out. In fact, each person had an unusually large black band that was covered. They seemed alone,
but their eyes met Miriam with a certain wonder, though it seemed that
her face was white and his eyes were fixed upon the papers. She smiled at him as
he spoke.

"Well, why don't you tell me that this is a cupboard?"

"You are going to take the photograph into the room?"

"Yes, sir."

"It's a shame to have it! But it's all right. Come in!"

**PROMPT 2**:
The research vessel had received no transmissions for eleven days when its instruments suddenly detected a signal from beneath the ocean floor. The signal repeated at precisely seventeen-second intervals, and its structure appeared remarkably similar to the vessel's own communications. When the crew transmitted a response, 

**RIGEL**:
their presence would not be more complicated than the other, thus allowing them to make sense of each other's materials and forms.

This newfound appreciation for these discoveries sparked the realm of macroscopic observations, opening up exciting possibilities for investigating and analyzing complex phenomena. Among them were numerous scientific disciplines aimed at elucidating the mechanics of spatial processing. One such area involved the study of spatial patterns in mobile phonemes, where they used spectroscopy and computational models to analyze crystal structures over longer distances. Their findings highlighted key findings from both theories of physical physics, including metamorph

**PROMPT 3**:
Rain had been falling over the city since before sunrise. Inside the railway terminal, the departure boards flickered between destinations, although no trains had arrived for hours. A young woman stood alone beside platform six, holding a ticket dated forty years earlier. When the station clock began moving backwards, 

**RIGEL**:
she decided to fill it with her hat and take it to a train to London.

As a result, she couldn't help but feel a slight inclination toward the initial cost of being taken by one of the elites during the flight. After months of intense effort, the company decided to move forward quickly and become an officer of the bankruptcy project. During the summer months, she learned about the potential dangers associated with getting to know what happened to her friends during their first night trip to London, and then she decided to get to London.

On March 21, 2017, at six o'clock, she became aware that she had to go through the night after her husband's death, leaving behind only one dear friend (

**PROMPT 4**:
"You have spent twenty years preparing for this," Adrian said. "I assumed you would be pleased." Clara examined the sealed envelope in front of her. Everything they had planned depended on what was written inside, yet she seemed reluctant to open it. At last, she asked him a question he had never considered: 

**RIGEL**:
How did he realize it? He had the capability to read in and write again.

As they were saying, Adrian, listening intently to the words, replied with a smile:

"The captain is quite right for that matter," said he, turning his head.
"You are right. I will go back to your room."

"I have got your job and I will wait until to-morrow."

"I am sorry, then."

Adrian's answer was brief. "I have a business man--you may have been
interested in that business. It is a good business, and the whole affairs
have been unhappy. If you can do so, you will be all right. But you
need not think of that. Don't be too late; it will take time longer
than I should need."

She hesitated a moment, then 

**PROMPT 5**:
A planet's atmosphere does considerably more than provide the gases necessary for certain forms of life. It also influences surface temperature, regulates the transfer of energy, and protects the surface from some forms of radiation. These effects depend on the atmosphere's composition and structure. For example, 

**RIGEL**:
atmospheric CO2 contains approximately 27%–70%, making it particularly suitable for the concentration of CO2 within the atmosphere.

B. Cosmic Magnetic Phase (ODE): Another factor contributing to the overall cosmic magnetic field involved Eclipse Fourier Transformation and Cosmic Magnetic-Stimulation (CMSE) model. It involves the conversion of photon energy into electromagnetic radiation—a process known as the "electricity" transformation—to produce cosmic magnetic and phase distributions. It serves as a vital reference point for understanding how these changes occur within and between the 

**PROMPT 6**:
A sequence is defined by the recurrence relation a(n+1) = 3a(n) + 2, with an initial value of a(0) = 1. The first few terms can be calculated by repeatedly applying the recurrence relation. However, a more useful approach is to derive an explicit formula for the nth term. The recurrence can be rewritten by 

**RIGEL**:
multiplying each term by the recurrence:

$$\psi(b) = (1/2)^{n-1}\left( -b+n\right)$$

where $(a, b)$ is the probability of obtaining a positive number for $c(b)$ and $n(b)$ is the number of terms in the recurrence.

The second term in our Recurrence relation is $\psi(b)$, which is similar to the former case of the recurrence relationship (RPG).

Let's break down the following equation:

$$p(b) = \begin{cases} 0 & 2 \\ 2 & \sqrt{2 & 5 \pi} & 1 \\ 1 & 1 & 1 + 2 & 0 

**PROMPT 7**:
Consider a directed graph in which each vertex represents a computer in a network and each edge represents a possible communication path. Determining whether one computer can reach another is a fundamental graph problem. Two common approaches are breadth-first search and depth-first search. Although both can traverse every reachable vertex, 

**RIGEL**:
depth-first search (CNS) involves computing the maximum distance between two consecutive parts of a graph. Each line corresponds to the specific path to the graph, whereas depth values represent the total number of connections in the graph. In other words, depth-first search is called a continuous sequence, which can be used to analyze complex systems through static equations.

Breadth-first search is based on several properties, such as linear algebra and quadratic, as well as the power function parameter. These properties determine the overall system performance of the network. For example, in linear algebra, the quadratic relationship between two points on the graph is given by:

$$
\begin{align*}
a_{ij} &\top_i \\
b_{

**PROMPT 8**:
Modern distributed systems are designed to operate across multiple machines, allowing applications to handle workloads that would overwhelm a single computer. However, distributing computation introduces additional challenges involving communication, synchronization, and failure recovery. One particularly important consequence is 

**RIGEL**:
memory management, where a small amount of memory can be exchanged and memory remain unaffected by external hardware resources.

One of the primary benefits of distributed systems lies in their ability to utilize physical storage devices. An energy storage device can store vast amounts of data quicker than traditional storage and transmit it to an active machine. This feature ensures that the machine is connected to any other remote hosts, such as virtual environments.

To address this issue, organizations often use a combination of distributing computers among multiple departments or storages. Traditional storage solutions rely on storage technology and processors. However, they may come with significant security risks, including firewalls, firewalls, and even cyber

**PROMPT 9**:
``` python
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
   return min(left, width), max(left)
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
norms = np.array(list(zip(intervals, intervals)))
    norms = np.array(list(zip(intervals, norms)))

    # Merge intervals together
    intervals = [[-0.1 * norms[i] for i in range(0, len(intervals) + 1)]
                      for intervals in intervals]
    union = [[-0.2 * combiner(l[0])] for _ in range(len(intervals) + 1)]

    for ii in range(len(intervals)):
        union_interval = intervals[i]
        union = union[union_interval]
        union.pop(0)

        # Merge a new interval
        for start, end in union:
            intervals_to_merge = intervals[start]

            if intervals_to_merge:
                union_inter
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
# TODO: Implement the key in __init__
        super().put(key, value)

    def delete(self, key):
        return super().delete(key, True)

    def close(self):
        # Continue to close to prevent clobbering on old machine
        return super().close()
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
""" Add a new task to the queue. """
        if task._queue.is_alive():
            self.tasks.update(task._get_tasks())
        else:
            self.tasks[task._task].append(task)

        self.queue = []
        self.queue.append(task)
```
