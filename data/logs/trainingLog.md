> [NOTE]: Performance noted based off of training sessions, check archives for more accurate data.

# Rigel Training Log & Progression

This log tracks the end-to-end development of **Rigel**, from a 125K-parameter byte-level baseline trained on the first page of *1984* to a 31.7M-parameter literary transformer trained from scratch on integrated Intel Arc graphics (`PyTorch XPU`).

## Master Progression Table

| Version | Params | Corpus | Train Loss | Val Loss | Key Architectural & Training Milestone | Perplexity (val loss) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Rigel 1.0** | 125K | Page 1 of *1984* | — | — | Raw byte-level baseline (`\x85\xb3` UTF-8 output) | — |
| **Rigel 1.3** | 125K | Page 1 of *1984* | — | — | Early subword & punctuation emergence | — |
| **Rigel 2.0** | 5.3M | 1 book (*Pride & Prejudice*) | — | — | Scaled to 5.3M params + BPE tokenizer (`4,099` vocab); dialogue formatting learned | — |
| **Rigel 2.1** | 5.3M | 8 books (~870K tok) | `4.7899` | `5.5688` | Expanded multi-book corpus | **262.12** |
| **Rigel 2.2** | 5.3M | 48 books | `4.3000` | `5.0500` | Improved sentence cadence; prone to repetition loops | **156.02** |
| **Rigel 2.3** | 5.3M | 48 books | `4.2209` | `4.9055` | Refined training schedule; first named character consistency | **135.03** |
| **Rigel 2.4** | 5.3M | 48 books | `4.1366` | `4.8805` | Added cosine scheduling & Top-k sampling (`T=0.8`) | **131.7** |
| **Rigel 3.0** | 31.7M | 72 books | — | — | Scaled to 31.7M params | — |
| **Rigel 3.1** | 31.7M | 250 books (19.7M tok) | `3.8321` | `4.0733` | Cut train/val overfitting gap from `0.74` down to `0.24` | **58.75** |
| **Rigel 3.2** | 31.7M | 1,000 books (127M tok) | `3.8167` | `3.8961` | Added gradient accumulation (`3e-4` peak LR); `0.08` train/val gap | **49.21** |
| **Rigel 3.3** | 31.7M | 1,000 books (127M tok) | `3.5497` | `3.6927` | Fine-tuning `6e-4` peak LR (best @ step 5,250); `-0.20` val loss  | **40.15** |
| **Rigel 4** | 63.6M | 1,000 books (127M tok) |`3.1883` | `3.3952` | Upgraded to Nvidia T4 and `-0.3` val loss | **29.82** |

---

## Detailed Generation Archives
Full standardized prompt evaluations (`src/model/evalSuite.py`) for every checkpoint are archived by generation:

* **[Generation 1 Archive](../logs/gen1.md)** — Rigel 1.0 to 1.3 (125K params, byte-level experiments)
* **[Generation 2 Archive](../logs/gen2.md)** — Rigel 2.0 to 2.4 (5.3M params, 1 to 48 books)
* **[Generation 3 Archive](../logs/gen3.md)** — Rigel 3.0 to 3.3+ (31.7M params, 1,000 books)
* **[Generation 4 Archive](../logs/gen4.md)** — Rigel 4.0+ (63.6M params, C++ BPE tokenizer, 1,000 books)

---

## Latest Benchmark: Rigel 3.3 (Best Checkpoint @ Step 5,250)
* **Configuration:** 31.7M parameters | 4,099 C++ BPE vocab | 1,000 books (127M tokens) | Cosine warm restart (`6e-4` peak LR)
* **Metrics:** `Train Loss: 3.5497` | `Val Loss: 3.6927` | `Perplexity: 40.14` | `Previous best val loss: 3.8961` | `Perplexity reduction: 18.4%`


>[NOTE]: The following is the evaluation suite testing Rigel 3.3.

**PROMPT 1**:
You said the eastern gate was locked," Margaret whispered. "Then explain why there are fresh footprints leading through it." Thomas looked down at his boots and 

**RIGEL**:

stood in the air. "What was it that you should have gone to Scotland Yard? It was
not the catapult of Scotland Yard to be seen, and it was only a chance." She took her hands
from the little mantel-shelf that stood before her. "Who are you?"

"I didn't know," I said blandly. "I didn't see anybody else, except that I was
aware of this place. I went to Scotland Yard and got my message from Scotland Yard."

"But it's the best thing," I said, faltering. "I knew it. Did you know that?"

She turned quickly to the door and stood looking very still looking abroad. "Yes," she
said, "I didn't know where 



**PROMPT 2**:
The expedition had been travelling north for three days when the compass suddenly began pointing south. At first, nobody considered it unusual, until 

**RIGEL**:
it
was bound to build the whole world of its size, and had won its owner size, for all
it was the worst of all sorts.

Even in its bath, the wind was rising like a sea-wind wind that had fallen to pieces.
Fortunately afterwards the fight was west, Frederick and Frederick and Cassack
were in the middle of Cassack, Cassack and Frederick, were on the spot as rapidly
as the wind was swirling downward and downward to Cassack.

While the boat had been spurred, the boys came to the south seaward, the
boys had the advance of two seven



**PROMPT 3**:
The abandoned railway station stood at the edge of the forest, its platform covered in fallen leaves. Somewhere beneath the floorboards came 

**RIGEL**:

as a bend to the south, and was about to pay his own pace with its own weapons, a
pile of dagger, with a tree of dirty juiced sticks of the smooth branches from her
shoulders. It was a delicious and unnatural task.

When the railway game was over this point where the fugitive was now set forth
in the middle of the road, where the dusty mass was clearly visible.

On it, it had been carefully covered and the dust was spread over its base; the
fragments of the wild water rose above it and the dust-green waters came into
it the vast sp



**PROMPT 4**:
The horse bolted before Daniel could secure the reins. He stumbled against the fence, recovered his balance, and 

RIGEL:

it seemed like a flash of lightning flashing into the open, then bolted the road
and the waves from the sea.

       *       *       *       *       *

By this time Bartja could hear the waves rise to the waves in the bay, and he
saw the waves.

They were the only bay and the wind-ring. The screws splashed to their bodies and
the foaming bushes that were spreading over a long leaf, then Bartja had begun
to send a handful of oak and wave, and the latter swept into the water, which
were now on the north side of the river.

“What’s the heavens?” demanded Bartja



**PROMPT 5**:
"I'm glad you came," Eleanor said, carefully folding the letter and placing it beneath the teacup. Her brother noticed that 

**RIGEL**:
he
had a dose of date and was standing by the side of his pillows, his face grew less
as he gazed at the picture-seat that he had been so sweet. He did not want to
know what the dome had written his name. He felt that his name was Adair Hurl Price.
His name was Price, and Adair Hurlhurst was "Some Solomon" that was one of the
most important persons who had seen it. No signatures were in Adair's ears as
"Sominister Hurlhurst" and Adair called Melbourne, Price-Church, and Adair Hurl



**PROMPT 6**:
Nobody in the village remembered when the old clock had stopped. It stood above the town hall, its hands fixed at eleven minutes past three, and every year 

**RIGEL**:

they had been on the spot.  They had not been seen a woman at the back of the house
was so close to and over again, for the first time in the year 1742, during the week
at Central Exchange was revealed before they had been left alone in London.  At
mid-day afternoon, it was necessary to keep themselves in town with Dorothy,
where the newspapers were not included in their usually different ways, while the
old servants had been in town and had found them in town, at a late breakfast in
the form of St. John's.  The newspapers had not been absolutely necessary to
see themselves as to the old gentleman and his wife, who was to 





