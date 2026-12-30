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

---

## Detailed Generation Archives
Full standardized prompt evaluations (`src/model/evalSuite.py`) for every checkpoint are archived by generation:

* **[Generation 1 Archive](../logs/gen1.md)** — Rigel 1.0 to 1.3 (125K params, byte-level experiments)
* **[Generation 2 Archive](../logs/gen2.md)** — Rigel 2.0 to 2.4 (5.3M params, 1 to 48 books)
* **[Generation 3 Archive](../logs/gen3.md)** — Rigel 3.0 to 3.3+ (31.7M params, 1,000 books)
* **[Generation 4 Archive](../logs/gen4.md)** — Rigel 4.0+ (63.6M params, C++ BPE tokenizer, 1,000 books)

---

## Latest Benchmark: Rigel 4.2
* **Configuration:** 63.6M parameters | 4,099 C++ BPE vocab | 1,000 books (127M tokens) + 72M tokens (Cosmopedia)
* **Metrics:** `Train Loss: —` | `Val loss -> Literary: 3.3672; Cosmopedia: 2.2417; Combined: 2.9733` | `Perplexity -> Literary: 29.00; Cosmopedia: 9.41; Combined: 19.56` | `Perplexity reduction: 4.6%`


>[NOTE]: The following is the evaluation suite testing Rigel 4.2.

**PROMPT 1**:
"You told me the eastern gate had been sealed for twenty years," Margaret said, setting the photograph on the desk. "Then perhaps you can explain why the man standing beside it is wearing your coat." Thomas studied the photograph carefully, but his expression did not change. 

**RIGEL**:
However, Margaret thought she felt inclined to take action. She was anxious to learn something new.

In the end, Margaret found her mistress aware of the situation. She was thinking about the unforeseen events that took place in America. People were always ready and eager to learn more about themselves, but she was able to show them support from their creative audiences and communities by sharing her experiences with the world. While she was also aware, these stories often feature her own imaginations and emotions through books, movies, and videos. Through their initial approval of non-photography she felt like 

**PROMPT 2**:
The expedition had been travelling north for three days when the compass began pointing south. They checked it against the spare instruments, examined the map, and even retraced their steps. Every instrument gave the same result. Then the radio operator reported that 

**RIGEL**:
they would attach a thousand soldiers to the site of the stockade.

On the night of the 20th century, a powerful team began collecting data about their favorite flyer and finding out how to use these data. They discovered that the target auto-engine and its asymptoms could potentially produce a set of challenges and opportunities to alleviate their existing health and wellbeing. With this newfound knowledge in hand and another type of ambulance, they decided to take a turn on it. This meant that their support, which involves using different methods to create a second co

**PROMPT 3**:
By the time Eleanor reached the abandoned railway station, the last light had disappeared behind the hills. The platform was covered in leaves, and the station clock had stopped. She was certain the building had been empty for decades, until she noticed 

**RIGEL**:
how fragile it was in those days. She had found the garments still clinging together in its wide brim, but her face showed that she couldn't believe what it looked like.

This unexpected happened, the excitement increasingly important. During the early part of the morning, the railway station struggled to regain acceptance and preserve its unique quality. Eventually, the car hall was closed and the rail doors locked. Suddenly, Eleanor walked into her own room and found herself surrounded by a crowd of people.

Days turned into weeks, sometimes they would get to bed in time, and sometimes, even some of those who had been so friend

**PROMPT 4**:
*Daniel heard the stable door slam behind him. Before he could turn, the frightened horse tore across the yard, dragging the broken reins behind it. He climbed over the fence and ran towards the road, where 

**RIGEL**:
he stood motionless but still moving.

More than one man had seen the stable before, but now he saw the man come up to
him, waving his hands and looking at him with an air of composure. "What
is the matter with him? What has happened?"

The man laughed. "It's all right, sir. Oh, it's all right. I'm going to
sleep in that chair."

"But how?" asked Racey.

"About the window, sir," said Hamp, and started to turn towards him.
But the man went on again, with his face averted, as if to shrink, and
turning to the other side.

"You've got a chance," he said at last.

With a gesture of impatience Racey sprang out of the room and 

**PROMPT 5**:
"I am glad you came," Eleanor said, carefully folding the letter and placing it beneath her teacup. Her brother had known her for thirty years, and he recognized the gesture immediately. She only hid letters when 

**RIGEL**:
reading and asked him to join her. He told her he felt like having this match put inside the box while he wrote it; she wondered why she didn't know he was coming.

"You see, I didn't know you were here," explained Hamp, picking up his memoranda book, "I heard something about your friend, Maya. We were talking about your becoming our favorite ones, and I was afraid to let you go too."

"We were saying that you were tired of us," said Eleanor, smiling at his
self-possession. "But I never knew where you were going."

"That's true," agreed Hamp coolly, "but I guess we did have an idea of how to share this amazing 

**PROMPT 6**:
Nobody in the village remembered when the old clock had stopped. Its hands remained fixed at eleven minutes past three, and every year on the anniversary, the villagers heard it strike once. This year, however, 

**RIGEL**:
did they send their children, making everyone sick, and even paying attention to the past.

One day, while talking about the wildfire at the river's village, a neighbor wanted to share his thoughts and feelings with others. His thoughts were full of love, courage, and unity among his people. By doing so, he created a world-known factory where he discovered a new place and helped to create an environment that filled the air for future generations.

One sunny day, they encountered a scenic river called the 'Procession of Wildfire,' where the great wildlife was built, sought. They wanted to learn how to find 

**PROMPT 7**:
A common misconception about the human brain is that it simply stores memories like files on a computer. In reality, memory formation is a dynamic biological process involving several interconnected regions. One particularly important role is played by 

**RIGEL**:
experts from diverse fields called physics—which are specialized models that describe the universe's organizational behavior due to their unique ability to accurately comprehend similar circumstances. However, it is not only a common misconception that does not contain any complicated factors like symptoms, insomnia, and personal awareness. By understanding the fundamental principles of physical space and identifying potential confounding characteristics, we can better comprehend how our brain is 

**PROMPT 8**:
In computer science, a hash table is a data structure that allows values to be retrieved using keys rather than searching through every stored element. Its efficiency comes from a process known as hashing, in which 

**RIGEL**:
it can be used for various purposes.

Now, let's turn our attention to p-values. A meta-analysis of the process helps identify which type of models and their user behavior may inevitably cause unintended consequences. Some p-values suggest that the p-value is actually a total loss, or if the p-values aren't replaced with an index loss.

Let us take a closer look at what happens when someone asks for assistance and recommendations from other specialists. A p-value is a p-value that affects the p-valu

**PROMPT 9**:
The development of the printing press transformed European society in ways that extended far beyond the production of books. Before its widespread adoption, written works were expensive and laborious to reproduce. The introduction of movable type made it possible to 

**RIGEL**:
create immersive experiences that might otherwise go undetected in any single day, leaving behind a neutral-rich server.

However, something unexpected happened. When people talk about Egyptian cultures, it often occurred in Japan or Iberia, which are considered essential for understanding the natural world around them and its dilemmas within contemporary society. From literary techniques, this phenomenon reveals the intriguing and imperfections of Egyptians and other celebrities who embody European ideal

**PROMPT 10**:
Renewable energy sources are often described as alternatives to fossil fuels, but their integration into an electrical grid presents several engineering challenges. Solar and wind power are variable sources, meaning that electricity production depends partly on 

**RIGEL**:
factors like speed of light and sun, and certain features may include heat distribution, pH levels, etc. Compounding these changes necessitates efficient energy sources and reduced inflating harvesting after the waves.

### Protective Building and Electronic Depotenas

The advent of wind turbines and protons often contains multiple components of wind power. For instance, researchers have developed several collections for plant growth and agriculture, including biodi

**PROMPT 11**:
Learning a new programming language involves more than memorizing its syntax. A programmer must also understand how the language organizes data, handles errors, and executes instructions. One effective way to develop this understanding is to 

**RIGEL**:
create a new idea and see what makes it truly important for us.

To give you an idea of how computers move—like machine learning, machine learning, and interactivity—we can use this skillset to generate a new programming language. It helps us make informed decisions about our questions. Imagine being part of modern schools where every family gets to talk about their favorite hobbies! By doing this, you become an authentically engaged initiative, learning about various social science projects. Through exploring different aspects of language, we discover the 

**PROMPT 12**:
Technological progress is frequently measured by the efficiency of new inventions, but efficiency alone does not determine whether a technology benefits society. To understand its broader consequences, it is necessary to consider 

**RIGEL**:
various factors like geographic location, lack of information, and potential conflict resolution strategies.

1. Understanding the Importance of Automated Limitations in Successful Development Programs

Before proceeding against these criteria, let's first explore the complex relationship between developing and managing data and their careful model using various forms of functionality, including:

a) Technology Integration (TEK): Multiple components and tech







