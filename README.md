# Rigel

**Rigel is an independently developed large language model (LLM), built from scratch and trained using consumer hardware.** The project explores the development of language models from the ground up, including tokenization, transformer architecture, dataset construction, optimization, and evaluation.

Rigel is developed independently, without relying on pretrained model weights or external pretrained tokenizers. Its architecture, tokenizer, training pipeline, and supporting infrastructure are implemented as part of the project.

Although Rigel remains small compared with modern commercial LLMs, its development explores how model capacity, training data, architecture, and computational resources influence language-model performance.

## Overview

Rigel is a decoder-only Transformer trained using autoregressive next-token prediction.

Key components include:

- **Model:** Custom decoder-only Transformer implemented in PyTorch.
- **Tokenizer:** Custom byte-level Byte Pair Encoding (BPE) tokenizer implemented in C++ and exposed to Python through pybind11.
- **Training:** Custom training pipeline using PyTorch, AdamW, mixed precision, and gradient accumulation.
- **Dataset:** A combination of public-domain literary works and educational text.
- **Evaluation:** Automated generation and evaluation suite with domain-specific prompts.
- **Hardware:** Consumer hardware, including Intel integrated graphics through PyTorch XPU and NVIDIA GPUs through CUDA.

## Current Generation: Rigel 4.2

Rigel 4.x represents a significant architectural and training expansion over the earlier generations.

### Architecture

| Component | Configuration |
|---|---:|
| Parameters | 63.6 million |
| Vocabulary size | 4,099 |
| Embedding dimension | 512 |
| Transformer layers | 12 |
| Attention heads | 8 |
| Feed-forward dimension | 1,408 |
| Maximum sequence length | 512 tokens |
| Attention | Causal self-attention with SDPA |
| Positional encoding | Rotary Position Embeddings (RoPE) |
| Normalization | RMSNorm |
| Activation | SwiGLU |
| Embeddings | Tied input/output embeddings |

The architecture uses a pre-normalized Transformer design with rotary positional embeddings, RMSNorm, and SwiGLU feed-forward networks.

Rigel is trained autoregressively, predicting each subsequent token from the preceding context.

### Training Progress

Rigel 4.x introduced a substantially expanded training corpus and improved optimization pipeline.

The latest Rigel 4.2 training results:

| Metric | Validation Loss |
|---|---:|
| Literary | 3.3672 |
| Cosmopedia | 2.2417 |
| Combined (65/35) | 2.9733 |

The combined validation loss represents a substantial improvement over earlier generations. Separate validation metrics are maintained to monitor performance across the different training domains.

Detailed experiments and historical results are documented in the [training log](data/logs/trainingLog.md).

## Tokenization

Rigel uses a custom Byte Pair Encoding tokenizer written in C++.

The tokenizer begins with byte-level tokens and learns additional tokens through iterative pair merging. This provides support for arbitrary text without requiring an external pretrained vocabulary.

The C++ implementation is integrated with the Python training pipeline using pybind11.

The current tokenizer has a vocabulary of 4,099 tokens. A larger vocabulary and redesigned tokenizer are being considered for future generations, particularly to improve the representation of programming languages and source code.

## Dataset

Rigel 4.x uses a mixed-domain training corpus consisting of two primary sources.

### Literary Corpus

A curated collection of public-domain literary works, primarily sourced from Project Gutenberg.

The corpus spans several genres, including:

- Fiction
- Adventure
- Science fiction
- Detective and mystery
- Historical fiction
- Short stories

**Corpus statistics:**
- 1,000 books
- Approximately 127.8 million tokens
- Approximately 172 MB in binary corpus storage

### Cosmopedia

Rigel 4.1 introduced educational text from the Cosmopedia v2 dataset.

This addition expands the model beyond literary language, exposing it to explanatory, educational, and informational writing.

**Corpus statistics:**
- 72 million allocated tokens
- 68.4 million training tokens
- Approximately 3.6 million validation tokens

The combined corpus provides approximately 199.8 million tokens across the two domains.

## Training

Rigel is trained from scratch using next-token prediction and cross-entropy loss.

The custom training pipeline includes:

- AdamW optimization
- Gradient accumulation
- Gradient clipping
- Learning-rate scheduling
- Mixed-precision training
- Separate training and validation monitoring
- Domain-specific validation metrics
- Best-checkpoint preservation

Rigel 4.x uses a 65/35 literary-to-Cosmopedia training mixture.

Training experiments, architectural changes, and performance results are documented in the [training log](data/logs/trainingLog.md).

## Evaluation

Rigel's generation quality is evaluated using a standardized collection of prompts designed to assess its ability to continue text across different domains.

The evaluation suite is available [here](src/model/evalSuite.py).

Evaluation considers several dimensions:

- Grammatical structure
- Semantic coherence
- Context retention
- Narrative continuity
- Vocabulary and domain adaptation
- Repetition and degeneration
- Structural and formatting conventions

Validation loss and generated output are evaluated separately. Improvements in perplexity do not necessarily translate directly into visibly improved generation quality.

Raw generation outputs and historical evaluations are available in the [evaluation archives](data/logs/).

## Limitations

Rigel remains a small-scale experimental language model. Its parameter count, training data, and computational resources impose substantial constraints on its capabilities.

Known limitations include:

- Inconsistent semantic coherence.
- Difficulty maintaining long-range context.
- Character and narrative inconsistencies.
- Repetitive or malformed text generation.
- Limited factual knowledge and reasoning capabilities.
- Limited instruction-following and programming capabilities.

Fluent-looking text should not necessarily be interpreted as meaningful or factually correct output.

Rigel is not currently intended to function as a general-purpose conversational assistant or autonomous coding agent.

## Future Development: Rigel 5.0

Rigel 5.0 represents the next major development objective: expanding the model's capabilities beyond literary and educational text generation, with a particular emphasis on programming.

Planned areas of development include:

- **Increased model capacity:** Exploring architectures in the approximate 110–150 million parameter range.
- **Extended context:** Increasing the context window to better accommodate larger source files and multi-file programming tasks.
- **Programming data:** Introducing high-quality Python and C/C++ source code, documentation, and programming examples.
- **Tokenizer redesign:** Investigating a larger vocabulary optimized for both natural language and programming syntax.
- **Instruction fine-tuning:** Exploring supervised fine-tuning (SFT) to teach the model to respond to direct instructions and programming requests.
- **Repository-level capabilities:** Working toward code generation, multi-file understanding, debugging, and iterative development.

The long-term ambition is to progress from basic code completion toward more capable programming assistance. Near-vibecoding capability is an aspirational objective, not an established capability of the current model.

## Project Goals

The primary goal of Rigel is to explore the development of language models at a fundamental level, without relying on pretrained model weights or external pretrained tokenizers.

The project is an ongoing experiment in understanding how architecture, training data, optimization, and computational resources influence language-model performance.

Rigel is intended to be pushed toward the limits of what can be achieved through independent development and accessible computational resources.

## Project Structure

| Path | Description |
|---|---|
| `src/model/` | Model implementation, training, and evaluation |
| `data/` | Dataset and training documentation |
| `data/books/` | Original literary corpus files |
| `src/model/evalSuite.py` | Automated evaluation suite |
| `data/logs/trainingLog.md` | Training history and results |
| `data/logs/` | Evaluation archives and historical outputs |

## Disclaimer

Rigel is an independent research and development project. It is not affiliated with, endorsed by, or intended to represent the capabilities of any commercial language-model provider.

Rigel is experimental software, and its outputs may contain inaccurate, incoherent, or otherwise unreliable information.