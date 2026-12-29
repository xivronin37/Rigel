# Rigel

**Rigel is an independently developed large language model (LLM), built from scratch and trained on consumer hardware.** The project explores the fundamentals of language modeling, including tokenization, transformer architecture, dataset construction, model training, and evaluation.

Rigel is a relatively small model compared with modern commercial LLMs. Its capabilities are consequently limited, and it is primarily an experimental and educational project rather than a competitor to large-scale production models.

## Overview

Rigel is a decoder-only transformer trained using next-token prediction. Its architecture and supporting infrastructure were implemented as part of this project.

Key components include:

- **Model:** Custom decoder-only Transformer implemented in PyTorch.
- **Tokenizer:** Custom Byte Pair Encoding (BPE) tokenizer implemented in C++ and exposed to Python through pybind11.
- **Training:** Custom training pipeline using PyTorch and AdamW.
- **Dataset:** A curated corpus of public-domain literary works.
- **Evaluation:** Automated generation and evaluation suite.
- **Hardware:** Consumer hardware, using Intel integrated graphics through PyTorch XPU.

## Architecture

### Rigel 3.2

| Component | Configuration |
|---|---:|
| Parameters | 31.7 million |
| Vocabulary size | 4,099 |
| Embedding dimension | 384 |
| Transformer layers | 16 |
| Attention heads | 6 |
| Feed-forward dimension | 1,536 |
| Maximum sequence length | 512 tokens |

Rigel uses a pre-normalized transformer architecture with causal self-attention, learned positional embeddings, and GELU feed-forward layers.

The model is trained autoregressively, predicting the next token from the preceding context.

## Tokenization

Rigel uses a custom Byte Pair Encoding tokenizer written in C++.

The tokenizer begins with byte-level tokens and learns additional tokens through iterative pair merging. This provides support for arbitrary text without requiring an external pretrained vocabulary.

The C++ implementation is integrated with the Python training pipeline using pybind11.

## Dataset

Rigel is trained on a collection of public-domain literary works, primarily sourced from Project Gutenberg.

The corpus includes works spanning several genres, including:

- Fiction
- Adventure
- Science fiction
- Detective and mystery
- Historical fiction
- Short stories

The dataset is processed, cleaned, deduplicated, and stored in a custom compressed binary format.

**Current Rigel 3.2 corpus:**
- 1,000 books
- Approximately 127 million tokens
- Approximately 172 MB compressed

## Training

Rigel is trained from scratch using next-token prediction and cross-entropy loss.

The training pipeline includes:

- AdamW optimization
- Gradient accumulation
- Gradient clipping
- Learning-rate scheduling
- Training and validation loss monitoring
- Best-checkpoint preservation

Training experiments and their results are documented in the [training log][train-log].

## Evaluation

Rigel's generation quality is evaluated using a collection of standardized prompts designed to test its ability to continue passages of text.

The evaluation suite is available [here][eval-suite].

Evaluation focuses on qualities such as:

- Grammatical structure
- Semantic coherence
- Context retention
- Narrative continuity
- Repetition and degeneration

To view the raw evaluations, check the archives within the [logs][log-link].

## Limitations

Rigel is a small-scale experimental language model. Its limited parameter count and training resources impose substantial constraints on its capabilities.

Known limitations include:

- Inconsistent semantic coherence.
- Difficulty maintaining long-range context.
- Character and narrative inconsistencies.
- Repetitive or malformed text generation.
- Limited general knowledge and reasoning capabilities.

Fluent-looking text should not necessarily be interpreted as meaningful or factually correct output.

## Project Goals

The primary goal of Rigel is to explore the development of language models at a fundamental level, without relying on pretrained model weights or external tokenizers.

The project is an ongoing experiment in understanding how architecture, training data, optimization, and computational resources influence language-model performance.

In essence, Rigel is intended to be pushed to its limits of capability.

## Project Structure

| Path | Description |
|---|---|
| `src/model/` | Model implementation, training, and evaluation |
| `data/` | Dataset and training documentation |
| `data/books/` | Original book corpus files (for Rigel 2.4, the training data for Rigel 3.4 has not been included) |
| `src/model/evalSuite.py` | Automated evaluation suite |
| `data/trainingLog.md` | Training history and results |

## Disclaimer

Rigel is an independent research and development project. It is not affiliated with, endorsed by, or intended to represent the capabilities of any commercial language-model provider.

[train-log]: data/logs/trainingLog.md
[eval-suite]: src/model/evalSuite.py
[log-link]: data/logs/

