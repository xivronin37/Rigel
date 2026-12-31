# Rigel

Rigel is an independently developed large language model (LLM), built from scratch and trained using consumer and cloud GPU hardware. The project explores the development of language models from the ground up, including tokenization, transformer architecture, dataset construction, distributed optimization, and evaluation.

Rigel is developed independently, without relying on pretrained model weights or external pretrained tokenizers. Its architecture, C++ tokenizer, training pipeline, and supporting infrastructure are implemented as part of the project.

Although Rigel remains compact compared with commercial models, each release tests how parameter scaling, data composition, context length, and training compute shape model quality.

## Overview

Rigel is an autoregressive decoder-only Transformer trained with next-token prediction across literary prose, textbook explanations, and Python code.

- **Model:** Custom decoder-only Transformer written in PyTorch with KV-cache decoding and `torch.compile` support.
- **Tokenizer:** Custom byte-level Byte Pair Encoding (BPE) engine written in C++ (`rigel_cpp`) and exposed to Python via `pybind11`.
- **Training:** Multi-GPU Distributed Data Parallel (DDP) pipeline using AdamW, cosine decay, mixed precision, gradient clipping, and gradient accumulation.
- **Dataset:** Three-domain pretraining blend combining Project Gutenberg books, Cosmopedia v2 educational articles, and Python-edu source code.
- **Evaluation:** Standardized 12-prompt benchmark covering fiction, STEM exposition, and Python programming alongside per-domain validation perplexity.
- **Hardware:** Local Intel integrated graphics (PyTorch XPU) for development/inference and dual NVIDIA T4 GPUs (CUDA / `torchrun`) for pretraining.

## Current Generation: Rigel 5.0

Rigel 5.0 scales the model to 119.61 million parameters, doubles the active BPE vocabulary to 8,195 tokens, quadruples the context window to 2,048 tokens, and introduces dedicated Python source code pretraining.

### Architecture

| Component | Configuration |
|:--| :-- |
Parameters | 119.61 million
Vocabulary Size | 8,195 (8,192 active BPE tokens + 3 special/padding tokens)
Embedding Dimension | 768
Transformer Layers | 16
Attention Heads | 12
Feed-Forward Dimension | 2,048
*Maximum Sequence Length | 2,048 tokens
Attention & Positional Encoding | Causal self-attention (SDPA) with Rotary Position Embeddings (RoPE)
Normalization & Activation | Pre-norm RMSNorm with SwiGLU feed-forward blocks and tied input/output embeddings

### Training Progress

Rigel 5.0 was pretrained from scratch for 10,000 steps (655.36 million tokens at 65,536 tokens per step) using Distributed Data Parallel across two NVIDIA T4 GPUs with a `5e-4` peak learning rate and cosine decay:

- **Literary Validation Loss:** 3.5327 (Perplexity: 34.22)
- **Cosmopedia Validation Loss:** 2.3331 (Perplexity: 10.31)
- **Python-edu Validation Loss:** 2.0679 (Perplexity: 7.91)
- **Combined Validation Loss:** 2.4537 (Perplexity: 11.63)

Full historical runs and comparisons against Rigel 4.x are tracked in the training log.

## Tokenization

Rigel uses a custom C++ byte-level BPE tokenizer (`rigel_cpp`) integrated with Python through `pybind11`. Starting from raw UTF-8 bytes, it iteratively merges frequent byte pairs to encode arbitrary natural language, mathematical notation, and Python syntax without external pretrained tokenizers. Rigel 5.0 expands the vocabulary from 4,099 to 8,195 tokens (including 3 padding/control slots) to represent multi-space indentation and programming keywords efficiently.

## Dataset

Rigel 5.0 trains on a 655.36-million-token three-domain corpus:

- **Literary Corpus:** Public-domain novels and short fiction from Project Gutenberg across adventure, mystery, historical fiction, and science fiction.
- **Cosmopedia v2:** Synthetic textbooks, tutorials, and technical articles covering science, mathematics, and computer science.
- **Python-edu:** Educational Python source files providing clean function definitions, object-oriented classes, docstrings, and algorithmic patterns.

## Training

Rigel is trained from scratch with autoregressive cross-entropy loss. The training stack supports single-device execution (XPU/CUDA) as well as multi-GPU DDP (`torchrun`), pairing `torch.compile` and FP16 mixed precision with AdamW, linear warmup, cosine learning-rate decay, gradient clipping, and per-domain validation tracking.

## Evaluation

Generation quality is benchmarked via `evalSuite.py` across 12 standardized prompts (4 literary, 4 educational/math/CS, and 4 Python programming) using KV-cached sampling (`temperature=0.8`, `top_k=15`, `repetition_penalty=1.1`). Archived outputs and historical comparisons live in `data/logs/`.

## Limitations

Rigel 5.0 is a compact base pretrained model (~120M parameters) and has not yet undergone instruction fine-tuning:

- **Base completion behavior:** Continues text prefixes rather than answering direct chat instructions.
- **Factual and mathematical accuracy:** Produces fluent prose and LaTeX notation but frequently fabricates facts or multi-step proofs.
- **Algorithmic reasoning:** Handles Python indentation, class structure, and docstrings cleanly, though complex multi-step algorithms can break down.

## Future Development: Rigel 5.x

- **Supervised Fine-Tuning (SFT):** Post-training on curated instruction, Q&A, and Python coding datasets to enable chat-style assistant responses and clean `<eos>` termination.
- **Preference Alignment:** Exploring Direct Preference Optimization (DPO) on verified code and reasoning pairs.
- **Evaluation Expansion:** Adding automated `pass@k` code execution checks alongside validation perplexity and bits-per-byte (BPB) benchmarks.

## Project Goals

Rigel investigates how much capability can be built independently from first principles—writing the C++ BPE tokenizer, Transformer architecture, dataset builders, and distributed training loop from scratch on accessible hardware.

## Project Structure

- `src/model/` — Transformer architecture (`model.py`), pretraining (`train.py`), and evaluation (`evalSuite.py`)
- `data/` — Corpus builders and dataset documentation
- `data/books/` — Raw Project Gutenberg text files
- `data/logs/trainingLog.md` — Training metrics and version history
- `data/logs/` — Archived prompt generations and evaluation runs

## Disclaimer

Rigel is an independent experimental research project. It is not affiliated with any commercial AI provider, and its outputs may contain factual errors, bugs, or incoherent text.