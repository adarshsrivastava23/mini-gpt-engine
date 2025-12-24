# Mini-GPT-Engine

A clean, modular, production-aligned implementation of a GPT-2–style language model built from first principles using PyTorch.

This repository is not a wrapper around HuggingFace.
It is a deliberate, educational, and extensible implementation designed to deeply understand how large language models work internally.

Why this project exists

- Most LLM projects hide complexity behind high-level APIs.

- This project focuses on:

- understanding how GPT actually works

- building each component explicitly

- matching GPT-2 weight structure and naming

- enabling drop-in replacement with official GPT-2 weights

What’s implemented

- Token & position embeddings
- Multi-head self-attention
- Causal masking
- Layer normalization (pre-norm)
- MLP blocks
- Residual connections
- GPT-2–compatible weight initialization
- Checkpointing (resume training across sessions)
- Clean object-oriented design