"""Minimal BPE tokenizer wrapper (placeholder).

This is a tiny, illustrative tokenizer with dummy encode/decode.
Replace with a real BPE tokenizer for production use.
"""
from typing import List

class BPETokenizer:
    def __init__(self, vocab=None):
        self.vocab = vocab or {"":0}

    def encode(self, text: str) -> List[int]:
        # naive whitespace split -> ids
        return [hash(tok) & 0xFFFF for tok in text.split()]

    def decode(self, ids: List[int]) -> str:
        # not reversible; placeholder
        return " ".join([str(i) for i in ids])
