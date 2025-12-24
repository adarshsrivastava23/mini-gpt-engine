import torch
import torch.nn as nn
from .embeddings import Embeddings
from .transformer_block import TransformerBlock
from .layer_norm import LayerNorm

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_embeddings = Embeddings(cfg['vocab_size'], cfg['n_positions'], cfg['n_embd'])
        self.blocks = nn.ModuleList([TransformerBlock(cfg['n_embd'], cfg['n_head']) for _ in range(cfg['n_layer'])])
        self.ln_f = LayerNorm(cfg['n_embd'])
        self.head = nn.Linear(cfg['n_embd'], cfg['vocab_size'], bias=False)

    def forward(self, idx):
        x = self.tok_embeddings(idx)
        for b in self.blocks:
            x = b(x)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits
