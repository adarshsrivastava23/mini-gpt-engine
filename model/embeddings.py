import torch
import torch.nn as nn

class Embeddings(nn.Module):
    def __init__(self, vocab_size, n_positions, n_embd):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(n_positions, n_embd)

    def forward(self, idx):
        seq_len = idx.size(1)
        positions = torch.arange(0, seq_len, device=idx.device).unsqueeze(0)
        return self.tok_emb(idx) + self.pos_emb(positions)
