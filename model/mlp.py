import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, n_embd, expansion=4, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, n_embd * expansion)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(n_embd * expansion, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return self.dropout(x)
