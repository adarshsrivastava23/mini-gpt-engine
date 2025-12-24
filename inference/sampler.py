import torch
import torch.nn.functional as F
from typing import List

def greedy(logits: torch.Tensor) -> int:
    # logits: (V,)
    return int(torch.argmax(logits).item())

def top_k(logits: torch.Tensor, k: int=10) -> int:
    vals, idx = torch.topk(logits, k)
    probs = F.softmax(vals, dim=-1)
    choice = torch.multinomial(probs, num_samples=1)
    return int(idx[choice].item())
