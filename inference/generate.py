import torch
from .sampler import greedy, top_k

def generate_text(model, idx, max_new_tokens=20, sampler='greedy', k=10, device='cpu'):
    model.eval()
    idx = idx.to(device)
    for _ in range(max_new_tokens):
        logits = model(idx)
        next_logits = logits[:, -1, :].squeeze(0)
        if sampler == 'greedy':
            next_id = greedy(next_logits)
        else:
            next_id = top_k(next_logits, k=k)
        next_id = torch.tensor([[next_id]], device=device)
        idx = torch.cat([idx, next_id], dim=1)
    return idx
