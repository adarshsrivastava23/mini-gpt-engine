import math
import torch

def init_weights(module):
    for name, p in module.named_parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, mean=0.0, std=0.02)
        else:
            torch.nn.init.zeros_(p)
