import torch
import torch.nn as nn

def cross_entropy_loss(logits, targets):
    loss_f = nn.CrossEntropyLoss()
    B, T, V = logits.size()
    return loss_f(logits.view(B*T, V), targets.view(B*T))
