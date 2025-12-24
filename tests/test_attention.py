import torch
from model.attention import CausalSelfAttention

def test_attention_shapes():
    B, T, C = 2, 4, 32
    x = torch.randn(B, T, C)
    attn = CausalSelfAttention(n_embd=C, n_head=4)
    y = attn(x)
    assert y.shape == (B, T, C)
