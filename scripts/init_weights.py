"""Weight initialization helpers / entry to initialize model weights.
"""
from weights.initializer import init_weights

def main(model):
    init_weights(model)
