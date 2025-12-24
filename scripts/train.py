"""Train entrypoint (minimal example).
"""
import argparse
import torch
from model.gpt import GPT
from configs.gpt_config import CFG

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=1)
    args = parser.parse_args()

    model = GPT(CFG)
    print('Model created with', sum(p.numel() for p in model.parameters()))

if __name__ == '__main__':
    main()
