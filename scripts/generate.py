"""Generate entrypoint (minimal example).
"""
import argparse
import torch
from model.gpt import GPT
from configs.gpt_config import CFG

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt', type=str, default='Hello')
    args = parser.parse_args()

    model = GPT(CFG)
    print('Model loaded; to generate, wire tokenizer and call inference.generate_text')

if __name__ == '__main__':
    main()
