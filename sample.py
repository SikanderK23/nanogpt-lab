"""Generate text from a trained checkpoint.

    python sample.py --ckpt runs/rope/ckpt.pt --prompt "ROMEO:" --tokens 300
"""

import argparse
import torch

from model import GPT, GPTConfig
from utils import get_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--prompt", type=str, default="\n")
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    args = p.parse_args()

    device = get_device()
    ckpt = torch.load(args.ckpt, map_location=device)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    stoi, itos = ckpt["stoi"], ckpt["itos"]
    idx = torch.tensor([[stoi.get(c, 0) for c in args.prompt]], dtype=torch.long, device=device)
    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print("".join(itos[int(i)] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
