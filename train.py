"""
Training loop for the GPT lab.

Features that matter for the JD ("execute and analyze experiments", "design an
eval", "track down a bottleneck"):
  - device autodetect (CUDA / Apple MPS / CPU) + mixed precision on CUDA
  - cosine LR schedule with warmup
  - gradient clipping
  - periodic eval with low-variance loss estimate
  - per-run JSON + CSV logs you can plot or drop in a write-up
  - tokens/sec throughput print so you can see the effect of a change

Example:
    python train.py --pos_encoding rope --max_iters 2000 --run_name rope
    python train.py --pos_encoding learned --max_iters 2000 --run_name baseline
"""

import argparse
import csv
import json
import math
import os
import time

import torch

from data import CharDataset
from eval import estimate_loss, pretty
from model import GPT, GPTConfig
from utils import amp_context, get_device


def get_lr(it, warmup, max_iters, lr, min_lr):
    if it < warmup:
        return lr * (it + 1) / warmup
    if it > max_iters:
        return min_lr
    ratio = (it - warmup) / max(1, (max_iters - warmup))
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (lr - min_lr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pos_encoding", choices=["learned", "rope"], default="learned")
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_kv_head", type=int, default=None,
                   help="KV heads for GQA; defaults to n_head (standard MHA)")
    p.add_argument("--n_embd", type=int, default=256)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_iters", type=int, default=2000)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--out_dir", type=str, default="runs")
    args = p.parse_args()
    if args.n_kv_head is None:
        args.n_kv_head = args.n_head

    torch.manual_seed(args.seed)
    device = get_device()
    run_name = args.run_name or args.pos_encoding
    run_dir = os.path.join(os.path.dirname(__file__), args.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Device: {device} | run: {run_name}")

    dataset = CharDataset(block_size=args.block_size)
    print(f"Vocab size: {dataset.vocab_size}, "
          f"train chars: {len(dataset.train_data)}, val chars: {len(dataset.val_data)}")

    config = GPTConfig(
        vocab_size=dataset.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        pos_encoding=args.pos_encoding,
    )
    model = GPT(config).to(device)
    print(f"Parameters: {model.num_params()/1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )

    csv_path = os.path.join(run_dir, "log.csv")
    csv_file = open(csv_path, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["iter", "train_loss", "val_loss", "val_ppl", "val_bpc", "lr", "tok_per_sec"])

    best_val = float("inf")
    history = []
    t0 = time.time()
    tokens_per_iter = args.batch_size * args.block_size

    for it in range(args.max_iters + 1):
        lr = get_lr(it, args.warmup, args.max_iters, args.lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if it % args.eval_interval == 0 or it == args.max_iters:
            m = estimate_loss(model, dataset, device, args.eval_iters, args.batch_size)
            dt = time.time() - t0
            tps = tokens_per_iter * args.eval_interval / dt if it > 0 else 0.0
            print(f"iter {it:5d} | {pretty(m)} | lr {lr:.2e} | {tps:,.0f} tok/s")
            writer.writerow([it, m["train"]["loss"], m["val"]["loss"],
                             m["val"]["perplexity"], m["val"]["bits_per_char"], lr, tps])
            csv_file.flush()
            history.append({"iter": it, **m, "tok_per_sec": tps})
            if m["val"]["loss"] < best_val:
                best_val = m["val"]["loss"]
                torch.save(
                    {"model": model.state_dict(), "config": config.__dict__,
                     "stoi": dataset.stoi, "itos": dataset.itos, "iter": it,
                     "val_loss": best_val},
                    os.path.join(run_dir, "ckpt.pt"),
                )
            t0 = time.time()

        if it == args.max_iters:
            break

        x, y = dataset.get_batch("train", args.batch_size, device)
        with amp_context(device):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    csv_file.close()
    summary = {
        "run_name": run_name,
        "pos_encoding": args.pos_encoding,
        "params_millions": round(model.num_params() / 1e6, 3),
        "best_val_loss": best_val,
        "best_val_ppl": math.exp(best_val),
        "best_val_bpc": best_val / math.log(2),
        "config": config.__dict__,
        "args": vars(args),
        "history": history,
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nBest val loss {best_val:.4f} (ppl {math.exp(best_val):.2f}). "
          f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
