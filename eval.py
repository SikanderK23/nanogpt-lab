"""Evaluation harness: estimate train/val loss, perplexity, and bits-per-char."""

import math
import torch

from utils import amp_context


@torch.no_grad()
def estimate_loss(model, dataset, device, eval_iters=50, batch_size=32):
    """Average loss over a few random batches per split (low-variance estimate)."""
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = dataset.get_batch(split, batch_size, device)
            with amp_context(device):
                _, loss = model(x, y)
            losses[k] = loss.item()
        mean = losses.mean().item()
        out[split] = {
            "loss": mean,
            "perplexity": math.exp(mean),
            "bits_per_char": mean / math.log(2),
        }
    model.train()
    return out


def pretty(metrics):
    return (
        f"train loss {metrics['train']['loss']:.4f} "
        f"(bpc {metrics['train']['bits_per_char']:.3f}) | "
        f"val loss {metrics['val']['loss']:.4f} "
        f"(ppl {metrics['val']['perplexity']:.2f}, "
        f"bpc {metrics['val']['bits_per_char']:.3f})"
    )
