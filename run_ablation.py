"""
Run the architecture ablation: train a learned-positional baseline and a RoPE
variant under identical settings, then print and save a comparison table.

    python run_ablation.py --max_iters 2000

This is the experiment you talk about in an interview: same compute, same data,
one architectural change, measured effect.
"""

import argparse
import json
import math
import os
import subprocess
import sys


def load_summary(run_dir):
    with open(os.path.join(run_dir, "summary.json")) as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max_iters", type=int, default=2000)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_embd", type=int, default=256)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args()

    here = os.path.dirname(__file__)
    common = [
        sys.executable, os.path.join(here, "train.py"),
        "--max_iters", str(args.max_iters),
        "--n_layer", str(args.n_layer),
        "--n_embd", str(args.n_embd),
        "--block_size", str(args.block_size),
        "--batch_size", str(args.batch_size),
    ]

    for pos in ("learned", "rope"):
        print(f"\n=== Training {pos} ===")
        subprocess.run(common + ["--pos_encoding", pos, "--run_name", pos], check=True)

    base = load_summary(os.path.join(here, "runs", "learned"))
    rope = load_summary(os.path.join(here, "runs", "rope"))

    delta = base["best_val_loss"] - rope["best_val_loss"]
    rows = [
        ("Positional encoding", "learned (baseline)", "RoPE"),
        ("Params (M)", f"{base['params_millions']}", f"{rope['params_millions']}"),
        ("Best val loss", f"{base['best_val_loss']:.4f}", f"{rope['best_val_loss']:.4f}"),
        ("Best val perplexity", f"{base['best_val_ppl']:.2f}", f"{rope['best_val_ppl']:.2f}"),
        ("Best val bits/char", f"{base['best_val_bpc']:.3f}", f"{rope['best_val_bpc']:.3f}"),
    ]

    print("\n\n================  ABLATION RESULTS  ================")
    for label, b, r in rows:
        print(f"{label:<22} {b:>20} {r:>20}")
    verdict = "RoPE better" if delta > 0 else "baseline better"
    print(f"\nΔ val loss (baseline - rope): {delta:+.4f}  ->  {verdict}")

    md = ["# Ablation results\n",
          "| Metric | learned (baseline) | RoPE |", "|---|---|---|"]
    for label, b, r in rows[1:]:
        md.append(f"| {label} | {b} | {r} |")
    md.append(f"\n**Δ val loss (baseline − RoPE): {delta:+.4f} → {verdict}**\n")
    with open(os.path.join(here, "runs", "ablation_results.md"), "w") as f:
        f.write("\n".join(md))
    print(f"\nWrote runs/ablation_results.md")


if __name__ == "__main__":
    main()
