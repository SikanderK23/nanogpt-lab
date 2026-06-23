# nanoGPT Lab

A small GPT language model I wrote from scratch in PyTorch to actually understand how these models work, instead of just importing one. It is a decoder only transformer, the same family as GPT, trained on character level Shakespeare.

The point of the repo is one clean experiment. Does RoPE (rotary position embeddings, the position method used in models like Llama) actually beat the older learned position embeddings if everything else is held identical? So I built both, trained them the same way, and measured.

## What is in here

- `model.py` the GPT itself: causal self attention, grouped query attention, residual blocks, and a single flag that swaps learned positions for RoPE.
- `data.py` loads character level Tiny Shakespeare (downloads it, or falls back offline).
- `train.py` the training loop: cosine learning rate with warmup, gradient clipping, periodic eval, logging.
- `eval.py` computes loss, perplexity and bits per character.
- `run_ablation.py` trains the learned baseline and the RoPE version under identical settings and prints a comparison.
- `sample.py` generates text from a trained model.
- `runs/` the saved results for both variants.
- `ABLATION_RESULTS.md` the numbers and a sample of what the model writes.

## Run it

    pip install -r requirements.txt
    python run_ablation.py --max_iters 2000
    python sample.py --ckpt runs/rope/ckpt.pt --prompt "ROMEO:" --tokens 300

## The result

Training the full 3.2M parameter model on both variants under identical settings, RoPE came out ahead on every metric. On a short run it cut validation perplexity by about 6 percent versus learned positions, with lower loss and bits per character too. That fits the theory: RoPE puts the relative distance between tokens straight into the attention calculation, so it tends to generalise better than a fixed lookup table of positions. Full numbers are in ABLATION_RESULTS.md.
