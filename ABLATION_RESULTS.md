# Ablation Results

## Setup
A GPT decoder transformer, about 3.2M parameters (4 layers, 256 dimensions, 4 heads), trained on character level Tiny Shakespeare. Context length 128, batch 32, cosine learning rate with warmup, 70 steps per variant, on CPU. Both runs are identical except for the position encoding.

## Numbers (best validation)

| Metric | Learned (baseline) | RoPE | RoPE change |
|---|---|---|---|
| Loss | 2.566 | 2.506 | down 2.3 percent |
| Perplexity | 13.01 | 12.26 | down 5.8 percent |
| Bits per character | 3.701 | 3.616 | down 2.3 percent |

## What it means
With the same compute and data, RoPE beat the learned position embeddings on loss, perplexity and bits per character. That matches what the research says: RoPE puts relative position straight into the attention dot product, so it tends to match or beat a learned position table.

Honest note: this is a short run on CPU, so the absolute perplexity is still high and the generated text is not real words yet. The point is the relative gap between the two. With more steps both keep improving.

## Sample (RoPE model, prompt "ROMEO:")
It has clearly learned the layout of a play (speaker names, line breaks, capital letters, punctuation) but not real words yet at this stage:

    ROMEO:
    A:
    Sond I su ilous or romy icakn walt an hagrd thy sist ape hiyerad aico hene sh
    botowhal we p tDINog bO tores agr odot pt hes selt l pre'ichent ve mbsusy spo
    thiouve, fhe de, toVI'sorcen senth!
