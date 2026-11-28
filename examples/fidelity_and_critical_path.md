# Checkpoint fidelity and the worksheet critical path

On these ten prompts, decimal worksheets matched FP32's next-token choice at **184 of 185** positions for stories260K and **101 of 103** for stories15M. Independent greedy generation agreed on six successive tokens for 10/10 and 7/10 prompts, respectively. Full-prefix decimal replay reproduced every vocabulary logit returned by incremental decoding in both runs.

## Reproduce the measurement

Place each llama2.c checkpoint and its matching tokenizer in the current directory, or pass their locations as flags. The program prints Markdown to standard output. The optional sample directory receives four blank forms, their completed copies and the reference card.

```sh
cargo run --locked --release --bin measure_fidelity -- \
  --model stories260K.bin --tokenizer tok512.bin \
  --sample-dir examples/sample_worksheets

cargo run --locked --release --bin measure_fidelity -- \
  --model stories15M.bin --tokenizer tokenizer.bin
```

The sample packet uses Layer 0 of the first two tokens of the Lily prompt, including BOS. It contains the first Q projection tile, the first attention norm row, attention head 0 with a two-entry causal row, and the final 24-element gate tile. Use the back card for the exp digits on both attention and gate sheets. [Printable worksheets and postcard](sample_worksheets/)

## Reading the tables

- Each prompt is encoded as written, with BOS, using the repository's tokenizer. Teacher forcing scores the prediction after every token, including BOS and the last prompt token. Both normal forward paths run on the pretrained weights. The worksheet path quantizes once to milli-units and uses `AllPositions`.
- Top-1 counts identical token IDs. Top-5 counts the size of the intersection of the two five-token sets at each position. Larger token IDs break equal-logit ties in both paths. The FP32 interface returns only the last logit vector, so the program also calls it on shorter prefixes to measure all-position top-5 overlap. Rates pool positions across prompts.
- Pearson $r$ compares the two full vocabulary vectors at the last prompt position. Its suite value is the arithmetic mean of ten correlations. Raw decimal classifier accumulators are proportional to real logits, so division by $10^6$ leaves $r$ unchanged.
- Peak projection is the maximum absolute **complete, unrounded dot product** across Q/K/V/O, W1/W3/W2 and every classifier row. Peak QK or PV is the corresponding maximum over all causal attention dots and value mixtures, recovered exactly from the quotient and remainder witnesses. The first table covers prefill. The continuation table includes subsequent decode steps. These are empirical maxima for completed inner products. Sheet partials, intermediate running sums, RMS square sums and wider verifier products have different bounds.
- Each model consumes its own predictions, starting with the final prefill argmax, for up to six tokens or EOS. Token IDs preserve spaces, byte tokens and unfinished words. Each decimal token after the first prediction requires one cached step, including secret-sketch intake on every projection. A separate all-position worksheet pass consumes the resulting prefix and checks **all** generated-position logits for equality. Fixed test seeds make honest arithmetic reproducible. Live intake requires private sketch keys or a post-close public beacon. [Measurement source](../src/bin/measure_fidelity.rs)

## stories260K

Checkpoint SHA-256 `b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696`. Tokenizer SHA-256 `037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312`.

| Prompt | Top-1 hits / T | Top-5 shared / 5T | Final Pearson r | Peak projection | Peak QK or PV |
|---|---:|---:|---:|---:|---:|
| Once upon a time, there was a little girl named Lily. | 18/18 | 90/90 | 0.99999039 | 33941845 | 206387301 |
| Ben lost his red kite. | 12/12 | 59/60 | 0.99999325 | 33446908 | 106679574 |
| Why is the moon so bright? | 16/17 | 85/85 | 0.99999850 | 34913612 | 134661071 |
| A small fox hid under the bed. | 17/17 | 85/85 | 0.99999511 | 33990660 | 135325645 |
| Mum said, "Please share your cake." | 22/22 | 109/110 | 0.99999539 | 32917216 | 215742351 |
| It was raining when Sam woke up. | 18/18 | 86/90 | 0.99999354 | 31280937 | 170798985 |
| The toy boat began to sink. | 16/16 | 79/80 | 0.99999570 | 36502052 | 150580957 |
| One, two, three! Mia jumped. | 23/23 | 113/115 | 0.99998952 | 33133110 | 301158901 |
| At night the old tree could talk. | 20/20 | 100/100 | 0.99999469 | 35229844 | 193604198 |
| Tom felt sad about his broken cup. | 22/22 | 108/110 | 0.99999718 | 33907570 | 218139822 |
| **Suite** | **184/185 (99.46%)** | **914/925 (98.81%)** | **0.99999433** | **36502052** | **301158901** |

| Prompt | FP32 continuation | Worksheet continuation | FP32 token IDs | Worksheet token IDs | Run peak projection | Run peak QK or PV |
|---:|---|---|---|---|---:|---:|
| 1 | ` She loved to play ` | ` She loved to play ` | [338, 401, 396, 267, 337, 410] | [338, 401, 396, 267, 337, 410] | 33941845 | 206387301 |
| 2 | ` He liked to play with` | ` He liked to play with` | [346, 397, 355, 267, 337, 335] | [346, 397, 355, 267, 337, 335] | 33446908 | 114877277 |
| 3 | ` Anna,` | ` Anna,` | [410, 447, 416, 416, 412, 432] | [410, 447, 416, 416, 412, 432] | 34913612 | 242337014 |
| 4 | ` He liked to se` | ` He liked to se` | [346, 397, 355, 267, 262, 411] | [346, 397, 355, 267, 262, 411] | 33990660 | 212993391 |
| 5 | ` <0x0A>Mum said` | ` <0x0A>Mum said` | [410, 13, 446, 425, 423, 336] | [410, 13, 446, 425, 423, 336] | 32917216 | 284520716 |
| 6 | ` He was very exc` | ` He was very exc` | [346, 286, 399, 344, 444, 429] | [346, 286, 399, 344, 444, 429] | 31280937 | 186973353 |
| 7 | ` He likes to s` | ` He likes to s` | [346, 397, 354, 419, 267, 262] | [346, 397, 354, 419, 267, 262] | 36502052 | 180175577 |
| 8 | ` She was very happy. She` | ` She was very happy. She` | [338, 286, 399, 393, 426, 338] | [338, 286, 399, 393, 426, 338] | 33133110 | 301158901 |
| 9 | ` Anna and` | ` Anna and` | [410, 447, 416, 416, 412, 269] | [410, 447, 416, 416, 412, 269] | 35229844 | 255157488 |
| 10 | ` He wanted to se` | ` He wanted to se` | [346, 391, 266, 267, 262, 411] | [346, 391, 266, 267, 262, 411] | 33907570 | 218139822 |

Run maxima including decode: 36502052 for projections and 301158901 for QK or PV. All generated-position worksheet logit vectors matched full-prefix replay exactly.

Identical continuations 10/10. Aligned generated token matches 60/60.

## stories15M

Checkpoint SHA-256 `cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a`. Tokenizer SHA-256 `50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361`.

| Prompt | Top-1 hits / T | Top-5 shared / 5T | Final Pearson r | Peak projection | Peak QK or PV |
|---|---:|---:|---:|---:|---:|
| Once upon a time, there was a little girl named Lily. | 15/15 | 73/75 | 0.99988140 | 20653793 | 75905309 |
| Ben lost his red kite. | 8/8 | 39/40 | 0.99956114 | 20854262 | 76532537 |
| Why is the moon so bright? | 7/8 | 37/40 | 0.99693570 | 14073691 | 78820628 |
| A small fox hid under the bed. | 10/10 | 49/50 | 0.99951268 | 17555554 | 74487442 |
| Mum said, "Please share your cake." | 12/12 | 58/60 | 0.99970385 | 17817081 | 77153917 |
| It was raining when Sam woke up. | 10/11 | 51/55 | 0.99937716 | 20243957 | 84617473 |
| The toy boat began to sink. | 9/9 | 44/45 | 0.99875040 | 14254613 | 83621215 |
| One, two, three! Mia jumped. | 12/12 | 59/60 | 0.99941514 | 21424410 | 73652017 |
| At night the old tree could talk. | 9/9 | 40/45 | 0.99890776 | 15252541 | 83142462 |
| Tom felt sad about his broken cup. | 9/9 | 45/45 | 0.99902881 | 16798823 | 76999133 |
| **Suite** | **101/103 (98.06%)** | **495/515 (96.12%)** | **0.99910741** | **21424410** | **84617473** |

| Prompt | FP32 continuation | Worksheet continuation | FP32 token IDs | Worksheet token IDs | Run peak projection | Run peak QK or PV |
|---:|---|---|---|---|---:|---:|
| 1 | ` She loved to play outside in` | ` She loved to play outside in` | [2296, 18012, 304, 1708, 5377, 297] | [2296, 18012, 304, 1708, 5377, 297] | 20817969 | 75905309 |
| 2 | ` He loved his kite very` | ` He loved his kite very` | [940, 18012, 670, 413, 568, 1407] | [940, 18012, 670, 413, 568, 1407] | 23509531 | 83881817 |
| 3 | ` It shines so bright!"` | ` It shines so bright!"` | [739, 528, 1475, 577, 11785, 3850] | [739, 528, 1475, 577, 11785, 3850] | 21512267 | 88202779 |
| 4 | ` He was very quiet and he` | ` He was very quiet and did` | [940, 471, 1407, 11813, 322, 540] | [940, 471, 1407, 11813, 322, 1258] | 17555554 | 74487442 |
| 5 | `<0x0A>The little boy was so` | `<0x0A>The little girl was so` | [13, 1576, 2217, 8023, 471, 577] | [13, 1576, 2217, 7826, 471, 577] | 17817081 | 77153917 |
| 6 | ` He was feeling very miserable` | ` He was feeling very miserable` | [940, 471, 11223, 1407, 27788, 519] | [940, 471, 11223, 1407, 27788, 519] | 20243957 | 84617473 |
| 7 | ` It was so small and sh` | ` It was so small and sh` | [739, 471, 577, 2319, 322, 528] | [739, 471, 577, 2319, 322, 528] | 14254613 | 83621215 |
| 8 | ` She was so happy. She` | ` She was so happy. She` | [2296, 471, 577, 9796, 29889, 2296] | [2296, 471, 577, 9796, 29889, 2296] | 21424410 | 73652017 |
| 9 | ` It said, "I am` | ` It said, "Hello,` | [739, 1497, 29892, 376, 29902, 626] | [739, 1497, 29892, 376, 10994, 29892] | 17097655 | 83142462 |
| 10 | ` He had used it to make` | ` He had used it to make` | [940, 750, 1304, 372, 304, 1207] | [940, 750, 1304, 372, 304, 1207] | 16798823 | 76999133 |

Run maxima including decode: 23509531 for projections and 88202779 for QK or PV. All generated-position worksheet logit vectors matched full-prefix replay exactly.

Identical continuations 7/10. Aligned generated token matches 56/60.

## Sequential barriers

A round ends when a downstream worksheet can receive its operands. Independent workers have unlimited parallelism. Intake happens at hand-in, each parallel head sheet includes its RoPE, scores, postcard, divisions and mix, and a reducer adds all $K$-tile partials for one cell before rounding. The corresponding residual addition fits on that reducer. This defines a worksheet-level dependency depth. Elapsed time also depends on sheet duration, transport, staffing and retries.

| Round within layer | Sheets that run concurrently | What becomes available |
|---:|---|---|
| 1 | Attention RMSNorm, all active positions | Inputs to Q, K and V |
| 2 | Q, K and V projection tiles | Partial dot products |
| 3 | Q, K and V reductions and rescalings | Head inputs |
| 4 | All causal attention head sheets | Concatenated attention outputs |
| 5 | O projection tiles | Partial attention output projection |
| 6 | O reductions, rescaling and first residual | Residual stream for FFN norm |
| 7 | FFN RMSNorm | Inputs for W1 and W3 |
| 8 | W1 and W3 projection tiles | Partial gate inputs |
| 9 | W1 and W3 reductions and rescalings | Paired gate inputs |
| 10 | SwiGLU blocks | Gated hidden vector |
| 11 | W2 projection tiles | Partial FFN output |
| 12 | W2 reductions, rescaling and second residual | Next layer input |

Final RMSNorm, classifier tiles and classifier reduction add **three** rounds. Under this convention both prefill and one cached step take $12L+3$ rounds. Choosing all positions or just the final classifier position changes work and width. It preserves depth on these checkpoints.

A different paper assignment gives each reducer at most **two** incoming partials per round, with byes for odd counts. Put $g(n)=\lceil\log_2\lceil n/16\rceil\rceil$. Three projection groups reduce over $d$ and W2 reduces over $h$, giving $8+3g(d)+g(h)$ rounds per layer. The head adds $2+g(d)$. Rounding and residuals remain local to the last reducer.

| Checkpoint | K tiles over $d$ / $h$ | Gather, per layer / pass | Binary reductions, per layer / pass | Six generated tokens, gather rounds including prefill |
|---|---:|---:|---:|---:|
| stories260K | 4 / 11 | 12 / **63** | 18 / **94** | 378 |
| stories15M | 18 / 48 | 12 / **75** | 29 / **181** | 450 |

## Worker and clerk arithmetic per weight tile

Each entry is **multiplications / binary additions** for the core identity on $r=8,k=16$. Blanch entries average a whole clean batch of full-width sheets sharing the same weight block. All coefficients are charged one multiplication even if a die happens to show one. An accumulator's initial zero is free. No column probe is layered on top of the Blanch check.

| Method | Prefill $c=8$ | Decode $c=1$ | Paid once |
|---|---:|---:|---|
| Worker $AB$ | 1,024 / 960 | 128 / 120 | — |
| Per-sheet Freivalds | 320 / 288 | 152 / 120 | — |
| Blanch, 8 sheets | 320 / 288 | 40 / 36 | — |
| Blanch, 16 sheets | 256 / 240 | 32 / 30 | — |
| Committed weight sketch | 192 / 176 | 24 / 22 | 128 / 112 per block per epoch |

The worker uses $rkc$ multiplies and $rc(k-1)$ adds. Freivalds uses $rk+c(k+r)$ multiplies and $r(k-1)+(k+r)(c-1)$ adds. A clean Blanch batch of $M>1$ uses $c(k+r)+rkc/M$ multiplies and $[(M-1)c(k+r)+rc(k-1)]/M$ adds per sheet. The sketch uses $c(k+r)$ multiplies and $c(k+r-2)$ adds. If the assignment requires returned row and column sums, add $r(c-1)+c(r-1)$ binary additions per sheet on each side for forming and checking them (112 at prefill, 7 at decode). Hand-computed comparison against preprinted input marginals is a separate optional worker self-check. None of these table entries includes hashes, packet assembly, rescaling or setup amortization.

For independent detectable errors at 1% per sheet, bisection raises mean clerk multiplications at $M=8,16$ to **402.73, 386.26** at prefill and **50.34, 48.28** at decode. Correlated errors and cancelling errors require the more general tree formula. [Intake derivation and leakage analysis](../INTAKE.md)
