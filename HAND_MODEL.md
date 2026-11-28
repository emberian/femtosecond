# A language model for a pencil and one card

The exact paper model reaches **6.67 perplexity** on 8,038 held-out next-token targets. Its continuous twin scores **6.66** and the train-only bigram **12.30**. Across ten prompts, paper and float choose the same token at **181 of 185 positions**.

A participant receives eight sign rows and one column of signed two-digit inputs. A plus means add the input, a minus means subtract it, and a dot means skip it. The eight row totals go back unrounded, along with their column sum. An intake clerk checks this column against a private sketch of the assigned weights. Subsequent participants use the same 199-entry card for attention, the feed-forward gate, and intake. The checkpoint includes every learned digit and sign needed to run the predictor. [Checkpoint](examples/hand_stories_model.json) · [Printable packet](examples/hand_worksheets/) · [Exact operators and desk](src/hand_model.rs)

## From a token to 512 scores

The residual stream has 64 signed digits in the range −99 through 99. The embedding table supplies the first 64 by token ID. Each of the four layers has a single 8-channel attention head, a 32-channel gated feed-forward path, and a causal convolution that routes channels by delays of 1, 2, 4 and 8 tokens in successive layers. The narrow attention span gives a fixed upper bound on both a person's work and the decoding cache.

Let $R_e(v)$ round the magnitude to the nearest multiple of $10^e$, drop $e$ digits, then restore the sign. A half rounds away from zero. Let $C$ clip to $[-99,99]$. At layer $l$ with delay $d=2^l$, the equations for one position are as follows.

1. Form $u_t$ from the first 24 coordinates of $x_{t-d}$ and the last 40 of $x_t$. A missing delayed input contributes zeros. This fixed two-tap convolution costs copying. An $88\times64$ ternary projection, followed by componentwise $C(R_1(Wu_t))$, produces $q,k,v,h_1,h_3$ in groups of 8, 8, 8, 32 and 32.
2. Attend to the present and the position $d$ steps back. If the delayed key exists, compute $p=\operatorname{clip}_{[1,99]}(50+R_2(q_t^T k_{t-d}-q_t^T k_t)-d)$. The distance penalty is unit-slope ALiBi in the shifted score units. The past receives $p$ cents and the present receives $100-p$. Each mixed value is $R_2(pv_{t-d}+(100-p)v_t)$. At the left boundary simply copy $v_t$. Both coefficients of a real mixture fit on the card, and their sum is exactly 100.
3. In parallel, compute each gate output $C(R_1(\operatorname{clip}_{[0,99]}(24+h_1)\,h_3))$. The constant 24 gives an open path for the signed value near the origin. Concatenate the eight attention values and the 32 gate values. A $64\times40$ ternary matrix combines the attention output projection and the FFN down-projection. Form $z=x_t+R_1(W_{out}\,[v_{mix},g])$.
4. Split $z$ into groups of eight. Sum $S=\sum|z_i|$ and select the first of $400,4000,40000,400000,4000000,40000000$ at least as large as $S$. Its zero-based index is $e$. Strike $e$ digits from each **unrounded** magnitude, restore the sign, and clip to 99. Intake recomputes $S$ from the issued operands and checks $S\le T_e$ and either $e=0$ or $S>T_{e-1}$. Monotonic thresholds make these comparisons sufficient to establish minimality.

The head sums the final 64 digits against each ternary vocabulary row, then adds a signed integer bias. The result is a logit in hundredths. Greedy decoding compares the integers, breaking ties toward the larger token ID as in the repository fidelity experiment. Cross-entropy uses a floating log partition in the measurement program. The next token on paper needs only the winning logit.

### Integer ranges and the postcard

| Quantity | Maximum magnitude from the input bounds |
|---|---:|
| Convolution input, scaled projection, gate input, cached key/value | 99 |
| Raw input or head projection | 6,336 |
| Quarter-square card address / largest entry | 198 / 9,801 |
| Eight-channel dot / difference of two dots | 78,408 / 156,816 |
| Cent-weighted sum before striking two digits | 9,900 |
| Gate product before striking one digit | 9,801 |
| Down-projection / rounded correction / residual | 3,960 / 396 / 495 |
| Group magnitude sum | 3,960 |
| Eight-row column total of a 64-column tile | 50,688 |
| Absolute biased logit, for any admitted 16-bit bias | 39,104 |

For $Q(n)=\lfloor n^2/4\rfloor$, $a+b$ and $a-b$ have the same parity. Their squares have equal residues modulo four, so subtracting the two card entries cancels both discarded fractions and yields $ab$ exactly. The card can itself be printed from $Q(0)=Q(1)=0$ and successive increments $1,1,2,2,3,3,\ldots$. The tests check every signed pair, all 39,601 of them, and read all 199 entries back from the printed card. [Reference card](examples/hand_worksheets/reference-card.md)

### A single-column return at intake

Seal a fresh 32-byte desk key and publish its commitment before issuing the weights. The digest binds the key and the complete checkpoint. A keyed stream produces an independent sign for each of eight rows in each band. Preparing $s=W^T u$ uses signed unit updates once per band. Keep $s$ and $u$ private until the epoch closes. Reopening with the same model and key reproduces both the digest and the cards.

For a submitted column $z$, check its eight integer ranges, cross-foot the column, and compare $u^Tz$ with $s^Tx$ over the integers. Each coefficient of $s$ lies in $[-8,8]$, so the same quarter-square card handles the input side. The output side uses signed addition even when a raw total has four digits. One check costs exactly $4k+16$ adds/subtracts and $2k$ postcard reads for width $k$, including accumulation from zero. Preparing the coefficients costs one signed update per live matrix entry. Hashing, printing, and opening the electronic commitment belong to setup. A paper desk can hold the precomputed cards.

A changed return can preserve the column sum. For any fixed nonzero error vector, condition on all probe signs except one at a changed coordinate. At most one of its two signs accepts, so a private probe misses with probability at most one half. Multiple independently prepared desks can repeat the test. The bound assumes the submission is fixed before disclosure. Freeze jointly tested returns before giving feedback, and retire the key after a rejection. The public example key serves reproducible replay. The clerk checks nonlinear sheets exactly, including the exponent bracket. There is no field wraparound or quotient witness.

## Training and comparison

The corpus was sampled from the existing 512-token stories260K teacher at temperature 0.65. Each lane starts at BOS, stores rotated keys and unrotated values, samples with SplitMix64, and resets at a story delimiter or the 384-token cap. A sampled BOS delimiter maps to EOS. A capped prefix retains its actual last token. GQA, RoPE, RMSNorm and softmax apply only when synthesizing the teacher data. The training split uses seed 0x31d57607 and the validation split uses 0xcb879e24. A whole-story equality check removes duplicates within and across splits. Independent streams can share short phrases such as “Once upon a time.” The compact corpus JSON has SHA-256 `a6d9bd1ce105e0bc81d38d6d81fb8bb74e320be4c55d034330a4df6c42682658`.

The unigram adds 0.1 counts per vocabulary item. The bigram interpolates each outgoing row with eight pseudo-observations from that unigram. Each predictor scores the same target after every real input, including the first prediction after BOS and any observed EOS. State resets at every story boundary. The validation set contains 15 terminated stories and nine capped prefixes.

For initialization, fit the train-only bigram log odds with a rank-64 vocabulary basis using five orthogonal iterations. Quantize the head and solve a weighted ridge regression for each input embedding against those actual signs. The output bias starts at the log unigram probability. The deployed model retains the embedding, bias and projection parameters. There is no count-table lookup at inference.

Each AdamW step freezes the embedding digits, bias hundredths and projection signs. For each matrix the signs are $\operatorname{clip}(\operatorname{round}(W/\gamma),-1,1)$, with $\gamma$ the matrix mean absolute latent weight (floor $10^{-5}$). Backpropagation treats rounding as the identity, holds $\gamma$ fixed and uses $1/\gamma$ for the weight surrogate. Odd steps run the continuous activation twin. Even steps use the worksheet's hard rounding and exact threshold selection, with a straight-through derivative for digit rounding. Gradients propagate through both sources of each value mixture, both query-key scores, both gate arms, the residuals, and the delayed convolution routes.

The twin shares the frozen digits, biases and ternary signs with the paper model. Fixed shifts retain fractional digits. At each DecNorm threshold it joins adjacent decade gains with a cubic smoothstep from 98% to 102% of that threshold, differentiating through the magnitude sum inside the band. Clipping and the rectified gate are piecewise differentiable. The distinction between the two forward passes is activation arithmetic. The latent AdamW weights are needed only during fitting.

The training sampler draws 12 windows of up to 48 next-token targets per step, with random anchors distributed uniformly over training targets. Six Rayon jobs compute per-pair gradients using a pure-Rust matrix kernel. The optimizer reduces them in batch order, divides by the number of targets, clips each gradient to ±1, and uses learning rate 0.012, betas 0.9 and 0.999, epsilon $10^{-8}$ and decoupled decay 0.01. Embedding latents are in units of 20 worksheet digits. Bias latents are in logit units. [Training and measurement source](src/bin/train_hand_model.rs)

The checkpoint contains **98,816 learned parameters**. Of its 65,536 projection slots, 37,183 are nonzero (56.74%). There are also 32,768 stored embedding digits and 512 bias values. The nine sign strings use one ASCII byte per ternary slot. The entire JSON is 148,753 bytes, SHA-256 `15c22e8755bf0c318b915043361b1d3c04c3ede6666e2975bddb366e64702450`.

## Held-out results

| Predictor | NLL (nats) | Perplexity |
|---|---:|---:|
| Uniform | 6.23832 | 512.00 |
| Smoothed unigram | 4.80969 | 122.69 |
| Interpolated bigram | 2.50987 | 12.30 |
| Float twin | 1.89611 | 6.66 |
| Hand worksheets | 1.89807 | 6.67 |

The fit used 169,792 targets in 522 training stories. **1,349 AdamW steps took 83.01 seconds**, including initialization and a held-out initialization probe, for 777,024 target presentations. Corpus generation was a separate 128.10-second run. The worksheet lowers held-out NLL by 0.61180 nats per token versus the interpolated bigram. Moving from continuous activations to paper adds 0.00196 nats.

### Prompt fidelity

Each prompt is encoded as written with BOS. Top-1 and top-5 count all positions, including BOS and the last prompt token. Pearson compares all 512 logits at the final position and the suite value averages the ten correlations. Each model feeds back its own predictions for six tokens. A visible ↵ denotes a newline byte token. The fourth and seventh prompts are the two cases in which the continuations diverge.

| Prompt | Top-1 hits | Top-5 shared | Final Pearson r |
|---|---:|---:|---:|
| Once upon a time, there was a little girl named Lily. | 18/18 | 87/90 | 0.992783 |
| Ben lost his red kite. | 12/12 | 57/60 | 0.999977 |
| Why is the moon so bright? | 17/17 | 84/85 | 0.999977 |
| A small fox hid under the bed. | 16/17 | 80/85 | 0.999970 |
| Mum said, "Please share your cake." | 21/22 | 102/110 | 0.999982 |
| It was raining when Sam woke up. | 18/18 | 86/90 | 0.999972 |
| The toy boat began to sink. | 16/16 | 76/80 | 0.999972 |
| One, two, three! Mia jumped. | 22/23 | 112/115 | 0.999963 |
| At night the old tree could talk. | 19/20 | 95/100 | 0.999980 |
| Tom felt sad about his broken cup. | 22/22 | 109/110 | 0.999979 |
| **Pooled** | 181/185 | 888/925 | 0.999256 |

| Prompt | Float, six greedy tokens | Hand, six greedy tokens |
|---:|---|---|
| 1 | ` She loved to play with` | ` She loved to play with` |
| 2 | ` She put the bo` | ` She put the bo` |
| 3 | `"↵Lily said,` | `"↵Lily said,` |
| 4 | `"↵Lily was happy` | ` She put the bo` |
| 5 | `↵Lily said, "` | `↵Lily said, "` |
| 6 | ` Lily was very happy to be` | ` Lily was very happy to be` |
| 7 | ` She said, "It` | ` She put the bo` |
| 8 | `"↵Lily said,` | `"↵Lily said,` |
| 9 | `"↵Lily said,` | `"↵Lily said,` |
| 10 | `"↵Lily was happy` | `"↵Lily was happy` |

At 100 greedy tokens from BOS, the checkpoint produces legible local sentences and then enters a loop. This is the complete decode, ending at the token limit.

> Once upon a time, there was a little girl named Lily. She loved to play with her toys and carter. Lily was very happy to have her mom. She loved to play with her toys and carter. Lily was very happy to have her mom. She loved to play with her toys and carter. Lily was very happy to have her mom. She loved to play with her

## Pencil work per token

An add/subtract is one signed accumulator update starting from zero, a scalar sum/difference, or the half-unit addition for rounded digit strikes. A postcard product takes **three** such operations and **two** table reads. Reads below count the quarter-square and threshold tables. The embedding is one separately addressed row of 64 digits. Sign selection, clipping, comparisons, operand fetches, copying a row total at column width one, and handing over a sheet are separate from arithmetic. One decimal shift strikes one or more digits on a scalar. Across every row, worker and clerk each use **0 multiplications, 0 arbitrary divisions and 0 square roots**.

| Position | Sheets | Worker adds | Card reads | Shifts | Clerk adds | Card reads | Shifts |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 300 | 40575 | 288 | 736 | 37280 | 16672 | 736 |
| 1 | 300 | 40708 | 352 | 745 | 37413 | 16736 | 745 |
| 2 | 300 | 40841 | 417 | 762 | 37546 | 16801 | 762 |
| 4 | 300 | 40974 | 480 | 763 | 37679 | 16864 | 763 |
| 8 | 300 | 41107 | 544 | 772 | 37812 | 16928 | 772 |

These are actual positions in the Lily prompt. For any token of this checkpoint, let $H$ count layers with a populated delayed slot, and $G$ count the eight-coordinate groups that select exponent 1. The group bound above rules out higher exponents. Worker cost is $40{,}575+133H$ adds/subtracts, $288+64H+G$ card reads, and $736+9H+8G$ decimal shifts. Clerk cost is $37{,}280+133H$ adds/subtracts, $16{,}672+64H+G$ reads, and the same shifts. A normalizer that checks both sides of a nonzero exponent accounts for the extra read. The clerk saves addition work but spends many more card reads.

For example, at BOS the worker visits 37,183 live projection signs and cross-foots 140 eight-row bands (1,120 updates). The remaining 2,272 adds/subtracts come from scaling, gating, residual normalization and biased readout. Each populated attention layer adds two eight-entry dots and eight two-term value mixtures. The 32 postcard products account for its 64 extra reads. The decoding cache holds 600 digits at steady state, comprising 24 delayed convolution channels and eight key and eight value channels per slot.

### Sequential worksheet barriers

With cached history and parallel desks, each layer has five physical handoffs. The 11 input projection bands run together, followed by 11 scaling bands. One attention sheet and four gate sheets can then run concurrently. Eight output-projection bands precede eight residual/DecNorm sheets. The classifier adds 64 sign bands and 64 bias sheets in two rounds. This gives **300 sheets and 22 sequential rounds** for a token. At the left boundary the attention sheet copies its input. Greedy winner selection, embedding distribution, key preparation, and transport are outside the round counts on both sides.

The existing stories260K worksheet schedule takes **63 rounds** under its gather convention, or 94 with pairwise partial-sum reduction. It uses 8-by-16 projection tiles. Its five layers take 12 rounds each and its final norm, classifier tiles and gather take three. The hand model gives a desk all 40 or 64 input columns for eight output rows, and runs attention and the gate in parallel. These are different assignments with different per-sheet work. At column width one, stories260K executes **263,168 scalar multiplications in the projection tiles alone** per token, including their padding. At position 8 it also evaluates 11 integer square roots, 360 softmax probability divisions and 860 variable-divisor SiLU rescalings. The older projection sketch uses 24 multiplications per 8-by-16 tile at intake. These counts compare the operations that disappear. Wall-clock speed for people would require timed paper sessions. [Existing schedule and tile ledger](examples/fidelity_and_critical_path.md)

## Replay

Place the teacher and tokenizer beside the project, or supply their locations with the CLI flags. The first command generates the corpus. To replay the published fit, use the recorded step count, with the time ceiling acting as a guard on a slower run. The checkpoint and regenerated samples suffice for sheet inspection. Only corpus generation needs the teacher.

```sh
export RAYON_NUM_THREADS=6
cargo run --release --locked --bin train_hand_model -- corpus
cargo run --release --locked --bin train_hand_model -- train --steps 1349 --seconds 85
cargo run --release --locked --bin train_hand_model -- measure
cargo test --release --locked
```

The packet shows one band from every stage at zero-based position 8 of the Lily prompt. All 300 sheets at that position go through text render, parse, and intake in the fidelity run. To fill or verify the included DecNorm form, use the following commands. The sheet command first reconstructs the assigned inputs from the frozen model and prompt. Use `--stage in --clerk-card` to print the corresponding left-sketch coefficients, and `--desk-key` to select a private epoch for live intake.

```sh
cargo run --release --locked --bin train_hand_model -- sheet
cargo run --release --locked --bin train_hand_model -- sheet \
  --submission examples/hand_worksheets/norm-completed.md
```
