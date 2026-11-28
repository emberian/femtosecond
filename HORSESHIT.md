# HORSESHIT.md — What Was Horseshit, What Got Built, and What Still Is

An honest audit of what Wave 1 got wrong (including structural blind spots caught in external review), what Wave 2 replaced with real code and measurements, and what still does not hold water today.

---

## 1.Resolved in Wave 2

1. **~~Hand-rolled zero-dependency crypto (`sha256.rs`, `field.rs`, `pcs.rs`)~~ → Deleted (`6dd989d`)**:
   Replaced by upstream [`provekit-whir 0.2`](https://crates.io/crates/provekit-whir), [`provekit-spongefish 0.2`](https://crates.io/crates/provekit-spongefish), `ark-ff` / `ark-poly` / `ark-serialize` `0.6`, `blake3`, and `sha2`. See [`BACKEND.md`](BACKEND.md) for the exact evidence from `zkml-research/docs/VERDICTS.md`.
2. **~~One post-hoc machine proof after 339 years (`src/prover.rs` missing)~~ → Live incremental WHIR step certificates (`ACCUMULATOR.md`, `src/accumulator.rs`)**:
   `femtosecond commit-model`, `prove-run`, and `verify` now publish an atomically renamed, standalone verifiable prefix checkpoint after the embedding, after each layer, and after the classifier, dropping prior step Merkle witnesses and supporting prover restart from a 32-byte boundary root + activation snapshot (`37 ms` layer-1 verify, `184 ms` full `stories260K` verify matching all 512 worksheet logits).
3. **~~Freivalds collapses at $c = 1$ single-token decoding, and fidelity numbers lived in an untracked scratch file~~ → Sketched + Blanch intake & reproducible 10-prompt suite (`INTAKE.md`, `src/intake.rs`, `src/bin/measure_fidelity.rs`)**:
   At `8×16×1`, worker work is `128` multiplications and naive Freivalds is `152`. `src/intake.rs` implements Blanch cross-sheet batch bisection (`32`–`40` muls/sheet), committed left-hand weight sketches (`24` muls/sheet, $5.33\times$ saving at $c=1$), adaptive rejection leakage bounds, `KvCache` worksheet decoding verified against full-prefix replay, printable blank/completed sheets + parsers for all four Llama-2 worksheet types, and reproducible 10-prompt tables (`184/185` top-1 on `stories260K`, `101/103` on `stories15M`).
4. **~~Treating an unmodified 2023 GPU checkpoint as a virtue~~ → Co-designed zero-multiplication model trained from scratch (`HAND_MODEL.md`, `src/hand_model.rs`, `src/bin/train_hand_model.rs`)**:
   Trained a 4-layer, 98,816-parameter causal TinyStories model (`examples/hand_stories_model.json`) built for ternary addition, power-of-10 $L_1$ `DecNorm`, unit-slope ALiBi dilated attention, and one 199-entry quarter-square postcard (**`0` multiplications, `0` divisions, `0` square roots** for both worker and intake clerk, **`6.67`** held-out paper perplexity vs. **`6.66`** for its float twin and **`12.30`** for an interpolated bigram).
5. **~~No human ever touches the proof~~ → Machine-free paper interactive proof (`HUMAN_VERIFIER.md`, `src/human_ip.rs`)**:
   Implemented over $p = 999{,}983$ (`10^6 ≡ 17`) and $\mathbb{E} = \mathbb{F}_p[u]/(u^3 - u - 1)$ with physical d10 dice, streaming printed-book verification, printable verifier booklet, and blind cross-family adversarial audits (`Devin`, `Claude Opus 5.5`).

---

## 2. What Is Still Real Horseshit or Open Right Now

### 2.1 Zero Timed Human Paper Sessions
Every operation count in [`INTAKE.md`](INTAKE.md), [`HAND_MODEL.md`](HAND_MODEL.md), and [`HUMAN_VERIFIER.md`](HUMAN_VERIFIER.md) is an exact count of additions, multiplications, shifts, and table lookups—**not** a stopwatch measurement of an actual person with a pencil, erasure marks, page turns, and fatigue. As the blind framing report (`reviews/2026-11-28-gpt-6.2-astra-blind-framing.md` §3) notes, whether a clerk card saves real human wall-clock time depends on physical table-indexing speed (`< 5.31 s/action` break-even in its ternary discrete-log desk model). One timed trial of a real person completing `examples/hand_worksheets/in-blank.md` and `examples/sample_worksheets/matmul-blank.md` will replace every assumed seconds-per-op figure in this repo.

### 2.2 Custodial $\Theta(\text{trace})$ Packet on Llama-2 vs. Zero-Packet Top-Down GKR
On unmodified `stories260K` (`RMSNorm` reciprocal square root + variable-divisor `Softmax`), the Pass-1 paper interactive proof (`human_ip::run`) leaves quotients, remainders, and lookup outputs as custodial first-flight witness wires. As both `HUMAN_VERIFIER.md` and [`reviews/2026-11-28-devin-blind-human-ip-review.md`](reviews/2026-11-28-devin-blind-human-ip-review.md) prove, any commitment-free protocol over unencoded existential witness wires has an unconditional $\Omega(\text{trace})$ verifier-read lower bound (`~80k` integers at $T = 2$). Achieving **zero-packet** $|W| + O(|x| + |y|) + \operatorname{polylog}$ verifier cost without cryptography requires top-down GKR over a **deterministic** layered circuit $C(W, x) = y$ (where `HandModel`'s division-free, sqrt-free design shines) or a physical low-degree-extended paper PCP.

### 2.3 Prefix Growth in `provekit-whir` vs. True Recursive IVC Compression
`StepAccumulator` (`src/accumulator.rs`) gives a genuine, weight-free public certificate after every layer (`37 ms`–`184 ms` verify) and drops earlier Merkle witnesses from prover RAM, **but** the checkpoint appends one `StepProof` per completed layer (~820 KB/layer on `stories260K`) and re-settles the accumulated static-weight linear forms at each snapshot rather than recursively verifying a prior WHIR verifier inside a SNARK circuit. Over 5–80 layers of a single forward pass that linear prefix is small (a few megabytes); across millions of autoregressive tokens over centuries it would grow linearly unless periodically folded through a recursive circuit or checkpointed at model/cache boundaries.

### 2.4 Scale of the Co-Designed Hand Model (`98.8K` Params, `512` Vocab)
`examples/hand_stories_model.json` proves the arithmetic thesis end-to-end—real AdamW + STE QAT gradients, `6.67` vs. `6.66` float-twin perplexity, legible TinyStories sentences, and zero multiplications—at toy TinyStories scale (`dim = 64`, `4` layers, `512`-token vocabulary, greedy loops past ~30 tokens). Scaling the exact same ternary + `DecNorm` + quarter-square architecture to a 15M–100M parameter checkpoint trained on a full GPU corpus is straightforward engineering, not yet run here.

### 2.5 Physical Bulletin Boards & Multi-Century Custody
Both `BulletinBoard` (`src/intake.rs`) and `StepAccumulator` (`src/accumulator.rs`) prove mathematical integrity relative to a published root and beacon. They do **not** by themselves prevent split views, withheld sheets, or beacon manipulation without an external witnessed bulletin board—and as Lacki's 2004 story reminds us, even an ironclad proof that $y = F(W, x)$ never proves that the sponsors' $W$ was really an Archailect.
