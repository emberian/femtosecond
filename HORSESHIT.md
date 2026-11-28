# HORSESHIT.md — What Is Real Here and What Is Still Horseshit

An honest audit of where `femtosecond` stands right now, what parts of our own pitch or code do not yet hold water, and what has to be replaced or built next.

---

## 1. ~~Hand-Rolled Zero-Dependency Cryptography~~ (Deleted)

`src/sha256.rs`, `src/field.rs`, and `src/pcs.rs` have now been deleted and replaced in `Cargo.toml` by upstream [`provekit-whir`](https://crates.io/crates/provekit-whir), [`provekit-spongefish`](https://crates.io/crates/provekit-spongefish), and `ark-ff` / `ark-poly` / `ark-serialize` `0.6` (see [`BACKEND.md`](BACKEND.md) for the exact backend decision after auditing `zkml-research/docs/VERDICTS.md`).

What was still deeper horseshit than NIH crates—caught in external review—was the **architectural frame** itself:
- **Humans as witness-generators standing next to a machine zkLLM**: if the crowd only fills integer cells and a single machine prover runs a monolithic proof at the end of a 339-year campaign, no human ever touches the proof, and there is zero certificate of partial progress for 339 years. That motivates two structural upgrades now in flight:
  1. **A cryptography-free, machine-free interactive proof with a human verifier (`HUMAN_VERIFIER.md`)**: one patient person with dice verifies the crowd's forward pass in $|W| + \operatorname{polylog}$ small-field operations via interactive sumcheck + LogUp-GKR over small primes combined by CRT—independent of sequence length and batch size, with zero computers or hashes.
  2. **Live incremental claim folding (`ACCUMULATOR.md`)**: folding worksheet claims into a running `provekit-whir` linear-form accumulator as sheets arrive so a public certificate exists at every moment rather than only at the end.
- **Per-sheet Freivalds collapses at $c = 1$ (`KV-cache` contradiction)**: Freivalds on an $r \times k \times c$ tile saves $rkc / (rk + kc + rc) < c$, so at single-token decoding ($c = 1$), `8×16×1` costs `128` multiplications to compute and `152` to check! Reconciling intake with $c = 1$ requires **Blanch-style cross-sheet batch checks** and **committed secret weight sketches** ($s = u^\top A$, costing $c(k+r)$ for a $rk/(r+k)$ saving independent of $c$).

---

## 2. The Succinct End-to-End Prover (`src/prover.rs`) Does Not Exist Yet

`PROTOCOL.md` §4 specifies the full succinct forward-pass proof $\pi$ against a 32-byte model commitment $\mathsf{com}(W)$, and `src/sumcheck.rs` implements the building blocks—**but `src/prover.rs` and the `femtosecond` CLI do not exist yet.**

Until `femtosecond verify` checks a real proof file against a 32-byte $\mathsf{com}(W)$, prompt tokens, and claimed logits *without* reading `stories260K.bin` or replaying any worksheet, the succinct-proof half of the README is still a specification, not a working artifact.

---

## 3. "Crowd Execution" Is Still One Rust Loop Pretending to Be 5,285 People

`execute_forward_pass_by_worksheets` in `src/worksheet.rs` slices every matrix multiplication and layer stage into stateless `Request` / `Response` structs and runs every intake check—**inside one in-process loop**:
- Only **`MatmulTile`** currently has a printable human Markdown/ASCII renderer and parser (`render_human_sheet` / `parse_completed_sheet`). `RmsNormSheet`, `AttentionHeadSheet`, and `SwiGluSheet` are still in-memory Rust structs with no printable human sheet format or text parser, and the 200-entry base-100 exponential postcard (`ExpPostcard`) is not yet rendered as a printable back-of-sheet reference card.
- There is no stateless file/HTTP work-packet server (`claim-tile` / `submit-tile`) yet, and no timed trial of an actual human working an `8×16×8` tile by hand or abacus.

---

## 4. Only `MatmulTile` (and Long-Context Attention) Is Truly Sublinear at Intake

We should not blur *fewer multiplications* with *zero long divisions*:
- **`MatmulTile` (>98% of FLOPs)** genuinely cuts multiplications by **$3.20\times$** at intake (`1,024` participant muls vs. `320` Freivalds checker muls).
- **`AttentionHeadSheet`** cuts $O(T^2 d_h)$ inner products to $O(T d_h + T^2)$ via causal prefix Freivalds probes, which wins for larger $T$ and $d_h$ (`stories15M`, $d_h = 48$), though at tiny $T$ the constant factor of checking RoPE + postcard products dominates.
- **`RmsNormRow` and `SwiGluTile` (<2% of FLOPs)** eliminate *iterative square roots and 5-digit long divisions* (`worker_divs_or_sqrts` $\to 0$), replacing them with monotone brackets and Euclidean remainder multiplications, **while repeating the linear $O(d)$ squarings and postcard multiplications**. Calling all four worksheet types "sublinear" without that distinction is sloppy.

---

## 5. Online Grinding & Coordinator Trust in `intake_secret_seed`

In `verify_matmul_tile_intake`, the 8-element Freivalds vector $v \in \{1, \dots, 1024\}^8$ is squeezed from a Fiat–Shamir transcript seeded with `intake_secret_seed` and the response:
- For a physically mailed paper worksheet checked against fresh dice rolled *after* hand-in, error $\le 1/1024$ per probe is fine.
- Against a **scripted** lazy participant: if `intake_secret_seed` were ever public before submission close, $1/1024$ ($2^{-10}$) could be ground in microseconds by varying free-text `annotation` strings; and if `intake_secret_seed` stays private to the intake clerk, outsiders have to trust the clerk didn't collude with workers (which is why the global succinct proof $\pi$ is mandatory, and why intake itself should commit submissions into an append-only Merkle Mountain Range *before* drawing a public post-close beacon, as `Selvage` does in [`minidregg`](https://github.com/emberian/minidregg) and [`dregg`](https://github.com/emberian/dregg)). For machine intake, drawing $v$ over 64-bit integers (fitting cleanly in `i128` since $16 \cdot 10^{12} \cdot 2^{64} < 2^{112} < 2^{127}$) upgrades single-probe soundness from $2^{-10}$ to $2^{-64}$ at **zero** extra multiplications.

---

## 6. Prefilling One Token vs. Thinking Across Many Tokens (KV-Cache Commitments)

Running `stories260K` ($T = 18$, 4,545 `LastPosition` matmul sheets) or `stories15M` ($T = 15$, 97,000 `LastPosition` matmul sheets) produces **one next token** (`" She"`).
- Re-running the entire prompt from scratch for token $T+1, T+2, \dots$ wastes $O(T^2)$ crowd labor.
- A real multi-token crowd thought needs **incremental KV-cache commitments** $\mathsf{com}(K_{1..T}, V_{1..T})$ so each new token decodes a **single column** ($T_{\text{step}} = 1$, cutting `stories15M` per-token work by $15\times$ to ~6,500 tiles/token) while proving against the prior step's committed KV state.

---

## 7. Milli-Float Quantization vs. Ternary (`BitNet b1.58`) or `MXFP4` Models

1. **Trusted offline quantization**: $\mathsf{com}(W)$ binds the milli-quantized integer checkpoint $\hat{W} = \operatorname{round}(1000 w)$, not the raw IEEE binary32 checkpoint bytes (`stories260K.bin`). Anyone can deterministically recompute $\mathsf{com}(W)$ from the `.bin` file to audit the coordinator's commitment, so this is reproducible, not secret—still, the boundary should be explicit.
2. **Human multiplication tax**: Multiplying 2-to-3-digit weights (`median 24..103`) by 3-to-4-digit activations is doable by hand, whereas a native ternary **BitNet b1.58** model ($W_{i,j} \in \{-1, 0, +1\}$) or block-scaled **`MXFP4`** model replaces all 1,024 multiplications per `8×16×8` tile with **pure signed addition and subtraction** on paper (zero multiplications; actual human wall-clock speedup remains unmeasured until timed on a real person).
