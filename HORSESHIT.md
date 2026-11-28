# HORSESHIT.md — What Is Real Here and What Is Still Horseshit

An honest audit of where `femtosecond` stands right now, what parts of our own pitch or code do not yet hold water, and what has to be replaced or built next.

---

## 1. Hand-Rolled Zero-Dependency Cryptography (`src/sha256.rs`, `src/field.rs`, `src/pcs.rs`)

Right now `Cargo.toml` has `[dependencies]` completely empty, and the repository carries ~1,800 lines of custom FIPS 180-4 SHA-256 bit-twiddling, a custom 126-bit prime field, a custom Fiat–Shamir transcript, and a bespoke single-threaded BaseFold implementation.

Why that is horseshit:
- **Zero-dependency purism nobody asked for.** Portable bit-twiddled SHA-256 gives up an order of magnitude of hardware SHA-NI / ARMv8 crypto / SIMD `blake3` throughput on $2^{22}$–$2^{28}$-leaf Merkle trees, and single-threaded loops leave multi-core FFT and sumcheck speedups unused.
- **Bespoke crypto grows silent edge-case bugs.** Our first draft of `src/pcs.rs` failed to check the Merkle root in the $d = 0$ constant-polynomial case and omitted `blowup_log2` / `num_queries` from the PCS transcript (caught in review and fixed in `53d01e8`, alongside canonical `Fp` enforcement and `i128` intake overflow checks).
- **Mature community crates already solve this cleanly.** Specifically:
  - [`provekit-whir`](https://github.com/worldfnd/whir) (`whir` 0.2, EUROCRYPT 2025 WHIR over `arkworks` 0.6) + [`provekit-spongefish`](https://github.com/arkworks-rs/spongefish): native multilinear Reed–Solomon proximity commitments with multi-claim linear-form batching, automatic Johnson/list-decoding soundness accounting, `BLAKE3` / `SHA3` hardware-accelerated Merkle trees, `rayon` parallelism, and a type-checked duplex-sponge Fiat–Shamir transcript.
  - `ark-ff` / `ark-poly` / `ark-serialize` (`0.6`, with `asm` Montgomery arithmetic), `blake3`, `sha2`, `rayon`, `serde` + `serde_json`, and `clap`.

**Fix:** Delete `src/sha256.rs`, `src/field.rs`, and `src/pcs.rs` in favor of `provekit-whir` + `provekit-spongefish` + `ark-ff 0.6`, keeping only the domain-specific Transformer arithmetic, worksheets, and Thaler matmul / `tlookup` sumcheck wiring on top.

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
2. **Human multiplication tax**: Multiplying 2-to-3-digit weights (`median 24..103`) by 3-to-4-digit activations is doable by hand, whereas a native ternary **BitNet b1.58** model ($W_{i,j} \in \{-1, 0, +1\}$) or block-scaled **`MXFP4`** model turns every `8×16×8` tile from 1,024 multiplications into **pure signed addition and subtraction** on paper—cutting human worksheet time from ~60 minutes to <10 minutes.
