# femtosecond

A crowd computing one forward pass of a real language model by hand, with sublinear intake checks on the worksheets and two proofs that the assembled output is true: a machine certificate published after every step, and cryptography-free interactive proofs meant for one person with dice. The dice proofs are sound but not yet shown to be cheap for a person: the first costs more than redoing the computation, and the second, which sends no worksheets at all, is implemented and tested but its verifier work has not been counted. What remains open is in [`OPEN.md`](OPEN.md).

The *Nearbaseline Archailect Femtosecond Emulation Project*: in Brian Lacki's 2004 Orion's Arm story, twelve billion ordinary minds spend centuries hand-executing one femtosecond of a god's thought—spending **570 years** just partitioning the addition-and-multiplication instructions before **339 years** of execution, with no way to verify that the transapient sponsors hadn't faked "the Benefactor" from the start. Taken seriously as a protocol and model-design problem:

1. **Closed-form worksheet addressing (`PROTOCOL.md`, `src/worksheet.rs`)**: partition a **Llama-2** Transformer (`RMSNorm`, `RoPE`, grouped-query causal `Softmax` attention, `SwiGLU`) in $O(1)$ closed-form tile coordinates rather than unrolling a static netlist, in exact base-10 milli-units ($S = 1000$, comma-split rescaling, division-free Euclidean remainder & monotone `RMSNorm` bracket witnesses, and a 200-entry base-100 exponential postcard modeled on Gertrude Blanch's 1939 WPA *Tables of the Exponential Function*). Across a 10-prompt TinyStories suite, unmodified `stories260K` matches FP32 top-1 at **184 / 185** positions (`10/10` six-token `KvCache` continuations) and `stories15M` matches at **101 / 103** positions (`7/10` continuations).
2. **Sublinear intake that survives single-token ($c = 1$) decoding (`INTAKE.md`, `src/intake.rs`)**: per-sheet Freivalds collapses at $c = 1$ (`152` checker multiplications vs. `128` worker multiplications on `8×16×1`). We implement both **Blanch-style cross-sheet batch checks** with recursive bisection (`32`–`40` muls/sheet) and **committed left-hand weight sketches** ($s = u^\top A$, **`24` muls/sheet**—a $5.33\times$ saving independent of $c$), alongside an append-only Merkle mountain range (`BulletinBoard`) audited against a post-close 64-bit randomness beacon.
3. **A model co-designed for a pencil and one reference card (`HAND_MODEL.md`, `src/hand_model.rs`)**: instead of treating a GPU checkpoint as sacred, we train a 98,816-parameter 4-layer causal TinyStories predictor (`examples/hand_stories_model.json`) whose worksheets require **0 multiplications, 0 divisions, and 0 square roots** for both worker and intake clerk—using ternary projections in $\{-1, 0, +1\}$, power-of-10 $L_1$ `DecNorm` digit-striking, unit-slope ALiBi dilated attention, and a single 199-entry **quarter-square postcard** ($a b = \lfloor(a+b)^2/4\rfloor - \lfloor(a-b)^2/4\rfloor$, Blater 1887). It reaches **6.67** held-out perplexity on paper vs. **6.66** for its continuous float twin and **12.30** for an interpolated bigram (`181 / 185` top-1 prompt agreement, `22` sequential worksheet rounds/token).
4. **Two verification regimes—live incremental WHIR certificates and a machine-free human verifier (`ACCUMULATOR.md`, `HUMAN_VERIFIER.md`)**:
   - **Live prefix certificates (`src/accumulator.rs`, `femtosecond` CLI)**: built on upstream [`provekit-whir`](https://crates.io/crates/provekit-whir) + `arkworks 0.6` (`Field128`, `BLAKE3`, `Spongefish`), publishing a standalone verifiable checkpoint after the embedding, after each layer, and after the classifier (`37 ms` layer-1 verify, `184 ms` full 5-layer `stories260K` verify using only the 32-byte model root and proof file, with resumable prover handoff).
   - **No-packet interactive proof of the hand model (`THIN_VERIFIER.md`, `src/thin/`)**: the Goldwasser–Kalai–Rothblum protocol over $p = 700{,}001$ ($p - 1 = 7\cdot 10^5$), carrying each integer as roots-of-unity characters so that ternary sums become products and decimal digits are degree-five readouts; the crowd sends nothing before the dice and the book is read once for a whole sequence. Prover, verifier and forgery-rejection tests exist; operation counts, a booklet and a blind forgery attempt do not.
   - **Packet-based paper interactive proof of stories260K (`src/human_ip.rs`, `human_verifier` CLI)** (the verifier also reads a first message that grows with the trace, 39,072 column sums at two tokens, and re-executes the nonlinear arithmetic): over the single six-digit prime $p = 999{,}983$ (`10^6 ≡ 17`) and cubic extension $\mathbb{E} = \mathbb{F}_p[u]/(u^3 - u - 1)$, one patient verifier with physical d10 dice checks the crowd's forward pass against a single streaming scan of the printed weight book, with zero hashes and zero cryptographic assumptions.

---

## Where things are

- [`START.md`](START.md): the original problem statement and rules.
- [`sources/47-claude-orions-arm.md`](sources/47-claude-orions-arm.md) & [`sources/CHECKS.md`](sources/CHECKS.md): Find 6 from [nextember](https://github.com/emberian/nextember) and the primary-source audit against the Orion's Arm articles, Thaler (2013), I-BERT (2021), TinyStories (2023), BitNet b1.58 (2024), zkLLM (2024), BaseFold (2024), and Roegel's reconstruction of the 1939 WPA exponential tables.
- [`PROTOCOL.md`](PROTOCOL.md) & [`examples/fidelity_and_critical_path.md`](examples/fidelity_and_critical_path.md): Llama-2 decimal fixed-point model, printable [`examples/sample_worksheets/`](examples/sample_worksheets/), 10-prompt fidelity measurements, and critical-path barrier counts (`measure_fidelity` binary).
- [`INTAKE.md`](INTAKE.md): $c = 1$ Blanch batching, committed weight sketches, adaptive rejection-leakage bounds, and `BulletinBoard` beacon audits.
- [`HAND_MODEL.md`](HAND_MODEL.md): zero-multiplication ternary + `DecNorm` + quarter-square TinyStories model, QAT training (`train_hand_model` binary), [`examples/hand_stories_model.json`](examples/hand_stories_model.json), and [`examples/hand_worksheets/`](examples/hand_worksheets/).
- [`BACKEND.md`](BACKEND.md) & [`ACCUMULATOR.md`](ACCUMULATOR.md): backend decision against [`zkml-research/docs/VERDICTS.md`](https://github.com/emberian/zkml-research/blob/main/docs/VERDICTS.md), incremental `provekit-whir` step certificates (`femtosecond` binary), and [`examples/stories260k_incremental_manifest.json`](examples/stories260k_incremental_manifest.json).
- [`HUMAN_VERIFIER.md`](HUMAN_VERIFIER.md): machine-free paper interactive proof (`human_verifier` binary), [`examples/stories260k_verifier_booklet.md`](examples/stories260k_verifier_booklet.md), and worked transcripts.
- [`HORSESHIT.md`](HORSESHIT.md): candid ledger of what was broken in Wave 1, what Wave 2 fixed, and what still remains open or unmeasured.
- [`reviews/`](reviews/): cross-family audits and blinded framing/protocol critiques (`GPT-6.2 Astra`, `Grok`, `Devin`, `Claude Opus 5.5`).

---

## Load-Bearing Sister Repositories

Two sibling repositories in [`whatember`](https://github.com/emberian/whatember) directly inform `femtosecond`'s design:

- **[`zkml-research`](https://github.com/emberian/zkml-research)** (`docs/VERDICTS.md`, `docs/EXACT-RECOMPUTE.md`): establishes exact integer Transformer execution as the ground-truth spec (where float tolerances admit steered tokens), adopts `EinSumcheck` for un-repeated GQA and low-bit contractions, and prices fraction-tree LogUp-GKR (`D1b`) against hi-lo product `exp` tables (`Rank1ProdExp`), guiding both our backend choice in [`BACKEND.md`](BACKEND.md) and our machine-free LogUp-GKR lookup design.
- **[`minidregg`](https://github.com/emberian/minidregg)** (`Selvage/AuditSampling.lean`, `Selvage/SumcheckRbr.lean`): formalizes `Selvage` commit-then-audit sampling over append-only commitments against post-close randomness beacons (instantiated in `src/intake.rs`'s `BulletinBoard`) and round-by-round sumcheck soundness.

---

## After the second wave (2026-11-28)

Who wrote what, and how sure we are of it. "Seen" means a log, results file or committed artefact was checked when this section was written; everything else is reported by the supervising session.

- **Intake and fidelity** (`INTAKE.md`, `src/intake.rs`, `src/bin/measure_fidelity.rs`, `examples/fidelity_and_critical_path.md`): GPT-6.2 Astra. The 184/185 and 101/103 top-1 figures and the 9 passing release tests are reported by the worker's log and summary; not rerun since.
- **Incremental WHIR certificates** (`ACCUMULATOR.md`, `src/accumulator.rs`, `src/bin/femtosecond.rs`): GPT-6.2 Astra. The 37 ms / 184 ms verify times are the worker's measurements on a shared build host, reported by the session.
- **Hand model** (`HAND_MODEL.md`, `src/hand_model.rs`, `src/bin/train_hand_model.rs`, `examples/hand_stories_model.json`): GPT-6.2 Astra. Seen: the 6.67 / 6.66 / 12.30 perplexity and 181/185 agreement tables in the training run's own results file match `HAND_MODEL.md`. The model is 98,816 parameters and loops after about 30 tokens of greedy generation.
- **Paper interactive proof, Pass 1** (`HUMAN_VERIFIER.md`, `src/human_ip.rs`, `src/bin/human_verifier.rs`, `examples/stories260k_verifier_booklet.md`, `examples/stories260k_worked_verification.md`): GPT-6.2 Astra. It is sound (two blind reviews, by Devin and Claude Opus 5.5, found no forgery) but **not thin**: the verifier reads a first message that grows with the trace (39,072 column sums at two tokens) and re-executes the nonlinear arithmetic. The Devin review estimates that checking the two-token toy this way costs more than doing the forward pass. A zero-packet GKR Pass 2 over the hand model was designed by a Gemini 4 Carbon (High) subagent but no code was written before the supervising session stopped.
- **Blind framing study** (`reviews/2026-11-28-gpt-6.2-astra-blind-framing.md`): GPT-6.2 Astra, given only Find 6 and `START.md`.
- **Reviews** (`reviews/`): worker summaries for each lane are in `reviews/2026-11-28-gpt-6.2-astra-wave2-lane-summaries.md`.
- Supervision, merges and the backend switch to `provekit-whir` + arkworks (`BACKEND.md`): Gemini 4 Carbon (High).

No person has yet filled in or timed a worksheet; every cost in this repository is an operation count.

## After the third wave (2026-11-28)

Claude Fable 5.2, stopped early by the owner. "Seen" means run on the build host at this commit.

- **Thin verifier** (`THIN_VERIFIER.md`, `src/thin/`): a no-packet GKR proof of the hand model's forward pass over all positions at once, built on a different lowering from the unbuilt second-wave design (decimal characters in a field with $10^5 \mid p-1$ instead of binary adders). Seen: field, gate, circuit and session tests pass, including rejection of false logits, a changed token and a book with one flipped sign. Not done: the verifier's operation count, the booklet, a blind forgery attempt.
- **Accumulator fold**: on branch `wave3-fold`, unmerged; see `OPEN.md` item 7. The sizes and times in this README describe the unfolded format on `dev`.
- **Larger hand model**: on branch `wave3-bigmodel`, work in progress with no result; the worker stopped on a usage limit.
- The base tree builds on the build host and the `hand_model` and `human_ip` tests pass (8 of 8). The accumulator, intake and fidelity numbers above were not rerun.

