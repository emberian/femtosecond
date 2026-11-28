# femtosecond

A crowd computing one forward pass of a real language model by hand, with sublinear intake checks on the worksheets and a proof—both an incremental machine accumulator and a cryptography-free interactive proof checkable by one person with dice—that the assembled output is true.

The *Nearbaseline Archailect Femtosecond Emulation Project*: in Brian Lacki's 2004 Orion's Arm story, twelve billion ordinary minds spend centuries hand-executing one femtosecond of a god's thought—spending **570 years** just partitioning the addition-and-multiplication instructions before **339 years** of execution, with no way to verify that the transapient sponsors hadn't faked "the Benefactor" from the start. Taken seriously as a protocol problem:
1. Partition a **Llama-2** Transformer (`RMSNorm`, `RoPE`, grouped-query causal `Softmax` attention, `SwiGLU`) in $O(1)$ closed-form tile coordinates rather than unrolling a giant flat circuit.
2. Express all arithmetic in **exact base-10 milli-units** ($S = 1000$, where rescaling splits at the thousands comma and `Softmax`/`SiLU` share a 200-entry base-100 exponential postcard modeled on Gertrude Blanch's 1939 WPA *Tables of the Exponential Function*).
3. Check returned worksheets at intake without redoing their core work—and reconcile intake with $c = 1$ single-token decoding via Blanch-style cross-sheet batch checks and committed secret weight sketches.
4. Certify the computation **both** incrementally as worksheets arrive (folding claims into a live [`provekit-whir`](https://crates.io/crates/provekit-whir) accumulator) **and** in a cryptography-free, machine-free interactive sumcheck/LogUp-GKR protocol where **one patient person with dice** verifies the crowd's forward pass in $|W| + \operatorname{polylog}$ small-field operations, independent of token count and batch size.

---

## Where things are

- [`START.md`](START.md): the first hard problem and reading rules.
- [`sources/47-claude-orions-arm.md`](sources/47-claude-orions-arm.md) & [`sources/CHECKS.md`](sources/CHECKS.md): the original finds from [nextember](https://github.com/emberian/nextember) and the primary-source audit against the three Orion's Arm articles, Thaler (2013), I-BERT (2021), TinyStories (2023), BitNet b1.58 (2024), zkLLM (2024), BaseFold (2024), and Roegel's reconstruction of the 1939 WPA exponential tables.
- [`PROTOCOL.md`](PROTOCOL.md): specification of the Llama-2 decimal fixed-point model, worksheet types, division-free Euclidean/bracket witnesses, and worst-case interval bounds.
- [`BACKEND.md`](BACKEND.md): why custom SHA-256/field/BaseFold code was deleted in favor of upstream `provekit-whir` + `arkworks 0.6` after checking [`zkml-research/docs/VERDICTS.md`](https://github.com/emberian/zkml-research/blob/main/docs/VERDICTS.md).
- [`HORSESHIT.md`](HORSESHIT.md): candid ledger of what was broken or overstated in Wave 1 and what is still unmeasured.
- [`reviews/`](reviews/): cross-family adversarial reviews of the Wave 1 implementation and protocol framing.
- [`src/`](src/): Rust crate (`model.rs`, `worksheet.rs`, `sumcheck.rs`, `transcript_hash.rs`) built on `ark-ff 0.6` and `provekit-whir 0.2`.

---

## Load-Bearing Sister Repositories

Two sibling repositories in [`whatember`](https://github.com/emberian/whatember) directly inform `femtosecond`'s design:

- **[`zkml-research`](https://github.com/emberian/zkml-research)** (`docs/VERDICTS.md`, `docs/EXACT-RECOMPUTE.md`): establishes exact integer Transformer execution as the ground-truth spec (where float tolerances admit steered tokens), adopts `EinSumcheck` for un-repeated GQA and low-bit contractions, and prices fraction-tree LogUp-GKR (`D1b`) against hi-lo product `exp` tables (`Rank1ProdExp`), guiding both our backend choice in [`BACKEND.md`](BACKEND.md) and our machine-free LogUp-GKR lookup design.
- **[`minidregg`](https://github.com/emberian/minidregg)** (`Selvage/AuditSampling.lean`, `Selvage/SumcheckRbr.lean`): formalizes `Selvage` commit-then-audit sampling over append-only commitments against post-close randomness beacons (the exact mechanism needed when machine intake cannot rely on a clerk-private seed) and round-by-round sumcheck soundness.
