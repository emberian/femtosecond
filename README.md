# femtosecond

A crowd computing one forward pass of a real language model by hand, with sublinear intake checks on the worksheets and a succinct cryptographic proof at the end that the assembled output is true.

The *Nearbaseline Archailect Femtosecond Emulation Project*: in Brian Lacki's 2004 Orion's Arm story, twelve billion ordinary minds spend centuries hand-executing one femtosecond of a god's thought—spending **570 years** just partitioning the addition-and-multiplication instructions before **339 years** of execution, with no way to verify that the transapient sponsors hadn't faked "the Benefactor" from the start. Taken seriously as a protocol problem:
1. Partition an unmodified **Llama-2** Transformer (`RMSNorm`, `RoPE`, grouped-query causal `Softmax` attention, `SwiGLU`) in $O(1)$ closed-form tile coordinates rather than unrolling a giant flat circuit.
2. Express all arithmetic in **exact base-10 milli-units** ($S = 1000$, where rescaling splits at the thousands comma and `Softmax`/`SiLU` share a 200-entry base-100 exponential postcard modeled on Gertrude Blanch's 1939 WPA *Tables of the Exponential Function*), matching FP32 top-1 predictions across all prompt positions on `stories260K` ($r = 0.999990$) and `stories15M` ($r = 0.999881$).
3. Check returned worksheets at intake without redoing their core work (`MatmulTile`: $8 \times 16 \times 8 = 1{,}024$ muls checked in $320$ muls via post-submission Freivalds probe; `RmsNorm`, `Softmax`, and `SwiGLU` divisions/roots checked with zero divisions via monotone brackets and Euclidean remainders).
4. Compile the assembled crowd trace into a **transparent succinct proof $\pi$** against a 32-byte weight commitment $\mathsf{com}(W)$, using Thaler's $O(mk + kn)$ matmul sumchecks, logarithmic-derivative `tlookup` over base-1000 digits and the exponential postcard, and multilinear Reed–Solomon proximity commitments.

---

## Where things are

- [`START.md`](START.md): the first hard problem and reading rules.
- [`sources/47-claude-orions-arm.md`](sources/47-claude-orions-arm.md) & [`sources/CHECKS.md`](sources/CHECKS.md): the original finds from [nextember](https://github.com/emberian/nextember) and the primary-source audit against the three Orion's Arm articles, Thaler (2013), I-BERT (2021), TinyStories (2023), BitNet b1.58 (2024), zkLLM (2024), BaseFold (2024), and Roegel's reconstruction of the 1939 WPA exponential tables.
- [`PROTOCOL.md`](PROTOCOL.md): exact specification of the Llama-2 decimal fixed-point model, the four stateless worksheet types, intake verification equations, worst-case interval bounds, and the succinct proof architecture.
- [`HORSESHIT.md`](HORSESHIT.md): candid ledger of what is still unfinished, over-hand-rolled, or structurally weak right now, and what replaces it next.
- [`src/`](src/): Rust implementation of the Llama-2 loader & milli-unit quantizer (`model.rs`), stateless human worksheets & intake verifiers (`worksheet.rs`), and algebraic sumcheck reductions (`sumcheck.rs`), currently migrating from zero-dependency hand-rolled primitives to upstream `arkworks` / `provekit-whir` community crates and an end-to-end prover/verifier CLI.
- [`TERMINAL.md`](TERMINAL.md): how to start a working session here.

---

## Sister Repositories & Open Directions

`femtosecond` sits alongside several sibling repositories in the [`whatember`](https://github.com/emberian/whatember) workshop ([live atlas](https://emberian.github.io/whatember/)) that attack complementary halves of the same problem—verifiable computation as something people and small agents can inhabit without trusting a coordinator:

- **[`minidregg`](https://github.com/emberian/minidregg)** — *The verify/find seam & `Selvage` commit-then-audit*:
  `minidregg` separates untrusted witness search (`Searchable.find`, deliberately carrying no soundness obligation) from tiny decidable verification (`Verifiable.Verify : P → W → Bool`, *"determination is eager; witness is lazy"*), and proves `Selvage` commit-then-audit sampling over append-only Merkle Mountain Ranges (`MMR`) against post-commitment randomness beacons. Anchoring `femtosecond` worksheet submissions in a `minidregg` MMR before drawing a public beacon eliminates trust in `intake_secret_seed` and stops online challenge grinding cold.
- **[`dregg` (`breadstuffs`)](https://github.com/emberian/dregg)** — *Capability-governed bounty boards, conserved settlement & Wasm light verifiers*:
  In Lacki's story, participants labored centuries for ideology while rival factions re-ran the entire simulation from scratch because they couldn't trust the sponsor. Mounting `femtosecond`'s deterministic `WorksheetId` tiles onto `dregg`'s `starbridge-compute-exchange` / `bounty-board` cells turns each intake-verified worksheet into an atomic capability turn with conserved settlement (`PAID + REFUNDED == BUDGET`), `blocklace` ordering, and browser-verifiable `grain-verify-wasm` receipts.
- **[`obend`](https://github.com/emberian/obend)** & **[`obebuilder`](https://github.com/emberian/obebuilder)** — *Total Lean 4 kernel judges (`Obend.Judge.Format`) & fine-grained dependency invalidation (`Obend.Slot`)*:
  `obend`'s core rule is *"external solvers propose; total kernel judges dispose"*: untrusted external proposers emit byte certificates checked by total Lean 4 decoders carrying both a soundness theorem (`Format.checkBytes_sound`) and a concrete planted-refusal `#upt_tooth` proof. Expressing `femtosecond`'s decimal Llama-2 step relation and WHIR/sumcheck verifier as an `Obend.Judge.Format` moves semantic ownership out of unverified Rust, while `Obend.Slot` (`supports` tracking with `read_blocked_exact`) isolates the exact downstream cone of worksheets invalidated if a late audit refutes a tile in an earlier layer, and `Obend.Doc` lets human worksheet annotations and formal proof receipts merge commutatively in one local-first document.
- **[`zkml-research`](https://github.com/emberian/zkml-research)** & **[`qsag`](https://github.com/emberian/qsag)** — *Low-bit integer inference (`MXFP4` / ternary) & hardware-accelerated post-quantum WHIR*:
  `zkml-research` proves full 24-layer Qwen3.5 forward passes with exact block-scaled `MXFP4` integer dot products and MoE router binding (only computing active experts—cutting crowd worksheets per token by $8\times$–$16\times$ on sparse models!), while `qsag` pairs post-quantum threshold custody (for signing model weight manifests $\mathsf{com}(W)$ without single-sponsor hoax risk) with GPU/SIMD-accelerated WHIR Merkle provers.

### Concrete Next Directions
1. **Finish the `provekit-whir` + `arkworks` cutover and ship `src/prover.rs` + CLI**: replace hand-rolled SHA-256/field/BaseFold with upstream `provekit-whir`, `provekit-spongefish`, `ark-ff 0.6`, `blake3`, `rayon`, `serde`, and `clap`; generate and standalone-verify a real succinct proof on `stories260K` and benchmark `stories15M`.
2. **Printable full-kit packet + live HTTP/file claim server**: add printable human Markdown/PDF sheets + parsers for all four worksheet types plus the 200-entry exponential postcard back-page, upgrade machine Freivalds probes to 64-bit challenges, and ship a tiny stateless `serve-sheets` / `submit-sheet` daemon so real people (and small heterogeneous agents) can actually work a live token together.
3. **Incremental KV-cache commitments (`com(KV_t)`)**: prove single-token autoregressive decoding against committed prior KV caches so a crowd can sustain a multi-token chain of thought in $O(T)$ rather than $O(T^2)$ worksheets per step.
4. **Addition-only human worksheets via ternary (`BitNet b1.58`) or sparse MoE**: port the worksheet generator to a real $W_{i,j} \in \{-1, 0, +1\}$ checkpoint where `MatmulTile` requires **zero multiplications**—only signed column sums on paper.
5. **Lean 4 `Obend.Judge.Format` + `Selvage` MMR intake**: formalize the exact integer forward-pass relation and succinct verifier as a total Lean 4 judge with planted-refusal teeth, and bind worksheet intake to a post-close beacon over an append-only MMR.
