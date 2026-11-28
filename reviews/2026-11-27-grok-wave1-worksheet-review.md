# Worksheet protocol review (incremental)

Scope: `PROTOCOL.md` against `START.md` ("what one participant computes, how much arithmetic that is, and what they hand back that can be checked without redoing it"), the four worksheet types, human execution hazards, and a one-page sheet layout. No files under `` are modified. No evaluation harness.

Primary texts read: `README.md`, `START.md`, `PROTOCOL.md`, `sources/47-claude-orions-arm.md`, `sources/CHECKS.md`, `TERMINAL.md`. `START.md` is only the question. The "strictly less arithmetic than computing it" sentence is `PROTOCOL.md` §1 item 2, not a Lacki quotation.

Status: arithmetic for types A–B drafted below; C–D, ergonomics, and the page layout still being counted. Sections will be rewritten in place as the counts firm up.

---

## Verdict so far

The matmul tile really is cheaper to probe than to compute, once "arithmetic" is pinned to multiplications of the full product. The other three worksheet types are not. For `RmsNormRow`, a sound intake of `M = Σ X_i² + ε` repeats the participant's squarings; the Newton iteration is the only sub-step that is genuinely cheaper to check, and the per-coordinate output map is a base-10 digit split whose check costs the same two multiplications as the computation. For attention, a naive per-row Freivalds probe of the causal dots costs **more** multiplications than the dots themselves when `d_h` is 8 or 48; a prefix-sum batching repairs that. The postcard product, the RoPE products, the score scaling, and the row sum `esum` are re-executed at intake at equal cost. The famous comma rule ("everything left of the comma is Q") is false for the protocol's own example `-118,780 → Q = -119, R = 220`.

`num(H_1, E)` in `SwiGluTile` is never defined. A person cannot execute that sheet from the spec.

---

## Type A — `MatmulTile` (partial)

Tile `(r, k, c) = (8, 16, 8)`.

Participant, exact product only:

- multiplications: `8·16·8 = 1024`
- additions: `8·15·8 = 960` (15 adds to collapse 16 products)

Intake Freivalds `A(Bv) = Zv`, `v ∈ {0,…,999}^8`, as written:

- `Bv`: `16·8 = 128` muls, `16·7 = 112` adds
- `Au`: `8·16 = 128` muls, `8·15 = 120` adds
- `Zv`: `8·8 = 64` muls, `8·7 = 56` adds
- total: **320 muls, 288 adds**

`1024/320 = 3.2` exactly, so "3.20×" is the multiplication ratio, not the sum of muls and adds (`1984/608 ≈ 3.26`). The inequality holds for this tile.

Contradictions already visible in §3.1:

- Self-check is described as "112 additions" (correct: `8·7·2` row and column sums of `Z`) and as "128 self-check additions" (that is `8·8·2`, counting cells rather than binary additions).
- The sheet prints `s_A` and `s_B`, not `s_A B` and `A s_B`. If the participant must form those check products, that is another `256` muls and `240` adds, absent from the `1,024 + 960 + 128` line. If the coordinator preprints the expected marginals of `Z`, the participant really does only `112` adds, and the "128" should be deleted.
- Two 3-digit probes are `640` muls, still under `1024`. For the `(8,8,8)` half-tile the participant does `512` muls and one probe is `192` muls, two probes `384`. Three probes (`576`) would exceed the half-tile. The parenthetical "still strictly less than 1,024" does not cover the half-tile; the half-tile still survives two probes.
- "≤ 2^{-126}" over `F_p` is slightly false. `p = 2^{126} - 42·2^{32} + 1 < 2^{126}`, so a uniform field challenge has error `≤ 1/p > 2^{-126}`.
- "Human clerk in 12 minutes" for 320 muls has no per-operation timing. `CHECKS.md` §3.4 says any such budget must state one. At the participant's implied pace (1024 muls in 45–75 min ⇒ roughly 3–4 seconds per mul+add) the probe is about 15–25 minutes, and the probe's factors are wider than the tile's factors (a 3-digit challenge times an accumulator, not a 2-digit weight times a 2-digit activation).

Schwartz–Zippel over `Z` does give `Pr ≤ 1/1000` for one probe: `Z` is an integral domain and the residual is degree 1. That part is right. It is not right if equality is only checked mod `2^{64}`. The bracket products in type B do not fit in `i64` (`(G+1)² M` is bounded by `10^{30}` in §4.1).

---

## Type B — `RmsNormRow` (partial)

For `stories260K`, `d = 64`. For `stories15M`, `d = 288`.

Participant:

- `M`: `d` squarings and `d-1` adds, plus one add of `ε_int = max(1, round(d·10))` (`640` when `d = 64`, `2880` when `d = 288`)
- `G = ⌊√(d·10^{12} / M)⌋`: a handful of Newton steps (order 5–8), each one multiply and one long division of a ~14-digit numerator
- each `Y_i`: two multiplications `X_i·G·Γ_i` and a split of the result at the `10^6` place

Intake, if it is sound:

- recompute `M` from `X`: **the same `d` squarings**. Omitting this accepts any `M` whose bracket is internally consistent and then a `Y` computed from that forged `G`
- bracket: two squarings and two multiplications by `M`, not "two multiplications". `G²` is itself a multiplication. Non-negativity of the handed-back slacks is not enough; the checker must test the two equalities
- each `Y_i`: the same two multiplications. Division by `10^6` was already a digit split, so the remainder check does not replace a hard division

There is no probabilistic check of a length-`d` sum of squares with error `≤ 1/1000` that skips a meaningful fraction of the squarings. A single corrupted square is missed by a spot check of `k` coordinates with probability `1 - k/d`. For `d = 64` and miss probability `≤ 1/1000`, `k ≥ 64`. The sum-of-squares sub-step cannot be made strictly cheaper at the soundness the matmul probe claims.

Honest comparison for `d = 64`: intake repeats about `64 + 128` multiplications and saves about `6` long divisions. Checking is a bit cheaper. It is not cheaper on the sub-step the protocol is proud of having avoided, because that sub-step was never the bulk, and the protocol never counts `M` or `Y`.

---

## Open counting (next)

- AttentionHeadSheet, stories260K (`d_h = 8`, `T = 18`) and stories15M (`d_h = 48`, `T = 15`): RoPE, causal dots, scale, postcard, esum, division, value mix, versus batched vs naive Freivalds.
- SwiGluTile: define `num` from the fixed-point identity, then count.
- Sign-magnitude vs `div_euclid` vs the comma sentence, with the worked `-118,780` case and a negative SiLU case.
- One-page markdown worksheet.
