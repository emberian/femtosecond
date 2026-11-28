# Blind Adversarial Review of Pass-1 Paper Interactive Proof (`Claude Opus 5.5`)

- **Reviewer**: `Claude Opus 5.5` (isolated blind review session)
- **Date**: 2026-11-28
- **Blinding discipline**: Provided only `START.md`, the Find 6 excerpt, Brian Lacki's 1 August 2004 text, and Pass-1 `HUMAN_VERIFIER.md`, `human_ip.rs`, `human_verifier.rs`, and `stories260k_verifier_booklet.md`, with no coordinator conclusions or access to the rest of the repository.

---

I've saved the review as `review.md` in this directory, and the full text is below. In short: I couldn't break soundness. But the protocol isn't succinct, and in all three tabulated cases checking the pass costs at least as much as just recomputing it. I reran every cost and soundness number in the source tables with my own script and they all match, so the conclusions use the document's own figures.

---

# Adversarial review: the paper interactive proof of a decimal forward pass

Scope: `HUMAN_VERIFIER.md`, `human_ip.rs`, `human_verifier.rs` and `stories260k_verifier_booklet.md`, read against Find 6 and the Lacki primary source. I recomputed every number in the cost and soundness tables with an independent script. They all reproduce, so the review takes the document's own numbers as correct and asks what they imply.

## Verdict in five lines

1. **Soundness holds as implemented.** I tried every attack class the brief lists and found no forgery that beats the stated bound. The arithmetic in the bound is right. But 89% / 99.3% / 99.98% of the soundness numerator (stories260K / stories15M / 70B) comes from a LogUp fraction tree the verifier does not need, because the verifier already reads every lookup query in full.
2. **It is not succinct, and on the document's own numbers it is not even a delegation.** The verifier's base-field multiplications exceed the multiply-accumulates (MACs) of the forward pass it verifies: **12.0×** for stories260K, **3.5×** for stories15M and **1.02×** for the 70B shape. Re-executing the pass yourself is cheaper or equal in every tabulated instance. The document never states this comparison, although its throughput paragraph implies it (4,623 versus 9,346 passes per year).
3. **Most of the cost is self-inflicted.** The cubic extension over a six-digit prime forces signed-digit partials, a row-mass bound, an E×E sibling-fold scan over a 2×-padded book (81–98% of all verifier multiplications) and 323 sequential rounds. A single 18-digit prime, `q = 10^18 − 11`, has the same pencil cost per multiplication and removes all of them (Path A below: about 8× fewer pencil cells and 8 rounds instead of 323).
4. **The diagnosis of the "thin-booklet gap" is slightly wrong.** The design already gets binding from physical custody of numbered pages. What a sublinear verifier lacks is *distance*: an error-correcting encoding plus a proximity test. Custodied, encoded oracle pages give a cryptography-free verifier of size |W| + O(|x| log V + |y|) + polylog (Path B).
5. **For 70B, one human cannot do it under any protocol** unless the book is preprocessed. Just reading 6.9×10^10 weights is about 2,000 years at one number per second, and Ω(|W|) reads are information-theoretically necessary.

---

## 1. Verifier cost and succinctness

### 1.1 What the implemented verifier actually reads, stores and computes

The analysis follows `run_with_book` (`human_ip.rs:1409-1500`) in replay mode.

**Reads (communication into the verifier):**

* **The whole book**, once, in padded dyadic order (`Book::evaluate`, `human_ip.rs:409-489`). Every active weight is range-checked and block-summed.
* **The whole first-flight `Packet`**, read in full before any coin:
  * embeddings (T·d) and frequency rows (2T·a/2);
  * gains ((2L+1)·d);
  * per norm row, `g, y[d], r[d]`;
  * per projection, `partials[6·n·o·g]`, `out[n·o]` and `rem[n·o]`;
  * per head, `q, qr, k, kr, out, rem` (6Ta) plus, per causal row of length n, `score, sr, prob, pr` and seven `ExpCell` fields per key (11n+2);
  * per hidden unit, 11 SwiGLU integers;
  * 300 multiplicities per lookup chunk.

  My count for stories260K at T=2 is **79,681 integers**, of which 39,072 are partials, against a book of 264,128. For the 70B shape at T=18 it is **≈1.55×10^9 integers**: 725.7M partials, ≈454M SwiGLU cells, ≈242M projection outputs and remainders, ≈81M attention cells and ≈47M norm cells.
* **Round messages:** R = 323 polynomials (245 quadratic and 78 cubic, so 3,141 six-digit numbers), 36 weight openings, a fraction-tree root and 13×4 child values, and the terminal pair.

**Computes:**

* **Native exact integer re-execution of everything except the dense matmuls:**
  * RMS (`norms`, `:1327-1350`);
  * RoPE, all QKᵀ dot products (`:1249-1252`, J·a MACs per head), softmax and the probability·V mix (`:1268-1275`, J·a MACs per head) in `attention`, `:1195-1279`;
  * SwiGLU (`:1464-1477`) and the residuals.

  **Attention is recomputed in full**, so for attention the protocol delegates nothing.
* **Per projection** (`Ritual::dense`, `:1078-1175`):
  * the place-value reconstruction z = Σ10^b·C_b with a Euclidean check (6·n·o·g integer multiplications);
  * the four-axis MLE of the partials (n·o·(7g+2) E-multiplications);
  * the `Xdigit` table (7·n·k E-multiplications);
  * ℓ(k) sumcheck rounds.
* **Per lookup chunk:** a 13-depth fraction-tree GKR plus two MLEs over 2^j leaves, i.e. 2(2^j−1) E-multiplications and q+300 E-additions (`:296-366`, `:1280-1325`).
* **The weight fold:** kernel (2μ+1)·M, a μ-round quadratic sumcheck and the sibling-fold scan of all F padded slots (F−1 E-multiplications; `:229-280`, `:141-151`).

**Stores:** the claim list (M points of μ coordinates), at most μ pending left siblings during the scan, and the current fraction-tree point. All of these are small. The packet itself is the large stored object.

### 1.2 Implemented versus claimed asymptotics

The target the brief names is |W| + O(|x|+|y|) + polylog. The document disclaims it in its second paragraph (`HUMAN_VERIFIER.md:5`) and again at `:67`. What is implemented is:

```
V_ops  = (F − 1)                                      [book scan, E-mults]
       + Θ(B·L·T·(g·Σo + d + h))                       [partials, Xdigit, norms, SwiGLU]
       + Θ(B·L·H·T²·a)                                 [native QKᵀ and P·V: superlinear in T]
       + Θ(B·q) = Θ(B·L·(H·T² + T·h))                  [lookup leaves]
       + Θ(B·V·g) + Θ(M·μ),  with M = B(3T+9L+2)

Comm   = B·L·[T·Σo·(6g+2) + 2T(2d+1) + 11·T·h + H·(6T·a + 11J + 2T) + 2d]
         + B·(V·(6g+1) + T·d + T·a) + 300·C  integers          (J = T(T+1)/2)
       + R rounds, R = Θ(B·L·log(dh) + C·log²(chunk) + log F)
```

Here Σo = 2d + 2v + 3h per layer and C ∝ B·L·H·T²/900000. The statement that "the book cost F−1 is independent of B and T" (`:107`) is true. Every other term grows linearly in T, B and width, and the attention and lookup terms grow **quadratically in T**, both in the verifier's work and in the first flight.

### 1.3 Concrete counts, and the comparison the document leaves out

Reproduced from the formulas in `HUMAN_VERIFIER.md:83-142`:

| Model | E-mults | of which book scan | Base mults (×9) | Forward-pass MACs | Verifier ÷ forward pass |
|---|---:|---:|---:|---:|---:|
| stories260K, T=2 | 650,537 | 81% | 5,854,833 | 487,808 | **12.0×** |
| stories15M, T=15 | 38,984,931 | 86% | 350,864,379 | 99,210,240 | **3.5×** |
| 70B shape, T=18 | 139,720,946,053 | 98% | 1,257,488,514,477 | 1,232,605,020,160 | **1.02×** |

Each base multiplication is a 6-digit × 6-digit modular product. Each forward MAC is a 4-digit × ≤6-digit product. So the table is already generous to the protocol.

**The gain from any scheme that still scans |W| is bounded by about T·B.** Re-execution touches each weight T·B times; the verifier touches it at least once. The current scan costs about 18 base multiplications per *active* weight (9 per E×E node, over 2× padding), so it breaks even only near T·B ≈ 18, before counting everything else. A T=2 demonstration cannot show a saving under any |W|-scanning protocol. The 70B row breaks even only because T = 18.

### 1.4 The tightest true cost theorems

**Lower bound (any interactive proof, public unencoded book).**

* Suppose the verifier reads k of the |W| weights. Some weight is read with probability at most k/|W|. In general position every weight affects the output, so changing that one weight changes the result. An honest prover for the modified book produces a view the verifier cannot tell apart unless it reads that cell.
* Hence soundness error ≥ 1 − k/|W|, and k = Ω(|W|).
* The same argument gives Ω(|x|) for the tokens and Ω(|y|) for the claimed output. With a full logit vector |y| = V; with an argmax-only statement it is O(log V).

**Implemented (above):** Θ(F) + Θ(B·L·(T(d+h)g + H·T²·a)) + Θ(B·V·g) operations, and a first flight of Θ(B·L·(T(d+h)g + H·T²)) integers.

**Achievable without cryptography:**

* (a) *Pure IP, no large custodied object* (GKR over a deterministic digit-level circuit, Path C below): |W|·c + O(|x| log V + |y|) + O(depth · log width). Depth is O(L·polylog(d, h, T, precision)). This costs a prover blow-up of ≥10².
* (b) *Physical-oracle IOP*, using the custody model the design already relies on (Path B): |W| + O(|x| log V + |y|) + polylog(B·T·|W|), with prover overhead O(1)× on top of the trace.
* (c) *With a preprocessed book*, where an encoded book is printed once and checked once in Θ(|W| log |W|): O(|x| log V + |y| + polylog |W|) per statement. Only this escapes the per-statement |W| floor, and it is the only route under which "one patient human" and "70B" fit in the same sentence.

---

## 2. Soundness and forgery attempts

### 2.1 The budget, term by term

All rows of the R / D / S table reproduce exactly. Decomposition of the numerator S:

| Model | Copied rows | Projections | Lookup chunks | Common fold | S | −log₂ bound | Lookup share |
|---|---:|---:|---:|---:|---:|---:|---:|
| stories260K | 86 | 824 | 7,919 | 90 | 8,919 | 46.67 | 88.8% |
| stories15M | 402 | 1,488 | 294,610 | 150 | 296,650 | 41.62 | 99.3% |
| 70B | 2,543 | 26,524 | 168,823,633 | 849 | 168,853,549 | 32.46 | 99.98% |

* The "sharper" maxima (7,919; 294,610; 900,909) and their bit levels (46.84, 41.62, 40.01) also reproduce, and the argument is valid. The packet fixes the error before any coin, so you can charge only the one chain that the fixed error must escape.
* Field facts check out:
  * p = 999983 is prime, and trial division through 999 suffices.
  * x³ − x − 1 has no root mod p.
  * p³ = 999949000866995087.
  * u^p = 747582 + 682076u + 878593u².
  * The cubic product formula is correct for u³ = u + 1 (9 multiplications, 8 additions).
  * The CRT products in `:23-25` are correct.
* Every S term is the right degree count:
  * a copied row costs ℓ(k);
  * the projection's partial MLE has total degree 3 + ℓ(n) + ℓ(o) + ℓ(g);
  * its sumcheck costs 2·block_log + 3ℓ(g) = 2ℓ(k) + ℓ(g);
  * a fraction-tree layer costs 1 (mix) + 3i + 1 (sibling fold), summing to 2j + 3U;
  * the rational identity has degree ≤ q + 299 after clearing all leaf denominators;
  * γ costs M − 1 and the fold sumcheck 2μ.

### 2.2 Attacks attempted, and why each fails in this code

| Attack | Where checked | Result |
|---|---|---|
| Shift a partial C or a logit by a multiple of p | `\|C\| ≤ 5·MASS = 249995` per partial (`:1112-1115`); both true and forged \|C\| ≤ 249995, so \|Δ\| ≤ 499990 < p | Fails. The difference is nonzero in F_p, so Schwartz–Zippel applies. The test `bad.cls.out[0] += P` confirms. |
| Inflate a block so the true C exceeds the bound | Block mass ≤ 49999 enforced during the scan at the **widest** declared span per tensor (`spans[id].max`, `:1083`; reset at `col % span == 0`, `:470`) | Fails. Narrower declared blocks are sub-blocks. |
| Apply the block selector outside the sum | `gg(j) = eq(r_g, j >> inner)` is a column inside the product (`:1154-1157`); quadratic only on the low `inner` bits, which are folded first in little-endian order | Correct. |
| CRT tuple attack (`:23`) | Integer stages are checked **natively over ℤ**, not mod p | Not applicable to this implementation (see 2.3c). |
| Off-table postcard value | LogUp with key (tag, idx, val) as an injective basis element of E; chunk ≤ 900000 < p, so an off-table residue is nonzero mod p | Fails. If β hits an off-table pole, the true root is (0, 0) against a required (0, ≠0), so a false GKR claim is still needed. |
| Exactly p copies of an illegal key | Chunk cap | Fails. |
| Multiplicities ≥ p | Counts sum to q < p and are nonnegative | Fails. The sum check is not even needed for membership soundness. |
| Tie-break or masking cheats | `score[..arg] < max` strictly (`:1245`); δ = max − score ≥ 0 for **all** keys (`:1178`); only keys 0..i exist | Fails. |
| RMS bracket with a bad G | 0 ≤ G ≤ 316227 and G²M ≤ U < (G+1)²M with M > 0, so G is unique | Fails. |
| Change rounding on odd denominators | `z + ⌊d/2⌋ = d·y + r`, 0 ≤ r < d, applied uniformly | Fails. |
| Adaptive messages after coins | Packet fully on the desk first; every `row` precedes its `roll`; γ after all M claims; β after the counts | Fails. |
| Dyadic padding | Book padding verified zero; the projection's padded j have w = 0; tensor regions are aligned by the descending dyadic packing, so `lift` appends correct offset bits | Fails. |
| Kernel or opening mismatch | Verifier recomputes K(r*) and W̃(r*) itself (`:270-279`) | Fails. |

**Conclusion:** I found no forgery. The bound S/(p³ − 300) is valid, and so is the sharper max-form.

### 2.3 Real defects that are not forgeries

* **(a) The LogUp tree is pure overhead.**
  * The verifier already reads every (u, hi) and (v, lo) pair on the packet pages. A direct look-up on the 100-row postcard is exact and costs no field operations.
  * The tree adds 78 cubic rounds, 105 draws and 16,876 E-multiplications in the toy, and it supplies 89–99.98% of the soundness error.
  * LogUp earns its place only when the verifier does **not** read the queries, as in Path B.
* **(b) The copied-row claims are overhead too.**
  * Embedding, gain and frequency rows are checked by MLE folding (K − 1 multiplications each, plus M entries in the kernel).
  * Comparing them literally while the final scan passes those rows costs nothing and has zero error.
  * Relatedly, the booklet rule "Do not consult your weight book until the final roll" is a pacing convention, not a security requirement. The book is public.
* **(c) The single-prime lemma is aimed at the wrong design.**
  * The only integer relation lifted to F_p is the partial C (plus the trivially small copied rows and keys).
  * RMS, divisions, RoPE and softmax are all checked over ℤ by the verifier.
  * `check_digit_mac` inside `decimal_product` (`:709-755`) checks digits the verifier itself just computed. It cannot fail, and no hostile carry ever reaches it. The doc's line that "the two-digit ranges apply to hostile incoming and outgoing carries too" is vacuous here.
  * If the crowd instead supplies the schoolbook rows on paper, checking them costs the same as computing them.
* **(d) Completeness is narrower than the 70B row suggests.**
  * CAP = 500000 milli-units rejects any honest trace with an activation above 500. Large production LLMs are known to carry "massive activation" outliers in the thousands. That was not measured for any 70B model, and the row is labelled a shape calculation, but those numbers still describe a pass the code might reject.
  * The whole-row mass ≤ 49999 assumption is likely false at 70B scale. A typical |w| of about 0.01–0.02 is 10–20 milli-units, so a row of 8192 sums to around 10^5 and a W2 row of 28672 to around 3×10^5. Then g becomes 2–8: partials grow 2–8× and ℓ(g) projection rounds turn cubic.
* **(e) Soundness against verifier error is not modelled.**
  * The worked session's coins come from xorshift with a public seed (`human_verifier.rs` `Live::group`). The doc labels this, but the worked transcript certifies nothing.
  * A human doing 5.85M modular products at a realistic error rate of about 10⁻³ makes thousands of mistakes.
  * Random verifier errors mostly cause false rejects, a completeness failure. A slip *in the final comparison itself* can cause a false accept, which no bound covers.
  * Dice bias lowers min-entropy, which multiplies every Schwartz–Zippel term by 2^(deficit).
* **(f) The "thin-booklet gap" is misdiagnosed** (`:67`). The doc says a sublinear verifier "needs another source of binding". Binding already comes from custody. What is missing is an encoding with distance (Path B).

### 2.4 Fragility: what would break it

Each of the following would turn a passing design into a broken one:

* dropping the |C| range check (the shift-by-p attack);
* checking mass per row but declaring narrower blocks without taking the max span;
* raising CHUNK to p or more;
* reading only multiplicities and not the query pages (the doc correctly warns about substituted leaves);
* letting a nonnegative-distance check slip on paper. The booklet's postcard card enforces δ ≥ 0 only implicitly, through the digit ranges u, v ∈ [0, 99]. Say it explicitly.

---

## 3. Paper executability and redesign

### 3.1 What is unworkable or needlessly heavy on paper

1. **Volume.** The toy needs 5.85M six-digit modular multiplications, 8.8M modular additions, 69,812 multiword multiplications, 337,613 word additions and 14,562 d10 rolls. At 5 s per multiplication and 2 s per addition that is about **13,000 hours (≈6.5 working years) to verify a 2-token pass** that takes about 680 hours to recompute.
2. **The E×E scan over padded slots** is 81–98% of the work. Each node costs 9 multiplications and 9 reductions, and half the leaves are implicit zeros that are still folded.
3. **Three-number scalars.** Every scalar is a triple, so each addition is three modular additions and every comparison compares 18 digits in three groups. That is error-prone.
4. **Partials.** For each of the 39,072 partials the verifier reads it, range-checks it, place-sums it (6 integer multiplications per output) and folds it into a four-axis MLE. These exist only because p is small.
5. **The fraction tree** needs 13 depths of cubic sumchecks and two leaf MLEs over 8,192 leaves, all to verify a table the verifier can look up directly.
6. **Latency.** There are 323 strictly sequential crowd round-trips for the toy and **43,191 for the 70B shape**, each waiting for the crowd to fold tables of up to 2^19 (or 2^37) entries.
7. **Packet custody at scale.** For 70B the verifier must keep about 1.55×10^9 integers, roughly 3 million pages, plus 6.9×10^10 book entries.
8. **No error-detection discipline** for either party. A single slip anywhere in the crowd's round sheets or the verifier's work yields an unexplained reject, and nothing localizes it.
9. **Booklet gaps.**
   * δ ≥ 0 is not stated as an explicit rejection rule.
   * The verifier is told to evaluate `Xdigit(r)` but not reminded that it must first build all K entries.
   * There is no guidance on check digits.

### 3.2 Path A: drop-in redesign (still non-succinct, exact, about 8× cheaper, 8 rounds)

**Field.** Use F_q with **q = 10^18 − 11**, verified prime.

* A scalar is one 18-digit number, sampled as three six-digit d10 groups with rejection only at ≥ q (probability 1.1×10⁻¹⁷).
* To reduce a 36-digit product, write it as H·10^18 + L and use H·10^18 + L ≡ 11H + L; apply once more and finish with one conditional subtraction.
* A field multiplication is 9×9 two-digit cells, the same as one cubic-extension multiplication over the six-digit prime (9 products of 3×3 cells), but with one reduction instead of nine and one number instead of three.
* A field element times a weight is 9×2 cells.
* Soundness per degree is about 10⁻¹⁸, the same as |E|.

**Why the prime size is the lever.**

* The worst dense dot is |Σ_j W·x| ≤ 32768·9999·500000 ≈ 1.64×10^14, below q/2 = 5×10^17. Integer dots therefore fit in the field and the sumcheck relation lifts exactly.
* The partials, signed digits, MASS bound, block geometry and cubic rounds all disappear.
* Attention dots·κ fit for the tabulated shapes, where a·κ < 2×10^6. The doc's bound is 2.8×10^15.

**Statement and packet.** As now, minus all partials and the multiplicity sheet. For every projection the packet carries out, and rem for the rescaled ones. The toy first flight drops from 79,681 to **40,609 integers**.

**Verifier procedure.**

1. **Integer stage sheet.** Run it exactly as now: RMS, RoPE, scores, softmax, value mix, SwiGLU and the residual range checks.
   * Postcards are checked by **direct look-up**: hi = T_hi[u] and lo = T_lo[v].
   * δ ≥ 0 is an explicit rule.
   * For projections, only range-check out (|out| ≤ 500000) and rem ∈ [0, 1000). There is no place-value sum and no Euclidean product.
2. **Roll shared points.** Roll one token point r_t (ℓ(B·T) coordinates; batch members are just more tokens), one output point r_o (ℓ(o_max)) and one batching scalar λ.
   * Each projection i uses the prefixes of r_o that it needs.
   * Sharing points is sound: Schwartz–Zippel applies to each tensor separately, then a union bound.
3. **Compute two values per projection i:**
   * Ẑ_i = Σ_{t,o} eq(r_t, t)·eq(r_o, o)·(1000·out + rem − 500). For the raw classifier, use out itself, the public logits. Cost: n·o multiplications.
   * X̂_i[j] = Σ_t eq(r_t, t)·x[t, j]. Cost: n·k multiplications, computed **once per distinct input** (Q, K and V share one; W1 and W3 share one).
4. **Play one batched sumcheck** over j ∈ {0,1}^ℓ(k_max):
   ```
   Σ_i λ^i Ẑ_i  =  Σ_j Σ_i λ^i · pad_i(j) · W̃_i(j, r_o) · X̂_i(j)
   ```
   * The rounds are quadratic: **8 rounds for stories260K and 15 for the 70B shape, replacing 226 and about 43,000**.
   * At the end the crowd announces one opening w_i per tensor. The verifier checks Σ_i λ^i·pad_i(r)·w_i·X̂_i(r) against the final sum.
   * Optionally, QKᵀ and P·V join the same batch. Their endpoints Q̂ and K̂ come from packet values in T·a work, which cuts native attention from Θ(J·a) to Θ(J + T·a) per head.
5. **Scan the book once**, with no weight-fold sumcheck, no γ and no dyadic layout.
   * Every tensor now has exactly one claim point (r[..ℓ(k_i)], r_o[..ℓ(o_i)]).
   * For each tensor, build the basis tables E_r (columns) and E_o (rows).
   * For each row o, accumulate s_o = Σ_j E_r[j]·W[o, j]: one 18-digit × 4-digit product per **nonzero** weight, skipping zeros and padding entirely.
   * Then compute Σ_o E_o[o]·s_o and compare the result with w_i.
   * Compare copied embedding, gain and frequency rows literally as they pass. Check |w| ≤ 9999.
   * **Additions-only variant:** bucket by decimal digit. For digit place k and digit value v, keep B_{k,v} += ±E_r[j]. That is at most 4 eighteen-digit additions per weight, followed by Σ_k 10^k·Σ_v v·B_{k,v} per row.

**Costs (stories260K, T=2):**

| | Current | Path A |
|---|---:|---:|
| Field multiplications | 650,537 E (5.85M base) | ≈264k (18×4-digit) + ≈17k (18×18-digit) |
| Two-digit pencil cells | ≈53M | ≈6.1M (**≈8.6× fewer**) |
| Integer word multiplications | 69,812 | ≈24,700 (place sums and projection Euclid gone) |
| Polynomial rounds | 323 | **8** |
| Extension draws / d10 rolls | 809 / 14,562 | 19 / ≈342 |
| First flight | 79,681 integers | 40,609 integers |
| Soundness (union) | 2^−46.7 | ≈310/q ≈ **2^−51.5** |

**Soundness sum for Path A:**

* the Ẑ-tensor degrees, Σ(ℓ(n) + ℓ(o)) = 259;
* plus λ (35);
* plus the sumcheck rounds (2·8);
* with no fold term.

**Path A's theorem:** verifier = |W| small multiplications + Θ(B·L·(T(d+h) + H·T²)) cheap integer operations + O(log k_max) rounds, with every packet element touched O(1) times. That is the optimum for any design in which the verifier reads the activations. It still cannot beat re-execution by more than about T·B, so a demonstration must use large T·B, for example a batch of prompts.

**Paper hygiene, required for completeness.**

* Run mod-9 and mod-11 check digits on every product. For q = 10^18 − 11, write H·10^18 + L = H·q + (11H + L), and use q ≡ 8 (mod 9) to check the reduction.
* Recompute every value that feeds an equality test twice, independently.
* For dice, sum two d10 rolls mod 10 per digit to wash out bias.
* The crowd must double-compute each round message before sending it. A crowd error is otherwise indistinguishable from cheating.
* For localization, an interactive bisection over the stage order between two crowd teams is cheap, because the native integer checks are already local.

### 3.3 Path B: the succinct design, cryptography-free (custody plus encoding)

The aim is to stop transmitting the witness while keeping exact integer semantics. The lower bound in `:67` is about *unencoded* tapes, and custody already gives binding, so encode the witness and test proximity.

1. **Witness.** It contains everything the current packet holds except the partials:
   * norm G, y, r; projection out, rem; RoPE outputs and remainders;
   * scores, remainders, a one-hot argmax, ExpCells, sums, probabilities and remainders;
   * attention outputs, SwiGLU cells and residual streams;
   * two-digit limb decompositions for every range-bounded value;
   * LogUp multiplicities.

   Lay it out as a multilinear table of n = 2^m entries with axes (column-family, layer, batch·token, head, channel), so that every selector is a product of eq, LT and GT predicates evaluable in O(m).
2. **Commit physically.** The crowd prints a rate-¼ codeword of the witness as numbered, bound volumes and puts them in custody before any die.
   * Use a Basefold-style **random foldable code**. q − 1 = 2·(…) has 2-adicity 2, and the six-digit p has p − 1 = 2·79·6329 and p² + p + 1 = 3571·280024363, so neither field supports radix-2 Reed–Solomon / FRI.
   * The code's random diagonals are a one-time public table drawn by public dice.
   * Conservative fallback: Ligero-style interleaved RS over arbitrary evaluation points, with O(√n) verifier reads.
3. **Constraints.** Every integer relation becomes a polynomial constraint with |residual| < q/2, so the single-prime lemma now does real work.
   * Matmuls: Thaler sumcheck between the committed X and the book W̃, giving a witness claim and a weight claim.
   * Causal sums and first-max prefix sums: matrix products with public LT/GT matrices, whose MLEs take O(log T) to evaluate.
   * First-max: one range check on δ_ij − P_ij ≥ 0, where P_ij = Σ_{j'>j} a_ij'.
   * Range and postcard membership: LogUp, now justified because nobody reads the queries. After β is rolled, the crowd commits the helper column 1/(β + key) as a second sealed oracle, so that LogUp is one zerocheck plus one sumcheck rather than a log²-round GKR.
   * The RMS bracket (~10^27): split into 10^9-limbs.
4. **Reduce and open.** All constraints batch into one zerocheck (m rounds, degree ≤ 5) and one matmul batch (ℓ(k_max) rounds). This leaves O(1) witness evaluations, combined into one.
   * Open them by Basefold folding: log(4n) rounds, each with a sealed folded volume delivered before the next die.
   * Then make s ≈ 60 random queries, reading 2 entries per layer plus the diagonal table.
   * For instances with n·log n / q > 2^−40 (70B), draw β and the folding challenges from F_{q²} = F_q[i]/(i² − 2). The value 2 is the smallest non-residue, verified.
5. **Book and I/O.**
   * Embeddings: OneHot(x)·Emb as a matmul. The verifier evaluates the one-hot MLE in O(T log V).
   * Logits: the classifier's output tensor is the public y, evaluated in O(V).
   * One scan of W for the weight claims, as in Path A.

**Path B's cost:** |W| + O(T log V + V) + about 3m + log n rounds + O(s·log n + m·#families) field operations. Concretely about 10^4 field multiplications beyond the scan for stories260K, and of the same order for 70B. It is independent of T, B and widths except through logarithms.

**What it costs the crowd:** printing about 6× the witness (the codeword plus folded volumes) and computing sumcheck tables over the witness, still O(1)× the trace.

**Soundness:** the sum of Schwartz–Zippel terms (~deg·m/q), the LogUp term (#leaves/|β-field|) and the proximity term ((1 − 3/8)^s + commit-phase/|ext|). This is about 2^−40 at s ≈ 60. That is a proven unique-decoding-regime figure, not a conjecture.

### 3.4 Path C: pure IP via GKR, and why I do not recommend it for humans

* Making the witness deterministic needs a circuit that *computes* digits, quotients, the integer square root and argmax.
* Digit extraction from a field element is not low-degree, so every activation must live in bit or one-hot digit form from the inputs onward. In one-hot decimal, digit addition and normalisation are degree 2 followed by a linear map.
* Matmuls then become digit-level adder trees, roughly 10²–10³ gates per MAC, and the GKR prover does field arithmetic over every gate.
* The verifier becomes |W|·(a small constant for the digit planes) + depth·polylog with depth ≈ L·10³.
* This is genuinely crypto-free and needs no custody of large objects, but it multiplies the crowd's thirteen centuries by about 100×.

### 3.5 Summary of recommendations

1. **Now:** adopt Path A.
   * Switch to q = 10^18 − 11.
   * Delete the cubic extension, the partials, MASS, the dyadic layout, the fraction tree, the copied-row claims and the weight-fold sumcheck.
   * Batch every projection into one sumcheck with shared points.
   * Scan the book per tensor with one product (or ≤4 additions) per nonzero weight.
   * Add check digits and double computation.
2. **State the honest theorem** in the doc: verifier cost ≥ min(re-execution, |W| + |packet|), and the current numbers sit at or above re-execution.
3. **For the succinct goal,** pursue Path B. It is the direct continuation of the custody model the design already uses: encode the custodied pages, rather than adding a "new source of binding".
4. **For anything 70B-shaped,** add a preprocessing phase: an encoded book verified once, collectively and in parallel. Without it, the |W| lower bound puts one human's verification at millennia regardless of protocol.
