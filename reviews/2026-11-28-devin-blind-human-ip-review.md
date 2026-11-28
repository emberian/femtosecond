# Blind Adversarial Review of Pass-1 Paper Interactive Proof (`Devin`)

- **Reviewer**: `Devin` (isolated blind review session)
- **Date**: 2026-11-28
- **Blinding discipline**: Provided only `START.md`, the Find 6 excerpt, Brian Lacki's 1 August 2004 text, and Pass-1 `HUMAN_VERIFIER.md`, `human_ip.rs`, `human_verifier.rs`, and `stories260k_verifier_booklet.md`, with no coordinator conclusions or access to the rest of the repository.

---

# Adversarial review: a paper interactive proof for a quantized transformer forward pass

Scope reviewed: the protocol document, the worked-example booklet, the IP implementation
(`run`/`run_batch`/`run_with_book`, `Ritual::{copied,dense,exponential,attention,lookups}`,
`weight_fold`, `fraction_tree`, `sumcheck`, `Book::evaluate`), the CLI harness, and the
primary-source article the project responds to. The crate's `model.rs`/`worksheet.rs`
were not in the review bundle, so everything below is a static audit; nothing was executed.

## Headline verdict

The cryptography is honestly and carefully constructed — I did not find a soundness bug
that beats the stated bound, and I verified most of the arithmetic by hand (details
below). **The fatal problem is the headline economics: this is not a succinct proof in
any sense, and for the only sizes where a human could plausibly participate, the
verification costs more arithmetic than the computation being verified.** For the
worked stories260K example the verifier is charged ~650k extension-field multiplications
(≈5.85 million six-digit modular multiplications on paper), ~70k integer word
multiplications, ~338k integer additions, a 264,128-entry book scan, and must take
custody of a packet of ~80,000 integers — to check a forward pass of ~488k MACs. The
interactive-proof machinery buys less than one order of magnitude at the largest
illustrated shape and a *negative* factor (~12×) at the toy size. The document is
unusually honest about this ("the thin-booklet target … remains open"), so the review's
job is to make the gap precise and show which parts of the design are salvageable.

---

## 1. Verifier cost and succinctness

### 1.1 What the verifier actually reads and computes

Three distinct cost pools, all confirmed against the code:

**(a) Packet custody and reading — Θ(trace).** The `Packet` is a literal transcript
of the execution: per layer, two norm responses (`g, y[64], r[64]` per row), seven
`Dense` projections (`partials`, `out`, `rem`), eight heads (`q, qr, k, kr`, causal
rows of scores/remainders/argmax/exp-cells/probs/remainders, `out, rem`), and `T·h`
SwiGLU cells. I decomposed the advertised "39,072 signed decimal column sums" for
stories260K and it checks out exactly: 6·T·o·g per projection =
6·2·(64+32+32+64+172+172+64)·5 layers + 6·512 classifier = 36,000 + 3,072 = 39,072.
Total packet cells for T=2 are ≈80,000 integers; scaling is Θ(L·T·(d+h) + H·T²·a)
before partials, plus 6·T·o·g·(7L+1) partials. For stories15M the stated 1,799,040
partials alone are already a small library; the 70B row lists 725,675,520 partials.

**(b) Integer verification — Θ(trace), and it is re-execution, not spot-checking.**
This is the part the formulas understate if read casually. The verifier does not merely
read the packet: it *recomputes* the expensive integer products itself. In `attention`,
the verifier computes every score dot `(0..h).map(q_b·k_b).sum()` in i128 — that is the
full attention arithmetic. It recomputes every value-mix dot, every RoPE pair
(`a·cos − b·sin`), every `M = 10d + Σx²` via `decimal_product`, and every Euclidean
division certificate via `decimal_product(d, y)`. I reconstructed the advertised
integer-multiply count for the worked example from the printed schedule and got the
same 69,812 (partials bookkeeping 39,072 + Euclidean rescales 6,000 + RMS rows 5,460 +
RoPE 3,840 + scores 1,200 + softmax 600 + value-mix 1,600 + SwiGLU 12,040). So the
schedule is internally consistent — and it confirms that **the verifier performs a
constant fraction of the forward pass's own multiplication work**, because the
IP/sumcheck machinery only ever binds the *matmul partial columns* and the *lookup
multiset*. Everything else — norms, attention, RoPE, SwiGLU, residuals — is verified
by redoing it.

**(c) Field operations — Θ(F) book scan plus linear-in-trace terms.** For stories260K:
650,537 E-mults ≈ 5.85M base multiplications, of which ~524k (one per padded book
leaf) is the terminal streaming MLE over the book — the only genuinely T-independent
part. The projection-verifier terms `u(7g+2)`, `7nk`, the lookup `q+300`, and the
fraction-tree leaf streams are all linear in n·o, n·k, or q.

### 1.2 Against the claim

A verifier-cost target of `|W| + O(|x| + |y|) + polylog(T, B, width)` fails
unconditionally in this model:

- First-flight communication is Θ(trace), not polylog.
- Verifier computation is Θ(trace) integer ops + Θ(F + Σ no + Σ nk + q·polylog) field
  ops.
- This is not a fixable implementation defect — the document's own gap argument is
  correct and worth restating as the tight bound: *if the verifier has random access to
  an unencoded n-cell trace and reads k cells, changing one unread cell defeats
  soundness with probability ≥ 1 − k/n.* With literal transmission and no binding
  device (no commitment, no encoded oracle), **Ω(trace) communication and Ω(trace)
  verifier reading is a theorem, not a bug.** The protocol as implemented is
  essentially optimal *for the custodial-IP model*: it reads each packet cell once and
  spends O(1)–O(few) work per cell.

**Tightest true cost theorem for the implemented design:**
verifier work = Θ(F) book-leaf folds + Θ(|packet|) cell reads + Θ(|packet|) integer
word ops + Σ_projections Θ(no(1+g) + nk + ℓ(k)·deg) + Σ_chunks Θ(q + j²) extension ops
+ Θ(M + μ·M) for the fold, plus 18·10⁶/p·(D + o(1)) expected d10 rolls. Independence
from T and B holds **only** for the F term; every other term is linear or worse in
T·(width)·L and B. That is the honest statement; the formulas in the document support
it term by term (I spot-reproduced 39,072; 69,812; M=B(3T+9L+2) → 53 for T=2,L=5;
μ=19; h=13 depths from 7,660 leaves padded to 8,192; expected rolls
18·10⁶/999983·809 ≈ 14,562).

### 1.3 Concrete human cost

At a generous 30 s per six-digit modular multiplication the worked example costs
~48,000 working-hours of field arithmetic alone — **16–48 working-years of one
verifier's life for a two-token pass of a 288K-parameter model**, before integer work,
book reading, or dice. The document's own 874,327 verifier-years figure for the 70B
shape is consistent. Meanwhile the forward pass itself is ~488k MACs ≈ 680 hours at
the document's 5 s/MAC rate: verification exceeds the verified computation by ~70×
in time. There is no shape at which this is feasible for a single verifier: small
instances are dominated by extension-field overhead (~9 base ops per E-mult on ~488k
effective constraint-points), large ones by the Θ(F) scan. The booklet's individual
steps are all mechanically doable — no step is *unexecutable* — the failure is purely
integration of scale.

## 2. Soundness and forgery attempts

I tried to construct passing forgeries in every place the design invited one.
All were blocked; the reasons matter for the redesign in §3.

### 2.1 Integer-to-field lifting — holds

- Signed digits: `signed_digits` produces d ∈ {−4,…,5} (the doc says [−5,5]; the code's
  actual range is asymmetric, harmless, and the bounds all use |d|≤5). |C| per
  (t,o,g,b) partial ≤ 5·MASS = 249,995 is enforced by `part.unsigned_abs() ≤ 5*MASS`,
  so any two admissible partials differ by ≤ 499,990 < p = 999,983: a forged partial
  cannot be congruent to a different integer mod p. This is the linchpin inequality and
  it is stated and enforced correctly.
- The *other* direction is covered by the block-mass check in `Book::evaluate`
  (`mass ≤ 49,999` per declared block, widest declared span per tensor): it bounds the
  *true* partial by the same 249,995, so the integer discrepancy is also < p. Because
  declared blocks are dyadic intervals aligned to powers of two, checking the widest
  declared span bounds every smaller one — verified; no gap.
- `decimal_product` is 16 base-100 limbs ≈ 10^32. Largest certified product is the RMS
  bracket ~8.2×10^26 and the score residual ~8.2×10^18 — both far inside. No overflow.
- `div_cert`: `d>0 ∧ 0≤r<d ∧ z+⌊d/2⌋ = d·y + r` is a correct rounded Euclidean
  division for signed z including negatives (checked both signs by hand). Divisor
  positivity is enforced everywhere a packet value is used as a divisor (`row.sum>0`,
  `10000+e.e > 0`).

### 2.2 CRT / wrap-around — holds for the implemented design

The document's own counterexample (independent existential remainders defeating CRT)
is exactly right, and the implementation avoids it: it uses a *single* characteristic
p = 999,983 with admission bounds that keep every transmitted quantity and its claimed
value within [−p/2, p/2), so no wrap is available. I verified p³ = 999,949,000,866,995,087
exactly, that 999,984 = 6·166,664 and = 2·499,992 (so the `coefficients` interpolation
constants are exact), and that the trial-division primality claim (to ⌊√p⌋ = 999) is
sufficient.

### 2.3 Lookup / fraction tree — holds

I attempted: (i) residue cancellation — blocked because chunk size q ≤ 900,000 < p, so
per-key net counts lie in (−p, p) and a zero-residue forces exact integer equality of
claimed multiplicity with true count; (ii) numerator-only-zero-at-chosen-β — priced at
deg ≤ q+299 over |E|, matching the S table term q+299+2j+3U (j mix coins + j sibling
folds + 3 per cubic round; I re-derived the per-depth cost ≈ 3i+2 and the sum is
consistent); (iii) substituting leaves — blocked because the verifier re-derives all
leaves from the *actual recorded queries* and re-streams them at the terminal point
(`stream(&z, iter)` over packet-derived fractions), i.e. leaves are authenticated by
custody; (iv) adaptive queries — blocked because the whole packet is fixed before any
coin; (v) poles — β is redrawn until it avoids all 300 table keys, and every legal
query key is one of those same 300 keys, so honest completeness never hits a pole.
The denominator-exclusion denominator p³−300 in the theorem is correct.

One genuine subtlety handled correctly: the key encoding maps the triple (tag, index,
value) *into the three cubic components* of E, which is injective and needs no
compression roll — and the pole test `b == (−tag,−j,−val)` is exactly the E-equality
that makes denominators vanish. Correct.

### 2.4 Sumchecks and weight fold — holds

- Endpoint rule `claim == g(0)+g(1)` implemented as `a[0] + Σaᵢ`; new claim by Horner;
  degrees 2 below `block_log` (block selector constant on low channel bits), 3 above —
  verified against `quadratic_prefix = inner = block_log` and the little-endian fold
  order.
- Projection claim encoding `Σ et·eo·eg·eb·C` matches the summand `ww·xx·gg` with
  `gg[j] = eg[j>>inner]` — the block equality *inside* the sum, as the doc insists.
- The weight-claim point trick is right: `ww(r) = Σ_o eo[o]·W̃(o,r)` equals the book
  MLE at the point (channel-coords r, output-coords ro), so filing `(r++ro, w)` is a
  correct claim on the packed tensor, and `Slice::lift` appends offset bits
  little-endian matching `offset = row·stride + col` layout.
- The common fold is standard: K(r*) evaluated by Horner `Σ γⁱ eq(zᵢ,r*)` (the
  reversed fold is correct Horner order — I checked the indexing twice), W̃(r*) by one
  streaming pass over the book, γ drawn after all M claims are fixed (and after all
  lookup claims, which don't touch the book). Shared across the batch; a second
  member's claims append in issuance order — consistent with `run_batch` and the
  `terminals == 1` test.
- Ordering: every coin is drawn after the message that must precede it (partials →
  points → polynomials → openings → γ; queries+counts → β → root → a → children → t).
  Custody of the entire packet before the first roll removes the only adaptive
  freedom; the code makes this structural since `Packet` is a fully-owned object
  before `run`.

### 2.5 Attention/masking/tie-breaking — holds, with one near-miss worth noting

`row.score[..arg].all(< max)` plus `exponential(max − score[j])` requiring `delta ≥ 0`
for every j gives first-maximum exactly (strict before arg, ≤ after). Causality is
enforced by array *lengths* `arr(a, n=i+1)` rather than explicit masking — correct and
cheaper. RoPE uses the key's own position (`f = i/h·h/2 + (i%h)/2`, paired (even,odd));
`exp` clip convention is canonical (`u=v=e=r=0` iff δ≥10000); softmax denominators are
checked (`sum == Σe`, `sum>0`); probabilities pinned cell-wise by `div_cert`.

### 2.6 Budget, numerically

S = 8,919 for the worked example over p³−300 ≈ 9.9995×10^17 → 2^−46.7 as stated; the
sharper argument (max-of-numerators instead of union) at 7,919 → 2^−46.8 is also
correctly argued, because a *fixed* false statement makes all errors deterministic
before any roll and the fold's γ-term is charged once. One caution for the writeup:
the sharper bound is claimed "against a fixed false statement" — fine — but the plain
union bound is what's tabulated, and both are honest.

### 2.7 Residual nits (not exploitable, worth fixing)

- `Ritual::dense` computes `t = x.len()/s.cols` and then `chunks_exact(s.cols)`: a
  trailing partial row of x would be silently ignored. Every current call site passes
  exact multiples, but add `equal(x.len() % s.cols == 0)` — it is a one-line
  completeness-of-checks fix and the only place I found where transmitted data is not
  fully constrained.
- `xorshift` fallback coins ship in the production binary behind `--dice`'s absence;
  transcripts correctly self-label, but a `--replay` of such a transcript *accepts* —
  consider refusing replay-acceptance of non-dice sessions or stamping them
  "PRACTICE".
- `Live::group` aborts the entire run on one malformed digit line; a reprompt loop
  matches the booklet's "cross out and repeat" semantics.
- Doc/code drift: signed digits are in {−4,…,5}, not [−5,5] as the prose states.
- `arr(&p.rem, 0)` for the raw classifier is correct, but the packet format allows a
  `rem` vector to exist unused for `raw` — rejected by the arr call, fine.
- Completeness caveat is real and only documented: any intermediate activation
  magnitude > 500,000 (plausible for real scores before scaling) makes the *honest*
  packet fail format admission. This bounds the class of provable executions, which is
  fine, but the booklet should say "completeness holds for executions inside the
  admission bounds" at the top, not just in the bound list.

### 2.8 The one structural soundness exposure that survives redesign

The fraction tree's terminal check authenticates the *leaf columns* by streaming them
— good — but the **integer checks themselves are verifier-recomputed, which is the
only thing making the packet trustworthy.** Any redesign that stops the verifier from
recomputing/rechecking each cell must replace that trust with an encoded-oracle test;
a bare "the crowd asserts these digits" replacement reopens exactly the
unbound-leaf-evaluation attack the document correctly identifies (§"Scope of the
thin-booklet gap"). That paragraph is the load-bearing wall of the whole design's
honesty.

## 3. Paper executability and redesign

### 3.1 Is the booklet executable as written?

Mechanically yes, in lifespan no. Per-step audit:

- Every primitive is genuinely paper-feasible: six-digit mod-p folding via the 10⁶ ≡ 17
  rule, the base-100 carry chart, the signed-digit carry table (the printed carry table
  is correct: carry·10 + d ↦ balanced digit + up-arrow), the E³ multiply schedule
  (ad+s, ae+bd+s+t, af+be+cd+t with s=bf+ce, t=cf — I verified it expands correctly
  under u³=u+1), the pair-fold `left + r(right−left)`.
- Unworkable at scale: ~5.85M base multiplications is the verdict of §1.3; the
  sequencing discipline is also brittle — 323 polynomial rounds are strictly serial
  (each roll gates the next fold), one transcription slip anywhere forces rejection
  with no error localization, and the packet itself (~80k integers for T=2) must be
  custody-managed page-numbered — feasible, but a packet for T=15 is ~2M cells and the
  70B one ~10⁹: the *delivery* of the first message alone exceeds the computation it
  proves.
- Fragile: β rejection only at the 300 public poles is correctly handled but the
  booklet must keep hammering "counts before dice"; a human will forget — add a
  physical gate (signed/sealed envelope for the multiplicity sheet, opened before the
  dice cup is touched) rather than a rule.
- Missing for real paper: no per-page checksums. Given custody is the binding
  mechanism, add a per-page "page seal" = sum of page entries mod p computed at
  custody time, so later disputes over altered pages are resolvable without trusting
  memory.

### 3.2 Redesign to actual succinctness

The only exits from Ω(trace) are (a) an encoded oracle or (b) many verifiers. Both are
compatible with the no-crypto, humans-only constraint; crypto is *not* what's needed —
**binding on paper is custody of a fixed string, which is exactly a PCP oracle.**

**Design A — paper PCP (the correct answer to the stated goal).**

1. Express every integer constraint as field equations, using the document's own
   four-prime CRT variant (product 9.83×10^15 > 2·bound for the three measured shapes)
   or keep p=999,983 and move *all* range/divisor facts into the existing
   logarithmic-derivative lookup: add a public range table (tag 3 rows for digits,
   tag 4/5/6 for remainder ranges 0≤r<d for each d ∈ {1000, 10⁴, 10⁶}, which are
   public constant tables). Then the entire forward pass is: *"there exists a wire
   assignment to a public layered constraint circuit C over E, extending the public
   (weights, tokens, claimed logits), that satisfies every local constraint."*
   Existential wires need no range checks on paper — range membership is itself a
   lookup into the public tables.
2. The crowd prints, in addition to the packet, the **low-degree extension of the
   trace**: each wire-column's MLE evaluated on a small grid H^m ⊃ {0,1}^m over E,
   |H| ≈ 32–64, m = log n / log|H| (for a 2M-cell trace, |H|=64, m≈4 → a ~16M-cell
   oracle, ≈8× today's packet print volume — crowd work, not verifier work).
3. Verifier: (i) runs the existing sumcheck/fraction-tree/fold machinery unchanged —
   every terminal claim is an MLE evaluation of a trace column at a random point,
   which becomes **one oracle cell read** instead of a stream over the whole column;
   (ii) runs λ ≈ 45 axis-parallel *line tests* on the oracle (read |H| cells each, check
   low-degreeness along the line) to bind the oracle to a low-degree function;
   (iii) keeps the full Θ(F) book scan, which is the intended |W| term anyway.
   Result: verifier = Θ(|W| reads + |W| folds) + O(λ·(|H|·m) + R·deg + M + μ·M) —
   genuinely polylog in T, B, and trace volume, with all linear work confined to the
   *public* book. Communication stays Θ(oracle) but the verifier never reads it —
   communication-to-verifier becomes O(λ·|H| + R·deg) cells.
   Soundness adds a low-degree-test term (~O(m·|H|/|E|) per line, negligible at
   |E|≈10^18) to the existing budget; the integer-exactness is untouched because the
   constraints are still the same integer relations lifted the same way.

   This is the only design that meets "weight scan + polylog work" with zero machines
   and zero crypto. Its price: the crowd must produce the LDE (≈8–16× packet volume)
   and the protocol gains m·λ field ops of verifier work — still small.

**Design B — committee verification (the sociologically faithful answer).**

The source article's premise is *billions* of humans. Instead of one verifier: the
packet stays custodial and unencoded; every cell check (each `div_cert`, each partial
bound, each postcard lookup) is assigned to one human checker who signs their check;
the coordinator runs only the dice, the sumchecks, the fraction tree, and the book
scan's terminal value — i.e., Θ(F) + polylog coordinator work, O(trace/checkers)
each. Soundness then rests on "at least the assigned checkers are honest", which is
weaker than the single-verifier guarantee but matches the original project's actual
trust model (it already trusts billions of executors). This variant needs *no new
mathematics* — the existing checks partition cleanly because each is already O(1) per
cell — and it is the only version that finishes in a human lifetime for non-toy
shapes.

**Concrete cuts to adopt in either design:**

- Keep the packet but let the verifier *not* recheck what is already field-proven:
  today the partials are both transmitted and sumcheck-verified — necessary — but the
  norm `y,r`, RoPE `dst,rem`, score/prob arrays are transmitted *and* recomputed;
  under Design A those become un-read oracle cells; under Design B, one checker each.
- Book scan is Θ(F) with F ≈ 2×|W| (dyadic padding). Halve it by packing tensors
  contiguously and handling each tensor's own padding inside its slice (already the
  layout) — the residual waste is the per-tensor pow2 stride on columns; for the
  printed book, allow "ragged" printed rows plus an explicit per-tensor padded-length
  in the header so no zero-padding is ever physically transmitted.
- Fix the `x.len() % s.cols` check (§2.7).
- Rejection-sampled dice have no finite worst case; for paper, pre-agree a cap
  (e.g., 40 groups per scalar → P(abort) < 10⁻²⁶) so a session can be bounded.
- Version every protocol object (`PAPER-WEIGHTS-1` exists; add `PAPER-PACKET-1`,
  transcript format version) since replay correctness depends on byte-level layout
  conventions.

### 3.3 The deeper point (worth saying plainly)

The document already contains the key sentence: custody of the unencoded pages *is*
the binding, and "the present cost theorem relies on custody and processing of those
pages." So the implemented protocol is best understood as **an integer-exact,
cryptography-free interactive reduction of a forward pass to one weight-book
evaluation — with verifier cost Θ(|W| + trace)** — not as a succinct proof. That is
still a real and interesting object: it is the cleanest existing "certificate that the
whole was done right" for the Orion's-Arm setting, and its error analysis is careful
and, as far as I could push it, correct. But the artifact's honest title is
"checkable worksheet", not "succinct proof". The two redesigns above are the only
routes I can see to the stated target, and both are buildable out of the machinery
already present; Design A keeps the single-verifier story, Design B keeps the
single-lifetime story, and only B scales.
