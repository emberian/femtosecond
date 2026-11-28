# The thin verifier: a whole forward pass checked against the book, with no packet

Status on 2026-11-28: the protocol below is implemented for the 98,816-parameter hand model (`src/thin/`),
prover and verifier, and its tests pass. It is **not finished**: the verifier's pencil operations are
instrumented in the code but the count has not been run, there is no printed booklet, and no blind reviewer
has tried to forge. Those are listed in [`OPEN.md`](OPEN.md). Nothing in this file is a measured cost.

## What is proved to the verifier

Public statement: the printed model (ternary sign matrices, embedding digits, biases), a token sequence of
length T, a set of positions, and for each of those positions all 512 raw integer logits. The crowd is the
prover. The verifier holds the book and dice. The crowd sends **no first message**: no worksheets, no
intermediate values, no quotients. Every prover message is the answer to a die roll.

This is the protocol of Goldwasser, Kalai and Rothblum (STOC 2008) in the multilinear form of Thaler
(CRYPTO 2013; *Proofs, Arguments, and Zero-Knowledge* section 4.6): the forward pass is written as a layered
circuit in which every array is a deterministic function of the arrays below it; a claim about one evaluation
of an array's multilinear extension is reduced, by one sum-check, to claims about the arrays it reads; the
last claims are about the book and about fixed public arrays, which the verifier evaluates alone. GKR's own
point (their section 2) is exactly ours: there is no committed string, so the prover is made to recursively
prove each value it claims. The whole sequence is one circuit (the token axis is a data-parallel axis in
Thaler's sense, section 4.6.7), so the book is read once however long the sequence is.

## The one new idea: characters instead of bits

The design left by the earlier subagent lowered the model to a Boolean circuit: two's-complement adders,
carry-save trees, Kogge-Stone prefix adders, about 38 to 45 gate layers per transformer layer and, by its own
estimate, some 450,000 extension multiplications of wiring evaluation. That design was never built, and its
cost is dominated by adding 64 numbers in binary.

What is built instead never decomposes a sum. The field is F_p with **p = 700001**, and p - 1 = 7 x 10^5, so
F_p contains roots of unity of order 2^(k+1) and 5^(k+1) for every decimal place k <= 4. An integer wire V is
carried as its characters r^V for those roots r. Then:

- **A ternary dot product is a product.** r^(sum of s_j x_j) is the product over j of
  (1 + pos_j (r^(x_j) - 1) + neg_j (r^(-x_j) - 1)), where pos and neg are the book's sign indicators. A
  binary product tree of depth 6 multiplies 64 leaves. No carries exist.
- **A decimal digit is a degree-five readout.** From (-1)^V and zeta^V (zeta of order 5) the one-hot
  indicator of the units digit of V is a product of a linear form and a quartic. Multiplying the higher
  characters by the inverse of that digit's contribution exposes the next digit. Four such levels read
  V + 10^4 completely, and the parity of the fifth digit is the sign of V.
- **Rounding, striking and clipping are formulas on one-hot digits.** "Add half, strike a digit, restore
  the sign, clip to 99" is a short polynomial in the one-hots, the sign bit and two carry indicators
  (`src/thin/gates.rs`). The DecNorm threshold [S > 400] is the fifth-digit parity of S + 9599.
- **The quarter-square card disappears into exponentiation.** For a product a b with a given by its two
  decimal digits, r^(a b) = (r^b)^(units of a) x ((r^10)^b)^(tens of a): each factor is a one-hot selection
  among the first ten powers of a character of b.
- **Delays are a public kernel.** x(t - lag) is the contraction of x against the indicator [a = s + lag],
  whose multilinear extension has a closed form the verifier computes in O(log T).

The model was designed for decimal pencil arithmetic; a field whose multiplicative group contains 10^5 is the
proof-side counterpart of that choice. The head needs none of this: logits are at most 39,104 in magnitude,
below p/2, so the head is one matrix-product sum-check (Thaler's MatMult) over the field.

## Order of play

1. The statement is on the table. The verifier rolls a point z in E^(9 + log T) and evaluates the multilinear
   extension of the claimed logits there (work proportional to the claimed outputs).
2. For each group of arrays from the head down to the embedding: if several claims are pending on the
   group's outputs, the verifier rolls combining coins; the crowd answers one polynomial per round (its
   coefficients except the linear one, which the verifier derives from the running sum); the verifier rolls
   the round's coin after the polynomial is on paper. After the last round the crowd states the value of
   each array read at the final point, the verifier evaluates the group's formula on those values and the
   public arrays itself and compares with the running sum, and the stated values become the next claims.
   Two claims on one array at one point must agree exactly.
3. When only book arrays remain, the verifier reads the book once. A sign matrix evaluated at a point costs
   additions inside each row and two multiplications per row, because the entries are -1, 0, +1.

## Field and coins

Arithmetic is in E = F_p[X]/(X^2 - 3) or F_p[X]/(X^3 - X - 2) (both irreducible; the tests exhaust all p
candidate roots). A base coin is six ten-sided dice: the first is rerolled while it shows 7, 8 or 9, giving a
uniform integer in 0..699999. A coin in E is two or three base coins. The coin set C has |C| = 700000^D
elements for D = 2 or 3 (4.9 x 10^11 and 3.43 x 10^17).

## Soundness

**Claim.** Let the statement be false: some claimed logit differs from the model's. For any strategy of the
crowd, adaptive and computationally unbounded, the verifier accepts with probability at most S / |C|, where
S is the sum over the verifier's random tests of the following numerators:

| Test | Numerator (bad coins) |
|---|---|
| First point: two distinct multilinear polynomials in n = 9 + log T variables agree | n |
| One sum-check round whose polynomial has degree d | d |
| Combining m > 1 pending claims on one group with powers of one coin and one coin per point | m |

**Proof sketch (standard, per Thaler Proposition 4.1 and section 4.6.5).** Every array above the book is
*defined* as a function of the book and the tokens; the crowd never chooses it. Call a claim (array, point,
value) false if the value differs from the true multilinear extension there. (i) If the statement is false
the first claim is false except when z is a root of a nonzero multilinear polynomial: probability at most
n/|C|, since each coordinate is drawn from a set of size |C| (Schwartz-Zippel on the product set). (ii) A
random combination of claims of which at least one is false is a false sum except on the roots of a nonzero
polynomial of degree below m in the combining coin. (iii) In a sum-check with a false running sum, the
polynomial sent either differs from the true one, and then agrees with it at the coin with probability at
most d/|C|, or the running sum stays false. (iv) At the end of a group the verifier's own evaluation of the
gate formula equals the running sum only if some stated read value is false (public arrays are computed, not
stated), so a false claim survives on a lower array. (v) Claims on the book are checked exactly. A false
statement is therefore accepted only if one of the listed tests hits a bad coin; the union bound gives S/|C|.
Because the per-round coin is drawn after the round's message is written, adaptivity does not help. Honest
play is accepted always. S is tallied by the verifier code as it runs (`Stats::soundness_numerator`).

**What this proof does and does not cover.** It is soundness of the protocol *for the circuit*. That the
circuit over F_p computes the integer model is a separate fact with separate evidence: each gate formula is
tested against integer arithmetic over its whole admitted input range (`src/thin/gates.rs` tests: all 19,999
inputs to round-and-clip, all score differences near the clipping window and a sweep to +-156,816, all 991
residual values, all 3,961 norm sums), the assembled circuit reproduces the worksheet executor's 512 logits
at every position on model-generated sequences, and the ranges are the model's worst-case bounds (raw sums
at most 6,336 < 10^4, DecNorm sums at most 3,960 so only two thresholds occur). It is tested, not proved as a
theorem, and it is not machine-checked.

**Numbers seen so far.** The only measured facts are test assertions: for sequences up to 11 tokens the
tallied bound S/|C| is below 10^-5 in the quadratic field and below 10^-11 in the cubic field. The exact S,
the round count, the number of dice and the verifier's operation counts have not been printed; do not quote
any until `Report` has been run and recorded.

## Verifier cost: what is expected, unmeasured

Three parts. (a) The book scan: about one addition per nonzero sign, two multiplications per matrix row, and
one multiplication per embedding digit of a token that occurs; independent of T except through the embedding
rows used. (b) The first claim: proportional to the claimed outputs. (c) The reduction: for each of roughly
a few hundred groups, (number of rounds) x (degree) for the round checks, plus one evaluation of the group's
formula. Part (c) grows with log T only through the number of rounds. The formula evaluations in (c) are the
term most likely to dominate and to need restructuring; that is the first thing the count should show.

## Evidence in the repository

`cargo test --release --lib thin::` (run on the build host, all passing at this commit except as noted):
field, root towers and irreducibility; every gate formula against integers; a toy circuit with every message
altered in turn; the circuit against the worksheet executor at T = 1, 4, 13; honest sessions accepted in
both fields; rejected: a logit off by one, off by p, a swapped pair, a changed token (exactly when it changes
the claimed row), a verifier book with one flipped sign. A test that alters prover messages one at a time
across a whole session passed on an earlier token fixture and has not been rerun since the fixture changed.

One thing the tests taught: uniformly random token ids drive this model's residual stream to zero, so a
forged statement about them is indistinguishable from a true one and tests on them prove nothing. The
fixtures are now sequences the model itself continues.
