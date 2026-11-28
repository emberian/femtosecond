# A proof after each inference step

`femtosecond prove-run` publishes a certificate after the embedding, after each transformer layer, and after the classifier. It has two parts. The **head** is a bounded object: the instance, a running accumulator of about 600 bytes, and two WHIR arguments that settle the accumulator's deferred claims. The **step records** are one per completed step, and they grow with the computation. A verifier that starts from nothing must read every record. A verifier that already checked a head reads only the records after it and keeps only the newest head. The prover keeps nothing of an earlier step: its whole continuation state is the head, the current activation array, and the model.

So the accumulator folds, and the public history does not. The exact line between the two, and why this backend cannot move it, is in [What does not fold](#what-does-not-fold).

## Measured on stories260K

The 18-token prompt produced 512 final-position logits. Every integer matched the independent worksheet executor. Token 338, `" She"`, had the largest logit, $17{,}666{,}054$ in raw units, or $17.666054$.

Bytes of the published file after each step, before and after the fold. "Before" is the previous format (`femtosecond.incremental.whir.v1`: four WHIR openings per layer, every weight claim kept in a growing list). The head column is the bounded object alone.

| Completed step | Standalone certificate, before | Standalone certificate, now | Head alone, now |
|---|---:|---:|---:|
| Embedding | 568,564 | 515,535 | 322,451 |
| Layer 1 | 1,397,751 | 1,087,707 | 321,507 |
| Layer 2 | 2,219,994 | 1,657,623 | 318,595 |
| Layer 3 | 3,043,677 | 2,232,275 | 319,651 |
| Layer 4 | 3,869,600 | 2,802,319 | 318,627 |
| Layer 5 | 4,697,891 | 3,376,683 | 319,907 |
| Classifier | 4,981,038 | 3,558,423 | 237,955 |

A layer adds 825,699 bytes before and 572,738 bytes now (means over the five layers), a reduction of 30.6%. The head does not grow. The running accumulator inside it is 609 bytes after a layer and 409 bytes after the classifier.

Where the bytes of one layer record go (means over the five layers, from `femtosecond inspect`):

| Component | Before | Now |
|---|---:|---:|
| Sumcheck messages (row-dot 4,880, gates 27,752, causal 20,168, lookup 8,529) | 61,329 | 61,329 |
| Claim-fold sumchecks and the two folded trace values | 0 | 2,082 |
| Raw arena opening, $2^{21}$ elements | 306,933 | |
| Inverse arena opening, $2^{20}$ elements | 289,266 | |
| Both arenas in one WHIR argument, $2^{21}$ each | | 425,008 |
| of which the 213 queries into each of the two initial Merkle trees | | 235,997 |
| of which the four later WHIR rounds | | 188,051 |
| Input boundary opening, $2^{11}$ elements | 84,030 | 84,222 |
| Output boundary opening, $2^{11}$ elements | 84,043 | 0 |
| Three Merkle roots | 96 | 96 |
| **Layer record** | **825,699** | **572,738** |

Every query reveals a Merkle leaf of 16 field elements, 256 bytes, so 213 queries cost 54,536 bytes of leaves in any tree, however small. That is why the opening of a 2,048-element boundary costs 84 KB. The head carries one such opening for the live boundary (84,536 bytes) and the settlement of the single folded weight claim (233,272 to 236,184 bytes).

Prover and verifier time on a shared 32-core host, six Rayon threads, 16 GiB cap, release profile, three alternating runs of each format:

| | Before | Now |
|---|---:|---:|
| One layer: witness, commitments, reductions, openings (mean of 15) | 1,136 ms | 1,368 ms |
| Whole run from startup, with a publication after every step (mean of 3) | 6.57 s | 7.70 s |
| Peak prover memory | 407 MB | 602 MB |
| Verify the complete standalone certificate, including parsing | 78 to 91 ms | 63 to 76 ms |
| Verify the embedding and first layer | not re-measured | 21 to 24 ms |
| Verify five new records against a trusted layer-1 head | n/a | 56 to 64 ms |

The fold costs the prover 20% more time per layer and 48% more memory: it pads the inverse arena to the size of the raw arena, and it runs one extra inner-product sumcheck over the two arenas together. Model loading, quantization and the initial WHIR commitment took 54 to 82 ms; the weight state is 40,403,194 bytes, the manifest 315 bytes, the activation array 16,392 bytes and the boundary root 32 bytes. Per-step timings, digests and sizes are in the [example manifest](examples/stories260k_incremental_manifest.json).

## Run and resume

Use the release profile for the public proof format. The example uses the 512-token vocabulary and the same prompt as the worksheet measurements.

```sh
cargo run --release -- commit-model \
  --model stories260K.bin --out manifest.json --state weights.state

prompt='Once upon a time, there was a little girl named Lily.'
cargo run --release -- prove-run \
  --model stories260K.bin --tokenizer tok512.bin --w-state weights.state \
  --prompt "$prompt" --checkpoint-after-layer 1 \
  --out layer1.proof --head-out layer1.head --boundary-state layer1.activations

cargo run --release -- verify --manifest manifest.json --proof layer1.proof

# A successor that holds the 320 KB head and the activations, and no step record.
cargo run --release -- prove-run \
  --model stories260K.bin --tokenizer tok512.bin --w-state weights.state \
  --prompt "$prompt" --resume layer1.head --resume-boundary layer1.activations \
  --out tail.proof --head-out final.head

# A verifier that already checked layer1.head reads only the new records.
cargo run --release -- verify --manifest manifest.json --proof tail.proof --from layer1.head

# Byte accounting of a standalone certificate, as JSON.
cargo run --release -- inspect --manifest manifest.json --proof layer1.proof
```

`--resume` also accepts a standalone certificate (`layer1.proof`). The output then carries all records from the embedding on and verifies without `--from`. `femtosecond head --proof X --out Y` drops the records of any certificate. `tail.proof` alone does not verify: `verify` without `--from` accepts only records that start at the embedding.

`--checkpoint-after-layer` counts **completed layers**. Zero selects the embedding. Five selects the fifth layer of this checkpoint. Omitting the option includes final RMSNorm and the classifier. The default is `last-position`. With `--output-mode all-positions`, the public logits contain one vocabulary row per prompt token. Both modes expose the unrescaled worksheet classifier output in units of $10^{-6}$. Tokenization inserts BOS. The verifier's public input is the resulting token vector, so a reader with an intended text prompt should compare those IDs.

## Model commitment

The importer uses the existing binary32 milli-quantizer and checks that every quantized weight fits the signed three-group domain. `commit_model_weights` reserves each tensor in a `PowerOfTwoArena<Field128>`. Reservation order is embedding, then for each layer attention gain, Q, K, V, O, feed-forward gain, W1, W2 and W3, then final gain, RoPE real, RoPE imaginary, and the independent classifier when present. A tied classifier uses the embedding reservation.

Each matrix is row-major. The independent token, vocabulary, hidden, head and within-head axes have their own power-of-two padding. In a feature axis, logical feature $h d_h+e$ occupies $h\,2^{\lceil\log_2 d_h\rceil}+e$. Thus a 48-component head occupies 64 slots. This layout applies to both axes of the appropriate weight matrices and to the residual stream. All padding uses field zero. The arena sorts slices by decreasing size and uses reservation order on ties, then rounds the combined length up to a power of two. The verifier reconstructs every offset and arity from the dimensions alone. The 260K checkpoint has 49 reservations containing 264,128 logical values, 344,768 axis-padded values and 524,288 field elements in the completed arena. Its layout routine allocates metadata proportional to the tensor count. Each packed arena is limited to $2^{28}$ field elements.

The upstream unique-decoding IRS committer has zero out-of-domain samples. For one input vector, `Config::commit` therefore emits exactly the 32-byte Merkle root through `ProverState`. The offline state saves the packed field vector, encoded IRS matrix, upstream Merkle witness and manifest. Every opening starts a fresh, instance-bound Spongefish session with that root as the first prover message. The verifier requires the exact published bytes, calls `receive_commitment`, verifies the WHIR argument and its deferred `FinalClaim`, and checks end-of-input for both NARG messages and hints. This use of a standalone root depends on the selected decoding mode. The list-decoding configuration also exchanges transcript-dependent out-of-domain evaluations.

## The running accumulator

After step $s$ the accumulator is five things: the step count, a 32-byte transcript digest $c_s$, the 32-byte commitment $B_s$ to the live activations, the evaluation claims that step $s$ made on $B_s$ and has not yet opened, and **one** evaluation claim $(r_s, v_s)$ on the static weight arena, meaning $\widetilde W(r_s)=v_s$. On the measured run this is 609 bytes. Nothing in it grows with $s$: the pending list has one claim after a layer and at most one more than the sequence length after the embedding.

Step $s+1$ reads the accumulator and produces a record and the next accumulator. Three claim lists are folded or deferred.

- **Weights fold, without bound.** The step makes new claims $\widetilde W(z_j)=y_j$ at verifier-derived points (11 per layer here). The list $[(r_s,v_s),(z_1,y_1),\ldots]$ is bound into the transcript, a challenge $\gamma$ is drawn, and with covector $A=\sum_j\gamma^j\,\mathrm{eq}(z_j,\cdot)$ the whole list becomes the single statement $\langle W,A\rangle=\sum_j\gamma^j y_j$. An inner-product sumcheck reduces it to $\widetilde W(r_{s+1})=v_{s+1}$ and $\widetilde A(r_{s+1})$, and the verifier evaluates $\widetilde A(r_{s+1})$ itself in $O(k\log n)$ field operations. This is `fold_claims`. It costs 19 sumcheck rounds, 944 bytes, for the $2^{19}$-element weight arena. All claims ever made on the weights are now one claim, and the head settles that one claim with one WHIR argument. The weight commitment never changes, so this fold needs no homomorphism: it is a random linear combination of claims on one committed vector.
- **The two trace arenas fold into one argument per step.** The raw and inverse arenas are fresh commitments, made in two phases because the lookup challenge comes between them. They are padded to a common size and treated as the two halves of one virtual vector. The 2,127 claims of a layer on both are folded by the same `fold_claims` to one point. The prover sends the two arena values at that point, the verifier checks that they recombine to the folded value, and one WHIR argument opens both commitments there. Upstream WHIR takes a random linear combination of the two vectors, queries **both** initial Merkle trees at the same positions and runs the later rounds once. Both witnesses are dropped when the step returns.
- **The boundary is opened once.** $B_s$ is the output of step $s$ and the input of step $s+1$. Step $s$ leaves its output claims pending in the accumulator. Step $s+1$ opens $B_s$ once for those claims together with its own input claims. The head carries an opening of the pending claims on the live boundary, which the next step supersedes.

The digest chains everything: $c_{s+1}$ is squeezed after the step's public data, both roots, every sumcheck message, the folds and digests of all four claim lists have been absorbed, and each WHIR session is bound to that digest, its roots, its points and its claimed values. A checkpoint after the classifier binds all public logits into that step before any reduction challenge. At an aligned slice, the prover accumulates the equality weights only in that slice, and the verifier evaluates the same linear form with the fixed address bits restored. The local sumcheck convention places the least significant bit first. The upstream implementation recurses on the highest bit first, so the adapter reverses the lifted point.

For step zero, the verifier fixes each embedding row address to its public token ID and tests equality with the corresponding boundary row. Subsequent steps take the previous boundary as their exact input and commit the next boundary as their output. `advance_layer` also accepts materialized worksheet results, including the seven projection accumulators, RMS rows, causal score divisions and value-mix accumulators. `advance_classifier` accepts materialized raw logits. The reducer uses fresh sumchecks to authenticate the products.

## What a head certifies, and to whom

`verify_extension(manifest, trusted_head, checkpoint)` checks the records after `trusted_head` and then the new head. It never reads an older record. Its guarantee is conditional, and the condition is the whole point:

> If the accumulator in `trusted_head` is true (its weight claim and pending boundary claims hold for the committed vectors, and its digest is the digest of an accepted prefix), and the extension is accepted, then the steps in the extension were computed correctly and the new accumulator is true.

The settlement in the new head is what makes the new accumulator true, and by the soundness of the fold it also makes the old weight claim true. So a party that follows the computation checks each record once, keeps one head, and can discard every record and every earlier head. Its storage and its work per step are constant: one record and one head, 893 KB per layer on this model.

A party that did **not** follow gets nothing from a head alone. The head's two WHIR arguments show that the accumulated claims hold. They do not show that the claims are the right ones, because the digest $c_s$ cannot be recomputed without the records. Such a party runs `verify` on the full list of records, or relies on someone who did (a witnessed bulletin board, section 2.5 of [HORSESHIT.md](HORSESHIT.md)). `verify` on a head without records fails, and so does `verify` on an extension without its predecessor.

This is exactly the guarantee of an accumulation scheme. In the definitions of Bünz, Mishra, Nguyen and Wang, knowledge soundness reads: "If a new accumulator acc′ passes the verifier's and decider's checks, then an efficient extractor can find a valid input and old accumulator that explains acc′" (ePrint 2024/474 section 2; the formal version for ARC is ePrint 2024/1731 definition A.3). The verifier's check of every step is a hypothesis, not a consequence. The step records are the accumulation proofs, `verify_extension` is the accumulation verifier, and the head's settlement is the decider. Bounded proofs for a party that saw nothing come only from proving the accumulation verifier inside the next step, which is the subject of the next section.

## What the prover retains and hands over

During a step the prover holds that step's witness columns, the two trace arenas with their codewords and Merkle trees, and the live boundary. When `advance` returns, the trace is gone. Between steps it holds:

| Item | Size on stories260K | Grows with steps |
|---|---:|---|
| Running accumulator | 609 bytes | no |
| Live activations (and their recomputable commitment) | 16,392 bytes | no |
| Model and reusable weight state | 1.06 MB and 40.4 MB | no |
| Step records | 572,738 bytes per layer | yes, but never read again |

The records are published and then are nobody's obligation: the prover does not open, fold or consult an earlier record or witness, at any later time. Nothing is deferred to a settlement that needs old witnesses. The only deferred claims are on the static weights and on the live boundary, both of which the prover holds anyway.

A successor needs the head (or only its accumulator), the activation array, the model and the weight state. `StepAccumulator::resume` does not read a record. It recomputes the boundary commitment from the activations and compares it with the head, then evaluates the weight claim and every pending boundary claim against its own vectors, so a head it cannot later settle is refused at handoff. The successor's records extend the predecessor's; `Checkpoint::prepend` joins them into a standalone certificate again. The commitment supplies integrity. Replication of the current activation values and the model supplies availability.

## What does not fold

**The step records.** Each layer commits two fresh vectors, and a fresh verifier must be convinced that the claims made on them hold. On this backend that takes, per layer, the sumcheck messages (63 KB) and a proximity argument for the two new Merkle roots. Three separate facts set the size.

1. *A Merkle root is not additively homomorphic.* Nova folds two committed witnesses by having the verifier compute $\overline W\leftarrow\overline W_1+r\,\overline W_2$ from the commitments alone (Kothapalli, Setty, Tzialla, ePrint 2021/370, construction 1; "we require a commitment scheme for vectors over $\mathbb F$ that is additively homomorphic and succinct", section 2.1). HyperNova's multi-folding does the same with $C\leftarrow\sum\rho^k C_k$ over "an additively-homomorphic commitment scheme for multilinear polynomials" (ePrint 2023/573, construction 1). The root of the Merkle tree over $f_1+r f_2$ is not a function of the roots of $f_1$ and $f_2$. The only way to tie a combination to its parts is to open the parts at random positions. That is what the first round of a batched WHIR argument does, and it is the 236 KB of initial-tree queries in the table above: 213 positions in each of two trees, because unique decoding at rate $1/2$ gives $-\log_2(3/4)=0.415$ bits per query and the configuration asks the queries for 88 bits.
2. *Hash-based accumulation has the same per-step queries.* ARC (Bünz, Mishra, Nguyen, Wang, ePrint 2024/1731) and WARP (Bünz, Chiesa, Fenzi, Wang, ePrint 2025/753) keep a bounded accumulator for Reed-Solomon or general linear codes with unbounded depth. Their accumulation verifier opens $t=\lambda/(-\log_2(1-\delta))$ Merkle paths in every input oracle at every step (ARC theorem 6.2; WARP table 1 gives $(1+\ell_2)\,t$ paths for $\ell_2$ old accumulators). For Reed-Solomon at rate $1/2$ the largest proven radius is the unique-decoding one, so $t$ is the same 213. What they defer to a decider that runs once is the rest of the proximity test, which here is the 188 KB of later WHIR rounds. In exchange the prover commits one more full codeword per step and keeps the accumulated codeword and its tree as witness, and the per-step verifier also opens $t$ paths in the old accumulator. Neither paper has an implementation or byte counts (WARP section 2.9: "We leave such efforts to future work"). Used without recursion on this model they would replace a 573 KB record by roughly 260 to 350 KB (arithmetic from their formulas and the Merkle path sizes measured here, not a measurement), still one record per step.
3. *Both schemes, and Nova, get bounded proofs only by recursion.* Their soundness needs the accumulation verifier to have accepted every step. A party that saw no step is convinced by a proof that the verifier accepted, produced inside the next step's constraint system: "each PCD step recursively proves that the accumulation verifier accepts" (WARP section 1), and in Nova the step circuit "includes a circuit for the computation of the verifier in the non-interactive folding scheme" (section 1.2), about 20,584 R1CS constraints of which 12,362 are elliptic-curve scalar multiplications (figure 1).

**What recursion would cost here.** The verifier of one layer record makes, by count from `femtosecond inspect`:

| Work of the step verifier, one layer | Count |
|---|---:|
| BLAKE3 compressions for Merkle leaves and paths, trace argument | 10,874 |
| BLAKE3 compressions for Merkle leaves and paths, boundary argument | 1,681 |
| SHA-256 compressions of the sumcheck transcript | 8,121 |
| BLAKE3 input bytes of the digests that bind the claim lists | 804,320 (about 13,400 compressions) |
| Duplex-sponge permutations inside the two WHIR sessions | not measured |

A revealed leaf is 256 bytes, four 64-byte blocks, and a Merkle parent is one block (BLAKE3 specification, sections 2.4 and 2.5). The compression function is 7 rounds of 8 quarter-rounds on 32-bit words: 336 additions modulo $2^{32}$, 224 XORs and 224 rotations. This repository's constraint language is quadratic gates and a three-digit lookup over a 128-bit prime field, with no bitwise primitive. The one arithmetization with a width I could read, Plonky3's BLAKE3 AIR, uses one row of 9,168 columns per compression at degree 3 and is written for 31-bit fields. At that width the 12,555 Merkle compressions alone are $1.15\times10^{8}$ committed cells per layer. The layer's own raw arena is $2^{21}$ cells. So a layer that also verified its predecessor would commit about 55 times its present raw arena for Merkle hashing alone, and the proof being verified would then be that much larger itself, with deeper trees. That is before the SHA-256 transcript (no constraint count measured; arkworks' BLAKE2s gadget, a 10-round relative, is 21,792 R1CS constraints per compression) and before the claim digests, which a recursive design would have to remove. None of this is built or measured beyond the counts above.

**The open problem, stated once.** For in-circuit Merkle hashing to cost no more than the layer's own raw arena, a compression may cost 167 committed cells ($2^{21}/12{,}555$); the available arithmetization is 55 times over that. Either the step verifier's hash count falls by that factor at the same security (a lower code rate and list decoding reduce $t$, but the proven Reed-Solomon bounds at rate $1/2$ do not, and ARC's quoted 32 openings per step assume rate $1/16$ and a proximity-gap conjecture), or a hash with a cheap arithmetization over this field replaces BLAKE3 and SHA-256, which changes the hash assumption. Until one of those is done, the standalone certificate grows by one record per step and only the accumulator is bounded.

**The remaining constant factor.** Without recursion and without any new assumption, the later WHIR rounds of several steps can share one argument if the prover keeps the trace witnesses of those steps until it is produced. With a window of $k$ steps a layer record would be about $63+236+84+188/k$ KB, so at most 33% below the present 573 KB, for a prover that retains $k$ layers of witness (67 MB of committed field elements each here, before their codewords, or the activations to recompute them). This is not built: it trades the property above, that nothing old is ever needed, for a bounded saving.

## Arithmetic reductions

All operations below use upstream `Field128` with the identity embedding. The verifier constructs the entire tensor schedule independently. For each arity it batches the pointwise quadratic and linear identities as a random linear combination, weights by multilinear equality at a fresh point, and runs the degree-three sumcheck. It authenticates every terminal as a trace, inverse, static weight, boundary, public value or exact public view. Broadcasts drop coordinates, transposes permute them, and summing a Boolean axis fixes each summed coordinate to $1/2$ with the matching factor of two.

- **Projections and residuals.** Each layer runs seven row-dot reductions. At a random output point, Thaler's reduction uses the two input tensors in $O(mk+nk)$ field operations for an $m\times k$ by $n\times k$ row product. It binds all three terminals. The quotient and remainder satisfy $Z+500=1000Q+R$ and $0\le R<1000$. Both residual additions use the actual connected outputs. The final classifier uses the same row-dot reduction with raw integer output.
- **RMSNorm.** The relation sums committed squares across the full padded feature axis, adds the public epsilon, and enforces $G^2 M+\Delta_{lo}=d\,10^{12}$ and $(G+1)^2 M-1-\Delta_{hi}=d\,10^{12}$. Base-1000 range proofs establish nonnegative $G$ and slacks. Two product columns bind the gain and activation to the normalization division with divisor $10^6$.
- **RoPE and attention.** Even and odd component views select the real and imaginary inputs. Integer rotation products use the checkpoint frequency tables and rounded division by 1000. GQA head indices and component padding come from the manifest. Each head has a masked QK product on $j\le t$. The reducer partitions this triangle into the diagonal and one piece per possible highest differing address bit. A strict piece fixes the query bit to one and key bit to zero, shares the higher bits, and leaves the lower bits independent. It partially evaluates those lower bits before sumcheck over the shared prefix and component axes. On a shared bit, combining the two equality weights gives total mass $a b+(1-a)(1-b)$ and normalized one-weight $ab/[ab+(1-a)(1-b)]$. Both sides redraw a point if any normalizer vanishes. The piece masses reconstruct the original output probe. This takes $O(T d_h\log T)$ prover field work per head using the materialized scores and avoids filling future dot products. Value mixing uses a row-dot reduction against the transposed V view.
- **Softmax and SwiGLU.** A Boolean one-hot, active maximum selector per causal row forces an attained maximum. Every active score difference is nonnegative. The clip bit proves either a base-100 postcard split or a nonnegative excess over 10,000. Paired table reads bind both index and value. Division by a variable denominator constrains its halved value and parity, the quotient, remainder and nonnegative complementary slack $D-1-R$. Inactive probability cells are zero. Empty padded rows use a public unit denominator. SwiGLU proves its sign through the nonnegative absolute value, applies the same postcard to that magnitude, proves the signed SiLU division and the final rounded gate product.
- **Padding.** Public separable bounds use `eval_lt_bound_mle` on each physical axis. Future and padded attention slots use `eval_causal_mask_mle`. The input, projection, hidden and outgoing boundary masks enforce zero where those arrays feed active computation. Some auxiliary columns have canonical nonzero dummy values. For example, rounding a zero product by 1000 has remainder 500. The same equations and range checks apply to dummy work. Zero padding in the public model is part of the reproducible commitment procedure.

### Two-phase lookup

The first step arena includes each raw digit, each raw postcard index and result, and the table multiplicities. A typed query has key $i+\alpha v+\alpha^2 k$, where $k=0$ selects the digit table ($v=0$), and $k=1,2$ select the high and low postcard tables. Both challenges follow the raw root. The verifier derives the first $\beta$ outside the negatives of the public table keys. The prover then commits the inverse for **every** scheduled query, including reads on padded cells. Each satisfies $A(\beta+\mathrm{key})=1$ in the batched gate sumcheck.

The inverse column sums are authenticated at the hypercube midpoint. A separate inner-product sumcheck equates their total to $\sum_j m_j B_j$, where $B_j$ is the public inverse computed at the Boolean table entry. Its MLE is evaluated from that public 2,048-cell vector. The last 848 table coefficients are zero and cannot introduce lookup keys. The argument requires precommitted multiplicities as field elements. With fewer queries than the characteristic, a present off-table pole has nonzero residue. This establishes membership without publishing a claimed integer histogram.

## Security and costs

The modulus is $340282366920938463463374557953744961537$. The PCS settings are a 100-bit security target, 12 configured proof-of-work bits, unique decoding, initial rate $1/2$, batch size one, and BLAKE3 Merkle and work engines. The initial folding factor is the smaller of four and the input arity. Subsequent folds use four. Spongefish supplies the upstream standard Fiat–Shamir duplex. The outer sumchecks use the repository's domain-separated SHA-256 transcript. BLAKE3 binds the fixed ordered opening statement into the WHIR session.

The integer interpretation assumes the public root names a well-formed, range-checked model. The importer enforces the signed weight bound. The relation range-proves signed rescaled values in $[-5\cdot10^8,5\cdot10^8)$, unsigned $G<10^6$, lower bracket slack below $10^{18}$ and upper bracket slack below $10^{24}$. For $d\le4096$, $M\le d(5\cdot10^8)^2+\epsilon$ and even $(G+1)^2M$ is below $1.03\cdot10^{33}$, well below the modulus. An honest run outside the supported arithmetic bounds cannot produce an accepting proof.

The PCS target applies to each WHIR invocation. A record has one invocation for the two trace arenas and, after the embedding, one for the previous boundary. The head has two. Upstream's own accounting for two commitments and one point is at least its accounting for one commitment and many points at every arena size used (a regression test checks this). A composed error bound also includes each sumcheck, random-point comparison, random gate combination, lookup compression and rational identity test, and for each claim fold of $k$ claims over $2^n$ elements at most $(k-1+2n)/p$. For example, a fixed off-table tuple collides with any of the 1,200 public tuples with probability at most $2400/p$. For $N$ query cells the remaining false rational identity passes the pole-excluding challenge with probability at most $(N+1199)/(p-1200)$. Bounds add over the actual schedule under the Fiat–Shamir and commitment assumptions. Tests exercise implementation failures. They do not establish a cryptographic security theorem.

Verifier work scales with the number of records read, number of heads and gate families, logarithms of padded tensor dimensions, and public input/output size. A fresh verifier reads all supplied logits and every record. A following verifier reads the new ones. Neither reads a model file or re-executes a worksheet. Small models can have certificates larger than their weight files because every opened Merkle tree costs at least 54,536 bytes of revealed leaves.

## Proof encoding and reproduction

The binary checkpoint uses arkworks canonical compressed serialization. Its fields, in order, are the head, the index of the first record, and the ordered records. The head holds the vector of unsigned 64-bit token IDs, the all-positions bit, the accumulator (step count, digest, boundary root, pending boundary claims, weight claim), the vector of signed 64-bit public logits, the optional opening of the live boundary and the weight settlement. A record holds the raw root, inverse root, successor boundary root (zero at the classifier), the reduction messages, the trace fold with its two values and its WHIR argument, the optional opening of the previous boundary, and the weight fold. The verifier rejects a logit vector on a partial prefix, an unexpected or missing opening, the wrong number of reductions, a head that differs from the state its records lead to, records that do not start where the verifier starts, and trailing input. The upstream debug transcript includes type-level interaction patterns. Use matching profiles for development proofs and `--release` for published proofs. The example manifest can be passed directly to `verify`. Its `verification_summary` is descriptive metadata. The protocol binds the typed manifest fields `protocol`, `config` and `root`. The protocol string is `femtosecond.incremental.whir.v2`; certificates of the earlier format do not parse.

A first-layer certificate verifies five WHIR arguments, down from eight. A complete five-layer certificate verifies 14, down from 27. Extending a verified prefix reuses its records byte-for-byte and replaces the head.

The regression tests of this module run with `cargo test --locked --release --lib accumulator`. They include a 48-component grouped-query model with an independent classifier, a repeated token, non-power-of-two sequence, feature and hidden axes, both checkpoint producers, a successor that resumes from a head without records, a follower that verifies extensions, the claim fold against direct evaluation, and bit-order checks against upstream WHIR. Every message of the folds and every field of the head and of a trusted head is mutated in turn on an honest certificate, and each mutation is required to fail. Nine verifier checks were also removed one at a time to see whether the tests notice. Seven removals turn the tests red (covector evaluation, head equality, weight settlement, old weight claim in the fold, pending claims in the input opening, trace opening, trusted logits). Two do not yet: the check that the two trace values recombine to the folded value, and the head's opening of the live boundary. Both checks are in the verifier; no test forges a certificate that only they would catch. The external-data regression also compares every real public logit with the independent full worksheet executor. To run it, put the manifest, weight state, partial proof and resumed full proof in one directory under the names `manifest.json`, `w.bin`, `partial.bin` and `full.bin`.

```sh
FEMTOSECOND_MODEL=stories260K.bin FEMTOSECOND_TOKENIZER=tok512.bin \
  FEMTOSECOND_PROOFS=artifacts cargo test --locked --release --lib \
  stories260k_public_artifacts_match_all_reference_logits -- --ignored --nocapture
```

On the real checkpoint, the verifier rejected a changed public logit, a changed boundary between the first and second layers, a changed folded weight value, an incorrect RMS gain, an out-of-range RMS remainder, and a swapped manifest root, and it accepted the last five records as an extension of the first-layer head. The gain and remainder tests generate new raw and inverse commitments, new Fiat–Shamir challenges, honest claim folds over the forged arenas, actual WHIR openings, and a new settlement for the forged worksheet. In the remainder case they lower the normalized quotient by one, add 1,000,000 to its remainder, and regenerate downstream work. The Euclidean equality still holds. The range proof rejects the assignment.
