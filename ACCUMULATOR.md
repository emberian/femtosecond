# A proof after each inference step

`femtosecond prove-run` publishes a standalone certificate after the embedding, after each transformer layer, and after the classifier. A reader can copy the current proof file while execution continues. The writer settles its outstanding model-weight claims and replaces the file by rename. Verification takes two inputs, the published model manifest and that snapshot. The verified statement identifies the token IDs, output mode, completed prefix and its activation commitment, or the complete vector of signed raw classifier logits.

## Measured on stories260K

The 18-token prompt produced 512 final-position logits. Every integer matched the independent worksheet executor. Token 338, `" She"`, had the largest logit, $17{,}666{,}054$ in raw units, or $17.666054$. A separate live snapshot copied during execution also verified through layer three.

| Standalone certificate | Bytes | Prove and publish | Verify from files |
|---|---:|---:|---:|
| Embedding and first layer | 1,397,751 | 21.664 s from startup | 37 ms |
| All five layers and classifier | 4,981,038 | 92.194 s from the saved first-layer checkpoint | 184 ms |

The two prover invocations together took 113.858 s, including a weight settlement and publication after **every** step. Model loading, quantization and initial WHIR commitment took 1.004 s. Including the manifest and reusable state writes took 1.407 s. The bare generated manifest was 315 bytes, the weight state was 40,403,194 bytes, and the first-layer continuation array was 16,392 bytes. The public boundary root was 32 bytes.

These are wall times from the release CLI on a shared machine with eight Rayon threads and a 16 GiB memory limit. Verification includes parsing both files. A repeat using the annotated example manifest took 91 ms for the partial proof and 810 ms for the completed proof on the shared host. Per-step timings, proof digests and the model root appear in the [example manifest](examples/stories260k_incremental_manifest.json).

## Run and resume

Use the release profile for the public proof format. The example uses the 512-token vocabulary and the same prompt as the worksheet measurements.

```sh
cargo run --release -- commit-model \
  --model stories260K.bin --out manifest.json --state weights.state

prompt='Once upon a time, there was a little girl named Lily.'
cargo run --release -- prove-run \
  --model stories260K.bin --tokenizer tok512.bin --w-state weights.state \
  --prompt "$prompt" --checkpoint-after-layer 1 \
  --out layer1.proof --boundary-state layer1.activations

cargo run --release -- verify --manifest manifest.json --proof layer1.proof

cargo run --release -- prove-run \
  --model stories260K.bin --tokenizer tok512.bin --w-state weights.state \
  --prompt "$prompt" --resume layer1.proof --resume-boundary layer1.activations \
  --out completed.proof

cargo run --release -- verify --manifest manifest.json --proof completed.proof
```

`--checkpoint-after-layer` counts **completed layers**. Zero selects the embedding. Five selects the fifth layer of this checkpoint. Omitting the option includes final RMSNorm and the classifier. The default is `last-position`. With `--output-mode all-positions`, the public logits contain one vocabulary row per prompt token. Both modes expose the unrescaled worksheet classifier output in units of $10^{-6}$. Tokenization inserts BOS. The verifier's public input is the resulting token vector, so a reader with an intended text prompt should compare those IDs.

## Model commitment

The importer uses the existing binary32 milli-quantizer and checks that every quantized weight fits the signed three-group domain. `commit_model_weights` reserves each tensor in a `PowerOfTwoArena<Field128>`. Reservation order is embedding, then for each layer attention gain, Q, K, V, O, feed-forward gain, W1, W2 and W3, then final gain, RoPE real, RoPE imaginary, and the independent classifier when present. A tied classifier uses the embedding reservation.

Each matrix is row-major. The independent token, vocabulary, hidden, head and within-head axes have their own power-of-two padding. In a feature axis, logical feature $h d_h+e$ occupies $h\,2^{\lceil\log_2 d_h\rceil}+e$. Thus a 48-component head occupies 64 slots. This layout applies to both axes of the appropriate weight matrices and to the residual stream. All padding uses field zero. The arena sorts slices by decreasing size and uses reservation order on ties, then rounds the combined length up to a power of two. The verifier reconstructs every offset and arity from the dimensions alone. The 260K checkpoint has 49 reservations containing 264,128 logical values, 344,768 axis-padded values and 524,288 field elements in the completed arena. Its layout routine allocates metadata proportional to the tensor count. Each packed arena is limited to $2^{28}$ field elements.

The upstream unique-decoding IRS committer has zero out-of-domain samples. For one input vector, `Config::commit` therefore emits exactly the 32-byte Merkle root through `ProverState`. The offline state saves the packed field vector, encoded IRS matrix, upstream Merkle witness and manifest. Every opening starts a fresh, instance-bound Spongefish session with that root as the first prover message. The verifier requires the exact published bytes, calls `receive_commitment`, verifies the WHIR argument and its deferred `FinalClaim`, and checks end-of-input for both NARG messages and hints. This use of a standalone root depends on the selected decoding mode. The list-decoding configuration also exchanges transcript-dependent out-of-domain evaluations.

## Prefix invariant

After step $s$, the public prefix consists of the certificates $0,\ldots,s$. Every trace, lookup inverse and activation claim made by those certificates has been opened. The remaining obligations are an ordered list of $(z,v)$ claims on the one static weight arena. Only the verifier-derived positions and values enter this list. A checkpoint opens the entire list in one WHIR argument. WHIR takes a random linear combination of the corresponding multilinear evaluation forms. The opening session binds the complete ordered list, its root and the reduced prefix digest before drawing that combination.

At an aligned slice, the prover accumulates the equality weights only in that slice. The verifier evaluates the same linear form with the fixed address bits restored. The local sumcheck convention places the least significant bit first. The upstream implementation recurses on the highest bit first, so the adapter reverses the lifted point.

For step zero, the verifier fixes each embedding row address to its public token ID and tests equality with the corresponding boundary row. Subsequent steps open the previous boundary as their exact input and commit the next boundary as their output. A checkpoint after the classifier binds all public logits into that step before any reduction challenges. The prefix digest binds the prior transcript, protocol version, manifest, prompt, mode, step number, both boundary roles and raw witness commitment. The inverse commitment follows before the first sumcheck probe.

`StepAccumulator::advance` executes one step and drops the two step arenas and their Merkle witnesses when it returns. `advance_layer` also accepts materialized worksheet results, including the seven projection accumulators, RMS rows, causal score divisions and value-mix accumulators. `advance_classifier` accepts materialized raw logits. The reducer uses fresh sumchecks to authenticate the products. The public checkpoint grows with the number of certified steps. There is no recursive compression of earlier certificates.

The 32-byte activation root is sufficient for a **verifier**. A **prover** continuing the computation needs the current activations, model and reusable weight state. Saving the boundary array lets a successor reconstruct the boundary WHIR witness and check its root against the public prefix. Neither role needs earlier raw layers. The commitment supplies integrity. Replication of the current activation values and model supplies availability.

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

The PCS target applies to each WHIR invocation. A prefix has several invocations per step plus the weight settlement. A composed error bound also includes each sumcheck, random-point comparison, random gate combination, lookup compression and rational identity test. For example, a fixed off-table tuple collides with any of the 1,200 public tuples with probability at most $2400/p$. For $N$ query cells the remaining false rational identity passes the pole-excluding challenge with probability at most $(N+1199)/(p-1200)$. Bounds add over the actual schedule under the Fiat–Shamir and commitment assumptions. Tests exercise implementation failures. They do not establish a cryptographic security theorem.

Verifier work scales with the prefix length, number of heads and gate families, logarithms of padded tensor dimensions, and public input/output size. It reads all supplied logits and all prior succinct certificates. A fresh verifier never reads a model file or re-executes a worksheet. Small models can have checkpoint files larger than their weight files because each stage carries Merkle paths for several separately opened arenas.

## Proof encoding and reproduction

The binary checkpoint uses arkworks canonical compressed serialization. Its fields, in order, are the vector of unsigned 64-bit token IDs, the all-positions bit, the ordered step records, the vector of signed 64-bit public logits, and the weight opening. A step contains the raw root, inverse root, successor boundary root (zero at the classifier), reduction messages, and the prescribed openings. The verifier rejects a logit vector on a partial prefix, an unexpected opening, the wrong number of reductions or trailing input. The upstream debug transcript includes type-level interaction patterns. Use matching profiles for development proofs and `--release` for published proofs. The example manifest can be passed directly to `verify`. Its `verification_summary` is descriptive metadata. The protocol binds the typed manifest fields `protocol`, `config` and `root`.

A first-layer certificate verifies eight WHIR openings. A complete five-layer certificate verifies 27. Each snapshot has one settlement for all weight claims accumulated so far. Extending a verified prefix reuses its step records byte-for-byte and replaces that settlement.

The ordinary regression suite runs with `cargo test --locked --release`. It includes a 48-component grouped-query model with an independent classifier, a repeated token, non-power-of-two sequence, feature and hidden axes, both checkpoint producers, and bit-order checks against upstream WHIR. The external-data regression also compares every real public logit with the independent full worksheet executor. To run it, put the manifest, weight state, partial proof and resumed full proof in one directory under the names `manifest.json`, `w.bin`, `partial-v1.bin` and `full-v1.bin`.

```sh
FEMTOSECOND_MODEL=stories260K.bin FEMTOSECOND_TOKENIZER=tok512.bin \
  FEMTOSECOND_PROOFS=artifacts cargo test --locked --release --lib \
  stories260k_public_artifacts_match_all_reference_logits -- --ignored --nocapture
```

On the real checkpoint, the verifier rejected a changed public logit, a changed boundary between the first and second layers, an incorrect RMS gain, an out-of-range RMS remainder, and a swapped manifest root. The gain and remainder tests generate new raw and inverse commitments, new Fiat–Shamir challenges, actual WHIR openings, and a new settlement for the forged worksheet. In the remainder case they lower the normalized quotient by one, add 1,000,000 to its remainder, and regenerate downstream work. The Euclidean equality still holds. The range proof rejects the assignment.
