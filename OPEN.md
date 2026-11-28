# Open

The short list of hard things that remain open. A milestone counts only if it closes or narrows one of them.

1. **Is the thin verifier actually thin?** `src/thin/` implements a no-packet interactive proof of the hand
   model's whole forward pass ([`THIN_VERIFIER.md`](THIN_VERIFIER.md)) and its tests pass, but the verifier's
   pencil operations for the 98,816-parameter model have never been counted. The counters exist
   (`session::Report`); run them at T = 1, 16, 64, record the output in a file, and compare with the worker's
   roughly 41,000 additions per token. If the per-group formula evaluations dominate, restructure them
   (fewer exported one-hots, shared subexpressions) before claiming anything.
2. **No blind forgery attempt on the thin protocol.** Give a reviewer from another model family the code and
   the statement of soundness, not the conclusion, and ask for an accepting transcript of a false statement.
   Particular places to attack: the duplicate-claim rule, contractions with claim coordinates inside read
   points, the embedding scan when a token repeats, padding positions beyond T.
3. **No printed booklet for the thin protocol,** and no worked transcript. The existing booklet is for the
   older packet protocol on stories260K.
4. **The circuit-equals-model step is tested, not proved.** Each gate is checked over its full input range
   and the whole circuit against the worksheet executor, but there is no theorem, and nothing is in Lean.
5. **No person has filled in or timed a worksheet or a verifier round.** Every cost is an operation count.
6. **A larger hand model on real text.** Started in wave three (real TinyStories text downloaded and
   tokenised on the build host, pilot runs made) and stopped before any result; see the branch
   `wave3-bigmodel`. The existing model was trained and evaluated only on samples from a 260K-parameter
   teacher and loops after about 30 greedy tokens.
7. **The machine certificate still grows with every step.** The branch `wave3-fold` (unmerged, not reviewed
   by a second reader, changes the proof format) folds the weight claims into a bounded running head and
   reports the stories260K certificate falling from 4,981,038 to 3,558,423 bytes, with the prover retaining
   nothing of earlier steps. A standalone certificate for a verifier who was absent still gains one record
   per step: Merkle roots are not homomorphic, and bounding it needs recursion over the hash-based verifier.
   Two of its nine verifier checks have no test that fails when the check is removed.
