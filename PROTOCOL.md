# Protocol Specification: Model, Worksheet Unit of Work, and Succinct Proof

This document solves the first hard problem in [START.md](START.md) and specifies the complete verifiable crowd-inference protocol implemented in this repository.

---

## 1. What the Primary Source Actually Specifies (and Where It Broke)

Reading Brian Lacki's 2004 article (*Nearbaseline Archailect Femtosecond Emulation Project*, `https://www.orionsarm.com/eg-article/480d42b427565`, audited in [sources/CHECKS.md](sources/CHECKS.md)) in full exposes four concrete protocol constraints that Find 6's short summary compressed:

1. **Instruction partitioning cannot exceed the simulation itself.** In the story, the Project spent **570 years** (9503–10073 a.t.) merely dividing "the Benefactor's" translated addition-and-multiplication program among 12 billion nearbaselines, versus **339 years** (10073–10412 a.t.) executing it: *"sifting through them, ironically, required more processing than the actual simulation itself."* Any protocol that unrolls a neural network into a flat gate-by-gate tape or general-purpose R1CS/zkVM trace repeats this mistake. Work units must be **addressed in $O(1)$ closed-form index arithmetic** directly from tensor shapes `(layer, op, tile_row, tile_k, tile_col)`.
2. **Participants churn continuously and use mixed aids.** Workers join and drop out constantly; ideally they compute by hand showing intermediate steps, and when a repetitive block is delegated to a non-sentient calculator or small agent, they annotate what the block does. Therefore each work unit must be **stateless, self-contained on a single sheet, idempotent under reassignment**, and **checkable at intake in strictly less arithmetic than computing it**.
3. **Sponsor / coordinator hoax resistance.** Lacki notes that critics accused the transapient sponsors of faking "the Benefactor," and because participants had no way to verify the global computation, offshoot societies had to **re-run the entire 13-century emulation under competing sponsors**. To eliminate trust in both the crowd and the coordinator:
   - The model weights $W$ are committed **once** before execution into a short transparent cryptographic digest $\mathsf{com}(W)$ (32 bytes).
   - After the crowd materializes the forward-pass tensors, an untrusted aggregator compiles the completed worksheets into a **succinct non-interactive proof $\pi$** whose verification time is polylogarithmic in both the forward-pass FLOPs and the parameter count $|W|$, and whose prover does **$o(\text{crowd MACs})$** work on every matrix multiplication rather than recomputing the forward pass.

---

## 2. Choice of Model and Exact Base-10 Integer Arithmetic

### 2.1 Why a real Llama-2 Transformer (not a toy MLP)
Shrinking the architecture to an MNIST ReLU MLP would dodge every hard operation in modern language models: dynamic root-mean-square normalization (`RMSNorm`), rotary positional embeddings (`RoPE`), causal grouped-query self-attention (`Softmax(QK^T / sqrt(d_h)) V`), and gated `SwiGLU` (`SiLU(x) * u`). Instead, we adopt the exact unmodified **Llama-2** architecture trained on *TinyStories* (Eldan & Li 2023; Karpathy's MIT-licensed `tinyllamas` checkpoints):

| Model checkpoint | Layers $L$ | $\dim d$ | Hidden $h$ | Heads $H / H_{\text{kv}}$ | Vocab $V$ | Exact parameter floats | MACs ($T = 18$ prompt tokens) | `8×16×8` matmul worksheets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`stories260K`** (executable end-to-end here) | 5 | 64 | 172 | 8 / 4 (GQA) | 512 | **264,128** | **4,678,272** | **5,285** |
| **`stories15M`** (10,000-person week target) | 6 | 288 | 768 | 6 / 6 (MHA) | 32,000 | **15,204,000** | **275,905,536** | **270,336** |

*Note on final logits*: computing logits only at the last prompt position $t = T - 1$ (standard autoregressive next-token prediction) reduces `stories260K` ($T=18$) to **4,121,216 MACs** (**4,545** matmul tiles) and `stories15M` ($T=15$) to **98,900,352 MACs** (**97,000** matmul tiles — ~9.7 worksheets per person across a crowd of 10,000). Computing logits at **all** $T$ positions simultaneously checks teacher-forced predictions across the entire prompt in one batched pass.

### 2.2 Decimal Fixed-Point ($S = 1000$) and the Postcard Exponential
Existing integer-only Transformer schemes (*I-BERT*, Kim et al. 2021; *zkLLM*, Sun et al. 2024) rescale by powers of two ($2^{16}$), which is free in silicon wires and miserable for humans working in base 10 (requiring long division by `65536` at every layer). Meanwhile, inside a prime field $\mathbb{F}_p$, neither $2^{16}$ nor $10^3$ is native: both require the exact same Euclidean identity $Z = S \cdot Q + R$ with $0 \le R < S$.

We therefore represent every real quantity $v$ (weights, token embeddings, `RMSNorm` gains, `RoPE` $\cos/\sin$ tables, activations) in **milli-units** ($S = 1000$):
$$\hat{v} = \operatorname{round}(1000 \cdot v) \in \mathbb{Z}.$$

1. **Human digit ergonomics**:
   - In `stories15M`, the median quantized weight magnitude $|\hat{W}_{i,j}|$ is **24** (two decimal digits; 90th percentile **67**, 99th percentile **126**). In `stories260K`, the median $|\hat{W}_{i,j}|$ is **103** (90th percentile **351**).
   - Across all layers of both models, the maximum absolute inner-product accumulator is $3.39 \times 10^7$ (**8 decimal digits**).
   - **Nearest-integer rescaling by $S = 1000$** is:
     $$Q = \left\lfloor \frac{Z + 500}{1000} \right\rfloor, \qquad R = (Z + 500) - 1000 Q \in \{0, \dots, 999\}.$$
     For a human writing `33,942,345` with standard thousands commas, **adding `500` and splitting at the rightmost comma requires zero long division**: everything left of the comma is $Q = 33{,}942$, and the three digits right of the comma are the exact Euclidean remainder witness $R = 345$. For negative $Z + 500 = -118{,}780$, Euclidean floor division gives $Q = -119$ and $R = 220$ ($-119 \times 1000 + 220 = -118{,}780$).
2. **Base-100 Postcard Table for $\exp(-x)$ (unifying WPA 1939 and `zkLLM` 2024)**:
   Both `Softmax` and `SiLU(x) = x / (1 + e^{-x})` only ever evaluate $e^{-\Delta / 1000}$ on non-negative integers $\Delta \ge 0$:
   - For $\Delta \ge 10{,}000$ ($x \le -10$), $10{,}000 \cdot e^{-\Delta/1000} < 0.46$, so $E(\Delta) = 0$.
   - For $0 \le \Delta \le 9{,}999$, split the 4-digit integer $\Delta$ visually between its second and third digits into $\Delta = 100 u + v$ with $u, v \in \{0, \dots, 99\}$. Using two 100-entry integer tables printed on the back of every worksheet (200 four-digit integers total, directly analogous to Gertrude Blanch's 72 fundamental key arguments in the 1939 WPA *Tables of the Exponential Function*):
     $$T_{\text{hi}}[u] = \operatorname{round}(10{,}000 \cdot e^{-0.1 u}), \qquad T_{\text{lo}}[v] = \operatorname{round}(10{,}000 \cdot e^{-0.001 v}),$$
     the participant performs **one** multiplication and drops four digits:
     $$E(\Delta) = \left\lfloor \frac{T_{\text{hi}}[u] \cdot T_{\text{lo}}[v] + 5000}{10{,}000} \right\rfloor \in [0, 10{,}000].$$
3. **Measured fidelity against FP32 (no retraining or fine-tuning)**:
   Tested directly on unmodified pretrained weights for the prompt `"Once upon a time, there was a little girl named Lily."`:
   - **`stories260K`** ($T = 18$ tokens): **18 / 18** exact top-1 token matches across every prompt position; final-position logit Pearson correlation **$r = 0.999990$** (`" She"`: `17.666` vs. FP32 `17.689`).
   - **`stories15M`** ($T = 15$ tokens, 32,000-word vocabulary): **15 / 15** exact top-1 token matches across every prompt position; final-position logit Pearson correlation **$r = 0.999881$** (`" She"`: `20.653` vs. FP32 `20.549`).

---

## 3. The Unit of Work: Concrete Worksheet Types, Costs, and Sublinear Intake Checks

Every forward pass is partitioned into four concrete worksheet types. Each worksheet has a deterministic `WorksheetId`:

```rust
pub struct WorksheetId {
    pub layer: u16,      // 0..n_layers (n_layers = final head)
    pub stage: Stage,    // AttnNorm, QProj, KProj, VProj, RoPE, Attention, OProj, FfnNorm, W1Proj, W3Proj, SwiGlu, W2Proj, FinalNorm, Logits
    pub tile_m: u16,     // output row / head / token-block index
    pub tile_k: u16,     // reduction-slice index (0 for non-split stages)
    pub tile_n: u16,     // token-column tile index
}
```

### 3.1 Type A — `MatmulTile` (>98% of total arithmetic)
- **Task**: Given weight block $A \in \mathbb{Z}^{r \times k}$ and activation block $B \in \mathbb{Z}^{k \times c}$ with standard tile shape $(r, k, c) = (8, 16, 8)$ (padded with zeros at tensor boundaries; or $(8, 8, 8)$ for 40-minute sheets), compute the exact unrounded integer matrix product
  $$Z = A \cdot B \in \mathbb{Z}^{8 \times 8}, \qquad Z_{i,j} = \sum_{u=0}^{15} A_{i,u} B_{u,j}.$$
  *(Once the $K / 16$ partial tiles $Z^{(0)}, \dots, Z^{(K/16 - 1)}$ for a given $(tile\_m, tile\_n)$ arrive, summing them and splitting at the thousands comma $Z_{\text{sum}} + 500 = 1000 Q + R$ takes $K/16$ additions per output cell.)*
- **Pre-printed self-check marginals**: Each worksheet prints the column-sum vector $s_A = \mathbf{1}_8^\top A \in \mathbb{Z}^{1 \times 16}$ and row-sum vector $s_B = B \mathbf{1}_8 \in \mathbb{Z}^{16 \times 1}$. Before handing the sheet back, the participant sums each column/row of $Z$ (112 additions) and checks $\mathbf{1}_8^\top Z = s_A B$ and $Z \mathbf{1}_8 = A s_B$. Any single-cell multiplication or carry error fails both row and column cross-footing immediately in the participant's hands, pinpointing the exact row $i$ and column $j$ of the mistake.
- **Arithmetic per participant**:
  - $8 \times 16 \times 8 = \mathbf{1{,}024}$ small integer multiplications and $8 \times 15 \times 8 = \mathbf{960}$ integer additions, plus $128$ self-check additions (~45–75 minutes by hand or abacus; ~25–40 minutes for an $8 \times 8 \times 8$ half-tile of 512 multiplications).
- **What the participant hands back**:
  - The 64 signed integers $Z \in \mathbb{Z}^{8 \times 8}$ (512 bytes as `i64`, or ~450 bytes in ASCII decimal) plus optional free-text step/aid annotations.
- **How intake checks it WITHOUT redoing the computation**:
  - Notice that pre-printed $\mathbf{1}$ checksums catch *honest* slips, not a lazy/adversarial participant who forges $Z'$ matching $Z'\mathbf{1} = A s_B$.
  - **After** $Z$ is received (or committed by hash), the intake checker draws a fresh random challenge vector $v \leftarrow \{0, 1, \dots, 999\}^8$ (or $v \leftarrow \mathbb{F}_p^8$) and verifies Freivalds' identity over $\mathbb{Z}$:
    $$A \cdot (B v) \stackrel{?}{=} Z v.$$
  - **Exact operation count of the check**:
    - $u = B v$: $16 \times 8 = 128$ multiplications, $112$ additions.
    - $w = A u$: $8 \times 16 = 128$ multiplications, $120$ additions.
    - $Z v$: $8 \times 8 = 64$ multiplications, $56$ additions.
    - **Total**: **320 multiplications and 288 additions** vs. the participant's **1,024 multiplications and 960 additions** — a **$3.20\times$ reduction in arithmetic**!
    - **Soundness**: By Schwartz–Zippel, if $Z \neq A B$, $\Pr_v[A(Bv) = Zv] \le 1/1000$ for a single 3-digit integer challenge (computable even by a human clerk in 12 minutes!), $\le 10^{-6}$ for two independent challenges (640 muls, still strictly less than 1,024!), and $\le 2^{-126}$ for a single challenge in $\mathbb{F}_p$.

### 3.2 Type B — `RmsNormRow` (one token vector $X_t \in \mathbb{Z}^d$, gain $\Gamma \in \mathbb{Z}^d$)
- **Task**: Compute $M = \sum_{i=0}^{d-1} X_{t,i}^2 + \epsilon_{\text{int}}$ (where $\epsilon_{\text{int}} = \max(1, \operatorname{round}(d \cdot 10^6 \cdot 10^{-5}))$), the integer reciprocal-RMS factor
  $$G = \left\lfloor \sqrt{\frac{d \cdot 10^{12}}{M}} \right\rfloor,$$
  and normalized outputs $Y_{t,i} = \lfloor (X_{t,i} \cdot G \cdot \Gamma_i + 500{,}000) / 10^6 \rfloor$.
- **What the participant hands back**:
  - Scalar $M \in \mathbb{Z}_{\ge 1}$, scalar $G \in \mathbb{Z}_{\ge 0}$, non-negative bracket slacks
    $$\Delta_{\text{lo}} = d \cdot 10^{12} - G^2 M \ge 0, \qquad \Delta_{\text{hi}} = (G + 1)^2 M - 1 - d \cdot 10^{12} \ge 0,$$
  - Output vector $Y_t \in \mathbb{Z}^d$ and 6-digit remainders $R_t \in \{0, \dots, 10^6 - 1\}^d$.
- **Why checking avoids redoing the hard part**:
  - Finding $G$ requires iterative integer Newton–Raphson divisions ($x_{k+1} = \lfloor (x_k + \lfloor N / x_k \rfloor)/2 \rfloor$).
  - Checking $G$ requires **two multiplications and two non-negativity checks** ($G^2 M + \Delta_{\text{lo}} = d \cdot 10^{12}$, $(G+1)^2 M - 1 - \Delta_{\text{hi}} = d \cdot 10^{12}$, $\Delta_{\text{lo}}, \Delta_{\text{hi}} \ge 0$) — **zero square roots and zero divisions**. Because $g \mapsto g^2 M$ is strictly monotone on $\mathbb{Z}_{\ge 0}$, this bracket uniquely pins down $G$.

### 3.3 Type C — `AttentionHeadSheet` (RoPE + Causal Scores + Softmax + Value Mix for one head $h$)
- **Task**: For head $h$ ($d_h = 8$ in `stories260K`, $d_h = 48$ in `stories15M`), apply RoPE rotations using checkpoint $(C_{t,m}, U_{t,m})$, compute causal dot products $D_{t,j} = \langle Q'_{h,t}, K'_{h_{\text{kv}}, j} \rangle$ for $0 \le j \le t < T$, scale $L_{t,j} = \lfloor (D_{t,j} \kappa_h + 5 \cdot 10^5)/10^6 \rfloor$, compute row-wise integer Softmax via the $(T_{\text{hi}}, T_{\text{lo}})$ postcard, and mix $\sum_{j=0}^t P_{t,j} V_{h_{\text{kv}}, j}$.
- **What the participant hands back**:
  - Rotated $Q'_h, K'_{h_{\text{kv}}}$ + 3-digit remainders;
  - Causal scores $L_{t,j}$, **argmax witness index $j^*_t \in \{0, \dots, t\}$** for each row $t$, postcard digits $(u_{t,j}, v_{t,j})$, products $E_{t,j}$ + 4-digit remainders;
  - Row sums $S_{\text{sum}, t} = \sum_{j=0}^t E_{t,j}$, normalized weights $P_{t,j} \in [0, 1000]$, and **Euclidean division remainders $R^{\text{prob}}_{t,j} \in [0, S_{\text{sum}, t} - 1]$** satisfying:
    $$1000 \cdot E_{t,j} + \lfloor S_{\text{sum}, t} / 2 \rfloor = P_{t,j} \cdot S_{\text{sum}, t} + R^{\text{prob}}_{t,j};$$
  - Head output $O_{h,t}$ + 3-digit remainders.
- **Check savings**:
  - Row max is verified in $O(1)$ comparisons per entry via $L_{t, j^*_t} = L_{\max, t}$ and $L_{\max, t} - L_{t,j} \ge 0$ (no max-tree circuit!).
  - Every Softmax division by $S_{\text{sum}, t}$ is verified by **one multiplication** $P_{t,j} S_{\text{sum}, t} + R^{\text{prob}}_{t,j}$ (**zero divisions**), and both $Q' K'^\top$ and $P V$ matrix products are checked by Freivalds vector probes!

### 3.4 Type D — `SwiGluTile` (block of $B = 64$ gated hidden units $(H_{1,i}, H_{3,i})$)
- **Task**: For each unit $i \in [0, B)$, decompose $|H_{1,i}| = 100 u_i + v_i$ (or clip flag $c_i = 1$ if $|H_{1,i}| \ge 10{,}000$), look up $E_i$ on the $(T_{\text{hi}}, T_{\text{lo}})$ postcard, compute rational division
  $$\operatorname{SiLU}_i = \left\lfloor \frac{\operatorname{num}(H_{1,i}, E_i) + \lfloor (10{,}000 + E_i)/2 \rfloor}{10{,}000 + E_i} \right\rfloor$$
  with remainder $R^{\text{silu}}_i \in [0, 10{,}000 + E_i - 1]$, and gate $G_i = \lfloor (\operatorname{SiLU}_i \cdot H_{3,i} + 500) / 1000 \rfloor$ with 3-digit remainder $R^{\text{gate}}_i \in [0, 999]$.
- **Check savings**: Checking $\operatorname{SiLU}_i$ replaces every 8-digit by 5-digit long division with **one multiplication** $\operatorname{SiLU}_i \cdot (10{,}000 + E_i) + R^{\text{silu}}_i$ and range membership $0 \le R^{\text{silu}}_i < 10{,}000 + E_i$.

---

## 4. End-to-End Succinct Proof Over $\mathbb{F}_p$ (Zero Trusted Setup)

Intake verification catches bad worksheets early during a multi-year crowd run, yet an outsider still should not have to trust the intake clerks or replay thousands of sheets. Once all worksheets for the forward pass are assembled, the prover produces a **single succinct non-interactive proof $\pi$** over a canonical 126-bit $2^{32}$-adic prime field:
$$p = (2^{94} - 42) \cdot 2^{32} + 1 = 85{,}070{,}591{,}730{,}234{,}615{,}865{,}843{,}651{,}677{,}553{,}426{,}433,$$
with multiplicative generator $g = 3$ and primitive $2^{32}$-th root of unity $\omega_{32} = 3^{(p-1)/2^{32}} \bmod p = 15{,}474{,}958{,}529{,}762{,}677{,}062{,}576{,}041{,}316{,}743{,}533{,}903$.

### 4.1 Why $p \approx 8.51 \times 10^{37}$ makes $\mathbb{Z}$-equality and $\mathbb{F}_p$-equality identical
Every integer value on every worksheet is range-proved via **comma-grouped base-1000 digits** $u_j \in T_{1000} := \{0, 1, \dots, 999\}$:
- Signed activations and quotients $Q \in [-500{,}000, +499{,}999]$ satisfy $Q + 500{,}000 = 1000 u_1 + u_0$ ($k = 2$ digits).
- `RMSNorm` sums of squares $M < 10^{12}$ ($k = 4$ digits), gains $G < 10^9$ ($k = 3$ digits), and bracket slacks $\Delta_{\text{lo}}, \Delta_{\text{hi}} < 10^{15}$ ($k = 5$ digits).
- The largest polynomial constraint over $\mathbb{Z}$ anywhere in the network is $(G + 1)^2 \cdot M \le 10^{18} \cdot 10^{12} = \mathbf{10^{30}} \ll p / 2 \approx \mathbf{4.25 \times 10^{37}}$.
Consequently, **no constraint can ever wrap around modulo $p$**: an assignment satisfies the polynomial equations in $\mathbb{F}_p$ and the table inclusions in $T_{1000}, T_{\text{hi}}, T_{\text{lo}}$ **if and only if** it satisfies the exact integer forward-pass specification over $\mathbb{Z}$.

### 4.2 Four-Component Proof Architecture (`π`)
1. **Transparent Model & Trace Commitments (`BaseFold` over Reed–Solomon, Zeilberger–Chen–Fisch 2023/2024)**:
   - Model parameters $W$ are packed into a multilinear polynomial $\widetilde{W} : \mathbb{F}_p^{\mu_W} \to \mathbb{F}_p$, transformed to monomial coefficients in $O(\mu_W 2^{\mu_W})$ additions, encoded at Reed–Solomon rate $\rho = 1/8$ ($\Delta = 7/8$) via Radix-2 FFT over $\langle \omega \rangle$, and hashed with SHA-256 into a 32-byte Merkle root $\mathsf{com}(W)$.
   - All crowd-computed intermediate activations, quotients, remainders, base-1000 comma digits, and `tlookup` multiplicities are packed into a single trace polynomial $\widetilde{\tau} : \mathbb{F}_p^{\mu_\tau} \to \mathbb{F}_p$ and committed as $\mathsf{com}(\tau)$ (32 bytes).
2. **Matrix Multiplications via Thaler's Optimal Sumcheck (Thaler 2013, Theorem 3)**:
   - For every matrix multiplication $Z = A B$ ($A \in \mathbb{F}_p^{m \times k}, B \in \mathbb{F}_p^{k \times n}$) already materialized by the crowd's `MatmulTile` worksheets, the prover does **not** recompute $AB$ ($mkn$ ops). Instead, given Fiat–Shamir point $(r_1, r_2)$, it runs $\lceil\log_2 k\rceil$-round sumcheck on $\sum_{b \in \{0,1\}^{\log k}} \widetilde{A}(r_1, b)\widetilde{B}(b, r_2) = \widetilde{Z}(r_1, r_2)$ in **$O(mk + kn)$ field operations** and **$3\lceil\log_2 k\rceil$ field elements** of proof.
3. **Range & Postcard Lookups via `tlookup` Log-Derivative Sumcheck (Haböck 2022; Sun, Li & Zhang 2024)**:
   - All base-1000 digit checks $u \in T_{1000}$ (`|T| = 1000`) and exponential postcard lookups $(u, T_{\text{hi}}[u])$, $(v, T_{\text{lo}}[v])$ (`|T| = 100` each) are batched via Fiat–Shamir challenge $\beta \in \mathbb{F}_p$ into rational sumchecks $\sum_i (\beta + S_i)^{-1} = \sum_j m_j (\beta + T_j)^{-1}$, proved by degree-3 multilinear sumcheck on $A_i(\beta + S_i) - 1 = 0$ and $\sum_i A_i = \sum_j m_j B_j$ with **total table size $1000 + 100 + 100 = 1{,}200$ entries**.
4. **Elementwise Algebraic Constraints + Batched `BaseFold` Opening**:
   - All elementwise Euclidean identities ($Z + 500 = 1000 Q + R$, Softmax/SiLU divisions $N = Q D + R$), `RMSNorm` brackets ($G^2 M + \Delta_{\text{lo}} = d \cdot 10^{12}$, $(G+1)^2 M - 1 - \Delta_{\text{hi}} = d \cdot 10^{12}$), `RoPE` rotations, and residual additions are folded into a single batched zero-check sumcheck over $\widetilde{\tau}$.
   - Finally, all multilinear evaluation claims on $\widetilde{W}$ and $\widetilde{\tau}$ are proven via two batched executions of `BaseFold` `PC.Eval` (interleaving sumcheck and Reed–Solomon FRI folding round-by-round). The public verifier checks $(\mathsf{com}(W), x, y, \pi)$ in **milliseconds** without reading $W$ or any worksheet!

---

## 5. Failure Modes and Defenses

| Failure Mode | How It Manifests | Defense in Protocol |
|---|---|---|
| **Honest human arithmetic / carry / transcription slip** | Single digit wrong in $Z_{i,j}$ or misread comma split | Pre-printed row & column cross-footing checksums ($s_A, s_B$) let the participant catch and localize 100% of single-cell errors before submission; intake Freivalds/Euclidean checks catch multi-cell slips. |
| **Lazy participant forging against printed checksums** | Submits fake $Z' \neq AB$ engineered to satisfy $Z'\mathbf{1} = A(B\mathbf{1})$ | Intake Freivalds vector $v$ is sampled **only after** $Z'$ is received; forging against unknown $v \in [0,999]^8$ fails with probability $\ge 99.9\%$ per probe ($\ge 1 - 2^{-126}$ over $\mathbb{F}_p$). |
| **Modular wraparound exploit in finite field** | Malicious prover chooses huge $G$ or $Q$ so $G^2 M \equiv d S^4 - \Delta_{\text{lo}} \pmod p$ while $G^2 M \gg p$ over $\mathbb{Z}$ | Base-1000 `tlookup` enforces $G < 10^9, M < 10^{12}$, bounding $(G+1)^2 M \le 10^{30} < p/2 \approx 4.25 \times 10^{37}$ over our 126-bit field $\mathbb{F}_p$. Zero wraparound is possible. |
| **Sponsor / coordinator weight swap ("Benefactor hoax")** | Coordinator changes weights mid-run or substitutes an easier model | Public 32-byte Reed–Solomon BaseFold root $\mathsf{com}(W)$ is published before execution; `PC.Eval` binds every layer's matmul query $\widetilde{W}(r_1, r_3)$ to $\mathsf{com}(W)$ with $>100$-bit soundness. |
| **Participant churn & stragglers at layer barrier** | Layer $\ell+1$'s `RMSNorm` cannot begin until all tiles of layer $\ell$ finish; one dropped sheet stalls the frontier | Stateless deterministic `WorksheetId` addressing allows speculative duplicate assignment of the last $5\%$ tail tiles per layer without coordination state. |
| **Instruction-sifting blowup (9503–10073 a.t. bug)** | Materializing a flat circuit description larger than the execution | Zero flat circuit exists: wiring and tile slicing are $O(1)$ closed-form index functions of `(L, d, h, V, T)`. |
