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
   - Across the ten-prompt suite and six-token continuations on both checkpoints, the largest absolute completed weight projection or classifier dot was **36,502,052** (8 digits). Causal attention dots and value mixtures reached **301,158,901** (9 digits). These measured maxima describe this workload.
   - **Nearest-integer rescaling by $S = 1000$** (ties toward $+\infty$) is:
     $$Q = \left\lfloor \frac{Z + 500}{1000} \right\rfloor, \qquad R = (Z + 500) - 1000 Q \in \{0, \dots, 999\}.$$
     *(Note: initial checkpoint weights are imported once via `round(1000.0_f32 * w)` — binary32 ties-away-from-zero — and committed into $\mathsf{com}(W)$; all forward-pass rescalings follow the exact integer Euclidean equation above.)*
     For a non-negative shifted accumulator such as $Z = 33{,}941{,}845 \implies Z + 500 = 33{,}942{,}345$, **splitting at the rightmost thousands comma requires zero long division**: everything left of the comma is $Q = 33{,}942$, and the three digits right of the comma are the exact Euclidean remainder witness $R = 345$. When $Z + 500 < 0$ (e.g. $Z + 500 = -118{,}780$), if the last three digits are `000` then $Q$ is the signed thousands prefix and $R = 0$; otherwise Euclidean floor division subtracts $1$ from the signed thousands prefix ($-118 - 1 = -119$) and takes the $1000$'s complement of the last three digits ($1000 - 780 = 220$, satisfying $-119 \times 1000 + 220 = -118{,}780$).
2. **Base-100 Postcard Table for $\exp(-x)$ (unifying WPA 1939 and `zkLLM` 2024)**:
   Both `Softmax` and `SiLU(x) = x / (1 + e^{-x})` only ever evaluate $e^{-\Delta / 1000}$ on non-negative integers $\Delta \ge 0$:
   - For $\Delta \ge 10{,}000$ ($x \le -10$), $10{,}000 \cdot e^{-\Delta/1000} < 0.46$, so $E(\Delta) = 0$.
   - For $0 \le \Delta \le 9{,}999$, split the 4-digit integer $\Delta$ visually between its second and third digits into $\Delta = 100 u + v$ with $u, v \in \{0, \dots, 99\}$. Using two 100-entry integer tables printed on the back of every worksheet (200 four-digit integers total, directly analogous to Gertrude Blanch's 72 fundamental key arguments in the 1939 WPA *Tables of the Exponential Function*):
     $$T_{\text{hi}}[u] = \operatorname{round}(10{,}000 \cdot e^{-0.1 u}), \qquad T_{\text{lo}}[v] = \operatorname{round}(10{,}000 \cdot e^{-0.001 v}),$$
     the participant performs **one** multiplication and drops four digits:
     $$E(\Delta) = \left\lfloor \frac{T_{\text{hi}}[u] \cdot T_{\text{lo}}[v] + 5000}{10{,}000} \right\rfloor \in [0, 10{,}000].$$
3. **Measured fidelity against FP32 (no retraining or fine-tuning)**:
   The original prompt, `"Once upon a time, there was a little girl named Lily."`, reproduced **18/18** top-1 matches on `stories260K` (final-logit Pearson $r=0.99999039$) and **15/15** on `stories15M` ($r=0.99988140$). Both predict `" She"`. The original run reported logits of 17.666 vs. FP32 17.689 and 20.653 vs. FP32 20.549, respectively. The ten-prompt suite includes Lily:

   | Checkpoint | All-position top-1 | All-position top-5 shared slots | Mean final-logit Pearson $r$ | Identical six-token continuations |
   |---|---:|---:|---:|---:|
   | `stories260K` | 184/185 (99.46%) | 914/925 (98.81%) | 0.99999433 | 10/10 |
   | `stories15M` | 101/103 (98.06%) | 495/515 (96.12%) | 0.99910741 | 7/10 |

   Each continuation uses the model's own greedy tokens. Cached decimal logits matched a full-prefix decimal replay at every generated position. [Per-prompt results, commands and worksheet critical path](examples/fidelity_and_critical_path.md)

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
- **Pre-printed self-check marginals**: Each worksheet prints the column-sum vector $s_A = \mathbf{1}_8^\top A \in \mathbb{Z}^{1 \times 16}$ (precomputed once for the model weights) and row-sum vector $s_B = B \mathbf{1}_8 \in \mathbb{Z}^{16 \times 1}$ (computed once per activation block and shared across all $M/8$ output tiles). Before handing the sheet back, the participant sums each row and column of $Z$ ($8 \times 7 \times 2 = 112$ binary additions); checking $\mathbf{1}_8^\top Z = s_A B$ and $Z \mathbf{1}_8 = A s_B$ takes $256$ multiplications and $240$ additions (or $0$ multiplications if the expected marginals $s_A B, A s_B$ are pre-printed). Any single-cell multiplication or carry error fails both row and column cross-footing immediately in the participant's hands, pinpointing the exact row $i$ and column $j$ of the mistake.
- **Arithmetic per participant**:
  - Core matrix product: $8 \times 16 \times 8 = \mathbf{1{,}024}$ small integer multiplications and $8 \times 15 \times 8 = \mathbf{960}$ integer additions, plus $112$ marginal row/column additions (~45–75 minutes by hand or abacus at ~3–4 s per mul+add; ~25–40 minutes for an $8 \times 8 \times 8$ half-tile of 512 multiplications).
- **What the participant hands back**:
  - The 64 signed integers $Z \in \mathbb{Z}^{8 \times 8}$ plus the 16 row/column sums and free-text step/aid annotations.
- **How intake checks it WITHOUT redoing the computation**:
  - Notice that pre-printed $\mathbf{1}$ checksums catch *honest* slips, not a lazy/adversarial participant who forges $Z'$ matching $Z'\mathbf{1} = A s_B$ and $\mathbf{1}^\top Z' = s_A B$.
  - **After** the complete response is received and absorbed into the transcript, the intake checker draws a fresh random challenge vector $v \leftarrow \{1, \dots, 1024\}^8$ (or $v \leftarrow \mathbb{F}_p^8$) and verifies Freivalds' identity over $\mathbb{Z}$:
    $$A \cdot (B v) \stackrel{?}{=} Z v.$$
  - **Exact operation count of the check**:
    - $u = B v$: $16 \times 8 = 128$ multiplications, $112$ additions.
    - $w = A u$: $8 \times 16 = 128$ multiplications, $120$ additions.
    - $Z v$: $8 \times 8 = 64$ multiplications, $56$ additions (plus $112$ additions checking the reported row/column sums).
    - **Total**: **320 multiplications** vs. the participant's **1,024 multiplications** — an exact **$3.20\times$ reduction in multiplications** (~15–20 minutes even for a human clerk at 3–4 s/op, and microseconds by machine).
    - **Soundness**: By Schwartz–Zippel over the integral domain $\mathbb{Z}$, if $Z \neq A B$, $\Pr_v[A(Bv) = Zv] \le 1/1024$ for a single 10-bit positive integer probe, $\le 2^{-20}$ for two independent probes (640 muls, still $< 1{,}024$; or 384 muls $< 512$ on an $8 \times 8 \times 8$ half-tile), and $\le 1/p \approx 1.18 \times 10^{-38}$ for a single challenge in $\mathbb{F}_p$.

### 3.2 Type B — `RmsNormRow` (one token vector $X_t \in \mathbb{Z}^d$, gain $\Gamma \in \mathbb{Z}^d$)
- **Task**: Compute $M = \sum_{i=0}^{d-1} X_{t,i}^2 + \epsilon_{\text{int}}$ (where $\epsilon_{\text{int}} = \max(1, \operatorname{round}(d \cdot 10^6 \cdot 10^{-5}))$), the integer reciprocal-RMS factor
  $$G = \left\lfloor \sqrt{\frac{d \cdot 10^{12}}{M}} \right\rfloor,$$
  and normalized outputs $Y_{t,i} = \lfloor (X_{t,i} \cdot G \cdot \Gamma_i + 500{,}000) / 10^6 \rfloor$.
- **What the participant hands back**:
  - Scalar $M \in \mathbb{Z}_{\ge 1}$, scalar $G \in \mathbb{Z}_{\ge 0}$, non-negative bracket slacks
    $$\Delta_{\text{lo}} = d \cdot 10^{12} - G^2 M \ge 0, \qquad \Delta_{\text{hi}} = (G + 1)^2 M - 1 - d \cdot 10^{12} \ge 0,$$
  - Output vector $Y_t \in \mathbb{Z}^d$ and 6-digit remainders $R_t \in \{0, \dots, 10^6 - 1\}^d$.
- **What intake saves vs. repeats**:
  - Intake still recomputes the linear $O(d)$ sum of squares $M = \epsilon_{\text{int}} + \sum_{i=0}^{d-1} X_{t,i}^2$ ($d$ squarings) and checks the rescaling probe, so `RmsNormRow` (<0.5% of forward-pass FLOPs) is **division/root elimination** rather than sublinear in $d$: finding $G$ requires 5–8 iterative 14-digit integer Newton–Raphson long divisions ($x_{k+1} = \lfloor (x_k + \lfloor N / x_k \rfloor)/2 \rfloor$), whereas checking $G$ requires **four multiplications and two non-negativity checks** ($G^2 M + \Delta_{\text{lo}} = d \cdot 10^{12}$, $(G+1)^2 M - 1 - \Delta_{\text{hi}} = d \cdot 10^{12}$, $\Delta_{\text{lo}}, \Delta_{\text{hi}} \ge 0$) — **zero square roots and zero divisions**. Because $g \mapsto g^2 M$ is strictly monotone on $\mathbb{Z}_{\ge 0}$ for $M \ge \epsilon_{\text{int}} \ge 1$, this bracket uniquely pins down $G$.

### 3.3 Type C — `AttentionHeadSheet` (RoPE + Causal Scores + Softmax + Value Mix for one head $h$)
- **Task**: For query head $h$ ($d_h = d / H = 8$ in `stories260K`, $48$ in `stories15M`; KV head $h_{\text{kv}} = \lfloor h / (H / H_{\text{kv}}) \rfloor$) and public inverse-root scale $\kappa_h := \operatorname{round}(1000 / \sqrt{d_h})$ (`354` for $d_h = 8$, `144` for $d_h = 48$), apply RoPE rotations using checkpoint $(C_{t,m}, U_{t,m})$ at each token's own position $t$, compute causal dot products $D_{t,j} = \langle Q'_{h,t}, K'_{h_{\text{kv}}, j} \rangle$ for $0 \le j \le t < T$, scale $L_{t,j} = \lfloor (D_{t,j} \kappa_h + 5 \cdot 10^5)/10^6 \rfloor$, compute row-wise integer Softmax via the $(T_{\text{hi}}, T_{\text{lo}})$ postcard, and mix $\sum_{j=0}^t P_{t,j} V_{h_{\text{kv}}, j}$.
- **What the participant hands back**:
  - Rotated $Q'_h, K'_{h_{\text{kv}}}$ + 3-digit remainders;
  - Causal scores $L_{t,j}$ + 6-digit remainders, **argmax witness index $j^*_t \in \{0, \dots, t\}$** for each row $t$, postcard digits $(u_{t,j}, v_{t,j})$, products $E_{t,j}$ + 4-digit remainders;
  - Row sums $S_{\text{sum}, t} = \sum_{j=0}^t E_{t,j}$, normalized weights $P_{t,j} \in [0, 1000]$, and **Euclidean division remainders $R^{\text{prob}}_{t,j} \in [0, S_{\text{sum}, t} - 1]$** satisfying:
    $$1000 \cdot E_{t,j} + \lfloor S_{\text{sum}, t} / 2 \rfloor = P_{t,j} \cdot S_{\text{sum}, t} + R^{\text{prob}}_{t,j};$$
  - Head output $O_{h,t}$ + 3-digit remainders.
- **Check savings**:
  - All response vectors (including all remainders) are absorbed into the Fiat–Shamir transcript before squeezing Freivalds challenges.
  - Causal $Q' K'^\top$ and $P V$ ($O(T^2 d_h)$ multiplications for the participant) are checked in **$O(T d_h + T^2)$** multiplications by maintaining a running causal prefix vector $\sum_{j \le t} v^{\text{key}}_j K'_{h_{\text{kv}}, j}$ and pre-projected values $\langle V_{h_{\text{kv}}, j}, v^{\text{dim}} \rangle$.
  - Row max is verified in $O(1)$ comparisons per entry via $L_{t, j^*_t} = L_{\max, t}$ and $L_{\max, t} - L_{t,j} \ge 0$, and every Softmax division by $S_{\text{sum}, t}$ is verified by **one multiplication** $P_{t,j} S_{\text{sum}, t} + R^{\text{prob}}_{t,j}$ (**zero divisions**).

### 3.4 Type D — `SwiGluTile` (block of $B = 64$ gated hidden units $(H_{1,i}, H_{3,i})$)
- **Task**: For each unit $i \in [0, B)$, decompose $|H_{1,i}| = 100 u_i + v_i$ (or clip flag $c_i = 1$ if $|H_{1,i}| \ge 10{,}000$), look up $E_i$ on the $(T_{\text{hi}}, T_{\text{lo}})$ postcard, define the exact signed numerator
  $$\operatorname{num}(H_{1,i}, E_i) := \begin{cases} 10{,}000 \cdot H_{1,i} & \text{if } H_{1,i} \ge 0, \\ E_i \cdot H_{1,i} & \text{if } H_{1,i} < 0, \end{cases}$$
  compute rational division
  $$\operatorname{SiLU}_i = \left\lfloor \frac{\operatorname{num}(H_{1,i}, E_i) + \lfloor (10{,}000 + E_i)/2 \rfloor}{10{,}000 + E_i} \right\rfloor$$
  with remainder $R^{\text{silu}}_i \in [0, 10{,}000 + E_i - 1]$, and gate $G_i = \lfloor (\operatorname{SiLU}_i \cdot H_{3,i} + 500) / 1000 \rfloor$ with 3-digit remainder $R^{\text{gate}}_i \in [0, 999]$.
- **Check savings**: Intake repeats the postcard multiplication and gate multiplication (3 muls per unit) while replacing all $B = 64$ five-digit long divisions by $(10{,}000 + E_i)$ with **multiplications** $\operatorname{SiLU}_i \cdot (10{,}000 + E_i) + R^{\text{silu}}_i$ and range checks $0 \le R^{\text{silu}}_i < 10{,}000 + E_i$ (**zero divisions**).

---

## 4. End-to-End Succinct Proof Over $\mathbb{F}_p$ (Zero Trusted Setup)

Intake verification catches bad worksheets early during a multi-year crowd run, yet an outsider still should not have to trust the intake clerks or replay thousands of sheets. Once all worksheets for the forward pass are assembled, the prover produces a **single succinct non-interactive proof $\pi$** over a canonical 126-bit $2^{32}$-adic prime field:
$$p = (2^{94} - 42) \cdot 2^{32} + 1 = 85{,}070{,}591{,}730{,}234{,}615{,}865{,}843{,}651{,}677{,}553{,}426{,}433,$$
with multiplicative generator $g = 3$ and primitive $2^{32}$-th root of unity $\omega_{32} = 3^{(p-1)/2^{32}} \bmod p = 15{,}474{,}958{,}529{,}762{,}677{,}062{,}576{,}041{,}316{,}743{,}533{,}903$.

### 4.1 Why $p \approx 8.51 \times 10^{37}$ makes $\mathbb{Z}$-equality and $\mathbb{F}_p$-equality identical
Every integer witness in the proof is range-proved via **comma-grouped base-1000 digits** $u_j \in T_{1000} := \{0, 1, \dots, 999\}$ against worst-case interval bounds (never unproved empirical caps):
- Signed activations and rescaled quotients $Q \in [-5 \cdot 10^8, +5 \cdot 10^8 - 1]$ satisfy $Q + 5 \cdot 10^8 = 10^6 u_2 + 10^3 u_1 + u_0$ ($k = 3$ digits; reachable activations in both checkpoints are $< 5 \cdot 10^4$).
- Because $M_t = \epsilon_{\text{int}} + \sum_{i=0}^{d-1} X_{t,i}^2 \ge 10 d$ for all $X_t \in \mathbb{Z}^d$, the honest reciprocal-RMS factor satisfies $G_t \le \lfloor \sqrt{d \cdot 10^{12} / (10 d)} \rfloor = 316{,}227 < 10^6$ universally ($k_G = 2$ unsigned digits), while $M_t \le d \cdot (5 \cdot 10^8)^2 + \epsilon_{\text{int}} \le 1.03 \times 10^{21}$ (for $d \le 4096$), $\Delta_{\text{lo}} < 10^{18}$ ($k = 6$ digits), and $\Delta_{\text{hi}} < 10^{24}$ ($k = 8$ digits).
- Even for an arbitrary **malicious** witness satisfying these digit bounds, the largest polynomial residual anywhere in the network is $(G_t + 1)^2 \cdot M_t + 1 + \Delta_{\text{hi}} \le 10^{12} \cdot (1.03 \times 10^{21}) + 10^{24} \approx \mathbf{1.03 \times 10^{33}} \ll p / 2 \approx \mathbf{4.25 \times 10^{37}}$ ($>40{,}000\times$ below wraparound).
Consequently, **no constraint can ever wrap around modulo $p$**: an assignment satisfies the polynomial equations in $\mathbb{F}_p$ and the table inclusions in $T_{1000}, T_{\text{hi}}, T_{\text{lo}}$ **if and only if** it satisfies the exact integer forward-pass specification over $\mathbb{Z}$.

### 4.2 Two-Phase Commitment & Four-Component Proof Architecture (`π`)
1. **Transparent Model & Two-Phase Trace Commitments (`BaseFold` over Reed–Solomon, Zeilberger–Chen–Fisch 2023/2024)**:
   - Model parameters $W$ are packed into a multilinear polynomial $\widetilde{W} : \mathbb{F}_p^{\mu_W} \to \mathbb{F}_p$, transformed to monomial coefficients in $O(\mu_W 2^{\mu_W})$ additions, encoded at Reed–Solomon rate $\rho = 1/8$ ($c = 8$, relative distance $\Delta_d \ge 7/8$) via Radix-2 FFT over $\langle \omega \rangle$, and hashed with SHA-256 into a 32-byte Merkle root $\mathsf{com}(W)$.
   - **Phase 1 trace** $\widetilde{\tau}_1 : \mathbb{F}_p^{\mu_1} \to \mathbb{F}_p$ packs all crowd-computed activations, quotients, remainders, auxiliary split products, base-1000 digits, paired postcard lookups, and table multiplicities $m_j$, committed as $\mathsf{com}(\tau_1)$ **before** sampling tuple-compression scalar $\alpha \in \mathbb{F}_p$ and log-derivative challenge $\beta \in \mathbb{F}_p$.
   - **Phase 2 trace** $\widetilde{\tau}_2 : \mathbb{F}_p^{\mu_2} \to \mathbb{F}_p$ commits the post-challenge rational inverse columns $A_i = (\beta + S_i)^{-1}$ as $\mathsf{com}(\tau_2)$ before running the lookup and gate sumchecks.
2. **Matrix Multiplications via Thaler's Optimal Sumcheck (Thaler 2013, Theorem 3)**:
   - For every matrix multiplication $Z = X W^\top$, $Q' K'^\top$, and $P V$ already materialized by the crowd's worksheets, the prover does **not** recompute the $O(mkn)$ matrix product. Given Fiat–Shamir point $(r_m, r_n)$, it runs $\lceil\log_2 k\rceil$-round sumcheck in **$O(mk + kn)$ field operations** and **$3\lceil\log_2 k\rceil$ field elements**.
3. **Range & Postcard Lookups via `tlookup` Log-Derivative Sumcheck (Haböck 2022; Sun, Li & Zhang 2024)**:
   - All base-1000 digit checks $u \in T_{1000}$ (`|T| = 1000`) and paired exponential postcard lookups $(u, T_{\text{hi}}[u])$, $(v, T_{\text{lo}}[v])$ (`|T| = 100` each) satisfy $A_i(\beta + S_i) - 1 = 0$ (proved via degree-3 zero-check sumcheck) and $\sum_i A_i = \sum_{j < |T|} m_j (\beta + T_j)^{-1}$ (proved via linear sumcheck on $\widetilde{\tau}_2$ and inner-product sumcheck against the public inverse table $B_j = (\beta + T_j)^{-1}$).
4. **Batched Quadratic Gate Sumchecks + Batched `BaseFold` Openings**:
   - All elementwise quadratic/linear identities (Euclidean divisions, `RMSNorm` split brackets, `RoPE` rotations, causal Softmax argmax & postcard gates, `SwiGLU`, and active-domain zero-padding checks) on each hypercube $\{0,1\}^d$ are folded into a single $d$-round `BatchedCubicProof` shared verbatim between prover and verifier, while row reductions ($\sum_i X_{t,i}^2$, $\sum_j a_{t,j} = 1$, $\sum_j E_{t,j}$) reduce directly via the hypercube midpoint identity $\sum_{b \in \{0,1\}^k} \widetilde{F}(b, r_t) = 2^k \widetilde{F}(2^{-1}, \dots, 2^{-1}, r_t)$.
   - Finally, all accumulated multilinear evaluation claims on $\widetilde{W}$, $\widetilde{\tau}_1$, and $\widetilde{\tau}_2$ are verified via three batched executions of `BaseFold` `PC.Eval`. Soundness combines outer sumcheck/lookup Schwartz–Zippel error $\le O((N + d)/p) < 2^{-100}$ over our 126-bit field with BaseFold IOPP query soundness at rate $\rho = 1/8$ (where $q$ independent query chains yield proximity error $(1 - \delta + d\eta)^q$ under Zeilberger–Chen–Fisch 2024/2026 Theorem 4, or $\approx ((1 + \frac{1}{2m})/\sqrt{8})^q \approx 2^{-1.5 q}$ list-decoding query error at $q = 64$ queries under Haböck 2024).

---

## 5. Failure Modes and Defenses

| Failure Mode | How It Manifests | Defense in Protocol |
|---|---|---|
| **Honest human arithmetic / carry / transcription slip** | Single digit wrong in $Z_{i,j}$ or misread comma split | Pre-printed row & column cross-footing checksums ($s_A, s_B$) let the participant catch and localize 100% of single-cell errors before submission; intake Freivalds/Euclidean checks catch multi-cell slips. |
| **Lazy participant forging against printed checksums** | Submits fake $Z' \neq AB$ engineered to satisfy $Z'\mathbf{1} = A(B\mathbf{1})$ | Intake challenge is sampled **only after** the response is committed; see `INTAKE.md` for Blanch cross-sheet batching and committed secret weight sketches ($rk/(r+k)$ saving even at $c = 1$). |
| **Modular wraparound exploit in finite field** | Malicious prover chooses huge $G$ or $Q$ so $G^2 M \equiv d S^4 - \Delta_{\text{lo}} \pmod p$ while $G^2 M \gg p$ over $\mathbb{Z}$ | Base-1000 digit bounds enforce $G < 10^6, |X_i| \le 5 \cdot 10^8$, bounding $(G+1)^2 M + 1 + \Delta_{\text{hi}} \le 1.03 \times 10^{33}$ over $\mathbb{Z}$ (far below a 128/256-bit WHIR field, or covered across small human primes via CRT in `HUMAN_VERIFIER.md`). |
| **Sponsor / coordinator weight swap ("Benefactor hoax")** | Coordinator changes weights mid-run or substitutes an easier model | Addressed two ways: (1) a machine-free interactive sumcheck/LogUp-GKR proof verified directly by **one person with dice** in $|W| + \operatorname{polylog}$ small-field ops (`HUMAN_VERIFIER.md`), and (2) incremental WHIR linear-form claim folding over upstream `provekit-whir` (`BACKEND.md`). |
| **Participant churn & stragglers at layer barrier** | Layer $\ell+1$'s `RMSNorm` cannot begin until all tiles of layer $\ell$ finish; one dropped sheet stalls the frontier | Stateless deterministic `WorksheetId` addressing allows speculative duplicate assignment of the last $5\%$ tail tiles per layer without coordination state. |
| **Instruction-sifting blowup (9503–10073 a.t. bug)** | Materializing a flat circuit description larger than the execution | Zero flat circuit exists: wiring and tile slicing are $O(1)$ closed-form index functions of `(L, d, h, V, T)`. |
