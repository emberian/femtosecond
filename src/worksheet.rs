//! Human-Executable Worksheets, Printable Text/Markdown Rendering & Parsing,
//! Stateless Worker Execution, and Sublinear Intake Verification.
//!
//! Every single operation in the Llama-2 forward pass is decomposed into self-contained
//! worksheets that a participant (person with pencil/abacus or small helper agent) executes
//! using only the numbers printed on that sheet, returning outputs + explicit algebraic
//! certificates checked at intake without redoing the computation.

use crate::model::{
    div_round_euclid, div_round_i128, isqrt_u128, ExpPostcard, ModelConfig, QuantizedWeights,
    EXP_SCALE, SCALE, SCALE_SQ,
};
use crate::sha256::Transcript;
use std::fmt::Write as _;

pub const BM: usize = 8;
pub const BK: usize = 16;
pub const BN: usize = 8;
pub const SWIGLU_BLOCK: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    AttnNorm,
    QProj,
    KProj,
    VProj,
    AttentionHead,
    OProj,
    FfnNorm,
    W1Proj,
    W3Proj,
    SwiGlu,
    W2Proj,
    FinalNorm,
    LogitsProj,
}

impl Stage {
    pub fn name(&self) -> &'static str {
        match self {
            Stage::AttnNorm => "attn_rmsnorm",
            Stage::QProj => "wq_matmul",
            Stage::KProj => "wk_matmul",
            Stage::VProj => "wv_matmul",
            Stage::AttentionHead => "rope_causal_attn",
            Stage::OProj => "wo_matmul",
            Stage::FfnNorm => "ffn_rmsnorm",
            Stage::W1Proj => "w1_matmul",
            Stage::W3Proj => "w3_matmul",
            Stage::SwiGlu => "swiglu_gate",
            Stage::W2Proj => "w2_matmul",
            Stage::FinalNorm => "final_rmsnorm",
            Stage::LogitsProj => "logits_matmul",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorksheetId {
    pub layer: u16,
    pub stage: Stage,
    pub tile_m: u16,
    pub tile_k: u16,
    pub tile_n: u16,
}

impl WorksheetId {
    pub fn code(&self) -> String {
        format!(
            "L{:02}-{}-m{:03}-k{:03}-n{:03}",
            self.layer,
            self.stage.name(),
            self.tile_m,
            self.tile_k,
            self.tile_n
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatmulTileRequest {
    pub id: WorksheetId,
    /// `BM x BK` (`8 x 16`) slice of weight matrix `W` (rows `m0..m0+8`, cols `k0..k0+16`).
    pub a: [[i64; BK]; BM],
    /// `BK x BN` (`16 x 8`) slice of transposed activation `X^T` (`k0..k0+16` by tokens `n0..n0+8`).
    pub b: [[i64; BN]; BK],
    /// Pre-printed column sums `s_A[u] = \sum_{i=0}^{BM-1} a[i][u]` for self-checking.
    pub col_sums_a: [i64; BK],
    /// Pre-printed row sums `s_B[u] = \sum_{j=0}^{BN-1} b[u][j]` for self-checking.
    pub row_sums_b: [i64; BK],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatmulTileResponse {
    pub id: WorksheetId,
    /// Exact unrounded matrix product `z = a * b` (`8 x 8` = 64 integers).
    pub z: [[i64; BN]; BM],
    pub worker_row_sums: [i64; BM],
    pub worker_col_sums: [i64; BN],
    pub annotation: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RmsNormRequest {
    pub id: WorksheetId,
    pub dim: usize,
    pub eps_int: u128,
    pub numerator: u128,
    pub x_row: Vec<i64>,
    pub gamma: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RmsNormResponse {
    pub id: WorksheetId,
    pub sum_sq_plus_eps: u128,
    pub inv_rms_g: i64,
    pub slack_lo: u128,
    pub slack_hi: u128,
    pub y_row: Vec<i64>,
    pub rem_row: Vec<i64>,
    pub annotation: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionHeadRequest {
    pub id: WorksheetId,
    pub head_idx: usize,
    pub head_size: usize,
    pub seq_len_t: usize,
    pub kappa: i64,
    /// `T x head_size` query slice for this head.
    pub q_head: Vec<i64>,
    /// `T x head_size` key slice for the corresponding KV head.
    pub k_head: Vec<i64>,
    /// `T x head_size` value slice for the corresponding KV head.
    pub v_head: Vec<i64>,
    /// `T x (head_size / 2)` precomputed RoPE `cos` in milli-units.
    pub freq_real: Vec<i64>,
    /// `T x (head_size / 2)` precomputed RoPE `sin` in milli-units.
    pub freq_imag: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionRowCert {
    pub scores: Vec<i64>,
    pub score_rems: Vec<i64>,
    pub argmax_idx: usize,
    pub clipped: Vec<bool>,
    pub exp_u: Vec<usize>,
    pub exp_v: Vec<usize>,
    pub exp_vals: Vec<i64>,
    pub exp_rems: Vec<i64>,
    pub exp_sum: i64,
    pub probs: Vec<i64>,
    pub prob_rems: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionHeadResponse {
    pub id: WorksheetId,
    pub q_rot: Vec<i64>,
    pub q_rot_rems: Vec<i64>,
    pub k_rot: Vec<i64>,
    pub k_rot_rems: Vec<i64>,
    pub rows: Vec<AttentionRowCert>,
    pub att_out: Vec<i64>,
    pub att_out_rems: Vec<i64>,
    pub annotation: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwiGluRequest {
    pub id: WorksheetId,
    pub h1: Vec<i64>,
    pub h3: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwiGluResponse {
    pub id: WorksheetId,
    pub clipped: Vec<bool>,
    pub exp_u: Vec<usize>,
    pub exp_v: Vec<usize>,
    pub exp_vals: Vec<i64>,
    pub exp_rems: Vec<i64>,
    pub silu_vals: Vec<i64>,
    pub silu_rems: Vec<i64>,
    pub gated_vals: Vec<i64>,
    pub gated_rems: Vec<i64>,
    pub annotation: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkCheckAccounting {
    pub worker_muls: u64,
    pub worker_adds: u64,
    pub worker_divs_or_sqrts: u64,
    pub checker_muls: u64,
    pub checker_adds: u64,
    pub checker_divs_or_sqrts: u64,
}

impl WorkCheckAccounting {
    pub fn accumulate(&mut self, other: Self) {
        self.worker_muls += other.worker_muls;
        self.worker_adds += other.worker_adds;
        self.worker_divs_or_sqrts += other.worker_divs_or_sqrts;
        self.checker_muls += other.checker_muls;
        self.checker_adds += other.checker_adds;
        self.checker_divs_or_sqrts += other.checker_divs_or_sqrts;
    }
}

impl MatmulTileRequest {
    pub fn new(id: WorksheetId, a: [[i64; BK]; BM], b: [[i64; BN]; BK]) -> Self {
        let mut col_sums_a = [0i64; BK];
        for u in 0..BK {
            col_sums_a[u] = (0..BM).map(|i| a[i][u]).sum();
        }
        let mut row_sums_b = [0i64; BK];
        for u in 0..BK {
            row_sums_b[u] = (0..BN).map(|j| b[u][j]).sum();
        }
        Self {
            id,
            a,
            b,
            col_sums_a,
            row_sums_b,
        }
    }

    /// Render a complete, self-contained single-page human worksheet in plain Markdown/ASCII.
    pub fn render_human_sheet(&self) -> String {
        let mut out = String::with_capacity(4096);
        let _ = writeln!(&mut out, "# FEMTOSECOND WORKSHEET {}", self.id.code());
        let _ = writeln!(
            &mut out,
            "Task: Multiply the 8x16 weight block A by the 16x8 token-activation block B over exact integers."
        );
        let _ = writeln!(
            &mut out,
            "For each cell (i, j), compute Z[i][j] = sum_{{u=0..15}} A[i][u] * B[u][j]."
        );
        let _ = writeln!(
            &mut out,
            "Self-check before hand-in: sum each row of Z and verify RowSum[i] == sum_u A[i][u] * s_B[u];"
        );
        let _ = writeln!(
            &mut out,
            "sum each column of Z and verify ColSum[j] == sum_u s_A[u] * B[u][j].\n"
        );

        let _ = writeln!(&mut out, "## Matrix A (8 rows x 16 cols) + pre-printed column sums s_A");
        for i in 0..BM {
            let _ = write!(&mut out, "A[{:02}]:", i);
            for u in 0..BK {
                let _ = write!(&mut out, " {:6}", self.a[i][u]);
            }
            let _ = writeln!(&mut out);
        }
        let _ = write!(&mut out, "s_A  :");
        for u in 0..BK {
            let _ = write!(&mut out, " {:6}", self.col_sums_a[u]);
        }
        let _ = writeln!(&mut out, "\n");

        let _ = writeln!(&mut out, "## Matrix B (16 rows x 8 cols) + pre-printed row sums s_B");
        for u in 0..BK {
            let _ = write!(&mut out, "B[{:02}]:", u);
            for j in 0..BN {
                let _ = write!(&mut out, " {:7}", self.b[u][j]);
            }
            let _ = writeln!(&mut out, " | s_B[{:02}] = {:8}", u, self.row_sums_b[u]);
        }

        let _ = writeln!(&mut out, "\n## Completed Product Z (fill all 8 rows of 8 integers)");
        for i in 0..BM {
            let _ = writeln!(
                &mut out,
                "Z[{:02}]:       _       _       _       _       _       _       _       _ | RowSum[{:02}] = _",
                i, i
            );
        }
        let _ = writeln!(
            &mut out,
            "ColSum:      _       _       _       _       _       _       _       _"
        );
        let _ = writeln!(&mut out, "Annotation: by hand");
        out
    }
}

impl MatmulTileResponse {
    /// Render a completed human worksheet with all filled values and cross-footing marginals.
    pub fn render_completed_sheet(&self, req: &MatmulTileRequest) -> String {
        let mut out = String::with_capacity(4096);
        let _ = writeln!(&mut out, "# FEMTOSECOND WORKSHEET {}", self.id.code());
        let _ = writeln!(&mut out, "## Matrix A (8 rows x 16 cols)");
        for i in 0..BM {
            let _ = write!(&mut out, "A[{:02}]:", i);
            for u in 0..BK {
                let _ = write!(&mut out, " {:6}", req.a[i][u]);
            }
            let _ = writeln!(&mut out);
        }
        let _ = write!(&mut out, "s_A  :");
        for u in 0..BK {
            let _ = write!(&mut out, " {:6}", req.col_sums_a[u]);
        }
        let _ = writeln!(&mut out, "\n\n## Matrix B (16 rows x 8 cols)");
        for u in 0..BK {
            let _ = write!(&mut out, "B[{:02}]:", u);
            for j in 0..BN {
                let _ = write!(&mut out, " {:7}", req.b[u][j]);
            }
            let _ = writeln!(&mut out, " | s_B[{:02}] = {:8}", u, req.row_sums_b[u]);
        }
        let _ = writeln!(&mut out, "\n## Completed Product Z");
        for i in 0..BM {
            let _ = write!(&mut out, "Z[{:02}]:", i);
            for j in 0..BN {
                let _ = write!(&mut out, " {:9}", self.z[i][j]);
            }
            let _ = writeln!(&mut out, " | RowSum[{:02}] = {:10}", i, self.worker_row_sums[i]);
        }
        let _ = write!(&mut out, "ColSum:");
        for j in 0..BN {
            let _ = write!(&mut out, " {:9}", self.worker_col_sums[j]);
        }
        let _ = writeln!(&mut out, "\nAnnotation: {}", self.annotation);
        out
    }

    /// Parse a completed human worksheet back from its plain-text representation.
    pub fn parse_completed_sheet(id: WorksheetId, text: &str) -> Result<Self, String> {
        let mut z = [[0i64; BN]; BM];
        let mut seen_rows = [false; BM];
        let mut worker_row_sums = [0i64; BM];
        let mut worker_col_sums = [0i64; BN];
        let mut seen_col_sum = false;
        let mut annotation = String::new();

        for line in text.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("Z[") {
                let (idx_str, after_br) = rest
                    .split_once("]:")
                    .ok_or_else(|| format!("malformed Z row line: {}", trimmed))?;
                let row_idx: usize = idx_str
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid row index: {}", idx_str))?;
                if row_idx >= BM {
                    return Err("Z row index out of range".into());
                }
                let (vals_part, rsum_part) = after_br
                    .split_once('|')
                    .ok_or_else(|| format!("missing '| RowSum' on Z[{}]", row_idx))?;
                let nums: Vec<i64> = vals_part
                    .split_whitespace()
                    .map(|s| s.replace(',', "").parse::<i64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("bad integer in Z[{}]: {}", row_idx, e))?;
                if nums.len() != BN {
                    return Err(format!("expected {} cols in Z[{}], got {}", BN, row_idx, nums.len()));
                }
                for j in 0..BN {
                    z[row_idx][j] = nums[j];
                }
                let (_, rsum_val_str) = rsum_part
                    .split_once('=')
                    .ok_or_else(|| "missing '=' in RowSum".to_string())?;
                worker_row_sums[row_idx] = rsum_val_str
                    .trim()
                    .replace(',', "")
                    .parse::<i64>()
                    .map_err(|e| format!("bad RowSum: {}", e))?;
                seen_rows[row_idx] = true;
            } else if let Some(rest) = trimmed.strip_prefix("ColSum:") {
                let nums: Vec<i64> = rest
                    .split_whitespace()
                    .map(|s| s.replace(',', "").parse::<i64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("bad integer in ColSum: {}", e))?;
                if nums.len() != BN {
                    return Err("wrong ColSum length".into());
                }
                for j in 0..BN {
                    worker_col_sums[j] = nums[j];
                }
                seen_col_sum = true;
            } else if let Some(rest) = trimmed.strip_prefix("Annotation:") {
                annotation = rest.trim().to_string();
            }
        }

        if !seen_rows.iter().all(|&b| b) || !seen_col_sum {
            return Err("incomplete worksheet: missing Z rows or ColSum".into());
        }
        Ok(Self {
            id,
            z,
            worker_row_sums,
            worker_col_sums,
            annotation,
        })
    }
}

/// Stateless participant execution of one `MatmulTile` (`1,024` muls, `960` adds + self-check).
pub fn execute_matmul_tile(req: &MatmulTileRequest, annotation: &str) -> MatmulTileResponse {
    let mut z = [[0i64; BN]; BM];
    let mut worker_row_sums = [0i64; BM];
    let mut worker_col_sums = [0i64; BN];
    for i in 0..BM {
        for j in 0..BN {
            let mut acc = 0i64;
            for u in 0..BK {
                acc += req.a[i][u] * req.b[u][j];
            }
            z[i][j] = acc;
            worker_row_sums[i] += acc;
            worker_col_sums[j] += acc;
        }
    }
    MatmulTileResponse {
        id: req.id,
        z,
        worker_row_sums,
        worker_col_sums,
        annotation: annotation.to_string(),
    }
}

/// Sublinear intake verifier for `MatmulTile`:
/// Samples a post-submission 3-digit Freivalds vector `v in [1, 1000]^BN` ONLY AFTER
/// absorbing `resp.z` (plus `intake_secret_seed`), and checks `A * (B * v) == Z * v`
/// in `320` multiplications vs. the participant's `1,024` multiplications (3.2x reduction!).
pub fn verify_matmul_tile_intake(
    req: &MatmulTileRequest,
    resp: &MatmulTileResponse,
    intake_secret_seed: &[u8; 32],
) -> Result<WorkCheckAccounting, &'static str> {
    if req.id != resp.id || resp.annotation.trim().is_empty() {
        return Err("worksheet ID mismatch or missing participant annotation");
    }

    // 1. Check cross-footing row/column sums (addition-only self-consistency).
    for i in 0..BM {
        let rsum: i64 = resp.z[i].iter().sum();
        if rsum != resp.worker_row_sums[i] {
            return Err("worker row sum inconsistent with Z");
        }
    }
    for j in 0..BN {
        let csum: i64 = (0..BM).map(|i| resp.z[i][j]).sum();
        if csum != resp.worker_col_sums[j] {
            return Err("worker col sum inconsistent with Z");
        }
    }

    // 2. Post-submission randomized Freivalds check `A * (B * v) == Z * v`.
    let mut tr = Transcript::new(b"femtosecond.intake.matmul");
    tr.absorb_bytes(b"secret", intake_secret_seed);
    tr.absorb_bytes(b"sheet_id", req.id.code().as_bytes());
    for i in 0..BM {
        for j in 0..BN {
            tr.absorb_u64(b"z_ij", resp.z[i][j] as u64);
        }
    }
    let mut v = [0i128; BN];
    for j in 0..BN {
        let raw = tr.squeeze_pow2_index(b"freivalds_v", 1024) as i128;
        v[j] = raw + 1; // in 1..=1024
    }

    // u = B * v (BK * BN = 128 muls)
    let mut u_vec = [0i128; BK];
    for u in 0..BK {
        let mut acc = 0i128;
        for j in 0..BN {
            acc += (req.b[u][j] as i128) * v[j];
        }
        u_vec[u] = acc;
    }

    // lhs = A * u (BM * BK = 128 muls), rhs = Z * v (BM * BN = 64 muls) -> 320 muls total!
    for i in 0..BM {
        let mut lhs = 0i128;
        for u in 0..BK {
            lhs += (req.a[i][u] as i128) * u_vec[u];
        }
        let mut rhs = 0i128;
        for j in 0..BN {
            rhs += (resp.z[i][j] as i128) * v[j];
        }
        if lhs != rhs {
            return Err("Freivalds post-submission check rejected forged or erroneous Z");
        }
    }

    Ok(WorkCheckAccounting {
        worker_muls: (BM * BK * BN) as u64,          // 1,024
        worker_adds: (BM * (BK - 1) * BN + 112) as u64, // 1,072
        worker_divs_or_sqrts: 0,
        checker_muls: (BK * BN + BM * BK + BM * BN) as u64, // 320
        checker_adds: (BK * (BN - 1) + BM * (BK - 1) + BM * (BN - 1) + 112) as u64,
        checker_divs_or_sqrts: 0,
    })
}

/// Stateless participant execution of `RmsNorm` on one token row.
pub fn execute_rmsnorm_sheet(req: &RmsNormRequest, annotation: &str) -> RmsNormResponse {
    let mut sum_sq: u128 = req.eps_int;
    for &x in &req.x_row {
        let xi = x as i128;
        sum_sq += (xi * xi) as u128;
    }
    let g_u128 = isqrt_u128(req.numerator / sum_sq);
    let g_sq_m = g_u128 * g_u128 * sum_sq;
    let gp1_sq_m = (g_u128 + 1) * (g_u128 + 1) * sum_sq;
    let slack_lo = req.numerator - g_sq_m;
    let slack_hi = gp1_sq_m - 1 - req.numerator;
    let g = g_u128 as i64;

    let mut y_row = Vec::with_capacity(req.dim);
    let mut rem_row = Vec::with_capacity(req.dim);
    for i in 0..req.dim {
        let prod = (req.x_row[i] as i128) * (g as i128) * (req.gamma[i] as i128);
        let (q, r) = div_round_i128(prod, SCALE_SQ as i128);
        y_row.push(q);
        rem_row.push(r);
    }

    RmsNormResponse {
        id: req.id,
        sum_sq_plus_eps: sum_sq,
        inv_rms_g: g,
        slack_lo,
        slack_hi,
        y_row,
        rem_row,
        annotation: annotation.to_string(),
    }
}

/// Intake verifier for `RmsNorm`:
/// Verifies `G` via `G^2 M + slack_lo == numerator` and `(G+1)^2 M - 1 - slack_hi == numerator`
/// with **zero square roots and zero divisions**, and checks the `d` rescalings via a single
/// post-submission random linear combination!
pub fn verify_rmsnorm_intake(
    req: &RmsNormRequest,
    resp: &RmsNormResponse,
    intake_secret_seed: &[u8; 32],
) -> Result<WorkCheckAccounting, &'static str> {
    if req.id != resp.id
        || resp.inv_rms_g < 0
        || resp.y_row.len() != req.dim
        || resp.rem_row.len() != req.dim
        || resp.annotation.trim().is_empty()
    {
        return Err("malformed RmsNormResponse");
    }

    // Verify M = sum X_i^2 + eps_int
    let mut m_expected = req.eps_int;
    for &x in &req.x_row {
        let xi = x as i128;
        m_expected += (xi * xi) as u128;
    }
    if m_expected != resp.sum_sq_plus_eps {
        return Err("RmsNorm sum-of-squares mismatch");
    }

    // Verify inverse-RMS bracket without sqrt or division!
    let g = resp.inv_rms_g as u128;
    let m = resp.sum_sq_plus_eps;
    if g.saturating_mul(g).saturating_mul(m).saturating_add(resp.slack_lo) != req.numerator {
        return Err("RmsNorm lower bracket failed");
    }
    let gp1 = g + 1;
    if gp1
        .saturating_mul(gp1)
        .saturating_mul(m)
        .checked_sub(1 + resp.slack_hi)
        != Some(req.numerator)
    {
        return Err("RmsNorm upper bracket failed");
    }

    // Check range of remainders and check rescaling by post-submission random linear probe
    let mut tr = Transcript::new(b"femtosecond.intake.rmsnorm");
    tr.absorb_bytes(b"secret", intake_secret_seed);
    tr.absorb_bytes(b"sheet_id", req.id.code().as_bytes());
    for i in 0..req.dim {
        let r = resp.rem_row[i];
        if !(0..SCALE_SQ).contains(&r) {
            return Err("RmsNorm remainder out of [0, 10^6)");
        }
        tr.absorb_u64(b"y", resp.y_row[i] as u64);
        tr.absorb_u64(b"r", r as u64);
    }

    let mut lhs_probe = 0i128;
    let mut v_sum = 0i128;
    let mut y_probe = 0i128;
    let mut r_probe = 0i128;
    for i in 0..req.dim {
        let vi = (tr.squeeze_pow2_index(b"v", 1024) as i128) + 1;
        v_sum += vi;
        lhs_probe += vi * (req.x_row[i] as i128) * (req.gamma[i] as i128);
        y_probe += vi * (resp.y_row[i] as i128);
        r_probe += vi * (resp.rem_row[i] as i128);
    }
    let total_lhs = lhs_probe * (resp.inv_rms_g as i128) + (SCALE_SQ as i128 / 2) * v_sum;
    let total_rhs = (SCALE_SQ as i128) * y_probe + r_probe;
    if total_lhs != total_rhs {
        return Err("RmsNorm random linear rescaling check failed");
    }

    Ok(WorkCheckAccounting {
        worker_muls: (3 * req.dim + 4) as u64,
        worker_adds: (2 * req.dim + 6) as u64,
        worker_divs_or_sqrts: (req.dim + 5) as u64, // 5 Newton divisions + d rescalings
        checker_muls: (4 * req.dim + 6) as u64,
        checker_adds: (4 * req.dim + 4) as u64,
        checker_divs_or_sqrts: 0, // ZERO divisions and ZERO square roots!
    })
}

/// Stateless participant execution of one Attention Head (`RoPE + Causal QK^T + Softmax + PV`).
pub fn execute_attention_head(
    req: &AttentionHeadRequest,
    postcard: &ExpPostcard,
    annotation: &str,
) -> AttentionHeadResponse {
    let t_len = req.seq_len_t;
    let hs = req.head_size;
    let half = hs / 2;

    let mut q_rot = vec![0i64; t_len * hs];
    let mut q_rot_rems = vec![0i64; t_len * hs];
    let mut k_rot = vec![0i64; t_len * hs];
    let mut k_rot_rems = vec![0i64; t_len * hs];

    for t in 0..t_len {
        for m in 0..half {
            let cr = req.freq_real[t * half + m];
            let ci = req.freq_imag[t * half + m];
            let q0 = req.q_head[t * hs + 2 * m];
            let q1 = req.q_head[t * hs + 2 * m + 1];
            let (qr0, qrem0) = div_round_euclid(q0 * cr - q1 * ci, SCALE);
            let (qr1, qrem1) = div_round_euclid(q0 * ci + q1 * cr, SCALE);
            q_rot[t * hs + 2 * m] = qr0;
            q_rot[t * hs + 2 * m + 1] = qr1;
            q_rot_rems[t * hs + 2 * m] = qrem0;
            q_rot_rems[t * hs + 2 * m + 1] = qrem1;

            let k0 = req.k_head[t * hs + 2 * m];
            let k1 = req.k_head[t * hs + 2 * m + 1];
            let (kr0, krem0) = div_round_euclid(k0 * cr - k1 * ci, SCALE);
            let (kr1, krem1) = div_round_euclid(k0 * ci + k1 * cr, SCALE);
            k_rot[t * hs + 2 * m] = kr0;
            k_rot[t * hs + 2 * m + 1] = kr1;
            k_rot_rems[t * hs + 2 * m] = krem0;
            k_rot_rems[t * hs + 2 * m + 1] = krem1;
        }
    }

    let mut rows = Vec::with_capacity(t_len);
    let mut att_out = vec![0i64; t_len * hs];
    let mut att_out_rems = vec![0i64; t_len * hs];

    for t in 0..t_len {
        let mut scores = Vec::with_capacity(t + 1);
        let mut score_rems = Vec::with_capacity(t + 1);
        let mut argmax_idx = 0usize;
        let mut max_val = i64::MIN;

        for j in 0..=t {
            let mut dot = 0i128;
            for r in 0..hs {
                dot += (q_rot[t * hs + r] as i128) * (k_rot[j * hs + r] as i128);
            }
            let (sc, srem) = div_round_i128(dot * (req.kappa as i128), SCALE_SQ as i128);
            if sc > max_val {
                max_val = sc;
                argmax_idx = j;
            }
            scores.push(sc);
            score_rems.push(srem);
        }

        let mut clipped = Vec::with_capacity(t + 1);
        let mut exp_u = Vec::with_capacity(t + 1);
        let mut exp_v = Vec::with_capacity(t + 1);
        let mut exp_vals = Vec::with_capacity(t + 1);
        let mut exp_rems = Vec::with_capacity(t + 1);
        let mut exp_sum = 0i64;

        for j in 0..=t {
            let (cl, u, v, ev, erem) = postcard.eval_neg_milli(max_val - scores[j]);
            clipped.push(cl);
            exp_u.push(u);
            exp_v.push(v);
            exp_vals.push(ev);
            exp_rems.push(erem);
            exp_sum += ev;
        }

        let mut probs = Vec::with_capacity(t + 1);
        let mut prob_rems = Vec::with_capacity(t + 1);
        for j in 0..=t {
            let (p, prem) = div_round_euclid(exp_vals[j] * SCALE, exp_sum);
            probs.push(p);
            prob_rems.push(prem);
        }

        for r in 0..hs {
            let mut acc = 0i64;
            for j in 0..=t {
                acc += probs[j] * req.v_head[j * hs + r];
            }
            let (o, orem) = div_round_euclid(acc, SCALE);
            att_out[t * hs + r] = o;
            att_out_rems[t * hs + r] = orem;
        }

        rows.push(AttentionRowCert {
            scores,
            score_rems,
            argmax_idx,
            clipped,
            exp_u,
            exp_v,
            exp_vals,
            exp_rems,
            exp_sum,
            probs,
            prob_rems,
        });
    }

    AttentionHeadResponse {
        id: req.id,
        q_rot,
        q_rot_rems,
        k_rot,
        k_rot_rems,
        rows,
        att_out,
        att_out_rems,
        annotation: annotation.to_string(),
    }
}

/// Intake verifier for `AttentionHeadSheet`:
/// Checks causal `Q_rot * K_rot^T` and `P * V` via post-submission Freivalds vectors
/// rather than recomputing the `O(T^2 * d_h)` inner products, checks row maxima via
/// `argmax_idx` in `O(1)` per entry, and checks every Softmax division via `P * exp_sum + rem`
/// with **zero divisions**!
pub fn verify_attention_head_intake(
    req: &AttentionHeadRequest,
    resp: &AttentionHeadResponse,
    postcard: &ExpPostcard,
    intake_secret_seed: &[u8; 32],
) -> Result<WorkCheckAccounting, &'static str> {
    let t_len = req.seq_len_t;
    let hs = req.head_size;
    let half = hs / 2;
    if req.id != resp.id
        || resp.q_rot.len() != t_len * hs
        || resp.k_rot.len() != t_len * hs
        || resp.att_out.len() != t_len * hs
        || resp.rows.len() != t_len
        || resp.annotation.trim().is_empty()
    {
        return Err("malformed AttentionHeadResponse");
    }

    // Verify RoPE rotations via Euclidean identities
    for t in 0..t_len {
        for m in 0..half {
            let cr = req.freq_real[t * half + m];
            let ci = req.freq_imag[t * half + m];
            let i0 = t * hs + 2 * m;
            let i1 = i0 + 1;
            if !(0..SCALE).contains(&resp.q_rot_rems[i0])
                || !(0..SCALE).contains(&resp.q_rot_rems[i1])
                || !(0..SCALE).contains(&resp.k_rot_rems[i0])
                || !(0..SCALE).contains(&resp.k_rot_rems[i1])
            {
                return Err("RoPE remainder out of [0, 1000)");
            }
            let q0 = req.q_head[i0];
            let q1 = req.q_head[i1];
            if q0 * cr - q1 * ci + SCALE / 2 != SCALE * resp.q_rot[i0] + resp.q_rot_rems[i0] {
                return Err("RoPE q0 failed");
            }
            if q0 * ci + q1 * cr + SCALE / 2 != SCALE * resp.q_rot[i1] + resp.q_rot_rems[i1] {
                return Err("RoPE q1 failed");
            }
            let k0 = req.k_head[i0];
            let k1 = req.k_head[i1];
            if k0 * cr - k1 * ci + SCALE / 2 != SCALE * resp.k_rot[i0] + resp.k_rot_rems[i0] {
                return Err("RoPE k0 failed");
            }
            if k0 * ci + k1 * cr + SCALE / 2 != SCALE * resp.k_rot[i1] + resp.k_rot_rems[i1] {
                return Err("RoPE k1 failed");
            }
        }
    }

    let mut tr = Transcript::new(b"femtosecond.intake.attn");
    tr.absorb_bytes(b"secret", intake_secret_seed);
    tr.absorb_bytes(b"sheet_id", req.id.code().as_bytes());
    for row in &resp.rows {
        for &s in &row.scores {
            tr.absorb_u64(b"sc", s as u64);
        }
        for &p in &row.probs {
            tr.absorb_u64(b"pr", p as u64);
        }
    }
    for &o in &resp.att_out {
        tr.absorb_u64(b"ao", o as u64);
    }

    // Verify Softmax certificates (argmax + postcard exp + division remainder)
    let n_tri = t_len * (t_len + 1) / 2;
    for (t, row) in resp.rows.iter().enumerate() {
        let len = t + 1;
        if row.scores.len() != len
            || row.score_rems.len() != len
            || row.argmax_idx >= len
            || row.exp_vals.len() != len
            || row.probs.len() != len
            || row.prob_rems.len() != len
        {
            return Err("malformed AttentionRowCert");
        }
        let max_sc = row.scores[row.argmax_idx];
        let mut esum_check = 0i64;
        for j in 0..len {
            if !(0..SCALE_SQ).contains(&row.score_rems[j]) {
                return Err("score remainder out of range");
            }
            let delta = max_sc - row.scores[j];
            if delta < 0 {
                return Err("argmax_idx witness is not row maximum");
            }
            if row.clipped[j] {
                if delta < 10_000 || row.exp_vals[j] != 0 || row.exp_rems[j] != 0 {
                    return Err("invalid clipped exp entry");
                }
            } else {
                let u = row.exp_u[j];
                let v = row.exp_v[j];
                if u >= 100 || v >= 100 || (100 * u + v) as i64 != delta {
                    return Err("invalid base-100 split of delta");
                }
                if !(0..EXP_SCALE).contains(&row.exp_rems[j]) {
                    return Err("exp remainder out of range");
                }
                if postcard.t_hi[u] * postcard.t_lo[v] + EXP_SCALE / 2
                    != EXP_SCALE * row.exp_vals[j] + row.exp_rems[j]
                {
                    return Err("postcard exp multiplication failed");
                }
            }
            esum_check += row.exp_vals[j];
        }
        if esum_check <= 0 || esum_check != row.exp_sum {
            return Err("Softmax exp_sum mismatch");
        }
        for j in 0..len {
            let rem = row.prob_rems[j];
            if !(0..row.exp_sum).contains(&rem) {
                return Err("Softmax division remainder out of [0, exp_sum)");
            }
            if row.exp_vals[j] * SCALE + (row.exp_sum / 2) != row.probs[j] * row.exp_sum + rem {
                return Err("Softmax Euclidean division check failed");
            }
        }
    }

    // Freivalds check on causal `Q_rot * K_rot^T` (masked lower triangle) and `P * V`!
    // Sample `v_key[0..T]` for QK^T and `v_head_dim[0..hs]` for PV.
    let mut v_key = vec![0i128; t_len];
    for j in 0..t_len {
        v_key[j] = (tr.squeeze_pow2_index(b"vk", 1024) as i128) + 1;
    }
    // Check for each t: kappa * <q_rot[t], \sum_{j<=t} v_key[j] k_rot[j]> + 5e5 * \sum_{j<=t} v_key[j]
    // == 10^6 * \sum_{j<=t} v_key[j] scores[t,j] + \sum_{j<=t} v_key[j] score_rems[t,j]
    // Notice `\sum_{j<=t} v_key[j] k_rot[j]` is maintained as a running prefix vector in O(T * hs) total ops!
    let mut running_k = vec![0i128; hs];
    let mut running_vsum = 0i128;
    for t in 0..t_len {
        let vk = v_key[t];
        running_vsum += vk;
        for r in 0..hs {
            running_k[r] += vk * (resp.k_rot[t * hs + r] as i128);
        }
        let mut dot = 0i128;
        for r in 0..hs {
            dot += (resp.q_rot[t * hs + r] as i128) * running_k[r];
        }
        let lhs = dot * (req.kappa as i128) + (SCALE_SQ as i128 / 2) * running_vsum;
        let mut sc_comb = 0i128;
        let mut rem_comb = 0i128;
        for j in 0..=t {
            sc_comb += v_key[j] * (resp.rows[t].scores[j] as i128);
            rem_comb += v_key[j] * (resp.rows[t].score_rems[j] as i128);
        }
        if lhs != (SCALE_SQ as i128) * sc_comb + rem_comb {
            return Err("Attention causal QK^T Freivalds prefix check rejected");
        }
    }

    // Freivalds check on `P * V = att_out`: sample `v_d[0..hs]`, precompute `u_v[j] = <V[j], v_d>` in O(T * hs)!
    let mut v_d = vec![0i128; hs];
    let mut vd_sum = 0i128;
    for r in 0..hs {
        let val = (tr.squeeze_pow2_index(b"vd", 1024) as i128) + 1;
        v_d[r] = val;
        vd_sum += val;
    }
    let mut u_v = vec![0i128; t_len];
    for j in 0..t_len {
        let mut acc = 0i128;
        for r in 0..hs {
            acc += (req.v_head[j * hs + r] as i128) * v_d[r];
        }
        u_v[j] = acc;
    }
    for t in 0..t_len {
        for r in 0..hs {
            if !(0..SCALE).contains(&resp.att_out_rems[t * hs + r]) {
                return Err("att_out remainder out of [0, 1000)");
            }
        }
        let mut lhs = (SCALE as i128 / 2) * vd_sum;
        for j in 0..=t {
            lhs += (resp.rows[t].probs[j] as i128) * u_v[j];
        }
        let mut ao_comb = 0i128;
        let mut rem_comb = 0i128;
        for r in 0..hs {
            ao_comb += (resp.att_out[t * hs + r] as i128) * v_d[r];
            rem_comb += (resp.att_out_rems[t * hs + r] as i128) * v_d[r];
        }
        if lhs != (SCALE as i128) * ao_comb + rem_comb {
            return Err("Attention PV Freivalds check rejected");
        }
    }

    let worker_muls = (4 * t_len * hs + 2 * n_tri * hs + 3 * n_tri) as u64;
    let checker_muls = (4 * t_len * hs + 5 * t_len * hs + 5 * n_tri) as u64;
    Ok(WorkCheckAccounting {
        worker_muls,
        worker_adds: worker_muls,
        worker_divs_or_sqrts: n_tri as u64, // Softmax divisions
        checker_muls,
        checker_adds: checker_muls,
        checker_divs_or_sqrts: 0, // ZERO divisions!
    })
}

/// Stateless participant execution of a `SwiGluTile`.
pub fn execute_swiglu_sheet(
    req: &SwiGluRequest,
    postcard: &ExpPostcard,
    annotation: &str,
) -> SwiGluResponse {
    let n = req.h1.len();
    assert_eq!(req.h3.len(), n);
    let mut clipped = Vec::with_capacity(n);
    let mut exp_u = Vec::with_capacity(n);
    let mut exp_v = Vec::with_capacity(n);
    let mut exp_vals = Vec::with_capacity(n);
    let mut exp_rems = Vec::with_capacity(n);
    let mut silu_vals = Vec::with_capacity(n);
    let mut silu_rems = Vec::with_capacity(n);
    let mut gated_vals = Vec::with_capacity(n);
    let mut gated_rems = Vec::with_capacity(n);

    for i in 0..n {
        let x = req.h1[i];
        let (cl, u, v, ev, erem) = postcard.eval_neg_milli(x.abs());
        let denom = EXP_SCALE + ev;
        let num = if x >= 0 { EXP_SCALE * x } else { ev * x };
        let (silu, srem) = div_round_euclid(num, denom);
        let (g, grem) = div_round_euclid(silu * req.h3[i], SCALE);

        clipped.push(cl);
        exp_u.push(u);
        exp_v.push(v);
        exp_vals.push(ev);
        exp_rems.push(erem);
        silu_vals.push(silu);
        silu_rems.push(srem);
        gated_vals.push(g);
        gated_rems.push(grem);
    }

    SwiGluResponse {
        id: req.id,
        clipped,
        exp_u,
        exp_v,
        exp_vals,
        exp_rems,
        silu_vals,
        silu_rems,
        gated_vals,
        gated_rems,
        annotation: annotation.to_string(),
    }
}

/// Intake verifier for `SwiGluTile` (verifies every `SiLU` rational division using multiplication
/// + remainder range, with zero divisions).
pub fn verify_swiglu_intake(
    req: &SwiGluRequest,
    resp: &SwiGluResponse,
    postcard: &ExpPostcard,
) -> Result<WorkCheckAccounting, &'static str> {
    let n = req.h1.len();
    if req.id != resp.id
        || resp.silu_vals.len() != n
        || resp.gated_vals.len() != n
        || resp.annotation.trim().is_empty()
    {
        return Err("malformed SwiGluResponse");
    }

    for i in 0..n {
        let x = req.h1[i];
        let abs_x = x.abs();
        if resp.clipped[i] {
            if abs_x < 10_000 || resp.exp_vals[i] != 0 || resp.exp_rems[i] != 0 {
                return Err("invalid clipped SwiGLU exp");
            }
        } else {
            let u = resp.exp_u[i];
            let v = resp.exp_v[i];
            if u >= 100 || v >= 100 || (100 * u + v) as i64 != abs_x {
                return Err("invalid base-100 split in SwiGLU");
            }
            if !(0..EXP_SCALE).contains(&resp.exp_rems[i]) {
                return Err("SwiGLU exp remainder out of range");
            }
            if postcard.t_hi[u] * postcard.t_lo[v] + EXP_SCALE / 2
                != EXP_SCALE * resp.exp_vals[i] + resp.exp_rems[i]
            {
                return Err("SwiGLU postcard product mismatch");
            }
        }
        let ev = resp.exp_vals[i];
        let denom = EXP_SCALE + ev;
        let num = if x >= 0 { EXP_SCALE * x } else { ev * x };
        let srem = resp.silu_rems[i];
        if !(0..denom).contains(&srem) {
            return Err("SiLU remainder out of [0, 10000 + E)");
        }
        if num + (denom / 2) != resp.silu_vals[i] * denom + srem {
            return Err("SiLU Euclidean division check failed");
        }
        let grem = resp.gated_rems[i];
        if !(0..SCALE).contains(&grem) {
            return Err("SwiGLU gate remainder out of [0, 1000)");
        }
        if resp.silu_vals[i] * req.h3[i] + (SCALE / 2) != resp.gated_vals[i] * SCALE + grem {
            return Err("SwiGLU gating product check failed");
        }
    }

    Ok(WorkCheckAccounting {
        worker_muls: (3 * n) as u64,
        worker_adds: (3 * n) as u64,
        worker_divs_or_sqrts: n as u64, // n long divisions by (10000 + E)
        checker_muls: (3 * n) as u64,
        checker_adds: (3 * n) as u64,
        checker_divs_or_sqrts: 0, // ZERO long divisions!
    })
}

/// Complete record of a crowd-executed forward pass (assembled strictly from verified worksheets).
pub struct CrowdExecutionTrace {
    pub cfg: ModelConfig,
    pub prompt_tokens: Vec<usize>,
    pub total_worksheets: usize,
    pub matmul_worksheets: usize,
    pub accounting: WorkCheckAccounting,
    pub sample_rendered_sheet: String,
    pub sample_completed_sheet: String,
    /// Per-layer intermediate tensors materialized by the crowd (needed to construct the succinct proof).
    pub layers: Vec<LayerExecutionTrace>,
    pub final_norm: Vec<RmsNormResponse>,
    pub final_logits_z: Vec<i64>, // T x vocab_size unrescaled logits
    pub last_pos_logits: Vec<i64>,
    pub top1_per_pos: Vec<usize>,
}

pub struct LayerExecutionTrace {
    pub x_in: Vec<i64>,
    pub attn_norm: Vec<RmsNormResponse>,
    pub xb_att: Vec<i64>,
    pub q_z: Vec<i64>,
    pub q: Vec<i64>,
    pub q_rem: Vec<i64>,
    pub k_z: Vec<i64>,
    pub k: Vec<i64>,
    pub k_rem: Vec<i64>,
    pub v_z: Vec<i64>,
    pub v: Vec<i64>,
    pub v_rem: Vec<i64>,
    pub attn_heads: Vec<AttentionHeadResponse>,
    pub att_concat: Vec<i64>,
    pub o_z: Vec<i64>,
    pub xo: Vec<i64>,
    pub xo_rem: Vec<i64>,
    pub x_mid: Vec<i64>,
    pub ffn_norm: Vec<RmsNormResponse>,
    pub xb_ffn: Vec<i64>,
    pub w1_z: Vec<i64>,
    pub hb1: Vec<i64>,
    pub hb1_rem: Vec<i64>,
    pub w3_z: Vec<i64>,
    pub hb3: Vec<i64>,
    pub hb3_rem: Vec<i64>,
    pub swiglu_tiles: Vec<SwiGluResponse>,
    pub gated: Vec<i64>,
    pub w2_z: Vec<i64>,
    pub x2: Vec<i64>,
    pub x2_rem: Vec<i64>,
    pub x_out: Vec<i64>,
}

/// Dispatch a full matrix multiplication `Y = X * W^T` (`X`: `T x in_d`, `W`: `out_d x in_d`)
/// into isolated `8 x 16 x 8` (`BM x BK x BN`) `MatmulTile` worksheets, execute each in isolation,
/// verify every returned sheet with `verify_matmul_tile_intake`, and sum + comma-split at `1000`.
#[allow(clippy::too_many_arguments)]
fn crowd_run_matmul(
    layer: u16,
    stage: Stage,
    w: &[i64],    // out_d x in_d
    x: &[i64],    // t_len x in_d
    out_d: usize,
    in_d: usize,
    t_len: usize,
    rescale: bool,
    intake_seed: &[u8; 32],
    accounting: &mut WorkCheckAccounting,
    matmul_sheets: &mut usize,
    total_sheets: &mut usize,
    capture_sample: Option<&mut (String, String)>,
) -> Result<(Vec<i64>, Vec<i64>, Vec<i64>), &'static str> {
    let m_tiles = out_d.div_ceil(BM);
    let k_tiles = in_d.div_ceil(BK);
    let n_tiles = t_len.div_ceil(BN);

    let mut z_full = vec![0i64; t_len * out_d];
    let mut sample_slot = capture_sample;

    for tm in 0..m_tiles {
        for tn in 0..n_tiles {
            for tk in 0..k_tiles {
                let id = WorksheetId {
                    layer,
                    stage,
                    tile_m: tm as u16,
                    tile_k: tk as u16,
                    tile_n: tn as u16,
                };
                let mut a_tile = [[0i64; BK]; BM];
                for i in 0..BM {
                    let row = tm * BM + i;
                    if row < out_d {
                        for u in 0..BK {
                            let col = tk * BK + u;
                            if col < in_d {
                                a_tile[i][u] = w[row * in_d + col];
                            }
                        }
                    }
                }
                let mut b_tile = [[0i64; BN]; BK];
                for u in 0..BK {
                    let col = tk * BK + u;
                    if col < in_d {
                        for j in 0..BN {
                            let tok = tn * BN + j;
                            if tok < t_len {
                                b_tile[u][j] = x[tok * in_d + col];
                            }
                        }
                    }
                }

                let req = MatmulTileRequest::new(id, a_tile, b_tile);
                let resp = execute_matmul_tile(
                    &req,
                    "8x16x8 integer inner-product tile; row/col cross-footed",
                );

                if let Some(slot) = sample_slot.take() {
                    let blank = req.render_human_sheet();
                    let filled = resp.render_completed_sheet(&req);
                    // Round-trip through the plain-text human parser on the captured sample!
                    let reparsed = MatmulTileResponse::parse_completed_sheet(id, &filled)
                        .map_err(|_| "human worksheet text roundtrip parse failed")?;
                    if reparsed != resp {
                        return Err("human worksheet roundtrip mismatch");
                    }
                    *slot = (blank, filled);
                }

                let acc = verify_matmul_tile_intake(&req, &resp, intake_seed)?;
                accounting.accumulate(acc);
                *matmul_sheets += 1;
                *total_sheets += 1;

                for i in 0..BM {
                    let row = tm * BM + i;
                    if row < out_d {
                        for j in 0..BN {
                            let tok = tn * BN + j;
                            if tok < t_len {
                                z_full[tok * out_d + row] += resp.z[i][j];
                            }
                        }
                    }
                }
            }
        }
    }

    let mut q_full = vec![0i64; t_len * out_d];
    let mut r_full = vec![0i64; t_len * out_d];
    if rescale {
        for idx in 0..z_full.len() {
            let (q, r) = div_round_euclid(z_full[idx], SCALE);
            q_full[idx] = q;
            r_full[idx] = r;
        }
    } else {
        q_full.copy_from_slice(&z_full);
    }

    Ok((z_full, q_full, r_full))
}

/// Execute one complete forward pass of `QuantizedWeights` strictly by partitioning into
/// individual participant worksheets, executing each in isolation, verifying every returned
/// worksheet at intake without redoing its core work, and assembling the trace.
pub fn execute_forward_pass_by_worksheets(
    weights: &QuantizedWeights,
    prompt_tokens: &[usize],
    intake_seed: &[u8; 32],
) -> Result<CrowdExecutionTrace, &'static str> {
    let c = &weights.cfg;
    let t_len = prompt_tokens.len();
    assert!(t_len > 0 && t_len <= c.seq_len);

    let dim = c.dim;
    let kv_dim = c.kv_dim();
    let hs = c.head_size();
    let kv_mul = c.kv_mul();
    let hidden = c.hidden_dim;
    let postcard = ExpPostcard::new();

    let mut accounting = WorkCheckAccounting::default();
    let mut total_sheets = 0usize;
    let mut matmul_sheets = 0usize;
    let mut sample_pair = (String::new(), String::new());
    let mut need_sample = true;

    let mut x_cur = vec![0i64; t_len * dim];
    for (t, &tok) in prompt_tokens.iter().enumerate() {
        x_cur[t * dim..(t + 1) * dim].copy_from_slice(&weights.tok_emb[tok * dim..(tok + 1) * dim]);
    }

    let mut layers = Vec::with_capacity(c.n_layers);

    for l in 0..c.n_layers {
        let x_in = x_cur.clone();

        // 1. Attention RMSNorm (one worksheet per token position)
        let mut attn_norm = Vec::with_capacity(t_len);
        let mut xb_att = vec![0i64; t_len * dim];
        let gamma_att = weights.rms_att[l * dim..(l + 1) * dim].to_vec();
        for t in 0..t_len {
            let req = RmsNormRequest {
                id: WorksheetId {
                    layer: l as u16,
                    stage: Stage::AttnNorm,
                    tile_m: t as u16,
                    tile_k: 0,
                    tile_n: 0,
                },
                dim,
                eps_int: c.rms_eps_int(),
                numerator: c.rms_numerator(),
                x_row: x_in[t * dim..(t + 1) * dim].to_vec(),
                gamma: gamma_att.clone(),
            };
            let resp = execute_rmsnorm_sheet(&req, "RMSNorm row + integer Newton sqrt bracket");
            let acc = verify_rmsnorm_intake(&req, &resp, intake_seed)?;
            accounting.accumulate(acc);
            total_sheets += 1;
            xb_att[t * dim..(t + 1) * dim].copy_from_slice(&resp.y_row);
            attn_norm.push(resp);
        }

        // 2. Q, K, V projections via 8x16x8 MatmulTile worksheets
        let cap = if need_sample {
            need_sample = false;
            Some(&mut sample_pair)
        } else {
            None
        };
        let (q_z, q, q_rem) = crowd_run_matmul(
            l as u16,
            Stage::QProj,
            &weights.wq[l * dim * dim..(l + 1) * dim * dim],
            &xb_att,
            dim,
            dim,
            t_len,
            true,
            intake_seed,
            &mut accounting,
            &mut matmul_sheets,
            &mut total_sheets,
            cap,
        )?;
        let (k_z, k, k_rem) = crowd_run_matmul(
            l as u16,
            Stage::KProj,
            &weights.wk[l * kv_dim * dim..(l + 1) * kv_dim * dim],
            &xb_att,
            kv_dim,
            dim,
            t_len,
            true,
            intake_seed,
            &mut accounting,
            &mut matmul_sheets,
            &mut total_sheets,
            None,
        )?;
        let (v_z, v, v_rem) = crowd_run_matmul(
            l as u16,
            Stage::VProj,
            &weights.wv[l * kv_dim * dim..(l + 1) * kv_dim * dim],
            &xb_att,
            kv_dim,
            dim,
            t_len,
            true,
            intake_seed,
            &mut accounting,
            &mut matmul_sheets,
            &mut total_sheets,
            None,
        )?;

        // 3. RoPE + Causal Self-Attention per head
        let mut attn_heads = Vec::with_capacity(c.n_heads);
        let mut att_concat = vec![0i64; t_len * dim];
        let half = hs / 2;
        let fr_slice = weights.freq_real[0..t_len * half].to_vec();
        let fi_slice = weights.freq_imag[0..t_len * half].to_vec();

        for h in 0..c.n_heads {
            let kvh = h / kv_mul;
            let mut q_head = vec![0i64; t_len * hs];
            let mut k_head = vec![0i64; t_len * hs];
            let mut v_head = vec![0i64; t_len * hs];
            for t in 0..t_len {
                q_head[t * hs..(t + 1) * hs]
                    .copy_from_slice(&q[t * dim + h * hs..t * dim + (h + 1) * hs]);
                k_head[t * hs..(t + 1) * hs]
                    .copy_from_slice(&k[t * kv_dim + kvh * hs..t * kv_dim + (kvh + 1) * hs]);
                v_head[t * hs..(t + 1) * hs]
                    .copy_from_slice(&v[t * kv_dim + kvh * hs..t * kv_dim + (kvh + 1) * hs]);
            }
            let req = AttentionHeadRequest {
                id: WorksheetId {
                    layer: l as u16,
                    stage: Stage::AttentionHead,
                    tile_m: h as u16,
                    tile_k: 0,
                    tile_n: 0,
                },
                head_idx: h,
                head_size: hs,
                seq_len_t: t_len,
                kappa: c.attn_scale_kappa(),
                q_head,
                k_head,
                v_head,
                freq_real: fr_slice.clone(),
                freq_imag: fi_slice.clone(),
            };
            let resp = execute_attention_head(&req, &postcard, "RoPE + causal Softmax via postcard");
            let acc = verify_attention_head_intake(&req, &resp, &postcard, intake_seed)?;
            accounting.accumulate(acc);
            total_sheets += 1;

            for t in 0..t_len {
                att_concat[t * dim + h * hs..t * dim + (h + 1) * hs]
                    .copy_from_slice(&resp.att_out[t * hs..(t + 1) * hs]);
            }
            attn_heads.push(resp);
        }

        // 4. Output projection Wo + first residual
        let (o_z, xo, xo_rem) = crowd_run_matmul(
            l as u16,
            Stage::OProj,
            &weights.wo[l * dim * dim..(l + 1) * dim * dim],
            &att_concat,
            dim,
            dim,
            t_len,
            true,
            intake_seed,
            &mut accounting,
            &mut matmul_sheets,
            &mut total_sheets,
            None,
        )?;
        let mut x_mid = vec![0i64; t_len * dim];
        for i in 0..x_mid.len() {
            x_mid[i] = x_in[i] + xo[i];
        }

        // 5. FFN RMSNorm
        let mut ffn_norm = Vec::with_capacity(t_len);
        let mut xb_ffn = vec![0i64; t_len * dim];
        let gamma_ffn = weights.rms_ffn[l * dim..(l + 1) * dim].to_vec();
        for t in 0..t_len {
            let req = RmsNormRequest {
                id: WorksheetId {
                    layer: l as u16,
                    stage: Stage::FfnNorm,
                    tile_m: t as u16,
                    tile_k: 0,
                    tile_n: 0,
                },
                dim,
                eps_int: c.rms_eps_int(),
                numerator: c.rms_numerator(),
                x_row: x_mid[t * dim..(t + 1) * dim].to_vec(),
                gamma: gamma_ffn.clone(),
            };
            let resp = execute_rmsnorm_sheet(&req, "FFN RMSNorm row");
            let acc = verify_rmsnorm_intake(&req, &resp, intake_seed)?;
            accounting.accumulate(acc);
            total_sheets += 1;
            xb_ffn[t * dim..(t + 1) * dim].copy_from_slice(&resp.y_row);
            ffn_norm.push(resp);
        }

        // 6. W1 and W3 projections
        let (w1_z, hb1, hb1_rem) = crowd_run_matmul(
            l as u16,
            Stage::W1Proj,
            &weights.w1[l * hidden * dim..(l + 1) * hidden * dim],
            &xb_ffn,
            hidden,
            dim,
            t_len,
            true,
            intake_seed,
            &mut accounting,
            &mut matmul_sheets,
            &mut total_sheets,
            None,
        )?;
        let (w3_z, hb3, hb3_rem) = crowd_run_matmul(
            l as u16,
            Stage::W3Proj,
            &weights.w3[l * hidden * dim..(l + 1) * hidden * dim],
            &xb_ffn,
            hidden,
            dim,
            t_len,
            true,
            intake_seed,
            &mut accounting,
            &mut matmul_sheets,
            &mut total_sheets,
            None,
        )?;

        // 7. SwiGLU tiles (blocks of 64 hidden elements)
        let n_hidden_total = t_len * hidden;
        let n_sg_tiles = n_hidden_total.div_ceil(SWIGLU_BLOCK);
        let mut swiglu_tiles = Vec::with_capacity(n_sg_tiles);
        let mut gated = Vec::with_capacity(n_hidden_total);
        for blk in 0..n_sg_tiles {
            let start = blk * SWIGLU_BLOCK;
            let end = std::cmp::min(start + SWIGLU_BLOCK, n_hidden_total);
            let req = SwiGluRequest {
                id: WorksheetId {
                    layer: l as u16,
                    stage: Stage::SwiGlu,
                    tile_m: blk as u16,
                    tile_k: 0,
                    tile_n: 0,
                },
                h1: hb1[start..end].to_vec(),
                h3: hb3[start..end].to_vec(),
            };
            let resp = execute_swiglu_sheet(&req, &postcard, "SwiGLU via base-100 exp postcard");
            let acc = verify_swiglu_intake(&req, &resp, &postcard)?;
            accounting.accumulate(acc);
            total_sheets += 1;
            gated.extend_from_slice(&resp.gated_vals);
            swiglu_tiles.push(resp);
        }

        // 8. W2 down-projection + second residual
        let (w2_z, x2, x2_rem) = crowd_run_matmul(
            l as u16,
            Stage::W2Proj,
            &weights.w2[l * dim * hidden..(l + 1) * dim * hidden],
            &gated,
            dim,
            hidden,
            t_len,
            true,
            intake_seed,
            &mut accounting,
            &mut matmul_sheets,
            &mut total_sheets,
            None,
        )?;
        let mut x_out = vec![0i64; t_len * dim];
        for i in 0..x_out.len() {
            x_out[i] = x_mid[i] + x2[i];
        }
        x_cur = x_out.clone();

        layers.push(LayerExecutionTrace {
            x_in,
            attn_norm,
            xb_att,
            q_z,
            q,
            q_rem,
            k_z,
            k,
            k_rem,
            v_z,
            v,
            v_rem,
            attn_heads,
            att_concat,
            o_z,
            xo,
            xo_rem,
            x_mid,
            ffn_norm,
            xb_ffn,
            w1_z,
            hb1,
            hb1_rem,
            w3_z,
            hb3,
            hb3_rem,
            swiglu_tiles,
            gated,
            w2_z,
            x2,
            x2_rem,
            x_out,
        });
    }

    // Final RMSNorm + Output Classifier Matmul
    let mut final_norm = Vec::with_capacity(t_len);
    let mut xf = vec![0i64; t_len * dim];
    for t in 0..t_len {
        let req = RmsNormRequest {
            id: WorksheetId {
                layer: c.n_layers as u16,
                stage: Stage::FinalNorm,
                tile_m: t as u16,
                tile_k: 0,
                tile_n: 0,
            },
            dim,
            eps_int: c.rms_eps_int(),
            numerator: c.rms_numerator(),
            x_row: x_cur[t * dim..(t + 1) * dim].to_vec(),
            gamma: weights.rms_final.clone(),
        };
        let resp = execute_rmsnorm_sheet(&req, "Final RMSNorm row");
        let acc = verify_rmsnorm_intake(&req, &resp, intake_seed)?;
        accounting.accumulate(acc);
        total_sheets += 1;
        xf[t * dim..(t + 1) * dim].copy_from_slice(&resp.y_row);
        final_norm.push(resp);
    }

    let (final_logits_z, _, _) = crowd_run_matmul(
        c.n_layers as u16,
        Stage::LogitsProj,
        weights.cls_weights(),
        &xf,
        c.vocab_size,
        dim,
        t_len,
        false,
        intake_seed,
        &mut accounting,
        &mut matmul_sheets,
        &mut total_sheets,
        None,
    )?;

    let mut top1_per_pos = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let row = &final_logits_z[t * c.vocab_size..(t + 1) * c.vocab_size];
        let best = (0..c.vocab_size).max_by_key(|&i| row[i]).unwrap();
        top1_per_pos.push(best);
    }
    let last_pos_logits = final_logits_z[(t_len - 1) * c.vocab_size..t_len * c.vocab_size].to_vec();

    Ok(CrowdExecutionTrace {
        cfg: *c,
        prompt_tokens: prompt_tokens.to_vec(),
        total_worksheets: total_sheets,
        matmul_worksheets: matmul_sheets,
        accounting,
        sample_rendered_sheet: sample_pair.0,
        sample_completed_sheet: sample_pair.1,
        layers,
        final_norm,
        final_logits_z,
        last_pos_logits,
        top1_per_pos,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_sheet_roundtrip_and_checksum_forgery_rejection() {
        let id = WorksheetId {
            layer: 0,
            stage: Stage::QProj,
            tile_m: 1,
            tile_k: 2,
            tile_n: 0,
        };
        let mut a = [[0i64; BK]; BM];
        let mut b = [[0i64; BN]; BK];
        for i in 0..BM {
            for u in 0..BK {
                a[i][u] = ((i as i64) * 13 - (u as i64) * 7 + 5) * 3;
            }
        }
        for u in 0..BK {
            for j in 0..BN {
                b[u][j] = ((u as i64) * 19 + (j as i64) * 11 - 40) * 5;
            }
        }
        let req = MatmulTileRequest::new(id, a, b);
        let resp = execute_matmul_tile(&req, "hand-computed test sheet");

        // Human ASCII sheet roundtrip
        let txt = resp.render_completed_sheet(&req);
        let parsed = MatmulTileResponse::parse_completed_sheet(id, &txt).unwrap();
        assert_eq!(parsed, resp);

        let seed = [0x42u8; 32];
        let acc = verify_matmul_tile_intake(&req, &parsed, &seed).expect("honest sheet passes");
        assert_eq!(acc.worker_muls, 1024);
        assert_eq!(acc.checker_muls, 320);

        // Adversarial forgery that preserves BOTH every row sum AND every column sum!
        // Add +1 to (0,0) and (1,1), and -1 to (0,1) and (1,0): row sums & col sums unchanged!
        let mut forged = resp.clone();
        forged.z[0][0] += 1;
        forged.z[0][1] -= 1;
        forged.z[1][0] -= 1;
        forged.z[1][1] += 1;
        assert_eq!(
            forged.z[0].iter().sum::<i64>(),
            forged.worker_row_sums[0],
            "forgery deliberately preserves row sums"
        );
        assert_eq!(
            (0..BM).map(|i| forged.z[i][0]).sum::<i64>(),
            forged.worker_col_sums[0],
            "forgery deliberately preserves column sums"
        );
        assert!(
            verify_matmul_tile_intake(&req, &forged, &seed).is_err(),
            "post-submission Freivalds probe must catch checksum-preserving forgery"
        );
    }

    #[test]
    fn rmsnorm_and_swiglu_adversarial_rejections() {
        let req = RmsNormRequest {
            id: WorksheetId {
                layer: 0,
                stage: Stage::AttnNorm,
                tile_m: 0,
                tile_k: 0,
                tile_n: 0,
            },
            dim: 8,
            eps_int: 80,
            numerator: 8 * 1_000_000_000_000u128,
            x_row: vec![420, -310, 1050, -88, 0, 712, -640, 195],
            gamma: vec![1020, 980, 1105, 950, 1000, 890, 1040, 995],
        };
        let seed = [0x77u8; 32];
        let resp = execute_rmsnorm_sheet(&req, "Newton 4-step");
        let acc = verify_rmsnorm_intake(&req, &resp, &seed).expect("valid rmsnorm");
        assert_eq!(acc.checker_divs_or_sqrts, 0);

        // Perturb G by +1 and try to fake slack_lo
        let mut bad_g = resp.clone();
        bad_g.inv_rms_g += 1;
        assert!(verify_rmsnorm_intake(&req, &bad_g, &seed).is_err());

        let pc = ExpPostcard::new();
        let sg_req = SwiGluRequest {
            id: WorksheetId {
                layer: 0,
                stage: Stage::SwiGlu,
                tile_m: 0,
                tile_k: 0,
                tile_n: 0,
            },
            h1: vec![-12_345, -2473, -1, 0, 1, 1845, 11_000],
            h3: vec![500, -720, 300, 910, -400, 1250, -800],
        };
        let sg_resp = execute_swiglu_sheet(&sg_req, &pc, "postcard lookup");
        verify_swiglu_intake(&sg_req, &sg_resp, &pc).expect("valid swiglu");

        // Perturb quotient by +1 and remainder by -(10000+E) -> violates remainder range!
        let mut bad_sg = sg_resp.clone();
        bad_sg.silu_vals[1] += 1;
        bad_sg.silu_rems[1] -= EXP_SCALE + bad_sg.exp_vals[1];
        assert!(verify_swiglu_intake(&sg_req, &bad_sg, &pc).is_err());
    }
}
