//! Human-Executable Worksheets, Printable Text/Markdown Rendering & Parsing,
//! Stateless Worker Execution, and Sublinear Intake Verification.
//!
//! Every single operation in the Llama-2 forward pass is decomposed into self-contained
//! worksheets that a participant (person with pencil/abacus or small helper agent) executes
//! using only the numbers printed on that sheet, returning outputs + explicit algebraic
//! certificates checked at intake without redoing the computation.

use crate::intake::{weight_tile, SketchedModel, WeightSketch};
use crate::model::{
    div_round_euclid, div_round_i128, isqrt_u128, ExpPostcard, ModelConfig, QuantizedWeights,
    EXP_SCALE, SCALE, SCALE_SQ,
};
use crate::transcript_hash::Transcript;
use std::fmt::Write as _;

pub const BM: usize = 8;
pub const BK: usize = 16;
pub const BN: usize = 8;
pub const SWIGLU_BLOCK: usize = 64;

/// Hard upper bound on any scalar/cell witness on a human worksheet (`10^12`, >29,000x the
/// largest weight projection on the original single-prompt trace). Rejecting inputs outside this
/// bound at intake prevents hostile `i64::MIN` / `i64::MAX` overflow attacks.
pub const MAX_ABS_SHEET_INT: i64 = 1_000_000_000_000;

#[inline]
fn within_sheet_bound(v: i64) -> bool {
    (-MAX_ABS_SHEET_INT..=MAX_ABS_SHEET_INT).contains(&v)
}

#[inline]
fn absorb_i64(tr: &mut Transcript, label: &[u8], v: i64) {
    tr.absorb_bytes(label, &v.to_le_bytes());
}

#[inline]
fn absorb_i64_slice(tr: &mut Transcript, label: &[u8], xs: &[i64]) {
    let mut bytes = Vec::with_capacity(xs.len() * 8);
    for &x in xs {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    tr.absorb_bytes(label, &bytes);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    LastPosition,
    AllPositions,
}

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

pub type MatmulTileRequest = MatmulRequest<BN>;
pub type MatmulTileResponse = MatmulResponse<BN>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatmulRequest<const C: usize> {
    pub id: WorksheetId,
    /// `BM x BK` (`8 x 16`) slice of weight matrix `W` (rows `m0..m0+8`, cols `k0..k0+16`).
    pub a: [[i64; BK]; BM],
    /// One transposed activation tile: 16 reduction entries by C token columns.
    pub b: [[i64; C]; BK],
    /// Pre-printed column sums `s_A[u] = \sum_{i=0}^{BM-1} a[i][u]` for self-checking.
    pub col_sums_a: [i64; BK],
    /// Pre-printed row sums `s_B[u] = \sum_{j=0}^{C-1} b[u][j]` for self-checking.
    pub row_sums_b: [i64; BK],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatmulResponse<const C: usize> {
    pub id: WorksheetId,
    /// Exact unrounded product of the issued 8-by-16 and 16-by-C tiles.
    pub z: [[i64; C]; BM],
    pub worker_row_sums: [i64; BM],
    pub worker_col_sums: [i64; C],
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

impl<const C: usize> MatmulRequest<C> {
    pub fn new(id: WorksheetId, a: [[i64; BK]; BM], b: [[i64; C]; BK]) -> Self {
        let mut col_sums_a = [0i64; BK];
        for u in 0..BK {
            col_sums_a[u] = (0..BM).map(|i| a[i][u]).sum();
        }
        let mut row_sums_b = [0i64; BK];
        for u in 0..BK {
            row_sums_b[u] = (0..C).map(|j| b[u][j]).sum();
        }
        Self {
            id,
            a,
            b,
            col_sums_a,
            row_sums_b,
        }
    }

    pub fn render_human_sheet(&self) -> String {
        self.paper(None)
    }

    fn paper(&self, response: Option<&MatmulResponse<C>>) -> String {
        let mut out = String::with_capacity(4096);
        let _ = writeln!(&mut out, "# FEMTOSECOND WORKSHEET {}", self.id.code());
        let _ = writeln!(
            &mut out,
            "Task: Multiply the 8x16 weight block A by the 16x{C} token-activation block B over exact integers."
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

        let _ = writeln!(
            &mut out,
            "## Matrix A (8 rows x 16 cols) + pre-printed column sums s_A\n\n```text"
        );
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

        let _ = writeln!(
            &mut out,
            "```\n\n## Matrix B (16 rows x {C} cols) + pre-printed row sums s_B\n\n```text"
        );
        for u in 0..BK {
            let _ = write!(&mut out, "B[{:02}]:", u);
            for j in 0..C {
                let _ = write!(&mut out, " {:7}", self.b[u][j]);
            }
            let _ = writeln!(&mut out, " | s_B[{:02}] = {:8}", u, self.row_sums_b[u]);
        }

        let _ = writeln!(
            &mut out,
            "```\n\n## Completed Product Z (fill all 8 rows of {C} integers)\n\n```text"
        );
        for i in 0..BM {
            write!(out, "Z[{i:02}]:").unwrap();
            for j in 0..C {
                if let Some(r) = response {
                    write!(out, " {:9}", r.z[i][j]).unwrap();
                } else {
                    out.push_str(" _________");
                }
            }
            write!(out, " | RowSum[{i:02}] = ").unwrap();
            if let Some(r) = response {
                writeln!(out, "{}", r.worker_row_sums[i]).unwrap();
            } else {
                out.push_str("_________\n");
            }
        }
        out.push_str("ColSum:");
        for j in 0..C {
            if let Some(r) = response {
                write!(out, " {:9}", r.worker_col_sums[j]).unwrap();
            } else {
                out.push_str(" _________");
            }
        }
        out.push('\n');
        end_paper(out, response.map(|r| r.annotation.as_str()))
    }
}

impl<const C: usize> MatmulResponse<C> {
    pub fn render_completed_sheet(&self, req: &MatmulRequest<C>) -> String {
        req.paper(Some(self))
    }

    /// Parse a completed human worksheet back from its plain-text representation.
    pub fn parse_completed_sheet(id: WorksheetId, text: &str) -> Result<Self, String> {
        let mut z = [[0i64; C]; BM];
        if text.lines().next().map(str::trim)
            != Some(format!("# FEMTOSECOND WORKSHEET {}", id.code()).as_str())
        {
            return Err("wrong worksheet header".into());
        }
        let mut seen_rows = [false; BM];
        let mut worker_row_sums = [0i64; BM];
        let mut worker_col_sums = [0i64; C];
        let mut seen_col_sum = false;
        let normalized = text.replace("\r\n", "\n");
        let (sheet, note) = normalized
            .split_once("\nAnnotation:")
            .ok_or("missing annotation")?;
        let note = note.strip_prefix(' ').unwrap_or(note);
        let annotation = note.strip_suffix('\n').unwrap_or(note).to_string();

        for line in sheet.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("Z[") {
                let (idx_str, after_br) = rest
                    .split_once("]:")
                    .ok_or_else(|| format!("malformed Z row line: {}", trimmed))?;
                let row_idx: usize = idx_str
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid row index: {}", idx_str))?;
                if row_idx >= BM || seen_rows[row_idx] {
                    return Err("duplicate or out-of-range Z row".into());
                }
                let (vals_part, rsum_part) = after_br
                    .split_once('|')
                    .ok_or_else(|| format!("missing '| RowSum' on Z[{}]", row_idx))?;
                let nums: Vec<i64> = vals_part
                    .split_whitespace()
                    .map(|s| s.replace(',', "").parse::<i64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("bad integer in Z[{}]: {}", row_idx, e))?;
                if nums.len() != C {
                    return Err(format!(
                        "expected {} cols in Z[{}], got {}",
                        C,
                        row_idx,
                        nums.len()
                    ));
                }
                for j in 0..C {
                    z[row_idx][j] = nums[j];
                }
                let (rsum_label, rsum_val_str) = rsum_part
                    .split_once('=')
                    .ok_or_else(|| "missing '=' in RowSum".to_string())?;
                if rsum_label.trim() != format!("RowSum[{row_idx:02}]") {
                    return Err("wrong RowSum index".into());
                }
                worker_row_sums[row_idx] = rsum_val_str
                    .trim()
                    .replace(',', "")
                    .parse::<i64>()
                    .map_err(|e| format!("bad RowSum: {}", e))?;
                seen_rows[row_idx] = true;
            } else if let Some(rest) = trimmed.strip_prefix("ColSum:") {
                if seen_col_sum {
                    return Err("duplicate ColSum".into());
                }
                let nums: Vec<i64> = rest
                    .split_whitespace()
                    .map(|s| s.replace(',', "").parse::<i64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("bad integer in ColSum: {}", e))?;
                if nums.len() != C {
                    return Err("wrong ColSum length".into());
                }
                for j in 0..C {
                    worker_col_sums[j] = nums[j];
                }
                seen_col_sum = true;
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
pub fn execute_matmul_tile<const C: usize>(
    req: &MatmulRequest<C>,
    annotation: &str,
) -> MatmulResponse<C> {
    let mut z = [[0i64; C]; BM];
    let mut worker_row_sums = [0i64; BM];
    let mut worker_col_sums = [0i64; C];
    for i in 0..BM {
        let mut r_acc = 0i128;
        for j in 0..C {
            let mut acc = 0i128;
            for u in 0..BK {
                acc += (req.a[i][u] as i128) * (req.b[u][j] as i128);
            }
            z[i][j] = acc as i64;
            r_acc += acc;
        }
        worker_row_sums[i] = r_acc as i64;
    }
    for j in 0..C {
        let c_acc: i128 = (0..BM).map(|i| z[i][j] as i128).sum();
        worker_col_sums[j] = c_acc as i64;
    }
    MatmulResponse {
        id: req.id,
        z,
        worker_row_sums,
        worker_col_sums,
        annotation: annotation.to_string(),
    }
}

pub(crate) fn check_matmul_marginals<const C: usize>(
    req: &MatmulRequest<C>,
    resp: &MatmulResponse<C>,
) -> Result<(), &'static str> {
    if req
        .a
        .iter()
        .flatten()
        .chain(req.b.iter().flatten())
        .any(|&v| !within_sheet_bound(v))
    {
        return Err("MatmulTile input out of admissible bound");
    }
    check_product_return(req.id, resp)
}

fn check_product_return<const C: usize>(
    id: WorksheetId,
    resp: &MatmulResponse<C>,
) -> Result<(), &'static str> {
    if C == 0 || id != resp.id || resp.annotation.trim().is_empty() {
        return Err("empty tile, worksheet ID mismatch or missing participant annotation");
    }
    if resp
        .z
        .iter()
        .flatten()
        .chain(&resp.worker_row_sums)
        .chain(&resp.worker_col_sums)
        .any(|&v| !within_sheet_bound(v))
    {
        return Err("MatmulTile return out of admissible bound");
    }
    // 1. Check cross-footing row/column sums in `i128` (zero overflow possible).
    for i in 0..BM {
        let rsum: i128 = resp.z[i].iter().map(|&v| v as i128).sum();
        if rsum != resp.worker_row_sums[i] as i128 {
            return Err("worker row sum inconsistent with Z");
        }
    }
    for j in 0..C {
        let csum: i128 = (0..BM).map(|i| resp.z[i][j] as i128).sum();
        if csum != resp.worker_col_sums[j] as i128 {
            return Err("worker col sum inconsistent with Z");
        }
    }

    Ok(())
}

/// The assignment selects the precommitted block. Online intake uses its
/// sketch, the issued activation column(s), and the submitted sheet.
pub fn verify_sketched_matmul<const C: usize>(
    sketch: &WeightSketch<BM, BK>,
    id: WorksheetId,
    b: &[[i64; C]; BK],
    resp: &MatmulResponse<C>,
) -> Result<WorkCheckAccounting, &'static str> {
    check_product_return(id, resp)?;
    if b.iter().flatten().any(|&v| !within_sheet_bound(v)) {
        return Err("activation out of bounds");
    }
    sketch.verify(b, &resp.z)?;
    let crossfoot = BM * (C - 1) + C * (BM - 1);
    Ok(WorkCheckAccounting {
        worker_muls: (BM * BK * C) as u64,
        worker_adds: (BM * (BK - 1) * C + crossfoot) as u64,
        checker_muls: ((BK + BM) * C) as u64,
        checker_adds: ((BK + BM - 2) * C + crossfoot) as u64,
        ..Default::default()
    })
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
    check_matmul_marginals(req, resp)?;

    // 2. Absorb EVERY response field before squeezing post-submission Freivalds vector `v`.
    let mut tr = Transcript::new(b"femtosecond.intake.matmul");
    tr.absorb_bytes(b"secret", intake_secret_seed);
    tr.absorb_bytes(b"sheet_id", req.id.code().as_bytes());
    for i in 0..BM {
        absorb_i64_slice(&mut tr, b"z_row", &resp.z[i]);
    }
    absorb_i64_slice(&mut tr, b"worker_row_sums", &resp.worker_row_sums);
    absorb_i64_slice(&mut tr, b"worker_col_sums", &resp.worker_col_sums);
    tr.absorb_bytes(b"annotation", resp.annotation.as_bytes());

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
        || req.dim == 0
        || req.eps_int == 0
        || req.x_row.len() != req.dim
        || req.gamma.len() != req.dim
        || resp.inv_rms_g < 0
        || !within_sheet_bound(resp.inv_rms_g)
        || resp.y_row.len() != req.dim
        || resp.rem_row.len() != req.dim
        || resp.annotation.trim().is_empty()
    {
        return Err("malformed RmsNormResponse");
    }
    for i in 0..req.dim {
        if !within_sheet_bound(req.x_row[i])
            || !within_sheet_bound(req.gamma[i])
            || !within_sheet_bound(resp.y_row[i])
        {
            return Err("RmsNorm entry out of admissible bound");
        }
    }

    // Verify M = sum X_i^2 + eps_int using checked u128 arithmetic
    let mut m_expected = req.eps_int;
    for &x in &req.x_row {
        let xi = x as i128;
        let sq = (xi * xi) as u128;
        m_expected = m_expected
            .checked_add(sq)
            .ok_or("RmsNorm sum-of-squares u128 overflow")?;
    }
    if m_expected != resp.sum_sq_plus_eps {
        return Err("RmsNorm sum-of-squares mismatch");
    }

    // Verify inverse-RMS bracket without sqrt or division using strictly checked u128 arithmetic!
    let g = resp.inv_rms_g as u128;
    let m = resp.sum_sq_plus_eps;
    let lo_lhs = g
        .checked_mul(g)
        .and_then(|gg| gg.checked_mul(m))
        .and_then(|ggm| ggm.checked_add(resp.slack_lo))
        .ok_or("RmsNorm lower bracket overflow")?;
    if lo_lhs != req.numerator {
        return Err("RmsNorm lower bracket failed");
    }
    let gp1 = g + 1;
    let hi_sub = resp
        .slack_hi
        .checked_add(1)
        .ok_or("RmsNorm slack_hi overflow")?;
    let hi_lhs = gp1
        .checked_mul(gp1)
        .and_then(|gg| gg.checked_mul(m))
        .and_then(|ggm| ggm.checked_sub(hi_sub))
        .ok_or("RmsNorm upper bracket overflow or underflow")?;
    if hi_lhs != req.numerator {
        return Err("RmsNorm upper bracket failed");
    }

    // Check remainder range and absorb ALL response fields before squeezing probe `v`
    for &r in &resp.rem_row {
        if !(0..SCALE_SQ).contains(&r) {
            return Err("RmsNorm remainder out of [0, 10^6)");
        }
    }
    let mut tr = Transcript::new(b"femtosecond.intake.rmsnorm");
    tr.absorb_bytes(b"secret", intake_secret_seed);
    tr.absorb_bytes(b"sheet_id", req.id.code().as_bytes());
    tr.absorb_bytes(b"sum_sq", &resp.sum_sq_plus_eps.to_le_bytes());
    absorb_i64(&mut tr, b"inv_rms_g", resp.inv_rms_g);
    tr.absorb_bytes(b"slack_lo", &resp.slack_lo.to_le_bytes());
    tr.absorb_bytes(b"slack_hi", &resp.slack_hi.to_le_bytes());
    absorb_i64_slice(&mut tr, b"y_row", &resp.y_row);
    absorb_i64_slice(&mut tr, b"rem_row", &resp.rem_row);
    tr.absorb_bytes(b"annotation", resp.annotation.as_bytes());

    let mut lhs_probe = 0i128;
    let mut v_sum = 0i128;
    let mut y_probe = 0i128;
    let mut r_probe = 0i128;
    for i in 0..req.dim {
        let vi = (tr.squeeze_pow2_index(b"v", 1024) as i128) + 1;
        v_sum += vi;
        let term = vi
            .checked_mul(req.x_row[i] as i128)
            .and_then(|t| t.checked_mul(req.gamma[i] as i128))
            .ok_or("RmsNorm probe product overflow")?;
        lhs_probe = lhs_probe
            .checked_add(term)
            .ok_or("RmsNorm probe sum overflow")?;
        y_probe = y_probe
            .checked_add(vi * (resp.y_row[i] as i128))
            .ok_or("RmsNorm y_probe overflow")?;
        r_probe = r_probe
            .checked_add(vi * (resp.rem_row[i] as i128))
            .ok_or("RmsNorm r_probe overflow")?;
    }
    let total_lhs = lhs_probe
        .checked_mul(resp.inv_rms_g as i128)
        .and_then(|p| p.checked_add((SCALE_SQ as i128 / 2) * v_sum))
        .ok_or("RmsNorm total_lhs overflow")?;
    let total_rhs = (SCALE_SQ as i128)
        .checked_mul(y_probe)
        .and_then(|p| p.checked_add(r_probe))
        .ok_or("RmsNorm total_rhs overflow")?;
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
    execute_attention_with_history(req, postcard, annotation, &[], &[])
}

fn execute_attention_with_history(
    req: &AttentionHeadRequest,
    postcard: &ExpPostcard,
    annotation: &str,
    past_keys: &[i64],
    past_values: &[i64],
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

    let past = past_keys.len() / hs;
    let keys = past_keys.chunks_exact(hs).chain(k_rot.chunks_exact(hs));
    let values = past_values.chunks_exact(hs).chain(req.v_head.chunks_exact(hs));
    let mut rows = Vec::with_capacity(t_len);
    let mut att_out = vec![0i64; t_len * hs];
    let mut att_out_rems = vec![0i64; t_len * hs];

    for t in 0..t_len {
        let len = past + t + 1;
        let mut scores = Vec::with_capacity(len);
        let mut score_rems = Vec::with_capacity(len);
        let mut argmax_idx = 0usize;
        let mut max_val = i64::MIN;

        for (j, key) in keys.clone().take(len).enumerate() {
            let mut dot = 0i128;
            for r in 0..hs {
                dot += (q_rot[t * hs + r] as i128) * (key[r] as i128);
            }
            let (sc, srem) = div_round_i128(dot * (req.kappa as i128), SCALE_SQ as i128);
            if sc > max_val {
                max_val = sc;
                argmax_idx = j;
            }
            scores.push(sc);
            score_rems.push(srem);
        }

        let mut clipped = Vec::with_capacity(len);
        let mut exp_u = Vec::with_capacity(len);
        let mut exp_v = Vec::with_capacity(len);
        let mut exp_vals = Vec::with_capacity(len);
        let mut exp_rems = Vec::with_capacity(len);
        let mut exp_sum = 0i64;

        for j in 0..len {
            let (cl, u, v, ev, erem) = postcard.eval_neg_milli(max_val - scores[j]);
            clipped.push(cl);
            exp_u.push(u);
            exp_v.push(v);
            exp_vals.push(ev);
            exp_rems.push(erem);
            exp_sum += ev;
        }

        let mut probs = Vec::with_capacity(len);
        let mut prob_rems = Vec::with_capacity(len);
        for j in 0..len {
            let (p, prem) = div_round_euclid(exp_vals[j] * SCALE, exp_sum);
            probs.push(p);
            prob_rems.push(prem);
        }

        for r in 0..hs {
            let mut acc = 0i64;
            for (&prob, value) in probs.iter().zip(values.clone()) {
                acc += prob * value[r];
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
    verify_attention_with_history(req, resp, postcard, intake_secret_seed, &[], &[])
}

fn verify_attention_with_history(
    req: &AttentionHeadRequest,
    resp: &AttentionHeadResponse,
    postcard: &ExpPostcard,
    intake_secret_seed: &[u8; 32],
    past_keys: &[i64],
    past_values: &[i64],
) -> Result<WorkCheckAccounting, &'static str> {
    let t_len = req.seq_len_t;
    let hs = req.head_size;
    if t_len == 0 || hs == 0 || hs % 2 != 0 || !within_sheet_bound(req.kappa) {
        return Err("invalid AttentionHeadRequest dimensions");
    }
    let half = hs / 2;
    if req.id != resp.id
        || req.q_head.len() != t_len * hs
        || req.k_head.len() != t_len * hs
        || req.v_head.len() != t_len * hs
        || req.freq_real.len() != t_len * half
        || req.freq_imag.len() != t_len * half
        || resp.q_rot.len() != t_len * hs
        || resp.q_rot_rems.len() != t_len * hs
        || resp.k_rot.len() != t_len * hs
        || resp.k_rot_rems.len() != t_len * hs
        || resp.att_out.len() != t_len * hs
        || resp.att_out_rems.len() != t_len * hs
        || resp.rows.len() != t_len
        || resp.annotation.trim().is_empty()
    {
        return Err("malformed AttentionHeadResponse");
    }
    for x in req
        .q_head
        .iter()
        .chain(req.k_head.iter())
        .chain(req.v_head.iter())
        .chain(req.freq_real.iter())
        .chain(req.freq_imag.iter())
        .chain(resp.q_rot.iter())
        .chain(resp.k_rot.iter())
        .chain(resp.att_out.iter())
    {
        if !within_sheet_bound(*x) {
            return Err("AttentionHead value out of admissible bound");
        }
    }

    // Verify RoPE rotations in `i128` so `i64::MIN` / `i64::MAX` can never wrap in release mode!
    let scale128 = SCALE as i128;
    for t in 0..t_len {
        for m in 0..half {
            let cr = req.freq_real[t * half + m] as i128;
            let ci = req.freq_imag[t * half + m] as i128;
            let i0 = t * hs + 2 * m;
            let i1 = i0 + 1;
            if !(0..SCALE).contains(&resp.q_rot_rems[i0])
                || !(0..SCALE).contains(&resp.q_rot_rems[i1])
                || !(0..SCALE).contains(&resp.k_rot_rems[i0])
                || !(0..SCALE).contains(&resp.k_rot_rems[i1])
            {
                return Err("RoPE remainder out of [0, 1000)");
            }
            let q0 = req.q_head[i0] as i128;
            let q1 = req.q_head[i1] as i128;
            if q0 * cr - q1 * ci + scale128 / 2
                != scale128 * (resp.q_rot[i0] as i128) + (resp.q_rot_rems[i0] as i128)
            {
                return Err("RoPE q0 failed");
            }
            if q0 * ci + q1 * cr + scale128 / 2
                != scale128 * (resp.q_rot[i1] as i128) + (resp.q_rot_rems[i1] as i128)
            {
                return Err("RoPE q1 failed");
            }
            let k0 = req.k_head[i0] as i128;
            let k1 = req.k_head[i1] as i128;
            if k0 * cr - k1 * ci + scale128 / 2
                != scale128 * (resp.k_rot[i0] as i128) + (resp.k_rot_rems[i0] as i128)
            {
                return Err("RoPE k0 failed");
            }
            if k0 * ci + k1 * cr + scale128 / 2
                != scale128 * (resp.k_rot[i1] as i128) + (resp.k_rot_rems[i1] as i128)
            {
                return Err("RoPE k1 failed");
            }
        }
    }

    // Validate ALL Softmax certificate slice lengths, bounds, and equations in `i128`,
    // AND absorb EVERY response field (including `score_rems` and `att_out_rems`) into
    // the Fiat-Shamir transcript BEFORE squeezing `v_key` and `v_d`!
    let mut tr = Transcript::new(b"femtosecond.intake.attn");
    tr.absorb_bytes(b"secret", intake_secret_seed);
    tr.absorb_bytes(b"sheet_id", req.id.code().as_bytes());
    absorb_i64_slice(&mut tr, b"q_rot", &resp.q_rot);
    absorb_i64_slice(&mut tr, b"q_rot_rems", &resp.q_rot_rems);
    absorb_i64_slice(&mut tr, b"k_rot", &resp.k_rot);
    absorb_i64_slice(&mut tr, b"k_rot_rems", &resp.k_rot_rems);
    absorb_i64_slice(&mut tr, b"att_out", &resp.att_out);
    absorb_i64_slice(&mut tr, b"att_out_rems", &resp.att_out_rems);
    tr.absorb_bytes(b"annotation", resp.annotation.as_bytes());

    let past = past_keys.len() / hs;
    let n_tri = t_len * (t_len + 1) / 2 + t_len * past;
    let exp_scale128 = EXP_SCALE as i128;
    for (t, row) in resp.rows.iter().enumerate() {
        let len = past + t + 1;
        if row.scores.len() != len
            || row.score_rems.len() != len
            || row.argmax_idx >= len
            || row.clipped.len() != len
            || row.exp_u.len() != len
            || row.exp_v.len() != len
            || row.exp_vals.len() != len
            || row.exp_rems.len() != len
            || row.probs.len() != len
            || row.prob_rems.len() != len
            || !within_sheet_bound(row.exp_sum)
        {
            return Err("malformed AttentionRowCert");
        }
        for j in 0..len {
            if !within_sheet_bound(row.scores[j])
                || !within_sheet_bound(row.exp_vals[j])
                || !within_sheet_bound(row.probs[j])
            {
                return Err("AttentionRowCert value out of admissible bound");
            }
        }

        // Absorb every vector of `row` before any challenge is squeezed.
        absorb_i64_slice(&mut tr, b"row.scores", &row.scores);
        absorb_i64_slice(&mut tr, b"row.score_rems", &row.score_rems);
        tr.absorb_u64(b"row.argmax_idx", row.argmax_idx as u64);
        let clip_bytes: Vec<u8> = row.clipped.iter().map(|&b| u8::from(b)).collect();
        tr.absorb_bytes(b"row.clipped", &clip_bytes);
        let u_bytes: Vec<u8> = row.exp_u.iter().flat_map(|&u| (u as u64).to_le_bytes()).collect();
        let v_bytes: Vec<u8> = row.exp_v.iter().flat_map(|&v| (v as u64).to_le_bytes()).collect();
        tr.absorb_bytes(b"row.exp_u", &u_bytes);
        tr.absorb_bytes(b"row.exp_v", &v_bytes);
        absorb_i64_slice(&mut tr, b"row.exp_vals", &row.exp_vals);
        absorb_i64_slice(&mut tr, b"row.exp_rems", &row.exp_rems);
        absorb_i64(&mut tr, b"row.exp_sum", row.exp_sum);
        absorb_i64_slice(&mut tr, b"row.probs", &row.probs);
        absorb_i64_slice(&mut tr, b"row.prob_rems", &row.prob_rems);

        let max_sc = row.scores[row.argmax_idx] as i128;
        let mut esum_check = 0i128;
        for j in 0..len {
            if !(0..SCALE_SQ).contains(&row.score_rems[j]) {
                return Err("score remainder out of range");
            }
            let delta = max_sc - (row.scores[j] as i128);
            if delta < 0 {
                return Err("argmax_idx witness is not row maximum");
            }
            if row.clipped[j] {
                if delta < 10_000
                    || row.exp_u[j] != 0
                    || row.exp_v[j] != 0
                    || row.exp_vals[j] != 0
                    || row.exp_rems[j] != 0
                {
                    return Err("invalid clipped exp entry");
                }
            } else {
                let u = row.exp_u[j];
                let v = row.exp_v[j];
                if u >= 100 || v >= 100 || (100 * u + v) as i128 != delta {
                    return Err("invalid base-100 split of delta");
                }
                if !(0..EXP_SCALE).contains(&row.exp_rems[j]) {
                    return Err("exp remainder out of range");
                }
                if (postcard.t_hi[u] as i128) * (postcard.t_lo[v] as i128) + exp_scale128 / 2
                    != exp_scale128 * (row.exp_vals[j] as i128) + (row.exp_rems[j] as i128)
                {
                    return Err("postcard exp multiplication failed");
                }
            }
            esum_check += row.exp_vals[j] as i128;
        }
        if esum_check <= 0 || esum_check != row.exp_sum as i128 {
            return Err("Softmax exp_sum mismatch");
        }
        let esum128 = row.exp_sum as i128;
        for j in 0..len {
            let rem = row.prob_rems[j];
            if !(0..row.exp_sum).contains(&rem) {
                return Err("Softmax division remainder out of [0, exp_sum)");
            }
            if (row.exp_vals[j] as i128) * scale128 + (esum128 / 2)
                != (row.probs[j] as i128) * esum128 + (rem as i128)
            {
                return Err("Softmax Euclidean division check failed");
            }
        }
    }

    // Freivalds check on causal `Q_rot * K_rot^T` (masked lower triangle) and `P * V`!
    // Sample `v_key[0..T]` for QK^T and `v_head_dim[0..hs]` for PV.
    let mut v_key = vec![0i128; past + t_len];
    for j in 0..v_key.len() {
        v_key[j] = (tr.squeeze_pow2_index(b"vk", 1024) as i128) + 1;
    }
    // Check for each t: kappa * <q_rot[t], \sum_{j<=t} v_key[j] k_rot[j]> + 5e5 * \sum_{j<=t} v_key[j]
    // == 10^6 * \sum_{j<=t} v_key[j] scores[t,j] + \sum_{j<=t} v_key[j] score_rems[t,j]
    // Notice `\sum_{j<=t} v_key[j] k_rot[j]` is maintained as a running prefix vector in O(T * hs) total ops!
    let mut running_k = vec![0i128; hs];
    let mut running_vsum = 0i128;
    for (key, &vk) in past_keys.chunks_exact(hs).zip(&v_key) {
        running_vsum += vk;
        for r in 0..hs {
            running_k[r] += vk * key[r] as i128;
        }
    }
    for t in 0..t_len {
        let vk = v_key[past + t];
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
        for j in 0..past + t + 1 {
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
    let mut u_v = vec![0i128; past + t_len];
    for (j, value) in past_values
        .chunks_exact(hs)
        .chain(req.v_head.chunks_exact(hs))
        .enumerate()
    {
        let mut acc = 0i128;
        for r in 0..hs {
            acc += (value[r] as i128) * v_d[r];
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
        for j in 0..past + t + 1 {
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
    let checker_muls = (4 * t_len * hs + 5 * t_len * hs + 5 * n_tri + 2 * past * hs) as u64;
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
        let x = req.h1[i] as i128;
        let abs_i64 = x.abs().min(EXP_SCALE as i128) as i64;
        let (cl, u, v, ev, erem) = postcard.eval_neg_milli(abs_i64);
        let denom = (EXP_SCALE + ev) as i128;
        let num = if x >= 0 {
            (EXP_SCALE as i128) * x
        } else {
            (ev as i128) * x
        };
        let (silu, srem) = div_round_i128(num, denom);
        let (g, grem) = div_round_i128((silu as i128) * (req.h3[i] as i128), SCALE as i128);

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
        || n == 0
        || req.h3.len() != n
        || resp.clipped.len() != n
        || resp.exp_u.len() != n
        || resp.exp_v.len() != n
        || resp.exp_vals.len() != n
        || resp.exp_rems.len() != n
        || resp.silu_vals.len() != n
        || resp.silu_rems.len() != n
        || resp.gated_vals.len() != n
        || resp.gated_rems.len() != n
        || resp.annotation.trim().is_empty()
    {
        return Err("malformed SwiGluResponse");
    }

    let exp_scale128 = EXP_SCALE as i128;
    let scale128 = SCALE as i128;
    for i in 0..n {
        if !within_sheet_bound(req.h1[i])
            || !within_sheet_bound(req.h3[i])
            || !within_sheet_bound(resp.exp_vals[i])
            || !within_sheet_bound(resp.silu_vals[i])
            || !within_sheet_bound(resp.gated_vals[i])
        {
            return Err("SwiGLU value out of admissible bound");
        }
        let x = req.h1[i] as i128;
        let abs_x = x.abs();
        if resp.clipped[i] {
            if abs_x < 10_000
                || resp.exp_u[i] != 0
                || resp.exp_v[i] != 0
                || resp.exp_vals[i] != 0
                || resp.exp_rems[i] != 0
            {
                return Err("invalid clipped SwiGLU exp");
            }
        } else {
            let u = resp.exp_u[i];
            let v = resp.exp_v[i];
            if u >= 100 || v >= 100 || (100 * u + v) as i128 != abs_x {
                return Err("invalid base-100 split in SwiGLU");
            }
            if !(0..EXP_SCALE).contains(&resp.exp_rems[i]) {
                return Err("SwiGLU exp remainder out of range");
            }
            if (postcard.t_hi[u] as i128) * (postcard.t_lo[v] as i128) + exp_scale128 / 2
                != exp_scale128 * (resp.exp_vals[i] as i128) + (resp.exp_rems[i] as i128)
            {
                return Err("SwiGLU postcard product mismatch");
            }
        }
        let ev = resp.exp_vals[i] as i128;
        if !(0..=exp_scale128).contains(&ev) {
            return Err("SwiGLU exp_val out of [0, 10000]");
        }
        let denom = exp_scale128 + ev;
        let num = if x >= 0 { exp_scale128 * x } else { ev * x };
        let srem = resp.silu_rems[i] as i128;
        if !(0..denom).contains(&srem) {
            return Err("SiLU remainder out of [0, 10000 + E)");
        }
        if num + (denom / 2) != (resp.silu_vals[i] as i128) * denom + srem {
            return Err("SiLU Euclidean division check failed");
        }
        let grem = resp.gated_rems[i] as i128;
        if !(0..scale128).contains(&grem) {
            return Err("SwiGLU gate remainder out of [0, 1000)");
        }
        if (resp.silu_vals[i] as i128) * (req.h3[i] as i128) + (scale128 / 2)
            != (resp.gated_vals[i] as i128) * scale128 + grem
        {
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
    pub output_mode: OutputMode,
    pub prompt_tokens: Vec<usize>,
    pub total_worksheets: usize,
    pub matmul_worksheets: usize,
    pub accounting: WorkCheckAccounting,
    pub sample_rendered_sheet: String,
    pub sample_completed_sheet: String,
    /// Per-layer intermediate tensors materialized by the crowd (needed to construct the succinct proof).
    pub layers: Vec<LayerExecutionTrace>,
    pub final_norm: Vec<RmsNormResponse>,
    pub final_logits_z: Vec<i64>, // `vocab_size` (LastPosition) or `T * vocab_size` (AllPositions)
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

/// Verified rotated keys and unrotated values, one stream per physical KV head.
pub struct KvCache<'epoch, 'weights> {
    model: &'epoch SketchedModel<'weights>,
    layers: Vec<Vec<(Vec<i64>, Vec<i64>)>>,
    position: usize,
}

impl<'epoch, 'weights> KvCache<'epoch, 'weights> {
    pub fn new(model: &'epoch SketchedModel<'weights>) -> Self {
        let cfg = model.weights.cfg;
        Self {
            model,
            position: 0,
            layers: vec![vec![Default::default(); cfg.n_kv_heads]; cfg.n_layers],
        }
    }
    pub fn position(&self) -> usize {
        self.position
    }

    /// Run ordinary tiled prefill, then retain the verified KV heads for continuation.
    pub fn prefill(
        model: &'epoch SketchedModel<'weights>,
        tokens: &[usize],
        mode: OutputMode,
        seed: &[u8; 32],
    ) -> Result<(Self, CrowdExecutionTrace), &'static str> {
        let trace =
            execute_forward_pass_by_worksheets_with_mode(model.weights, tokens, mode, seed)?;
        let mut cache = Self::new(model);
        cache.extend(&trace);
        Ok((cache, trace))
    }

    fn extend(&mut self, trace: &CrowdExecutionTrace) {
        let cfg = self.model.weights.cfg;
        let hs = cfg.head_size();
        for (heads, layer) in self.layers.iter_mut().zip(&trace.layers) {
            for (h, (keys, values)) in heads.iter_mut().enumerate() {
                keys.extend_from_slice(&layer.attn_heads[h * cfg.kv_mul()].k_rot);
                for row in layer.v.chunks_exact(cfg.kv_dim()) {
                    values.extend_from_slice(&row[h * hs..(h + 1) * hs]);
                }
            }
        }
        self.position += trace.prompt_tokens.len();
    }
}

/// One real column per matrix tile. Commit KV additions only after the classifier passes.
pub fn execute_decode_step_by_worksheets(
    cache: &mut KvCache<'_, '_>,
    token: usize,
    intake_seed: &[u8; 32],
) -> Result<CrowdExecutionTrace, &'static str> {
    let trace = execute_worksheets(
        cache.model.weights,
        &[token],
        OutputMode::LastPosition,
        intake_seed,
        Some(cache),
    )?;
    cache.extend(&trace);
    Ok(trace)
}

fn capture_tile<const C: usize>(
    sample: &mut Option<&mut (String, String)>,
    req: &MatmulRequest<C>,
    resp: &MatmulResponse<C>,
) -> Result<(), &'static str> {
    if let Some(slot) = sample.take() {
        let filled = resp.render_completed_sheet(req);
        let parsed = MatmulResponse::parse_completed_sheet(req.id, &filled)
            .map_err(|_| "cannot parse sample matmul sheet")?;
        if parsed != *resp {
            return Err("matmul roundtrip mismatch");
        }
        *slot = (req.render_human_sheet(), filled);
    }
    Ok(())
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
    cache: Option<&KvCache<'_, '_>>,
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
                    tile_n: cache.map_or(tn, KvCache::position) as u16,
                };
                let a_tile = weight_tile(w, out_d, in_d, tm, tk);
                if let Some(cache) = cache {
                    let b = std::array::from_fn(|u| [x.get(tk * BK + u).copied().unwrap_or(0)]);
                    let req = MatmulRequest::new(id, a_tile, b);
                    let resp = execute_matmul_tile(&req, "One token column, cross-footed");
                    let sketches = cache
                        .model
                        .projection(layer, stage)
                        .ok_or("missing weight sketches")?;
                    accounting.accumulate(verify_sketched_matmul(
                        &sketches[tm * k_tiles + tk],
                        id,
                        &req.b,
                        &resp,
                    )?);
                    capture_tile(&mut sample_slot, &req, &resp)?;
                    for (dst, [part]) in z_full[tm * BM..].iter_mut().zip(resp.z) {
                        *dst = dst.checked_add(part).ok_or("decode reduction overflow")?;
                    }
                    *matmul_sheets += 1;
                    *total_sheets += 1;
                    continue;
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

                capture_tile(&mut sample_slot, &req, &resp)?;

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
    execute_forward_pass_by_worksheets_with_mode(
        weights,
        prompt_tokens,
        OutputMode::AllPositions,
        intake_seed,
    )
}

pub fn execute_forward_pass_by_worksheets_with_mode(
    weights: &QuantizedWeights,
    prompt_tokens: &[usize],
    output_mode: OutputMode,
    intake_seed: &[u8; 32],
) -> Result<CrowdExecutionTrace, &'static str> {
    execute_worksheets(weights, prompt_tokens, output_mode, intake_seed, None)
}

fn execute_worksheets(
    weights: &QuantizedWeights,
    prompt_tokens: &[usize],
    output_mode: OutputMode,
    intake_seed: &[u8; 32],
    cache: Option<&KvCache<'_, '_>>,
) -> Result<CrowdExecutionTrace, &'static str> {
    let pos = cache.map_or(0, KvCache::position);
    let c = &weights.cfg;
    let t_len = prompt_tokens.len();
    if t_len == 0 || pos + t_len > c.seq_len || prompt_tokens.iter().any(|&tok| tok >= c.vocab_size)
    {
        return Err("prompt_tokens empty, longer than seq_len, or token ID out of vocab");
    }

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
                    tile_m: (pos + t) as u16,
                    tile_k: 0,
                    tile_n: pos as u16,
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
            cache,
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
            cache,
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
            cache,
            &mut accounting,
            &mut matmul_sheets,
            &mut total_sheets,
            None,
        )?;

        // 3. RoPE + Causal Self-Attention per head
        let mut attn_heads = Vec::with_capacity(c.n_heads);
        let mut att_concat = vec![0i64; t_len * dim];
        let half = hs / 2;
        let fr_slice = weights.freq_real[pos * half..(pos + t_len) * half].to_vec();
        let fi_slice = weights.freq_imag[pos * half..(pos + t_len) * half].to_vec();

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
                    tile_n: pos as u16,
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
            let (past_keys, past_values): (&[i64], &[i64]) = cache.map_or((&[], &[]), |state| {
                let (k, v) = &state.layers[l][kvh];
                (k.as_slice(), v.as_slice())
            });
            let resp = execute_attention_with_history(
                &req,
                &postcard,
                "RoPE + causal Softmax via postcard",
                past_keys,
                past_values,
            );
            let acc = verify_attention_with_history(
                &req,
                &resp,
                &postcard,
                intake_seed,
                past_keys,
                past_values,
            )?;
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
            cache,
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
                    tile_m: (pos + t) as u16,
                    tile_k: 0,
                    tile_n: pos as u16,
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
            cache,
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
            cache,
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
                    tile_n: pos as u16,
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
            cache,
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

    // Final RMSNorm + Output Classifier Matmul (`LastPosition` vs `AllPositions`)
    let final_t_indices: Vec<usize> = match output_mode {
        OutputMode::LastPosition => vec![t_len - 1],
        OutputMode::AllPositions => (0..t_len).collect(),
    };
    let out_rows = final_t_indices.len();
    let mut final_norm = Vec::with_capacity(out_rows);
    let mut xf = vec![0i64; out_rows * dim];
    for (slot_idx, &t) in final_t_indices.iter().enumerate() {
        let req = RmsNormRequest {
            id: WorksheetId {
                layer: c.n_layers as u16,
                stage: Stage::FinalNorm,
                tile_m: (pos + t) as u16,
                tile_k: 0,
                tile_n: pos as u16,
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
        xf[slot_idx * dim..(slot_idx + 1) * dim].copy_from_slice(&resp.y_row);
        final_norm.push(resp);
    }

    let (final_logits_z, _, _) = crowd_run_matmul(
        c.n_layers as u16,
        Stage::LogitsProj,
        weights.cls_weights(),
        &xf,
        c.vocab_size,
        dim,
        out_rows,
        false,
        intake_seed,
        cache,
        &mut accounting,
        &mut matmul_sheets,
        &mut total_sheets,
        None,
    )?;

    let mut top1_per_pos = Vec::with_capacity(out_rows);
    for r_idx in 0..out_rows {
        let row = &final_logits_z[r_idx * c.vocab_size..(r_idx + 1) * c.vocab_size];
        let best = (0..c.vocab_size).max_by_key(|&i| row[i]).unwrap();
        top1_per_pos.push(best);
    }
    let last_pos_logits =
        final_logits_z[(out_rows - 1) * c.vocab_size..out_rows * c.vocab_size].to_vec();

    Ok(CrowdExecutionTrace {
        cfg: *c,
        output_mode,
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
        assert!(req.render_human_sheet().lines().any(|l| l.starts_with("ColSum:") && l.matches("_________").count() == BN));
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

        // Hostile overflow / wraparound & truncated-slice attacks on AttentionHead
        let att_req = AttentionHeadRequest {
            id: WorksheetId {
                layer: 0,
                stage: Stage::AttentionHead,
                tile_m: 0,
                tile_k: 0,
                tile_n: 0,
            },
            head_idx: 0,
            head_size: 2,
            seq_len_t: 2,
            kappa: 707,
            q_head: vec![0, 0, 100, 0],
            k_head: vec![0, 0, 100, 0],
            v_head: vec![50, -30, 80, 40],
            freq_real: vec![1000, 1000],
            freq_imag: vec![0, 0],
        };
        let att_resp = execute_attention_head(&att_req, &pc, "honest head");
        verify_attention_head_intake(&att_req, &att_resp, &pc, &seed).expect("honest attn");

        // Attack 1: `1000 * i64::MIN` wraps to 0 mod 2^64 in release mode if checked in `i64`!
        let mut wrap_attack = att_resp.clone();
        wrap_attack.q_rot[0] = i64::MIN;
        wrap_attack.q_rot_rems[0] = 500;
        assert!(verify_attention_head_intake(&att_req, &wrap_attack, &pc, &seed).is_err());

        // Attack 2: truncated remainder vector must return Err cleanly, never panic!
        let mut trunc_attack = att_resp.clone();
        trunc_attack.q_rot_rems.pop();
        assert!(verify_attention_head_intake(&att_req, &trunc_attack, &pc, &seed).is_err());
    }
}

/// Print up to six entries per ruled line. The index is the first coordinate
/// on that line, so continuation pages and hand corrections retain their place.
fn paper_line<T: std::fmt::Display>(out: &mut String, label: &str, n: usize, values: Option<&[T]>) {
    for start in (0..n).step_by(6) {
        write!(out, "{label}[{start}]:").unwrap();
        for i in start..n.min(start + 6) {
            match values {
                Some(v) => write!(out, " {:>9}", v[i]).unwrap(),
                None if n == 1 => out.push_str(" ____________________"),
                None => out.push_str(" _________"),
            }
        }
        out.push('\n');
    }
}

const RETURN: &str = "\n## Return\n\n```text\n";
fn begin_paper(id: WorksheetId, how: &str) -> String {
    format!("# FEMTOSECOND WORKSHEET {}\n\n{how}\n\nRead each numbered line from left to right, starting at the index in brackets.\n\n```text\n", id.code())
}
fn end_paper(mut s: String, annotation: Option<&str>) -> String {
    writeln!(
        s,
        "```\n\nAnnotation: {}",
        annotation.unwrap_or("______________________________")
    )
    .unwrap();
    s
}

struct PaperAnswers<'a> {
    fields: std::collections::BTreeMap<&'a str, &'a str>,
    annotation: String,
}
impl<'a> PaperAnswers<'a> {
    fn read(blank: &str, filled: &'a str) -> Result<Self, String> {
        let (header, _) = blank.split_once(RETURN).unwrap();
        let (actual, tail) = filled.split_once(RETURN).ok_or("missing return section")?;
        if !header.split_whitespace().eq(actual.split_whitespace()) {
            return Err("worksheet ID or printed inputs differ".into());
        }
        let (rows, annotation) = tail
            .split_once("\n```\n\nAnnotation: ")
            .ok_or("missing annotation line")?;
        let annotation = annotation
            .strip_suffix('\n')
            .unwrap_or(annotation)
            .to_string();
        if annotation.trim().is_empty() {
            return Err("missing annotation".into());
        }
        let mut fields = std::collections::BTreeMap::new();
        for line in rows.lines() {
            let (name, v) = line.trim().split_once(':').ok_or("missing field label")?;
            if fields.insert(name, v).is_some() {
                return Err(format!("duplicate {name}"));
            }
        }
        Ok(Self { fields, annotation })
    }
    fn vector<T: std::str::FromStr>(&mut self, label: &str, n: usize) -> Result<Vec<T>, String> {
        let mut v = Vec::with_capacity(n);
        for start in (0..n).step_by(6) {
            let key = format!("{label}[{start}]");
            let values = self
                .fields
                .remove(key.as_str())
                .ok_or_else(|| format!("missing {key}"))?;
            for token in values.split_whitespace() {
                v.push(
                    token
                        .parse()
                        .map_err(|_| format!("bad value {token} in {key}"))?,
                );
            }
            if v.len() != n.min(start + 6) {
                return Err(format!("wrong number of values on {key}"));
            }
        }
        Ok(v)
    }
    fn scalar<T: std::str::FromStr>(&mut self, label: &str) -> Result<T, String> {
        Ok(self.vector(label, 1)?.pop().unwrap())
    }
    fn finish(self) -> Result<String, String> {
        if !self.fields.is_empty() {
            return Err("unexpected return fields".into());
        }
        Ok(self.annotation)
    }
}

// These field lists keep the printed form and its parser in lockstep while the
// signed integers, unsigned slacks, coordinates, and flags retain their types.
macro_rules! print_vecs {
    ($out:expr, $response:expr, $n:expr, $prefix:expr; $($field:ident),+) => {
        $(paper_line($out,&format!("{}{}",$prefix,stringify!($field)),$n,$response.map(|v|v.$field.as_slice()));)+
    };
}
macro_rules! print_scalars {
    ($out:expr, $response:expr, $prefix:expr; $($field:ident),+) => {
        $(paper_line($out,&format!("{}{}",$prefix,stringify!($field)),1,$response.map(|v|std::slice::from_ref(&v.$field)));)+
    };
}

impl RmsNormRequest {
    pub fn render_human_sheet(&self) -> String {
        self.paper(None)
    }
    fn paper(&self, resp: Option<&RmsNormResponse>) -> String {
        let mut out = begin_paper(self.id, "Square and sum x, then add eps to get M (sum_sq_plus_eps). Find the largest G (inv_rms_g) with G²M ≤ N. Enter slack_lo = N − G²M and slack_hi = (G+1)²M − 1 − N. For each coordinate divide x × G × gamma + 500000 by 1000000. Enter the floor quotient in y_row and the nonnegative remainder in rem_row.");
        writeln!(
            out,
            "N = {}    eps = {}    dimension = {}",
            self.numerator, self.eps_int, self.dim
        )
        .unwrap();
        paper_line(&mut out, "x", self.dim, Some(&self.x_row));
        paper_line(&mut out, "gamma", self.dim, Some(&self.gamma));
        out.push_str("```\n");
        out.push_str(RETURN);
        print_scalars!(&mut out,resp,""; sum_sq_plus_eps,inv_rms_g,slack_lo,slack_hi);
        print_vecs!(&mut out,resp,self.dim,""; y_row,rem_row);
        end_paper(out, resp.map(|v| v.annotation.as_str()))
    }
}
impl RmsNormResponse {
    pub fn render_completed_sheet(&self, req: &RmsNormRequest) -> String {
        req.paper(Some(self))
    }
    pub fn parse_completed_sheet(req: &RmsNormRequest, text: &str) -> Result<Self, String> {
        let text = text.replace("\r\n", "\n");
        let mut a = PaperAnswers::read(&req.render_human_sheet(), &text)?;
        Ok(Self {
            id: req.id,
            sum_sq_plus_eps: a.scalar("sum_sq_plus_eps")?,
            inv_rms_g: a.scalar("inv_rms_g")?,
            slack_lo: a.scalar("slack_lo")?,
            slack_hi: a.scalar("slack_hi")?,
            y_row: a.vector("y_row", req.dim)?,
            rem_row: a.vector("rem_row", req.dim)?,
            annotation: a.finish()?,
        })
    }
}
impl SwiGluRequest {
    pub fn render_human_sheet(&self) -> String {
        self.paper(None)
    }
    fn paper(&self, resp: Option<&SwiGluResponse>) -> String {
        let mut out = begin_paper(self.id,"Use the exponential postcard with delta = |h1|. Enter the clip flag (true or false), digits u and v, E and its remainder. Put D = 10000 + E. Multiply h1 by 10000 if h1 ≥ 0, or by E if h1 < 0. Add floor(D/2), divide by D, and enter the floor quotient (silu_vals) and nonnegative remainder. Finally divide silu_vals × h3 + 500 by 1000 to obtain the gated value and remainder.");
        let n = self.h1.len();
        paper_line(&mut out, "h1", n, Some(&self.h1));
        paper_line(&mut out, "h3", n, Some(&self.h3));
        out.push_str("```\n");
        out.push_str(RETURN);
        print_vecs!(&mut out,resp,n,""; clipped,exp_u,exp_v,exp_vals,exp_rems,silu_vals,silu_rems,gated_vals,gated_rems);
        end_paper(out, resp.map(|v| v.annotation.as_str()))
    }
}
impl SwiGluResponse {
    pub fn render_completed_sheet(&self, req: &SwiGluRequest) -> String {
        req.paper(Some(self))
    }
    pub fn parse_completed_sheet(req: &SwiGluRequest, text: &str) -> Result<Self, String> {
        let text = text.replace("\r\n", "\n");
        let mut a = PaperAnswers::read(&req.render_human_sheet(), &text)?;
        let n = req.h1.len();
        Ok(Self {
            id: req.id,
            clipped: a.vector("clipped", n)?,
            exp_u: a.vector("exp_u", n)?,
            exp_v: a.vector("exp_v", n)?,
            exp_vals: a.vector("exp_vals", n)?,
            exp_rems: a.vector("exp_rems", n)?,
            silu_vals: a.vector("silu_vals", n)?,
            silu_rems: a.vector("silu_rems", n)?,
            gated_vals: a.vector("gated_vals", n)?,
            gated_rems: a.vector("gated_rems", n)?,
            annotation: a.finish()?,
        })
    }
}
impl AttentionHeadRequest {
    pub fn render_human_sheet(&self) -> String {
        self.paper(None)
    }
    fn paper(&self, resp: Option<&AttentionHeadResponse>) -> String {
        let mut out = begin_paper(self.id, "Work token by token. For each adjacent pair (a,b) of Q and K, rotate to (a×cos − b×sin, a×sin + b×cos), dividing each by 1000. For token t, dot rotated Q[t] with each rotated K[j] for j = 0 through t. Multiply each dot by kappa and divide by 1000000 for its score. Circle a largest score and record its zero-based index. Use the postcard on largest − score to fill the clip flag (true/false), digits, E and remainder. Sum E across the row. Divide 1000×E by this sum to get probs. For each component divide the sum of probs[j]×V[j] by 1000 to get att_out.\n\nFor every division by D above, add floor(D/2) before taking the floor quotient and nonnegative remainder. Q, K, V and outputs are flattened token first, then component. Each token has one cosine and sine per pair.");
        let n = self.seq_len_t * self.head_size;
        writeln!(
            out,
            "Head {}    tokens {}    components {}    kappa {}",
            self.head_idx, self.seq_len_t, self.head_size, self.kappa
        )
        .unwrap();
        for (label, v) in [
            ("Q", &self.q_head),
            ("K", &self.k_head),
            ("V", &self.v_head),
            ("cos", &self.freq_real),
            ("sin", &self.freq_imag),
        ] {
            paper_line(&mut out, label, v.len(), Some(v));
        }
        out.push_str("```\n");
        out.push_str(RETURN);
        print_vecs!(&mut out,resp,n,""; q_rot,q_rot_rems,k_rot,k_rot_rems);
        for t in 0..self.seq_len_t {
            let row = resp.map(|v| &v.rows[t]);
            let prefix = format!("t{t}.");
            print_vecs!(&mut out,row,t+1,prefix; scores,score_rems);
            print_scalars!(&mut out,row,prefix; argmax_idx);
            print_vecs!(&mut out,row,t+1,prefix; clipped,exp_u,exp_v,exp_vals,exp_rems);
            print_scalars!(&mut out,row,prefix; exp_sum);
            print_vecs!(&mut out,row,t+1,prefix; probs,prob_rems);
        }
        print_vecs!(&mut out,resp,n,""; att_out,att_out_rems);
        end_paper(out, resp.map(|v| v.annotation.as_str()))
    }
}
impl AttentionHeadResponse {
    pub fn render_completed_sheet(&self, req: &AttentionHeadRequest) -> String {
        req.paper(Some(self))
    }
    pub fn parse_completed_sheet(req: &AttentionHeadRequest, text: &str) -> Result<Self, String> {
        let text = text.replace("\r\n", "\n");
        let mut a = PaperAnswers::read(&req.render_human_sheet(), &text)?;
        let n = req.head_size * req.seq_len_t;
        let mut rows = Vec::new();
        for t in 0..req.seq_len_t {
            let k = |field: &str| format!("t{t}.{field}");
            rows.push(AttentionRowCert {
                scores: a.vector(&k("scores"), t + 1)?,
                score_rems: a.vector(&k("score_rems"), t + 1)?,
                argmax_idx: a.scalar(&k("argmax_idx"))?,
                clipped: a.vector(&k("clipped"), t + 1)?,
                exp_u: a.vector(&k("exp_u"), t + 1)?,
                exp_v: a.vector(&k("exp_v"), t + 1)?,
                exp_vals: a.vector(&k("exp_vals"), t + 1)?,
                exp_rems: a.vector(&k("exp_rems"), t + 1)?,
                exp_sum: a.scalar(&k("exp_sum"))?,
                probs: a.vector(&k("probs"), t + 1)?,
                prob_rems: a.vector(&k("prob_rems"), t + 1)?,
            });
        }
        Ok(Self {
            id: req.id,
            rows,
            q_rot: a.vector("q_rot", n)?,
            q_rot_rems: a.vector("q_rot_rems", n)?,
            k_rot: a.vector("k_rot", n)?,
            k_rot_rems: a.vector("k_rot_rems", n)?,
            att_out: a.vector("att_out", n)?,
            att_out_rems: a.vector("att_out_rems", n)?,
            annotation: a.finish()?,
        })
    }
}

impl ExpPostcard {
    pub fn render_reference_card(&self) -> String {
        let mut out = String::from("# Exponential postcard\n\nFor delta ≥ 10000, mark clipped and enter zero for u, v, E and remainder. Otherwise mark unclipped and split delta into two base-100 digits. For example, 0307 gives u = 03 and v = 07. Read HI at u and LO at v. Multiply the two entries and add 5000. Split off the last four decimal digits as the remainder. The leading digits give E. Each table row is the tens digit, each column the units digit.\n");
        for (label, arr) in [("HI", &self.t_hi), ("LO", &self.t_lo)] {
            writeln!(out,"\n## {label}\n\n```text\n10s    0     1     2     3     4     5     6     7     8     9").unwrap();
            for (i, row) in arr.chunks_exact(10).enumerate() {
                write!(out, "{i}  ").unwrap();
                for v in row {
                    write!(out, " {v:5}").unwrap();
                }
                out.push('\n');
            }
            out.push_str("```\n");
        }
        out
    }
}

#[cfg(test)]
mod packet_and_decode_tests {
    use super::*;

    fn id(stage: Stage) -> WorksheetId {
        WorksheetId {
            layer: 0,
            stage,
            tile_m: 0,
            tile_k: 0,
            tile_n: 0,
        }
    }

    #[test]
    fn printed_witnesses_roundtrip_and_require_the_assigned_inputs() {
        let pc = ExpPostcard::new();
        let nr = RmsNormRequest {
            id: id(Stage::AttnNorm),
            dim: 7,
            eps_int: 70,
            numerator: 7_000_000_000_000,
            x_row: vec![-1, 4, 600, 33, 7, -2, 119],
            gamma: vec![1000; 7],
        };
        let n = execute_rmsnorm_sheet(&nr, "pencil\nand paper");
        let text = n.render_completed_sheet(&nr);
        assert_eq!(
            RmsNormResponse::parse_completed_sheet(&nr, &text).unwrap(),
            n
        );
        assert!(RmsNormResponse::parse_completed_sheet(&nr, &nr.render_human_sheet()).is_err());
        let mut changed = nr.clone();
        changed.x_row[0] += 1;
        assert!(RmsNormResponse::parse_completed_sheet(&changed, &text).is_err());

        let sr = SwiGluRequest {
            id: id(Stage::SwiGlu),
            h1: vec![-10_200, -105, 100, 730],
            h3: vec![901; 4],
        };
        let s = execute_swiglu_sheet(&sr, &pc, "postcard");
        let text = s.render_completed_sheet(&sr);
        assert_eq!(
            SwiGluResponse::parse_completed_sheet(&sr, &text).unwrap(),
            s
        );
        assert!(SwiGluResponse::parse_completed_sheet(
            &sr,
            &text.replace("exp_vals[0]", "exp_u[0]")
        )
        .is_err());

        let ar = AttentionHeadRequest {
            id: id(Stage::AttentionHead),
            head_idx: 0,
            head_size: 2,
            seq_len_t: 2,
            kappa: 707,
            q_head: vec![1000, 0, -200, 1500],
            k_head: vec![500, 500, 800, 100],
            v_head: vec![0, 10, 20, 30],
            freq_real: vec![1000, 540],
            freq_imag: vec![0, 841],
        };
        let a = execute_attention_head(&ar, &pc, "rotated");
        let text = a.render_completed_sheet(&ar);
        assert_eq!(
            AttentionHeadResponse::parse_completed_sheet(&ar, &text).unwrap(),
            a
        );
        assert!(AttentionHeadResponse::parse_completed_sheet(
            &ar,
            &text.replace("t1.probs[0]", "t2.probs[0]")
        )
        .is_err());

        let card = pc.render_reference_card();
        let entries: Vec<i64> = card
            .lines()
            .filter(|line| line.as_bytes().get(1) == Some(&b' '))
            .filter_map(|line| {
                line.split_whitespace()
                    .next()?
                    .parse::<usize>()
                    .ok()
                    .map(|_| line)
            })
            .flat_map(|line| {
                line.split_whitespace()
                    .skip(1)
                    .map(|t| t.parse::<i64>().unwrap())
            })
            .collect();
        assert_eq!(entries, [pc.t_hi.as_slice(), pc.t_lo.as_slice()].concat());
    }

    #[test]
    fn cached_gqa_matches_full_logits_at_every_position_and_survives_a_failed_step() {
        let cfg = ModelConfig {
            dim: 12,
            hidden_dim: 19,
            n_layers: 2,
            n_heads: 3,
            n_kv_heads: 1,
            vocab_size: 9,
            seq_len: 4,
            shared_weights: true,
        };
        let vals = |n: usize, offset: usize| {
            (0..n)
                .map(|i| ((i * 79 + offset * 59) % 503) as i64 - 251)
                .collect()
        };
        let w = QuantizedWeights {
            cfg,
            tok_emb: vals(9 * 12, 1),
            rms_att: vec![1000; 24],
            rms_ffn: vec![1001; 24],
            rms_final: vec![999; 12],
            wq: vals(24 * 12, 2),
            wk: vals(8 * 12, 3),
            wv: vals(8 * 12, 4),
            wo: vals(24 * 12, 5),
            w1: vals(24 * 19, 6),
            w2: vals(24 * 19, 7),
            w3: vals(24 * 19, 8),
            wcls: None,
            freq_real: vec![1000, 1000, 540, 999, -416, 998, -990, 997],
            freq_imag: vec![0, 0, 841, 10, 909, 20, 141, 30],
        };
        let tokens = [1, 5, 2, 6];
        let seed = [97; 32];
        let model = SketchedModel::prepare(&w, &seed).unwrap();
        let manifest = model.manifest([11; 32]);
        assert_eq!(manifest.model_commitment, [11; 32]);
        assert_eq!(
            manifest.block_commitments[&id(Stage::QProj).code()],
            model.projection(0, Stage::QProj).unwrap()[0].commitment()
        );
        let block = weight_tile(&w.wq, cfg.dim, cfg.dim, 0, 0);
        let first = &model.projection(0, Stage::QProj).unwrap()[0];
        let opening = first.opening().clone();
        let replay = manifest.reopen(&[11; 32], id(Stage::QProj), &block, opening.clone()).unwrap();
        assert_eq!(replay.projected_weights(), first.projected_weights());
        assert!(manifest.reopen(&[12; 32], id(Stage::QProj), &block, opening).is_err());
        let full = execute_forward_pass_by_worksheets_with_mode(
            &w,
            &tokens,
            OutputMode::AllPositions,
            &seed,
        )
        .unwrap();
        let mut cache = KvCache::new(&model);
        for (i, &token) in tokens.iter().enumerate() {
            assert!(execute_decode_step_by_worksheets(&mut cache, 9, &seed).is_err());
            assert_eq!(cache.position(), i);
            let step = execute_decode_step_by_worksheets(&mut cache, token, &seed).unwrap();
            assert_eq!(
                step.final_logits_z,
                &full.final_logits_z[i * 9..(i + 1) * 9]
            );
            assert_eq!(
                step.layers[0].attn_heads[2].rows[0],
                full.layers[0].attn_heads[2].rows[i]
            );
            assert!(step.sample_rendered_sheet.contains("16x1 token-activation"));
        }
        assert!(execute_decode_step_by_worksheets(&mut cache, 1, &seed).is_err());
        assert_eq!(cache.position(), 4);
        let (mut from_prefill, _) =
            KvCache::prefill(&model, &tokens[..3], OutputMode::LastPosition, &seed).unwrap();
        assert_eq!(
            execute_decode_step_by_worksheets(&mut from_prefill, 6, &seed)
                .unwrap()
                .final_logits_z,
            full.last_pos_logits
        );
    }
}
