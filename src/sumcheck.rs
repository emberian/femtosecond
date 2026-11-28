//! Multilinear Sumcheck Primitives generic over any `ark_ff::PrimeField`
//! (usable both over 128/256-bit fields in `provekit-whir` AND over small
//! 4-digit human primes `p ≈ 10^4` in the machine-free human-verifier IP):
//! 1. Multilinear equality / prefix-bound / causal-mask evaluators in `O(log N)`.
//! 2. Thaler's `O(mk + kn)` Rectangular & Zero-Transpose Row-Dot Matmul Sumchecks.
//! 3. Shared-Gate Batched Degree-3 Zero-Check Sumcheck (`\sum_b eq(u, b) \sum_g \lambda^g (A_g B_g + C_g) = 0`).
//! 4. Degree-1 Linear Sumcheck.

use crate::transcript_hash::Transcript;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use rayon::prelude::*;

/// Inner-product rounds at least this wide run on the Rayon pool.
const PARALLEL_ROUND: usize = 1 << 12;

/// Evaluate `eq(r, x) = \prod_{j=0}^{d-1} (r_j x_j + (1 - r_j)(1 - x_j))`.
/// Convention: `r[0]` corresponds to the least-significant bit of hypercube index `b`.
pub fn eval_eq<F: PrimeField>(r: &[F], x: &[F]) -> F {
    assert_eq!(r.len(), x.len());
    let mut acc = F::ONE;
    for (&rj, &xj) in r.iter().zip(x.iter()) {
        let prod = rj * xj;
        acc *= F::ONE - rj - xj + prod + prod;
    }
    acc
}

/// Build table `E[b] = eq(r, bits_le(b))` for `b in 0..2^d` in `O(2^d)` field muls.
pub fn build_eq_table<F: PrimeField>(r: &[F]) -> Vec<F> {
    let d = r.len();
    let mut tbl = vec![F::ZERO; 1usize << d];
    tbl[0] = F::ONE;
    for (j, &rj) in r.iter().enumerate() {
        let half = 1usize << j;
        let one_minus_r = F::ONE - rj;
        for b in 0..half {
            let v = tbl[b];
            tbl[b] = v * one_minus_r;
            tbl[b + half] = v * rj;
        }
    }
    tbl
}

/// Evaluate the multilinear extension `\tilde{f}(r)` given evaluations on `{0, 1}^d`.
pub fn eval_mle<F: PrimeField>(evals: &[F], r: &[F]) -> F {
    assert_eq!(evals.len(), 1usize << r.len());
    let eq = build_eq_table(r);
    evals.iter().zip(eq.iter()).map(|(&v, &e)| v * e).sum()
}

/// Evaluate `\widetilde{[0 <= x < bound]}(r_0, ..., r_{k-1})` in `O(k)` field ops (`r_0` = LSB).
pub fn eval_lt_bound_mle<F: PrimeField>(r: &[F], bound: usize) -> F {
    let k = r.len();
    assert!(k < usize::BITS as usize);
    let cap = 1usize << k;
    assert!(bound <= cap);
    if bound == cap {
        return F::ONE;
    }
    if bound == 0 {
        return F::ZERO;
    }
    let mut prefix_eq = F::ONE;
    let mut acc = F::ZERO;
    for m in (0..k).rev() {
        let bit = (bound >> m) & 1;
        if bit == 1 {
            acc += prefix_eq * (F::ONE - r[m]);
            prefix_eq *= r[m];
        } else {
            prefix_eq *= F::ONE - r[m];
        }
    }
    acc
}

/// Evaluate the exact multilinear extension of the causal lower-triangular mask
/// `M(j, t) = [0 <= j <= t < seq_len_t]` at `(r_j, r_t)` in `O(k)` field ops.
pub fn eval_causal_mask_mle<F: PrimeField>(r_j: &[F], r_t: &[F], seq_len_t: usize) -> F {
    let k = r_j.len();
    assert_eq!(r_t.len(), k);
    let cap = 1usize << k;
    assert!(seq_len_t <= cap);
    if seq_len_t == 0 {
        return F::ZERO;
    }
    let (mut s_eq_eq, mut s_lt_eq, mut s_eq_lt, mut s_lt_lt) = if seq_len_t == cap {
        (F::ZERO, F::ZERO, F::ONE, F::ZERO)
    } else {
        (F::ONE, F::ZERO, F::ZERO, F::ZERO)
    };

    for m in (0..k).rev() {
        let rj1 = r_j[m];
        let rj0 = F::ONE - rj1;
        let rt1 = r_t[m];
        let rt0 = F::ONE - rt1;

        let w00 = rj0 * rt0;
        let w01 = rj0 * rt1;
        let w11 = rj1 * rt1;
        let w_eq = w00 + w11;

        let t_bit = if seq_len_t == cap {
            0
        } else {
            (seq_len_t >> m) & 1
        };

        let (mut n_eq_eq, mut n_lt_eq, mut n_eq_lt, mut n_lt_lt) =
            (F::ZERO, F::ZERO, F::ZERO, F::ZERO);

        n_eq_lt += s_eq_lt * w_eq;
        n_lt_lt += s_eq_lt * w01 + s_lt_lt;

        if seq_len_t < cap {
            if t_bit == 1 {
                n_eq_lt += s_eq_eq * w00;
                n_lt_lt += s_lt_eq * rt0;
                n_eq_eq += s_eq_eq * w11;
                n_lt_eq += s_eq_eq * w01 + s_lt_eq * rt1;
            } else {
                n_eq_eq += s_eq_eq * w00;
                n_lt_eq += s_lt_eq * rt0;
            }
        }

        s_eq_eq = n_eq_eq;
        s_lt_eq = n_lt_eq;
        s_eq_lt = n_eq_lt;
        s_lt_lt = n_lt_lt;
    }

    s_eq_lt + s_lt_lt
}

/// Degree-2 univariate polynomial `h(X)` represented by `(h(0), h(1), h(2))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, CanonicalSerialize, CanonicalDeserialize)]
pub struct QuadPoly<F: PrimeField> {
    pub y0: F,
    pub y1: F,
    pub y2: F,
}

impl<F: PrimeField> QuadPoly<F> {
    pub fn eval(&self, x: F) -> F {
        let two_inv = F::from(2u64).inverse().expect("char(F) != 2");
        let xm1 = x - F::ONE;
        let xm2 = x - F::from(2u64);
        let l0 = xm1 * xm2 * two_inv;
        let l1 = -(x * xm2);
        let l2 = x * xm1 * two_inv;
        self.y0 * l0 + self.y1 * l1 + self.y2 * l2
    }

    pub fn to_array(&self) -> [F; 3] {
        [self.y0, self.y1, self.y2]
    }
}

/// Degree-3 univariate polynomial `g(X)` represented by `(g(0), g(1), g(2), g(3))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, CanonicalSerialize, CanonicalDeserialize)]
pub struct CubicPoly<F: PrimeField> {
    pub y0: F,
    pub y1: F,
    pub y2: F,
    pub y3: F,
}

impl<F: PrimeField> CubicPoly<F> {
    pub fn eval(&self, x: F) -> F {
        let two_inv = F::from(2u64).inverse().expect("char(F) > 3");
        let six_inv = F::from(6u64).inverse().expect("char(F) > 3");
        let xm1 = x - F::ONE;
        let xm2 = x - F::from(2u64);
        let xm3 = x - F::from(3u64);
        let l0 = -(xm1 * xm2 * xm3 * six_inv);
        let l1 = x * xm2 * xm3 * two_inv;
        let l2 = -(x * xm1 * xm3 * two_inv);
        let l3 = x * xm1 * xm2 * six_inv;
        self.y0 * l0 + self.y1 * l1 + self.y2 * l2 + self.y3 * l3
    }

    pub fn to_array(&self) -> [F; 4] {
        [self.y0, self.y1, self.y2, self.y3]
    }
}

#[derive(Clone, Debug, PartialEq, Eq, CanonicalSerialize, CanonicalDeserialize)]
pub struct MatmulSumcheckProof<F: PrimeField> {
    pub rounds: Vec<QuadPoly<F>>,
    pub a_eval: F,
    pub b_eval: F,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatmulReducedClaims<F: PrimeField> {
    pub r_k: Vec<F>,
    pub a_point: Vec<F>,
    pub a_eval: F,
    pub b_point: Vec<F>,
    pub b_eval: F,
}

/// Prove `Z = A * B` at `(r_n, r_m)` where `A` is `M x K`, `B` is `K x N`, `Z` is `M x N`.
pub fn prove_matmul_sumcheck<F: PrimeField>(
    a_row_major: &[F],
    b_row_major: &[F],
    m: usize,
    k: usize,
    n: usize,
    r_m: &[F],
    r_n: &[F],
    transcript: &mut Transcript,
) -> (MatmulSumcheckProof<F>, Vec<F>) {
    assert!(m.is_power_of_two() && k.is_power_of_two() && n.is_power_of_two());
    assert_eq!(a_row_major.len(), m * k);
    assert_eq!(b_row_major.len(), k * n);
    assert_eq!(1usize << r_m.len(), m);
    assert_eq!(1usize << r_n.len(), n);

    let eq_m = build_eq_table(r_m);
    let mut a_vec = vec![F::ZERO; k];
    for i in 0..m {
        let w = eq_m[i];
        let row = &a_row_major[i * k..(i + 1) * k];
        for u in 0..k {
            a_vec[u] += w * row[u];
        }
    }

    let eq_n = build_eq_table(r_n);
    let mut b_vec = vec![F::ZERO; k];
    for u in 0..k {
        let row = &b_row_major[u * n..(u + 1) * n];
        let mut acc = F::ZERO;
        for j in 0..n {
            acc += row[j] * eq_n[j];
        }
        b_vec[u] = acc;
    }

    fold_inner_product_rounds(a_vec, b_vec, b"matmul", transcript)
}

pub fn verify_matmul_sumcheck<F: PrimeField>(
    claimed_z_eval: F,
    log_k: usize,
    r_m: &[F],
    r_n: &[F],
    proof: &MatmulSumcheckProof<F>,
    transcript: &mut Transcript,
) -> Result<MatmulReducedClaims<F>, &'static str> {
    let r_k = verify_inner_product_rounds(claimed_z_eval, log_k, proof, b"matmul", transcript)?;

    let mut a_point = Vec::with_capacity(r_k.len() + r_m.len());
    a_point.extend_from_slice(&r_k);
    a_point.extend_from_slice(r_m);

    let mut b_point = Vec::with_capacity(r_n.len() + r_k.len());
    b_point.extend_from_slice(r_n);
    b_point.extend_from_slice(&r_k);

    Ok(MatmulReducedClaims {
        r_k,
        a_point,
        a_eval: proof.a_eval,
        b_point,
        b_eval: proof.b_eval,
    })
}

/// Prove `Z = A * B^T` (`Z[i, j] = \sum_{u=0}^{K-1} A[i, u] * B[j, u]`) in `O(MK + NK)` ops
/// with zero matrix transposes.
pub fn prove_rowdot_matmul_sumcheck<F: PrimeField>(
    a_row_major: &[F],
    b_row_major: &[F],
    m: usize,
    k: usize,
    n: usize,
    r_m: &[F],
    r_n: &[F],
    transcript: &mut Transcript,
) -> (MatmulSumcheckProof<F>, Vec<F>) {
    assert!(m.is_power_of_two() && k.is_power_of_two() && n.is_power_of_two());
    assert_eq!(a_row_major.len(), m * k);
    assert_eq!(b_row_major.len(), n * k);
    assert_eq!(1usize << r_m.len(), m);
    assert_eq!(1usize << r_n.len(), n);

    let eq_m = build_eq_table(r_m);
    let mut a_vec = vec![F::ZERO; k];
    for i in 0..m {
        let w = eq_m[i];
        let row = &a_row_major[i * k..(i + 1) * k];
        for u in 0..k {
            a_vec[u] += w * row[u];
        }
    }

    let eq_n = build_eq_table(r_n);
    let mut b_vec = vec![F::ZERO; k];
    for j in 0..n {
        let w = eq_n[j];
        let row = &b_row_major[j * k..(j + 1) * k];
        for u in 0..k {
            b_vec[u] += w * row[u];
        }
    }

    fold_inner_product_rounds(a_vec, b_vec, b"rowdot", transcript)
}

pub fn verify_rowdot_matmul_sumcheck<F: PrimeField>(
    claimed_z_eval: F,
    log_k: usize,
    r_m: &[F],
    r_n: &[F],
    proof: &MatmulSumcheckProof<F>,
    transcript: &mut Transcript,
) -> Result<MatmulReducedClaims<F>, &'static str> {
    let r_k = verify_inner_product_rounds(claimed_z_eval, log_k, proof, b"rowdot", transcript)?;

    let mut a_point = Vec::with_capacity(r_k.len() + r_m.len());
    a_point.extend_from_slice(&r_k);
    a_point.extend_from_slice(r_m);

    let mut b_point = Vec::with_capacity(r_k.len() + r_n.len());
    b_point.extend_from_slice(&r_k);
    b_point.extend_from_slice(r_n);

    Ok(MatmulReducedClaims {
        r_k,
        a_point,
        a_eval: proof.a_eval,
        b_point,
        b_eval: proof.b_eval,
    })
}

fn fold_inner_product_rounds<F: PrimeField>(
    mut a_vec: Vec<F>,
    mut b_vec: Vec<F>,
    tag: &[u8],
    transcript: &mut Transcript,
) -> (MatmulSumcheckProof<F>, Vec<F>) {
    let k = a_vec.len();
    assert_eq!(b_vec.len(), k);
    let log_k = k.trailing_zeros() as usize;
    let mut rounds = Vec::with_capacity(log_k);
    let mut r_k = vec![F::ZERO; log_k];

    for bit in (0..log_k).rev() {
        let half = 1usize << bit;
        let term = |u: usize| {
            let a0 = a_vec[u];
            let a1 = a_vec[u + half];
            let b0 = b_vec[u];
            let b1 = b_vec[u + half];
            let a2 = a1 + a1 - a0;
            let b2 = b1 + b1 - b0;
            (a0 * b0, a1 * b1, a2 * b2)
        };
        let add = |x: (F, F, F), y: (F, F, F)| (x.0 + y.0, x.1 + y.1, x.2 + y.2);
        let zero = (F::ZERO, F::ZERO, F::ZERO);
        // Field addition is exact, so the parallel sum equals the serial one.
        let (y0, y1, y2) = if half >= PARALLEL_ROUND {
            (0..half).into_par_iter().map(term).reduce(|| zero, add)
        } else {
            (0..half).map(term).fold(zero, add)
        };
        let poly = QuadPoly { y0, y1, y2 };
        transcript.absorb_field_slice(tag, &poly.to_array());
        rounds.push(poly);

        let r: F = transcript.squeeze_field(tag);
        r_k[bit] = r;
        for v in [&mut a_vec, &mut b_vec] {
            let (lo, hi) = v.split_at_mut(half);
            let bind = |(l, h): (&mut F, &F)| *l += r * (*h - *l);
            if half >= PARALLEL_ROUND {
                lo.par_iter_mut().zip(hi.par_iter()).for_each(bind);
            } else {
                lo.iter_mut().zip(hi.iter()).for_each(bind);
            }
            v.truncate(half);
        }
    }

    let a_eval = a_vec[0];
    let b_eval = b_vec[0];
    transcript.absorb_field(tag, &a_eval);
    transcript.absorb_field(tag, &b_eval);

    (
        MatmulSumcheckProof {
            rounds,
            a_eval,
            b_eval,
        },
        r_k,
    )
}

fn verify_inner_product_rounds<F: PrimeField>(
    claimed_z_eval: F,
    log_k: usize,
    proof: &MatmulSumcheckProof<F>,
    tag: &[u8],
    transcript: &mut Transcript,
) -> Result<Vec<F>, &'static str> {
    if proof.rounds.len() != log_k {
        return Err("matmul sumcheck round count mismatch");
    }
    let mut cur_sum = claimed_z_eval;
    let mut r_k = vec![F::ZERO; log_k];

    for (step, poly) in proof.rounds.iter().enumerate() {
        if poly.y0 + poly.y1 != cur_sum {
            return Err("matmul sumcheck round sum failed");
        }
        transcript.absorb_field_slice(tag, &poly.to_array());
        let r: F = transcript.squeeze_field(tag);
        let bit = log_k - 1 - step;
        r_k[bit] = r;
        cur_sum = poly.eval(r);
    }

    transcript.absorb_field(tag, &proof.a_eval);
    transcript.absorb_field(tag, &proof.b_eval);

    if proof.a_eval * proof.b_eval != cur_sum {
        return Err("matmul sumcheck final product mismatch");
    }
    Ok(r_k)
}

/// Affine linear combination `c_0 + \sum_s coeff_s * col[idx_s]` over columns on `{0, 1}^d`.
#[derive(Clone, Debug)]
pub struct AffineExpr<F: PrimeField> {
    pub constant: F,
    pub terms: Vec<(F, usize)>,
}

impl<F: PrimeField> AffineExpr<F> {
    pub fn zero() -> Self {
        Self {
            constant: F::ZERO,
            terms: Vec::new(),
        }
    }

    pub fn constant(c: F) -> Self {
        Self {
            constant: c,
            terms: Vec::new(),
        }
    }

    pub fn col(col_idx: usize) -> Self {
        Self {
            constant: F::ZERO,
            terms: vec![(F::ONE, col_idx)],
        }
    }

    pub fn scaled_col(coeff: F, col_idx: usize) -> Self {
        Self {
            constant: F::ZERO,
            terms: vec![(coeff, col_idx)],
        }
    }

    pub fn add_const(mut self, c: F) -> Self {
        self.constant += c;
        self
    }

    pub fn add_term(mut self, coeff: F, col_idx: usize) -> Self {
        self.terms.push((coeff, col_idx));
        self
    }

    #[inline]
    pub fn eval_at_row(&self, cols: &[Vec<F>], row: usize) -> F {
        let mut acc = self.constant;
        for &(c, idx) in &self.terms {
            acc += c * cols[idx][row];
        }
        acc
    }

    #[inline]
    pub fn eval_at_point(&self, col_evals: &[F]) -> F {
        let mut acc = self.constant;
        for &(c, idx) in &self.terms {
            acc += c * col_evals[idx];
        }
        acc
    }
}

/// Quadratic gate `A(b) * B(b) + C(b) = 0` shared identically between prover and verifier.
#[derive(Clone, Debug)]
pub struct QuadraticGate<F: PrimeField> {
    pub a: AffineExpr<F>,
    pub b: AffineExpr<F>,
    pub c: AffineExpr<F>,
}

#[derive(Clone, Debug, PartialEq, Eq, CanonicalSerialize, CanonicalDeserialize)]
pub struct BatchedCubicProof<F: PrimeField> {
    pub rounds: Vec<CubicPoly<F>>,
    pub col_evals: Vec<F>,
}

pub fn prove_batched_cubic_zero_check<F: PrimeField>(
    u_challenge: &[F],
    lambda: F,
    mut cols: Vec<Vec<F>>,
    gates: &[QuadraticGate<F>],
    transcript: &mut Transcript,
) -> (BatchedCubicProof<F>, Vec<F>) {
    let d = u_challenge.len();
    let n = 1usize << d;
    assert!(!gates.is_empty());
    for col in &cols {
        assert_eq!(col.len(), n);
    }

    let mut gammas = Vec::with_capacity(gates.len());
    let mut gp = F::ONE;
    for _ in 0..gates.len() {
        gammas.push(gp);
        gp *= lambda;
    }

    let mut eq_tbl = build_eq_table(u_challenge);
    let mut rounds = Vec::with_capacity(d);
    let mut r_point = vec![F::ZERO; d];

    for bit in (0..d).rev() {
        let half = 1usize << bit;
        let mut y0 = F::ZERO;
        let mut y1 = F::ZERO;
        let mut y2 = F::ZERO;
        let mut y3 = F::ZERO;

        for idx in 0..half {
            let e0 = eq_tbl[idx];
            let e1 = eq_tbl[idx + half];
            let de = e1 - e0;
            let e2 = e1 + de;
            let e3 = e2 + de;

            let mut g0 = F::ZERO;
            let mut g1 = F::ZERO;
            let mut g2 = F::ZERO;
            let mut g3 = F::ZERO;

            for (gate, &w) in gates.iter().zip(gammas.iter()) {
                let a0 = gate.a.eval_at_row(&cols, idx);
                let a1 = gate.a.eval_at_row(&cols, idx + half);
                let da = a1 - a0;
                let a2 = a1 + da;
                let a3 = a2 + da;

                let b0 = gate.b.eval_at_row(&cols, idx);
                let b1 = gate.b.eval_at_row(&cols, idx + half);
                let db = b1 - b0;
                let b2 = b1 + db;
                let b3 = b2 + db;

                let c0 = gate.c.eval_at_row(&cols, idx);
                let c1 = gate.c.eval_at_row(&cols, idx + half);
                let dc = c1 - c0;
                let c2 = c1 + dc;
                let c3 = c2 + dc;

                g0 += w * (a0 * b0 + c0);
                g1 += w * (a1 * b1 + c1);
                g2 += w * (a2 * b2 + c2);
                g3 += w * (a3 * b3 + c3);
            }

            y0 += e0 * g0;
            y1 += e1 * g1;
            y2 += e2 * g2;
            y3 += e3 * g3;
        }

        let poly = CubicPoly { y0, y1, y2, y3 };
        transcript.absorb_field_slice(b"bcubic.sc", &poly.to_array());
        rounds.push(poly);

        let r: F = transcript.squeeze_field(b"bcubic.r");
        r_point[bit] = r;
        let one_minus_r = F::ONE - r;
        for idx in 0..half {
            eq_tbl[idx] = eq_tbl[idx] * one_minus_r + eq_tbl[idx + half] * r;
        }
        eq_tbl.truncate(half);
        for col in &mut cols {
            for idx in 0..half {
                col[idx] = col[idx] * one_minus_r + col[idx + half] * r;
            }
            col.truncate(half);
        }
    }

    let col_evals: Vec<F> = cols.iter().map(|c| c[0]).collect();
    transcript.absorb_field_slice(b"bcubic.cols", &col_evals);

    (BatchedCubicProof { rounds, col_evals }, r_point)
}

pub fn verify_batched_cubic_zero_check<F: PrimeField>(
    u_challenge: &[F],
    lambda: F,
    num_cols: usize,
    gates: &[QuadraticGate<F>],
    proof: &BatchedCubicProof<F>,
    transcript: &mut Transcript,
) -> Result<Vec<F>, &'static str> {
    let d = u_challenge.len();
    if gates.is_empty() || proof.rounds.len() != d || proof.col_evals.len() != num_cols {
        return Err("batched cubic sumcheck shape mismatch");
    }
    for gate in gates {
        for &(_, idx) in gate
            .a
            .terms
            .iter()
            .chain(gate.b.terms.iter())
            .chain(gate.c.terms.iter())
        {
            if idx >= num_cols {
                return Err("gate column index out of bounds");
            }
        }
    }

    let mut cur_sum = F::ZERO;
    let mut r_point = vec![F::ZERO; d];

    for (step, poly) in proof.rounds.iter().enumerate() {
        if poly.y0 + poly.y1 != cur_sum {
            return Err("batched cubic sumcheck round sum failed");
        }
        transcript.absorb_field_slice(b"bcubic.sc", &poly.to_array());
        let r: F = transcript.squeeze_field(b"bcubic.r");
        let bit = d - 1 - step;
        r_point[bit] = r;
        cur_sum = poly.eval(r);
    }

    transcript.absorb_field_slice(b"bcubic.cols", &proof.col_evals);

    let mut gp = F::ONE;
    let mut gate_comb = F::ZERO;
    for gate in gates {
        let av = gate.a.eval_at_point(&proof.col_evals);
        let bv = gate.b.eval_at_point(&proof.col_evals);
        let cv = gate.c.eval_at_point(&proof.col_evals);
        gate_comb += gp * (av * bv + cv);
        gp *= lambda;
    }

    let eq_val = eval_eq(u_challenge, &r_point);
    if eq_val * gate_comb != cur_sum {
        return Err("batched cubic sumcheck terminal check failed");
    }
    Ok(r_point)
}

#[derive(Clone, Debug, PartialEq, Eq, CanonicalSerialize, CanonicalDeserialize)]
pub struct LinearSumProof<F: PrimeField> {
    pub rounds: Vec<[F; 2]>,
    pub final_eval: F,
}

pub fn prove_linear_sum<F: PrimeField>(
    mut a_tbl: Vec<F>,
    transcript: &mut Transcript,
) -> (LinearSumProof<F>, Vec<F>) {
    let n = a_tbl.len();
    assert!(n.is_power_of_two() && !a_tbl.is_empty());
    let d = n.trailing_zeros() as usize;
    let mut rounds = Vec::with_capacity(d);
    let mut r_point = vec![F::ZERO; d];

    for bit in (0..d).rev() {
        let half = 1usize << bit;
        let mut s0 = F::ZERO;
        let mut s1 = F::ZERO;
        for idx in 0..half {
            s0 += a_tbl[idx];
            s1 += a_tbl[idx + half];
        }
        transcript.absorb_field_slice(b"linsum.sc", &[s0, s1]);
        rounds.push([s0, s1]);

        let r: F = transcript.squeeze_field(b"linsum.r");
        r_point[bit] = r;
        let one_minus_r = F::ONE - r;
        for idx in 0..half {
            a_tbl[idx] = a_tbl[idx] * one_minus_r + a_tbl[idx + half] * r;
        }
        a_tbl.truncate(half);
    }

    let final_eval = a_tbl[0];
    transcript.absorb_field(b"linsum.final", &final_eval);
    (LinearSumProof { rounds, final_eval }, r_point)
}

pub fn verify_linear_sum<F: PrimeField>(
    claimed_sum: F,
    d: usize,
    proof: &LinearSumProof<F>,
    transcript: &mut Transcript,
) -> Result<(Vec<F>, F), &'static str> {
    if proof.rounds.len() != d {
        return Err("linear sumcheck round mismatch");
    }
    let mut cur = claimed_sum;
    let mut r_point = vec![F::ZERO; d];
    for (step, &[s0, s1]) in proof.rounds.iter().enumerate() {
        if s0 + s1 != cur {
            return Err("linear sumcheck round sum failed");
        }
        transcript.absorb_field_slice(b"linsum.sc", &[s0, s1]);
        let r: F = transcript.squeeze_field(b"linsum.r");
        let bit = d - 1 - step;
        r_point[bit] = r;
        cur = s0 * (F::ONE - r) + s1 * r;
    }
    transcript.absorb_field(b"linsum.final", &proof.final_eval);
    if proof.final_eval != cur {
        return Err("linear sumcheck final mismatch");
    }
    Ok((r_point, proof.final_eval))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::i64_to_field;
    use ark_ff::{AdditiveGroup, Field};
    use whir::algebra::fields::Field128;

    #[test]
    fn mask_mles_and_sumchecks_over_ark_field() {
        let k = 4usize;
        let n = 1usize << k;
        let r_j = vec![
            Field128::from(17u64),
            i64_to_field(-43),
            Field128::from(901u64),
            i64_to_field(-777),
        ];
        let r_t = vec![
            i64_to_field(-12),
            Field128::from(88u64),
            Field128::from(654u64),
            i64_to_field(-321),
        ];
        let mut r_jt = r_j.clone();
        r_jt.extend_from_slice(&r_t);

        for bound in [0usize, 1, 5, 8, 13, 16] {
            let tbl: Vec<Field128> = (0..n)
                .map(|x| if x < bound { Field128::ONE } else { Field128::ZERO })
                .collect();
            assert_eq!(eval_lt_bound_mle(&r_j, bound), eval_mle(&tbl, &r_j));

            let mut causal = vec![Field128::ZERO; n * n];
            for t in 0..n {
                for j in 0..n {
                    if j <= t && t < bound {
                        causal[t * n + j] = Field128::ONE;
                    }
                }
            }
            assert_eq!(eval_causal_mask_mle(&r_j, &r_t, bound), eval_mle(&causal, &r_jt));
        }

        let (m_dim, k_dim, n_dim) = (4usize, 8usize, 8usize);
        let a: Vec<Field128> = (0..m_dim * k_dim)
            .map(|i| i64_to_field((i as i64) * 5 - 9))
            .collect();
        let b: Vec<Field128> = (0..n_dim * k_dim)
            .map(|i| i64_to_field(23 - (i as i64) * 3))
            .collect();
        let mut z = vec![Field128::ZERO; m_dim * n_dim];
        for i in 0..m_dim {
            for j in 0..n_dim {
                let mut acc = Field128::ZERO;
                for u in 0..k_dim {
                    acc += a[i * k_dim + u] * b[j * k_dim + u];
                }
                z[i * n_dim + j] = acc;
            }
        }
        let r_m = vec![Field128::from(7u64), i64_to_field(-11)];
        let r_n = vec![Field128::from(13u64), Field128::from(19u64), i64_to_field(-3)];
        let mut z_pt = r_n.clone();
        z_pt.extend_from_slice(&r_m);
        let z_eval = eval_mle(&z, &z_pt);

        let mut tp = Transcript::new(b"test.rowdot");
        let (pf, _) = prove_rowdot_matmul_sumcheck(&a, &b, m_dim, k_dim, n_dim, &r_m, &r_n, &mut tp);
        let mut tv = Transcript::new(b"test.rowdot");
        let red = verify_rowdot_matmul_sumcheck(z_eval, 3, &r_m, &r_n, &pf, &mut tv).unwrap();
        assert_eq!(eval_mle(&a, &red.a_point), red.a_eval);
        assert_eq!(eval_mle(&b, &red.b_point), red.b_eval);
    }
}
