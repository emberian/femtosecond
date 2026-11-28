//! Multilinear Sumcheck Primitives:
//! 1. Thaler's `O(mk + kn)` Rectangular Matrix Multiplication Sumcheck (Thaler 2013, Theorem 3).
//! 2. General Degree-3 Multilinear Zero-Check Sumcheck (`\sum_b eq(u, b) * P(b) = 0`) for
//!    RMSNorm brackets, Euclidean divisions, RoPE rotations, and Haböck's `tlookup` rational
//!    logarithmic-derivative identities (`A_i (S_i + \beta) - 1 = 0`).

use crate::field::{build_eq_table, eval_eq, Fp};
use crate::pcs::QuadPoly;
use crate::sha256::Transcript;

/// Degree-3 univariate polynomial `g(X)` represented by `(g(0), g(1), g(2), g(3))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CubicPoly {
    pub y0: Fp,
    pub y1: Fp,
    pub y2: Fp,
    pub y3: Fp,
}

impl CubicPoly {
    pub fn eval(&self, x: Fp) -> Fp {
        // Lagrange interpolation through x = 0, 1, 2, 3:
        // L0(x) = -(x - 1)(x - 2)(x - 3) / 6
        // L1(x) =  x(x - 2)(x - 3) / 2
        // L2(x) = -x(x - 1)(x - 3) / 2
        // L3(x) =  x(x - 1)(x - 2) / 6
        let two_inv = Fp::from_u64(2).inv();
        let six_inv = Fp::from_u64(6).inv();
        let xm1 = x - Fp::ONE;
        let xm2 = x - Fp::from_u64(2);
        let xm3 = x - Fp::from_u64(3);
        let l0 = -(xm1 * xm2 * xm3 * six_inv);
        let l1 = x * xm2 * xm3 * two_inv;
        let l2 = -(x * xm1 * xm3 * two_inv);
        let l3 = x * xm1 * xm2 * six_inv;
        self.y0 * l0 + self.y1 * l1 + self.y2 * l2 + self.y3 * l3
    }

    pub fn to_fp_array(&self) -> [Fp; 4] {
        [self.y0, self.y1, self.y2, self.y3]
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatmulSumcheckProof {
    pub rounds: Vec<QuadPoly>,
    pub a_eval: Fp,
    pub b_eval: Fp,
}

impl MatmulSumcheckProof {
    pub fn serialized_size_bytes(&self) -> usize {
        4 + self.rounds.len() * 48 + 32
    }
}

/// Reduced claims emitted by `verify_matmul_sumcheck`:
/// verifier must still check `\tilde{A}(r_k, r_m) == a_eval` and `\tilde{B}(r_n, r_k) == b_eval`
/// (in our LSB-first row-major convention: for `A` of shape `M x K`, index `i * K + u` has
/// low `log2(K)` bits = `u` and high `log2(M)` bits = `i`, so point is `[r_k, r_m]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatmulReducedClaims {
    pub r_k: Vec<Fp>,
    pub a_point: Vec<Fp>,
    pub a_eval: Fp,
    pub b_point: Vec<Fp>,
    pub b_eval: Fp,
}

/// Prove `Z = A * B` at random point `(r_n, r_m)` where:
/// - `A` is row-major `M x K` (`M, K` powers of two; index = `i * K + u`, low bits `u`, high bits `i`),
/// - `B` is row-major `K x N` (`K, N` powers of two; index = `u * N + j`, low bits `j`, high bits `u`),
/// - `Z` is row-major `M x N` (index = `i * N + j`, low bits `j` = `r_n`, high bits `i` = `r_m`).
///
/// Prover runtime is `O(M*K + K*N)` field operations — strictly sublinear in `M*K*N`!
pub fn prove_matmul_sumcheck(
    a_row_major: &[Fp],
    b_row_major: &[Fp],
    m: usize,
    k: usize,
    n: usize,
    r_m: &[Fp],
    r_n: &[Fp],
    transcript: &mut Transcript,
) -> (MatmulSumcheckProof, Vec<Fp>) {
    assert!(m.is_power_of_two() && k.is_power_of_two() && n.is_power_of_two());
    assert_eq!(a_row_major.len(), m * k);
    assert_eq!(b_row_major.len(), k * n);
    assert_eq!(1usize << r_m.len(), m);
    assert_eq!(1usize << r_n.len(), n);

    // Bind `i <- r_m` on `A` in `O(M * K)` ops -> `a_vec[u] = \tilde{A}(u, r_m)` for `u in 0..K`.
    let eq_m = build_eq_table(r_m);
    let mut a_vec = vec![Fp::ZERO; k];
    for i in 0..m {
        let w = eq_m[i];
        let row = &a_row_major[i * k..(i + 1) * k];
        for u in 0..k {
            a_vec[u] += w * row[u];
        }
    }

    // Bind `j <- r_n` on `B` in `O(K * N)` ops -> `b_vec[u] = \tilde{B}(r_n, u)` for `u in 0..K`.
    let eq_n = build_eq_table(r_n);
    let mut b_vec = vec![Fp::ZERO; k];
    for u in 0..k {
        let row = &b_row_major[u * n..(u + 1) * n];
        let mut acc = Fp::ZERO;
        for j in 0..n {
            acc += row[j] * eq_n[j];
        }
        b_vec[u] = acc;
    }

    let log_k = k.trailing_zeros() as usize;
    let mut rounds = Vec::with_capacity(log_k);
    let mut r_k = vec![Fp::ZERO; log_k];

    // Fold from MSB `bit = log_k - 1` down to `0` in `O(K)` total ops.
    for bit in (0..log_k).rev() {
        let half = 1usize << bit;
        let mut y0 = Fp::ZERO;
        let mut y1 = Fp::ZERO;
        let mut y2 = Fp::ZERO;
        for u in 0..half {
            let a0 = a_vec[u];
            let a1 = a_vec[u + half];
            let b0 = b_vec[u];
            let b1 = b_vec[u + half];
            y0 += a0 * b0;
            y1 += a1 * b1;
            let a2 = a1 + a1 - a0;
            let b2 = b1 + b1 - b0;
            y2 += a2 * b2;
        }
        let poly = QuadPoly { y0, y1, y2 };
        transcript.absorb_fp_slice(b"matmul.sc", &poly.to_fp_array());
        rounds.push(poly);

        let r = transcript.squeeze_fp(b"matmul.r");
        r_k[bit] = r;
        let one_minus_r = Fp::ONE - r;
        for u in 0..half {
            a_vec[u] = a_vec[u] * one_minus_r + a_vec[u + half] * r;
            b_vec[u] = b_vec[u] * one_minus_r + b_vec[u + half] * r;
        }
        a_vec.truncate(half);
        b_vec.truncate(half);
    }

    let a_eval = a_vec[0];
    let b_eval = b_vec[0];
    transcript.absorb_fp(b"matmul.a_eval", a_eval);
    transcript.absorb_fp(b"matmul.b_eval", b_eval);

    (
        MatmulSumcheckProof {
            rounds,
            a_eval,
            b_eval,
        },
        r_k,
    )
}

pub fn verify_matmul_sumcheck(
    claimed_z_eval: Fp,
    log_k: usize,
    r_m: &[Fp],
    r_n: &[Fp],
    proof: &MatmulSumcheckProof,
    transcript: &mut Transcript,
) -> Result<MatmulReducedClaims, &'static str> {
    if proof.rounds.len() != log_k {
        return Err("matmul sumcheck round count mismatch");
    }
    let mut cur_sum = claimed_z_eval;
    let mut r_k = vec![Fp::ZERO; log_k];

    for (step, poly) in proof.rounds.iter().enumerate() {
        if poly.y0 + poly.y1 != cur_sum {
            return Err("matmul sumcheck round sum failed");
        }
        transcript.absorb_fp_slice(b"matmul.sc", &poly.to_fp_array());
        let r = transcript.squeeze_fp(b"matmul.r");
        let bit = log_k - 1 - step;
        r_k[bit] = r;
        cur_sum = poly.eval(r);
    }

    transcript.absorb_fp(b"matmul.a_eval", proof.a_eval);
    transcript.absorb_fp(b"matmul.b_eval", proof.b_eval);

    if proof.a_eval * proof.b_eval != cur_sum {
        return Err("matmul sumcheck final product mismatch");
    }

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

/// Degree-3 sumcheck proof for `\sum_{b in {0,1}^d} eq(u, b) * (A(b) * B(b) + C(b)) = claimed_sum`.
/// Because `eq` has degree 1 and `A * B + C` has degree 2 in each variable, the product
/// has individual degree at most 3, costing `O(2^d)` prover field ops across all rounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CubicZeroCheckProof {
    pub rounds: Vec<CubicPoly>,
    pub a_eval: Fp,
    pub b_eval: Fp,
    pub c_eval: Fp,
}

impl CubicZeroCheckProof {
    pub fn serialized_size_bytes(&self) -> usize {
        4 + self.rounds.len() * 64 + 48
    }
}

pub fn prove_cubic_rel_sumcheck(
    u_challenge: &[Fp],
    mut a_tbl: Vec<Fp>,
    mut b_tbl: Vec<Fp>,
    mut c_tbl: Vec<Fp>,
    transcript: &mut Transcript,
) -> (CubicZeroCheckProof, Vec<Fp>) {
    let d = u_challenge.len();
    let n = 1usize << d;
    assert_eq!(a_tbl.len(), n);
    assert_eq!(b_tbl.len(), n);
    assert_eq!(c_tbl.len(), n);

    let mut eq_tbl = build_eq_table(u_challenge);
    let mut rounds = Vec::with_capacity(d);
    let mut r_point = vec![Fp::ZERO; d];

    for bit in (0..d).rev() {
        let half = 1usize << bit;
        let mut y0 = Fp::ZERO;
        let mut y1 = Fp::ZERO;
        let mut y2 = Fp::ZERO;
        let mut y3 = Fp::ZERO;

        for idx in 0..half {
            let e0 = eq_tbl[idx];
            let e1 = eq_tbl[idx + half];
            let de = e1 - e0;
            let e2 = e1 + de;
            let e3 = e2 + de;

            let a0 = a_tbl[idx];
            let a1 = a_tbl[idx + half];
            let da = a1 - a0;
            let a2 = a1 + da;
            let a3 = a2 + da;

            let b0 = b_tbl[idx];
            let b1 = b_tbl[idx + half];
            let db = b1 - b0;
            let b2 = b1 + db;
            let b3 = b2 + db;

            let c0 = c_tbl[idx];
            let c1 = c_tbl[idx + half];
            let dc = c1 - c0;
            let c2 = c1 + dc;
            let c3 = c2 + dc;

            y0 += e0 * (a0 * b0 + c0);
            y1 += e1 * (a1 * b1 + c1);
            y2 += e2 * (a2 * b2 + c2);
            y3 += e3 * (a3 * b3 + c3);
        }

        let poly = CubicPoly { y0, y1, y2, y3 };
        transcript.absorb_fp_slice(b"cubic.sc", &poly.to_fp_array());
        rounds.push(poly);

        let r = transcript.squeeze_fp(b"cubic.r");
        r_point[bit] = r;
        let one_minus_r = Fp::ONE - r;
        for idx in 0..half {
            eq_tbl[idx] = eq_tbl[idx] * one_minus_r + eq_tbl[idx + half] * r;
            a_tbl[idx] = a_tbl[idx] * one_minus_r + a_tbl[idx + half] * r;
            b_tbl[idx] = b_tbl[idx] * one_minus_r + b_tbl[idx + half] * r;
            c_tbl[idx] = c_tbl[idx] * one_minus_r + c_tbl[idx + half] * r;
        }
        eq_tbl.truncate(half);
        a_tbl.truncate(half);
        b_tbl.truncate(half);
        c_tbl.truncate(half);
    }

    let a_eval = a_tbl[0];
    let b_eval = b_tbl[0];
    let c_eval = c_tbl[0];
    transcript.absorb_fp(b"cubic.a", a_eval);
    transcript.absorb_fp(b"cubic.b", b_eval);
    transcript.absorb_fp(b"cubic.c", c_eval);

    (
        CubicZeroCheckProof {
            rounds,
            a_eval,
            b_eval,
            c_eval,
        },
        r_point,
    )
}

pub fn verify_cubic_rel_sumcheck(
    claimed_sum: Fp,
    u_challenge: &[Fp],
    proof: &CubicZeroCheckProof,
    transcript: &mut Transcript,
) -> Result<Vec<Fp>, &'static str> {
    let d = u_challenge.len();
    if proof.rounds.len() != d {
        return Err("cubic sumcheck round count mismatch");
    }
    let mut cur_sum = claimed_sum;
    let mut r_point = vec![Fp::ZERO; d];

    for (step, poly) in proof.rounds.iter().enumerate() {
        if poly.y0 + poly.y1 != cur_sum {
            return Err("cubic sumcheck round sum failed");
        }
        transcript.absorb_fp_slice(b"cubic.sc", &poly.to_fp_array());
        let r = transcript.squeeze_fp(b"cubic.r");
        let bit = d - 1 - step;
        r_point[bit] = r;
        cur_sum = poly.eval(r);
    }

    transcript.absorb_fp(b"cubic.a", proof.a_eval);
    transcript.absorb_fp(b"cubic.b", proof.b_eval);
    transcript.absorb_fp(b"cubic.c", proof.c_eval);

    let eq_val = eval_eq(u_challenge, &r_point);
    if eq_val * (proof.a_eval * proof.b_eval + proof.c_eval) != cur_sum {
        return Err("cubic sumcheck final check failed");
    }

    Ok(r_point)
}

/// Degree-1 sumcheck proof for `\sum_{b in {0,1}^d} A(b) = claimed_sum`
/// (used for `tlookup` rational sum `\sum_i inv_i = \sum_j m_j / (\beta + T_j)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearSumProof {
    pub rounds: Vec<[Fp; 2]>,
    pub final_eval: Fp,
}

impl LinearSumProof {
    pub fn serialized_size_bytes(&self) -> usize {
        4 + self.rounds.len() * 32 + 16
    }
}

pub fn prove_linear_sum(
    mut a_tbl: Vec<Fp>,
    transcript: &mut Transcript,
) -> (LinearSumProof, Vec<Fp>) {
    let n = a_tbl.len();
    assert!(n.is_power_of_two() && !a_tbl.is_empty());
    let d = n.trailing_zeros() as usize;
    let mut rounds = Vec::with_capacity(d);
    let mut r_point = vec![Fp::ZERO; d];

    for bit in (0..d).rev() {
        let half = 1usize << bit;
        let mut s0 = Fp::ZERO;
        let mut s1 = Fp::ZERO;
        for idx in 0..half {
            s0 += a_tbl[idx];
            s1 += a_tbl[idx + half];
        }
        transcript.absorb_fp_slice(b"linsum.sc", &[s0, s1]);
        rounds.push([s0, s1]);

        let r = transcript.squeeze_fp(b"linsum.r");
        r_point[bit] = r;
        let one_minus_r = Fp::ONE - r;
        for idx in 0..half {
            a_tbl[idx] = a_tbl[idx] * one_minus_r + a_tbl[idx + half] * r;
        }
        a_tbl.truncate(half);
    }

    let final_eval = a_tbl[0];
    transcript.absorb_fp(b"linsum.final", final_eval);
    (LinearSumProof { rounds, final_eval }, r_point)
}

pub fn verify_linear_sum(
    claimed_sum: Fp,
    d: usize,
    proof: &LinearSumProof,
    transcript: &mut Transcript,
) -> Result<(Vec<Fp>, Fp), &'static str> {
    if proof.rounds.len() != d {
        return Err("linear sumcheck round mismatch");
    }
    let mut cur = claimed_sum;
    let mut r_point = vec![Fp::ZERO; d];
    for (step, &[s0, s1]) in proof.rounds.iter().enumerate() {
        if s0 + s1 != cur {
            return Err("linear sumcheck round sum failed");
        }
        transcript.absorb_fp_slice(b"linsum.sc", &[s0, s1]);
        let r = transcript.squeeze_fp(b"linsum.r");
        let bit = d - 1 - step;
        r_point[bit] = r;
        cur = s0 * (Fp::ONE - r) + s1 * r;
    }
    transcript.absorb_fp(b"linsum.final", proof.final_eval);
    if proof.final_eval != cur {
        return Err("linear sumcheck final mismatch");
    }
    Ok((r_point, proof.final_eval))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::eval_mle;

    #[test]
    fn matmul_sumcheck_rectangular_and_rejection() {
        let (m, k, n) = (8usize, 16usize, 4usize);
        let a: Vec<Fp> = (0..m * k).map(|i| Fp::from_i64((i as i64) * 3 - 17)).collect();
        let b: Vec<Fp> = (0..k * n).map(|i| Fp::from_i64(11 - (i as i64) * 2)).collect();
        let mut z = vec![Fp::ZERO; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = Fp::ZERO;
                for u in 0..k {
                    acc += a[i * k + u] * b[u * n + j];
                }
                z[i * n + j] = acc;
            }
        }

        let r_m = vec![Fp::from_u64(5), Fp::from_u64(9), Fp::from_i64(-4)];
        let r_n = vec![Fp::from_u64(13), Fp::from_i64(-7)];
        let mut z_pt = r_n.clone();
        z_pt.extend_from_slice(&r_m);
        let z_eval = eval_mle(&z, &z_pt);

        let mut tp = Transcript::new(b"test.mm");
        let (proof, _) = prove_matmul_sumcheck(&a, &b, m, k, n, &r_m, &r_n, &mut tp);

        let mut tv = Transcript::new(b"test.mm");
        let red = verify_matmul_sumcheck(z_eval, 4, &r_m, &r_n, &proof, &mut tv)
            .expect("valid matmul sumcheck");
        assert_eq!(eval_mle(&a, &red.a_point), red.a_eval);
        assert_eq!(eval_mle(&b, &red.b_point), red.b_eval);

        // Rejection: wrong z_eval
        let mut tv_bad = Transcript::new(b"test.mm");
        assert!(verify_matmul_sumcheck(z_eval + Fp::ONE, 4, &r_m, &r_n, &proof, &mut tv_bad).is_err());
    }

    #[test]
    fn cubic_zero_check_and_rejection() {
        let n = 32usize;
        let a: Vec<Fp> = (0..n).map(|i| Fp::from_u64((i as u64) + 10)).collect();
        let b: Vec<Fp> = a.iter().map(|x| x.inv()).collect();
        let c = vec![-Fp::ONE; n]; // a[i] * b[i] - 1 == 0 everywhere!

        let u = vec![
            Fp::from_u64(3),
            Fp::from_u64(14),
            Fp::from_u64(15),
            Fp::from_u64(92),
            Fp::from_u64(65),
        ];
        let mut tp = Transcript::new(b"test.cubic");
        let (proof, _) = prove_cubic_rel_sumcheck(&u, a.clone(), b.clone(), c.clone(), &mut tp);

        let mut tv = Transcript::new(b"test.cubic");
        let r_pt = verify_cubic_rel_sumcheck(Fp::ZERO, &u, &proof, &mut tv).expect("valid cubic");
        assert_eq!(eval_mle(&a, &r_pt), proof.a_eval);
        assert_eq!(eval_mle(&b, &r_pt), proof.b_eval);
        assert_eq!(eval_mle(&c, &r_pt), proof.c_eval);

        let mut bad = proof.clone();
        bad.a_eval += Fp::ONE;
        let mut tv_bad = Transcript::new(b"test.cubic");
        assert!(verify_cubic_rel_sumcheck(Fp::ZERO, &u, &bad, &mut tv_bad).is_err());
    }
}
