//! Reed-Solomon BaseFold Multilinear Polynomial Commitment Scheme
//! (Zeilberger, Chen & Fisch 2023/2024, Protocol 1, Protocol 4, and Appendix E),
//! extended with random-linear-combination batching for opening multiple evaluation
//! claims on the same committed multilinear polynomial in a single IOPP folding run.

use crate::field::{
    build_eq_table, eval_eq, evals_to_monomial_coeffs, Fp, TWO_ADICITY,
};
use crate::sha256::{hash_leaf_fp, hash_node, Transcript};

pub const MAX_BLOWUP_LOG2: u32 = 8;
pub const MIN_IOPP_QUERIES: usize = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MerkleTree {
    /// `layers[0]` = leaf hashes (`len = N`), `layers.last()` = `[root]`.
    pub layers: Vec<Vec<[u8; 32]>>,
}

impl MerkleTree {
    pub fn from_fp_leaves(leaves: &[Fp]) -> Self {
        assert!(leaves.len().is_power_of_two() && !leaves.is_empty());
        let mut layers = Vec::new();
        let l0: Vec<[u8; 32]> = leaves.iter().map(|&v| hash_leaf_fp(v)).collect();
        layers.push(l0);
        while layers.last().unwrap().len() > 1 {
            let prev = layers.last().unwrap();
            let mut next = Vec::with_capacity(prev.len() / 2);
            for pair in prev.chunks_exact(2) {
                next.push(hash_node(&pair[0], &pair[1]));
            }
            layers.push(next);
        }
        Self { layers }
    }

    pub fn root(&self) -> [u8; 32] {
        self.layers.last().unwrap()[0]
    }

    pub fn open_sibling_pair(&self, idx_lo: usize) -> PairOpening {
        let n = self.layers[0].len();
        let half = n / 2;
        assert!(idx_lo < half);
        PairOpening {
            path_lo: self.auth_path(idx_lo),
            path_hi: self.auth_path(idx_lo + half),
        }
    }

    fn auth_path(&self, mut idx: usize) -> Vec<[u8; 32]> {
        let mut path = Vec::with_capacity(self.layers.len() - 1);
        for level in 0..self.layers.len() - 1 {
            path.push(self.layers[level][idx ^ 1]);
            idx >>= 1;
        }
        path
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairOpening {
    pub path_lo: Vec<[u8; 32]>,
    pub path_hi: Vec<[u8; 32]>,
}

pub fn verify_merkle_path(
    root: &[u8; 32],
    mut idx: usize,
    leaf_val: Fp,
    path: &[[u8; 32]],
    n_leaves: usize,
) -> bool {
    if !n_leaves.is_power_of_two() || n_leaves == 0 || idx >= n_leaves {
        return false;
    }
    let expected_depth = n_leaves.trailing_zeros() as usize;
    if path.len() != expected_depth {
        return false;
    }
    let mut cur = hash_leaf_fp(leaf_val);
    for sib in path {
        if idx & 1 == 0 {
            cur = hash_node(&cur, sib);
        } else {
            cur = hash_node(sib, &cur);
        }
        idx >>= 1;
    }
    &cur == root
}

/// Deterministically compute the Merkle root of a constant repetition codeword `[scalar; 2^blowup_log2]`
/// in `blowup_log2` hashes (`d = 0` BaseFold commitment check).
pub fn constant_codeword_merkle_root(scalar: Fp, blowup_log2: u32) -> [u8; 32] {
    let mut h = hash_leaf_fp(scalar);
    for _ in 0..blowup_log2 {
        h = hash_node(&h, &h);
    }
    h
}

/// Reed-Solomon foldable encoder `Enc_d(coeffs)` (Protocol 1 + Appendix E of BaseFold):
/// Given `coeffs` of length `2^d` and blowup `c = 2^blowup_log2`, returns the codeword
/// of length `c * 2^d` evaluating `U(Z) = \sum_{idx=0}^{2^d - 1} coeffs[idx] Z^{bitrev_d(idx)}`
/// at `\omega_d^j` (`j in 0..c*2^d`).
pub fn rs_foldable_encode(coeffs: &[Fp], blowup_log2: u32) -> Vec<Fp> {
    let k_d = coeffs.len();
    assert!(k_d.is_power_of_two() && k_d >= 1);
    let d = k_d.trailing_zeros();
    let c = 1usize << blowup_log2;

    if d == 0 {
        return vec![coeffs[0]; c];
    }
    let half = k_d / 2;
    let l = rs_foldable_encode(&coeffs[..half], blowup_log2);
    let r = rs_foldable_encode(&coeffs[half..], blowup_log2);
    let n_prev = l.len(); // c * 2^{d - 1}
    let omega_d = Fp::root_of_unity(blowup_log2 + d);
    let mut out = vec![Fp::ZERO; 2 * n_prev];
    let mut twiddle = Fp::ONE;
    for j in 0..n_prev {
        let tr = twiddle * r[j];
        out[j] = l[j] + tr;
        out[j + n_prev] = l[j] - tr;
        twiddle *= omega_d;
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseFoldCommitment {
    pub root: [u8; 32],
    pub num_vars: u32,
    pub blowup_log2: u32,
}

pub struct BaseFoldProverData {
    pub evals: Vec<Fp>,
    pub coeffs: Vec<Fp>,
    pub codeword: Vec<Fp>,
    pub tree: MerkleTree,
    pub num_vars: u32,
    pub blowup_log2: u32,
}

/// Degree-2 univariate polynomial `h(X) = c0 + c1 X + c2 X^2` represented by `(h(0), h(1), h(2))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuadPoly {
    pub y0: Fp,
    pub y1: Fp,
    pub y2: Fp,
}

impl QuadPoly {
    pub fn eval(&self, x: Fp) -> Fp {
        // Lagrange interpolation through (0, y0), (1, y1), (2, y2):
        // L0(x) = (x - 1)(x - 2) / 2
        // L1(x) = -x(x - 2)
        // L2(x) = x(x - 1) / 2
        let two_inv = Fp::from_u64(2).inv();
        let xm1 = x - Fp::ONE;
        let xm2 = x - Fp::from_u64(2);
        let l0 = xm1 * xm2 * two_inv;
        let l1 = -(x * xm2);
        let l2 = x * xm1 * two_inv;
        self.y0 * l0 + self.y1 * l1 + self.y2 * l2
    }

    pub fn to_fp_array(&self) -> [Fp; 3] {
        [self.y0, self.y1, self.y2]
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryOpening {
    /// Initial index `mu in 0..(n_d / 2)` for `pi_d`.
    pub initial_mu: usize,
    /// For each round `step = 0..d` (corresponding to `i = d-1 downto 0`),
    /// the queried pair `(pi_{i+1}[mu], pi_{i+1}[mu + n_i])` and its Merkle opening.
    pub levels: Vec<LevelQuery>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelQuery {
    pub val_lo: Fp,
    pub val_hi: Fp,
    pub opening: PairOpening,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseFoldBatchProof {
    /// Sumcheck quadratic polynomials `h_d, h_{d-1}, ..., h_1` (`len = d`).
    pub sumcheck_polys: Vec<QuadPoly>,
    /// Intermediate Merkle roots for `pi_{d-1}, ..., pi_1` (`len = d.saturating_sub(1)`).
    pub round_roots: Vec<[u8; 32]>,
    /// Final constant codeword scalar `c_0` where `pi_0 = [c_0; c]`.
    pub final_scalar: Fp,
    /// `num_queries` independent IOPP query openings.
    pub queries: Vec<QueryOpening>,
}

impl BaseFoldBatchProof {
    pub fn serialized_size_bytes(&self) -> usize {
        let mut bytes = 0usize;
        bytes += 4 + self.sumcheck_polys.len() * 3 * 16;
        bytes += 4 + self.round_roots.len() * 32;
        bytes += 16; // final_scalar
        bytes += 4; // queries len
        for q in &self.queries {
            bytes += 8;
            for lv in &q.levels {
                bytes += 32; // val_lo, val_hi
                bytes += 4 + lv.opening.path_lo.len() * 32;
                bytes += 4 + lv.opening.path_hi.len() * 32;
            }
        }
        bytes
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalClaim {
    pub point: Vec<Fp>,
    pub value: Fp,
}

pub fn commit_multilinear(evals: &[Fp], blowup_log2: u32) -> (BaseFoldCommitment, BaseFoldProverData) {
    assert!(evals.len().is_power_of_two() && !evals.is_empty());
    assert!((1..=MAX_BLOWUP_LOG2).contains(&blowup_log2));
    let num_vars = evals.len().trailing_zeros();
    assert!(num_vars + blowup_log2 <= TWO_ADICITY);
    let mut coeffs = evals.to_vec();
    evals_to_monomial_coeffs(&mut coeffs);
    let codeword = rs_foldable_encode(&coeffs, blowup_log2);
    let tree = MerkleTree::from_fp_leaves(&codeword);
    let commitment = BaseFoldCommitment {
        root: tree.root(),
        num_vars,
        blowup_log2,
    };
    let data = BaseFoldProverData {
        evals: evals.to_vec(),
        coeffs,
        codeword,
        tree,
        num_vars,
        blowup_log2,
    };
    (commitment, data)
}

/// Prove a batch of multilinear evaluation claims `f(z_q) = y_q` (`q = 0..m`) on a
/// single committed polynomial `f` via BaseFold Protocol 4 with random linear combination
/// `E(b) = \sum_{q=0}^{m-1} \gamma^q eq(z_q, b)`.
pub fn prove_batch_eval(
    prover: &BaseFoldProverData,
    claims: &[EvalClaim],
    transcript: &mut Transcript,
    num_queries: usize,
) -> BaseFoldBatchProof {
    assert!(!claims.is_empty());
    assert!((1..=MAX_BLOWUP_LOG2).contains(&prover.blowup_log2));
    assert!(prover.num_vars + prover.blowup_log2 <= TWO_ADICITY);
    let d = prover.num_vars as usize;
    if d > 0 {
        assert!(num_queries >= MIN_IOPP_QUERIES);
    }
    let n_evals = 1usize << d;
    for cl in claims {
        assert_eq!(cl.point.len(), d);
    }

    transcript.absorb_bytes(b"basefold.root", &prover.tree.root());
    transcript.absorb_u64(b"basefold.num_vars", prover.num_vars as u64);
    transcript.absorb_u64(b"basefold.blowup_log2", prover.blowup_log2 as u64);
    transcript.absorb_u64(b"basefold.num_queries", num_queries as u64);
    transcript.absorb_u64(b"basefold.num_claims", claims.len() as u64);
    for cl in claims {
        transcript.absorb_fp_slice(b"basefold.claim.pt", &cl.point);
        transcript.absorb_fp(b"basefold.claim.val", cl.value);
    }

    // Batching scalar gamma combines multiple point claims into one linear weight table E[b].
    let gamma = transcript.squeeze_fp(b"basefold.batch_gamma");
    let mut f_tbl = prover.evals.clone();
    let mut e_tbl = vec![Fp::ZERO; n_evals];
    let mut gamma_pow = Fp::ONE;
    for cl in claims {
        let eq_q = build_eq_table(&cl.point);
        for b in 0..n_evals {
            e_tbl[b] += gamma_pow * eq_q[b];
        }
        gamma_pow *= gamma;
    }

    if d == 0 {
        let final_scalar = prover.coeffs[0];
        transcript.absorb_fp(b"basefold.final_scalar", final_scalar);
        return BaseFoldBatchProof {
            sumcheck_polys: Vec::new(),
            round_roots: Vec::new(),
            final_scalar,
            queries: Vec::new(),
        };
    }

    let two = Fp::from_u64(2);
    let two_inv = two.inv();

    let mut oracles: Vec<Vec<Fp>> = Vec::with_capacity(d + 1);
    let mut trees: Vec<MerkleTree> = Vec::with_capacity(d);
    oracles.push(prover.codeword.clone());
    trees.push(prover.tree.clone());

    let mut sumcheck_polys = Vec::with_capacity(d);
    let mut round_roots = Vec::with_capacity(d.saturating_sub(1));
    let mut final_scalar = Fp::ZERO;

    // Round 1 of Protocol 4: send h_d(X) = \sum_{b in {0,1}^{d-1}} f(b, X) E(b, X).
    let compute_quad = |f: &[Fp], e: &[Fp], half: usize| -> QuadPoly {
        let mut y0 = Fp::ZERO;
        let mut y1 = Fp::ZERO;
        let mut y2 = Fp::ZERO;
        for b in 0..half {
            let f0 = f[b];
            let f1 = f[b + half];
            let e0 = e[b];
            let e1 = e[b + half];
            y0 += f0 * e0;
            y1 += f1 * e1;
            let f2 = f1 + f1 - f0;
            let e2 = e1 + e1 - e0;
            y2 += f2 * e2;
        }
        QuadPoly { y0, y1, y2 }
    };

    let hd = compute_quad(&f_tbl, &e_tbl, 1usize << (d - 1));
    transcript.absorb_fp_slice(b"basefold.h", &hd.to_fp_array());
    sumcheck_polys.push(hd);

    for i in (0..d).rev() {
        let r_i = transcript.squeeze_fp(b"basefold.r");

        // Fold IOPP oracle pi_{i+1} -> pi_i of length n_i = c * 2^i:
        // pi_{i+1}[j]        = u[j] + omega_{i+1}^j * u'[j]
        // pi_{i+1}[j + n_i]  = u[j] - omega_{i+1}^j * u'[j]
        // => u[j] = (lo + hi)/2, u'[j] = (lo - hi) / (2 * omega_{i+1}^j)
        // => pi_i[j] = u[j] + r_i * u'[j].
        let prev_oracle = oracles.last().unwrap();
        let n_i = prev_oracle.len() / 2;
        let omega_next = Fp::root_of_unity(prover.blowup_log2 + (i as u32) + 1);
        let omega_inv = omega_next.inv();
        let mut twiddle_inv = Fp::ONE;
        let mut next_oracle = vec![Fp::ZERO; n_i];
        for j in 0..n_i {
            let lo = prev_oracle[j];
            let hi = prev_oracle[j + n_i];
            let u = (lo + hi) * two_inv;
            let u_prime = (lo - hi) * two_inv * twiddle_inv;
            next_oracle[j] = u + r_i * u_prime;
            twiddle_inv *= omega_inv;
        }

        // Bind MSB variable i of f_tbl and e_tbl to r_i.
        let half = 1usize << i;
        let one_minus_r = Fp::ONE - r_i;
        for b in 0..half {
            f_tbl[b] = f_tbl[b] * one_minus_r + f_tbl[b + half] * r_i;
            e_tbl[b] = e_tbl[b] * one_minus_r + e_tbl[b + half] * r_i;
        }
        f_tbl.truncate(half);
        e_tbl.truncate(half);

        if i > 0 {
            let tree_i = MerkleTree::from_fp_leaves(&next_oracle);
            let root_i = tree_i.root();
            transcript.absorb_bytes(b"basefold.round_root", &root_i);
            round_roots.push(root_i);
            trees.push(tree_i);
            oracles.push(next_oracle);

            let h_i = compute_quad(&f_tbl, &e_tbl, 1usize << (i - 1));
            transcript.absorb_fp_slice(b"basefold.h", &h_i.to_fp_array());
            sumcheck_polys.push(h_i);
        } else {
            final_scalar = next_oracle[0];
            for &entry in &next_oracle {
                debug_assert_eq!(entry, final_scalar);
            }
            transcript.absorb_fp(b"basefold.final_scalar", final_scalar);
            oracles.push(next_oracle);
        }
    }

    // IOPP.query repetitions
    let n_d_half = oracles[0].len() / 2;
    let mut queries = Vec::with_capacity(num_queries);
    for _ in 0..num_queries {
        let initial_mu = transcript.squeeze_pow2_index(b"basefold.query_mu", n_d_half);
        let mut mu = initial_mu;
        let mut levels = Vec::with_capacity(d);
        for step in 0..d {
            // step 0 queries pi_d (`oracles[0]`, `trees[0]`), ..., step d-1 queries pi_1.
            let oracle = &oracles[step];
            let tree = &trees[step];
            let n_i = oracle.len() / 2;
            let val_lo = oracle[mu];
            let val_hi = oracle[mu + n_i];
            let opening = tree.open_sibling_pair(mu);
            levels.push(LevelQuery {
                val_lo,
                val_hi,
                opening,
            });
            if step + 1 < d {
                let next_half = n_i / 2;
                if mu >= next_half {
                    mu -= next_half;
                }
            }
        }
        queries.push(QueryOpening { initial_mu, levels });
    }

    BaseFoldBatchProof {
        sumcheck_polys,
        round_roots,
        final_scalar,
        queries,
    }
}

pub fn verify_batch_eval(
    commitment: &BaseFoldCommitment,
    claims: &[EvalClaim],
    proof: &BaseFoldBatchProof,
    transcript: &mut Transcript,
    num_queries: usize,
) -> Result<(), &'static str> {
    if claims.is_empty() {
        return Err("empty BaseFold claims");
    }
    if !(1..=MAX_BLOWUP_LOG2).contains(&commitment.blowup_log2) {
        return Err("unsupported BaseFold blowup_log2");
    }
    if commitment
        .num_vars
        .checked_add(commitment.blowup_log2)
        .map_or(true, |s| s > TWO_ADICITY)
    {
        return Err("BaseFold domain exceeds field two-adicity");
    }
    let d = commitment.num_vars as usize;
    if d > 0 && num_queries < MIN_IOPP_QUERIES {
        return Err("BaseFold num_queries must be positive for d > 0");
    }
    for cl in claims {
        if cl.point.len() != d {
            return Err("claim point dimension mismatch");
        }
    }

    transcript.absorb_bytes(b"basefold.root", &commitment.root);
    transcript.absorb_u64(b"basefold.num_vars", commitment.num_vars as u64);
    transcript.absorb_u64(b"basefold.blowup_log2", commitment.blowup_log2 as u64);
    transcript.absorb_u64(b"basefold.num_queries", num_queries as u64);
    transcript.absorb_u64(b"basefold.num_claims", claims.len() as u64);
    for cl in claims {
        transcript.absorb_fp_slice(b"basefold.claim.pt", &cl.point);
        transcript.absorb_fp(b"basefold.claim.val", cl.value);
    }

    let gamma = transcript.squeeze_fp(b"basefold.batch_gamma");
    let mut batched_claim = Fp::ZERO;
    let mut gamma_pow = Fp::ONE;
    for cl in claims {
        batched_claim += gamma_pow * cl.value;
        gamma_pow *= gamma;
    }

    if d == 0 {
        if !proof.sumcheck_polys.is_empty()
            || !proof.round_roots.is_empty()
            || !proof.queries.is_empty()
        {
            return Err("unexpected non-empty d=0 proof");
        }
        transcript.absorb_fp(b"basefold.final_scalar", proof.final_scalar);
        let expected_root = constant_codeword_merkle_root(proof.final_scalar, commitment.blowup_log2);
        if expected_root != commitment.root {
            return Err("d=0 Merkle root mismatch against constant codeword");
        }
        for cl in claims {
            if cl.value != proof.final_scalar {
                return Err("d=0 claim value mismatch");
            }
        }
        return Ok(());
    }

    if proof.sumcheck_polys.len() != d
        || proof.round_roots.len() != d - 1
        || proof.queries.len() != num_queries
    {
        return Err("malformed BaseFold proof lengths");
    }

    // Check h_d(0) + h_d(1) == batched_claim
    let hd = &proof.sumcheck_polys[0];
    if hd.y0 + hd.y1 != batched_claim {
        return Err("BaseFold initial sumcheck check failed");
    }
    transcript.absorb_fp_slice(b"basefold.h", &hd.to_fp_array());

    // Collect folding challenges r_{d-1}, ..., r_0
    let mut r_vec = vec![Fp::ZERO; d];
    for step in 0..d {
        let i = d - 1 - step;
        let r_i = transcript.squeeze_fp(b"basefold.r");
        r_vec[i] = r_i;
        let prev_eval = proof.sumcheck_polys[step].eval(r_i);

        if i > 0 {
            transcript.absorb_bytes(b"basefold.round_root", &proof.round_roots[step]);
            let next_h = &proof.sumcheck_polys[step + 1];
            if next_h.y0 + next_h.y1 != prev_eval {
                return Err("BaseFold round sumcheck consistency failed");
            }
            transcript.absorb_fp_slice(b"basefold.h", &next_h.to_fp_array());
        } else {
            transcript.absorb_fp(b"basefold.final_scalar", proof.final_scalar);
            // Final consistency: h_1(r_0) == final_scalar * E(r_0, ..., r_{d-1})
            let mut e_at_r = Fp::ZERO;
            let mut gp = Fp::ONE;
            for cl in claims {
                e_at_r += gp * eval_eq(&cl.point, &r_vec);
                gp *= gamma;
            }
            if proof.final_scalar * e_at_r != prev_eval {
                return Err("BaseFold final sumcheck-to-IOPP binding failed");
            }
        }
    }

    // Verify all `num_queries` IOPP folding query chains
    let c = 1usize << commitment.blowup_log2;
    let n_d = c << d;
    let n_d_half = n_d / 2;
    let two_inv = Fp::from_u64(2).inv();

    for q in &proof.queries {
        let expected_mu = transcript.squeeze_pow2_index(b"basefold.query_mu", n_d_half);
        if q.initial_mu != expected_mu || q.levels.len() != d {
            return Err("BaseFold query index mismatch");
        }
        let mut mu = expected_mu;
        for step in 0..d {
            let i = d - 1 - step;
            let n_cur = c << (i + 1);
            let n_i = n_cur / 2;
            let root = if step == 0 {
                &commitment.root
            } else {
                &proof.round_roots[step - 1]
            };
            let lv = &q.levels[step];
            if !verify_merkle_path(root, mu, lv.val_lo, &lv.opening.path_lo, n_cur) {
                return Err("BaseFold Merkle lo path invalid");
            }
            if !verify_merkle_path(root, mu + n_i, lv.val_hi, &lv.opening.path_hi, n_cur) {
                return Err("BaseFold Merkle hi path invalid");
            }

            // Compute folded value p(r_i) at index mu
            let omega_next = Fp::root_of_unity(commitment.blowup_log2 + (i as u32) + 1);
            let twiddle = omega_next.pow(mu as u128);
            let u = (lv.val_lo + lv.val_hi) * two_inv;
            let u_prime = (lv.val_lo - lv.val_hi) * (Fp::from_u64(2) * twiddle).inv();
            let folded = u + r_vec[i] * u_prime;

            if i > 0 {
                let next_half = n_i / 2;
                let next_lv = &q.levels[step + 1];
                let expected_child = if mu < next_half {
                    next_lv.val_lo
                } else {
                    next_lv.val_hi
                };
                if folded != expected_child {
                    return Err("BaseFold IOPP fold consistency failed");
                }
                if mu >= next_half {
                    mu -= next_half;
                }
            } else if folded != proof.final_scalar {
                return Err("BaseFold final codeword check failed");
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::eval_mle;

    #[test]
    fn basefold_batch_eval_and_rejection_paths() {
        let evals: Vec<Fp> = (0..64)
            .map(|i| Fp::from_i64(7 * i * i - 19 * i + 3))
            .collect();
        let (comm, prover) = commit_multilinear(&evals, 3); // blowup c = 8

        let pt1 = vec![
            Fp::from_u64(11),
            Fp::from_i64(-23),
            Fp::from_u64(45),
            Fp::from_u64(67),
            Fp::from_i64(-89),
            Fp::from_u64(101),
        ];
        let pt2 = vec![
            Fp::from_u64(999),
            Fp::from_u64(888),
            Fp::from_i64(-777),
            Fp::from_u64(666),
            Fp::from_u64(555),
            Fp::from_i64(-444),
        ];
        let claims = vec![
            EvalClaim {
                value: eval_mle(&evals, &pt1),
                point: pt1,
            },
            EvalClaim {
                value: eval_mle(&evals, &pt2),
                point: pt2,
            },
        ];

        let mut tp = Transcript::new(b"test.pcs");
        let proof = prove_batch_eval(&prover, &claims, &mut tp, 24);

        let mut tv = Transcript::new(b"test.pcs");
        verify_batch_eval(&comm, &claims, &proof, &mut tv, 24).expect("valid proof must verify");

        // Rejection 1: wrong claimed evaluation
        let mut bad_claims = claims.clone();
        bad_claims[1].value += Fp::ONE;
        let mut tv1 = Transcript::new(b"test.pcs");
        assert!(verify_batch_eval(&comm, &bad_claims, &proof, &mut tv1, 24).is_err());

        // Rejection 2: tampered leaf value in query
        let mut bad_proof = proof.clone();
        bad_proof.queries[0].levels[0].val_lo += Fp::ONE;
        let mut tv2 = Transcript::new(b"test.pcs");
        assert!(verify_batch_eval(&comm, &claims, &bad_proof, &mut tv2, 24).is_err());

        // Rejection 3: tampered final scalar
        let mut bad_proof2 = proof.clone();
        bad_proof2.final_scalar += Fp::ONE;
        let mut tv3 = Transcript::new(b"test.pcs");
        assert!(verify_batch_eval(&comm, &claims, &bad_proof2, &mut tv3, 24).is_err());

        // Rejection 4: zero queries must be rejected for d > 0
        let mut tv4 = Transcript::new(b"test.pcs");
        assert!(verify_batch_eval(&comm, &claims, &proof, &mut tv4, 0).is_err());

        // Rejection 5: oversized Merkle path length must not shift-overflow
        let huge_path = vec![[0u8; 32]; 100];
        assert!(!verify_merkle_path(&comm.root, 0, Fp::ZERO, &huge_path, 512));

        // d = 0 constant commitment: valid opening passes, forged scalar against honest root fails!
        let c0_evals = vec![Fp::from_u64(4242)];
        let (comm0, prov0) = commit_multilinear(&c0_evals, 3);
        let claims0 = vec![EvalClaim {
            point: vec![],
            value: Fp::from_u64(4242),
        }];
        let mut tp0 = Transcript::new(b"test.d0");
        let pf0 = prove_batch_eval(&prov0, &claims0, &mut tp0, 0);
        let mut tv0 = Transcript::new(b"test.d0");
        verify_batch_eval(&comm0, &claims0, &pf0, &mut tv0, 0).expect("d=0 honest opening");

        let forged_claims0 = vec![EvalClaim {
            point: vec![],
            value: Fp::from_u64(9999),
        }];
        let mut forged_pf0 = pf0.clone();
        forged_pf0.final_scalar = Fp::from_u64(9999);
        let mut tv0_bad = Transcript::new(b"test.d0");
        assert!(
            verify_batch_eval(&comm0, &forged_claims0, &forged_pf0, &mut tv0_bad, 0).is_err(),
            "d=0 forged scalar must fail Merkle root check"
        );
    }
}
