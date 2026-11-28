//! Exact arithmetic over the 126-bit 2^32-adic prime field
//! `p = (2^94 - 42) * 2^32 + 1 = 85070591730234615865843651677553426433`.
//!
//! Because `2^126 ≡ 42 * 2^32 - 1 (mod p)` with `δ = 42 * 2^32 - 1 < 2^38`,
//! reduction of a 252-bit product uses two shift-and-multiply folds with zero
//! hardware divisions.

use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

pub const MODULUS: u128 = ((1u128 << 94) - 42) * (1u128 << 32) + 1;
/// `δ = 2^126 - p = 42 * 2^32 - 1 = 180_388_626_431`.
const DELTA_126: u128 = 42 * (1u128 << 32) - 1;
const MASK_126: u128 = (1u128 << 126) - 1;

/// Multiplicative generator `g = 3` and primitive `2^32`-th root of unity
/// `ω_32 = 3^((p - 1) / 2^32) mod p`.
pub const GENERATOR: u128 = 3;
pub const OMEGA_32: u128 = 15_474_958_529_762_677_062_576_041_316_743_533_903;
pub const TWO_ADICITY: u32 = 32;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct Fp(u128);

#[inline]
fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let a_lo = a as u64 as u128;
    let a_hi = a >> 64;
    let b_lo = b as u64 as u128;
    let b_hi = b >> 64;

    let ll = a_lo * b_lo;
    let lh = a_lo * b_hi;
    let hl = a_hi * b_lo;
    let hh = a_hi * b_hi;

    let mid1 = (ll >> 64) + (lh & 0xffff_ffff_ffff_ffff) + (hl & 0xffff_ffff_ffff_ffff);
    let lo = (ll & 0xffff_ffff_ffff_ffff) | (mid1 << 64);
    let hi = hh + (lh >> 64) + (hl >> 64) + (mid1 >> 64);
    (lo, hi)
}

#[inline]
fn reduce_u256(lo: u128, hi: u128) -> u128 {
    // Split 256-bit (lo + 2^128 * hi) into base-2^126 limbs:
    // lo + 2^128 * hi = c0 + 2^126 * c1 + 2^252 * c2, where
    // c0 < 2^126, c1 < 2^126, c2 < 16.
    let c0 = lo & MASK_126;
    let c1 = ((lo >> 126) | (hi << 2)) & MASK_126;
    let c2 = hi >> 124; // 0..15

    // Fold c2 * 2^252 ≡ c2 * δ^2 (mod p). Since δ < 2^38 and c2 < 16, c2 * δ^2 < 2^80.
    let fold2 = c2 * DELTA_126 * DELTA_126;

    // Fold c1 * 2^126 ≡ c1 * δ (mod p). Since c1 < 2^126 and δ < 2^38, product < 2^164.
    let (p1_lo, p1_hi) = mul_u128_wide(c1, DELTA_126);
    let d0 = p1_lo & MASK_126;
    let d1 = (p1_lo >> 126) | (p1_hi << 2); // < 2^38
    let fold1 = d1 * DELTA_126; // < 2^76

    // Sum c0 + d0 + fold1 + fold2 < 2^126 + 2^126 + 2^76 + 2^80 < 2^127 + 2^81 < u128::MAX.
    let mut s = c0 + d0 + fold1 + fold2;
    if s >= 2 * MODULUS {
        s -= 2 * MODULUS;
    }
    if s >= MODULUS {
        s -= MODULUS;
    }
    s
}

impl Fp {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    /// Raw canonical representative in `0..MODULUS`.
    #[inline]
    pub const fn raw(self) -> u128 {
        self.0
    }

    /// Checked canonical constructor rejecting any integer `>= MODULUS`.
    #[inline]
    pub fn from_canonical(v: u128) -> Result<Self, &'static str> {
        if v >= MODULUS {
            return Err("non-canonical Fp element");
        }
        Ok(Self(v))
    }

    /// Panicking canonical constructor for compile-time or invariant-checked constants.
    #[inline]
    pub const fn new_canonical(v: u128) -> Self {
        assert!(v < MODULUS, "Fp::new_canonical out of range");
        Self(v)
    }

    #[inline]
    pub fn from_u128(v: u128) -> Self {
        Self(v % MODULUS)
    }

    #[inline]
    pub fn from_u64(v: u64) -> Self {
        Self(v as u128)
    }

    #[inline]
    pub fn from_i64(v: i64) -> Self {
        if v >= 0 {
            Self(v as u128)
        } else {
            let mag = v.unsigned_abs() as u128;
            Self(MODULUS - mag)
        }
    }

    #[inline]
    pub fn from_i128(v: i128) -> Self {
        if v >= 0 {
            Self((v as u128) % MODULUS)
        } else {
            let mag = v.unsigned_abs() % MODULUS;
            if mag == 0 {
                Self::ZERO
            } else {
                Self(MODULUS - mag)
            }
        }
    }

    #[inline]
    pub fn to_signed_i128(self) -> i128 {
        if self.0 <= MODULUS / 2 {
            self.0 as i128
        } else {
            -((MODULUS - self.0) as i128)
        }
    }

    #[inline]
    pub fn from_u256_le(lo: u128, hi: u128) -> Self {
        Self(reduce_u256(lo, hi))
    }

    #[inline]
    pub fn to_le_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    pub fn from_le_bytes(bytes: [u8; 16]) -> Result<Self, &'static str> {
        let v = u128::from_le_bytes(bytes);
        if v >= MODULUS {
            return Err("non-canonical Fp element");
        }
        Ok(Self(v))
    }

    pub fn pow(self, mut exp: u128) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        while exp > 0 {
            if exp & 1 == 1 {
                acc *= base;
            }
            exp >>= 1;
            if exp > 0 {
                base = base * base;
            }
        }
        acc
    }

    pub fn checked_inv(self) -> Option<Self> {
        if self.0 == 0 {
            None
        } else {
            Some(self.pow(MODULUS - 2))
        }
    }

    pub fn inv(self) -> Self {
        self.checked_inv().expect("division by zero in Fp")
    }

    /// Primitive `2^log2_n`-th root of unity in `F_p` (`log2_n <= 32`).
    pub fn root_of_unity(log2_n: u32) -> Self {
        assert!(log2_n <= TWO_ADICITY);
        let mut w = Self(OMEGA_32);
        for _ in log2_n..TWO_ADICITY {
            w = w * w;
        }
        w
    }
}

impl Add for Fp {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let s = self.0 + rhs.0; // < 2 * MODULUS < 2^127
        Self(if s >= MODULUS { s - MODULUS } else { s })
    }
}

impl AddAssign for Fp {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Fp {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        if self.0 >= rhs.0 {
            Self(self.0 - rhs.0)
        } else {
            Self(MODULUS - (rhs.0 - self.0))
        }
    }
}

impl SubAssign for Fp {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Neg for Fp {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        if self.0 == 0 {
            Self::ZERO
        } else {
            Self(MODULUS - self.0)
        }
    }
}

impl Mul for Fp {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let (lo, hi) = mul_u128_wide(self.0, rhs.0);
        Self(reduce_u256(lo, hi))
    }
}

impl MulAssign for Fp {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

/// Checked Montgomery batch inversion in `3(n - 1)` multiplications and 1 inversion.
/// Returns `Err` without panicking if any input element is zero.
pub fn try_batch_invert(vals: &mut [Fp]) -> Result<(), &'static str> {
    let n = vals.len();
    if n == 0 {
        return Ok(());
    }
    let mut prefix = Vec::with_capacity(n);
    let mut acc = Fp::ONE;
    for &v in vals.iter() {
        if v == Fp::ZERO {
            return Err("zero denominator in batch_invert");
        }
        prefix.push(acc);
        acc *= v;
    }
    let mut inv_acc = acc.checked_inv().ok_or("zero product in batch_invert")?;
    for i in (0..n).rev() {
        let orig = vals[i];
        vals[i] = prefix[i] * inv_acc;
        inv_acc *= orig;
    }
    Ok(())
}

/// Montgomery's batch inversion in `3(n - 1)` multiplications and 1 inversion.
pub fn batch_invert(vals: &mut [Fp]) {
    try_batch_invert(vals).expect("zero in batch_invert");
}

/// Evaluate `\widetilde{[0 <= x < bound]}(r_0, ..., r_{k-1})` in `O(k)` field operations,
/// where `r_0` is the LSB and `r_{k-1}` is the MSB (`bound <= 2^k`).
pub fn eval_lt_bound_mle(r: &[Fp], bound: usize) -> Fp {
    let k = r.len();
    assert!(k < usize::BITS as usize);
    let cap = 1usize << k;
    assert!(bound <= cap);
    if bound == cap {
        return Fp::ONE;
    }
    if bound == 0 {
        return Fp::ZERO;
    }
    // Walk from MSB down to LSB maintaining `prefix_eq = \prod_{q > m} eq(r_q, (bound >> q) & 1)`.
    let mut prefix_eq = Fp::ONE;
    let mut acc = Fp::ZERO;
    for m in (0..k).rev() {
        let bit = (bound >> m) & 1;
        if bit == 1 {
            acc += prefix_eq * (Fp::ONE - r[m]);
            prefix_eq *= r[m];
        } else {
            prefix_eq *= Fp::ONE - r[m];
        }
    }
    acc
}

/// Evaluate the exact multilinear extension of the causal lower-triangular mask
/// `M(j, t) = [0 <= j <= t < seq_len_t]` at `(r_j, r_t)` (`r_j.len() == r_t.len() == k`,
/// `seq_len_t <= 2^k`) in `O(k)` field operations via a 4-state MSB-to-LSB bit automaton.
pub fn eval_causal_mask_mle(r_j: &[Fp], r_t: &[Fp], seq_len_t: usize) -> Fp {
    let k = r_j.len();
    assert_eq!(r_t.len(), k);
    let cap = 1usize << k;
    assert!(seq_len_t <= cap);
    if seq_len_t == 0 {
        return Fp::ZERO;
    }
    // Automaton states over prefix bits `k-1 .. m`:
    //   s_eq_eq: j_pref == t_pref AND t_pref == T_pref  (only exists when T < 2^k)
    //   s_lt_eq: j_pref <  t_pref AND t_pref == T_pref
    //   s_eq_lt: j_pref == t_pref AND t_pref <  T_pref
    //   s_lt_lt: j_pref <  t_pref AND t_pref <  T_pref
    let (mut s_eq_eq, mut s_lt_eq, mut s_eq_lt, mut s_lt_lt) = if seq_len_t == cap {
        (Fp::ZERO, Fp::ZERO, Fp::ONE, Fp::ZERO)
    } else {
        (Fp::ONE, Fp::ZERO, Fp::ZERO, Fp::ZERO)
    };

    for m in (0..k).rev() {
        let rj1 = r_j[m];
        let rj0 = Fp::ONE - rj1;
        let rt1 = r_t[m];
        let rt0 = Fp::ONE - rt1;

        let w00 = rj0 * rt0;
        let w01 = rj0 * rt1;
        let w11 = rj1 * rt1;
        let w_eq = w00 + w11; // b_j == b_t
        let w_any = Fp::ONE;  // sum_{b_j, b_t in {0,1}} w_{b_j, b_t} == (rj0+rj1)(rt0+rt1) == 1

        let t_bit = if seq_len_t == cap { 0 } else { (seq_len_t >> m) & 1 };

        let (mut n_eq_eq, mut n_lt_eq, mut n_eq_lt, mut n_lt_lt) =
            (Fp::ZERO, Fp::ZERO, Fp::ZERO, Fp::ZERO);

        // Transitions from `t_pref < T_pref` (`s_eq_lt`, `s_lt_lt`): `t` stays `< T` for any `b_t`.
        n_eq_lt += s_eq_lt * w_eq;
        n_lt_lt += s_eq_lt * w01 + s_lt_lt * w_any;

        // Transitions from `t_pref == T_pref` (`s_eq_eq`, `s_lt_eq`):
        if seq_len_t < cap {
            if t_bit == 1 {
                // b_t == 0 moves to `t < T`; b_t == 1 stays at `t == T`.
                // When b_t == 0: from s_eq_eq, only b_j == 0 keeps j <= t (gives j == t, i.e. w00);
                // from s_lt_eq, either b_j in {0, 1} keeps j < t (weight (rj0 + rj1) * rt0 == rt0).
                n_eq_lt += s_eq_eq * w00;
                n_lt_lt += s_lt_eq * rt0;
                // When b_t == 1: from s_eq_eq, b_j == 0 -> lt_eq (w01), b_j == 1 -> eq_eq (w11);
                // from s_lt_eq, either b_j -> lt_eq (rt1).
                n_eq_eq += s_eq_eq * w11;
                n_lt_eq += s_eq_eq * w01 + s_lt_eq * rt1;
            } else {
                // t_bit == 0: b_t == 1 exceeds T (rejected); b_t == 0 stays at `t == T`.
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

/// Evaluate `eq(r, x) = \prod_{j=0}^{d-1} (r_j x_j + (1 - r_j)(1 - x_j))`.
/// Convention: `r[0]` corresponds to the least-significant bit of hypercube index `b`,
/// and `r[d - 1]` corresponds to the most-significant bit `b >> (d - 1)`.
pub fn eval_eq(r: &[Fp], x: &[Fp]) -> Fp {
    assert_eq!(r.len(), x.len());
    let mut acc = Fp::ONE;
    for (&rj, &xj) in r.iter().zip(x.iter()) {
        // r_j x_j + (1 - r_j)(1 - x_j) = 1 - r_j - x_j + 2 r_j x_j
        let prod = rj * xj;
        acc *= Fp::ONE - rj - xj + prod + prod;
    }
    acc
}

/// Build table `E[b] = eq(r, bit(b))` for `b in 0..2^d` in `O(2^d)` field muls
/// (Vu et al. 2013 Lemma 3). `r[0]` is LSB, `r[d - 1]` is MSB.
pub fn build_eq_table(r: &[Fp]) -> Vec<Fp> {
    let d = r.len();
    let mut tbl = vec![Fp::ZERO; 1usize << d];
    tbl[0] = Fp::ONE;
    for (j, &rj) in r.iter().enumerate() {
        let half = 1usize << j;
        let one_minus_r = Fp::ONE - rj;
        for b in 0..half {
            let v = tbl[b];
            tbl[b] = v * one_minus_r;
            tbl[b + half] = v * rj;
        }
    }
    tbl
}

/// Evaluate the multilinear extension `\tilde{f}(r)` given evaluations on `{0, 1}^d`.
pub fn eval_mle(evals: &[Fp], r: &[Fp]) -> Fp {
    assert_eq!(evals.len(), 1usize << r.len());
    let eq = build_eq_table(r);
    let mut acc = Fp::ZERO;
    for (&v, &e) in evals.iter().zip(eq.iter()) {
        acc += v * e;
    }
    acc
}

/// In-place Zeta/Möbius transform converting Lagrange hypercube evaluations `f(b)`
/// (`b in 0..2^d`, LSB = variable `X_0`, MSB = variable `X_{d-1}`) into multilinear
/// monomial coefficients `c[b]` such that:
/// `f(X_0, ..., X_{d-1}) = \sum_{b=0}^{2^d - 1} c[b] \prod_{j=0}^{d-1} X_j^{(b >> j) & 1}`.
pub fn evals_to_monomial_coeffs(a: &mut [Fp]) {
    let n = a.len();
    assert!(n.is_power_of_two());
    let d = n.trailing_zeros() as usize;
    for j in 0..d {
        let step = 1usize << j;
        for base in (0..n).step_by(step * 2) {
            for k in 0..step {
                let u = a[base + k];
                let v = a[base + k + step];
                a[base + k + step] = v - u;
            }
        }
    }
}

/// Inverse transform from multilinear monomial coefficients back to `{0, 1}^d` evaluations.
pub fn monomial_coeffs_to_evals(a: &mut [Fp]) {
    let n = a.len();
    assert!(n.is_power_of_two());
    let d = n.trailing_zeros() as usize;
    for j in 0..d {
        let step = 1usize << j;
        for base in (0..n).step_by(step * 2) {
            for k in 0..step {
                let u = a[base + k];
                let v = a[base + k + step];
                a[base + k + step] = u + v;
            }
        }
    }
}

/// Evaluate a multilinear polynomial directly from its monomial coefficients `c` at `z`.
pub fn eval_monomial_coeffs(coeffs: &[Fp], z: &[Fp]) -> Fp {
    let d = z.len();
    assert_eq!(coeffs.len(), 1usize << d);
    let mut cur = coeffs.to_vec();
    for i in (0..d).rev() {
        let half = 1usize << i;
        let zi = z[i];
        for j in 0..half {
            cur[j] = cur[j] + zi * cur[j + half];
        }
        cur.truncate(half);
    }
    cur[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_identities_and_root_of_unity() {
        let a = Fp(MODULUS - 7);
        let b = Fp(MODULUS - 13);
        // (-7) * (-13) = +91
        assert_eq!(a * b, Fp::from_u64(91));
        assert_eq!(a + b, Fp(MODULUS - 20));
        assert_eq!(a * a.inv(), Fp::ONE);

        let w32 = Fp(OMEGA_32);
        assert_eq!(w32.pow(1u128 << 31), -Fp::ONE);
        assert_eq!(w32.pow(1u128 << 32), Fp::ONE);

        let mut xs = vec![Fp::from_u64(17), Fp::from_i64(-999), Fp(MODULUS - 1)];
        let orig = xs.clone();
        batch_invert(&mut xs);
        for (x, inv) in orig.iter().zip(xs.iter()) {
            assert_eq!(*x * *inv, Fp::ONE);
        }
    }

    #[test]
    fn mobius_matches_mle() {
        let evals: Vec<Fp> = (0..16).map(|i| Fp::from_i64(i * i - 3 * i + 5)).collect();
        let mut coeffs = evals.clone();
        evals_to_monomial_coeffs(&mut coeffs);

        let z = [
            Fp::from_u64(12345),
            Fp::from_i64(-6789),
            Fp::from_u64(999_999),
            Fp(MODULUS - 42),
        ];
        assert_eq!(eval_mle(&evals, &z), eval_monomial_coeffs(&coeffs, &z));

        let mut roundtrip = coeffs;
        monomial_coeffs_to_evals(&mut roundtrip);
        assert_eq!(roundtrip, evals);
    }

    #[test]
    fn canonical_bounds_and_mask_mles_exact() {
        assert!(Fp::from_canonical(MODULUS).is_err());
        assert!(Fp::from_canonical(u128::MAX).is_err());
        assert_eq!(Fp::from_canonical(MODULUS - 1).unwrap().raw(), MODULUS - 1);
        assert!(Fp::ZERO.checked_inv().is_none());

        // Check `eval_lt_bound_mle` and `eval_causal_mask_mle` against brute-force `eval_mle`.
        let k = 4usize;
        let n = 1usize << k;
        let r_j = vec![
            Fp::from_u64(17),
            Fp::from_i64(-43),
            Fp::from_u64(901),
            Fp::from_i64(-777),
        ];
        let r_t = vec![
            Fp::from_i64(-12),
            Fp::from_u64(88),
            Fp::from_u64(654),
            Fp::from_i64(-321),
        ];
        let mut r_jt = r_j.clone();
        r_jt.extend_from_slice(&r_t);

        for bound in [0usize, 1, 5, 8, 13, 16] {
            let tbl: Vec<Fp> = (0..n)
                .map(|x| if x < bound { Fp::ONE } else { Fp::ZERO })
                .collect();
            assert_eq!(eval_lt_bound_mle(&r_j, bound), eval_mle(&tbl, &r_j));

            let mut causal = vec![Fp::ZERO; n * n];
            for t in 0..n {
                for j in 0..n {
                    if j <= t && t < bound {
                        causal[t * n + j] = Fp::ONE;
                    }
                }
            }
            assert_eq!(
                eval_causal_mask_mle(&r_j, &r_t, bound),
                eval_mle(&causal, &r_jt),
                "causal mask MLE mismatch at bound={}",
                bound
            );
        }
    }
}
