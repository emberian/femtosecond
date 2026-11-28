//! The paper field: integers modulo p = 700001 and its quadratic and cubic
//! extensions. p - 1 = 7 * 10^5, so the field holds roots of unity of every
//! order dividing 10^5; decimal digits of an integer can be read off them.
use std::cell::Cell;
use std::fmt::Debug;

pub const P: u32 = 700_001;
/// A generator of the multiplicative group modulo P.
pub const GEN: u32 = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash, PartialOrd, Ord)]
pub struct Fp(pub u32);

impl Fp {
    pub const ZERO: Fp = Fp(0);
    pub const ONE: Fp = Fp(1);
    pub fn new(v: i64) -> Self {
        Fp(v.rem_euclid(P as i64) as u32)
    }
    pub fn pow(self, mut e: u64) -> Self {
        let mut b = self;
        let mut r = Fp::ONE;
        while e > 0 {
            if e & 1 == 1 {
                r = Fld::mul(r, b);
            }
            b = Fld::mul(b, b);
            e >>= 1;
        }
        r
    }
    pub fn inv(self) -> Self {
        assert!(self.0 != 0, "inverse of zero");
        self.pow(P as u64 - 2)
    }
    /// The representative in (-P/2, P/2].
    pub fn signed(self) -> i64 {
        if self.0 > P / 2 {
            self.0 as i64 - P as i64
        } else {
            self.0 as i64
        }
    }
}

/// Field operations as methods, so that the verifier can run over a counting wrapper.
pub trait Fld: Copy + PartialEq + Debug + Send + Sync + 'static {
    const DEG: usize;
    fn zero() -> Self;
    fn one() -> Self;
    fn from_fp(c: Fp) -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn neg(self) -> Self;
    fn mul(self, o: Self) -> Self;
    /// Multiplication by a base-field constant.
    fn smul(self, c: Fp) -> Self;
    fn coords(self) -> Vec<Fp>;
    fn from_coords(c: &[Fp]) -> Self;
    fn is_zero(self) -> bool {
        self == Self::zero()
    }
}

impl Fld for Fp {
    const DEG: usize = 1;
    fn zero() -> Self {
        Fp(0)
    }
    fn one() -> Self {
        Fp(1)
    }
    fn from_fp(c: Fp) -> Self {
        c
    }
    fn add(self, o: Self) -> Self {
        let s = self.0 + o.0;
        Fp(if s >= P { s - P } else { s })
    }
    fn sub(self, o: Self) -> Self {
        Fp(if self.0 >= o.0 { self.0 - o.0 } else { self.0 + P - o.0 })
    }
    fn neg(self) -> Self {
        Fp(if self.0 == 0 { 0 } else { P - self.0 })
    }
    fn mul(self, o: Self) -> Self {
        Fp(((self.0 as u64 * o.0 as u64) % P as u64) as u32)
    }
    fn smul(self, c: Fp) -> Self {
        Fld::mul(self, c)
    }
    fn coords(self) -> Vec<Fp> {
        vec![self]
    }
    fn from_coords(c: &[Fp]) -> Self {
        c[0]
    }
}

/// F_p[X] / (X^2 - 3) for D = 2 and F_p[X] / (X^3 - X - 2) for D = 3. Both
/// moduli are irreducible over F_p (tests check this by exhaustion).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Ext<const D: usize>(pub [Fp; D]);

impl<const D: usize> Fld for Ext<D> {
    const DEG: usize = D;
    fn zero() -> Self {
        Ext([Fp(0); D])
    }
    fn one() -> Self {
        let mut a = [Fp(0); D];
        a[0] = Fp(1);
        Ext(a)
    }
    fn from_fp(c: Fp) -> Self {
        let mut a = [Fp(0); D];
        a[0] = c;
        Ext(a)
    }
    fn add(self, o: Self) -> Self {
        let mut a = self.0;
        for i in 0..D {
            a[i] = Fld::add(a[i], o.0[i]);
        }
        Ext(a)
    }
    fn sub(self, o: Self) -> Self {
        let mut a = self.0;
        for i in 0..D {
            a[i] = Fld::sub(a[i], o.0[i]);
        }
        Ext(a)
    }
    fn neg(self) -> Self {
        let mut a = self.0;
        for v in a.iter_mut() {
            *v = Fld::neg(*v);
        }
        Ext(a)
    }
    fn mul(self, o: Self) -> Self {
        let p = P as u64;
        let x = |i: usize| self.0[i].0 as u64;
        let y = |i: usize| o.0[i].0 as u64;
        let mut a = [Fp(0); D];
        match D {
            2 => {
                // (a0 + a1 X)(b0 + b1 X), X^2 = 3
                a[0] = Fp(((x(0) * y(0) % p + 3 * (x(1) * y(1) % p)) % p) as u32);
                a[1] = Fp(((x(0) * y(1) % p + x(1) * y(0) % p) % p) as u32);
            }
            3 => {
                // X^3 = X + 2, X^4 = X^2 + 2X
                let c0 = x(0) * y(0) % p;
                let c1 = (x(0) * y(1) % p + x(1) * y(0) % p) % p;
                let c2 = (x(0) * y(2) % p + x(1) * y(1) % p + x(2) * y(0) % p) % p;
                let c3 = (x(1) * y(2) % p + x(2) * y(1) % p) % p;
                let c4 = x(2) * y(2) % p;
                a[0] = Fp(((c0 + 2 * c3) % p) as u32);
                a[1] = Fp(((c1 + c3 + 2 * c4) % p) as u32);
                a[2] = Fp(((c2 + c4) % p) as u32);
            }
            _ => panic!("unsupported extension degree"),
        }
        Ext(a)
    }
    fn smul(self, c: Fp) -> Self {
        let mut a = self.0;
        for v in a.iter_mut() {
            *v = Fld::mul(*v, c);
        }
        Ext(a)
    }
    fn coords(self) -> Vec<Fp> {
        self.0.to_vec()
    }
    fn from_coords(c: &[Fp]) -> Self {
        let mut a = [Fp(0); D];
        a.copy_from_slice(&c[..D]);
        Ext(a)
    }
}

/// Counts of the verifier's arithmetic, in units of extension-field operations.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Ops {
    /// Extension element times extension element.
    pub mul: u64,
    /// Extension element times a general base-field constant.
    pub smul: u64,
    /// Extension element times a constant of magnitude 2..=12.
    pub small: u64,
    /// Additions and subtractions of extension elements.
    pub add: u64,
}
impl Ops {
    pub fn minus(self, o: Ops) -> Ops {
        Ops {
            mul: self.mul - o.mul,
            smul: self.smul - o.smul,
            small: self.small - o.small,
            add: self.add - o.add,
        }
    }
    pub fn plus(self, o: Ops) -> Ops {
        Ops {
            mul: self.mul + o.mul,
            smul: self.smul + o.smul,
            small: self.small + o.small,
            add: self.add + o.add,
        }
    }
}
thread_local! {
    static OPS: Cell<Ops> = const { Cell::new(Ops { mul: 0, smul: 0, small: 0, add: 0 }) };
}
pub fn ops_now() -> Ops {
    OPS.with(|c| c.get())
}
pub fn ops_reset() {
    OPS.with(|c| c.set(Ops::default()))
}
fn bump(f: impl FnOnce(&mut Ops)) {
    OPS.with(|c| {
        let mut o = c.get();
        f(&mut o);
        c.set(o)
    })
}

/// The verifier's field: every operation on it is tallied on this thread.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cv<E: Fld>(pub E);

impl<E: Fld> Fld for Cv<E> {
    const DEG: usize = E::DEG;
    fn zero() -> Self {
        Cv(E::zero())
    }
    fn one() -> Self {
        Cv(E::one())
    }
    fn from_fp(c: Fp) -> Self {
        Cv(E::from_fp(c))
    }
    fn add(self, o: Self) -> Self {
        bump(|c| c.add += 1);
        Cv(self.0.add(o.0))
    }
    fn sub(self, o: Self) -> Self {
        bump(|c| c.add += 1);
        Cv(self.0.sub(o.0))
    }
    fn neg(self) -> Self {
        Cv(self.0.neg())
    }
    fn mul(self, o: Self) -> Self {
        bump(|c| c.mul += 1);
        Cv(self.0.mul(o.0))
    }
    fn smul(self, k: Fp) -> Self {
        let m = k.signed().unsigned_abs();
        if m >= 2 {
            if m <= 12 {
                bump(|c| c.small += 1)
            } else {
                bump(|c| c.smul += 1)
            }
        }
        Cv(self.0.smul(k))
    }
    fn coords(self) -> Vec<Fp> {
        self.0.coords()
    }
    fn from_coords(c: &[Fp]) -> Self {
        Cv(E::from_coords(c))
    }
}

/// Roots of unity used to read decimal digits. `root(m, f)` has order
/// 2^(m+1) for family f = 0 and 5^(m+1) for family f = 1, and the towers are
/// consistent: root(m, f)^10 = root(m-1, f), root(0, 0) = -1, root(0, 1) = zeta
/// of order five. For m < 0 the root is one.
pub fn root(m: i32, f: usize) -> Fp {
    if m < 0 {
        return Fp::ONE;
    }
    let m = m as u32;
    assert!(m < 5 && f < 2);
    let g = Fp(GEN);
    let modinv = |a: u64, n: u64| -> u64 {
        // n is a prime power coprime to a
        let (mut t, mut nt, mut r, mut nr) = (0i64, 1i64, n as i64, (a % n) as i64);
        while nr != 0 {
            let q = r / nr;
            (t, nt) = (nt, t - q * nt);
            (r, nr) = (nr, r - q * nr);
        }
        t.rem_euclid(n as i64) as u64
    };
    if f == 0 {
        let eps = g.pow((P as u64 - 1) / 32);
        let w = modinv(5u64.pow(m), 2u64.pow(m + 1));
        eps.pow(2u64.pow(4 - m) * w)
    } else {
        let eta = g.pow((P as u64 - 1) / 3125);
        let u = modinv(2u64.pow(m), 5u64.pow(m + 1));
        eta.pow(5u64.pow(4 - m) * u)
    }
}
/// root(m, f)^e for a signed exponent.
pub fn rpow(m: i32, f: usize, e: i64) -> Fp {
    let r = root(m, f);
    if e >= 0 {
        r.pow(e as u64)
    } else {
        r.pow((-e) as u64).inv()
    }
}

/// The multilinear equality polynomial on two points.
pub fn eq_eval<F: Fld>(a: &[F], b: &[F]) -> F {
    assert_eq!(a.len(), b.len());
    let mut acc = F::one();
    for (&x, &y) in a.iter().zip(b) {
        // (1-x)(1-y) + xy = 1 - x - y + 2xy
        let xy = x.mul(y);
        let t = F::one().sub(x).sub(y).add(xy).add(xy);
        acc = acc.mul(t);
    }
    acc
}
/// All 2^n values eq(point, b), with bit 0 of the index for the first coordinate.
pub fn eq_table<F: Fld>(point: &[F]) -> Vec<F> {
    let mut t = vec![F::one()];
    for &x in point.iter().rev() {
        let mut n = Vec::with_capacity(t.len() * 2);
        for &v in &t {
            let hi = v.mul(x);
            n.push(v.sub(hi));
            n.push(hi);
        }
        t = n;
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prime_generator_and_irreducible_moduli() {
        let mut d = 2;
        while d * d <= P {
            assert!(P % d != 0);
            d += 1;
        }
        for q in [2u64, 5, 7] {
            assert!(Fp(GEN).pow((P as u64 - 1) / q) != Fp::ONE);
        }
        // X^2 - 3 and X^3 - X - 2 have no root in F_p.
        for x in 0..P as u64 {
            let p = P as u64;
            assert!(x * x % p != 3);
            assert!((x * x % p * x + 2 * p - x - 2) % p != 0);
        }
    }
    #[test]
    fn root_towers() {
        assert_eq!(root(0, 0), Fp(P - 1));
        assert!(root(0, 1) != Fp::ONE && root(0, 1).pow(5) == Fp::ONE);
        for f in 0..2 {
            for m in 1..5 {
                assert_eq!(root(m, f).pow(10), root(m - 1, f));
            }
        }
        assert!(root(4, 0).pow(16) != Fp::ONE && root(4, 0).pow(32) == Fp::ONE);
        assert!(root(4, 1).pow(625) != Fp::ONE && root(4, 1).pow(3125) == Fp::ONE);
    }
    #[test]
    fn extension_arithmetic() {
        let a = Ext::<2>([Fp(5), Fp(7)]);
        let b = Ext::<2>([Fp(11), Fp(13)]);
        assert_eq!(a.mul(b), Ext([Fp(55 + 3 * 91), Fp(65 + 77)]));
        let x = Ext::<3>([Fp(0), Fp(1), Fp(0)]);
        let x3 = x.mul(x).mul(x);
        assert_eq!(x3, Ext([Fp(2), Fp(1), Fp(0)]));
        let t = eq_table(&[Fp(3), Fp(10)]);
        for (i, v) in t.iter().enumerate() {
            let b = [Fp(i as u32 & 1), Fp(i as u32 >> 1)];
            assert_eq!(*v, eq_eval(&[Fp(3), Fp(10)], &b));
        }
    }
}
