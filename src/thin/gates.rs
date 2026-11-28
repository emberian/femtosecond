//! The gate formulas of the hand model's circuit, written once over `Alg`.
//!
//! An integer wire V is never bit-decomposed. Instead the circuit carries
//! characters of V: for each decimal place k, root(k, 0)^V (order 2^(k+1)) and
//! root(k, 1)^V (order 5^(k+1)). A sum of signed inputs becomes a product of
//! their characters; the units digit of V is read from the order-2 and order-5
//! characters by a degree-five polynomial; stripping that digit from the
//! higher characters exposes the next one. Rounding, clipping and comparison
//! are then small formulas on one-hot digits.
use super::engine::Alg;
use super::field::*;

/// A character family: (decimal place m, 0 for the 2-power tower or 1 for the 5-power tower).
pub type Fam = (i32, usize);

/// The families that determine `k` decimal digits, plus (if `parity`) the
/// parity of the next digit.
pub fn fams(k: i32, parity: bool) -> Vec<Fam> {
    let mut v = vec![];
    for m in 0..k {
        v.push((m, 0));
        v.push((m, 1));
    }
    if parity {
        v.push((k, 0));
    }
    v
}

fn minus(c: Fp) -> Fp {
    Fld::neg(c)
}

/// sum over x of coef(x) * oh[x]
pub fn form<A: Alg>(a: &mut A, oh: &[A::V], coef: impl Fn(usize) -> Fp) -> A::V {
    let t: Vec<(A::V, Fp)> = oh.iter().enumerate().map(|(x, &v)| (v, coef(x))).collect();
    a.lin(Fp::ZERO, &t)
}

/// The one-hot indicator of a decimal digit d from P = (-1)^d and Q = zeta^d.
pub fn onehot<A: Alg>(a: &mut A, p: A::V, q: A::V) -> [A::V; 10] {
    let q2 = a.mul(q, q);
    let q3 = a.mul(q2, q);
    let q4 = a.mul(q2, q2);
    let fifth = Fp(5).inv();
    let half = Fp(2).inv();
    let mut j = vec![];
    for rho in 0..5i64 {
        let z = |e: i64| rpow(0, 1, -rho * e).mul(fifth);
        j.push(a.lin(fifth, &[(q, z(1)), (q2, z(2)), (q3, z(3)), (q4, z(4))]));
    }
    let ev = a.lin(half, &[(p, half)]);
    let od = a.lin(half, &[(p, minus(half))]);
    std::array::from_fn(|x| a.mul(if x % 2 == 0 { ev } else { od }, j[x % 5]))
}

/// One digit level. `ys` holds the current characters of the families `fs`
/// (all with place >= i, in order); the first two are the digit's own pair.
/// `kappa` multiplies the incoming characters by constants (the offset).
/// Returns the digit's one-hot and the stripped characters of the higher families.
pub fn digit_level<A: Alg>(
    a: &mut A,
    fs: &[Fam],
    i: i32,
    ys: &[A::V],
    kappa: Option<&[Fp]>,
) -> ([A::V; 10], Vec<A::V>) {
    assert_eq!(fs.len(), ys.len());
    assert!(fs[0] == (i, 0) && fs[1] == (i, 1));
    let k = |j: usize| kappa.map(|k| k[j]).unwrap_or(Fp::ONE);
    let p = if k(0) == Fp::ONE { ys[0] } else { a.scale(ys[0], k(0)) };
    let q = if k(1) == Fp::ONE { ys[1] } else { a.scale(ys[1], k(1)) };
    let oh = onehot(a, p, q);
    let mut next = vec![];
    for (j, &(m, f)) in fs.iter().enumerate().skip(2) {
        let s = form(a, &oh, |x| rpow(m - i, f, -(x as i64)).mul(k(j)));
        next.push(a.mul(ys[j], s));
    }
    (oh, next)
}

/// Digits of w0 + c for a two-digit w0 = (wt, wu) and a carry c in {0, 1},
/// saturating 100 to 99.
pub fn sv_core<A: Alg>(a: &mut A, wt: &[A::V; 10], wu: &[A::V; 10], c: A::V) -> ([A::V; 10], [A::V; 10]) {
    let mut u = vec![];
    for x in 0..10 {
        let prev = wu[(x + 9) % 10];
        let d = a.sub(prev, wu[x]);
        let m = a.mul(c, d);
        u.push(a.add(wu[x], m));
    }
    let carry = a.mul(c, wu[9]);
    let mut t = vec![];
    for x in 0..10 {
        let m = if x == 0 {
            let m = a.mul(carry, wt[0]);
            a.sub(wt[0], m)
        } else {
            let d = a.sub(wt[x - 1], wt[x]);
            let m = a.mul(carry, d);
            a.add(wt[x], m)
        };
        t.push(m);
    }
    let w100 = a.mul(carry, wt[9]);
    t[9] = a.add(t[9], w100);
    u[0] = a.sub(u[0], w100);
    u[9] = a.add(u[9], w100);
    (std::array::from_fn(|x| t[x]), std::array::from_fn(|x| u[x]))
}

fn rev<V: Copy>(v: &[V; 10]) -> [V; 10] {
    std::array::from_fn(|x| v[9 - x])
}

/// What a four-digit level stack exports for "divide by ten, round half away
/// from zero, clip to +-99" on V' = V + 10^4 with digits d3 d2 d1 d0 and
/// h = [V >= 0].
#[derive(Clone, Copy)]
pub struct Rc1<V> {
    /// [d0 >= 5] and [d0 >= 6]
    pub c1: V,
    pub c0: V,
    pub oh1: [V; 10],
    pub oh2: [V; 10],
    /// [d3 = 0] and [d3 = 9]
    pub d30: V,
    pub d39: V,
    pub h: V,
}

/// Sign-magnitude decimal form of a value in [-99, 99]: sign flag and one-hot digits.
#[derive(Clone, Copy)]
pub struct Sv<V> {
    pub n: V,
    pub t: [V; 10],
    pub u: [V; 10],
}

/// clip(round(V / 10), -99, 99) as sign and digits.
pub fn rc1_sv<A: Alg>(a: &mut A, r: &Rc1<A::V>) -> Sv<A::V> {
    let ip = a.mul(r.h, r.d30);
    let hd = a.mul(r.h, r.d39);
    let im = a.sub(r.d39, hd);
    let (tp, up) = sv_core(a, &r.oh2, &r.oh1, r.c1);
    let nc0 = a.one_minus(r.c0);
    let (tn, un) = sv_core(a, &rev(&r.oh2), &rev(&r.oh1), nc0);
    let sat = a.lin(Fp::ONE, &[(ip, Fp(P - 1)), (im, Fp(P - 1))]);
    let mut t = vec![];
    let mut u = vec![];
    for x in 0..10 {
        for (o, p, n) in [(&mut t, &tp, &tn), (&mut u, &up, &un)] {
            let m1 = a.mul(ip, p[x]);
            let m2 = a.mul(im, n[x]);
            let s = if x == 9 { a.sum(&[m1, m2, sat]) } else { a.add(m1, m2) };
            o.push(s);
        }
    }
    Sv { n: a.one_minus(r.h), t: std::array::from_fn(|x| t[x]), u: std::array::from_fn(|x| u[x]) }
}

/// root(m, f)^(s * value) for a sign-magnitude value, for each family and both signs s = +1, -1.
pub fn chars_from_sv<A: Alg>(a: &mut A, sv: &Sv<A::V>, fs: &[Fam]) -> Vec<[A::V; 2]> {
    let mut out = vec![];
    for &(m, f) in fs {
        let mut prod = vec![];
        for s in [1i64, -1] {
            let fu = form(a, &sv.u, |x| rpow(m, f, s * x as i64));
            prod.push(if m >= 1 {
                let ft = form(a, &sv.t, |x| rpow(m - 1, f, s * x as i64));
                a.mul(ft, fu)
            } else {
                fu
            });
        }
        let plus = a.select(sv.n, prod[0], prod[1]);
        let minus = a.select(sv.n, prod[1], prod[0]);
        out.push([plus, minus]);
    }
    out
}

/// The signed value of a sign-magnitude wire.
pub fn sv_value<A: Alg>(a: &mut A, sv: &Sv<A::V>) -> A::V {
    let mut t: Vec<(A::V, Fp)> = vec![];
    for x in 1..10 {
        t.push((sv.t[x], Fp(10 * x as u32)));
        t.push((sv.u[x], Fp(x as u32)));
    }
    let mag = a.lin(Fp::ZERO, &t);
    let sign = a.lin(Fp::ONE, &[(sv.n, Fp(P - 2))]);
    a.mul(sign, mag)
}

/// Digits of clip(24 + p, 0, 99) from the sign and digits of p.
pub fn sv_gate_a<A: Alg>(a: &mut A, sv: &Sv<A::V>) -> ([A::V; 10], [A::V; 10]) {
    let (t, u) = (&sv.t, &sv.u);
    let lo = a.sum(&u[..6]);
    let hi = a.sum(&u[6..]);
    let lo4 = a.sum(&u[..5]);
    let hi5 = a.sum(&u[5..]);
    // p >= 0
    let t89 = a.add(t[8], t[9]);
    let t789 = a.add(t[7], t89);
    let s_lo = a.mul(lo, t89);
    let s_hi = a.mul(hi, t789);
    let st = a.add(s_lo, s_hi);
    let nst = a.one_minus(st);
    let mut tp = vec![];
    let mut up = vec![];
    let zero = a.konst(Fp::ZERO);
    for x in 0..10 {
        let a1 = if (2..=9).contains(&x) { a.mul(lo, t[x - 2]) } else { zero };
        let a2 = if (3..=9).contains(&x) { a.mul(hi, t[x - 3]) } else { zero };
        let mut s = a.add(a1, a2);
        if x == 9 {
            s = a.add(s, st);
        }
        tp.push(s);
        let sh = if x >= 4 { u[x - 4] } else { u[x + 6] };
        let mut v = a.mul(nst, sh);
        if x == 9 {
            v = a.add(v, st);
        }
        up.push(v);
    }
    // p < 0, magnitude m = 10 t + u: clip(24 - m, 0, 99)
    let t01 = a.add(t[0], t[1]);
    let t012 = a.add(t01, t[2]);
    let t3p = a.sum(&t[3..]);
    let tn2 = a.mul(t[0], lo4);
    let x1 = a.mul(t[0], hi5);
    let x2 = a.mul(t[1], lo4);
    let tn1 = a.add(x1, x2);
    let x3 = a.mul(t[1], hi5);
    let tn0 = a.sum(&[x3, t[2], t3p]);
    let x4 = a.mul(t[2], hi5);
    let z0 = a.add(x4, t3p);
    let mut tn = vec![zero; 10];
    tn[0] = tn0;
    tn[1] = tn1;
    tn[2] = tn2;
    let mut un = vec![];
    for x in 0..10 {
        let mut v = if x <= 4 { a.mul(t012, u[4 - x]) } else { a.mul(t01, u[14 - x]) };
        if x == 0 {
            v = a.add(v, z0);
        }
        un.push(v);
    }
    let ta: Vec<A::V> = (0..10).map(|x| a.select(sv.n, tp[x], tn[x])).collect();
    let ua: Vec<A::V> = (0..10).map(|x| a.select(sv.n, up[x], un[x])).collect();
    (std::array::from_fn(|x| ta[x]), std::array::from_fn(|x| ua[x]))
}

/// base^0 .. base^9
pub fn powers<A: Alg>(a: &mut A, base: A::V) -> [A::V; 10] {
    let mut p = vec![a.konst(Fp::ONE), base];
    for i in 2..10 {
        let v = a.mul(p[i - 1], base);
        p.push(v);
    }
    std::array::from_fn(|x| p[x])
}
/// sum over x of oh[x] * pw[x]: base^digit for a one-hot digit.
pub fn digit_pow<A: Alg>(a: &mut A, oh: &[A::V; 10], pw: &[A::V; 10]) -> A::V {
    let mut terms = vec![oh[0]];
    for x in 1..10 {
        terms.push(a.mul(oh[x], pw[x]));
    }
    a.sum(&terms)
}

/// Characters of clip(round(V / 10), -99, 99) directly, for families `fs` and
/// both signs; `center` subtracts one.
pub fn rc1_chars<A: Alg>(a: &mut A, r: &Rc1<A::V>, fs: &[Fam], center: bool) -> Vec<[A::V; 2]> {
    let ip = a.mul(r.h, r.d30);
    let hd = a.mul(r.h, r.d39);
    let im = a.sub(r.d39, hd);
    let sp = a.sub(r.h, ip);
    let sn = a.lin(Fp::ONE, &[(r.h, Fp(P - 1)), (im, Fp(P - 1))]);
    let ipc1 = a.mul(ip, r.c1);
    let imc0 = a.mul(im, r.c0);
    let x99 = a.mul(r.oh2[9], r.oh1[9]);
    let aa = a.mul(x99, ipc1);
    let x00 = a.mul(r.oh2[0], r.oh1[0]);
    let imn = a.sub(im, imc0);
    let bb = a.mul(x00, imn);
    let mut out = vec![];
    for &(m, f) in fs {
        let mut pair = vec![];
        for s in [1i64, -1] {
            let rho = rpow(m, f, s);
            let kap = rho.sub(Fp::ONE);
            let r100 = rpow(m, f, -100 * s);
            let fu = form(a, &r.oh1, |x| rpow(m, f, s * x as i64));
            let ff = if m >= 1 {
                let ft = form(a, &r.oh2, |x| rpow(m - 1, f, s * x as i64));
                a.mul(ft, fu)
            } else {
                fu
            };
            let br = a.lin(Fp::ZERO, &[(ip, Fp::ONE), (ipc1, kap), (im, r100), (imc0, r100.mul(kap))]);
            let main = a.mul(ff, br);
            let r99 = rpow(m, f, 99 * s);
            let rm99 = rpow(m, f, -99 * s);
            let c0 = if center { Fp(P - 1) } else { Fp::ZERO };
            pair.push(a.lin(
                c0,
                &[
                    (main, Fp::ONE),
                    (aa, r99.sub(rpow(m, f, 100 * s))),
                    (bb, rm99.sub(r100)),
                    (sp, r99),
                    (sn, rm99),
                ],
            ));
        }
        out.push([pair[0], pair[1]]);
    }
    out
}

/// What the mix digit stack exports: V' = M + 10^4, digits d3 d2 d1 d0, h = [M >= 0].
#[derive(Clone, Copy)]
pub struct MixIn<V> {
    /// [d0 = 0], [d1 = 5], [d1 >= 5], [d1 >= 6]
    pub z0: V,
    pub e5: V,
    pub g5: V,
    pub g6: V,
    pub oh2: [V; 10],
    pub oh3: [V; 10],
    pub h: V,
}
/// Characters of round(M / 100) (half away from zero) for both signs.
pub fn mix_chars<A: Alg>(a: &mut A, r: &MixIn<A::V>, fs: &[Fam]) -> Vec<[A::V; 2]> {
    // c1 = [d1 d0 >= 50], c0 = [d1 d0 >= 51]
    let ez = a.mul(r.e5, r.z0);
    let c0 = a.lin(Fp::ZERO, &[(r.g6, Fp::ONE), (r.e5, Fp::ONE), (ez, Fp(P - 1))]);
    let hc1 = a.mul(r.h, r.g5);
    let hc0 = a.mul(r.h, c0);
    let mut out = vec![];
    for &(m, f) in fs {
        let mut pair = vec![];
        for s in [1i64, -1] {
            let kap = rpow(m, f, s).sub(Fp::ONE);
            let r100 = rpow(m, f, -100 * s);
            let fu = form(a, &r.oh2, |x| rpow(m, f, s * x as i64));
            let ff = if m >= 1 {
                let ft = form(a, &r.oh3, |x| rpow(m - 1, f, s * x as i64));
                a.mul(ft, fu)
            } else {
                fu
            };
            // h (1 + c1 kap) + (1 - h) r100 (1 + c0 kap)
            let br = a.lin(
                r100,
                &[
                    (r.h, Fp::ONE.sub(r100)),
                    (hc1, kap),
                    (c0, r100.mul(kap)),
                    (hc0, minus(r100.mul(kap))),
                ],
            );
            pair.push(a.mul(ff, br));
        }
        out.push([pair[0], pair[1]]);
    }
    out
}

/// What the score digit stack exports: V' = D + 165000 - 100 lag with digits
/// d4..d0 and h5 = floor(V' / 10^5) in 0..=3 (given as a field value).
#[derive(Clone, Copy)]
pub struct PcIn<V> {
    /// [d0 = 0], [d1 = 5], [d1 >= 6]
    pub z0: V,
    pub e5: V,
    pub g6: V,
    pub oh2: [V; 10],
    pub oh3: [V; 10],
    /// [d4 = 6], [d4 >= 7]
    pub f6: V,
    pub g7: V,
    pub h5: V,
}
/// Digits of clip(50 + round(D / 100) - lag, 1, 99).
pub fn pc_digits<A: Alg>(a: &mut A, r: &PcIn<A::V>, lag: usize) -> ([A::V; 10], [A::V; 10]) {
    let half = Fp(2).inv();
    let sixth = Fp(6).inv();
    // [h5 = 1] = h (h-2)(h-3) / 2 and [h5 >= 2] = h (h-1)(7-2h) / 6 on {0,1,2,3}
    let hm1 = a.lin(Fp(P - 1), &[(r.h5, Fp::ONE)]);
    let hm2 = a.lin(Fp(P - 2), &[(r.h5, Fp::ONE)]);
    let hm3 = a.lin(Fp(P - 3), &[(r.h5, Fp::ONE)]);
    let x = a.mul(r.h5, hm2);
    let y = a.mul(x, hm3);
    let h1 = a.scale(y, half);
    let x = a.mul(r.h5, hm1);
    let l = a.lin(Fp(7).mul(sixth), &[(r.h5, minus(Fp(2).mul(sixth)))]);
    let hhi = a.mul(x, l);
    let inter = a.mul(h1, r.f6);
    let x = a.mul(h1, r.g7);
    let top = a.add(hhi, x);
    let bot = a.lin(Fp::ONE, &[(inter, Fp(P - 1)), (top, Fp(P - 1))]);
    // rounding carry: remainder r = d1 d0; c = [r >= 51] + [r = 50] [D >= 0]
    let r50 = a.mul(r.e5, r.z0);
    let r51 = a.lin(Fp::ZERO, &[(r.g6, Fp::ONE), (r.e5, Fp::ONE), (r50, Fp(P - 1))]);
    let ge5 = a.sum(&r.oh3[5..]);
    let thr = a.sum(&r.oh2[10 - lag..]);
    let x = a.mul(r.oh3[4], thr);
    let nonneg = a.add(ge5, x);
    let x = a.mul(r50, nonneg);
    let c = a.add(r51, x);
    let (tw, mut uw) = sv_core(a, &r.oh3, &r.oh2, c);
    // w = 0 becomes 1
    let x = a.mul(r.oh3[0], r.oh2[0]);
    let nc = a.one_minus(c);
    let zero = a.mul(x, nc);
    uw[0] = a.sub(uw[0], zero);
    uw[1] = a.add(uw[1], zero);
    let mut t = vec![];
    let mut u = vec![];
    for x in 0..10 {
        let mut v = a.mul(inter, tw[x]);
        if x == 9 {
            v = a.add(v, top);
        }
        if x == 0 {
            v = a.add(v, bot);
        }
        t.push(v);
        let mut v = a.mul(inter, uw[x]);
        if x == 9 {
            v = a.add(v, top);
        }
        if x == 1 {
            v = a.add(v, bot);
        }
        u.push(v);
    }
    (std::array::from_fn(|x| t[x]), std::array::from_fn(|x| u[x]))
}

/// What the residual correction needs from the out-projection digit stack:
/// V' = raw + 10^4, c1 = [d0 >= 5], c0 = [d0 >= 6], h = [raw >= 0].
#[derive(Clone, Copy)]
pub struct CorrIn<V> {
    pub c1: V,
    pub c0: V,
    pub oh1: [V; 10],
    pub oh2: [V; 10],
    pub oh3: [V; 10],
    pub h: V,
}
/// root(m, f)^(x + round(raw / 10) + 500) for the families with three digits.
pub fn z_chars<A: Alg>(a: &mut A, r: &CorrIn<A::V>, xch: &[A::V], fs: &[Fam]) -> Vec<A::V> {
    let d = a.sub(r.c1, r.c0);
    let hd = a.mul(r.h, d);
    let c = a.add(r.c0, hd);
    let mut out = vec![];
    for (j, &(m, f)) in fs.iter().enumerate() {
        assert!(m < 3);
        let kap = rpow(m, f, 1).sub(Fp::ONE);
        let k500 = rpow(m, f, 500);
        // (1 + c kap) scaled by the offset constant
        let mut acc = a.lin(k500, &[(c, kap.mul(k500))]);
        acc = a.mul(acc, xch[j]);
        let f1 = form(a, &r.oh1, |x| rpow(m, f, x as i64));
        acc = a.mul(acc, f1);
        if m >= 1 {
            let f2 = form(a, &r.oh2, |x| rpow(m - 1, f, x as i64));
            acc = a.mul(acc, f2);
        }
        if m >= 2 {
            let f3 = form(a, &r.oh3, |x| rpow(m - 2, f, x as i64));
            acc = a.mul(acc, f3);
        }
        out.push(acc);
    }
    out
}

pub struct ZaOut<V> {
    /// root^|z| for each family
    pub sch: Vec<V>,
    /// characters of clip(z, -99, 99), both signs, minus one
    pub cand0: Vec<[V; 2]>,
    /// characters of trunc(z / 10), both signs, minus one
    pub cand1: Vec<[V; 2]>,
    pub val0: V,
    pub val1: V,
}
/// Everything read from the three digits of z + 500.
pub fn za_level<A: Alg>(a: &mut A, z0: &[A::V; 10], z1: &[A::V; 10], z2: &[A::V; 10], fs: &[Fam]) -> ZaOut<A::V> {
    let big = a.sum(&z2[6..]);
    let low = a.sum(&z2[..4]);
    let zz = a.mul(z1[0], z0[0]);
    let zz4 = a.mul(zz, z2[4]);
    let nz0 = a.one_minus(z0[0]);
    let neg = a.sum(&z2[..5]);
    let mut sch = vec![];
    let mut cand0 = vec![];
    let mut cand1 = vec![];
    for &(m, f) in fs {
        let mut c0p = vec![];
        let mut c1p = vec![];
        let mut f1f0 = vec![];
        for s in [1i64, -1] {
            let rho = rpow(m, f, s);
            let kap = rho.sub(Fp::ONE);
            let r100 = rpow(m, f, -100 * s);
            let r99 = rpow(m, f, 99 * s);
            let rm99 = rpow(m, f, -99 * s);
            let f0 = form(a, z0, |x| rpow(m, f, s * x as i64));
            let ff = if m >= 1 {
                let f1 = form(a, z1, |x| rpow(m - 1, f, s * x as i64));
                a.mul(f1, f0)
            } else {
                f0
            };
            f1f0.push(ff);
            let sel = a.lin(Fp::ZERO, &[(z2[5], Fp::ONE), (z2[4], r100)]);
            let main = a.mul(ff, sel);
            c0p.push(a.lin(
                Fp(P - 1),
                &[(main, Fp::ONE), (zz4, rm99.sub(r100)), (big, r99), (low, rm99)],
            ));
            // trunc(z / 10)
            let g1 = form(a, z1, |x| rpow(m, f, s * x as i64));
            let lp = form(a, z2, |x| if x >= 5 { rpow(m - 1, f, s * (x as i64 - 5)) } else { Fp::ZERO });
            let ln = form(a, z2, |x| if x <= 4 { rpow(m - 1, f, s * (x as i64 - 5)) } else { Fp::ZERO });
            let lnz = a.mul(ln, nz0);
            let inner = a.lin(Fp::ZERO, &[(lp, Fp::ONE), (ln, Fp::ONE), (lnz, kap)]);
            let v = a.mul(g1, inner);
            c1p.push(a.lin(Fp(P - 1), &[(v, Fp::ONE)]));
        }
        cand0.push([c0p[0], c0p[1]]);
        cand1.push([c1p[0], c1p[1]]);
        // |z|: (z2 - 5) z1 z0 for z >= 0, 500 - z2 z1 z0 otherwise
        let lp2 = form(a, z2, |x| if x >= 5 { rpow(m - 2, f, x as i64 - 5) } else { Fp::ZERO });
        let ln2 = form(a, z2, |x| if x <= 4 { rpow(m - 2, f, 5 - x as i64) } else { Fp::ZERO });
        let x = a.mul(lp2, f1f0[0]);
        let y = a.mul(ln2, f1f0[1]);
        sch.push(a.add(x, y));
    }
    // integer values of the two candidates
    let v1 = form(a, z1, |x| Fp(x as u32));
    let v0 = form(a, z0, |x| Fp(x as u32));
    let tens = a.lin(Fp::ZERO, &[(v1, Fp(10)), (v0, Fp::ONE)]);
    let sel = a.add(z2[5], z2[4]);
    let x = a.mul(sel, tens);
    let val0 = a.lin(
        Fp::ZERO,
        &[(x, Fp::ONE), (z2[4], Fp(P - 100)), (zz4, Fp::ONE), (big, Fp(99)), (low, Fp(P - 99))],
    );
    let l10 = form(a, z2, |x| Fp::new(10 * x as i64 - 50));
    let x = a.mul(neg, nz0);
    let val1 = a.lin(Fp::ZERO, &[(l10, Fp::ONE), (v1, Fp::ONE), (x, Fp::ONE)]);
    ZaOut { sch, cand0, cand1, val0, val1 }
}

#[cfg(test)]
mod tests {
    use super::super::engine::Direct;
    use super::*;
    type D = Direct<Fp>;
    fn one_hot(d: usize) -> [Fp; 10] {
        std::array::from_fn(|x| Fp((x == d) as u32))
    }
    fn digit(v: i64, k: u32) -> usize {
        (v / 10i64.pow(k) % 10) as usize
    }
    fn read(oh: &[Fp; 10]) -> usize {
        let ones: Vec<usize> = (0..10).filter(|&x| oh[x] == Fp::ONE).collect();
        assert!(ones.len() == 1 && oh.iter().filter(|v| **v == Fp::ZERO).count() == 9, "not one-hot: {oh:?}");
        ones[0]
    }
    fn r_half_away(v: i64, e: u32) -> i64 {
        let m = 10i64.pow(e);
        let a = (v.abs() + m / 2) / m;
        if v < 0 {
            -a
        } else {
            a
        }
    }
    /// Run the digit levels on the characters of v' = v + off and return the
    /// one-hots and the leftover characters.
    fn strip(v: i64, off: i64, fs: &[Fam], k: i32) -> (Vec<[Fp; 10]>, Vec<Fp>) {
        let mut a = D::new();
        let mut cur: Vec<Fam> = fs.to_vec();
        let mut ys: Vec<Fp> = fs.iter().map(|&(m, f)| rpow(m, f, v)).collect();
        let kap: Vec<Fp> = fs.iter().map(|&(m, f)| rpow(m, f, off)).collect();
        let mut ohs = vec![];
        for i in 0..k {
            let (oh, next) = digit_level(&mut a, &cur, i, &ys, if i == 0 { Some(&kap) } else { None });
            assert_eq!(read(&oh), digit(v + off, i as u32));
            ohs.push(oh);
            cur = cur[2..].to_vec();
            ys = next;
        }
        (ohs, ys)
    }
    fn rc1_of(v: i64) -> Rc1<Fp> {
        let fs = fams(4, true);
        let (oh, rest) = strip(v, 10_000, &fs, 4);
        let h = Fp::ONE.sub(rest[0]).mul(Fp(2).inv());
        assert_eq!(h, Fp((v >= 0) as u32));
        Rc1 {
            c1: Fp((digit(v + 10_000, 0) >= 5) as u32),
            c0: Fp((digit(v + 10_000, 0) >= 6) as u32),
            oh1: oh[1],
            oh2: oh[2],
            d30: oh[3][0],
            d39: oh[3][9],
            h,
        }
    }
    fn sv_int(sv: &Sv<Fp>) -> i64 {
        let m = 10 * read(&sv.t) as i64 + read(&sv.u) as i64;
        assert!(sv.n == Fp::ZERO || sv.n == Fp::ONE);
        if sv.n == Fp::ONE {
            -m
        } else {
            m
        }
    }
    fn sv_of(p: i64) -> Sv<Fp> {
        Sv { n: Fp((p < 0) as u32), t: one_hot((p.abs() / 10) as usize), u: one_hot((p.abs() % 10) as usize) }
    }
    #[test]
    fn digits_round_and_clip_on_every_input() {
        let fs = fams(4, true);
        for v in -9_999..=9_999i64 {
            let r = rc1_of(v);
            let want = r_half_away(v, 1).clamp(-99, 99);
            let mut a = D::new();
            let sv = rc1_sv(&mut a, &r);
            assert_eq!(sv_int(&sv), want, "sv at {v}");
            if v % 7 == 0 || v.abs() < 1100 {
                for center in [false, true] {
                    let ch = rc1_chars(&mut a, &r, &fs, center);
                    for (j, &(m, f)) in fs.iter().enumerate() {
                        for (si, s) in [1i64, -1].into_iter().enumerate() {
                            let w = rpow(m, f, s * want).sub(Fp(center as u32));
                            assert_eq!(ch[j][si], w, "char at {v} {m} {f} {s}");
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn sign_magnitude_readouts() {
        let fs = fams(5, false);
        for p in -99..=99i64 {
            let mut a = D::new();
            let sv = sv_of(p);
            assert_eq!(sv_value(&mut a, &sv), Fp::new(p));
            let ch = chars_from_sv(&mut a, &sv, &fs);
            for (j, &(m, f)) in fs.iter().enumerate() {
                assert_eq!(ch[j][0], rpow(m, f, p));
                assert_eq!(ch[j][1], rpow(m, f, -p));
            }
            let (ta, ua) = sv_gate_a(&mut a, &sv);
            assert_eq!(10 * read(&ta) as i64 + read(&ua) as i64, (24 + p).clamp(0, 99), "gate a at {p}");
        }
        // negative zero is harmless
        let mut a = D::new();
        let nz = Sv { n: Fp::ONE, t: one_hot(0), u: one_hot(0) };
        assert_eq!(sv_value(&mut a, &nz), Fp::ZERO);
        assert_eq!(chars_from_sv(&mut a, &nz, &fs)[3][0], Fp::ONE);
        let (ta, ua) = sv_gate_a(&mut a, &nz);
        assert_eq!((read(&ta), read(&ua)), (2, 4));
    }
    #[test]
    fn products_through_digit_powers() {
        let fs = fams(4, true);
        for av in 0..=99i64 {
            for b in (-99..=99i64).step_by(if av % 9 == 0 { 1 } else { 13 }) {
                let mut a = D::new();
                let (t, u) = (one_hot((av / 10) as usize), one_hot((av % 10) as usize));
                for &(m, f) in &fs {
                    let pu = powers(&mut a, rpow(m, f, b));
                    let mut v = digit_pow(&mut a, &u, &pu);
                    if m >= 1 {
                        let pt = powers(&mut a, rpow(m - 1, f, b));
                        let w = digit_pow(&mut a, &t, &pt);
                        v = v.mul(w);
                    }
                    assert_eq!(v, rpow(m, f, av * b));
                }
            }
        }
    }
    #[test]
    fn mix_rounding_on_every_input() {
        let fs = fams(4, true);
        for v in -9_900..=9_900i64 {
            let (oh, rest) = strip(v, 10_000, &fs, 4);
            let h = Fp::ONE.sub(rest[0]).mul(Fp(2).inv());
            let d1 = digit(v + 10_000, 1);
            let r = MixIn {
                z0: oh[0][0],
                e5: Fp((d1 == 5) as u32),
                g5: Fp((d1 >= 5) as u32),
                g6: Fp((d1 >= 6) as u32),
                oh2: oh[2],
                oh3: oh[3],
                h,
            };
            let want = r_half_away(v, 2);
            let mut a = D::new();
            let ch = mix_chars(&mut a, &r, &fs);
            for (j, &(m, f)) in fs.iter().enumerate() {
                assert_eq!(ch[j][0], rpow(m, f, want), "mix at {v}");
                assert_eq!(ch[j][1], rpow(m, f, -want), "mix at {v}");
            }
        }
    }
    #[test]
    fn attention_cents_on_every_score_difference() {
        let fs = fams(5, false);
        for lag in [1usize, 2, 4, 8] {
            let off = 165_000 - 100 * lag as i64;
            let mut v = -156_816i64;
            while v <= 156_816 {
                let (oh, _) = strip(v, off, &fs, 5);
                let vp = v + off;
                let r = PcIn {
                    z0: oh[0][0],
                    e5: oh[1][5],
                    g6: Fp((digit(vp, 1) >= 6) as u32),
                    oh2: oh[2],
                    oh3: oh[3],
                    f6: oh[4][6],
                    g7: Fp((digit(vp, 4) >= 7) as u32),
                    h5: Fp::new(vp / 100_000),
                };
                let mut a = D::new();
                let (t, u) = pc_digits(&mut a, &r, lag);
                let want = (50 + r_half_away(v, 2) - lag as i64).clamp(1, 99);
                assert_eq!(10 * read(&t) as i64 + read(&u) as i64, want, "cents at {v} lag {lag}");
                // every value near the window, a coarse sweep elsewhere
                v += if v.abs() < 12_000 { 1 } else { 37 };
            }
        }
    }
    #[test]
    fn residual_digits_candidates_and_threshold() {
        let z6 = fams(3, false);
        let m9 = fams(4, true);
        // x + round(raw / 10) through the correction characters
        for raw in (-3_960..=3_960i64).step_by(1) {
            if raw % 3 != 0 && raw.abs() > 200 {
                continue;
            }
            let fs = fams(4, true);
            let (oh, rest) = strip(raw, 10_000, &fs, 4);
            let d0 = digit(raw + 10_000, 0);
            let r = CorrIn {
                c1: Fp((d0 >= 5) as u32),
                c0: Fp((d0 >= 6) as u32),
                oh1: oh[1],
                oh2: oh[2],
                oh3: oh[3],
                h: Fp::ONE.sub(rest[0]).mul(Fp(2).inv()),
            };
            for x in [-99i64, -7, 0, 42, 99] {
                let mut a = D::new();
                let xch: Vec<Fp> = z6.iter().map(|&(m, f)| rpow(m, f, x)).collect();
                let zc = z_chars(&mut a, &r, &xch, &z6);
                let z = x + r_half_away(raw, 1);
                for (j, &(m, f)) in z6.iter().enumerate() {
                    assert_eq!(zc[j], rpow(m, f, z + 500), "z char at raw {raw} x {x}");
                }
            }
        }
        for z in -495..=495i64 {
            let (oh, rest) = strip(z, 500, &z6, 3);
            assert!(rest.is_empty());
            let mut a = D::new();
            let o = za_level(&mut a, &oh[0], &oh[1], &oh[2], &m9);
            let c0 = z.clamp(-99, 99);
            let c1 = z / 10;
            assert_eq!(o.val0, Fp::new(c0));
            assert_eq!(o.val1, Fp::new(c1));
            for (j, &(m, f)) in m9.iter().enumerate() {
                assert_eq!(o.sch[j], rpow(m, f, z.abs()));
                for (si, s) in [1i64, -1].into_iter().enumerate() {
                    assert_eq!(o.cand0[j][si], rpow(m, f, s * c0).sub(Fp::ONE));
                    assert_eq!(o.cand1[j][si], rpow(m, f, s * c1).sub(Fp::ONE));
                }
            }
        }
        // the DecNorm exponent: [S > 400] is the fifth digit's parity of S + 9599
        for s in 0..=3_960i64 {
            let (_, rest) = strip(s, 9_599, &m9, 4);
            let e = Fp::ONE.sub(rest[0]).mul(Fp(2).inv());
            assert_eq!(e, Fp((s > 400) as u32));
        }
    }
}
