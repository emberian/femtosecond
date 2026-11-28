//! The hand model's whole forward pass as one layered circuit over all token
//! positions at once, and the tables of its external arrays.
use super::engine::*;
use super::field::*;
use super::gates::*;
use crate::hand_model::{HandModel, A, DIM, F as FFN, LAYERS, MIX, P as PROJ, SHIFTED, VOCAB};
use std::sync::Arc;

/// The exact integer forward pass, position by position, as the worksheets define it.
pub fn forward(model: &HandModel, tokens: &[usize]) -> Vec<Vec<i64>> {
    let t_len = tokens.len();
    let shift = |z: i64, e: u32, nearest: bool| -> i64 {
        let m = 10i64.pow(e);
        let a = (z.abs() + if nearest { m / 2 } else { 0 }) / m;
        if z < 0 {
            -a
        } else {
            a
        }
    };
    let mut x: Vec<Vec<i64>> = tokens
        .iter()
        .map(|&tok| model.embeddings()[tok * DIM..(tok + 1) * DIM].iter().map(|&v| v as i64).collect())
        .collect();
    let dot = |w: &[i8], v: &[i64]| -> i64 { w.iter().zip(v).map(|(&s, &y)| s as i64 * y).sum() };
    for l in 0..LAYERS {
        let lag = 1usize << l;
        let win = &model.matrices()[2 * l];
        let wout = &model.matrices()[2 * l + 1];
        let mut p_all: Vec<Vec<i64>> = vec![];
        let mut next: Vec<Vec<i64>> = vec![];
        for t in 0..t_len {
            let mut routed = x[t].clone();
            for j in 0..SHIFTED {
                routed[j] = if t >= lag { x[t - lag][j] } else { 0 };
            }
            let p: Vec<i64> = (0..PROJ)
                .map(|r| shift(dot(&win.signs()[r * DIM..(r + 1) * DIM], &routed), 1, true).clamp(-99, 99))
                .collect();
            p_all.push(p.clone());
            let (q, k, v) = (&p[..A], &p[A..2 * A], &p[2 * A..3 * A]);
            let mut mix: Vec<i64> = if t >= lag {
                let (pk, pv) = (&p_all[t - lag][A..2 * A], &p_all[t - lag][2 * A..3 * A]);
                let now: i64 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                let old: i64 = q.iter().zip(pk).map(|(a, b)| a * b).sum();
                let pc = (50 + shift(old - now, 2, true) - lag as i64).clamp(1, 99);
                (0..A).map(|c| shift(pc * pv[c] + (100 - pc) * v[c], 2, true)).collect()
            } else {
                v.to_vec()
            };
            for f in 0..FFN {
                let a = (24 + p[3 * A + f]).clamp(0, 99);
                mix.push(shift(a * p[3 * A + FFN + f], 1, true).clamp(-99, 99));
            }
            let z: Vec<i64> = (0..DIM)
                .map(|i| x[t][i] + shift(dot(&wout.signs()[i * MIX..(i + 1) * MIX], &mix), 1, true))
                .collect();
            let mut out = vec![0i64; DIM];
            for g in 0..DIM / 8 {
                let s: i64 = z[8 * g..8 * g + 8].iter().map(|v| v.abs()).sum();
                assert!(s <= 4000, "DecNorm sum beyond the second threshold");
                let e = if s <= 400 { 0 } else { 1 };
                for i in 8 * g..8 * g + 8 {
                    out[i] = shift(z[i], e, false).clamp(-99, 99);
                }
            }
            next.push(out);
        }
        x = next;
    }
    let head = &model.matrices()[2 * LAYERS];
    x.iter()
        .map(|xt| {
            (0..VOCAB)
                .map(|v| dot(&head.signs()[v * DIM..(v + 1) * DIM], xt) + model.bias()[v] as i64)
                .collect()
        })
        .collect()
}

fn vbits(start: usize, n: usize) -> Vec<Bit> {
    (start..start + n).map(Bit::V).collect()
}
fn kbits(start: usize, n: usize) -> Vec<Bit> {
    (start..start + n).map(Bit::K).collect()
}
fn cbits(val: usize, n: usize) -> Vec<Bit> {
    (0..n).map(|b| Bit::C(Fp((val >> b & 1) as u32))).collect()
}
fn cat(parts: &[Vec<Bit>]) -> Vec<Bit> {
    parts.concat()
}

#[derive(Clone, Copy)]
pub struct SvArr {
    pub n: Arr,
    pub t: [Arr; 10],
    pub u: [Arr; 10],
}
fn read_sv(g: &mut Gb, c: &Circuit, sv: &SvArr, map: &[Bit]) -> Sv<usize> {
    Sv {
        n: g.read(c, sv.n, map.to_vec()),
        t: std::array::from_fn(|x| g.read(c, sv.t[x], map.to_vec())),
        u: std::array::from_fn(|x| g.read(c, sv.u[x], map.to_vec())),
    }
}
fn read10(g: &mut Gb, c: &Circuit, a: &[Arr; 10], map: &[Bit]) -> [usize; 10] {
    std::array::from_fn(|x| g.read(c, a[x], map.to_vec()))
}
fn out10(g: &mut Gb, c: &mut Circuit, name: &str, v: &[usize; 10]) -> [Arr; 10] {
    std::array::from_fn(|x| g.out(c, format!("{name}[{x}]"), v[x]))
}

/// Scale-stage unit of projection row r: q, k, v at 0..24, the gate's first
/// inputs at 32..64, its second inputs at 64..96.
pub fn unit_of_row(r: usize) -> usize {
    if r < 3 * A {
        r
    } else {
        r + 8
    }
}
/// Out-projection column layout: the eight mixed values, then the gates at 32..64.
pub fn col_of_mix(c: usize) -> usize {
    if c < A {
        c
    } else {
        32 + (c - A)
    }
}

pub struct Hand {
    pub circ: Circuit,
    pub nt: usize,
    pub pos_in: Vec<Arr>,
    pub neg_in: Vec<Arr>,
    pub pos_out: Vec<Arr>,
    pub neg_out: Vec<Arr>,
    pub pos_head: Arr,
    pub neg_head: Arr,
    pub bias: Arr,
    pub emb: SvArr,
    pub msk: Arr,
    pub sel_a: Arr,
    pub sel_g: Arr,
    pub hp: Vec<Arr>,
    pub kern: Vec<Arr>,
    pub mk: Arr,
    pub xval: Arr,
    pub out: Arr,
}

/// Product over the low `fold` bits of each leaf array, one level per bit.
fn tree(c: &mut Circuit, name: &str, mut cur: Vec<Arr>, fold: usize, rest: usize) -> Vec<Arr> {
    for lev in 1..=fold {
        let n = fold - lev + rest;
        let mut g = Gb::new(format!("{name} tree {lev}"), n, Kind::Point);
        let mut next = vec![];
        for (j, &a) in cur.iter().enumerate() {
            let x0 = g.read(c, a, cat(&[vec![Bit::C(Fp(0))], vbits(0, n)]));
            let x1 = g.read(c, a, cat(&[vec![Bit::C(Fp(1))], vbits(0, n)]));
            let o = g.mul(x0, x1);
            next.push(g.out(c, format!("{name} tree {lev} fam {j}"), o));
        }
        g.finish(c);
        cur = next;
    }
    cur
}

/// Digit levels 0..k over the characters `inputs` (one array per family of
/// `fs`) of V + off. `export` chooses what each level publishes from its
/// one-hot. Returns the arrays `export` created and, when the family list ends
/// in a parity family, the array h = [the digit above the stack is odd].
fn digit_stack<T>(
    c: &mut Circuit,
    name: &str,
    n: usize,
    fs: &[Fam],
    inputs: &[Arr],
    off: i64,
    k: i32,
    mut export: impl FnMut(i32, &mut Gb, &mut Circuit, &[usize; 10]) -> T,
) -> (Vec<T>, Option<Arr>) {
    let mut cur_f: Vec<Fam> = fs.to_vec();
    let mut cur_a: Vec<Arr> = inputs.to_vec();
    let kap: Vec<Fp> = fs.iter().map(|&(m, f)| rpow(m, f, off)).collect();
    let mut exports = vec![];
    let mut h = None;
    for i in 0..k {
        let mut g = Gb::new(format!("{name} digit {i}"), n, Kind::Point);
        let ys: Vec<usize> = cur_a.iter().map(|&a| g.read(c, a, vbits(0, n))).collect();
        let (oh, next) = digit_level(&mut g, &cur_f, i, &ys, if i == 0 { Some(&kap) } else { None });
        exports.push(export(i, &mut g, c, &oh));
        cur_f = cur_f[2..].to_vec();
        let mut next_a = vec![];
        for (j, &node) in next.iter().enumerate() {
            if i == k - 1 {
                // the only family left is the parity of the next digit
                assert!(next.len() == 1 && cur_f[0] == (k, 0));
                let half = Fp(2).inv();
                let hn = g.lin(half, &[(node, Fld::neg(half))]);
                h = Some(g.out(c, format!("{name} high bit"), hn));
            } else {
                next_a.push(g.out(c, format!("{name} stripped {i} fam {j}"), node));
            }
        }
        g.finish(c);
        cur_a = next_a;
    }
    (exports, h)
}

fn ge(g: &mut Gb, oh: &[usize; 10], from: usize) -> usize {
    g.sum(&oh[from..])
}

impl Hand {
    /// The circuit for 2^nt token positions.
    pub fn build(nt: usize) -> Hand {
        let mut c = Circuit::default();
        let m9 = fams(4, true);
        let m10 = fams(5, false);
        let z6 = fams(3, false);
        let pos_in: Vec<Arr> = (0..LAYERS).map(|l| c.ext(format!("in-projection {l} plus signs"), 13, Source::Book)).collect();
        let neg_in: Vec<Arr> = (0..LAYERS).map(|l| c.ext(format!("in-projection {l} minus signs"), 13, Source::Book)).collect();
        let pos_out: Vec<Arr> = (0..LAYERS).map(|l| c.ext(format!("out-projection {l} plus signs"), 12, Source::Book)).collect();
        let neg_out: Vec<Arr> = (0..LAYERS).map(|l| c.ext(format!("out-projection {l} minus signs"), 12, Source::Book)).collect();
        let pos_head = c.ext("head plus signs", 15, Source::Book);
        let neg_head = c.ext("head minus signs", 15, Source::Book);
        let bias = c.ext("bias", 9, Source::Book);
        let emb = SvArr {
            n: c.ext("embedding sign", 6 + nt, Source::Book),
            t: std::array::from_fn(|x| c.ext(format!("embedding tens[{x}]"), 6 + nt, Source::Book)),
            u: std::array::from_fn(|x| c.ext(format!("embedding units[{x}]"), 6 + nt, Source::Book)),
        };
        let msk = c.ext("delayed-column mask", 6, Source::Public);
        let sel_a = c.ext("mix-column selector", 6, Source::Public);
        let sel_g = c.ext("gate-column selector", 6, Source::Public);
        let hp: Vec<Arr> = (0..LAYERS).map(|l| c.ext(format!("has-past {l}"), nt, Source::Public)).collect();
        let kern: Vec<Arr> = (0..LAYERS).map(|l| c.ext(format!("delay kernel {l}"), 2 * nt, Source::Public)).collect();
        let mk = c.ext("output mask kernel", 2 * nt, Source::Public);

        // Characters (minus one) of the layer input x, for the nine families, both signs.
        let nx = 6 + nt;
        let mut xc: Vec<[Arr; 2]> = {
            let mut g = Gb::new("embedding characters", nx, Kind::Point);
            let sv = read_sv(&mut g, &c, &emb, &vbits(0, nx));
            let ch = chars_from_sv(&mut g, &sv, &m9);
            let v: Vec<[Arr; 2]> = ch
                .iter()
                .enumerate()
                .map(|(j, pair)| {
                    std::array::from_fn(|s| {
                        let o = g.lin(Fp(P - 1), &[(pair[s], Fp::ONE)]);
                        g.out(&mut c, format!("x0 char fam {j} sign {s}"), o)
                    })
                })
                .collect();
            g.finish(&mut c);
            v
        };
        let mut xval: Arr = usize::MAX;

        for l in 0..LAYERS {
            let lag = 1usize << l;
            let ln = |s: &str| format!("L{l} {s}");
            // delayed copies of the input characters: xsh(j, t) = xc(j, t - lag)
            let shift_group = |c: &mut Circuit, name: String, srcs: &[Arr], low: usize| -> Vec<Arr> {
                let mut g = Gb::new(name.clone(), nt, Kind::Contract);
                let kn = g.read(c, kern[l], cat(&[kbits(low, nt), vbits(0, nt)]));
                let mut outs = vec![];
                for (j, &a) in srcs.iter().enumerate() {
                    let s = g.read(c, a, cat(&[kbits(0, low), vbits(0, nt)]));
                    let o = g.mul(kn, s);
                    outs.push(g.out_n(c, format!("{name} {j}"), low + nt, o));
                }
                let srcs = srcs.to_vec();
                g.native = Some(Arc::new(move |tabs: &[Vec<Fp>]| {
                    srcs.iter()
                        .map(|&a| {
                            let src = &tabs[a];
                            let mut t = vec![Fp::ZERO; src.len()];
                            for tt in lag..1usize << nt {
                                for x in 0..1usize << low {
                                    t[x + (tt << low)] = src[x + ((tt - lag) << low)];
                                }
                            }
                            t
                        })
                        .collect()
                }));
                g.finish(c);
                outs
            };
            let flat: Vec<Arr> = xc.iter().flat_map(|p| [p[0], p[1]]).collect();
            let xsh = shift_group(&mut c, ln("delayed route"), &flat, 6);

            // in-projection leaves over (j, unit, t)
            let n_leaf = 13 + nt;
            let leaves: Vec<Arr> = {
                let mut g = Gb::new(ln("in leaves"), n_leaf, Kind::Point);
                let pos = g.read(&c, pos_in[l], vbits(0, 13));
                let neg = g.read(&c, neg_in[l], vbits(0, 13));
                let m = g.read(&c, msk, vbits(0, 6));
                let xmap = cat(&[vbits(0, 6), vbits(13, nt)]);
                let mut outs = vec![];
                for j in 0..m9.len() {
                    let mut r = vec![];
                    for s in 0..2 {
                        let a = g.read(&c, xc[j][s], xmap.clone());
                        let b = g.read(&c, xsh[2 * j + s], xmap.clone());
                        r.push(g.select(m, a, b));
                    }
                    let x = g.mul(pos, r[0]);
                    let y = g.mul(neg, r[1]);
                    let o = g.lin(Fp::ONE, &[(x, Fp::ONE), (y, Fp::ONE)]);
                    outs.push(g.out(&mut c, ln(&format!("in leaf fam {j}")), o));
                }
                g.finish(&mut c);
                outs
            };
            let roots = tree(&mut c, &ln("in"), leaves, 6, 7 + nt);

            // scale: digits of raw + 10^4 over (unit, t)
            let ns = 7 + nt;
            let (ex, h) = digit_stack(&mut c, &ln("scale"), ns, &m9, &roots, 10_000, 4, |i, g, c, oh| match i {
                0 => {
                    let c1 = ge(g, oh, 5);
                    let c0 = ge(g, oh, 6);
                    vec![g.out(c, ln("scale c1"), c1), g.out(c, ln("scale c0"), c0)]
                }
                1 | 2 => out10(g, c, &ln(&format!("scale digit{i}")), oh).to_vec(),
                _ => vec![g.out(c, ln("scale d3=0"), oh[0]), g.out(c, ln("scale d3=9"), oh[9])],
            });
            let h = h.unwrap();
            let read_rc1 = |g: &mut Gb, c: &Circuit, ex: &[Vec<Arr>], h: Arr, n: usize| -> Rc1<usize> {
                let m = vbits(0, n);
                Rc1 {
                    c1: g.read(c, ex[0][0], m.clone()),
                    c0: g.read(c, ex[0][1], m.clone()),
                    oh1: std::array::from_fn(|x| g.read(c, ex[1][x], m.clone())),
                    oh2: std::array::from_fn(|x| g.read(c, ex[2][x], m.clone())),
                    d30: g.read(c, ex[3][0], m.clone()),
                    d39: g.read(c, ex[3][1], m.clone()),
                    h: g.read(c, h, m.clone()),
                }
            };
            let svp: SvArr = {
                let mut g = Gb::new(ln("scale sign and digits"), ns, Kind::Point);
                let r = read_rc1(&mut g, &c, &ex, h, ns);
                let sv = rc1_sv(&mut g, &r);
                let o = SvArr {
                    n: g.out(&mut c, ln("p sign"), sv.n),
                    t: out10(&mut g, &mut c, &ln("p tens"), &sv.t),
                    u: out10(&mut g, &mut c, &ln("p units"), &sv.u),
                };
                g.finish(&mut c);
                o
            };
            // what the consumers of p read: characters at five places, the value, and
            // the digits of clip(24 + p, 0, 99)
            let (pch, pval, ta, ua) = {
                let mut g = Gb::new(ln("scale encodings"), ns, Kind::Point);
                let sv = read_sv(&mut g, &c, &svp, &vbits(0, ns));
                let ch = chars_from_sv(&mut g, &sv, &m10);
                let pch: Vec<[Arr; 2]> = ch
                    .iter()
                    .enumerate()
                    .map(|(j, p)| std::array::from_fn(|s| g.out(&mut c, ln(&format!("p char fam {j} sign {s}")), p[s])))
                    .collect();
                let v = sv_value(&mut g, &sv);
                let pval = g.out(&mut c, ln("p value"), v);
                let (ta, ua) = sv_gate_a(&mut g, &sv);
                let ta = out10(&mut g, &mut c, &ln("gate a tens"), &ta);
                let ua = out10(&mut g, &mut c, &ln("gate a units"), &ua);
                g.finish(&mut c);
                (pch, pval, ta, ua)
            };
            let mut enc_flat: Vec<Arr> = pch.iter().flat_map(|p| [p[0], p[1]]).collect();
            enc_flat.push(pval);
            let ench = shift_group(&mut c, ln("delayed keys and values"), &enc_flat, 7);
            let pch_sh = |j: usize, s: usize| ench[2 * j + s];
            let pval_sh = ench[2 * m10.len()];
            let fam_idx = |fs: &[Fam], fam: Fam| fs.iter().position(|&x| x == fam).unwrap();

            // attention over (channel, t)
            let na = 3 + nt;
            let at_unit = |blk: usize| cat(&[vbits(0, 3), cbits(blk, 4), vbits(3, nt)]);
            let (ybase, gprod) = {
                let mut g = Gb::new(ln("score bases"), na, Kind::Point);
                let nq = g.read(&c, svp.n, at_unit(0));
                let mut outs = vec![];
                for j in 0..m10.len() {
                    let kp = g.read(&c, pch_sh(j, 0), at_unit(1));
                    let km = g.read(&c, pch_sh(j, 1), at_unit(1));
                    let cp = g.read(&c, pch[j][0], at_unit(1));
                    let cm = g.read(&c, pch[j][1], at_unit(1));
                    let a = g.mul(kp, cm);
                    let b = g.mul(km, cp);
                    let o = g.select(nq, a, b);
                    outs.push(g.out(&mut c, ln(&format!("score base fam {j}")), o));
                }
                let qv = g.read(&c, pval, at_unit(0));
                let kv = g.read(&c, pval, at_unit(1));
                let kpv = g.read(&c, pval_sh, at_unit(1));
                let d = g.sub(kpv, kv);
                let o = g.mul(qv, d);
                let gp = g.out(&mut c, ln("score term value"), o);
                g.finish(&mut c);
                (outs, gp)
            };
            let eterm: Vec<Arr> = {
                let mut g = Gb::new(ln("score term characters"), na, Kind::Point);
                let tq = read10(&mut g, &c, &svp.t, &at_unit(0));
                let uq = read10(&mut g, &c, &svp.u, &at_unit(0));
                let pw: Vec<[usize; 10]> = ybase
                    .iter()
                    .map(|&a| {
                        let y = g.read(&c, a, vbits(0, na));
                        powers(&mut g, y)
                    })
                    .collect();
                let mut outs = vec![];
                for (j, &(m, f)) in m10.iter().enumerate() {
                    let mut v = digit_pow(&mut g, &uq, &pw[j]);
                    if m >= 1 {
                        let w = digit_pow(&mut g, &tq, &pw[fam_idx(&m10, (m - 1, f))]);
                        v = g.mul(v, w);
                    }
                    outs.push(g.out(&mut c, ln(&format!("score term fam {j}")), v));
                }
                g.finish(&mut c);
                outs
            };
            let droot = tree(&mut c, &ln("score"), eterm, 3, nt);
            let off_d = 165_000 - 100 * lag as i64;
            let (dx, _) = digit_stack(&mut c, &ln("score"), nt, &m10, &droot, off_d, 5, |i, g, c, oh| {
                let val = form(g, oh, |x| Fp(x as u32));
                let mut v = vec![g.out(c, ln(&format!("score digit{i} value")), val)];
                match i {
                    0 => v.push(g.out(c, ln("score d0=0"), oh[0])),
                    1 => {
                        let g6 = ge(g, oh, 6);
                        v.push(g.out(c, ln("score d1=5"), oh[5]));
                        v.push(g.out(c, ln("score d1>=6"), g6));
                    }
                    2 | 3 => v.extend(out10(g, c, &ln(&format!("score digit{i}")), oh)),
                    _ => {
                        let g7 = ge(g, oh, 7);
                        v.push(g.out(c, ln("score d4=6"), oh[6]));
                        v.push(g.out(c, ln("score d4>=7"), g7));
                    }
                }
                v
            });
            let (tpc, upc) = {
                let mut g = Gb::new(ln("attention cents"), nt, Kind::Point);
                let idm = vbits(0, nt);
                let rd = |g: &mut Gb, a: Arr| g.read(&c, a, idm.clone());
                // D = 8 * (mean of the term values over the channel axis)
                let half = Fp(2).inv();
                let gh = g.read(&c, gprod, cat(&[vec![Bit::C(half); 3], vbits(0, nt)]));
                let vals: Vec<usize> = (0..5).map(|i| rd(&mut g, dx[i][0])).collect();
                let inv = Fp(100_000).inv();
                let mut terms = vec![(gh, Fp(8).mul(inv))];
                for (i, &v) in vals.iter().enumerate() {
                    terms.push((v, Fld::neg(Fp(10u32.pow(i as u32)).mul(inv))));
                }
                let h5 = g.lin(Fp::new(off_d).mul(inv), &terms);
                let r = PcIn {
                    z0: rd(&mut g, dx[0][1]),
                    e5: rd(&mut g, dx[1][1]),
                    g6: rd(&mut g, dx[1][2]),
                    oh2: std::array::from_fn(|x| rd(&mut g, dx[2][1 + x])),
                    oh3: std::array::from_fn(|x| rd(&mut g, dx[3][1 + x])),
                    f6: rd(&mut g, dx[4][1]),
                    g7: rd(&mut g, dx[4][2]),
                    h5,
                };
                let (t, u) = pc_digits(&mut g, &r, lag);
                let t = out10(&mut g, &mut c, &ln("cents tens"), &t);
                let u = out10(&mut g, &mut c, &ln("cents units"), &u);
                g.finish(&mut c);
                (t, u)
            };
            // mix: M = 100 v + cents * (v' - v) over (channel, t)
            let yv: Vec<Arr> = {
                let mut g = Gb::new(ln("mix bases"), na, Kind::Point);
                let mut outs = vec![];
                for (j, &fam) in m9.iter().enumerate() {
                    let jj = fam_idx(&m10, fam);
                    let vp = g.read(&c, pch_sh(jj, 0), at_unit(2));
                    let vm = g.read(&c, pch[jj][1], at_unit(2));
                    let o = g.mul(vp, vm);
                    outs.push(g.out(&mut c, ln(&format!("mix base fam {j}")), o));
                }
                g.finish(&mut c);
                outs
            };
            let mch: Vec<Arr> = {
                let mut g = Gb::new(ln("mix characters"), na, Kind::Point);
                let tp = read10(&mut g, &c, &tpc, &vbits(3, nt));
                let up = read10(&mut g, &c, &upc, &vbits(3, nt));
                let pw: Vec<[usize; 10]> = yv
                    .iter()
                    .map(|&a| {
                        let y = g.read(&c, a, vbits(0, na));
                        powers(&mut g, y)
                    })
                    .collect();
                let mut outs = vec![];
                for (j, &(m, f)) in m9.iter().enumerate() {
                    let mut v = digit_pow(&mut g, &up, &pw[j]);
                    if m >= 1 {
                        let w = digit_pow(&mut g, &tp, &pw[fam_idx(&m9, (m - 1, f))]);
                        v = g.mul(v, w);
                    }
                    if m >= 2 {
                        let vv = g.read(&c, pch[fam_idx(&m10, (m - 2, f))][0], at_unit(2));
                        v = g.mul(v, vv);
                    }
                    outs.push(g.out(&mut c, ln(&format!("mix char fam {j}")), v));
                }
                g.finish(&mut c);
                outs
            };
            let (mx, mh) = digit_stack(&mut c, &ln("mix"), na, &m9, &mch, 10_000, 4, |i, g, c, oh| match i {
                0 => vec![g.out(c, ln("mix d0=0"), oh[0])],
                1 => {
                    let g5 = ge(g, oh, 5);
                    let g6 = ge(g, oh, 6);
                    vec![g.out(c, ln("mix d1=5"), oh[5]), g.out(c, ln("mix d1>=5"), g5), g.out(c, ln("mix d1>=6"), g6)]
                }
                _ => out10(g, c, &ln(&format!("mix digit{i}")), oh).to_vec(),
            });
            let mixout: Vec<[Arr; 2]> = {
                let mut g = Gb::new(ln("mix output"), na, Kind::Point);
                let idm = vbits(0, na);
                let r = MixIn {
                    z0: g.read(&c, mx[0][0], idm.clone()),
                    e5: g.read(&c, mx[1][0], idm.clone()),
                    g5: g.read(&c, mx[1][1], idm.clone()),
                    g6: g.read(&c, mx[1][2], idm.clone()),
                    oh2: std::array::from_fn(|x| g.read(&c, mx[2][x], idm.clone())),
                    oh3: std::array::from_fn(|x| g.read(&c, mx[3][x], idm.clone())),
                    h: g.read(&c, mh.unwrap(), idm.clone()),
                };
                let ch = mix_chars(&mut g, &r, &m9);
                let past = g.read(&c, hp[l], vbits(3, nt));
                let mut outs = vec![];
                for (j, &fam) in m9.iter().enumerate() {
                    let jj = fam_idx(&m10, fam);
                    let pair: [Arr; 2] = std::array::from_fn(|s| {
                        let vch = g.read(&c, pch[jj][s], at_unit(2));
                        let sel = g.select(past, vch, ch[j][s]);
                        let o = g.lin(Fp(P - 1), &[(sel, Fp::ONE)]);
                        g.out(&mut c, ln(&format!("mix out fam {j} sign {s}")), o)
                    });
                    outs.push(pair);
                }
                g.finish(&mut c);
                outs
            };
            // gate: clip(24 + h1, 0, 99) * h3 over (f, t)
            let ng = 5 + nt;
            let at_h1 = cat(&[vbits(0, 5), cbits(1, 2), vbits(5, nt)]);
            let at_h3 = cat(&[vbits(0, 5), cbits(2, 2), vbits(5, nt)]);
            let gch: Vec<Arr> = {
                let mut g = Gb::new(ln("gate product characters"), ng, Kind::Point);
                let tav = read10(&mut g, &c, &ta, &at_h1);
                let uav = read10(&mut g, &c, &ua, &at_h1);
                let pw: Vec<[usize; 10]> = m9
                    .iter()
                    .map(|&fam| {
                        let b = g.read(&c, pch[fam_idx(&m10, fam)][0], at_h3.clone());
                        powers(&mut g, b)
                    })
                    .collect();
                let mut outs = vec![];
                for (j, &(m, f)) in m9.iter().enumerate() {
                    let mut v = digit_pow(&mut g, &uav, &pw[j]);
                    if m >= 1 {
                        let w = digit_pow(&mut g, &tav, &pw[fam_idx(&m9, (m - 1, f))]);
                        v = g.mul(v, w);
                    }
                    outs.push(g.out(&mut c, ln(&format!("gate char fam {j}")), v));
                }
                g.finish(&mut c);
                outs
            };
            let rc1_export = |tag: &'static str| {
                let ln = ln.clone();
                move |i: i32, g: &mut Gb, c: &mut Circuit, oh: &[usize; 10]| -> Vec<Arr> {
                    match i {
                        0 => {
                            let c1 = ge(g, oh, 5);
                            let c0 = ge(g, oh, 6);
                            vec![g.out(c, ln(&format!("{tag} c1")), c1), g.out(c, ln(&format!("{tag} c0")), c0)]
                        }
                        1 | 2 => out10(g, c, &ln(&format!("{tag} digit{i}")), oh).to_vec(),
                        _ => vec![
                            g.out(c, ln(&format!("{tag} d3=0")), oh[0]),
                            g.out(c, ln(&format!("{tag} d3=9")), oh[9]),
                        ],
                    }
                }
            };
            let (gx, gh) = digit_stack(&mut c, &ln("gate"), ng, &m9, &gch, 10_000, 4, rc1_export("gate"));
            let gateout: Vec<[Arr; 2]> = {
                let mut g = Gb::new(ln("gate output"), ng, Kind::Point);
                let r = read_rc1(&mut g, &c, &gx, gh.unwrap(), ng);
                let ch = rc1_chars(&mut g, &r, &m9, true);
                let outs = ch
                    .iter()
                    .enumerate()
                    .map(|(j, p)| std::array::from_fn(|s| g.out(&mut c, ln(&format!("gate out fam {j} sign {s}")), p[s])))
                    .collect();
                g.finish(&mut c);
                outs
            };
            // the 64 out-projection columns: mixes at 0..8, gates at 32..64
            let nm = 6 + nt;
            let mg: Vec<[Arr; 2]> = {
                let mut g = Gb::new(ln("out-projection inputs"), nm, Kind::Point);
                let sa = g.read(&c, sel_a, vbits(0, 6));
                let sg = g.read(&c, sel_g, vbits(0, 6));
                let outs = (0..m9.len())
                    .map(|j| {
                        std::array::from_fn(|s| {
                            let a = g.read(&c, mixout[j][s], cat(&[vbits(0, 3), vbits(6, nt)]));
                            let b = g.read(&c, gateout[j][s], cat(&[vbits(0, 5), vbits(6, nt)]));
                            let x = g.mul(sa, a);
                            let y = g.mul(sg, b);
                            let o = g.add(x, y);
                            g.out(&mut c, ln(&format!("out input fam {j} sign {s}")), o)
                        })
                    })
                    .collect();
                g.finish(&mut c);
                outs
            };
            let oleaves: Vec<Arr> = {
                let mut g = Gb::new(ln("out leaves"), 12 + nt, Kind::Point);
                let pos = g.read(&c, pos_out[l], vbits(0, 12));
                let neg = g.read(&c, neg_out[l], vbits(0, 12));
                let xmap = cat(&[vbits(0, 6), vbits(12, nt)]);
                let mut outs = vec![];
                for (j, pair) in mg.iter().enumerate() {
                    let a = g.read(&c, pair[0], xmap.clone());
                    let b = g.read(&c, pair[1], xmap.clone());
                    let x = g.mul(pos, a);
                    let y = g.mul(neg, b);
                    let o = g.lin(Fp::ONE, &[(x, Fp::ONE), (y, Fp::ONE)]);
                    outs.push(g.out(&mut c, ln(&format!("out leaf fam {j}")), o));
                }
                g.finish(&mut c);
                outs
            };
            let oroots = tree(&mut c, &ln("out"), oleaves, 6, 6 + nt);
            // residual: z = x + round(raw / 10) over (i, t)
            let nz = 6 + nt;
            let (rx, rh) = digit_stack(&mut c, &ln("correction"), nz, &m9, &oroots, 10_000, 4, |i, g, c, oh| match i {
                0 => {
                    let c1 = ge(g, oh, 5);
                    let c0 = ge(g, oh, 6);
                    vec![g.out(c, ln("correction c1"), c1), g.out(c, ln("correction c0"), c0)]
                }
                _ => out10(g, c, &ln(&format!("correction digit{i}")), oh).to_vec(),
            });
            let zch: Vec<Arr> = {
                let mut g = Gb::new(ln("residual characters"), nz, Kind::Point);
                let idm = vbits(0, nz);
                let r = CorrIn {
                    c1: g.read(&c, rx[0][0], idm.clone()),
                    c0: g.read(&c, rx[0][1], idm.clone()),
                    oh1: std::array::from_fn(|x| g.read(&c, rx[1][x], idm.clone())),
                    oh2: std::array::from_fn(|x| g.read(&c, rx[2][x], idm.clone())),
                    oh3: std::array::from_fn(|x| g.read(&c, rx[3][x], idm.clone())),
                    h: g.read(&c, rh.unwrap(), idm.clone()),
                };
                let xch: Vec<usize> = z6
                    .iter()
                    .map(|&fam| {
                        let x = g.read(&c, xc[fam_idx(&m9, fam)][0], idm.clone());
                        g.lin(Fp::ONE, &[(x, Fp::ONE)])
                    })
                    .collect();
                let zc = z_chars(&mut g, &r, &xch, &z6);
                let outs = zc.iter().enumerate().map(|(j, &o)| g.out(&mut c, ln(&format!("z char fam {j}")), o)).collect();
                g.finish(&mut c);
                outs
            };
            let (zx, _) = digit_stack(&mut c, &ln("residual"), nz, &z6, &zch, 0, 3, |i, g, c, oh| {
                out10(g, c, &ln(&format!("z digit{i}")), oh)
            });
            let last = l == LAYERS - 1;
            let (sch, cand0, cand1, vals) = {
                let mut g = Gb::new(ln("residual readouts"), nz, Kind::Point);
                let idm = vbits(0, nz);
                let z0 = read10(&mut g, &c, &zx[0], &idm);
                let z1 = read10(&mut g, &c, &zx[1], &idm);
                let z2 = read10(&mut g, &c, &zx[2], &idm);
                let o = za_level(&mut g, &z0, &z1, &z2, &m9);
                let sch: Vec<Arr> =
                    o.sch.iter().enumerate().map(|(j, &n)| g.out(&mut c, ln(&format!("|z| char fam {j}")), n)).collect();
                let name = |c: &mut Circuit, g: &mut Gb, tag: &str, v: &Vec<[usize; 2]>| -> Vec<[Arr; 2]> {
                    v.iter()
                        .enumerate()
                        .map(|(j, p)| std::array::from_fn(|s| g.out(c, ln(&format!("{tag} fam {j} sign {s}")), p[s])))
                        .collect()
                };
                let c0 = name(&mut c, &mut g, "candidate e=0", &o.cand0);
                let c1 = name(&mut c, &mut g, "candidate e=1", &o.cand1);
                let vals = if last {
                    Some((g.out(&mut c, ln("candidate value e=0"), o.val0), g.out(&mut c, ln("candidate value e=1"), o.val1)))
                } else {
                    None
                };
                g.finish(&mut c);
                (sch, c0, c1, vals)
            };
            let sroots = tree(&mut c, &ln("norm sum"), sch, 3, 3 + nt);
            let (_, e) = digit_stack(&mut c, &ln("norm threshold"), 3 + nt, &m9, &sroots, 9_599, 4, |_, _, _, _| ());
            let e = e.unwrap();
            xc = {
                let mut g = Gb::new(ln("layer output"), nz, Kind::Point);
                let idm = vbits(0, nz);
                let en = g.read(&c, e, cat(&[vbits(3, 3), vbits(6, nt)]));
                let outs: Vec<[Arr; 2]> = (0..m9.len())
                    .map(|j| {
                        std::array::from_fn(|s| {
                            let a = g.read(&c, cand0[j][s], idm.clone());
                            let b = g.read(&c, cand1[j][s], idm.clone());
                            let o = g.select(en, a, b);
                            g.out(&mut c, ln(&format!("x out char fam {j} sign {s}")), o)
                        })
                    })
                    .collect();
                if let Some((v0, v1)) = vals {
                    let a = g.read(&c, v0, idm.clone());
                    let b = g.read(&c, v1, idm.clone());
                    let o = g.select(en, a, b);
                    xval = g.out(&mut c, ln("x out value"), o);
                }
                g.finish(&mut c);
                outs
            };
        }
        // head: masked logits over (v, t), as a contraction over (j, t)
        let out = {
            let mut g = Gb::new("head", 6 + nt, Kind::Contract);
            let mkn = g.read(&c, mk, cat(&[kbits(9, nt), vbits(6, nt)]));
            let ph = g.read(&c, pos_head, cat(&[vbits(0, 6), kbits(0, 9)]));
            let nh = g.read(&c, neg_head, cat(&[vbits(0, 6), kbits(0, 9)]));
            let xv = g.read(&c, xval, vbits(0, 6 + nt));
            let bs = g.read(&c, bias, kbits(0, 9));
            let w = g.sub(ph, nh);
            let wx = g.mul(w, xv);
            let inner = g.lin(Fp::ZERO, &[(wx, Fp::ONE), (bs, Fp(64).inv())]);
            let o = g.mul(mkn, inner);
            let out = g.out_n(&mut c, "masked logits", 9 + nt, o);
            let (ph, nh, bias, mk, xval) = (pos_head, neg_head, bias, mk, xval);
            g.native = Some(Arc::new(move |tabs: &[Vec<Fp>]| {
                let mut y = vec![Fp::ZERO; 1 << (9 + nt)];
                for t in 0..1usize << nt {
                    if tabs[mk][t + (t << nt)] == Fp::ZERO {
                        continue;
                    }
                    for v in 0..VOCAB {
                        let mut acc = tabs[bias][v];
                        for j in 0..DIM {
                            let w = tabs[ph][j + 64 * v].sub(tabs[nh][j + 64 * v]);
                            acc = acc.add(w.mul(tabs[xval][j + 64 * t]));
                        }
                        y[v + (t << 9)] = acc;
                    }
                }
                vec![y]
            }));
            g.finish(&mut c);
            out
        };
        Hand {
            circ: c,
            nt,
            pos_in,
            neg_in,
            pos_out,
            neg_out,
            pos_head,
            neg_head,
            bias,
            emb,
            msk,
            sel_a,
            sel_g,
            hp,
            kern,
            mk,
            xval,
            out,
        }
    }

    /// Tables of every external array for the given book, tokens and output positions.
    pub fn tables(&self, model: &HandModel, tokens: &[usize], positions: &[usize]) -> Vec<Vec<Fp>> {
        let nt = self.nt;
        let tn = 1usize << nt;
        assert!(tokens.len() <= tn);
        let mut tabs: Vec<Vec<Fp>> = vec![vec![]; self.circ.arrs.len()];
        let signs = |pos: &mut Vec<Fp>, neg: &mut Vec<Fp>, idx: usize, s: i8| {
            if s == 1 {
                pos[idx] = Fp::ONE
            } else if s == -1 {
                neg[idx] = Fp::ONE
            }
        };
        for l in 0..LAYERS {
            let (mut p, mut n) = (vec![Fp::ZERO; 1 << 13], vec![Fp::ZERO; 1 << 13]);
            let w = &model.matrices()[2 * l];
            for r in 0..PROJ {
                for j in 0..DIM {
                    signs(&mut p, &mut n, j + 64 * unit_of_row(r), w.signs()[r * DIM + j]);
                }
            }
            tabs[self.pos_in[l]] = p;
            tabs[self.neg_in[l]] = n;
            let (mut p, mut n) = (vec![Fp::ZERO; 1 << 12], vec![Fp::ZERO; 1 << 12]);
            let w = &model.matrices()[2 * l + 1];
            for i in 0..DIM {
                for col in 0..MIX {
                    signs(&mut p, &mut n, col_of_mix(col) + 64 * i, w.signs()[i * MIX + col]);
                }
            }
            tabs[self.pos_out[l]] = p;
            tabs[self.neg_out[l]] = n;
        }
        let (mut p, mut n) = (vec![Fp::ZERO; 1 << 15], vec![Fp::ZERO; 1 << 15]);
        let w = &model.matrices()[2 * LAYERS];
        for v in 0..VOCAB {
            for j in 0..DIM {
                signs(&mut p, &mut n, j + 64 * v, w.signs()[v * DIM + j]);
            }
        }
        tabs[self.pos_head] = p;
        tabs[self.neg_head] = n;
        tabs[self.bias] = model.bias().iter().map(|&b| Fp::new(b as i64)).collect();
        let size = 64 * tn;
        let mut en = vec![Fp::ZERO; size];
        let mut et = vec![vec![Fp::ZERO; size]; 10];
        let mut eu = vec![vec![Fp::ZERO; size]; 10];
        for t in 0..tn {
            let tok = tokens.get(t).copied().unwrap_or(0);
            for j in 0..DIM {
                let e = model.embeddings()[tok * DIM + j] as i64;
                let idx = j + 64 * t;
                en[idx] = Fp((e < 0) as u32);
                et[(e.abs() / 10) as usize][idx] = Fp::ONE;
                eu[(e.abs() % 10) as usize][idx] = Fp::ONE;
            }
        }
        tabs[self.emb.n] = en;
        for x in 0..10 {
            tabs[self.emb.t[x]] = std::mem::take(&mut et[x]);
            tabs[self.emb.u[x]] = std::mem::take(&mut eu[x]);
        }
        tabs[self.msk] = (0..64).map(|j| Fp((j < SHIFTED) as u32)).collect();
        tabs[self.sel_a] = (0..64).map(|j| Fp((j < 8) as u32)).collect();
        tabs[self.sel_g] = (0..64).map(|j| Fp((j >= 32) as u32)).collect();
        for l in 0..LAYERS {
            let lag = 1usize << l;
            tabs[self.hp[l]] = (0..tn).map(|t| Fp((t >= lag) as u32)).collect();
            let mut k = vec![Fp::ZERO; tn * tn];
            for s in 0..tn {
                if s + lag < tn {
                    k[(s + lag) + (s << nt)] = Fp::ONE;
                }
            }
            tabs[self.kern[l]] = k;
        }
        let mut m = vec![Fp::ZERO; tn * tn];
        for &t in positions {
            assert!(t < tokens.len());
            m[t + (t << nt)] = Fp::ONE;
        }
        tabs[self.mk] = m;
        tabs
    }

    /// The verifier's closed forms for the public arrays.
    pub fn public<F: Fld>(&self, arr: Arr, pt: &[F], positions: &[usize]) -> F {
        let nt = self.nt;
        let one = F::one();
        if arr == self.msk {
            // j < 24: not bit 5, and not both of bits 3 and 4
            return one.sub(pt[5]).mul(one.sub(pt[3].mul(pt[4])));
        }
        if arr == self.sel_a {
            return one.sub(pt[3]).mul(one.sub(pt[4])).mul(one.sub(pt[5]));
        }
        if arr == self.sel_g {
            return pt[5];
        }
        if let Some(l) = self.hp.iter().position(|&a| a == arr) {
            // t >= 2^l: some bit at or above l is set
            let mut none = one;
            for b in l..nt {
                none = none.mul(one.sub(pt[b]));
            }
            return if l >= nt { F::zero() } else { one.sub(none) };
        }
        let eqb = |x: F, y: F| {
            let xy = x.mul(y);
            one.sub(x).sub(y).add(xy).add(xy)
        };
        if let Some(l) = self.kern.iter().position(|&a| a == arr) {
            // [a = s + 2^l] with a = pt[..nt], s = pt[nt..]
            let (a, s) = pt.split_at(nt);
            if l >= nt {
                return F::zero();
            }
            let mut low = one;
            for i in 0..l {
                low = low.mul(eqb(a[i], s[i]));
            }
            // increment of the bits from l upward: s has a run of ones then a zero
            let mut suffix = vec![one; nt + 1];
            for i in (l..nt).rev() {
                suffix[i] = suffix[i + 1].mul(eqb(a[i], s[i]));
            }
            let mut prefix = one;
            let mut acc = F::zero();
            for k in l..nt {
                let step = one.sub(s[k]).mul(a[k]);
                acc = acc.add(prefix.mul(step).mul(suffix[k + 1]));
                prefix = prefix.mul(s[k].mul(one.sub(a[k])));
            }
            return low.mul(acc);
        }
        if arr == self.mk {
            let (a, r) = pt.split_at(nt);
            let p1: Vec<F> = (0..nt).map(|i| a[i].mul(r[i])).collect();
            let p0: Vec<F> = (0..nt).map(|i| one.sub(a[i]).mul(one.sub(r[i]))).collect();
            let mut acc = F::zero();
            for &t in positions {
                let mut w = one;
                for i in 0..nt {
                    let f = if t >> i & 1 == 1 { p1[i] } else { p0[i] };
                    w = if i == 0 { f } else { w.mul(f) };
                }
                acc = acc.add(w);
            }
            return acc;
        }
        panic!("not a public array")
    }
}

#[cfg(test)]
pub mod tests_support {
    use super::*;
    pub fn model() -> HandModel {
        HandModel::load(serde_json::from_str(include_str!("../../examples/hand_stories_model.json")).unwrap()).unwrap()
    }
    /// A story the model itself continues from beginning-of-story: greedy
    /// decoding, except that every fourth token is a lower-ranked choice
    /// picked by the seed. (Uniformly random ids drive this model's residual
    /// stream to zero, which would exercise nothing.)
    pub fn tokens(n: usize, seed: u64) -> Vec<usize> {
        let m = model();
        let mut v = vec![1usize];
        while v.len() < n {
            let y = forward(&m, &v).pop().unwrap();
            let mut order: Vec<usize> = (0..VOCAB).collect();
            order.sort_by_key(|&i| (std::cmp::Reverse(y[i]), std::cmp::Reverse(i)));
            let rank = if v.len() % 4 == 3 { 1 + ((seed as usize + v.len()) % 3) } else { 0 };
            v.push(order[rank]);
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::tests_support::*;
    use super::*;
    use crate::hand_model::{Desk, Ledger, State};
    #[test]
    fn plain_forward_matches_the_worksheet_desk() {
        let m = model();
        let desk = Desk::new(&m, [3; 32]);
        for seed in [1u64, 2] {
            let toks = tokens(20, seed);
            let want = forward(&m, &toks);
            let mut st = State::default();
            for (t, &tok) in toks.iter().enumerate() {
                let y = desk.step(&mut st, tok, &mut Ledger::default(), |_, a| Ok(a.to_vec())).unwrap();
                let y: Vec<i64> = y.iter().map(|&v| v as i64).collect();
                assert_eq!(y, want[t], "position {t}");
            }
        }
    }
    #[test]
    fn circuit_computes_the_model_and_public_forms_match_tables() {
        let m = model();
        for (nt, seed, len) in [(0usize, 5u64, 1usize), (2, 6, 4), (4, 7, 13)] {
            let toks = tokens(len, seed);
            let positions: Vec<usize> = (0..len).collect();
            let hand = Hand::build(nt);
            let mut tabs = hand.tables(&m, &toks, &positions);
            hand.circ.fill(&mut tabs);
            let want = forward(&m, &toks);
            if len > 1 {
                // the fixture is not degenerate: the last layer's output differs between positions
                let x = |t: usize| -> Vec<Fp> { (0..64).map(|j| tabs[hand.xval][j + 64 * t]).collect() };
                assert!(x(0) != x(len - 1) && x(len - 1).iter().filter(|v| **v != Fp::ZERO).count() > 16);
            }
            for t in 0..len {
                for v in 0..VOCAB {
                    assert_eq!(tabs[hand.out][v + (t << 9)], Fp::new(want[t][v]), "nt {nt} position {t} token {v}");
                }
            }
            // closed forms agree with the tables at random points
            let mut s = 11u64;
            let mut rnd = || {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                Fp(((s >> 33) % P as u64) as u32)
            };
            let mut pubs = vec![hand.msk, hand.sel_a, hand.sel_g, hand.mk];
            pubs.extend(&hand.hp);
            pubs.extend(&hand.kern);
            for a in pubs {
                let n = hand.circ.arrs[a].n;
                let pt: Vec<Fp> = (0..n).map(|_| rnd()).collect();
                let w = eq_table(&pt);
                let mut direct = Fp::ZERO;
                for (x, y) in w.iter().zip(&tabs[a]) {
                    direct = direct.add(x.mul(*y));
                }
                assert_eq!(hand.public(a, &pt, &positions), direct, "public array {}", hand.circ.arrs[a].name);
            }
        }
    }
}
