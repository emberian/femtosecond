//! A commitment-free interactive proof for layered circuits whose gates are
//! polynomials applied pointwise (Goldwasser-Kalai-Rothblum 2008, in the
//! multilinear form of Thaler 2013). Every array is a deterministic function
//! of arrays below it, so a claim about one evaluation of its multilinear
//! extension is reduced by one sum-check to claims about the arrays it reads.
//! Nothing is committed: the last claims are about public arrays and the
//! printed weight book, which the verifier evaluates alone.
use super::field::*;
use rayon::prelude::*;
use std::sync::Arc;

pub type Arr = usize;

/// Where a coordinate of a read array comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bit {
    /// Variable i of the reading group.
    V(usize),
    /// A constant (0, 1, or any field element such as 1/2).
    C(Fp),
    /// Coordinate k of the point at which the output array is claimed (contractions only).
    K(usize),
}

#[derive(Clone, Debug)]
pub enum Node {
    Ref(usize),
    Const(Fp),
    Lin(Fp, Vec<(usize, Fp)>),
    Mul(usize, usize),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// out(x) = G(reads(x)) for every Boolean x: the claim at z is the sum over x of eq(z, x) G.
    Point,
    /// out(o) = sum over s of G(reads(o, s)), with G multilinear in o: the claim at z is the sum over s.
    Contract,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Source {
    Gate(usize),
    /// Part of the printed model: claims are settled in the final scan.
    Book,
    /// A fixed public array the verifier evaluates by formula.
    Public,
}

pub struct ArrInfo {
    pub name: String,
    pub n: usize,
    pub src: Source,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefSpec {
    pub arr: Arr,
    pub map: Vec<Bit>,
}

pub type Native = Arc<dyn Fn(&[Vec<Fp>]) -> Vec<Vec<Fp>> + Send + Sync>;

pub struct Group {
    pub name: String,
    pub n: usize,
    pub kind: Kind,
    pub refs: Vec<RefSpec>,
    pub nodes: Vec<Node>,
    pub outs: Vec<(Arr, usize)>,
    pub deg: usize,
    pub native: Option<Native>,
}

#[derive(Default)]
pub struct Circuit {
    pub arrs: Vec<ArrInfo>,
    pub groups: Vec<Group>,
}

/// Arithmetic over which gate formulas are written once and used three ways:
/// to build a group, to compute values directly, and to count operations.
pub trait Alg {
    type V: Copy;
    fn konst(&mut self, c: Fp) -> Self::V;
    fn lin(&mut self, c0: Fp, terms: &[(Self::V, Fp)]) -> Self::V;
    fn mul(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn add(&mut self, a: Self::V, b: Self::V) -> Self::V {
        self.lin(Fp::ZERO, &[(a, Fp::ONE), (b, Fp::ONE)])
    }
    fn sub(&mut self, a: Self::V, b: Self::V) -> Self::V {
        self.lin(Fp::ZERO, &[(a, Fp::ONE), (b, Fp(P - 1))])
    }
    fn scale(&mut self, a: Self::V, c: Fp) -> Self::V {
        self.lin(Fp::ZERO, &[(a, c)])
    }
    fn one_minus(&mut self, a: Self::V) -> Self::V {
        self.lin(Fp::ONE, &[(a, Fp(P - 1))])
    }
    fn sum(&mut self, xs: &[Self::V]) -> Self::V {
        let t: Vec<_> = xs.iter().map(|&x| (x, Fp::ONE)).collect();
        self.lin(Fp::ZERO, &t)
    }
    /// a + s (b - a)
    fn select(&mut self, s: Self::V, a: Self::V, b: Self::V) -> Self::V {
        let d = self.sub(b, a);
        let m = self.mul(s, d);
        self.add(a, m)
    }
}

/// Direct evaluation over any field.
pub struct Direct<F: Fld>(pub std::marker::PhantomData<F>);
impl<F: Fld> Direct<F> {
    pub fn new() -> Self {
        Direct(std::marker::PhantomData)
    }
}
impl<F: Fld> Default for Direct<F> {
    fn default() -> Self {
        Self::new()
    }
}
impl<F: Fld> Alg for Direct<F> {
    type V = F;
    fn konst(&mut self, c: Fp) -> F {
        F::from_fp(c)
    }
    fn lin(&mut self, c0: Fp, terms: &[(F, Fp)]) -> F {
        let mut acc = F::from_fp(c0);
        for &(v, c) in terms {
            acc = acc.add(v.smul(c));
        }
        acc
    }
    fn mul(&mut self, a: F, b: F) -> F {
        a.mul(b)
    }
}

/// Builds one group as a straight-line program over its reads.
pub struct Gb {
    pub name: String,
    pub n: usize,
    pub kind: Kind,
    pub refs: Vec<RefSpec>,
    pub nodes: Vec<Node>,
    pub degs: Vec<usize>,
    pub outs: Vec<(Arr, usize)>,
    pub native: Option<Native>,
}
impl Gb {
    pub fn new(name: impl Into<String>, n: usize, kind: Kind) -> Self {
        Gb {
            name: name.into(),
            n,
            kind,
            refs: vec![],
            nodes: vec![],
            degs: vec![],
            outs: vec![],
            native: None,
        }
    }
    pub fn read(&mut self, circ: &Circuit, arr: Arr, map: Vec<Bit>) -> usize {
        assert_eq!(map.len(), circ.arrs[arr].n, "map arity for {}", circ.arrs[arr].name);
        for b in &map {
            match *b {
                Bit::V(i) => assert!(i < self.n),
                Bit::K(_) => assert!(self.kind == Kind::Contract),
                Bit::C(_) => {}
            }
        }
        let spec = RefSpec { arr, map };
        let k = match self.refs.iter().position(|r| *r == spec) {
            Some(k) => k,
            None => {
                self.refs.push(spec);
                self.refs.len() - 1
            }
        };
        if let Some(i) = self.nodes.iter().position(|n| matches!(n, Node::Ref(j) if *j == k)) {
            return i;
        }
        self.nodes.push(Node::Ref(k));
        self.degs.push(1);
        self.nodes.len() - 1
    }
    /// Declare an output array with the group's own arity (pointwise groups).
    pub fn out(&mut self, circ: &mut Circuit, name: impl Into<String>, node: usize) -> Arr {
        assert!(self.kind == Kind::Point);
        let n = self.n;
        self.out_n(circ, name, n, node)
    }
    pub fn out_n(&mut self, circ: &mut Circuit, name: impl Into<String>, n: usize, node: usize) -> Arr {
        let g = circ.groups.len();
        circ.arrs.push(ArrInfo { name: name.into(), n, src: Source::Gate(g) });
        let a = circ.arrs.len() - 1;
        self.outs.push((a, node));
        a
    }
    pub fn finish(self, circ: &mut Circuit) {
        let deg = self.outs.iter().map(|&(_, n)| self.degs[n]).max().unwrap_or(0);
        for &(a, _) in &self.outs {
            assert_eq!(circ.arrs[a].src, Source::Gate(circ.groups.len()));
        }
        circ.groups.push(Group {
            name: self.name,
            n: self.n,
            kind: self.kind,
            refs: self.refs,
            nodes: self.nodes,
            outs: self.outs,
            deg,
            native: self.native,
        });
    }
}
impl Alg for Gb {
    type V = usize;
    fn konst(&mut self, c: Fp) -> usize {
        self.nodes.push(Node::Const(c));
        self.degs.push(0);
        self.nodes.len() - 1
    }
    fn lin(&mut self, c0: Fp, terms: &[(usize, Fp)]) -> usize {
        let t: Vec<(usize, Fp)> = terms.iter().copied().filter(|&(_, c)| c != Fp::ZERO).collect();
        let d = t.iter().map(|&(n, _)| self.degs[n]).max().unwrap_or(0);
        self.nodes.push(Node::Lin(c0, t));
        self.degs.push(d);
        self.nodes.len() - 1
    }
    fn mul(&mut self, a: usize, b: usize) -> usize {
        self.nodes.push(Node::Mul(a, b));
        self.degs.push(self.degs[a] + self.degs[b]);
        self.nodes.len() - 1
    }
}

impl Circuit {
    pub fn ext(&mut self, name: impl Into<String>, n: usize, src: Source) -> Arr {
        assert!(matches!(src, Source::Book | Source::Public));
        self.arrs.push(ArrInfo { name: name.into(), n, src });
        self.arrs.len() - 1
    }
    /// Compute every gate array from the external tables already placed in `tabs`.
    pub fn fill(&self, tabs: &mut Vec<Vec<Fp>>) {
        tabs.resize(self.arrs.len(), vec![]);
        for g in &self.groups {
            let outs: Vec<Vec<Fp>> = if let Some(f) = &g.native {
                f(tabs)
            } else {
                match g.kind {
                    Kind::Point => {
                        let rt: Vec<Vec<Fp>> = g
                            .refs
                            .iter()
                            .map(|r| materialize::<Fp>(&tabs[r.arr], &r.map, g.n, &[]))
                            .collect();
                        eval_tables(g, &rt)
                    }
                    Kind::Contract => {
                        let mut outs: Vec<Vec<Fp>> =
                            g.outs.iter().map(|&(a, _)| vec![Fp::ZERO; 1 << self.arrs[a].n]).collect();
                        for (oi, &(a, node)) in g.outs.iter().enumerate() {
                            let no = self.arrs[a].n;
                            for o in 0..1usize << no {
                                let k: Vec<Fp> = (0..no).map(|b| Fp((o >> b & 1) as u32)).collect();
                                let rt: Vec<Vec<Fp>> = g
                                    .refs
                                    .iter()
                                    .map(|r| materialize::<Fp>(&tabs[r.arr], &r.map, g.n, &k))
                                    .collect();
                                let mut buf = vec![Fp::ZERO; g.nodes.len()];
                                let mut vals = vec![Fp::ZERO; g.refs.len()];
                                let mut acc = Fp::ZERO;
                                for s in 0..1usize << g.n {
                                    for (v, t) in vals.iter_mut().zip(&rt) {
                                        *v = t[s];
                                    }
                                    eval_slp(&g.nodes, &vals, &mut buf);
                                    acc = acc.add(buf[node]);
                                }
                                outs[oi][o] = acc;
                            }
                        }
                        outs
                    }
                }
            };
            assert_eq!(outs.len(), g.outs.len());
            for (&(a, _), t) in g.outs.iter().zip(outs) {
                assert_eq!(t.len(), 1 << self.arrs[a].n, "table size of {}", self.arrs[a].name);
                tabs[a] = t;
            }
        }
    }
}

pub fn eval_slp<F: Fld>(nodes: &[Node], refs: &[F], buf: &mut [F]) {
    for (i, n) in nodes.iter().enumerate() {
        buf[i] = match n {
            Node::Ref(k) => refs[*k],
            Node::Const(c) => F::from_fp(*c),
            Node::Lin(c0, t) => {
                let mut acc = F::from_fp(*c0);
                for &(j, c) in t {
                    acc = acc.add(buf[j].smul(c));
                }
                acc
            }
            Node::Mul(a, b) => buf[*a].mul(buf[*b]),
        };
    }
}

fn eval_tables(g: &Group, rt: &[Vec<Fp>]) -> Vec<Vec<Fp>> {
    let size = 1usize << g.n;
    let cols: Vec<Vec<Fp>> = (0..size)
        .into_par_iter()
        .map_init(
            || (vec![Fp::ZERO; g.nodes.len()], vec![Fp::ZERO; g.refs.len()]),
            |(buf, vals), x| {
                for (v, t) in vals.iter_mut().zip(rt) {
                    *v = t[x];
                }
                eval_slp(&g.nodes, vals, buf);
                g.outs.iter().map(|&(_, n)| buf[n]).collect::<Vec<Fp>>()
            },
        )
        .collect();
    (0..g.outs.len()).map(|o| cols.iter().map(|c| c[o]).collect()).collect()
}

/// The table of a read over the reading group's Boolean domain. Coordinates
/// fixed to non-Boolean constants or to claim coordinates are interpolated.
pub fn materialize<F: Fld>(src: &[Fp], map: &[Bit], n: usize, kvals: &[F]) -> Vec<F> {
    assert_eq!(src.len(), 1 << map.len());
    let mut base = 0usize;
    let mut vbits: Vec<(usize, usize)> = vec![];
    let mut soft: Vec<(usize, F)> = vec![];
    for (sb, b) in map.iter().enumerate() {
        match *b {
            Bit::V(i) => vbits.push((i, sb)),
            Bit::C(c) if c == Fp::ZERO => {}
            Bit::C(c) if c == Fp::ONE => base |= 1 << sb,
            Bit::C(c) => soft.push((sb, F::from_fp(c))),
            Bit::K(k) => {
                let w = kvals[k];
                if w == F::zero() {
                } else if w == F::one() {
                    base |= 1 << sb
                } else {
                    soft.push((sb, w))
                }
            }
        }
    }
    let wt: Vec<F> = eq_table(&soft.iter().map(|&(_, w)| w).collect::<Vec<F>>());
    let spread: Vec<usize> = (0..wt.len())
        .map(|s| {
            let mut m = 0;
            for (j, &(sb, _)) in soft.iter().enumerate() {
                if s >> j & 1 == 1 {
                    m |= 1 << sb;
                }
            }
            m
        })
        .collect();
    (0..1usize << n)
        .into_par_iter()
        .map(|x| {
            let mut idx = base;
            for &(i, sb) in &vbits {
                idx |= (x >> i & 1) << sb;
            }
            if soft.is_empty() {
                F::from_fp(src[idx])
            } else {
                let mut acc = F::zero();
                for (s, &w) in wt.iter().enumerate() {
                    let v = src[idx | spread[s]];
                    if v != Fp::ZERO {
                        acc = acc.add(w.smul(v));
                    }
                }
                acc
            }
        })
        .collect()
}

/// One step of the dialogue: a prover message or a verifier coin.
#[derive(Clone, Debug, PartialEq)]
pub enum Ev<E> {
    P(Vec<E>),
    V(E),
}

#[derive(Clone, Debug)]
pub struct Claim<F> {
    pub point: Vec<F>,
    pub value: F,
}

fn map_point<F: Fld>(map: &[Bit], r: &[F], k: &[F]) -> Vec<F> {
    map.iter()
        .map(|b| match *b {
            Bit::V(i) => r[i],
            Bit::C(c) => F::from_fp(c),
            Bit::K(j) => k[j],
        })
        .collect()
}

/// Claims on one group's outputs, grouped by point in order of first appearance.
struct Batch<F> {
    points: Vec<Vec<F>>,
    /// per point: (index into group.outs, claimed value)
    items: Vec<Vec<(usize, F)>>,
}
fn batch<F: Fld>(g: &Group, claims: &[Vec<Claim<F>>]) -> Batch<F> {
    let mut b = Batch { points: vec![], items: vec![] };
    for (oi, &(a, _)) in g.outs.iter().enumerate() {
        for c in &claims[a] {
            let p = match b.points.iter().position(|q| *q == c.point) {
                Some(p) => p,
                None => {
                    b.points.push(c.point.clone());
                    b.items.push(vec![]);
                    b.points.len() - 1
                }
            };
            b.items[p].push((oi, c.value));
        }
    }
    b
}
fn horner<F: Fld>(vals: impl DoubleEndedIterator<Item = F>, g: F) -> F {
    let mut acc: Option<F> = None;
    for v in vals.rev() {
        acc = Some(match acc {
            None => v,
            Some(a) => a.mul(g).add(v),
        });
    }
    acc.unwrap_or(F::zero())
}

fn add_claim<F: Fld>(claims: &mut [Vec<Claim<F>>], arr: Arr, point: Vec<F>, value: F) -> Result<(), String> {
    if let Some(c) = claims[arr].iter().find(|c| c.point == point) {
        if c.value != value {
            return Err("two different values claimed at one point".into());
        }
        return Ok(());
    }
    claims[arr].push(Claim { point, value });
    Ok(())
}

/// The distinct reads whose values the prover must supply at the end of a group:
/// (instance, ref) pairs, deduplicated by (array, point).
fn terminal_reads<F: Fld>(
    circ: &Circuit,
    g: &Group,
    r: &[F],
    kpoints: &[Vec<F>],
) -> (Vec<(Arr, Vec<F>)>, Vec<Vec<Option<usize>>>) {
    let mut list: Vec<(Arr, Vec<F>)> = vec![];
    let mut index = vec![];
    for kp in kpoints {
        let mut row = vec![];
        for rf in &g.refs {
            if circ.arrs[rf.arr].src == Source::Public {
                row.push(None);
                continue;
            }
            let pt = map_point(&rf.map, r, kp);
            let i = match list.iter().position(|(a, p)| *a == rf.arr && *p == pt) {
                Some(i) => i,
                None => {
                    list.push((rf.arr, pt));
                    list.len() - 1
                }
            };
            row.push(Some(i));
        }
        index.push(row);
    }
    (list, index)
}

fn vandermonde_inverse(d: usize) -> Vec<Vec<Fp>> {
    // rows: coefficient index, columns: evaluation index, for points 0..=d
    let n = d + 1;
    let mut a = vec![vec![Fp::ZERO; 2 * n]; n];
    for (i, row) in a.iter_mut().enumerate() {
        let x = Fp(i as u32);
        let mut pw = Fp::ONE;
        for cell in row.iter_mut().take(n) {
            *cell = pw;
            pw = pw.mul(x);
        }
        row[n + i] = Fp::ONE;
    }
    for c in 0..n {
        let p = (c..n).find(|&r| a[r][c] != Fp::ZERO).unwrap();
        a.swap(c, p);
        let inv = a[c][c].inv();
        for v in a[c].iter_mut() {
            *v = v.mul(inv);
        }
        for r in 0..n {
            if r != c && a[r][c] != Fp::ZERO {
                let f = a[r][c];
                for k in 0..2 * n {
                    let t = a[c][k].mul(f);
                    a[r][k] = a[r][k].sub(t);
                }
            }
        }
    }
    a.into_iter().map(|row| row[n..].to_vec()).collect()
}

/// The honest prover. `coin` is the verifier's die; `tamper` may alter a message
/// before it is sent (the prover then carries on from its own honest state).
pub fn prove<E: Fld>(
    circ: &Circuit,
    tabs: &[Vec<Fp>],
    out: Arr,
    z: Vec<E>,
    v0: E,
    coin: &mut dyn FnMut() -> E,
    tamper: &mut dyn FnMut(usize, &mut Vec<E>),
    log: &mut Vec<Ev<E>>,
) {
    let mut claims: Vec<Vec<Claim<E>>> = vec![vec![]; circ.arrs.len()];
    claims[out].push(Claim { point: z, value: v0 });
    let mut send = |log: &mut Vec<Ev<E>>, mut m: Vec<E>| {
        tamper(log.len(), &mut m);
        log.push(Ev::P(m));
    };
    for g in circ.groups.iter().rev() {
        let b = batch(g, &claims);
        if b.points.is_empty() {
            continue;
        }
        let mut delta = vec![E::one()];
        for _ in 1..b.points.len() {
            let c = coin();
            log.push(Ev::V(c));
            delta.push(c);
        }
        let gamma = if b.items.iter().any(|i| i.len() > 1) {
            let c = coin();
            log.push(Ev::V(c));
            c
        } else {
            E::one()
        };
        // weight of each claimed output, per point
        let weights: Vec<Vec<(usize, E)>> = b
            .items
            .iter()
            .zip(&delta)
            .map(|(items, &d)| {
                let mut w = d;
                items
                    .iter()
                    .map(|&(oi, _)| {
                        let cur = w;
                        w = w.mul(gamma);
                        (g.outs[oi].1, cur)
                    })
                    .collect()
            })
            .collect();
        let size = 1usize << g.n;
        // instance tables
        let (inst, eqs): (Vec<Vec<Vec<E>>>, Vec<Vec<E>>) = match g.kind {
            Kind::Point => {
                let rt = g.refs.iter().map(|r| materialize::<E>(&tabs[r.arr], &r.map, g.n, &[])).collect();
                (vec![rt], b.points.iter().map(|p| eq_table(p)).collect())
            }
            Kind::Contract => (
                b.points
                    .iter()
                    .map(|p| g.refs.iter().map(|r| materialize::<E>(&tabs[r.arr], &r.map, g.n, p)).collect())
                    .collect(),
                vec![],
            ),
        };
        let mut inst = inst;
        let mut eqs = eqs;
        let dmax = g.deg + if g.kind == Kind::Point { 1 } else { 0 };
        let vinv = vandermonde_inverse(dmax);
        let mut r: Vec<E> = vec![];
        let mut cur = size;
        for _ in 0..g.n {
            let half = cur / 2;
            let nref = g.refs.len();
            let evals: Vec<E> = (0..half)
                .into_par_iter()
                .fold(
                    || (vec![E::zero(); dmax + 1], vec![E::zero(); g.nodes.len()], vec![E::zero(); nref], vec![E::zero(); nref]),
                    |(mut acc, mut buf, mut vals, mut diff), h| {
                        match g.kind {
                            Kind::Point => {
                                let rt = &inst[0];
                                for k in 0..nref {
                                    vals[k] = rt[k][2 * h];
                                    diff[k] = rt[k][2 * h + 1].sub(vals[k]);
                                }
                                let mut e: Vec<(E, E)> =
                                    eqs.iter().map(|t| (t[2 * h], t[2 * h + 1].sub(t[2 * h]))).collect();
                                for a in acc.iter_mut() {
                                    eval_slp(&g.nodes, &vals, &mut buf);
                                    for (p, w) in weights.iter().enumerate() {
                                        let mut s = E::zero();
                                        for &(node, wt) in w {
                                            s = s.add(wt.mul(buf[node]));
                                        }
                                        *a = a.add(s.mul(e[p].0));
                                    }
                                    for k in 0..nref {
                                        vals[k] = vals[k].add(diff[k]);
                                    }
                                    for x in e.iter_mut() {
                                        x.0 = x.0.add(x.1);
                                    }
                                }
                            }
                            Kind::Contract => {
                                for (p, rt) in inst.iter().enumerate() {
                                    for k in 0..nref {
                                        vals[k] = rt[k][2 * h];
                                        diff[k] = rt[k][2 * h + 1].sub(vals[k]);
                                    }
                                    for a in acc.iter_mut() {
                                        eval_slp(&g.nodes, &vals, &mut buf);
                                        for &(node, wt) in &weights[p] {
                                            *a = a.add(wt.mul(buf[node]));
                                        }
                                        for k in 0..nref {
                                            vals[k] = vals[k].add(diff[k]);
                                        }
                                    }
                                }
                            }
                        }
                        (acc, buf, vals, diff)
                    },
                )
                .map(|(acc, _, _, _)| acc)
                .reduce(
                    || vec![E::zero(); dmax + 1],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x = x.add(y);
                        }
                        a
                    },
                );
            // coefficients, without the linear one
            let mut msg = vec![];
            for (ci, row) in vinv.iter().enumerate() {
                if ci == 1 {
                    continue;
                }
                let mut c = E::zero();
                for (e, &m) in evals.iter().zip(row) {
                    c = c.add(e.smul(m));
                }
                msg.push(c);
            }
            send(log, msg);
            let rj = coin();
            log.push(Ev::V(rj));
            r.push(rj);
            let fold = |t: &mut Vec<E>| {
                let n: Vec<E> = (0..half)
                    .into_par_iter()
                    .map(|h| {
                        let lo = t[2 * h];
                        lo.add(rj.mul(t[2 * h + 1].sub(lo)))
                    })
                    .collect();
                *t = n;
            };
            for rt in inst.iter_mut() {
                for t in rt.iter_mut() {
                    fold(t);
                }
            }
            for t in eqs.iter_mut() {
                fold(t);
            }
            cur = half;
        }
        let kpoints: Vec<Vec<E>> = match g.kind {
            Kind::Point => vec![vec![]],
            Kind::Contract => b.points.clone(),
        };
        let (list, index) = terminal_reads(circ, g, &r, &kpoints);
        let mut vals = vec![E::zero(); list.len()];
        for (ii, row) in index.iter().enumerate() {
            for (k, slot) in row.iter().enumerate() {
                if let Some(i) = slot {
                    vals[*i] = inst[ii][k][0];
                }
            }
        }
        send(log, vals.clone());
        for ((arr, pt), v) in list.into_iter().zip(vals) {
            // an honest prover never contradicts itself
            let _ = add_claim(&mut claims, arr, pt, v);
        }
    }
}

/// What the verifier did, counted.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub groups: u64,
    pub rounds: u64,
    pub coins: u64,
    pub received: u64,
    /// Sum over all random tests of the number of bad values of the coin.
    pub soundness_numerator: u64,
    pub ops_setup: Ops,
    pub ops_rounds: Ops,
    pub ops_terminal: Ops,
    pub per_group: Vec<GroupStat>,
}
#[derive(Clone, Debug)]
pub struct GroupStat {
    pub name: String,
    pub n: usize,
    pub degree: usize,
    pub claims: usize,
    pub received: usize,
    pub ops: Ops,
}

pub struct Reader<'a, E> {
    pub evs: &'a [Ev<E>],
    pub pos: usize,
}
impl<'a, E: Fld> Reader<'a, E> {
    pub fn coin(&mut self) -> Result<Cv<E>, String> {
        match self.evs.get(self.pos) {
            Some(Ev::V(c)) => {
                self.pos += 1;
                Ok(Cv(*c))
            }
            _ => Err("expected a verifier coin".into()),
        }
    }
    pub fn msg(&mut self, len: usize) -> Result<Vec<Cv<E>>, String> {
        match self.evs.get(self.pos) {
            Some(Ev::P(m)) if m.len() == len => {
                self.pos += 1;
                Ok(m.iter().map(|&x| Cv(x)).collect())
            }
            Some(Ev::P(_)) => Err("prover message of the wrong length".into()),
            _ => Err("expected a prover message".into()),
        }
    }
}

/// The verifier's side of the reduction. Returns the claims left on book arrays.
pub fn verify<E: Fld>(
    circ: &Circuit,
    out: Arr,
    z: Vec<Cv<E>>,
    v0: Cv<E>,
    rd: &mut Reader<E>,
    public: &dyn Fn(Arr, &[Cv<E>]) -> Cv<E>,
    st: &mut Stats,
) -> Result<Vec<(Arr, Claim<Cv<E>>)>, String> {
    type F<E> = Cv<E>;
    let mut claims: Vec<Vec<Claim<F<E>>>> = vec![vec![]; circ.arrs.len()];
    claims[out].push(Claim { point: z, value: v0 });
    for g in circ.groups.iter().rev() {
        let b = batch(g, &claims);
        if b.points.is_empty() {
            continue;
        }
        let o0 = ops_now();
        st.groups += 1;
        let nclaims: usize = b.items.iter().map(|i| i.len()).sum();
        let mut delta = vec![F::<E>::one()];
        for _ in 1..b.points.len() {
            delta.push(rd.coin()?);
            st.coins += 1;
        }
        let many = b.items.iter().any(|i| i.len() > 1);
        let gamma = if many {
            st.coins += 1;
            rd.coin()?
        } else {
            F::<E>::one()
        };
        if nclaims > 1 {
            st.soundness_numerator += nclaims as u64;
        }
        // the batched claim
        let mut c = F::<E>::zero();
        for (p, items) in b.items.iter().enumerate() {
            let h = horner(items.iter().map(|&(_, v)| v), gamma);
            c = if p == 0 { h } else { c.add(delta[p].mul(h)) };
        }
        let o1 = ops_now();
        let dmax = g.deg + if g.kind == Kind::Point { 1 } else { 0 };
        assert!(dmax >= 1);
        let mut r = vec![];
        let mut received = 0usize;
        for _ in 0..g.n {
            let m = rd.msg(dmax)?;
            received += m.len();
            // c1 = claim - 2 c0 - c2 - ... - cd
            let mut c1 = c.sub(m[0]).sub(m[0]);
            for &x in &m[1..] {
                c1 = c1.sub(x);
            }
            let rj = rd.coin()?;
            st.coins += 1;
            st.rounds += 1;
            st.soundness_numerator += dmax as u64;
            // Horner over c_d .. c_2, c_1, c_0
            let mut acc = F::<E>::zero();
            for (i, &x) in m[1..].iter().rev().enumerate() {
                acc = if i == 0 { x } else { acc.mul(rj).add(x) };
            }
            acc = if dmax >= 2 { acc.mul(rj).add(c1) } else { c1 };
            c = acc.mul(rj).add(m[0]);
            r.push(rj);
        }
        let o2 = ops_now();
        let kpoints: Vec<Vec<F<E>>> = match g.kind {
            Kind::Point => vec![vec![]],
            Kind::Contract => b.points.clone(),
        };
        let (list, index) = terminal_reads(circ, g, &r, &kpoints);
        let vals = rd.msg(list.len())?;
        received += vals.len();
        let mut total = F::<E>::zero();
        let mut buf = vec![F::<E>::zero(); g.nodes.len()];
        let mut outvals: Vec<Vec<F<E>>> = vec![];
        for (ii, row) in index.iter().enumerate() {
            let rv: Vec<F<E>> = row
                .iter()
                .enumerate()
                .map(|(k, slot)| match slot {
                    Some(i) => vals[*i],
                    None => public(g.refs[k].arr, &map_point(&g.refs[k].map, &r, &kpoints[ii])),
                })
                .collect();
            eval_slp(&g.nodes, &rv, &mut buf);
            outvals.push(g.outs.iter().map(|&(_, n)| buf[n]).collect());
        }
        for (p, items) in b.items.iter().enumerate() {
            let ov = &outvals[if g.kind == Kind::Point { 0 } else { p }];
            let mut h = horner(items.iter().map(|&(oi, _)| ov[oi]), gamma);
            if g.kind == Kind::Point {
                h = h.mul(eq_eval(&b.points[p], &r));
            }
            total = if p == 0 { h } else { total.add(delta[p].mul(h)) };
        }
        if total != c {
            return Err(format!("group {}: the final sum-check equation fails", g.name));
        }
        for ((arr, pt), v) in list.into_iter().zip(vals) {
            add_claim(&mut claims, arr, pt, v)?;
        }
        let o3 = ops_now();
        st.received += received as u64;
        st.ops_setup = st.ops_setup.plus(o1.minus(o0));
        st.ops_rounds = st.ops_rounds.plus(o2.minus(o1));
        st.ops_terminal = st.ops_terminal.plus(o3.minus(o2));
        st.per_group.push(GroupStat {
            name: g.name.clone(),
            n: g.n,
            degree: dmax,
            claims: nclaims,
            received,
            ops: o3.minus(o0),
        });
    }
    let mut left = vec![];
    for (a, cs) in claims.into_iter().enumerate() {
        match circ.arrs[a].src {
            Source::Book => left.extend(cs.into_iter().map(|c| (a, c))),
            Source::Public => assert!(cs.is_empty()),
            Source::Gate(_) => {}
        }
    }
    Ok(left)
}

#[cfg(test)]
mod tests {
    use super::*;
    type E = Ext<2>;
    fn lcg(s: &mut u64) -> Fp {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        Fp(((*s >> 33) % P as u64) as u32)
    }
    fn coin(s: &mut u64) -> E {
        Ext([lcg(s), lcg(s)])
    }
    fn mle(t: &[Fp], z: &[E]) -> E {
        let w = eq_table(z);
        let mut a = E::zero();
        for (x, y) in w.iter().zip(t) {
            a = a.add(x.smul(*y));
        }
        a
    }
    /// A toy circuit: a book array b over 3 bits; c(x) = b(x)^2 + 2 b(x0, x1, 1);
    /// d(y) = sum over x2 of c(y, x2) * pub(x2) as a contraction; e = d * d pointwise.
    fn toy() -> (Circuit, Arr, Arr, Arr) {
        let mut c = Circuit::default();
        let b = c.ext("b", 3, Source::Book);
        let pb = c.ext("pub", 1, Source::Public);
        let mut g = Gb::new("square", 3, Kind::Point);
        let x = g.read(&c, b, vec![Bit::V(0), Bit::V(1), Bit::V(2)]);
        let y = g.read(&c, b, vec![Bit::V(0), Bit::V(1), Bit::C(Fp(1))]);
        let xx = g.mul(x, x);
        let o = g.lin(Fp(0), &[(xx, Fp(1)), (y, Fp(2))]);
        let ca = g.out(&mut c, "c", o);
        g.finish(&mut c);
        let mut g = Gb::new("contract", 1, Kind::Contract);
        let x = g.read(&c, ca, vec![Bit::K(0), Bit::K(1), Bit::V(0)]);
        let w = g.read(&c, pb, vec![Bit::V(0)]);
        let o = g.mul(x, w);
        let d = g.out_n(&mut c, "d", 2, o);
        g.finish(&mut c);
        let mut g = Gb::new("top", 2, Kind::Point);
        let x = g.read(&c, d, vec![Bit::V(0), Bit::V(1)]);
        let h = g.read(&c, ca, vec![Bit::V(1), Bit::V(0), Bit::C(Fp((P + 1) / 2))]);
        let xx = g.mul(x, x);
        let o = g.add(xx, h);
        let e = g.out(&mut c, "e", o);
        g.finish(&mut c);
        (c, b, pb, e)
    }
    #[test]
    fn toy_circuit_accepts_and_rejects() {
        let (c, b, pb, e) = toy();
        let mut tabs = vec![vec![]; c.arrs.len()];
        tabs[b] = (0..8).map(|i| Fp(3 * i + 1)).collect();
        tabs[pb] = vec![Fp(5), Fp(9)];
        c.fill(&mut tabs);
        let mut s = 7u64;
        let z = vec![coin(&mut s), coin(&mut s)];
        let v0 = mle(&tabs[e], &z);
        let public = |a: Arr, pt: &[Cv<E>]| -> Cv<E> {
            assert_eq!(a, pb);
            Cv(mle(&[Fp(5), Fp(9)], &[pt[0].0]))
        };
        let run = |v0: E, bad: Option<usize>| -> Result<(), String> {
            let mut s2 = 99u64;
            let mut log = vec![];
            prove(
                &c,
                &tabs,
                e,
                z.clone(),
                v0,
                &mut || coin(&mut s2),
                &mut |i, m: &mut Vec<E>| {
                    if Some(i) == bad && !m.is_empty() {
                        m[0] = m[0].add(E::one())
                    }
                },
                &mut log,
            );
            let mut st = Stats::default();
            let mut rd = Reader { evs: &log, pos: 0 };
            let left = verify(&c, e, z.iter().map(|&x| Cv(x)).collect(), Cv(v0), &mut rd, &public, &mut st)?;
            if rd.pos != log.len() {
                return Err("trailing messages".into());
            }
            for (a, cl) in left {
                assert_eq!(a, b);
                let pt: Vec<E> = cl.point.iter().map(|x| x.0).collect();
                if mle(&tabs[b], &pt) != cl.value.0 {
                    return Err("book claim false".into());
                }
            }
            Ok(())
        };
        run(v0, None).unwrap();
        assert!(run(v0.add(E::one()), None).is_err());
        let mut s2 = 99u64;
        let mut log = vec![];
        prove(&c, &tabs, e, z.clone(), v0, &mut || coin(&mut s2), &mut |_, _| {}, &mut log);
        for (i, ev) in log.iter().enumerate() {
            if matches!(ev, Ev::P(m) if !m.is_empty()) {
                assert!(run(v0, Some(i)).is_err(), "tampered message {i} accepted");
            }
        }
    }
}
