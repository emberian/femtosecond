//! Public-coin protocols over the pencil field. The verifier owns all randomness.
//! A channel must finish publishing a message before asking for its challenge.
use crate::model::{ExpPostcard, ModelConfig, QuantizedWeights};
use crate::worksheet::{CrowdExecutionTrace, OutputMode};
use serde::{Deserialize, Serialize};
use std::fmt::{self, Display};
use std::ops::{Add, Mul, Neg, Sub};

pub const P: i64 = 999_983;
type Check<T> = Result<T, String>;
#[cfg(test)]
thread_local! {
    static PAPER_ADDS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    static PAPER_MULS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
}

/// Canonical coefficients in the basis 1,u,u² where u³=u+1.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct E([u32; 3]);
impl E {
    pub const ZERO: E = E([0, 0, 0]);
    pub const ONE: E = E([1, 0, 0]);
    pub fn new(x: [u32; 3]) -> Check<Self> {
        if x.iter().all(|&n| n < P as u32) {
            Ok(E(x))
        } else {
            Err("noncanonical field coefficient".into())
        }
    }
    pub fn int(n: i64) -> Self {
        E([n.rem_euclid(P) as u32, 0, 0])
    }
    fn affine(self, b: E, r: E) -> E {
        self + (b - self) * r
    }
}
impl Display for E {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({},{},{})", self.0[0], self.0[1], self.0[2])
    }
}
impl Add for E {
    type Output = E;
    fn add(self, b: E) -> E {
        #[cfg(test)]
        PAPER_ADDS.with(|n| n.set(n.get() + 1));
        E(std::array::from_fn(|i| {
            let v = self.0[i] + b.0[i];
            if v >= P as u32 {
                v - P as u32
            } else {
                v
            }
        }))
    }
}
impl Sub for E {
    type Output = E;
    fn sub(self, b: E) -> E {
        #[cfg(test)]
        PAPER_ADDS.with(|n| n.set(n.get() + 1));
        E(std::array::from_fn(|i| {
            let v = self.0[i] + P as u32 - b.0[i];
            if v >= P as u32 {
                v - P as u32
            } else {
                v
            }
        }))
    }
}
impl Neg for E {
    type Output = E;
    fn neg(self) -> E {
        E::ZERO - self
    }
}
impl Mul for E {
    type Output = E;
    fn mul(self, r: E) -> E {
        #[cfg(test)]
        PAPER_MULS.with(|n| n.set(n.get() + 1));
        let [a, b, c] = self.0.map(u64::from);
        let [d, e, f] = r.0.map(u64::from);
        let s = b * f + c * e;
        let t = c * f;
        E(
            [a * d + s, a * e + b * d + s + t, a * f + b * e + c * d + t]
                .map(|v| (v % P as u64) as u32),
        )
    }
}

pub trait Paper {
    fn proving(&self) -> bool;
    /// In live use the prover puts the entire row down here. A replayer reads the next row.
    fn row(&mut self, label: &str, honest: &[E]) -> Check<Vec<E>>;
    fn roll(&mut self, label: &str) -> Check<E>;
}
fn message(c: &mut impl Paper, label: &str, values: &[E]) -> Check<Vec<E>> {
    let v = c.row(label, values)?;
    if v.len() != values.len() || v.iter().any(|e| E::new(e.0).is_err()) {
        return Err(format!("bad {label} row"));
    }
    Ok(v)
}
fn coin(c: &mut impl Paper, label: &str) -> Check<E> {
    E::new(c.roll(label)?.0)
}
fn point(c: &mut impl Paper, label: &str, n: usize) -> Check<Vec<E>> {
    (0..n).map(|_| coin(c, label)).collect()
}
fn log(n: usize) -> usize {
    n.max(1).next_power_of_two().trailing_zeros() as usize
}
fn fold(a: &mut Vec<E>, r: E) {
    for i in 0..a.len() / 2 {
        a[i] = a[2 * i].affine(a[2 * i + 1], r)
    }
    a.truncate(a.len() / 2)
}
fn eq(a: &[E], b: &[E]) -> E {
    a.iter()
        .zip(b)
        .fold(E::ONE, |v, (&x, &y)| v * ((E::ONE - x).affine(x, y)))
}
fn basis(r: &[E]) -> Vec<E> {
    let mut v = vec![E::ONE];
    for &x in r {
        let n = v.len();
        v.resize(2 * n, E::ZERO);
        for j in 0..n {
            let a = v[j] * x;
            v[j + n] = a;
            v[j] = v[j] - a
        }
    }
    v
}
/// Read leaves in natural order. Only the recursive left siblings and point are live.
fn stream(r: &[E], next: &mut impl FnMut() -> E) -> E {
    try_stream(r, &mut || Ok::<E, std::convert::Infallible>(next())).unwrap()
}
fn try_stream<Error>(r: &[E], next: &mut impl FnMut() -> Result<E, Error>) -> Result<E, Error> {
    if let Some((&x, s)) = r.split_last() {
        let left = try_stream(s, next)?;
        Ok(left.affine(try_stream(s, next)?, x))
    } else {
        next()
    }
}
fn mle(a: &[E], r: &[E]) -> E {
    let mut i = 0;
    stream(r, &mut || {
        let v = a.get(i).copied().unwrap_or_default();
        i += 1;
        v
    })
}

/// Coefficients (ascending powers) from samples at 0,1,2,3. Prover-side operation.
fn coefficients(y: &[E]) -> Vec<E> {
    let half = E::int((P + 1) / 2);
    let c3 = if y.len() == 4 {
        (y[3] - y[2] - y[2] - y[2] + y[1] + y[1] + y[1] - y[0]) * E::int((P + 1) / 6)
    } else {
        E::ZERO
    };
    let c2 = (y[2] - y[1] - y[1] + y[0]) * half - c3 - c3 - c3;
    let mut a = vec![y[0], y[1] - y[0] - c2 - c3, c2];
    if y.len() == 4 {
        a.push(c3)
    }
    a
}
/// The degree and dimension are public. Replay does no round synthesis or table folding.
fn sumcheck(
    c: &mut impl Paper,
    mut claim: E,
    dimensions: usize,
    quadratic_prefix: usize,
    columns: impl FnOnce() -> Vec<Vec<E>>,
    polynomial: impl Fn(&[E]) -> E,
) -> Check<(Vec<E>, E, Vec<E>)> {
    let mut cols = if c.proving() { columns() } else { Vec::new() };
    let mut r = Vec::new();
    let mut scratch = vec![E::ZERO; cols.len()];
    for bit in 0..dimensions {
        let degree = if bit < quadratic_prefix { 2 } else { 3 };
        let mut a = vec![E::ZERO; degree + 1];
        if c.proving() {
            let mut y = vec![E::ZERO; degree + 1];
            for j in 0..cols[0].len() / 2 {
                for (k, acc) in y.iter_mut().enumerate() {
                    for (v, col) in scratch.iter_mut().zip(&cols) {
                        *v = col[2 * j].affine(col[2 * j + 1], E::int(k as i64))
                    }
                    *acc = *acc + polynomial(&scratch)
                }
            }
            a = coefficients(&y)
        }
        let a = message(c, "polynomial", &a)?;
        let at_one = a.iter().copied().reduce(|u, v| u + v).unwrap();
        if claim != a[0] + at_one {
            return Err("sumcheck endpoint sum".into());
        }
        let x = coin(c, "round")?;
        claim = a
            .iter()
            .rev()
            .copied()
            .reduce(|acc, v| acc * x + v)
            .unwrap();
        for col in &mut cols {
            fold(col, x)
        }
        r.push(x)
    }
    Ok((r, claim, cols.into_iter().map(|v| v[0]).collect()))
}

#[derive(Clone)]
struct WeightClaim {
    z: Vec<E>,
    v: E,
}

fn weight_fold(
    c: &mut impl Paper,
    book: &Book,
    claims: &[WeightClaim],
    spans: &[usize],
    printed: Option<&mut dyn std::io::BufRead>,
) -> Check<()> {
    let gamma = coin(c, "weight batch")?;
    let n = book.padded();
    let mut target = E::ZERO;
    let mut power = E::ONE;
    for q in claims {
        target = target + power * q.v;
        power = power * gamma
    }
    let (r, final_sum, _) = sumcheck(
        c,
        target,
        book.layout.width,
        book.layout.width,
        || {
            let mut kernel = vec![E::ZERO; n];
            let mut power = E::ONE;
            for q in claims {
                let mut m = q.z.len();
                let mut base = 0;
                while m > 0 && (q.z[m - 1] == E::ONE || q.z[m - 1] == E::ZERO) {
                    m -= 1;
                    if q.z[m] == E::ONE {
                        base |= 1 << m
                    }
                }
                for (i, v) in basis(&q.z[..m]).into_iter().enumerate() {
                    kernel[base + i] = kernel[base + i] + power * v
                }
                power = power * gamma
            }
            vec![book.slots.iter().copied().map(E::int).collect(), kernel]
        },
        |v| v[0] * v[1],
    )?;
    let k = claims
        .iter()
        .rev()
        .fold(E::ZERO, |s, q| s * gamma + eq(&q.z, &r));
    // This is the verifier's only book pass. Prover and verifier can have separate copies.
    let w = book.evaluate(&r, spans, printed)?;
    if message(c, "terminal W and kernel", &[w, k])? != [w, k] || w * k != final_sum {
        return Err("printed weight book endpoint".into());
    }
    Ok(())
}

/// The denominator and numerator of a sum of fractions. Neutral padding is 0/1.
#[derive(Clone, Copy)]
struct Fraction {
    p: E,
    d: E,
}
impl Fraction {
    fn join(self, b: Self) -> Self {
        Self {
            p: self.p * b.d + b.p * self.d,
            d: self.d * b.d,
        }
    }
}
fn fraction_tree(c: &mut impl Paper, leaves: &[Fraction]) -> Check<()> {
    let h = log(leaves.len());
    let mut levels = Vec::new();
    let mut root = Fraction {
        p: E::ZERO,
        d: E::ONE,
    };
    if c.proving() {
        levels.push(leaves.to_vec());
        for _ in 0..h {
            let v = levels
                .last()
                .unwrap()
                .chunks_exact(2)
                .map(|s| s[0].join(s[1]))
                .collect();
            levels.push(v)
        }
        root = levels[h][0]
    }
    let root = message(c, "fraction root", &[root.p, root.d])?;
    if root[0] != E::ZERO || root[1] == E::ZERO {
        return Err("lookup numerator or pole".into());
    }
    let (mut pr, mut dr) = (root[0], root[1]);
    let mut z = vec![];
    for depth in 0..h {
        let a = coin(c, "mix numerator and denominator")?;
        let (r, s, vs) = sumcheck(
            c,
            pr + a * dr,
            depth,
            0,
            || {
                let mut cols = vec![vec![]; 4];
                for pair in levels[h - depth - 1].chunks_exact(2) {
                    for (col, val) in cols
                        .iter_mut()
                        .zip([pair[0].p, pair[0].d, pair[1].p, pair[1].d])
                    {
                        col.push(val)
                    }
                }
                cols.push(basis(&z));
                cols
            },
            |v| v[4] * (v[0] * v[3] + v[2] * v[1] + v[1] * v[3] * a),
        )?;
        let v = message(
            c,
            "left P D right P D",
            vs.get(..4).unwrap_or(&[E::ZERO; 4]),
        )?;
        if s != eq(&z, &r) * (v[0] * v[3] + v[2] * v[1] + a * v[1] * v[3]) {
            return Err("fraction layer endpoint".into());
        }
        let t = coin(c, "fold siblings")?;
        pr = v[0].affine(v[2], t);
        dr = v[1].affine(v[3], t);
        z = vec![t];
        z.extend(r)
    }
    let mut iter = leaves.iter();
    let p = stream(&z, &mut || iter.next().unwrap().p);
    let mut iter = leaves.iter();
    let d = stream(&z, &mut || iter.next().unwrap().d);
    if (p, d) != (pr, dr) {
        return Err("fraction leaf endpoint".into());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct Slice {
    offset: usize,
    rows: usize,
    cols: usize,
}
impl Slice {
    fn heading(self) -> String {
        format!(
            "Tensor at {}, {} rows x {} columns, stride {}",
            self.offset,
            self.rows,
            self.cols,
            1 << log(self.cols)
        )
    }

    fn width(self) -> usize {
        log(self.cols) + log(self.rows)
    }
    fn lift(self, book_width: usize, mut z: Vec<E>) -> Vec<E> {
        assert_eq!(z.len(), self.width());
        for i in self.width()..book_width {
            z.push(E::int(((self.offset >> i) & 1) as i64))
        }
        z
    }
}
#[derive(Clone)]
struct Layout {
    parts: Vec<Slice>,
    width: usize,
}
/// Embedding, then nine tensors per layer, final gain, cosine, sine, optional classifier.
pub struct Book {
    layout: Layout,
    slots: Vec<i64>,
    pub active: usize,
    pub cfg: ModelConfig,
}
impl Book {
    fn evaluate(
        &self,
        r: &[E],
        spans: &[usize],
        printed: Option<&mut dyn std::io::BufRead>,
    ) -> Check<E> {
        let mut parts = self
            .layout
            .parts
            .iter()
            .copied()
            .zip(spans.iter().copied())
            .collect::<Vec<_>>();
        parts.sort_by_key(|(s, _)| s.offset);
        let mut part = 0;
        let mut index = 0;
        let mut mass = 0u64;

        let mut reader = printed;
        let mut row = Vec::new();
        let mut line = String::new();

        let w = try_stream(r, &mut || {
            if part + 1 < parts.len() && parts[part + 1].0.offset == index {
                part += 1
            }
            let (s, span) = parts[part];
            let local = index - s.offset;
            let stride = s.cols.next_power_of_two();
            let col = local % stride;
            let active = local / stride < s.rows && col < s.cols;
            let x = if let Some(input) = reader.as_deref_mut() {
                if active && col == 0 {
                    if local == 0 {
                        line.clear();
                        input.read_line(&mut line).map_err(|e| e.to_string())?;
                        equal(line.trim_end() == s.heading(), "printed tensor order")?
                    }
                    line.clear();
                    input.read_line(&mut line).map_err(|e| e.to_string())?;
                    row = line
                        .split_whitespace()
                        .map(|w| {
                            w.parse::<i64>()
                                .map_err(|_| "invalid printed weight".to_string())
                        })
                        .collect::<Check<_>>()?;
                    arr(&row, s.cols, "printed row")?;
                }
                if active {
                    row[col]
                } else {
                    0
                }
            } else {
                self.slots[index]
            };
            index += 1;
            if active {
                equal(x.unsigned_abs() <= 9999, "printed weight range")?;
                if span > 0 {
                    if col % span == 0 {
                        mass = 0
                    }
                    mass += x.unsigned_abs();
                    equal(mass <= MASS, "block absolute sum")?
                }
            } else {
                equal(x == 0, "nonzero book padding")?
            }
            Ok::<E, String>(E::int(x))
        })?;
        if let Some(input) = reader {
            line.clear();
            equal(
                input.read_line(&mut line).map_err(|e| e.to_string())? == 0,
                "extra printed book rows",
            )?
        }
        Ok(w)
    }

    fn shape(c: ModelConfig) -> Check<Self> {
        if c.n_heads == 0
            || c.n_kv_heads == 0
            || c.dim == 0
            || c.dim % c.n_heads != 0
            || c.n_heads % c.n_kv_heads != 0
            || c.head_size() % 2 != 0
            || c.n_layers == 0
            || c.dim > 32768
            || c.hidden_dim == 0
            || c.hidden_dim > 32768
            || c.seq_len == 0
            || c.seq_len > 32768
            || c.n_layers > 65535
            || c.vocab_size > i32::MAX as usize
            || c.n_kv_heads > c.n_heads
            || c.vocab_size == 0
        {
            return Err("unsupported model shape".into());
        }
        let d = c.dim;
        let h = c.hidden_dim;
        let k = c.kv_dim();
        let layer = [
            (1, d),
            (d, d),
            (k, d),
            (k, d),
            (d, d),
            (1, d),
            (h, d),
            (h, d),
            (d, h),
        ];
        let mut dims = vec![(c.vocab_size, d)];
        for _ in 0..c.n_layers {
            dims.extend(layer)
        }
        dims.extend([
            (1, d),
            (c.seq_len, c.head_size() / 2),
            (c.seq_len, c.head_size() / 2),
        ]);
        if !c.shared_weights {
            dims.push((c.vocab_size, d))
        }
        let mut parts: Vec<_> = dims
            .iter()
            .map(|&(rows, cols)| Slice {
                rows,
                cols,
                offset: 0,
            })
            .collect();
        let mut order: Vec<_> = (0..parts.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(parts[i].width()));
        let mut size = 0usize;
        let mut active = 0usize;
        for i in order {
            let s = &mut parts[i];
            s.offset = size;
            size = size
                .checked_add(
                    1usize
                        .checked_shl(s.width() as u32)
                        .ok_or("book too wide")?,
                )
                .ok_or("book too wide")?;
            active += s.rows * s.cols
        }
        Ok(Self {
            layout: Layout {
                parts,
                width: log(size),
            },
            slots: vec![],
            cfg: c,
            active,
        })
    }
    pub fn new(w: &QuantizedWeights) -> Check<Self> {
        let mut b = Self::shape(w.cfg)?;
        equal(
            w.cfg.shared_weights == w.wcls.is_none(),
            "weight tying mismatch",
        )?;
        let mut data = vec![w.tok_emb.as_slice()];
        let axes = [
            &w.rms_att, &w.wq, &w.wk, &w.wv, &w.wo, &w.rms_ffn, &w.w1, &w.w3, &w.w2,
        ];
        for l in 0..w.cfg.n_layers {
            for (j, v) in axes.iter().enumerate() {
                let s = b.layout.parts[1 + 9 * l + j];
                let len = s.rows * s.cols;
                arr(v, len * w.cfg.n_layers, "weight tensor")?;
                data.push(&v[l * len..(l + 1) * len])
            }
        }
        data.extend([w.rms_final.as_slice(), &w.freq_real, &w.freq_imag]);
        if let Some(cls) = &w.wcls {
            data.push(cls.as_slice())
        }
        b.slots.resize(b.padded(), 0);
        for (s, v) in b.layout.parts.iter().zip(data) {
            arr(v, s.rows * s.cols, "printed tensor")?;
            equal(
                v.iter().all(|x| x.unsigned_abs() <= 9999),
                "printed weight outside signed four-digit format",
            )?;
            for (j, row) in v.chunks_exact(s.cols).enumerate() {
                let off = s.offset + (j << log(s.cols));
                b.slots[off..off + s.cols].copy_from_slice(row)
            }
        }
        Ok(b)
    }
    fn at(&self, id: usize, row: usize, col: usize) -> i64 {
        let s = self.layout.parts[id];
        self.slots[s.offset + (row << log(s.cols)) + col]
    }
    pub fn padded(&self) -> usize {
        1 << self.layout.width
    }
    /// Print real rows in stream order. Gaps and trailing dyadic padding are implicit zeros.
    pub fn print(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        let c = self.cfg;
        writeln!(
            out,
            "PAPER-WEIGHTS-1 {} {} {} {} {} {} {} {}",
            c.dim,
            c.hidden_dim,
            c.n_layers,
            c.n_heads,
            c.n_kv_heads,
            c.vocab_size,
            c.seq_len,
            usize::from(c.shared_weights)
        )?;
        let mut parts = self.layout.parts.clone();
        parts.sort_by_key(|s| s.offset);
        for s in parts {
            writeln!(out, "{}", s.heading())?;
            for j in 0..s.rows {
                let start = s.offset + (j << log(s.cols));
                for x in &self.slots[start..start + s.cols] {
                    write!(out, " {x}")?
                }
                writeln!(out)?
            }
        }
        Ok(())
    }
}

// These public integers are also printed in the verifier booklet. Neither replay
// nor the paper procedure needs floating-point exponentials.
const POSTCARD: ExpPostcard = ExpPostcard {
    t_hi: [
        10000, 9048, 8187, 7408, 6703, 6065, 5488, 4966, 4493, 4066, 3679, 3329, 3012, 2725, 2466,
        2231, 2019, 1827, 1653, 1496, 1353, 1225, 1108, 1003, 907, 821, 743, 672, 608, 550, 498,
        450, 408, 369, 334, 302, 273, 247, 224, 202, 183, 166, 150, 136, 123, 111, 101, 91, 82, 74,
        67, 61, 55, 50, 45, 41, 37, 33, 30, 27, 25, 22, 20, 18, 17, 15, 14, 12, 11, 10, 9, 8, 7, 7,
        6, 6, 5, 5, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    ],
    t_lo: [
        10000, 9990, 9980, 9970, 9960, 9950, 9940, 9930, 9920, 9910, 9900, 9891, 9881, 9871, 9861,
        9851, 9841, 9831, 9822, 9812, 9802, 9792, 9782, 9773, 9763, 9753, 9743, 9734, 9724, 9714,
        9704, 9695, 9685, 9675, 9666, 9656, 9646, 9637, 9627, 9618, 9608, 9598, 9589, 9579, 9570,
        9560, 9550, 9541, 9531, 9522, 9512, 9503, 9493, 9484, 9474, 9465, 9455, 9446, 9436, 9427,
        9418, 9408, 9399, 9389, 9380, 9371, 9361, 9352, 9343, 9333, 9324, 9315, 9305, 9296, 9287,
        9277, 9268, 9259, 9250, 9240, 9231, 9222, 9213, 9204, 9194, 9185, 9176, 9167, 9158, 9148,
        9139, 9130, 9121, 9112, 9103, 9094, 9085, 9076, 9066, 9057,
    ],
};
fn attention_scale(head_size: usize) -> i128 {
    let h = head_size as u128;
    let floor = crate::model::isqrt_u128(1_000_000 / h);
    (floor + u128::from(h * (2 * floor + 1).pow(2) <= 4_000_000)) as i128
}

const MASS: u64 = 49_999;
const DIGITS: usize = 6;
const CAP: i64 = 500_000;
fn bounded(x: i64) -> Check<i64> {
    if x.unsigned_abs() <= CAP as u64 {
        Ok(x)
    } else {
        Err("activation format".into())
    }
}
/// Expand the magnitude with remainders -4..5, then restore the sign.
fn signed_digits(x: i64) -> [i64; DIGITS] {
    let mut n = x.unsigned_abs() as i64;
    std::array::from_fn(|_| {
        let mut d = n % 10;
        if d > 5 {
            d -= 10
        }
        n = (n - d) / 10;
        d * x.signum()
    })
}
fn arr<'a, T>(xs: &'a [T], n: usize, label: &str) -> Check<&'a [T]> {
    if xs.len() == n {
        Ok(xs)
    } else {
        Err(format!("{label} length"))
    }
}
fn equal(b: bool, label: &str) -> Check<()> {
    if b {
        Ok(())
    } else {
        Err(label.into())
    }
}
/// One pencil cell of unsigned base-100 schoolbook multiplication. Each side is at
/// most 9,999. The two-digit ranges apply to hostile incoming and outgoing carries too.
pub fn check_digit_mac(a: u8, b: u8, old: u8, carry: u8, digit: u8, next: u8) -> Check<()> {
    equal(
        [a, b, old, carry, digit, next].iter().all(|&d| d < 100),
        "two-digit limb or carry",
    )?;
    let lhs = u32::from(a) * u32::from(b) + u32::from(old) + u32::from(carry);
    equal(
        lhs == u32::from(digit) + 100 * u32::from(next),
        "carry equation",
    )
}

/// Enter the two-digit partials in increasing column order. A fresh row's last
/// carry lands in an empty column. All call sites have products below 10^32.
fn decimal_product(a: i128, b: i128) -> Check<i128> {
    let mut product = [0u8; 16];
    let mut x = a.unsigned_abs();
    let mut i = 0;
    while x != 0 {
        let av = (x % 100) as u8;
        let mut y = b.unsigned_abs();
        let mut j = i;
        let mut carry = 0;
        while y != 0 {
            let bv = (y % 100) as u8;
            let cell = product.get_mut(j).ok_or("decimal product width")?;
            let z = u32::from(av) * u32::from(bv) + u32::from(*cell) + u32::from(carry);
            let lo = (z % 100) as u8;
            let hi = (z / 100) as u8;
            check_digit_mac(av, bv, *cell, carry, lo, hi)?;
            *cell = lo;
            carry = hi;
            j += 1;
            y /= 100
        }
        if carry != 0 {
            *product.get_mut(j).ok_or("terminal carry width")? = carry
        }
        i += 1;
        x /= 100
    }
    let n = product
        .iter()
        .rev()
        .fold(0i128, |v, &d| 100 * v + i128::from(d));
    Ok(if (a < 0) ^ (b < 0) { -n } else { n })
}
fn div_cert(z: i128, d: i64, y: i64, r: i64) -> Check<()> {
    equal(
        d > 0
            && (0..d).contains(&r)
            && z + (d / 2) as i128 == decimal_product(d as i128, y as i128)? + r as i128,
        "Euclidean cell",
    )
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Dense {
    block_log: usize,
    partials: Vec<i32>,
    out: Vec<i64>,
    rem: Vec<i64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Norm {
    g: i64,
    y: Vec<i64>,
    r: Vec<i64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct ExpCell {
    clip: bool,
    u: i64,
    v: i64,
    hi: i64,
    lo: i64,
    e: i64,
    r: i64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Row {
    score: Vec<i64>,
    sr: Vec<i64>,
    arg: usize,
    exp: Vec<ExpCell>,
    sum: i64,
    prob: Vec<i64>,
    pr: Vec<i64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Head {
    q: Vec<i64>,
    qr: Vec<i64>,
    k: Vec<i64>,
    kr: Vec<i64>,
    row: Vec<Row>,
    out: Vec<i64>,
    rem: Vec<i64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Gate {
    exp: ExpCell,
    s: i64,
    sr: i64,
    g: i64,
    gr: i64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Layer {
    ga: Vec<i64>,
    gf: Vec<i64>,
    a: Vec<Norm>,
    f: Vec<Norm>,
    dense: Vec<Dense>,
    heads: Vec<Head>,
    gates: Vec<Gate>,
}
/// Immutable first flight. Public statement (tokens and raw last logits) is supplied separately.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Packet {
    counts: Vec<Vec<u32>>,
    embedding: Vec<i64>,
    cos: Vec<i64>,
    sin: Vec<i64>,
    layers: Vec<Layer>,
    gain: Vec<i64>,
    last: Norm,
    cls: Dense,
}
const CHUNK: usize = 900_000;
fn lookup_rows() -> Vec<[i64; 3]> {
    let t = &POSTCARD;
    (0..3)
        .flat_map(|tag| {
            (0..100).map(move |i| {
                [
                    tag,
                    i as i64,
                    match tag {
                        0 => 0,
                        1 => t.t_hi[i],
                        _ => t.t_lo[i],
                    },
                ]
            })
        })
        .collect()
}
fn record(e: &ExpCell, q: &mut Vec<[i64; 3]>) {
    q.extend([[0, e.u, 0], [0, e.v, 0], [1, e.u, e.hi], [2, e.v, e.lo]])
}
fn expcell(pc: &ExpPostcard, clip: bool, u: usize, v: usize, e: i64, r: i64) -> Check<ExpCell> {
    Ok(ExpCell {
        clip,
        u: u as i64,
        v: v as i64,
        hi: *pc.t_hi.get(u).ok_or("high digit")?,
        lo: *pc.t_lo.get(v).ok_or("low digit")?,
        e,
        r,
    })
}
fn normrow(n: &crate::worksheet::RmsNormResponse) -> Norm {
    Norm {
        g: n.inv_rms_g,
        y: n.y_row.clone(),
        r: n.rem_row.clone(),
    }
}
fn make_dense(book: &Book, id: usize, x: &[i64], out: &[i64], rem: &[i64]) -> Check<Dense> {
    let s = book.layout.parts[id];
    let mut block_log = log(s.cols);
    loop {
        let span = 1 << block_log;
        let fits = (0..s.rows).all(|o| {
            (0..s.cols).step_by(span).all(|start| {
                (start..(start + span).min(s.cols))
                    .map(|j| book.at(id, o, j).unsigned_abs())
                    .sum::<u64>()
                    <= MASS
            })
        });
        if fits {
            break;
        }
        block_log -= 1
    }
    let span = 1 << block_log;
    let mut partials = Vec::new();
    for row in x.chunks_exact(s.cols) {
        let digits = row
            .iter()
            .map(|&v| bounded(v).map(signed_digits))
            .collect::<Check<Vec<_>>>()?;
        for o in 0..s.rows {
            for (bk, group) in digits.chunks(span).enumerate() {
                let mut p = [0i32; DIGITS];
                for (j, ds) in group.iter().enumerate() {
                    let w = book.at(id, o, bk * span + j) as i32;
                    for (v, &d) in p.iter_mut().zip(ds) {
                        *v += w * d as i32
                    }
                }
                partials.extend(p)
            }
        }
    }
    Ok(Dense {
        block_log,
        partials,
        out: out.to_vec(),
        rem: rem.to_vec(),
    })
}
impl Packet {
    pub fn prepare(book: &Book, t: &CrowdExecutionTrace) -> Check<Self> {
        equal(
            t.output_mode == OutputMode::LastPosition && t.cfg == book.cfg,
            "use last-position worksheet trace",
        )?;
        let c = t.cfg;
        let d = c.dim;
        let n = t.prompt_tokens.len();
        let pc = &POSTCARD;
        let mut queries = Vec::new();
        let mut layers = Vec::new();
        for (l, v) in t.layers.iter().enumerate() {
            let base = 1 + 9 * l;
            let mut heads = Vec::new();
            for h in &v.attn_heads {
                let mut rows = Vec::new();
                for r in &h.rows {
                    let mut exp = Vec::new();
                    for i in 0..r.scores.len() {
                        let e = expcell(
                            pc,
                            r.clipped[i],
                            r.exp_u[i],
                            r.exp_v[i],
                            r.exp_vals[i],
                            r.exp_rems[i],
                        )?;
                        record(&e, &mut queries);
                        exp.push(e)
                    }
                    rows.push(Row {
                        score: r.scores.clone(),
                        sr: r.score_rems.clone(),
                        arg: r.argmax_idx,
                        exp,
                        sum: r.exp_sum,
                        prob: r.probs.clone(),
                        pr: r.prob_rems.clone(),
                    })
                }
                heads.push(Head {
                    q: h.q_rot.clone(),
                    qr: h.q_rot_rems.clone(),
                    k: h.k_rot.clone(),
                    kr: h.k_rot_rems.clone(),
                    row: rows,
                    out: h.att_out.clone(),
                    rem: h.att_out_rems.clone(),
                })
            }
            let mut gates = Vec::new();
            for r in &v.swiglu_tiles {
                for i in 0..r.gated_vals.len() {
                    let exp = expcell(
                        pc,
                        r.clipped[i],
                        r.exp_u[i],
                        r.exp_v[i],
                        r.exp_vals[i],
                        r.exp_rems[i],
                    )?;
                    record(&exp, &mut queries);
                    gates.push(Gate {
                        exp,
                        s: r.silu_vals[i],
                        sr: r.silu_rems[i],
                        g: r.gated_vals[i],
                        gr: r.gated_rems[i],
                    })
                }
            }
            let mut dense = Vec::new();
            for (id, x, y, r) in [
                (1, &v.xb_att, &v.q, &v.q_rem),
                (2, &v.xb_att, &v.k, &v.k_rem),
                (3, &v.xb_att, &v.v, &v.v_rem),
                (4, &v.att_concat, &v.xo, &v.xo_rem),
                (6, &v.xb_ffn, &v.hb1, &v.hb1_rem),
                (7, &v.xb_ffn, &v.hb3, &v.hb3_rem),
                (8, &v.gated, &v.x2, &v.x2_rem),
            ] {
                dense.push(make_dense(book, base + id, x, y, r)?)
            }
            layers.push(Layer {
                ga: (0..d).map(|j| book.at(base, 0, j)).collect(),
                gf: (0..d).map(|j| book.at(base + 5, 0, j)).collect(),
                a: v.attn_norm.iter().map(normrow).collect(),
                f: v.ffn_norm.iter().map(normrow).collect(),
                dense,
                heads,
                gates,
            })
        }
        let post = 1 + 9 * c.n_layers;
        let last = normrow(&t.final_norm[0]);
        let cls = make_dense(
            book,
            if c.shared_weights { 0 } else { post + 3 },
            &last.y,
            &t.final_logits_z,
            &[],
        )?;
        let freq = |id| {
            (0..n * c.head_size() / 2)
                .map(|i| book.at(id, i / (c.head_size() / 2), i % (c.head_size() / 2)))
                .collect()
        };
        let counts = queries
            .chunks(CHUNK)
            .map(|chunk| {
                let mut m = vec![0; 300];
                for &[tag, j, _] in chunk {
                    m[(100 * tag + j) as usize] += 1
                }
                m
            })
            .collect();
        Ok(Packet {
            embedding: t.layers[0].x_in.clone(),
            cos: freq(post + 1),
            sin: freq(post + 2),
            layers,
            gain: (0..d).map(|j| book.at(post, 0, j)).collect(),
            last,
            cls,
            counts,
        })
    }
}

struct Ritual<'a, C> {
    book: &'a Book,
    c: &'a mut C,
    claims: Vec<WeightClaim>,
    queries: Vec<[i64; 3]>,
    spans: Vec<usize>,
}
impl<C: Paper> Ritual<'_, C> {
    fn copied(&mut self, id: usize, row: usize, x: &[i64]) -> Check<()> {
        let s = self.book.layout.parts[id];
        arr(x, s.cols, "book row")?;
        equal(
            row < s.rows && x.iter().all(|v| v.unsigned_abs() <= 9999),
            "printed row format",
        )?;
        let mut z = point(self.c, "public row", log(s.cols))?;
        let v = mle(&x.iter().copied().map(E::int).collect::<Vec<_>>(), &z);
        z.extend((0..log(s.rows)).map(|i| E::int(((row >> i) & 1) as i64)));
        self.claims.push(WeightClaim {
            z: s.lift(self.book.layout.width, z),
            v,
        });
        Ok(())
    }
    fn dense(&mut self, id: usize, x: &[i64], p: &Dense, raw: bool) -> Check<()> {
        let s = self.book.layout.parts[id];
        let t = x.len() / s.cols;
        equal(p.block_log <= log(s.cols), "block geometry")?;
        let span = 1 << p.block_log;
        self.spans[id] = self.spans[id].max(span);
        let blocks = s.cols.div_ceil(span);
        arr(&p.out, t * s.rows, "projection")?;
        arr(
            &p.rem,
            if raw { 0 } else { p.out.len() },
            "projection remainder",
        )?;
        arr(&p.partials, p.out.len() * blocks * DIGITS, "partial digits")?;
        equal(
            x.iter().all(|v| v.unsigned_abs() <= CAP as u64),
            "input activation range",
        )?;
        let lp = log(DIGITS);
        let rb = point(self.c, "decimal place", lp)?;
        let eb = basis(&rb);
        let rt = point(self.c, "token", log(t))?;
        let et = basis(&rt);
        let ro = point(self.c, "output row", log(s.rows))?;
        let eo = basis(&ro);
        let rg = point(self.c, "block", log(blocks))?;
        let eg = basis(&rg);
        let mut target = E::ZERO;
        for (i, ps) in p.partials.chunks_exact(blocks * DIGITS).enumerate() {
            let mut block_sum = E::ZERO;
            let mut z = 0i64;
            for (g, bits) in ps.chunks_exact(DIGITS).enumerate() {
                let mut v = E::ZERO;
                for (b, &part) in bits.iter().enumerate() {
                    equal(
                        u64::from(part.unsigned_abs()) <= 5 * MASS,
                        "signed partial outside carry bound",
                    )?;
                    z += i64::from(part) * 10i64.pow(b as u32);
                    v = v + eb[b] * E::int(part as i64);
                }
                block_sum = block_sum + eg[g] * v
            }
            target = target + et[i / s.rows] * eo[i % s.rows] * block_sum;
            if raw {
                equal(z == p.out[i], "raw classifier dot")?
            } else {
                bounded(p.out[i])?;
                div_cert(z as i128, 1000, p.out[i], p.rem[i])?
            }
        }
        let m = 1 << log(s.cols);
        let inner = p.block_log;
        let mut xx = vec![E::ZERO; m];
        for (i, row) in x.chunks_exact(s.cols).enumerate() {
            for (j, &v) in row.iter().enumerate() {
                let mut a = E::ZERO;
                for (&w, digit) in eb.iter().zip(signed_digits(v)) {
                    a = a + w * E::int(digit)
                }
                xx[j] = xx[j] + et[i] * a
            }
        }
        let book = self.book;
        let (r, v, end) = sumcheck(
            self.c,
            target,
            log(s.cols),
            inner,
            || {
                let mut ww = vec![E::ZERO; m];
                for o in 0..s.rows {
                    for (j, w) in ww[..s.cols].iter_mut().enumerate() {
                        *w = *w + eo[o] * E::int(book.at(id, o, j))
                    }
                }
                let gg = (0..m).map(|j| eg[j >> inner]).collect();
                vec![ww, xx.clone(), gg]
            },
            |v| v[0] * v[1] * v[2],
        )?;
        let w = message(
            self.c,
            "weight opening",
            &[end.first().copied().unwrap_or_default()],
        )?[0];
        equal(
            w * mle(&xx, &r) * eq(&rg, &r[inner..]) == v,
            "projection endpoint",
        )?;
        let mut z = r;
        z.extend(ro);
        self.claims.push(WeightClaim {
            z: s.lift(self.book.layout.width, z),
            v: w,
        });
        Ok(())
    }
    fn exponential(&mut self, delta: i64, e: &ExpCell) -> Check<()> {
        equal(
            delta >= 0
                && e.clip == (delta >= 10000)
                && (0..=10000).contains(&e.e)
                && (0..=10000).contains(&e.hi)
                && (0..=10000).contains(&e.lo)
                && (0..100).contains(&e.u)
                && (0..100).contains(&e.v),
            "postcard digit or range",
        )?;
        record(e, &mut self.queries);
        if e.clip {
            equal((e.u, e.v, e.e, e.r) == (0, 0, 0, 0), "clipped convention")
        } else {
            equal(delta == 100 * e.u + e.v, "exponent split")?;
            div_cert((e.hi * e.lo) as i128, 10000, e.e, e.r)
        }
    }
    fn attention(
        &mut self,
        l: &Layer,
        t: usize,
        q: &[i64],
        k: &[i64],
        v: &[i64],
        cos: &[i64],
        sin: &[i64],
    ) -> Check<Vec<i64>> {
        let c = self.book.cfg;
        let h = c.head_size();
        let kappa = attention_scale(h);
        let mut out = vec![0; t * c.dim];
        arr(&l.heads, c.n_heads, "heads")?;
        for (head, p) in l.heads.iter().enumerate() {
            let kv = head / c.kv_mul();
            for a in [&p.q, &p.k, &p.qr, &p.kr, &p.out, &p.rem] {
                arr(a, t * h, "head vector")?;
            }
            for (src, width, idx, dst, rem) in [
                (q, c.dim, head, &p.q, &p.qr),
                (k, c.kv_dim(), kv, &p.k, &p.kr),
            ] {
                for i in 0..t * h {
                    bounded(dst[i])?;
                    let f = i / h * h / 2 + (i % h) / 2;
                    let off = i / h * width + idx * h + (i % h) / 2 * 2;
                    let a = src[off];
                    let b = src[off + 1];
                    let z = if i % 2 == 0 {
                        a * cos[f] - b * sin[f]
                    } else {
                        a * sin[f] + b * cos[f]
                    };
                    div_cert(z as i128, 1000, dst[i], rem[i])?
                }
            }
            for (i, row) in arr(&p.row, t, "causal rows")?.iter().enumerate() {
                let n = i + 1;
                for a in [&row.score, &row.sr, &row.prob, &row.pr] {
                    arr(a, n, "causal column")?;
                }
                arr(&row.exp, n, "postcards")?;
                equal(
                    row.arg < n && row.score.iter().all(|s| s.unsigned_abs() <= CAP as u64),
                    "score or argmax range",
                )?;
                let max = row.score[row.arg];
                equal(
                    row.score[..row.arg].iter().all(|&v| v < max),
                    "first maximum tie rule",
                )?;
                for j in 0..n {
                    let dot = (0..h)
                        .map(|b| p.q[i * h + b] as i128 * p.k[j * h + b] as i128)
                        .sum::<i128>();
                    div_cert(dot * kappa, 1_000_000, row.score[j], row.sr[j])?;
                    self.exponential(max - row.score[j], &row.exp[j])?
                }
                equal(
                    row.sum == row.exp.iter().map(|e| e.e).sum::<i64>() && row.sum > 0,
                    "denominator",
                )?;
                for j in 0..n {
                    equal((0..=1000).contains(&row.prob[j]), "probability range")?;
                    div_cert(
                        (1000 * row.exp[j].e) as i128,
                        row.sum,
                        row.prob[j],
                        row.pr[j],
                    )?
                }
                for b in 0..h {
                    let z = (0..n)
                        .map(|j| row.prob[j] as i128 * v[j * c.kv_dim() + kv * h + b] as i128)
                        .sum();
                    let y = bounded(p.out[i * h + b])?;
                    div_cert(z, 1000, y, p.rem[i * h + b])?;
                    out[i * c.dim + head * h + b] = y
                }
            }
        }
        Ok(out)
    }
    fn lookups(&mut self, counts: &[Vec<u32>]) -> Check<()> {
        let rows = lookup_rows();
        arr(
            counts,
            self.queries.len().div_ceil(CHUNK),
            "multiplicity sheets",
        )?;
        for (qs, ms) in self.queries.chunks(CHUNK).zip(counts) {
            arr(ms, 300, "multiplicities")?;
            equal(
                ms.iter().map(|&v| v as u64).sum::<u64>() == qs.len() as u64,
                "multiplicity sum",
            )?;
            // The three coordinates are an injective tuple encoding, with no compression gamble.
            let key = |v: [i64; 3]| E(v.map(|i| i as u32));
            let beta = loop {
                let b = coin(self.c, "lookup beta")?;
                if !rows
                    .iter()
                    .any(|&v| b == E(v.map(|x| (-x).rem_euclid(P) as u32)))
                {
                    break b;
                }
            };
            let mut leaves: Vec<_> = qs
                .iter()
                .map(|&v| Fraction {
                    p: E::ONE,
                    d: beta + key(v),
                })
                .collect();
            leaves.extend(rows.iter().zip(ms).map(|(&v, &m)| Fraction {
                p: E::int(-i64::from(m)),
                d: beta + key(v),
            }));
            leaves.resize(
                leaves.len().next_power_of_two(),
                Fraction {
                    p: E::ZERO,
                    d: E::ONE,
                },
            );
            fraction_tree(self.c, &leaves)?
        }
        Ok(())
    }
}
fn norms(c: ModelConfig, x: &[i64], g: &[i64], ns: &[Norm]) -> Check<Vec<i64>> {
    let mut out = Vec::new();
    arr(ns, x.len() / c.dim, "norm rows")?;
    for (xs, n) in x.chunks_exact(c.dim).zip(ns) {
        arr(&n.y, c.dim, "norm output")?;
        arr(&n.r, c.dim, "norm remainder")?;
        equal((0..=316227).contains(&n.g), "RMS gain range")?;
        let mut m = 10 * c.dim as i128;
        for &v in xs {
            m += decimal_product(v as i128, v as i128)?
        }
        let u = c.dim as i128 * 1_000_000_000_000;
        let f = n.g as i128;
        let lo = decimal_product(decimal_product(f, f)?, m)?;
        let hi = decimal_product(decimal_product(f + 1, f + 1)?, m)?;
        equal(lo <= u && u < hi, "RMS bracket")?;
        for i in 0..c.dim {
            let y = bounded(n.y[i])?;
            div_cert(xs[i] as i128 * f * g[i] as i128, 1_000_000, y, n.r[i])?;
            out.push(y)
        }
    }
    Ok(out)
}

/// Public statements authenticate the model shape, token IDs and every raw last-position logit.
/// A fresh set of coins is required for a new claim. Scratch values on the prover path are
/// never substituted for openings or for the verifier's final weight-book scan.
pub fn run(
    book: &Book,
    tokens: &[usize],
    logits: &[i64],
    p: &Packet,
    c: &mut impl Paper,
) -> Check<()> {
    run_batch(book, &[(tokens, logits, p)], c)
}

/// All first-flight packets and public outputs must be on the desk before the first roll.
/// The common fold at the end covers all prompts, including batches of unequal lengths.
pub fn run_batch(
    book: &Book,
    batch: &[(&[usize], &[i64], &Packet)],
    c: &mut impl Paper,
) -> Check<()> {
    run_with_book(book, batch, c, None)
}

/// Replay with the printed model as the only weight source. Only the shape header is
/// consumed before the final weight challenge. Numerical rows are read at that challenge.
pub fn replay_printed(
    input: &mut dyn std::io::BufRead,
    tokens: &[usize],
    logits: &[i64],
    packet: &Packet,
    c: &mut impl Paper,
) -> Check<()> {
    equal(!c.proving(), "printed verifier requires received messages")?;
    let mut line = String::new();
    input.read_line(&mut line).map_err(|e| e.to_string())?;
    let header = line
        .strip_prefix("PAPER-WEIGHTS-1 ")
        .ok_or("printed book version")?;
    let nums: Vec<usize> = header
        .split_whitespace()
        .map(|x| x.parse().map_err(|_| "invalid printed header".to_string()))
        .collect::<Check<_>>()?;
    let [dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len, tied] =
        nums.try_into().map_err(|_| "printed shape")?;
    equal(tied <= 1, "printed tying flag")?;
    let book = Book::shape(ModelConfig {
        dim,
        hidden_dim,
        n_layers,
        n_heads,
        n_kv_heads,
        vocab_size,
        seq_len,
        shared_weights: tied == 1,
    })?;
    run_with_book(&book, &[(tokens, logits, packet)], c, Some(input))
}
fn run_with_book(
    book: &Book,
    batch: &[(&[usize], &[i64], &Packet)],
    c: &mut impl Paper,
    printed: Option<&mut dyn std::io::BufRead>,
) -> Check<()> {
    equal(!batch.is_empty(), "empty batch")?;
    let mut r = Ritual {
        book,
        c,
        claims: vec![],
        queries: vec![],
        spans: vec![0; book.layout.parts.len()],
    };
    for &(tokens, logits, p) in batch {
        let cfg = book.cfg;
        let t = tokens.len();
        let d = cfg.dim;
        equal(
            t > 0 && t <= cfg.seq_len && tokens.iter().all(|&j| j < cfg.vocab_size),
            "prompt",
        )?;
        arr(logits, cfg.vocab_size, "claimed logits")?;
        equal(logits == p.cls.out, "public logit mismatch")?;
        arr(&p.layers, cfg.n_layers, "layers")?;
        arr(&p.embedding, t * d, "embeddings")?;
        for (&id, row) in tokens.iter().zip(p.embedding.chunks_exact(d)) {
            r.copied(0, id, row)?
        }
        let post = 1 + 9 * cfg.n_layers;
        let half = cfg.head_size() / 2;
        for (id, v) in [(post + 1, &p.cos), (post + 2, &p.sin)] {
            arr(v, t * half, "frequencies")?;
            for (i, row) in v.chunks_exact(half).enumerate() {
                r.copied(id, i, row)?
            }
        }
        let mut x = p.embedding.clone();
        for (l, a) in p.layers.iter().enumerate() {
            let base = 1 + 9 * l;
            r.copied(base, 0, &a.ga)?;
            r.copied(base + 5, 0, &a.gf)?;
            let y = norms(cfg, &x, &a.ga, &a.a)?;
            let m = arr(&a.dense, 7, "layer projections")?;
            for j in 0..3 {
                r.dense(base + j + 1, &y, &m[j], false)?
            }
            let att = r.attention(a, t, &m[0].out, &m[1].out, &m[2].out, &p.cos, &p.sin)?;
            r.dense(base + 4, &att, &m[3], false)?;
            for (v, &o) in x.iter_mut().zip(&m[3].out) {
                *v = bounded(*v + o)?
            }
            let y = norms(cfg, &x, &a.gf, &a.f)?;
            r.dense(base + 6, &y, &m[4], false)?;
            r.dense(base + 7, &y, &m[5], false)?;
            let mut gated = Vec::new();
            for (i, g) in arr(&a.gates, t * cfg.hidden_dim, "SwiGLU units")?
                .iter()
                .enumerate()
            {
                let v = m[4].out[i];
                r.exponential(v.abs(), &g.exp)?;
                bounded(g.s)?;
                bounded(g.g)?;
                let z = v * if v >= 0 { 10000 } else { g.exp.e };
                div_cert(z as i128, 10000 + g.exp.e, g.s, g.sr)?;
                div_cert(g.s as i128 * m[5].out[i] as i128, 1000, g.g, g.gr)?;
                gated.push(g.g)
            }
            r.dense(base + 8, &gated, &m[6], false)?;
            for (v, &o) in x.iter_mut().zip(&m[6].out) {
                *v = bounded(*v + o)?
            }
        }
        r.copied(post, 0, &p.gain)?;
        let y = norms(
            cfg,
            &x[(t - 1) * d..],
            &p.gain,
            std::slice::from_ref(&p.last),
        )?;
        r.dense(
            if cfg.shared_weights { 0 } else { post + 3 },
            &y,
            &p.cls,
            true,
        )?;
        r.lookups(&p.counts)?;
        r.queries.clear();
    }
    weight_fold(r.c, book, &r.claims, &r.spans, printed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worksheet::execute_forward_pass_by_worksheets_with_mode;
    #[derive(Default)]
    struct Coins {
        n: u32,
        rows: Vec<Vec<E>>,
        rolls: Vec<E>,
    }
    impl Paper for Coins {
        fn proving(&self) -> bool {
            true
        }
        fn roll(&mut self, _: &str) -> Check<E> {
            self.n += 1;
            let x = E::new([self.n, 19, 47])?;
            self.rolls.push(x);
            Ok(x)
        }
        fn row(&mut self, _: &str, v: &[E]) -> Check<Vec<E>> {
            self.rows.push(v.to_vec());
            Ok(v.to_vec())
        }
    }
    struct Read {
        rows: std::vec::IntoIter<Vec<E>>,
        rolls: std::vec::IntoIter<E>,
    }
    impl From<Coins> for Read {
        fn from(c: Coins) -> Self {
            Self {
                rows: c.rows.into_iter(),
                rolls: c.rolls.into_iter(),
            }
        }
    }
    impl Paper for Read {
        fn proving(&self) -> bool {
            false
        }
        fn roll(&mut self, _: &str) -> Check<E> {
            self.rolls.next().ok_or("missing roll".into())
        }
        fn row(&mut self, _: &str, _: &[E]) -> Check<Vec<E>> {
            self.rows.next().ok_or("missing row".into())
        }
    }
    fn sample() -> (Book, Vec<i64>, Packet) {
        let cfg = ModelConfig {
            dim: 4,
            hidden_dim: 5,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            vocab_size: 3,
            seq_len: 3,
            shared_weights: true,
        };
        let w = |n: usize| {
            (0..n)
                .map(|i| ((i * 1537 + 779) % 523) as i64 - 231)
                .collect()
        };
        let w = QuantizedWeights {
            cfg,
            tok_emb: w(12),
            rms_att: vec![1000; 4],
            wq: w(16),
            wk: w(8),
            wv: w(8),
            wo: w(16),
            rms_ffn: vec![1000; 4],
            w1: w(20),
            w2: w(20),
            w3: w(20),
            rms_final: vec![1000; 4],
            freq_real: vec![1000, 995, 980],
            freq_imag: vec![0, 100, 199],
            wcls: None,
        };
        let trace = execute_forward_pass_by_worksheets_with_mode(
            &w,
            &[1, 2],
            OutputMode::LastPosition,
            &[0; 32],
        )
        .unwrap();
        let b = Book::new(&w).unwrap();
        let p = Packet::prepare(&b, &trace).unwrap();
        (b, trace.last_pos_logits, p)
    }
    #[test]
    fn exact_field_and_dice_polynomials() {
        let generator = ExpPostcard::new();
        assert_eq!(generator.t_hi, POSTCARD.t_hi);
        assert_eq!(generator.t_lo, POSTCARD.t_lo);
        for h in (2..=32768).step_by(2) {
            assert_eq!(
                attention_scale(h),
                (1000.0 / (h as f64).sqrt()).round() as i128
            )
        }

        for v in -CAP..=CAP {
            let ds = signed_digits(v);
            assert!(ds.iter().all(|d| d.abs() <= 5));
            assert_eq!(ds.into_iter().rev().fold(0, |a, d| 10 * a + d), v)
        }
        assert!((2..=1000).all(|d| P % d != 0));
        assert!((0..P).all(|x| (x * x % P * x - x - 1).rem_euclid(P) != 0));
        for k in [2, 3] {
            let poly = [E::int(-3), E([3, 2, 1]), E([1, 2, 3]), E([67, 42, 17])];
            let y = (0..=k)
                .map(|i| {
                    poly[..=k]
                        .iter()
                        .rev()
                        .fold(E::ZERO, |s, &v| s * E::int(i as i64) + v)
                })
                .collect::<Vec<_>>();
            assert_eq!(coefficients(&y), poly[..=k])
        }
    }
    #[test]
    fn honest_and_independent_replay_with_swapped_book() {
        let (mut b, y, p) = sample();
        let mut c = Coins::default();
        run(&b, &[1, 2], &y, &p, &mut c).unwrap();
        let mut replay = Read {
            rows: c.rows.clone().into_iter(),
            rolls: c.rolls.clone().into_iter(),
        };
        PAPER_ADDS.with(|n| n.set(0));
        PAPER_MULS.with(|n| n.set(0));
        run(&b, &[1, 2], &y, &p, &mut replay).unwrap();
        // Substitute the test header in the four rows of the verifier cost theorem.
        assert_eq!(PAPER_MULS.with(|n| n.get()), 2982);
        assert_eq!(PAPER_ADDS.with(|n| n.get()), 4959);
        let mut printed = Vec::new();
        b.print(&mut printed).unwrap();
        let from_tape = || Read {
            rows: c.rows.clone().into_iter(),
            rolls: c.rolls.clone().into_iter(),
        };
        replay_printed(&mut printed.as_slice(), &[1, 2], &y, &p, &mut from_tape()).unwrap();
        printed.extend_from_slice(b" 1\n");
        assert!(
            replay_printed(&mut printed.as_slice(), &[1, 2], &y, &p, &mut from_tape()).is_err()
        );
        let off = b.layout.parts[2].offset;
        b.slots[off] += 1;
        assert!(run(&b, &[1, 2], &y, &p, &mut Read::from(c)).is_err());
    }
    #[test]
    fn shared_batch_has_one_terminal_and_book_mass_is_enforced() {
        struct Count<'a> {
            coins: &'a mut Coins,
            terminals: usize,
        }
        impl Paper for Count<'_> {
            fn proving(&self) -> bool {
                true
            }
            fn roll(&mut self, k: &str) -> Check<E> {
                self.coins.roll(k)
            }
            fn row(&mut self, k: &str, v: &[E]) -> Check<Vec<E>> {
                if k == "terminal W and kernel" {
                    self.terminals += 1
                }
                self.coins.row(k, v)
            }
        }
        let (mut b, y, p) = sample();
        let mut coins = Coins::default();
        let mut channel = Count {
            coins: &mut coins,
            terminals: 0,
        };
        let statement = (&[1, 2][..], &y[..], &p);
        run_batch(&b, &[statement, statement], &mut channel).unwrap();
        assert_eq!(channel.terminals, 1);
        // Six valid four-digit weights in a single block exceed the certified mass.
        // An empty claim list isolates the public book check from the arithmetic IP.
        let fake = Slice {
            offset: 0,
            rows: 1,
            cols: 8,
        };
        b.layout = Layout {
            parts: vec![fake],
            width: 3,
        };
        b.slots = vec![9999; 8];
        assert!(weight_fold(&mut Coins::default(), &b, &[], &[8], None).is_err());
        weight_fold(&mut Coins::default(), &b, &[], &[4], None).unwrap();
        assert_eq!(
            make_dense(&b, 0, &[1; 8], &[80], &[492]).unwrap().block_log,
            2
        );
    }
    #[test]
    fn forged_logit_gain_rope_argmax_carry_and_digits() {
        assert!(check_digit_mac(99, 99, 99, 99, 99, 99).is_ok());
        assert!(check_digit_mac(99, 99, 99, 99, 99, 98).is_err());
        assert!(check_digit_mac(99, 99, 99, 99, 99, 100).is_err());
        let (b, y, p) = sample();
        let reject =
            |p: &Packet, y: &[i64]| assert!(run(&b, &[1, 2], y, p, &mut Coins::default()).is_err());
        let mut bad = p.clone();
        bad.cls.out[0] += P;
        reject(&bad, &bad.cls.out);
        // Make the exact raw reconstruction agree as well. Only the matrix IP
        // distinguishes the forged digit columns from the true dot.
        for (cell, increment) in bad.cls.partials[..6].iter_mut().zip([3, 8, 9, 9, 9, 9]) {
            *cell += increment
        }
        assert_eq!(
            run(&b, &[1, 2], &bad.cls.out, &bad, &mut Coins::default()),
            Err("sumcheck endpoint sum".into())
        );
        let mut bad = p.clone();
        bad.layers[0].a[0].g += 1;
        reject(&bad, &y);
        let mut bad = p.clone();
        bad.layers[0].heads[0].qr[0] += 1;
        reject(&bad, &y);
        let mut bad = p.clone();
        bad.layers[0].heads[0].row[1].arg ^= 1;
        reject(&bad, &y);
        let mut bad = p.clone();
        bad.layers[0].dense[0].partials[0] = 250000;
        reject(&bad, &y);
        let mut bad = p.clone();
        bad.layers[0].gates[0].exp.u = 100;
        reject(&bad, &y);
        let mut bad = p.clone();
        bad.layers[0].dense[0].partials[0] += 1;
        bad.layers[0].dense[0].rem[0] += 1;
        reject(&bad, &y);
    }
    #[test]
    fn forged_postcard_multiset_and_round_polynomial() {
        let (b, y, mut p) = sample();
        let m = &mut p.counts[0];
        let i = m.iter().position(|&x| x > 0).unwrap();
        m[i] -= 1;
        m[(i + 1) % 300] += 1;
        assert!(run(&b, &[1, 2], &y, &p, &mut Coins::default()).is_err());
        let (b, y, p) = sample();
        let mut c = Coins::default();
        run(&b, &[1, 2], &y, &p, &mut c).unwrap();
        c.rows[0][0] = c.rows[0][0] + E::ONE;
        assert!(run(&b, &[1, 2], &y, &p, &mut Read::from(c)).is_err())
    }
}
