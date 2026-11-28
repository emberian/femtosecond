//! Incremental fixed-point inference certificates. The verifier constructs the tensor
//! schedule from the instance. Only commitments and sumcheck messages cross the wire.
use crate::model::{
    isqrt_u128, ArenaSlice, ExpPostcard, ModelConfig, PowerOfTwoArena, QuantizedWeights,
};
use crate::sumcheck::*;
use crate::transcript_hash::Transcript;
use crate::worksheet::{
    execute_matmul_tile, LayerExecutionTrace, MatmulTileRequest, RmsNormResponse, Stage,
    WorksheetId, BK, BM, BN,
};
use ark_ff::{AdditiveGroup, Field};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use serde::{Deserialize, Serialize};
use std::{borrow::Cow, collections::BTreeMap, fs, path::Path};
use whir::algebra::{
    embedding::Identity,
    fields::Field128 as F,
    linear_form::{LinearForm, MultilinearExtension},
};
use whir::{
    hash,
    parameters::ProtocolParameters,
    protocols::whir::{Config, Witness},
    transcript::{codecs::Empty, DomainSeparator, Proof, ProverState, VerifierState},
};

type Result<T, E = String> = std::result::Result<T, E>;
type Root = [u8; 32];
const VERSION: &str = "femtosecond.incremental.whir.v1";
const MAX_LOG: usize = 28;
fn field(x: i128) -> F {
    if x < 0 {
        -F::from(x.unsigned_abs())
    } else {
        F::from(x as u128)
    }
}
fn log(n: usize) -> usize {
    n.next_power_of_two().ilog2() as usize
}
fn encode(v: &impl CanonicalSerialize) -> Vec<u8> {
    let mut b = Vec::new();
    v.serialize_compressed(&mut b).unwrap();
    b
}
fn decode<T: CanonicalDeserialize>(mut bytes: &[u8]) -> Result<T> {
    let v = T::deserialize_compressed(&mut bytes).map_err(|e| e.to_string())?;
    if !bytes.is_empty() {
        return Err("trailing bytes".into());
    }
    Ok(v)
}
fn params(n: usize) -> Config<Identity<F>> {
    Config::new(
        n,
        &ProtocolParameters {
            security_level: 100,
            pow_bits: 12,
            initial_folding_factor: n.ilog2().min(4) as usize,
            folding_factor: 4,
            unique_decoding: true,
            starting_log_inv_rate: 1,
            batch_size: 1,
            hash_id: hash::BLAKE3,
        },
    )
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Dimensions {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    pub seq_len: usize,
    pub shared_weights: bool,
}
impl From<ModelConfig> for Dimensions {
    fn from(c: ModelConfig) -> Self {
        Self {
            dim: c.dim,
            hidden_dim: c.hidden_dim,
            n_layers: c.n_layers,
            n_heads: c.n_heads,
            n_kv_heads: c.n_kv_heads,
            vocab_size: c.vocab_size,
            seq_len: c.seq_len,
            shared_weights: c.shared_weights,
        }
    }
}
impl Dimensions {
    fn config(self) -> Result<ModelConfig> {
        let Self {
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            vocab_size,
            seq_len,
            shared_weights,
        } = self;
        if !(1..=4096).contains(&dim)
            || !(1..=65536).contains(&hidden_dim)
            || !(1..=1024).contains(&n_layers)
            || n_heads == 0
            || n_kv_heads == 0
            || dim % n_heads != 0
            || n_heads % n_kv_heads != 0
            || (dim / n_heads) % 2 != 0
            || !(1..=1 << 20).contains(&vocab_size)
            || !(1..=65536).contains(&seq_len)
        {
            return Err("unsupported model dimensions".into());
        }
        Ok(ModelConfig {
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            vocab_size,
            seq_len,
            shared_weights,
        })
    }
}
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct ModelManifest {
    pub protocol: String,
    pub config: Dimensions,
    pub root: String,
}
impl ModelManifest {
    fn root(&self) -> Result<Root> {
        if self.protocol != VERSION {
            return Err("unknown accumulator protocol".into());
        }
        hex::decode(&self.root)
            .map_err(|e| e.to_string())?
            .try_into()
            .map_err(|_| "expected 32-byte commitment".into())
    }
}

#[derive(Clone, Copy)]
struct Axis {
    groups: usize,
    width: usize,
}
impl Axis {
    fn flat(width: usize) -> Self {
        Self { groups: 1, width }
    }
    fn size(self) -> usize {
        self.groups.next_power_of_two() * self.width.next_power_of_two()
    }
    fn logical(self) -> usize {
        self.groups * self.width
    }
    fn physical(self, i: usize) -> usize {
        i / self.width * self.width.next_power_of_two() + i % self.width
    }
    fn valid(self, i: usize) -> bool {
        i / self.width.next_power_of_two() < self.groups
            && i % self.width.next_power_of_two() < self.width
    }
}
#[derive(Clone, Copy)]
struct Matrix(Axis, Axis);
impl Matrix {
    fn size(self) -> usize {
        self.0.size() * self.1.size()
    }
    fn pack(self, v: &[i64]) -> Vec<i128> {
        assert_eq!(v.len(), self.0.logical() * self.1.logical());
        let mut a = vec![0; self.size()];
        for (i, &x) in v.iter().enumerate() {
            a[self.0.physical(i / self.1.logical()) * self.1.size()
                + self.1.physical(i % self.1.logical())] = i128::from(x);
        }
        a
    }
}
const EMB: usize = 0;
const ATT: usize = 0;
const Q: usize = 1;
const K: usize = 2;
const V: usize = 3;
const O: usize = 4;
const FFN: usize = 5;
const W1: usize = 6;
const W2: usize = 7;
const W3: usize = 8;
fn layer_weight(l: usize, id: usize) -> usize {
    1 + l * 9 + id
}
fn axes(c: ModelConfig) -> (Axis, Axis, Axis) {
    (
        Axis {
            groups: c.n_heads,
            width: c.head_size(),
        },
        Axis {
            groups: c.n_kv_heads,
            width: c.head_size(),
        },
        Axis::flat(c.hidden_dim),
    )
}
// This is the metadata-only counterpart of PowerOfTwoArena::finalize.
fn layout(sizes: &[usize]) -> Result<(usize, Vec<ArenaSlice>)> {
    let total = sizes
        .iter()
        .try_fold(0usize, |s, k| s.checked_add(*k))
        .ok_or("arena overflow")?;
    if total == 0 || total > 1 << MAX_LOG {
        return Err("unsupported arena size".into());
    }
    let n = total.next_power_of_two();
    let mut ids: Vec<_> = (0..sizes.len()).collect();
    ids.sort_by_key(|&i| (std::cmp::Reverse(sizes[i]), i));
    let mut slices = vec![
        ArenaSlice {
            offset: 0,
            log2_len: 0,
            total_log2: n.ilog2()
        };
        sizes.len()
    ];
    let mut off = 0;
    for i in ids {
        slices[i].offset = off;
        slices[i].log2_len = sizes[i].ilog2();
        off += sizes[i];
    }
    Ok((n, slices))
}
struct ModelLayout {
    shapes: Vec<Matrix>,
    slices: Vec<ArenaSlice>,
    size: usize,
}
impl ModelLayout {
    fn new(c: ModelConfig) -> Result<Self> {
        let (d, k, h) = axes(c);
        let one = Axis::flat(1);
        let emb = Matrix(Axis::flat(c.vocab_size), d);
        let mut shapes = vec![emb];
        for _ in 0..c.n_layers {
            shapes.extend([
                Matrix(one, d),
                Matrix(d, d),
                Matrix(k, d),
                Matrix(k, d),
                Matrix(d, d),
                Matrix(one, d),
                Matrix(h, d),
                Matrix(d, h),
                Matrix(h, d),
            ]);
        }
        let freq = Matrix(Axis::flat(c.seq_len), Axis::flat(c.head_size() / 2));
        shapes.extend([Matrix(one, d), freq, freq]);
        if !c.shared_weights {
            shapes.push(emb)
        }
        let (size, slices) = layout(&shapes.iter().map(|s| s.size()).collect::<Vec<_>>())?;
        Ok(Self {
            shapes,
            slices,
            size,
        })
    }
    fn tensors<'a>(&self, w: &'a QuantizedWeights) -> Vec<&'a [i64]> {
        let mut all = vec![w.tok_emb.as_slice()];
        for l in 0..w.cfg.n_layers {
            for a in [
                &w.rms_att, &w.wq, &w.wk, &w.wv, &w.wo, &w.rms_ffn, &w.w1, &w.w2, &w.w3,
            ] {
                let n = a.len() / w.cfg.n_layers;
                all.push(&a[l * n..(l + 1) * n]);
            }
        }
        all.extend([w.rms_final.as_slice(), &w.freq_real, &w.freq_imag]);
        if let Some(cls) = &w.wcls {
            all.push(cls)
        }
        all
    }
}

struct Committed {
    values: Vec<F>,
    witness: Witness<F, Identity<F>>,
    root: Root,
}
impl Committed {
    fn new(values: Vec<F>) -> Self {
        let cfg = params(values.len());
        let ds = DomainSeparator::protocol(&cfg)
            .session(&VERSION)
            .instance(&Empty);
        let mut p = ProverState::new_std(&ds);
        let witness = cfg.commit(&mut p, &[&values]);
        let msg = p.proof();
        let root = msg
            .narg_string
            .try_into()
            .expect("unique decoding emits one Merkle root");
        Self {
            values,
            witness,
            root,
        }
    }
}
pub struct WeightState {
    pub manifest: ModelManifest,
    weights: Committed,
}
pub fn commit_model_weights(w: &QuantizedWeights) -> Result<WeightState> {
    let config = Dimensions::from(w.cfg);
    let l = ModelLayout::new(config.config()?)?;
    let mut pack = PowerOfTwoArena::new();
    for (shape, v) in l.shapes.iter().zip(l.tensors(w)) {
        if v.iter().any(|&x| !(-500_000_000..500_000_000).contains(&x)) {
            return Err("weight exceeds signed three-digit-group domain".into());
        }
        pack.push(shape.pack(v).into_iter().map(field).collect());
    }
    let (values, slices) = pack.finalize();
    assert_eq!(slices, l.slices);
    let weights = Committed::new(values);
    Ok(WeightState {
        manifest: ModelManifest {
            config,
            protocol: VERSION.into(),
            root: hex::encode(weights.root),
        },
        weights,
    })
}
impl WeightState {
    pub fn save(&self, path: &Path) -> Result<()> {
        use std::io::{BufWriter, Write};
        let mut out = BufWriter::new(fs::File::create(path).map_err(|e| e.to_string())?);
        let metadata = serde_json::to_vec(&self.manifest).map_err(|e| e.to_string())?;
        (
            &metadata,
            &self.weights.values,
            &self.weights.witness.matrix,
        )
            .serialize_compressed(&mut out)
            .map_err(|e| e.to_string())?;
        serde_json::to_writer(&mut out, &self.weights.witness.matrix_witness)
            .map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())
    }
    pub fn load(path: &Path) -> Result<Self> {
        use std::io::BufReader;
        let mut input = BufReader::new(fs::File::open(path).map_err(|e| e.to_string())?);
        let (meta, values, matrix) =
            <(Vec<u8>, Vec<F>, Vec<F>)>::deserialize_compressed(&mut input)
                .map_err(|e| e.to_string())?;
        let manifest: ModelManifest = serde_json::from_slice(&meta).map_err(|e| e.to_string())?;
        let root = manifest.root()?;
        let l = ModelLayout::new(manifest.config.config()?)?;
        if values.len() != l.size || matrix.len() != 2 * l.size {
            return Err("invalid saved model state dimensions".into());
        }
        let matrix_witness = serde_json::from_reader(input).map_err(|e| e.to_string())?;
        Ok(Self {
            manifest,
            weights: Committed {
                values,
                witness: Witness::<F, Identity<F>> {
                    matrix,
                    matrix_witness,
                    out_of_domain: Default::default(),
                },
                root,
            },
        })
    }
}

#[derive(Clone)]
struct Claim {
    slice: ArenaSlice,
    point: Vec<F>,
    value: F,
}
impl LinearForm<F> for Claim {
    fn size(&self) -> usize {
        1 << self.slice.total_log2
    }
    fn accumulate(&self, out: &mut [F], s: F) {
        let mut pt = self.point.clone();
        pt.reverse();
        MultilinearExtension::new(pt).accumulate(
            &mut out[self.slice.offset..self.slice.offset + self.slice.len()],
            s,
        );
    }
    fn mle_evaluate(&self, pt: &[F]) -> F {
        let mut q = self.slice.lift_point(&self.point);
        q.reverse();
        MultilinearExtension::new(q).mle_evaluate(pt)
    }
}
#[derive(Clone, Default, CanonicalSerialize, CanonicalDeserialize)]
struct Opening {
    narg: Vec<u8>,
    hints: Vec<u8>,
    pattern: Vec<u8>,
}
impl Opening {
    fn upstream(&self) -> Result<Proof> {
        if self.pattern.is_empty() == cfg!(debug_assertions) {
            return Err("WHIR transcript profile mismatch (public artifacts use --release)".into());
        }
        Ok(Proof {
            narg_string: self.narg.clone(),
            hints: self.hints.clone(),
            #[cfg(debug_assertions)]
            pattern: serde_json::from_slice(&self.pattern).map_err(|e| e.to_string())?,
        })
    }
}
fn opening_session(context: Root, root: Root, claims: &[Claim]) -> Root {
    let mut h = blake3::Hasher::new_derive_key("femtosecond WHIR opening v1");
    h.update(&context);
    h.update(&root);
    h.update(&(claims.len() as u64).to_le_bytes());
    for c in claims {
        h.update(&encode(&c.slice.lift_point(&c.point)));
        h.update(&encode(&c.value));
    }
    *h.finalize().as_bytes()
}
fn open_committed(c: &Committed, claims: &[Claim], context: Root) -> Opening {
    let cfg = params(c.values.len());
    let session = opening_session(context, c.root, claims);
    let ds = DomainSeparator::protocol(&cfg)
        .session(&session)
        .instance(&Empty);
    let mut p = ProverState::new_std(&ds);
    p.prover_message(&hash::Hash(c.root));
    let values: Vec<_> = claims.iter().map(|q| q.value).collect();
    let forms = claims
        .iter()
        .map(|q| Box::new(q.clone()) as Box<dyn LinearForm<F>>)
        .collect();
    let _ = cfg.prove(
        &mut p,
        vec![Cow::Borrowed(&c.values)],
        vec![Cow::Borrowed(&c.witness)],
        forms,
        Cow::Owned(values),
    );
    let proof = p.proof();
    Opening {
        narg: proof.narg_string,
        hints: proof.hints,
        pattern: {
            #[cfg(debug_assertions)]
            {
                serde_json::to_vec(&proof.pattern).unwrap()
            }
            #[cfg(not(debug_assertions))]
            {
                vec![]
            }
        },
    }
}
fn verify_opening(
    n: usize,
    root: Root,
    claims: &[Claim],
    context: Root,
    pf: &Opening,
) -> Result<()> {
    if !pf.narg.starts_with(&root) {
        return Err("WHIR root mismatch".into());
    }
    let cfg = params(n);
    let session = opening_session(context, root, claims);
    let ds = DomainSeparator::protocol(&cfg)
        .session(&session)
        .instance(&Empty);
    let proof = pf.upstream()?;
    let mut v = VerifierState::new_std(&ds, &proof);
    let err = |_| "WHIR opening rejected".to_string();
    let com = cfg.receive_commitment(&mut v).map_err(err)?;
    let values: Vec<_> = claims.iter().map(|q| q.value).collect();
    cfg.verify(&mut v, &[&com], &values)
        .map_err(err)?
        .verify(claims.iter().map(|q| q as &dyn LinearForm<F>))
        .map_err(err)?;
    v.check_eof().map_err(err)
}

// Tensor views map each source address bit to a destination bit, a constant,
// or a Boolean sum. This covers broadcasts, transposes, heads and row sums.
type Id = usize;
#[derive(Clone, Copy)]
enum Bit {
    At(usize),
    Fixed(bool),
    Sum,
}
fn axis(start: usize, n: usize) -> Vec<Bit> {
    (start..start + n).map(Bit::At).collect()
}
fn fixed(i: usize, n: usize) -> Vec<Bit> {
    (0..n).map(|b| Bit::Fixed(i >> b & 1 == 1)).collect()
}
#[derive(Clone)]
enum Source {
    Raw,
    Inverse,
    Weight(usize),
    Input,
    Output,
    Logits,
    View(Id, Vec<Bit>),
    Mask(Matrix),
    Causal(usize),
    Table,
}
struct Column {
    bits: usize,
    src: Source,
    ints: Vec<i128>,
    fields: Vec<F>,
}
#[derive(Clone, Copy)]
struct Product {
    x: Id,
    w: Id,
    z: Id,
    m: usize,
    k: usize,
    n: usize,
}
#[derive(Clone, Copy)]
struct CausalProduct {
    q: Id,
    k: Id,
    dot: Id,
    time_bits: usize,
    width_bits: usize,
}
#[derive(Clone, Copy)]
struct Query {
    index: Id,
    value: Option<Id>,
    tag: usize,
}
struct Relation {
    step: usize,
    proving: bool,
    cols: Vec<Column>,
    products: Vec<Product>,
    causal_products: Vec<CausalProduct>,
    gates: BTreeMap<usize, Vec<QuadraticGate<F>>>,
    queries: Vec<Query>,
    inverses: Vec<Id>,
    multiplicity: Id,
    table: Id,
    out: Id,
}
type Expr = AffineExpr<F>;
fn expr(c: i128, terms: &[(i128, Id)]) -> Expr {
    Expr {
        constant: field(c),
        terms: terms.iter().map(|&(k, i)| (field(k), i)).collect(),
    }
}
impl Relation {
    fn new(proving: bool) -> Self {
        Self {
            step: 0,
            proving,
            cols: vec![],
            products: vec![],
            causal_products: vec![],
            gates: BTreeMap::new(),
            queries: vec![],
            inverses: vec![],
            multiplicity: 0,
            table: 0,
            out: 0,
        }
    }
    fn put(&mut self, bits: usize, src: Source, ints: Vec<i128>) -> Id {
        let id = self.cols.len();
        self.cols.push(Column {
            bits,
            src,
            ints,
            fields: vec![],
        });
        id
    }
    fn make(&mut self, bits: usize, src: Source, f: impl Fn(&Self, usize) -> i128) -> Id {
        let vals = if self.proving {
            (0..1 << bits).map(|i| f(self, i)).collect()
        } else {
            vec![]
        };
        self.put(bits, src, vals)
    }
    fn bits(&self, x: Id) -> usize {
        self.cols[x].bits
    }
    fn at(&self, x: Id, i: usize) -> i128 {
        self.cols[x].ints[i]
    }
    fn vals(&self, x: Id) -> Vec<F> {
        if self.cols[x].fields.is_empty() {
            self.cols[x].ints.iter().copied().map(field).collect()
        } else {
            self.cols[x].fields.clone()
        }
    }
    fn view(&mut self, src: Id, bits: usize, map: Vec<Bit>) -> Id {
        assert_eq!(self.bits(src), map.len());
        let sums: Vec<_> = map
            .iter()
            .enumerate()
            .filter_map(|(i, b)| matches!(b, Bit::Sum).then_some(i))
            .collect();
        let vals = if self.proving {
            (0..1 << bits)
                .map(|i: usize| {
                    let base = map.iter().enumerate().fold(0usize, |v, (b, sel)| {
                        v | (match sel {
                            Bit::At(j) => i >> j & 1,
                            Bit::Fixed(v) => *v as usize,
                            Bit::Sum => 0,
                        } << b)
                    });
                    (0..1usize << sums.len())
                        .map(|s| {
                            self.at(
                                src,
                                sums.iter()
                                    .enumerate()
                                    .fold(base, |v, (j, b)| v | ((s >> j & 1) << b)),
                            )
                        })
                        .sum()
                })
                .collect()
        } else {
            vec![]
        };
        self.put(bits, Source::View(src, map), vals)
    }
    fn gate(&mut self, bits: usize, a: Expr, b: Expr, c: Expr) {
        self.gates
            .entry(bits)
            .or_default()
            .push(QuadraticGate { a, b, c })
    }
    fn zero(&mut self, bits: usize, c: Expr) {
        self.gate(bits, Expr::zero(), Expr::zero(), c)
    }
    fn equal(&mut self, a: Id, b: Id) {
        assert_eq!(self.bits(a), self.bits(b));
        self.zero(self.bits(a), expr(0, &[(1, a), (-1, b)]))
    }
    fn lin(&mut self, c: i128, terms: &[(i128, Id)]) -> Id {
        let bits = self.bits(terms[0].1);
        let z = self.make(bits, Source::Raw, |s, i| {
            c + terms.iter().map(|&(k, x)| k * s.at(x, i)).sum::<i128>()
        });
        self.zero(bits, expr(c, terms).add_term(-F::ONE, z));
        z
    }
    fn mul(&mut self, x: Id, y: Id) -> Id {
        let bits = self.bits(x);
        assert_eq!(bits, self.bits(y));
        let z = self.make(bits, Source::Raw, |s, i| s.at(x, i) * s.at(y, i));
        self.gate(bits, Expr::col(x), Expr::col(y), expr(0, &[(-1, z)]));
        z
    }
    fn boolean(&mut self, x: Id) {
        self.gate(
            self.bits(x),
            Expr::col(x),
            expr(-1, &[(1, x)]),
            Expr::zero(),
        )
    }
    fn mask(&mut self, m: Matrix) -> Id {
        self.make(log(m.size()), Source::Mask(m), |_, i| {
            (m.0.valid(i / m.1.size()) && m.1.valid(i % m.1.size())) as i128
        })
    }
    fn only_active(&mut self, x: Id, mask: Id) {
        self.gate(
            self.bits(x),
            Expr::col(x),
            expr(-1, &[(1, mask)]),
            Expr::zero(),
        )
    }
    // Prove 0 <= x + bias < 1000^digits, including on padding.
    fn range(&mut self, x: Id, bias: i128, digits: u32) {
        let bits = self.bits(x);
        let mut e = expr(bias, &[(1, x)]);
        for j in 0..digits {
            let place = 1000i128.pow(j);
            let d = if bias == 0 && digits == 1 {
                x
            } else {
                self.make(bits, Source::Raw, |s, i| {
                    (s.at(x, i) + bias).div_euclid(place).rem_euclid(1000)
                })
            };
            self.queries.push(Query {
                index: d,
                value: None,
                tag: 0,
            });
            e = e.add_term(-field(place), d);
        }
        if bias != 0 || digits != 1 {
            self.zero(bits, e)
        }
    }
    fn signed(&mut self, x: Id) {
        self.range(x, 500_000_000, 3)
    }
    fn divide(&mut self, z: Id, den: i128) -> Id {
        self.divide_with_rows(z, den, None)
    }
    fn divide_with_rows(
        &mut self,
        z: Id,
        den: i128,
        rows: Option<(&[RmsNormResponse], Axis)>,
    ) -> Id {
        let bits = self.bits(z);
        let q = self.make(bits, Source::Raw, |s, i| {
            (s.at(z, i) + den / 2).div_euclid(den)
        });
        if let Some((rows, a)) = rows {
            for (t, r) in rows.iter().enumerate() {
                for (e, &v) in r.y_row.iter().enumerate() {
                    self.cols[q].ints[t * a.size() + a.physical(e)] = i128::from(v)
                }
            }
        }
        let r = self.lin(den / 2, &[(1, z), (-den, q)]);
        if let Some((rows, a)) = rows {
            for (t, row) in rows.iter().enumerate() {
                for (e, &v) in row.rem_row.iter().enumerate() {
                    self.cols[r].ints[t * a.size() + a.physical(e)] = i128::from(v)
                }
            }
        }
        let k = if den == 1000 { 1 } else { 2 };
        self.range(r, 0, k);
        if den != 1000i128.pow(k) {
            let complement = self.lin(den - 1, &[(-1, r)]);
            self.range(complement, 0, k);
        }
        self.signed(q);
        q
    }
    fn variable_divide(&mut self, z: Id, d: Id, digits: u32) -> Id {
        let bits = self.bits(z);
        let half = self.make(bits, Source::Raw, |s, i| s.at(d, i) / 2);
        self.range(half, 0, digits);
        let parity = self.lin(0, &[(1, d), (-2, half)]);
        self.boolean(parity);
        let q = self.make(bits, Source::Raw, |s, i| {
            (s.at(z, i) + s.at(half, i)).div_euclid(s.at(d, i))
        });
        let qd = self.mul(q, d);
        let r = self.lin(0, &[(1, z), (1, half), (-1, qd)]);
        let slack = self.lin(-1, &[(1, d), (-1, r)]);
        self.range(r, 0, digits);
        self.range(slack, 0, digits);
        self.signed(q);
        q
    }
    fn row_sum(&mut self, x: Id, width: usize) -> Id {
        let rows = self.bits(x) - width;
        let map = [vec![Bit::Sum; width], axis(0, rows)].concat();
        self.view(x, rows, map)
    }
    fn broadcast_rows(&mut self, x: Id, width: usize) -> Id {
        let rows = self.bits(x);
        self.view(x, rows + width, axis(width, rows))
    }
    fn rms(
        &mut self,
        c: ModelConfig,
        x: Id,
        gamma: Id,
        width: usize,
        rows: Option<&[RmsNormResponse]>,
    ) -> Id {
        let square = self.mul(x, x);
        let sum = self.row_sum(square, width);
        let m = self.lin(c.rms_eps_int() as i128, &[(1, sum)]);
        if let Some(rows) = rows {
            for (i, r) in rows.iter().enumerate() {
                self.cols[m].ints[i] = r.sum_sq_plus_eps as i128;
            }
        }
        let num = c.rms_numerator() as i128;
        let g = self.make(self.bits(m), Source::Raw, |s, i| {
            isqrt_u128((num / s.at(m, i)) as u128) as i128
        });
        if let Some(rows) = rows {
            for (t, r) in rows.iter().enumerate() {
                self.cols[g].ints[t] = i128::from(r.inv_rms_g)
            }
        }
        self.range(g, 0, 2);
        let gg = self.mul(g, g);
        let ggm = self.mul(gg, m);
        let lo = self.lin(num, &[(-1, ggm)]);
        let gm = self.mul(g, m);
        let hi = self.lin(-1 - num, &[(1, ggm), (2, gm), (1, m)]);
        if let Some(rows) = rows {
            for (t, r) in rows.iter().enumerate() {
                self.cols[lo].ints[t] = r.slack_lo as i128;
                self.cols[hi].ints[t] = r.slack_hi as i128;
            }
        }
        self.range(lo, 0, 6);
        self.range(hi, 0, 8);
        let gb = self.broadcast_rows(g, width);
        let gain = self.view(gamma, self.bits(x), axis(0, width));
        let xg = self.mul(x, gb);
        let prod = self.mul(xg, gain);
        self.divide_with_rows(prod, 1_000_000, rows.map(|r| (r, axes(c).0)))
    }
    fn postcard(&mut self, d: Id, pc: &ExpPostcard) -> Id {
        let n = self.bits(d);
        let clip = self.make(n, Source::Raw, |s, i| (s.at(d, i) >= 10_000) as i128);
        self.boolean(clip);
        let active = self.lin(1, &[(-1, clip)]);
        let small = self.mul(active, d);
        let slack = self.lin(-10_000, &[(1, d)]);
        let slack = self.mul(clip, slack);
        self.range(slack, 0, 4);
        let u = self.make(n, Source::Raw, |s, i| s.at(small, i) / 100);
        let v = self.lin(0, &[(1, small), (-100, u)]);
        let hi = self.make(n, Source::Raw, |s, i| pc.t_hi[s.at(u, i) as usize] as i128);
        let lo = self.make(n, Source::Raw, |s, i| pc.t_lo[s.at(v, i) as usize] as i128);
        self.queries.extend([
            Query {
                index: u,
                value: Some(hi),
                tag: 1,
            },
            Query {
                index: v,
                value: Some(lo),
                tag: 2,
            },
        ]);
        let prod = self.mul(hi, lo);
        let ev = self.divide(prod, 10_000);
        self.mul(active, ev)
    }
    fn swiglu(&mut self, x: Id, h3: Id, pc: &ExpPostcard) -> Id {
        let neg = self.make(self.bits(x), Source::Raw, |s, i| (s.at(x, i) < 0) as i128);
        self.boolean(neg);
        let nx = self.mul(neg, x);
        let abs = self.lin(0, &[(1, x), (-2, nx)]);
        self.range(abs, 0, 3);
        let e = self.postcard(abs, pc);
        let den = self.lin(10_000, &[(1, e)]);
        let ne = self.mul(nx, e);
        let num = self.lin(0, &[(10_000, x), (-10_000, nx), (1, ne)]);
        let silu = self.variable_divide(num, den, 2);
        let gate = self.mul(silu, h3);
        self.divide(gate, 1000)
    }
    fn rowdot(&mut self, x: Id, w: Id, k: usize, stage: Stage, given: Option<Vec<i128>>) -> Id {
        let m = (1 << self.bits(x)) / k;
        let n = (1 << self.bits(w)) / k;
        let mut vals = vec![];
        if let Some(z) = given {
            vals = z;
        } else if self.proving {
            vals.resize(m * n, 0);
            // The worksheet uses output rows, reduction features and token columns.
            for o in (0..n).step_by(BM) {
                for t in (0..m).step_by(BN) {
                    for u in (0..k).step_by(BK) {
                        let mut a = [[0; BK]; BM];
                        let mut b = [[0; BN]; BK];
                        for i in 0..BM.min(n - o) {
                            for j in 0..BK.min(k - u) {
                                a[i][j] = self.at(w, (o + i) * k + u + j) as i64
                            }
                        }
                        for j in 0..BK.min(k - u) {
                            for i in 0..BN.min(m - t) {
                                b[j][i] = self.at(x, (t + i) * k + u + j) as i64
                            }
                        }
                        let id = WorksheetId {
                            layer: self.step.saturating_sub(1) as u16,
                            stage,
                            tile_m: (o / BM) as u16,
                            tile_k: (u / BK) as u16,
                            tile_n: (t / BN) as u16,
                        };
                        let sheet = execute_matmul_tile(
                            &MatmulTileRequest::new(id, a, b),
                            "integer row dot",
                        );
                        for i in 0..BM.min(n - o) {
                            for j in 0..BN.min(m - t) {
                                vals[(t + j) * n + o + i] += i128::from(sheet.z[i][j]);
                            }
                        }
                    }
                }
            }
        }
        let z = self.put(log(m * n), Source::Raw, vals);
        self.products.push(Product { x, w, z, m, k, n });
        z
    }
    fn proj(&mut self, x: Id, w: Id, k: usize, stage: Stage, given: Option<Vec<i128>>) -> Id {
        let z = self.rowdot(x, w, k, stage, given);
        self.divide(z, 1000)
    }
    fn head(&mut self, x: Id, h: usize, width: usize, heads: usize) -> Id {
        let t = self.bits(x) - width - heads;
        self.view(
            x,
            width + t,
            [axis(0, width), fixed(h, heads), axis(width, t)].concat(),
        )
    }
    fn zip_parts(&mut self, parts: &[Id], width: usize) -> Id {
        let h = log(parts.len());
        let total = self.bits(parts[0]) + h;
        let out = self.make(total, Source::Raw, |s, i| {
            let group = (i >> width) & ((1 << h) - 1);
            let idx = ((i >> (h + width)) << width) + (i & ((1 << width) - 1));
            parts.get(group).map_or(0, |&p| s.at(p, idx))
        });
        for j in 0..1 << h {
            let view = self.head(out, j, width, h);
            if let Some(&p) = parts.get(j) {
                self.equal(view, p)
            } else {
                self.zero(self.bits(view), Expr::col(view))
            }
        }
        out
    }
    fn rope(&mut self, x: Id, cr: Id, ci: Id) -> Id {
        let n = self.bits(x) - 1;
        let even = self.view(x, n, [fixed(0, 1), axis(0, n)].concat());
        let odd = self.view(x, n, [fixed(1, 1), axis(0, n)].concat());
        let ac = self.mul(even, cr);
        let bs = self.mul(odd, ci);
        let as_ = self.mul(even, ci);
        let bc = self.mul(odd, cr);
        let real = self.lin(0, &[(1, ac), (-1, bs)]);
        let imag = self.lin(0, &[(1, as_), (1, bc)]);
        let real = self.divide(real, 1000);
        let imag = self.divide(imag, 1000);
        self.zip_parts(&[real, imag], 0)
    }
    fn attention(
        &mut self,
        c: ModelConfig,
        tokens: usize,
        q: Id,
        k: Id,
        v: Id,
        pc: &ExpPostcard,
        given: Option<&crate::worksheet::AttentionHeadResponse>,
    ) -> Id {
        let t = log(tokens);
        let d = log(c.head_size());
        let stride = 1 << d;
        let dot = self.make(2 * t, Source::Raw, |s, i| {
            let row = i >> t;
            let col = i % (1 << t);
            if row >= tokens || col > row {
                return 0;
            }
            if let Some(a) = given {
                let r = &a.rows[row];
                return (r.scores[col] as i128 * 1_000_000 + r.score_rems[col] as i128 - 500_000)
                    / c.attn_scale_kappa() as i128;
            }
            (0..c.head_size())
                .map(|e| s.at(q, row * stride + e) * s.at(k, col * stride + e))
                .sum()
        });
        self.causal_products.push(CausalProduct {
            q,
            k,
            dot,
            time_bits: t,
            width_bits: d,
        });
        let scaled = self.lin(0, &[(c.attn_scale_kappa() as i128, dot)]);
        let scores = self.divide(scaled, 1_000_000);
        let causal = self.make(2 * t, Source::Causal(tokens), |_, i| {
            ((i >> t) < tokens && (i & ((1 << t) - 1)) <= (i >> t)) as i128
        });
        let rows = self.mask(Matrix(Axis::flat(1), Axis::flat(tokens)));
        let max = self.make(t, Source::Raw, |s, i| {
            if i < tokens {
                (0..=i).map(|j| s.at(scores, (i << t) + j)).max().unwrap()
            } else {
                0
            }
        });
        let maxb = self.broadcast_rows(max, t);
        let diff = self.lin(0, &[(1, maxb), (-1, scores)]);
        let delta = self.mul(causal, diff);
        self.range(delta, 0, 3);
        let chosen: Vec<usize> = if self.proving {
            (0..tokens)
                .map(|i| {
                    (0..=i)
                        .find(|j| self.at(scores, (i << t) + j) == self.at(max, i))
                        .unwrap()
                })
                .collect()
        } else {
            vec![]
        };
        let pick = self.make(2 * t, Source::Raw, |_, i| {
            (chosen.get(i >> t) == Some(&(i & ((1 << t) - 1)))) as i128
        });
        self.boolean(pick);
        self.only_active(pick, causal);
        self.gate(2 * t, Expr::col(pick), Expr::col(delta), Expr::zero());
        let count = self.row_sum(pick, t);
        self.equal(count, rows);
        let exp = self.postcard(delta, pc);
        let exp = self.mul(exp, causal);
        let sum = self.row_sum(exp, t);
        let safe = self.lin(1, &[(1, sum), (-1, rows)]);
        let den = self.broadcast_rows(safe, t);
        let num = self.lin(0, &[(1000, exp)]);
        let probs = self.variable_divide(num, den, 3);
        self.only_active(probs, causal);
        let vt = self.view(v, t + d, [axis(t, d), axis(0, t)].concat());
        let given_mix = given.map(|a| {
            let mut z = vec![0; (1 << t) * stride];
            for row in 0..tokens {
                for j in 0..c.head_size() {
                    let i = row * c.head_size() + j;
                    z[row * stride + j] =
                        i128::from(a.att_out[i]) * 1000 + i128::from(a.att_out_rems[i]) - 500;
                }
            }
            z
        });
        let mix = self.rowdot(probs, vt, 1 << t, Stage::AttentionHead, given_mix);
        self.divide(mix, 1000)
    }
}

struct Instance<'a> {
    c: ModelConfig,
    tokens: &'a [usize],
    all: bool,
    step: usize,
}
#[derive(Default)]
struct Worksheets<'a> {
    attention_norm: Option<&'a [RmsNormResponse]>,
    layer: Option<&'a LayerExecutionTrace>,
    classifier: Option<&'a [i64]>,
}
impl Relation {
    fn program(
        ins: &Instance,
        model: &ModelLayout,
        w: Option<&QuantizedWeights>,
        input: Option<&[i128]>,
        logits: &[i64],
        sheets: Worksheets,
    ) -> Result<Self> {
        let Worksheets {
            attention_norm,
            layer: crowd,
            classifier,
        } = sheets;
        let mut s = Self::new(w.is_some());
        s.step = ins.step;
        let c = ins.c;
        let tokens = ins.tokens;
        let t = log(tokens.len());
        let (d, kv, h) = axes(c);
        let width = log(d.size());
        let n = t + width;
        let tables = w.map(|w| model.tensors(w));
        let mut used = BTreeMap::new();
        let mut weight = |s: &mut Self, id: usize| {
            *used.entry(id).or_insert_with(|| {
                let m = model.shapes[id];
                s.put(
                    log(m.size()),
                    Source::Weight(id),
                    tables.as_ref().map(|a| m.pack(a[id])).unwrap_or_default(),
                )
            })
        };
        let x = s.put(n, Source::Input, input.unwrap_or_default().to_vec());
        let mask = s.mask(Matrix(Axis::flat(tokens.len()), d));
        let final_id = layer_weight(c.n_layers, 0);
        if ins.step == 0 {
            let emb = weight(&mut s, EMB);
            let out = s.make(n, Source::Output, |s, i| {
                tokens
                    .get(i >> width)
                    .map_or(0, |&tok| s.at(emb, (tok << width) + (i % (1 << width))))
            });
            s.only_active(out, mask);
            s.signed(out);
            for (i, &tok) in tokens.iter().enumerate() {
                let a = s.view(
                    emb,
                    width,
                    [axis(0, width), fixed(tok, log(c.vocab_size))].concat(),
                );
                let b = s.view(out, width, [axis(0, width), fixed(i, t)].concat());
                s.equal(a, b);
            }
            s.out = out;
        } else if ins.step <= c.n_layers {
            let l = ins.step - 1;
            let ws: Vec<_> = (0..9)
                .map(|id| weight(&mut s, layer_weight(l, id)))
                .collect();
            let pc = ExpPostcard::new();
            s.only_active(x, mask);
            for rows in [attention_norm, crowd.map(|l| l.ffn_norm.as_slice())]
                .into_iter()
                .flatten()
            {
                if rows.len() != tokens.len()
                    || rows.iter().any(|r| {
                        r.sum_sq_plus_eps == 0
                            || r.sum_sq_plus_eps >= 10u128.pow(22)
                            || r.y_row.len() != c.dim
                            || r.rem_row.len() != c.dim
                            || !(0..1_000_000).contains(&r.inv_rms_g)
                            || r.slack_lo >= 10u128.pow(18)
                            || r.slack_hi >= 10u128.pow(24)
                            || r.y_row
                                .iter()
                                .any(|&x| !(-500_000_000..500_000_000).contains(&x))
                    })
                {
                    return Err("malformed RMS worksheet".into());
                }
            }
            if let Some(l) = crowd {
                let boundary = Matrix(Axis::flat(tokens.len()), d);
                if l.x_in.len() != tokens.len() * c.dim || boundary.pack(&l.x_in) != s.cols[x].ints
                {
                    return Err("worksheet input differs from the certified boundary".into());
                }
                if l.attn_heads.len() != c.n_heads
                    || l.attn_heads.iter().any(|a| {
                        a.rows.len() != tokens.len()
                            || a.att_out.len() != tokens.len() * c.head_size()
                            || a.att_out_rems.len() != a.att_out.len()
                            || a.att_out_rems.iter().any(|r| !(0..1000).contains(r))
                            || a.rows.iter().enumerate().any(|(i, r)| {
                                r.scores.len() != i + 1
                                    || r.score_rems.len() != i + 1
                                    || r.scores.iter().zip(&r.score_rems).any(|(&z, &rem)| {
                                        !(0..1_000_000).contains(&rem)
                                            || (i128::from(z) * 1_000_000 + i128::from(rem)
                                                - 500_000)
                                                % c.attn_scale_kappa() as i128
                                                != 0
                                    })
                            })
                    })
                {
                    return Err("malformed causal worksheet".into());
                }
            }
            let supplied = |axis: Axis, data: Option<&Vec<i64>>| -> Result<Option<Vec<i128>>> {
                data.map(|z| {
                    if z.len() != tokens.len() * axis.logical() {
                        return Err("wrong worksheet projection shape".into());
                    }
                    if z.iter().any(|&v| v.unsigned_abs() > 500_000_000_500) {
                        return Err("projection exceeds supported activation range".into());
                    }
                    Ok(Matrix(Axis::flat(tokens.len()), axis).pack(z))
                })
                .transpose()
            };
            let a = s.rms(c, x, ws[ATT], width, attention_norm);
            let q = s.proj(
                a,
                ws[Q],
                d.size(),
                Stage::QProj,
                supplied(d, crowd.map(|l| &l.q_z))?,
            );
            let k = s.proj(
                a,
                ws[K],
                d.size(),
                Stage::KProj,
                supplied(kv, crowd.map(|l| &l.k_z))?,
            );
            let v = s.proj(
                a,
                ws[V],
                d.size(),
                Stage::VProj,
                supplied(kv, crowd.map(|l| &l.v_z))?,
            );
            s.only_active(q, mask);
            let km = s.mask(Matrix(Axis::flat(tokens.len()), kv));
            s.only_active(k, km);
            s.only_active(v, km);
            let e = log(c.head_size());
            let fq = e - 1 + t;
            let mut freq = |id| {
                let col = weight(&mut s, id);
                s.view(
                    col,
                    fq,
                    [axis(0, fq), fixed(0, log(c.seq_len) - t)].concat(),
                )
            };
            let cr = freq(final_id + 1);
            let ci = freq(final_id + 2);
            let mut keys = vec![];
            let mut values = vec![];
            for a in 0..c.n_kv_heads {
                let kh = s.head(k, a, e, log(c.n_kv_heads));
                keys.push(s.rope(kh, cr, ci));
                values.push(s.head(v, a, e, log(c.n_kv_heads)));
            }
            let mut mix = vec![];
            for a in 0..c.n_heads {
                let qh = s.head(q, a, e, log(c.n_heads));
                let qr = s.rope(qh, cr, ci);
                let g = a / c.kv_mul();
                mix.push(s.attention(
                    c,
                    tokens.len(),
                    qr,
                    keys[g],
                    values[g],
                    &pc,
                    crowd.map(|l| &l.attn_heads[a]),
                ));
            }
            let concat = s.zip_parts(&mix, e);
            let o = s.proj(
                concat,
                ws[O],
                d.size(),
                Stage::OProj,
                supplied(d, crowd.map(|l| &l.o_z))?,
            );
            let mid = s.lin(0, &[(1, x), (1, o)]);
            s.signed(mid);
            s.only_active(mid, mask);
            let b = s.rms(c, mid, ws[FFN], width, crowd.map(|l| l.ffn_norm.as_slice()));
            let w1 = s.proj(
                b,
                ws[W1],
                d.size(),
                Stage::W1Proj,
                supplied(h, crowd.map(|l| &l.w1_z))?,
            );
            let w3 = s.proj(
                b,
                ws[W3],
                d.size(),
                Stage::W3Proj,
                supplied(h, crowd.map(|l| &l.w3_z))?,
            );
            let hm = s.mask(Matrix(Axis::flat(tokens.len()), h));
            s.only_active(w1, hm);
            s.only_active(w3, hm);
            let gated = s.swiglu(w1, w3, &pc);
            let down = s.proj(
                gated,
                ws[W2],
                h.size(),
                Stage::W2Proj,
                supplied(d, crowd.map(|l| &l.w2_z))?,
            );
            let out = s.lin(0, &[(1, mid), (1, down)]);
            s.signed(out);
            s.only_active(out, mask);
            if let Some(l) = crowd {
                let boundary = Matrix(Axis::flat(tokens.len()), d);
                if l.x_out.len() != tokens.len() * c.dim
                    || boundary.pack(&l.x_out) != s.cols[out].ints
                {
                    return Err("worksheet output differs from its residual sum".into());
                }
            }
            s.cols[out].src = Source::Output;
            s.out = out;
        } else {
            let xf = if ins.all {
                x
            } else {
                s.view(
                    x,
                    width,
                    [axis(0, width), fixed(tokens.len() - 1, t)].concat(),
                )
            };
            let gain = weight(&mut s, final_id);
            let y = s.rms(c, xf, gain, width, None);
            let cls = weight(&mut s, if c.shared_weights { EMB } else { final_id + 3 });
            let shape = Matrix(
                Axis::flat(if ins.all { tokens.len() } else { 1 }),
                Axis::flat(c.vocab_size),
            );
            let given = classifier
                .map(|z| {
                    if z.len() == shape.0.logical() * shape.1.logical() {
                        Ok(shape.pack(z))
                    } else {
                        Err("wrong classifier dimensions")
                    }
                })
                .transpose()?;
            let out = s.rowdot(y, cls, d.size(), Stage::LogitsProj, given);
            s.cols[out].src = Source::Logits;
            s.out = out;
            if !s.proving {
                let shape = Matrix(
                    Axis::flat(if ins.all { tokens.len() } else { 1 }),
                    Axis::flat(c.vocab_size),
                );
                if logits.len() != shape.0.logical() * shape.1.logical() {
                    return Err("wrong public logit count".into());
                }
                s.cols[out].ints = shape.pack(logits);
            }
        }
        // Count every scheduled read, including dummy cells, as an ordinary typed
        // table read. No free or dropped padded denominators.
        let mut m = vec![];
        if s.proving {
            m.resize(2048, 0);
            for q in &s.queries {
                for &i in &s.cols[q.index].ints {
                    let bound = if q.tag == 0 { 1000 } else { 100 };
                    if !(0..bound).contains(&i) {
                        return Err("witness lookup index out of bounds".into());
                    }
                    m[table_offset(q.tag) + i as usize] += 1;
                }
            }
        }
        s.multiplicity = s.put(11, Source::Raw, m);
        Ok(s)
    }
    fn ids(&self, inv: bool) -> Vec<Id> {
        self.cols
            .iter()
            .enumerate()
            .filter_map(|(i, c)| match (&c.src, inv) {
                (Source::Raw, false) | (Source::Inverse, true) => Some(i),
                _ => None,
            })
            .collect()
    }
    fn packed(&self, ids: &[Id]) -> Result<(Vec<ArenaSlice>, Option<Committed>)> {
        let (_, slices) = layout(&ids.iter().map(|&i| 1 << self.bits(i)).collect::<Vec<_>>())?;
        let com = if self.proving {
            let mut arena = PowerOfTwoArena::new();
            for &i in ids {
                arena.push(self.vals(i));
            }
            let (v, s) = arena.finalize();
            assert_eq!(s, slices);
            Some(Committed::new(v))
        } else {
            None
        };
        Ok((slices, com))
    }
    fn lookup_phase(&mut self, tr: &mut Transcript) -> Result<()> {
        let alpha: F = tr.squeeze_field(b"tuple");
        let pc = ExpPostcard::new();
        let key = |tag: usize, i: usize, v: i64| {
            F::from(i as u64) + alpha * field(v as i128) + alpha.square() * F::from(tag as u64)
        };
        let mut keys: Vec<_> = (0..1000).map(|i| key(0, i, 0)).collect();
        keys.extend(pc.t_hi.iter().enumerate().map(|(i, &v)| key(1, i, v)));
        keys.extend(pc.t_lo.iter().enumerate().map(|(i, &v)| key(2, i, v)));
        let beta = loop {
            let b: F = tr.squeeze_field(b"lookup-pole");
            if keys.iter().all(|k| b + *k != F::ZERO) {
                break b;
            }
        };
        let mut table: Vec<_> = keys.iter().map(|k| beta + *k).collect();
        ark_ff::batch_inversion(&mut table);
        table.resize(2048, F::ZERO);
        self.table = self.put(11, Source::Table, vec![]);
        self.cols[self.table].fields = table.clone();
        for q in self.queries.clone() {
            let n = self.bits(q.index);
            let inv = self.put(n, Source::Inverse, vec![]);
            if self.proving {
                let vals = (0..1 << n)
                    .map(|i| {
                        beta + field(self.at(q.index, i))
                            + alpha * field(q.value.map_or(0, |x| self.at(x, i)))
                            + alpha.square() * F::from(q.tag as u64)
                    })
                    .collect::<Vec<_>>();
                if vals.contains(&F::ZERO) {
                    return Err("active lookup pole".into());
                }
                self.cols[inv].fields = vals;
                ark_ff::batch_inversion(&mut self.cols[inv].fields);
            }
            let mut den =
                Expr::col(q.index).add_const(beta + alpha.square() * F::from(q.tag as u64));
            if let Some(v) = q.value {
                den = den.add_term(alpha, v)
            }
            self.gate(n, Expr::col(inv), den, Expr::constant(-F::ONE));
            self.inverses.push(inv);
        }
        Ok(())
    }
}
fn table_offset(tag: usize) -> usize {
    match tag {
        0 => 0,
        1 => 1000,
        2 => 1100,
        _ => unreachable!(),
    }
}
#[derive(Clone, Default, CanonicalSerialize, CanonicalDeserialize)]
struct CausalReduction {
    output: F,
    pieces: Vec<(F, BatchedCubicProof<F>)>,
}
#[derive(Clone, Default, CanonicalSerialize, CanonicalDeserialize)]
struct Reductions {
    products: Vec<(F, MatmulSumcheckProof<F>)>,
    groups: Vec<BatchedCubicProof<F>>,
    causal: Vec<CausalReduction>,
    inverse_sums: Vec<F>,
    table_product: Option<MatmulSumcheckProof<F>>,
}
#[derive(Clone, Default, CanonicalSerialize, CanonicalDeserialize)]
struct StepProof {
    raw: Root,
    inverse: Root,
    boundary: Root,
    reductions: Reductions,
    raw_open: Opening,
    inverse_open: Opening,
    input_open: Option<Opening>,
    output_open: Option<Opening>,
}
#[derive(Clone, Default, CanonicalSerialize, CanonicalDeserialize)]
pub struct Checkpoint {
    tokens: Vec<u64>,
    all: bool,
    steps: Vec<StepProof>,
    logits: Vec<i64>,
    settlement: Opening,
}
impl Checkpoint {
    pub fn to_bytes(&self) -> Vec<u8> {
        encode(self)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        decode(bytes)
    }
    pub fn steps(&self) -> usize {
        self.steps.len()
    }
    pub fn logits(&self) -> &[i64] {
        &self.logits
    }
    pub fn all_positions(&self) -> bool {
        self.all
    }
    pub fn tokens(&self) -> &[u64] {
        &self.tokens
    }
    pub fn boundary(&self) -> Root {
        self.steps.last().map_or([0; 32], |s| s.boundary)
    }
}
fn point(tr: &mut Transcript, n: usize) -> Vec<F> {
    (0..n).map(|_| tr.squeeze_field(b"coordinate")).collect()
}
fn full_slice(bits: usize) -> ArenaSlice {
    ArenaSlice {
        offset: 0,
        log2_len: bits as u32,
        total_log2: bits as u32,
    }
}
#[derive(Default)]
struct Claims {
    raw: Vec<Claim>,
    inverse: Vec<Claim>,
    weight: Vec<Claim>,
    input: Vec<Claim>,
    output: Vec<Claim>,
}
struct Binding<'a> {
    model: &'a ModelLayout,
    loc: Vec<Option<ArenaSlice>>,
}
fn axis_mask(a: Axis, p: &[F]) -> F {
    let k = log(a.width);
    eval_lt_bound_mle(&p[..k], a.width) * eval_lt_bound_mle(&p[k..], a.groups)
}
impl Relation {
    fn bind(&self, b: &Binding, claims: &mut Claims, id: Id, p: &[F], v: F) -> Result<()> {
        let bits = self.bits(id);
        debug_assert_eq!(p.len(), bits);
        let (list, slice) = match &self.cols[id].src {
            Source::Raw => (&mut claims.raw, b.loc[id].clone().unwrap()),
            Source::Inverse => (&mut claims.inverse, b.loc[id].clone().unwrap()),
            Source::Weight(i) => (&mut claims.weight, b.model.slices[*i].clone()),
            Source::Input => (&mut claims.input, full_slice(bits)),
            Source::Output => (&mut claims.output, full_slice(bits)),
            Source::View(base, map) => {
                let half = F::from(2u64).inverse().unwrap();
                let mut factor = F::ONE;
                let r: Vec<_> = map
                    .iter()
                    .map(|sel| match sel {
                        Bit::At(j) => p[*j],
                        Bit::Fixed(x) => F::from(*x as u64),
                        Bit::Sum => {
                            factor *= half;
                            half
                        }
                    })
                    .collect();
                return self.bind(b, claims, *base, &r, v * factor);
            }
            src => {
                let expected = match src {
                    Source::Mask(m) => {
                        let k = log(m.1.size());
                        axis_mask(m.1, &p[..k]) * axis_mask(m.0, &p[k..])
                    }
                    Source::Causal(t) => {
                        let k = log(*t);
                        eval_causal_mask_mle(&p[..k], &p[k..], *t)
                    }
                    Source::Table | Source::Logits => eval_mle(&self.vals(id), p),
                    _ => unreachable!(),
                };
                if v != expected {
                    return Err("public tensor evaluation mismatch".into());
                }
                return Ok(());
            }
        };
        list.push(Claim {
            slice,
            point: p.to_vec(),
            value: v,
        });
        Ok(())
    }
    fn reduce(&self, tr: &mut Transcript, b: &Binding, pf: &mut Reductions) -> Result<Claims> {
        let mut claims = Claims::default();
        if !self.proving
            && (pf.products.len() != self.products.len()
                || pf.groups.len() != self.gates.len()
                || pf.inverse_sums.len() != self.inverses.len())
        {
            return Err("incomplete reduction schedule".into());
        }
        for (i, &Product { x, w, z, m, k, n }) in self.products.iter().enumerate() {
            let rm = point(tr, log(m));
            let rn = point(tr, log(n));
            let rz = [rn.as_slice(), &rm].concat();
            let zv = if self.proving {
                eval_mle(&self.vals(z), &rz)
            } else {
                pf.products[i].0
            };
            tr.absorb_field(b"rowdot-output", &zv);
            let saved = tr.clone();
            if self.proving {
                let p = prove_rowdot_matmul_sumcheck(
                    &self.vals(x),
                    &self.vals(w),
                    m,
                    k,
                    n,
                    &rm,
                    &rn,
                    tr,
                )
                .0;
                pf.products.push((zv, p));
                *tr = saved;
            }
            let r = verify_rowdot_matmul_sumcheck(zv, log(k), &rm, &rn, &pf.products[i].1, tr)?;
            self.bind(b, &mut claims, z, &rz, zv)?;
            self.bind(b, &mut claims, x, &r.a_point, r.a_eval)?;
            self.bind(b, &mut claims, w, &r.b_point, r.b_eval)?;
        }
        if self.proving {
            pf.causal
                .resize(self.causal_products.len(), Default::default());
        }
        if pf.causal.len() != self.causal_products.len() {
            return Err("wrong causal product count".into());
        }
        for (&op, proof) in self.causal_products.iter().zip(&mut pf.causal) {
            self.reduce_causal(op, tr, b, &mut claims, proof)?;
        }
        for (g, (&bits, gates)) in self.gates.iter().enumerate() {
            // Local column numbering makes each authenticated terminal unique within the batch.
            let mut ids: Vec<_> = gates
                .iter()
                .flat_map(|g| [&g.a, &g.b, &g.c])
                .flat_map(|e| e.terms.iter().map(|&(_, id)| id))
                .collect();
            ids.sort_unstable();
            ids.dedup();
            let remap = |e: &Expr| Expr {
                constant: e.constant,
                terms: e
                    .terms
                    .iter()
                    .map(|&(k, id)| (k, ids.binary_search(&id).unwrap()))
                    .collect(),
            };
            let gates = gates
                .iter()
                .map(|g| QuadraticGate {
                    a: remap(&g.a),
                    b: remap(&g.b),
                    c: remap(&g.c),
                })
                .collect::<Vec<_>>();
            let u = point(tr, bits);
            let lambda = tr.squeeze_field(b"gate-combination");
            let r = if self.proving {
                let cols = ids.iter().map(|&id| self.vals(id)).collect();
                let (proof, r) = prove_batched_cubic_zero_check(&u, lambda, cols, &gates, tr);
                pf.groups.push(proof);
                r
            } else {
                verify_batched_cubic_zero_check(&u, lambda, ids.len(), &gates, &pf.groups[g], tr)?
            };
            let proof = &pf.groups[g];
            for (&id, &v) in ids.iter().zip(&proof.col_evals) {
                self.bind(b, &mut claims, id, &r, v)?
            }
        }
        let half = F::from(2u64).inverse().unwrap();
        let mut sum = F::ZERO;
        for (j, &i) in self.inverses.iter().enumerate() {
            if self.proving {
                pf.inverse_sums.push(self.cols[i].fields.iter().sum())
            }
            let s = pf.inverse_sums[j];
            let bits = self.bits(i);
            sum += s;
            self.bind(
                b,
                &mut claims,
                i,
                &vec![half; bits],
                s * half.pow([bits as u64]),
            )?;
        }
        tr.absorb_field_slice(b"inverse-sums", &pf.inverse_sums);
        if self.proving {
            let mut tp = tr.clone();
            pf.table_product = Some(
                prove_rowdot_matmul_sumcheck(
                    &self.vals(self.multiplicity),
                    &self.vals(self.table),
                    1,
                    2048,
                    1,
                    &[],
                    &[],
                    &mut tp,
                )
                .0,
            );
        }
        let r = verify_rowdot_matmul_sumcheck(
            sum,
            11,
            &[],
            &[],
            pf.table_product.as_ref().ok_or("missing lookup sumcheck")?,
            tr,
        )?;
        self.bind(b, &mut claims, self.multiplicity, &r.a_point, r.a_eval)?;
        self.bind(b, &mut claims, self.table, &r.b_point, r.b_eval)?;
        Ok(claims)
    }
}

fn prefix(m: &ModelManifest, tokens: &[u64], all: bool) -> Result<Root> {
    let mut tr = Transcript::new(VERSION.as_bytes());
    tr.absorb_bytes(
        b"manifest",
        &serde_json::to_vec(m).map_err(|e| e.to_string())?,
    );
    tr.absorb_bytes(b"token-ids", &encode(&tokens.to_vec()));
    tr.absorb_u64(b"all-positions", all as u64);
    Ok(tr.squeeze_raw(b"prefix"))
}
fn validate(c: ModelConfig, tokens: &[u64]) -> Result<Vec<usize>> {
    if tokens.is_empty()
        || tokens.len() > c.seq_len
        || tokens.iter().any(|&i| i >= c.vocab_size as u64)
    {
        return Err("invalid token instance".into());
    }
    Ok(tokens.iter().map(|&i| i as usize).collect())
}
fn step_transcript(chain: Root, s: usize, input: Root, pf: &StepProof, y: &[i64]) -> Transcript {
    let mut tr = Transcript::new(b"femtosecond.incremental.step.v1");
    tr.absorb_bytes(b"prefix", &chain);
    tr.absorb_u64(b"step", s as u64);
    tr.absorb_bytes(b"input", &input);
    tr.absorb_bytes(b"output", &pf.boundary);
    tr.absorb_bytes(b"public-logits", &encode(&y.to_vec()));
    tr.absorb_bytes(b"raw", &pf.raw);
    tr
}
struct StepResult {
    chain: Root,
    weight: Vec<Claim>,
    boundary: Option<Committed>,
    activations: Vec<i128>,
}
impl Relation {
    fn certify(
        &mut self,
        model: &ModelLayout,
        index: usize,
        chain: Root,
        prior: Root,
        input: Option<&Committed>,
        logits: &[i64],
        last: bool,
        pf: &mut StepProof,
    ) -> Result<StepResult> {
        let bound_size = 1 << self.bits(if last { 0 } else { self.out });
        let mut output = None;
        let mut activations = vec![];
        if self.proving && !last {
            activations = self.cols[self.out].ints.clone();
            let c = Committed::new(self.vals(self.out));
            pf.boundary = c.root;
            output = Some(c)
        }
        if last && pf.boundary != [0; 32] {
            return Err("classifier has no successor boundary".into());
        }
        let raw_ids = self.ids(false);
        let (raw_l, raw) = self.packed(&raw_ids)?;
        if let Some(c) = &raw {
            pf.raw = c.root
        }
        let mut tr = step_transcript(chain, index, prior, pf, logits);
        self.lookup_phase(&mut tr)?;
        let inv_ids = self.ids(true);
        let (inv_l, inv) = self.packed(&inv_ids)?;
        if let Some(c) = &inv {
            pf.inverse = c.root
        }
        tr.absorb_bytes(b"inverse", &pf.inverse);
        let mut b = Binding {
            model,
            loc: vec![None; self.cols.len()],
        };
        for (&id, s) in raw_ids.iter().zip(&raw_l).chain(inv_ids.iter().zip(&inv_l)) {
            b.loc[id] = Some(s.clone())
        }
        let claims = self.reduce(&mut tr, &b, &mut pf.reductions)?;
        let chain = tr.squeeze_raw(b"reduced-step");
        if self.proving {
            pf.raw_open = open_committed(raw.as_ref().unwrap(), &claims.raw, chain);
            pf.inverse_open = open_committed(inv.as_ref().unwrap(), &claims.inverse, chain);
            pf.input_open = input.map(|c| open_committed(c, &claims.input, chain));
            pf.output_open = output
                .as_ref()
                .map(|c| open_committed(c, &claims.output, chain));
        } else {
            verify_opening(
                1 << raw_l[0].total_log2,
                pf.raw,
                &claims.raw,
                chain,
                &pf.raw_open,
            )?;
            verify_opening(
                1 << inv_l[0].total_log2,
                pf.inverse,
                &claims.inverse,
                chain,
                &pf.inverse_open,
            )?;
            match (&pf.input_open, index) {
                (None, 0) => {}
                (Some(p), i) if i > 0 => {
                    verify_opening(1 << self.bits(0), prior, &claims.input, chain, p)?
                }
                _ => return Err("invalid input opening schedule".into()),
            }
            match (&pf.output_open, last) {
                (None, true) => {}
                (Some(p), false) => {
                    verify_opening(bound_size, pf.boundary, &claims.output, chain, p)?
                }
                _ => return Err("invalid output opening schedule".into()),
            }
        }
        Ok(StepResult {
            chain,
            weight: claims.weight,
            boundary: output,
            activations,
        })
    }
}

pub struct StepAccumulator<'a> {
    model: &'a QuantizedWeights,
    state: &'a WeightState,
    layout: ModelLayout,
    tokens: Vec<usize>,
    all: bool,
    steps: Vec<StepProof>,
    logits: Vec<i64>,
    claims: Vec<Claim>,
    chain: Root,
    boundary: Option<Committed>,
    activations: Vec<i128>,
}
impl<'a> StepAccumulator<'a> {
    pub fn new(
        model: &'a QuantizedWeights,
        state: &'a WeightState,
        tokens: &[usize],
        all_positions: bool,
    ) -> Result<Self> {
        if Dimensions::from(model.cfg) != state.manifest.config {
            return Err("model config differs from saved commitment".into());
        }
        let c = state.manifest.config.config()?;
        let layout = ModelLayout::new(c)?;
        for ((shape, slice), v) in layout
            .shapes
            .iter()
            .zip(&layout.slices)
            .zip(layout.tensors(model))
        {
            if !shape.pack(v).into_iter().map(field).eq(state.weights.values
                [slice.offset..slice.offset + slice.len()]
                .iter()
                .copied())
            {
                return Err("checkpoint weights differ from saved prover state".into());
            }
        }
        let ids = tokens.iter().map(|&i| i as u64).collect::<Vec<_>>();
        validate(c, &ids)?;
        let chain = prefix(&state.manifest, &ids, all_positions)?;
        Ok(Self {
            model,
            state,
            layout,
            tokens: tokens.to_vec(),
            all: all_positions,
            steps: vec![],
            logits: vec![],
            claims: vec![],
            chain,
            boundary: None,
            activations: vec![],
        })
    }
    pub fn steps(&self) -> usize {
        self.steps.len()
    }
    /// Append exactly one step. Old witness columns and both Merkle trees are
    /// dropped when this call returns.
    pub fn advance(&mut self) -> Result<()> {
        self.append(None, None)
    }
    /// Reduce materialized matrix and attention results directly from the current layer's worksheets.
    pub fn advance_layer(&mut self, layer: &LayerExecutionTrace) -> Result<()> {
        if !(1..=self.model.cfg.n_layers).contains(&self.steps.len()) {
            return Err("expected a transformer layer".into());
        }
        self.append(Some(layer), None)
    }
    pub fn advance_classifier(&mut self, raw_logits: &[i64]) -> Result<()> {
        if self.steps.len() != self.model.cfg.n_layers + 1 {
            return Err("not at classifier step".into());
        }
        self.append(None, Some(raw_logits))
    }
    fn append(
        &mut self,
        crowd: Option<&LayerExecutionTrace>,
        classifier: Option<&[i64]>,
    ) -> Result<()> {
        let c = self.model.cfg;
        let step = self.steps.len();
        let last = step == c.n_layers + 1;
        if step > c.n_layers + 1 {
            return Err("classifier already proved".into());
        }
        let ins = Instance {
            c,
            tokens: &self.tokens,
            all: self.all,
            step,
        };
        let mut r = Relation::program(
            &ins,
            &self.layout,
            Some(self.model),
            Some(&self.activations),
            &[],
            Worksheets {
                attention_norm: crowd.map(|l| l.attn_norm.as_slice()),
                layer: crowd,
                classifier,
            },
        )?;
        let mut y = vec![];
        if last {
            let rows = if self.all { self.tokens.len() } else { 1 };
            let stride = c.vocab_size.next_power_of_two();
            for row in r.cols[r.out].ints.chunks_exact(stride).take(rows) {
                for &x in &row[..c.vocab_size] {
                    y.push(i64::try_from(x).map_err(|_| "logit exceeds i64")?)
                }
            }
        }
        let mut pf = StepProof::default();
        let prior = self.boundary.as_ref().map_or([0; 32], |c| c.root);
        let next = r.certify(
            &self.layout,
            step,
            self.chain,
            prior,
            self.boundary.as_ref(),
            &y,
            last,
            &mut pf,
        )?;
        drop(r);
        let mut verifier =
            Relation::program(&ins, &self.layout, None, None, &y, Worksheets::default())?;
        verifier.certify(
            &self.layout,
            step,
            self.chain,
            prior,
            None,
            &y,
            last,
            &mut pf,
        )?;
        self.chain = next.chain;
        self.claims.extend(next.weight);
        self.boundary = next.boundary;
        self.activations = next.activations;
        self.steps.push(pf);
        self.logits = y;
        Ok(())
    }
    /// A snapshot leaves the live accumulator available for the next layer.
    pub fn checkpoint(&self) -> Result<Checkpoint> {
        if self.steps.is_empty() {
            return Err("no certified step".into());
        }
        let settlement = open_committed(&self.state.weights, &self.claims, self.chain);
        verify_opening(
            self.layout.size,
            self.state.weights.root,
            &self.claims,
            self.chain,
            &settlement,
        )?;
        Ok(Checkpoint {
            tokens: self.tokens.iter().map(|&i| i as u64).collect(),
            all: self.all,
            steps: self.steps.clone(),
            logits: self.logits.clone(),
            settlement,
        })
    }
    pub fn boundary_state(&self) -> Result<Vec<u8>> {
        if self.boundary.is_none() {
            return Err("no live activation boundary".into());
        }
        Ok(encode(
            &self
                .activations
                .iter()
                .map(|&v| i64::try_from(v).unwrap())
                .collect::<Vec<_>>(),
        ))
    }
    /// Restart using the public checkpoint and just the last activation array.
    pub fn resume(
        model: &'a QuantizedWeights,
        state: &'a WeightState,
        pf: Checkpoint,
        values: &[u8],
    ) -> Result<Self> {
        let (chain, claims) = verify_prefix(&state.manifest, &pf)?;
        if pf.steps.len() > model.cfg.n_layers + 1 {
            return Err("cannot resume a completed classifier".into());
        }
        let tokens = validate(model.cfg, &pf.tokens)?;
        let mut run = Self::new(model, state, &tokens, pf.all)?;
        let xs: Vec<i64> = decode(values)?;
        if xs.len() != tokens.len().next_power_of_two() * axes(model.cfg).0.size() {
            return Err("wrong boundary dimensions".into());
        }
        run.activations = xs.into_iter().map(i128::from).collect();
        let c = Committed::new(run.activations.iter().copied().map(field).collect());
        if c.root != pf.boundary() {
            return Err("resume activation commitment mismatch".into());
        }
        run.chain = chain;
        run.claims = claims;
        run.boundary = Some(c);
        run.steps = pf.steps;
        Ok(run)
    }
}
fn verify_prefix(m: &ModelManifest, pf: &Checkpoint) -> Result<(Root, Vec<Claim>)> {
    let root = m.root()?;
    let c = m.config.config()?;
    let model = ModelLayout::new(c)?;
    let tokens = validate(c, &pf.tokens)?;
    if pf.steps.is_empty() || pf.steps.len() > c.n_layers + 2 {
        return Err("invalid prefix length".into());
    }
    let complete = pf.steps.len() == c.n_layers + 2;
    if !complete && !pf.logits.is_empty() {
        return Err("partial prefix cannot declare logits".into());
    }
    let mut chain = prefix(m, &pf.tokens, pf.all)?;
    let mut prior = [0; 32];
    let mut claims = vec![];
    for (step, cert) in pf.steps.iter().enumerate() {
        let last = step == c.n_layers + 1;
        let y = if last { pf.logits.as_slice() } else { &[] };
        let ins = Instance {
            c,
            tokens: &tokens,
            all: pf.all,
            step,
        };
        let mut r = Relation::program(&ins, &model, None, None, y, Worksheets::default())?;
        let next = r.certify(&model, step, chain, prior, None, y, last, &mut cert.clone())?;
        claims.extend(next.weight);
        chain = next.chain;
        prior = cert.boundary;
    }
    verify_opening(model.size, root, &claims, chain, &pf.settlement)?;
    Ok((chain, claims))
}
pub fn verify(manifest: &ModelManifest, pf: &Checkpoint) -> Result<()> {
    // Upstream debug builds assert on malformed Spongefish interaction patterns.
    std::panic::catch_unwind(|| verify_prefix(manifest, pf))
        .map_err(|_| "malformed WHIR transcript".to_string())??;
    Ok(())
}

impl Relation {
    // Partition j <= t by the highest differing bit, plus the diagonal.
    // Each piece has shared high prefix p and independent free low row/key
    // bits. Partial evaluation of Q and K removes the latter before sumcheck.
    fn reduce_causal(
        &self,
        op: CausalProduct,
        tr: &mut Transcript,
        b: &Binding,
        claims: &mut Claims,
        pf: &mut CausalReduction,
    ) -> Result<()> {
        let CausalProduct {
            q,
            k,
            dot,
            time_bits: t,
            width_bits: d,
        } = op;
        let (rt, rj, norm) = loop {
            let rt = point(tr, t);
            let rj = point(tr, t);
            let norm: Vec<_> = rt
                .iter()
                .zip(&rj)
                .map(|(&a, &b)| a * b + (F::ONE - a) * (F::ONE - b))
                .collect();
            if !norm.contains(&F::ZERO) {
                break (rt, rj, norm);
            }
        };
        let rz = [rj.as_slice(), &rt].concat();
        if self.proving {
            pf.output = eval_mle(&self.vals(dot), &rz)
        }
        self.bind(b, claims, dot, &rz, pf.output)?;
        tr.absorb_field(b"causal-output", &pf.output);
        let half = F::from(2u64).inverse().unwrap();
        let width = 1usize << d;
        let mut total = F::ZERO;
        if !self.proving && pf.pieces.len() != t + 1 {
            return Err("wrong causal partition".into());
        }
        for piece in 0..=t {
            let diagonal = piece == t;
            let low = if diagonal { 0 } else { piece };
            let high_start = if diagonal { 0 } else { piece + 1 };
            let high = t - high_start;
            let mut probe = vec![half; d];
            let mut scale = F::from(width as u64);
            if !diagonal {
                scale *= rt[low] * (F::ONE - rj[low]);
            }
            for j in high_start..t {
                probe.push(rt[j] * rj[j] / norm[j]);
                scale *= norm[j];
            }
            let mut a_low = rt[..low].to_vec();
            let mut b_low = rj[..low].to_vec();
            if !diagonal {
                a_low.push(F::ONE);
                b_low.push(F::ZERO)
            }
            let fold = |id, coords: &[F], row_bit: usize| {
                let eq = build_eq_table(&coords[..low]);
                let mut out = vec![F::ZERO; width << high];
                for p in 0..1 << high {
                    for (j, &coeff) in eq.iter().enumerate() {
                        let row = (p << high_start) + (row_bit << low) + j;
                        for e in 0..width {
                            out[p * width + e] += coeff * field(self.at(id, row * width + e));
                        }
                    }
                }
                out
            };
            let cols = self
                .proving
                .then(|| vec![fold(q, &a_low, usize::from(!diagonal)), fold(k, &b_low, 0)]);
            let v = if let Some(cols) = &cols {
                let eq = build_eq_table(&probe);
                eq.iter()
                    .zip(&cols[0])
                    .zip(&cols[1])
                    .map(|((&g, &a), &b)| g * a * b)
                    .sum()
            } else {
                pf.pieces[piece].0
            };
            tr.absorb_field(b"causal-piece", &v);
            let gate = QuadraticGate {
                a: Expr::col(0),
                b: Expr::col(1),
                c: Expr::constant(-v),
            };
            let z = std::slice::from_ref(&gate);
            if let Some(cols) = cols {
                let mut tp = tr.clone();
                pf.pieces.push((
                    v,
                    prove_batched_cubic_zero_check(&probe, F::ONE, cols, z, &mut tp).0,
                ))
            }
            let proof = &pf.pieces[piece].1;
            let r = verify_batched_cubic_zero_check(&probe, F::ONE, 2, z, proof, tr)?;
            let at_q = [&r[..d], a_low.as_slice(), &r[d..]].concat();
            let at_k = [&r[..d], b_low.as_slice(), &r[d..]].concat();
            self.bind(b, claims, q, &at_q, proof.col_evals[0])?;
            self.bind(b, claims, k, &at_k, proof.col_evals[1])?;
            total += scale * v;
        }
        if total != pf.output {
            return Err("causal score product failed".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Fp32Weights, Tokenizer};
    use crate::worksheet::{execute_forward_pass_by_worksheets_with_mode, OutputMode};

    fn fixture(head_width: usize) -> QuantizedWeights {
        let dim = 3 * head_width;
        let kv = head_width;
        let layers = 2;
        let hidden = 7;
        let vocab = 5;
        let seq = 5;
        let c = ModelConfig {
            dim,
            hidden_dim: hidden,
            n_layers: layers,
            n_heads: 3,
            n_kv_heads: 1,
            vocab_size: vocab,
            seq_len: seq,
            shared_weights: false,
        };
        let data = |n, seed| {
            (0..n)
                .map(|i| ((i * 17 + seed) % 217) as i64 - 108)
                .collect::<Vec<_>>()
        };
        QuantizedWeights {
            cfg: c,
            tok_emb: data(vocab * dim, 1),
            rms_att: vec![1001; layers * dim],
            wq: data(layers * dim * dim, 2),
            wk: data(layers * kv * dim, 3),
            wv: data(layers * kv * dim, 4),
            wo: data(layers * dim * dim, 5),
            rms_ffn: vec![987; layers * dim],
            w1: data(layers * hidden * dim, 6),
            w2: data(layers * dim * hidden, 7),
            w3: data(layers * hidden * dim, 8),
            rms_final: vec![1007; dim],
            freq_real: data(seq * kv / 2, 9),
            freq_imag: data(seq * kv / 2, 10),
            wcls: Some(data(vocab * dim, 11)),
        }
    }
    #[test]
    fn worksheet_prefix_resume_and_untied_48_channel_heads() -> Result<()> {
        let w = fixture(48);
        let state = commit_model_weights(&w)?;
        let tokens = [1, 4, 1];
        let trace = execute_forward_pass_by_worksheets_with_mode(
            &w,
            &tokens,
            OutputMode::AllPositions,
            &[1; 32],
        )?;
        let mut run = StepAccumulator::new(&w, &state, &tokens, true)?;
        run.advance()?;
        run.advance_layer(&trace.layers[0])?;
        let partial = run.checkpoint()?;
        verify(&state.manifest, &partial)?;
        let snapshot = run.boundary_state()?;
        drop(run);
        let mut wrong: Vec<i64> = decode(&snapshot)?;
        wrong[0] += 1;
        assert!(StepAccumulator::resume(&w, &state, partial.clone(), &encode(&wrong)).is_err());
        let mut run = StepAccumulator::resume(&w, &state, partial, &snapshot)?;
        run.advance_layer(&trace.layers[1])?;
        run.advance_classifier(&trace.final_logits_z)?;
        let pf = run.checkpoint()?;
        verify(&state.manifest, &pf)?;
        assert_eq!(pf.logits(), trace.final_logits_z);
        let mut bad = pf.clone();
        bad.logits[0] += 1;
        assert!(verify(&state.manifest, &bad).is_err());
        let mut bad = pf.clone();
        bad.steps[1].boundary[0] ^= 0x80;
        assert!(verify(&state.manifest, &bad).is_err());
        let mut bad = pf.clone();
        bad.steps.swap(1, 2);
        assert!(verify(&state.manifest, &bad).is_err());
        let mut bad = pf.clone();
        bad.steps[1].inverse_open.hints.pop();
        assert!(verify(&state.manifest, &bad).is_err());
        let mut bad = pf.clone();
        bad.tokens[0] = 0;
        assert!(verify(&state.manifest, &bad).is_err());
        let mut bad = pf.clone();
        bad.all = false;
        assert!(verify(&state.manifest, &bad).is_err());
        let mut w = w.clone();
        w.wcls.as_mut().unwrap()[0] += 1;
        let other = commit_model_weights(&w)?;
        assert!(verify(&other.manifest, &pf).is_err());
        Ok(())
    }
    // Build a fresh two-phase proof for each false worksheet, including genuine
    // WHIR openings of the modified arena and a new static-weight settlement.
    fn forged_rms(
        w: &QuantizedWeights,
        state: &WeightState,
        run: &StepAccumulator,
        bad_gain: bool,
    ) -> Result<Checkpoint> {
        let ins = Instance {
            c: w.cfg,
            tokens: &run.tokens,
            all: false,
            step: 1,
        };
        use crate::worksheet::{execute_rmsnorm_sheet, RmsNormRequest};
        let c = w.cfg;
        let mut rows: Vec<_> = run
            .tokens
            .iter()
            .enumerate()
            .map(|(t, &tok)| {
                execute_rmsnorm_sheet(
                    &RmsNormRequest {
                        id: WorksheetId {
                            layer: 0,
                            stage: Stage::AttnNorm,
                            tile_m: t as u16,
                            tile_k: 0,
                            tile_n: 0,
                        },
                        dim: c.dim,
                        eps_int: c.rms_eps_int(),
                        numerator: c.rms_numerator(),
                        x_row: w.tok_emb[tok * c.dim..(tok + 1) * c.dim].to_vec(),
                        gamma: w.rms_att[..c.dim].to_vec(),
                    },
                    "integer RMS bracket",
                )
            })
            .collect();
        if bad_gain {
            rows[0].inv_rms_g += 1
        } else {
            // Preserve the Euclidean equality and both low base-1000 groups.
            // All downstream worksheets are regenerated with the forged quotient.
            rows[0].y_row[0] -= 1;
            rows[0].rem_row[0] += 1_000_000;
        }
        let mut r = Relation::program(
            &ins,
            &run.layout,
            Some(w),
            Some(&run.activations),
            &[],
            Worksheets {
                attention_norm: Some(&rows),
                ..Default::default()
            },
        )?;
        let mut cert = StepProof::default();
        let prior = run.boundary.as_ref().unwrap();
        let next = r.certify(
            &run.layout,
            1,
            run.chain,
            prior.root,
            Some(prior),
            &[],
            false,
            &mut cert,
        )?;
        let mut claims = run.claims.clone();
        claims.extend(next.weight);
        let mut steps = run.steps.clone();
        steps.push(cert);
        Ok(Checkpoint {
            tokens: run.tokens.iter().map(|&i| i as u64).collect(),
            all: false,
            steps,
            logits: vec![],
            settlement: open_committed(&state.weights, &claims, next.chain),
        })
    }
    #[test]
    fn freshly_committed_bad_gain_and_remainder_are_rejected() -> Result<()> {
        let w = fixture(2);
        let state = commit_model_weights(&w)?;
        let mut run = StepAccumulator::new(&w, &state, &[1, 3, 4], false)?;
        run.advance()?;
        for gain in [true, false] {
            let bad = forged_rms(&w, &state, &run, gain)?;
            let err = verify(&state.manifest, &bad).unwrap_err();
            assert!(err.contains("batched cubic"), "{err}");
        }
        Ok(())
    }
    #[test]
    fn sumcheck_and_whir_coordinates_agree() {
        use whir::algebra::linear_form::Evaluate;
        let vals: Vec<_> = (0..32).map(|i| field(i * i - 17 * i)).collect();
        let slice = ArenaSlice {
            offset: 20,
            log2_len: 2,
            total_log2: 5,
        };
        let point = vec![field(2), field(7)];
        let expected = eval_mle(&vals[20..24], &point);
        let c = Claim {
            slice,
            point,
            value: expected,
        };
        let mut full = c.slice.lift_point(&c.point);
        full.reverse();
        assert_eq!(
            expected,
            MultilinearExtension::new(full).evaluate(&Identity::new(), &vals)
        );
        let mut coeffs = vec![F::ZERO; 32];
        c.accumulate(&mut coeffs, F::ONE);
        assert_eq!(
            coeffs.iter().zip(&vals).map(|(&a, &b)| a * b).sum::<F>(),
            expected
        );
    }

    #[test]
    #[ignore = "requires the external checkpoint, tokenizer and CLI proof files"]
    fn stories260k_public_artifacts_match_all_reference_logits() -> Result<()> {
        let var = |s| std::env::var(s).map_err(|e| e.to_string());
        let model =
            Fp32Weights::load_llama2c_bin(Path::new(&var("FEMTOSECOND_MODEL")?))?.quantize_milli();
        let dir = std::path::PathBuf::from(var("FEMTOSECOND_PROOFS")?);
        let read = |name: &str| fs::read(dir.join(name)).map_err(|e| e.to_string());
        let manifest: ModelManifest =
            serde_json::from_slice(&read("manifest.json")?).map_err(|e| e.to_string())?;
        let partial = Checkpoint::from_bytes(&read("partial-v1.bin")?)?;
        let full = Checkpoint::from_bytes(&read("full-v1.bin")?)?;
        verify(&manifest, &partial)?;
        verify(&manifest, &full)?;
        let tok = Tokenizer::load_llama2c(
            Path::new(&var("FEMTOSECOND_TOKENIZER")?),
            model.cfg.vocab_size,
        )?;
        let tokens = tok.encode(
            "Once upon a time, there was a little girl named Lily.",
            true,
        )?;
        let trace = execute_forward_pass_by_worksheets_with_mode(
            &model,
            &tokens,
            OutputMode::LastPosition,
            &[3; 32],
        )?;
        assert_eq!(full.logits(), trace.final_logits_z);
        assert_eq!(partial.steps(), 2);
        assert_eq!(full.steps(), 7);
        assert_eq!(encode(&partial.steps), encode(&full.steps[..2].to_vec()));
        let mut tampered = full.clone();
        tampered.logits[0] += 1;
        assert!(verify(&manifest, &tampered).is_err());
        let mut tampered = full.clone();
        tampered.steps[1].boundary[3] ^= 1;
        assert!(verify(&manifest, &tampered).is_err());
        let mut other = manifest.clone();
        other.root = hex::encode(partial.boundary());
        assert!(verify(&other, &full).is_err());
        let top = trace.top1_per_pos[0];
        println!(
            "reference top_id={top} piece={:?} raw_logit={} logits_digest={}",
            tok.vocab[top],
            full.logits()[top],
            blake3::hash(&encode(&full.logits))
        );
        let state = WeightState::load(&dir.join("w.bin"))?;
        let mut run = StepAccumulator::new(&model, &state, &tokens, false)?;
        run.advance()?;
        for gain in [true, false] {
            let bad = forged_rms(&model, &state, &run, gain)?;
            assert!(verify(&manifest, &bad)
                .unwrap_err()
                .contains("batched cubic"));
        }
        Ok(())
    }
}
