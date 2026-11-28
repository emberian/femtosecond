//! Generate teacher stories, train the worksheet predictor, and replay the comparison.
use clap::{Parser, ValueEnum};
use femtosecond::model::{Fp32Weights, Tokenizer};
use rayon::prelude::*;
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

const V: usize = 512;
const TRAIN_SEED: u64 = 0x31d57607;
const VALID_SEED: u64 = 0xcb879e24;
const TEMPERATURE: f32 = 0.65;
const STORY_LIMIT: usize = 384;

#[derive(Clone, Copy, ValueEnum)]
enum Mode {
    Corpus,
    Train,
    Measure,
    Sheet,
    /// Encode a text file of stories separated by `<|endoftext|>` into token ids.
    Tokenize,
    /// Score a checkpoint on held-out token files beside the baselines.
    Compare,
}

#[derive(Parser)]
struct Args {
    #[arg(value_enum)]
    mode: Mode,
    #[arg(long, default_value = "stories260K.bin")]
    teacher: PathBuf,
    #[arg(long, default_value = "tok512.bin")]
    tokenizer: PathBuf,
    #[arg(long, default_value = "hand-corpus.json")]
    corpus: PathBuf,
    #[arg(long, default_value = "examples/hand_stories_model.json")]
    checkpoint: PathBuf,
    #[arg(long, default_value = "examples/hand_worksheets")]
    sheets: PathBuf,
    #[arg(long, default_value_t = 1349)]
    steps: usize,
    #[arg(long, default_value_t = 85.0)]
    seconds: f32,
    /// Issue or verify one c=1 sheet at this address in the given prompt.
    #[arg(long, default_value=PROMPTS[0])]
    prompt: String,
    #[arg(long, default_value_t = 8)]
    position: usize,
    #[arg(long, default_value_t = 0)]
    layer: usize,
    #[arg(long, default_value = "norm")]
    stage: String,
    #[arg(long, default_value_t = 0)]
    row: usize,
    #[arg(long)]
    submission: Option<PathBuf>,
    /// Print the private left-sketch coefficients for a projection band.
    #[arg(long, conflicts_with="submission")]
    clerk_card:bool,
    /// Optional file of 32 private bytes for a live desk epoch.
    #[arg(long)]
    desk_key: Option<PathBuf>,
    /// Shape JSON for `train`. The 98,816-parameter shape when absent.
    #[arg(long)]
    shape: Option<PathBuf>,
    /// Story text for `tokenize`.
    #[arg(long)]
    text: Option<PathBuf>,
    /// Token file written by `tokenize`: little-endian u16, each story as BOS, pieces, EOS.
    #[arg(long)]
    tokens: Option<PathBuf>,
    /// Drop the first or last segment of the text when the file starts or ends inside a story.
    #[arg(long)]
    drop_first: bool,
    #[arg(long)]
    drop_last: bool,
    /// Token file whose stories `tokenize` must leave out, so a held-out story is never trained on.
    #[arg(long)]
    exclude: Option<PathBuf>,
    /// Token files for `compare`.
    #[arg(long)]
    train_tokens: Option<PathBuf>,
    #[arg(long)]
    valid_tokens: Option<PathBuf>,
    /// The 98,816-parameter checkpoint scored beside the new one.
    #[arg(long, default_value = "examples/hand_stories_model.json")]
    baseline: PathBuf,
    /// Held-out stories scored by `compare`, from the start of the token file.
    #[arg(long, default_value_t = 1000)]
    stories: usize,
    /// Longest scored prefix of a story, in input positions.
    #[arg(long, default_value_t = 512)]
    window: usize,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 + 0.5) / 16777216.0
    }
}

// C += A B or A B^T. All operands are contiguous row-major backing slices.
// The three asserted sizes and the logical row/column strides bound every access.
fn gemm(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    ta: bool,
    b: &[f32],
    tb: bool,
    c: &mut [f32],
    add: bool,
) {
    assert_eq!((a.len(), b.len(), c.len()), (m * k, k * n, m * n));
    let (ar, ac) = if ta { (1, m as isize) } else { (k as isize, 1) };
    let (br, bc) = if tb { (1, k as isize) } else { (n as isize, 1) };
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.,
            a.as_ptr(),
            ar,
            ac,
            b.as_ptr(),
            br,
            bc,
            if add { 1. } else { 0. },
            c.as_mut_ptr(),
            n as isize,
            1,
        )
    }
}
fn project(x: &[f32], w: &[f32], d: usize, n: usize) -> Vec<f32> {
    let b = x.len() / d;
    let mut y = vec![0.; b * n];
    gemm(b, d, n, x, false, w, true, &mut y, false);
    y
}
fn probabilities(logits: &[f32], temp: f32) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    logits.iter().map(|v| ((v - max) / temp).exp()).collect()
}
fn draw(weights: &[f32], rng: &mut Rng) -> usize {
    let mut needle = rng.unit() * weights.iter().sum::<f32>();
    for (j, &p) in weights.iter().enumerate() {
        needle -= p;
        if needle < 0. {
            return j;
        }
    }
    weights.iter().rposition(|&x| x > 0.).unwrap()
}
fn rms(x: &[f32], gain: &[f32]) -> Vec<f32> {
    let d = gain.len();
    let mut y = x.to_vec();
    for row in y.chunks_exact_mut(d) {
        let inv = (row.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-5)
            .sqrt()
            .recip();
        for (v, g) in row.iter_mut().zip(gain) {
            *v *= inv * g;
        }
    }
    y
}
struct TeacherLane {
    rng: Rng,
    story: Vec<usize>,
    stories: Vec<Vec<usize>>,
    tokens: usize,
}
struct TeacherBatch<'a> {
    w: &'a Fp32Weights,
    /// Cached positions per lane.
    limit: usize,
    lanes: Vec<TeacherLane>,
    keys: Vec<f32>,
    values: Vec<f32>,
}
impl TeacherBatch<'_> {
    fn step(&mut self) -> Vec<f32> {
        let w = self.w;
        let c = w.cfg;
        let d = c.dim;
        let h = c.hidden_dim;
        let kd = c.kv_dim();
        let hs = c.head_size();
        let b = self.lanes.len();
        let mut x = Vec::with_capacity(b * d);
        for lane in &self.lanes {
            let id = *lane.story.last().unwrap();
            x.extend_from_slice(&w.tok_emb[id * d..(id + 1) * d]);
        }
        for l in 0..c.n_layers {
            let xb = rms(&x, &w.rms_att[l * d..(l + 1) * d]);
            let mut q = project(&xb, &w.wq[l * d * d..(l + 1) * d * d], d, d);
            let mut k = project(&xb, &w.wk[l * d * kd..(l + 1) * d * kd], d, kd);
            let v = project(&xb, &w.wv[l * d * kd..(l + 1) * d * kd], d, kd);
            let mut mix = vec![0.; b * d];
            let mut scores = vec![0.; self.limit];
            for (s, lane) in self.lanes.iter().enumerate() {
                let t = lane.story.len() - 1;
                for row in [&mut q[s * d..(s + 1) * d], &mut k[s * kd..(s + 1) * kd]] {
                    for head in row.chunks_mut(hs) {
                        for (p, pair) in head.chunks_exact_mut(2).enumerate() {
                            let idx = t * (hs / 2) + p;
                            let (co, si) = (w.freq_real[idx], w.freq_imag[idx]);
                            let (u, v) = (pair[0], pair[1]);
                            pair[0] = co * u - si * v;
                            pair[1] = si * u + co * v;
                        }
                    }
                }
                let base = (l * b + s) * self.limit * kd;
                self.keys[base + t * kd..base + (t + 1) * kd]
                    .copy_from_slice(&k[s * kd..(s + 1) * kd]);
                self.values[base + t * kd..base + (t + 1) * kd]
                    .copy_from_slice(&v[s * kd..(s + 1) * kd]);
                for head in 0..c.n_heads {
                    let key = base + (head / c.kv_mul()) * hs;
                    let off = s * d + head * hs;
                    for (j, sc) in scores[..=t].iter_mut().enumerate() {
                        *sc = q[off..off + hs]
                            .iter()
                            .zip(&self.keys[key + j * kd..])
                            .map(|(x, y)| x * y)
                            .sum::<f32>()
                            / (hs as f32).sqrt();
                    }
                    let p = probabilities(&scores[..=t], 1.);
                    let sum = p.iter().sum::<f32>();
                    for (j, prob) in p.iter().enumerate() {
                        for (out, val) in mix[off..off + hs]
                            .iter_mut()
                            .zip(&self.values[key + j * kd..])
                        {
                            *out += prob / sum * val;
                        }
                    }
                }
            }
            gemm(
                b,
                d,
                d,
                &mix,
                false,
                &w.wo[l * d * d..(l + 1) * d * d],
                true,
                &mut x,
                true,
            );
            let xb = rms(&x, &w.rms_ffn[l * d..(l + 1) * d]);
            let mut v1 = project(&xb, &w.w1[l * h * d..(l + 1) * h * d], d, h);
            let v3 = project(&xb, &w.w3[l * h * d..(l + 1) * h * d], d, h);
            for (a, b) in v1.iter_mut().zip(v3) {
                *a *= b / (1. + (-*a).exp());
            }
            gemm(
                b,
                h,
                d,
                &v1,
                false,
                &w.w2[l * h * d..(l + 1) * h * d],
                true,
                &mut x,
                true,
            );
        }
        project(
            &rms(&x, &w.rms_final),
            w.wcls.as_ref().unwrap_or(&w.tok_emb),
            d,
            V,
        )
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
struct Corpus {
    train: Vec<Vec<usize>>,
    valid: Vec<Vec<usize>>,
}
fn generate(w: &Fp32Weights, seed: u64, batches: usize, quota: usize) -> Vec<Vec<usize>> {
    const B: usize = 24;
    (0..batches)
        .into_par_iter()
        .map(|batch| {
            let lanes = (0..B)
                .map(|i| TeacherLane {
                    rng: Rng(seed ^ ((batch * B + i) as u64) << 32),
                    story: vec![1],
                    stories: vec![],
                    tokens: 0,
                })
                .collect();
            let n = w.cfg.n_layers * B * STORY_LIMIT * w.cfg.kv_dim();
            let mut sim = TeacherBatch {
                w,
                limit: STORY_LIMIT,
                lanes,
                keys: vec![0.; n],
                values: vec![0.; n],
            };
            while sim.lanes.iter().any(|l| l.tokens < quota) {
                let logits = sim.step();
                for (row, lane) in logits.chunks_exact(V).zip(&mut sim.lanes) {
                    if lane.tokens >= quota {
                        continue;
                    }
                    let id = draw(&probabilities(row, TEMPERATURE), &mut lane.rng);
                    // The teacher uses BOS as a story delimiter as well as EOS.
                    lane.story.push(if id == 1 { 2 } else { id });
                    if id == 1 || id == 2 || lane.story.len() == STORY_LIMIT {
                        lane.tokens += lane.story.len() - 1;
                        lane.stories
                            .push(std::mem::replace(&mut lane.story, vec![1]));
                    }
                }
            }
            sim.lanes
                .into_iter()
                .flat_map(|l| l.stories)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let tok = Tokenizer::load_llama2c(&args.tokenizer, V)?;
    if matches!(args.mode, Mode::Tokenize) {
        tokenize(&args, &tok)?;
    } else if matches!(args.mode, Mode::Compare) {
        compare(&args, &tok)?;
    } else if matches!(args.mode, Mode::Corpus) {
        let w = Fp32Weights::load_llama2c_bin(&args.teacher)?;
        if w.cfg.vocab_size != V || w.cfg.seq_len < STORY_LIMIT {
            return Err("incompatible teacher".into());
        }
        let start = Instant::now();
        let mut seen = HashSet::new();
        let mut unique = |mut docs: Vec<Vec<usize>>| {
            docs.retain(|s| s.len() > 2 && seen.insert(s.clone()));
            docs
        };
        let train = unique(generate(&w, TRAIN_SEED, 6, 1000));
        let valid = unique(generate(&w, VALID_SEED, 1, 180));
        eprintln!(
            "corpus {:?}: {} train stories, {} held out",
            start.elapsed(),
            train.len(),
            valid.len()
        );
        fs::write(&args.corpus, serde_json::to_vec(&Corpus { train, valid })?)?;
    } else if matches!(args.mode, Mode::Sheet) {
        paper(&args, &tok)?;
    } else {
        run_student(&args, &tok)?;
    }
    Ok(())
}

use femtosecond::hand_model::{
    self as hand, Desk, HandModel, Ledger, PackedModel, Shape, ShapedModel, State, GROUP,
};
use std::fmt::Write as _;
const LENGTH: usize = 48;
const BATCH: usize = 12;
const EMB_SCALE: f32 = 20.0;
const WEIGHT_SEED: u64 = 742399;
#[derive(Clone)]
struct Net {
    shape: Shape,
    e: Vec<f32>,
    bias: Vec<f32>,
    w: Vec<Vec<f32>>,
}
impl Net {
    fn zeros(shape: &Shape) -> Self {
        Self {
            shape: shape.clone(),
            e: vec![0.; V * shape.dim],
            bias: vec![0.; V],
            w: shape
                .matrix_dims()
                .iter()
                .map(|(r, c)| vec![0.; r * c])
                .collect(),
        }
    }
    fn buffers(&mut self) -> impl Iterator<Item = &mut Vec<f32>> {
        std::iter::once(&mut self.e)
            .chain(std::iter::once(&mut self.bias))
            .chain(self.w.iter_mut())
    }
    fn add(&mut self, mut other: Net) {
        for (a, b) in self.buffers().zip(other.buffers()) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += *y;
            }
        }
    }
    fn freeze(&self) -> Self {
        let mut n = self.clone();
        for x in &mut n.e {
            *x = (*x * EMB_SCALE).round().clamp(-99., 99.);
        }
        for x in &mut n.bias {
            *x = (*x * 100.).round();
        }
        for row in &mut n.w {
            let g = absmean(row);
            for v in row {
                *v = (*v / g).round().clamp(-1., 1.);
            }
        }
        n
    }
    fn pack(&self) -> PackedModel {
        PackedModel {
            version: 1,
            embeddings: self.e.iter().map(|x| *x as i8).collect(),
            bias: self.bias.iter().map(|x| *x as i16).collect(),
            matrices: self
                .w
                .iter()
                .map(|w| {
                    w.iter()
                        .map(|&x| {
                            if x < 0. {
                                '-'
                            } else if x > 0. {
                                '+'
                            } else {
                                '0'
                            }
                        })
                        .collect()
                })
                .collect(),
        }
    }
    fn from_model(m: &HandModel) -> Self {
        Self {
            shape: m.shape().clone(),
            e: m.embeddings().iter().map(|&x| x as f32).collect(),
            bias: m.bias().iter().map(|&x| x as f32).collect(),
            w: m.matrices()
                .iter()
                .map(|w| w.signs().iter().map(|&x| x as f32).collect())
                .collect(),
        }
    }
}
fn absmean(w: &[f32]) -> f32 {
    (w.iter().map(|x| x.abs()).sum::<f32>() / w.len() as f32).max(1e-5)
}
struct Counts {
    uni: Vec<f32>,
    pair: Vec<f32>,
    previous: Vec<f32>,
}
impl Counts {
    fn new(c: &Corpus) -> Self {
        // Exact integer counts: an f32 accumulator stops at 2^24.
        let mut pair = vec![0u64; V * V];
        for doc in &c.train {
            for p in doc.windows(2) {
                pair[p[0] * V + p[1]] += 1;
            }
        }
        let column = |y: usize| (0..V).map(|x| pair[x * V + y]).sum::<u64>();
        let total = pair.iter().sum::<u64>() as f64 + 0.1 * V as f64;
        let uni = (0..V).map(|y| ((column(y) as f64 + 0.1) / total) as f32).collect();
        let previous = pair.chunks(V).map(|r| r.iter().sum::<u64>() as f32).collect();
        let pair = pair.into_iter().map(|v| v as f32).collect();
        Self {
            uni,
            pair,
            previous,
        }
    }
    fn bigram(&self, x: usize, y: usize) -> f32 {
        (self.pair[x * V + y] + 8. * self.uni[y]) / (self.previous[x] + 8.)
    }
}
// Initialize the lexical part with a low-rank fit of training bigram log odds.
// Orthogonal iteration on M^T M gives a vocabulary basis. After quantizing it,
// refit each embedding to the actual signed basis by weighted ridge regression.
fn initialize(data: &Counts, shape: &Shape) -> Net {
    #[allow(non_snake_case)]
    let (D, LAYERS) = (shape.dim, shape.layers.len());
    let mut n = Net::zeros(shape);
    let mut rng = Rng(WEIGHT_SEED);
    for b in 0..V {
        n.bias[b] = data.uni[b].ln();
    }
    let mass: Vec<f32> = data.uni.iter().map(|p| p.powf(0.4)).collect();
    let total: f32 = mass.iter().sum();
    let mut m = vec![0.; V * V];
    for (i, row) in m.chunks_exact_mut(V).enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = (1. + data.pair[i * V + j] / (8. * data.uni[j])).ln();
        }
        let mean: f32 = row.iter().zip(&mass).map(|(a, b)| a * b).sum::<f32>() / total;
        for x in row {
            *x -= mean;
        }
    }
    let mut scaled = m.clone();
    for (i, row) in scaled.chunks_exact_mut(V).enumerate() {
        for (x, &mw) in row.iter_mut().zip(&mass) {
            *x *= mw.sqrt() * (1. + data.previous[i]).powf(0.2);
        }
    }
    let mut basis: Vec<f32> = (0..V * D).map(|_| rng.unit() - 0.5).collect();
    for _ in 0..5 {
        let u = project(&basis, &scaled, V, V);
        gemm(D, V, V, &u, false, &scaled, false, &mut basis, false);
        for k in 0..D {
            let (prev, tail) = basis.split_at_mut(k * V);
            let row = &mut tail[..V];
            for p in prev.chunks_exact(V) {
                let dot: f32 = p.iter().zip(&*row).map(|(a, b)| a * b).sum();
                for (a, b) in row.iter_mut().zip(p) {
                    *a -= dot * b;
                }
            }
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
            for x in row {
                *x /= norm;
            }
        }
    }
    let head = &mut n.w[2 * LAYERS];
    for j in 0..D {
        let row = &basis[j * V..(j + 1) * V];
        let mean = absmean(row);
        for b in 0..V {
            head[b * D + j] = (row[b] / mean).clamp(-2., 2.);
        }
    }
    let gamma = absmean(head);
    let q: Vec<f32> = head
        .iter()
        .map(|v| (v / gamma).round().clamp(-1., 1.))
        .collect();
    let mut weighted = q.clone();
    for (row, w) in weighted.chunks_mut(D).zip(&mass) {
        for v in row {
            *v *= w;
        }
    }
    let mut gram = vec![0.; D * D];
    gemm(D, V, D, &q, true, &weighted, false, &mut gram, false);
    // In-place lower Cholesky of the positive definite ridge system.
    for i in 0..D {
        for j in 0..=i {
            let mut v = gram[i * D + j];
            for k in 0..j {
                v -= gram[i * D + k] * gram[j * D + k];
            }
            gram[i * D + j] = if i == j {
                (v + 0.15).sqrt()
            } else {
                v / gram[j * D + j]
            };
        }
    }
    gemm(V, V, D, &m, false, &weighted, false, &mut n.e, false);
    for row in n.e.chunks_mut(D) {
        for i in 0..D {
            for j in 0..i {
                row[i] -= gram[i * D + j] * row[j];
            }
            row[i] /= gram[i * D + i];
        }
        for i in (0..D).rev() {
            for j in i + 1..D {
                row[i] -= gram[j * D + i] * row[j];
            }
            row[i] /= gram[i * D + i];
        }
        for x in row {
            *x = (*x * 100. / EMB_SCALE).clamp(-4., 4.);
        }
    }
    for l in 0..LAYERS {
        for v in &mut n.w[2 * l] {
            *v = 2. * rng.unit() - 1.;
        }
        for v in &mut n.w[2 * l + 1] {
            *v = if rng.unit() < 0.10 {
                if rng.unit() < 0.5 {
                    -1.
                } else {
                    1.
                }
            } else {
                0.
            };
        }
    }
    n
}
struct Tape {
    routed: Vec<f32>,
    raw: Vec<f32>,
    p: Vec<f32>,
    mix: Vec<f32>,
    prob: Vec<f32>,
    res: Vec<f32>,
}
fn scale(v: f32, hard: bool) -> f32 {
    if hard {
        v.round()
    } else {
        v
    }
}
fn norm_factor(s: f32, hard: bool) -> (f32, f32) {
    // Continuous cubic join in a 4%-wide band around each decimal threshold.
    let mut gain = 1.;
    for &threshold in &hand::THRESHOLDS {
        let b = threshold as f32;
        if hard {
            if s <= b {
                return (gain, 0.);
            }
        } else {
            let lo = b * 0.98;
            let width = b * 0.04;
            if s <= lo {
                return (gain, 0.);
            }
            if s < lo + width {
                let t = (s - lo) / width;
                return (
                    gain * (1. - 0.9 * t * t * (3. - 2. * t)),
                    -gain * 5.4 * t * (1. - t) / width,
                );
            }
        }
        gain *= 0.1;
    }
    (gain, 0.)
}
fn forward(n: &Net, ids: &[usize], hard: bool) -> (Vec<Tape>, Vec<f32>, Vec<f32>) {
    let s = &n.shape;
    let (d, a, f, sh) = (s.dim, s.a, s.f, s.shifted);
    let t = ids.len();
    let mut x = Vec::with_capacity(t * d);
    for id in ids {
        x.extend_from_slice(&n.e[id * d..(id + 1) * d]);
    }
    let mut layers = Vec::with_capacity(s.layers.len());
    for (l, taps) in s.layers.iter().enumerate() {
        let (pn, mn, heads) = (s.p(l), s.mix(l), taps.len());
        let gates = 3 * a * heads;
        let mut routed = x.clone();
        for i in 0..t {
            for (h, tap) in taps.iter().enumerate() {
                let row = &mut routed[i * d + h * sh..i * d + (h + 1) * sh];
                if i >= tap.lag {
                    let from = (i - tap.lag) * d + h * sh;
                    row.copy_from_slice(&x[from..from + sh]);
                } else {
                    row.fill(0.);
                }
            }
        }
        let raw = project(&routed, &n.w[2 * l], d, pn);
        let p: Vec<_> = raw
            .iter()
            .map(|v| scale(*v * 0.1, hard).clamp(-99., 99.))
            .collect();
        let mut mix = vec![0.; t * mn];
        let mut prob = vec![0.; t * heads];
        for i in 0..t {
            let row = &p[i * pn..(i + 1) * pn];
            let m = &mut mix[i * mn..(i + 1) * mn];
            for (h, tap) in taps.iter().enumerate() {
                let (q, k, v) = (3 * a * h, 3 * a * h + a, 3 * a * h + 2 * a);
                if i < tap.lag {
                    m[h * a..(h + 1) * a].copy_from_slice(&row[v..v + a]);
                    continue;
                }
                let prev = &p[(i - tap.lag) * pn..(i - tap.lag + 1) * pn];
                let delta: f32 = (0..a)
                    .map(|j| row[q + j] * (prev[k + j] - row[k + j]))
                    .sum();
                let c = (50. + scale(delta / 100., hard) - tap.penalty as f32).clamp(1., 99.);
                prob[i * heads + h] = c;
                for j in 0..a {
                    m[h * a + j] =
                        scale((c * prev[v + j] + (100. - c) * row[v + j]) / 100., hard);
                }
            }
            for j in 0..f {
                m[a * heads + j] = scale(
                    (24. + row[gates + j]).clamp(0., 99.) * row[gates + f + j] / 10.,
                    hard,
                )
                .clamp(-99., 99.);
            }
        }
        let mut res = project(&mix, &n.w[2 * l + 1], mn, d);
        for (z, &skip) in res.iter_mut().zip(&x) {
            *z = skip + scale(*z / 10., hard);
        }
        let mut next = res.clone();
        for group in next.chunks_mut(GROUP) {
            let (gain, _) = norm_factor(group.iter().map(|x| x.abs()).sum(), hard);
            for v in group {
                *v = if hard {
                    (*v / (gain.recip().round())).trunc()
                } else {
                    *v * gain
                };
                *v = v.clamp(-99., 99.);
            }
        }
        layers.push(Tape {
            routed,
            raw,
            p,
            mix,
            prob,
            res,
        });
        x = next;
    }
    let mut logits = project(&x, n.w.last().unwrap(), d, V);
    for row in logits.chunks_exact_mut(V) {
        for (z, b) in row.iter_mut().zip(&n.bias) {
            *z = (*z + b) / 100.;
        }
    }
    (layers, x, logits)
}
fn nll(row: &[f32], y: usize) -> f32 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    max - row[y] + row.iter().map(|v| (v - max).exp()).sum::<f32>().ln()
}
fn linear_backward(
    dy: &[f32],
    x: &[f32],
    w: &[f32],
    dw: &mut [f32],
    cols: usize,
    rows: usize,
) -> Vec<f32> {
    let t = x.len() / cols;
    gemm(rows, t, cols, dy, true, x, false, dw, true);
    let mut dx = vec![0.; t * cols];
    gemm(t, rows, cols, dy, false, w, false, &mut dx, false);
    dx
}
fn backward(n: &Net, doc: &[usize], hard: bool, g: &mut Net) -> f32 {
    let t = doc.len() - 1;
    let (tape, x, mut dy) = forward(n, &doc[..t], hard);
    let mut loss = 0.;
    for (row, &target) in dy.chunks_exact_mut(V).zip(&doc[1..]) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        loss += max - row[target];
        for v in row.iter_mut() {
            *v = (*v - max).exp();
        }
        let sum: f32 = row.iter().sum();
        loss += sum.ln();
        for v in row.iter_mut() {
            *v /= sum;
        }
        row[target] -= 1.;
        for (v, b) in row.iter_mut().zip(&mut g.bias) {
            *b += *v;
            *v *= 0.01;
        }
    }
    let s = &n.shape;
    let (d, a, f, sh) = (s.dim, s.a, s.f, s.shifted);
    let top = 2 * s.layers.len();
    let mut dx = linear_backward(&dy, &x, &n.w[top], &mut g.w[top], d, V);
    for (l, b) in tape.into_iter().enumerate().rev() {
        let taps = &s.layers[l];
        let (pn, mn, heads) = (s.p(l), s.mix(l), taps.len());
        let gates = 3 * a * heads;
        for (grad, vals) in dx.chunks_mut(GROUP).zip(b.res.chunks(GROUP)) {
            let (gain, slope) = norm_factor(vals.iter().map(|x| x.abs()).sum(), hard);
            let mut dot = 0.;
            for (d, &v) in grad.iter_mut().zip(vals) {
                if (v * gain).abs() >= 99. {
                    *d = 0.;
                }
                dot += *d * v;
            }
            for (d, &v) in grad.iter_mut().zip(vals) {
                *d = *d * gain + slope * dot * v.signum();
            }
        }
        let dout: Vec<_> = dx.iter().map(|x| x / 10.).collect();
        let dm = linear_backward(&dout, &b.mix, &n.w[2 * l + 1], &mut g.w[2 * l + 1], mn, d);
        let mut dp = vec![0.; t * pn];
        for i in 0..t {
            let row = &b.p[i * pn..(i + 1) * pn];
            let md = &dm[i * mn..(i + 1) * mn];
            for (h, tap) in taps.iter().enumerate() {
                let (q, k, v) = (3 * a * h, 3 * a * h + a, 3 * a * h + 2 * a);
                let md = &md[h * a..(h + 1) * a];
                if i < tap.lag {
                    for j in 0..a {
                        dp[i * pn + v + j] += md[j];
                    }
                    continue;
                }
                let past = (i - tap.lag) * pn;
                let c = b.prob[i * heads + h];
                let mut dc = 0.;
                for j in 0..a {
                    dp[i * pn + v + j] += (100. - c) * md[j] / 100.;
                    dp[past + v + j] += c * md[j] / 100.;
                    dc += md[j] * (b.p[past + v + j] - row[v + j]) / 100.;
                }
                if c > 1. && c < 99. {
                    for j in 0..a {
                        dp[i * pn + q + j] += dc * (b.p[past + k + j] - row[k + j]) / 100.;
                        dp[i * pn + k + j] -= dc * row[q + j] / 100.;
                        dp[past + k + j] += dc * row[q + j] / 100.;
                    }
                }
            }
            for j in 0..f {
                let gate = 24. + row[gates + j];
                let three = row[gates + f + j];
                let v = gate.clamp(0., 99.) * three / 10.;
                if v.abs() < 99. {
                    let delta = md[a * heads + j] / 10.;
                    dp[i * pn + gates + f + j] += delta * gate.clamp(0., 99.);
                    if gate > 0. && gate < 99. {
                        dp[i * pn + gates + j] += delta * three;
                    }
                }
            }
        }
        for (v, &z) in dp.iter_mut().zip(&b.raw) {
            *v = if z.abs() < 990. { *v / 10. } else { 0. };
        }
        let dr = linear_backward(&dp, &b.routed, &n.w[2 * l], &mut g.w[2 * l], d, pn);
        for i in 0..t {
            for j in heads * sh..d {
                dx[i * d + j] += dr[i * d + j];
            }
            for (h, tap) in taps.iter().enumerate() {
                if i >= tap.lag {
                    for j in h * sh..(h + 1) * sh {
                        dx[(i - tap.lag) * d + j] += dr[i * d + j];
                    }
                }
            }
        }
    }
    for (&id, dv) in doc.iter().zip(dx.chunks_exact(d)) {
        for (dst, v) in g.e[id * d..(id + 1) * d].iter_mut().zip(dv) {
            *dst += v * EMB_SCALE;
        }
    }
    loss
}
struct Adam {
    m: Net,
    v: Net,
}
impl Adam {
    fn step(&mut self, n: &mut Net, g: &mut Net, step: usize, nt: usize) {
        let rate =
            0.012 * (1. - 0.999f32.powi(step as i32)).sqrt() / (1. - 0.9f32.powi(step as i32));
        for (k, (((ws, gs), ms), vs)) in n
            .buffers()
            .zip(g.buffers())
            .zip(self.m.buffers())
            .zip(self.v.buffers())
            .enumerate()
        {
            let gain = if k < 2 { 1. } else { absmean(ws).recip() } / nt as f32;
            for (((w, &mut delta), m), v) in ws.iter_mut().zip(gs).zip(ms).zip(vs) {
                let d = (gain * delta).clamp(-1., 1.);
                *m = 0.9 * *m + 0.1 * d;
                *v = 0.999 * *v + 0.001 * d * d;
                *w *= 1. - 0.012 * 0.01;
                *w -= rate * *m / (v.sqrt() + 1e-8);
            }
        }
    }
}
fn held_twin(n: &Net, docs: &[Vec<usize>]) -> f64 {
    let sum: f64 = docs
        .par_iter()
        .map(|s| {
            let t = s.len() - 1;
            let (_, _, z) = forward(n, &s[..t], false);
            z.chunks_exact(V)
                .zip(&s[1..])
                .map(|(r, &y)| nll(r, y) as f64)
                .sum::<f64>()
        })
        .sum();
    sum / docs.iter().map(|s| s.len() - 1).sum::<usize>() as f64
}
fn train(args: &Args, data: &Corpus, counts: &Counts) -> Result<(), String> {
    let start = Instant::now();
    let shape: Shape = match &args.shape {
        None => Shape::default(),
        Some(path) => serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?,
    };
    shape.validate()?;
    let mut net = initialize(counts, &shape);
    let mut optim = Adam {
        m: Net::zeros(&shape),
        v: Net::zeros(&shape),
    };
    let probe = &data.valid[..data.valid.len().min(8)];
    eprintln!(
        "lexical initialization probe NLL {:.5}",
        held_twin(&net.freeze(), probe)
    );
    let mut rng = Rng(1234567);
    let mut last = 0;
    let mut tokens = 0;
    let mut locations = vec![];
    for (i, s) in data.train.iter().enumerate() {
        for j in 0..s.len() - 1 {
            locations.push((i, j));
        }
    }
    for step in 1..=args.steps {
        let frozen = net.freeze();
        let batch: Vec<_> = (0..BATCH)
            .map(|_| {
                let (i, j) = locations[rng.next() as usize % locations.len()];
                let doc = &data.train[i];
                let first = j
                    .saturating_sub(LENGTH / 2)
                    .min(doc.len().saturating_sub(LENGTH + 1));
                &doc[first..doc.len().min(first + LENGTH + 1)]
            })
            .collect();
        let nt = batch.iter().map(|s| s.len() - 1).sum::<usize>();
        let parts: Vec<_> = batch
            .par_chunks(2)
            .map(|docs| {
                let mut grad = Net::zeros(&shape);
                let mut loss = 0.;
                for doc in docs {
                    loss += backward(&frozen, doc, step % 2 == 0, &mut grad);
                }
                (grad, loss)
            })
            .collect();
        let mut parts = parts.into_iter();
        let (mut grad, mut loss) = parts.next().unwrap();
        for (g, ce) in parts {
            grad.add(g);
            loss += ce;
        }
        optim.step(&mut net, &mut grad, step, nt);
        tokens += nt;
        last = step;
        if step == 1 || step % 50 == 0 {
            eprintln!(
                "step {step} batch NLL {:.4} elapsed {:.2}s",
                loss / nt as f32,
                start.elapsed().as_secs_f32()
            );
        }
        if start.elapsed().as_secs_f32() > args.seconds {
            break;
        }
    }
    let model = net.freeze().pack();
    let json = if shape == Shape::default() {
        serde_json::to_vec(&model)
    } else {
        serde_json::to_vec(&ShapedModel { shape, model })
    };
    fs::write(&args.checkpoint, json.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    eprintln!(
        "trained {last} steps, {tokens} targets in {:.2}s",
        start.elapsed().as_secs_f32()
    );
    Ok(())
}

const PROMPTS: [&str; 10] = [
    "Once upon a time, there was a little girl named Lily.",
    "Ben lost his red kite.",
    "Why is the moon so bright?",
    "A small fox hid under the bed.",
    "Mum said, \"Please share your cake.\"",
    "It was raining when Sam woke up.",
    "The toy boat began to sink.",
    "One, two, three! Mia jumped.",
    "At night the old tree could talk.",
    "Tom felt sad about his broken cup.",
];
fn top5(row: &[f32]) -> [usize; 5] {
    let mut ids: Vec<_> = (0..row.len()).collect();
    ids.select_nth_unstable_by(5, |&a, &b| {
        row[b].total_cmp(&row[a]).then_with(|| b.cmp(&a))
    });
    let mut best: [usize; 5] = ids[..5].try_into().unwrap();
    best.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| b.cmp(&a)));
    best
}
fn pearson(x: &[f32], y: &[f32]) -> f64 {
    let mean = |s: &[f32]| s.iter().map(|v| *v as f64).sum::<f64>() / s.len() as f64;
    let (a, b) = (mean(x), mean(y));
    let (mut xx, mut xy, mut yy) = (0., 0., 0.);
    for (&u, &v) in x.iter().zip(y) {
        let (u, v) = (u as f64 - a, v as f64 - b);
        xx += u * u;
        xy += u * v;
        yy += v * v;
    }
    xy / (xx * yy).sqrt()
}
fn cents(y: Vec<i32>) -> Vec<f32> {
    y.into_iter().map(|v| v as f32 / 100.).collect()
}
fn decoded(tok: &Tokenizer, mut prev: usize, ids: &[usize]) -> String {
    let mut s = String::new();
    for &id in ids {
        if id == 2 {
            s.push_str("〈EOS〉");
            break;
        }
        s.push_str(tok.decode_token(prev, id));
        prev = id;
    }
    s.replace("<0x0A>", "↵")
        .replace('\n', "↵")
        .replace('|', "&#124;")
}
fn validate(data: &Corpus) -> Result<(), String> {
    if data.train.is_empty() || data.valid.is_empty() {
        return Err("empty split".into());
    }
    let mut seen = HashSet::new();
    for doc in data.train.iter().chain(&data.valid) {
        if doc.len() < 2 || doc[0] != 1 || doc.iter().any(|&v| v >= V) || !seen.insert(doc) {
            return Err("invalid or repeated story".into());
        }
    }
    Ok(())
}
fn read_model(args: &Args) -> Result<HandModel, String> {
    HandModel::from_json(&fs::read(&args.checkpoint).map_err(|e| e.to_string())?)
}
fn measure(args: &Args, tok: &Tokenizer, data: &Corpus, counts: &Counts) -> Result<(), String> {
    let model = read_model(args)?;
    let n = Net::from_model(&model);
    let desk = Desk::new(&model, [47; 32]); // public demonstration opening
    let eval = |s: &Vec<usize>| -> Result<[f64; 4], String> {
        let end = s.len() - 1;
        let (_, _, z) = forward(&n, &s[..end], false);
        let mut loss = [0.; 4];
        let mut state = State::default();
        for (p, row) in s.windows(2).zip(z.chunks_exact(V)) {
            let h = cents(desk.step(&mut state, p[0], &mut Ledger::default(), |_, a| {
                Ok(a.to_vec())
            })?);
            loss[0] -= f64::from(counts.uni[p[1]]).ln();
            loss[1] -= f64::from(counts.bigram(p[0], p[1])).ln();
            loss[2] += f64::from(nll(row, p[1]));
            loss[3] += f64::from(nll(&h, p[1]));
        }
        Ok(loss)
    };
    let results: Vec<_> = data.valid.par_iter().map(eval).collect::<Result<_, _>>()?;
    let nt = data.valid.iter().map(|s| s.len() - 1).sum::<usize>();
    println!("## Held-out next-token loss\n\n| Predictor | NLL (nats) | Perplexity |\n|---|---:|---:|\n| Uniform | {:.5} | 512.00 |",(V as f64).ln());
    for (i, name) in [
        "Smoothed unigram",
        "Interpolated bigram",
        "Float twin",
        "Hand worksheets",
    ]
    .iter()
    .enumerate()
    {
        let nll = results.iter().map(|r| r[i]).sum::<f64>() / nt as f64;
        println!("| {name} | {nll:.5} | {:.2} |", nll.exp());
    }
    let slots = model
        .matrices()
        .iter()
        .map(|w| w.signs().len())
        .sum::<usize>();
    let nz = model
        .matrices()
        .iter()
        .flat_map(|w| w.signs())
        .filter(|v| **v != 0)
        .count();
    println!(
        "\nBefore QAT, held-out float NLL {:.5}.",
        held_twin(&initialize(counts, model.shape()).freeze(), &data.valid)
    );
    println!("\n{} training targets in {} stories, {nt} validation targets in {} stories. {nz} live signs in {slots} projection slots.",data.train.iter().map(|s|s.len()-1).sum::<usize>(),data.train.len(),data.valid.len());
    let mut suite = (0, 0, 0, 0.);
    let mut continuations = String::new();
    let mut cost = String::new();
    let mut examples = std::collections::BTreeSet::new();
    fs::create_dir_all(&args.sheets).map_err(|e| e.to_string())?;
    fs::write(
        args.sheets.join("reference-card.md"),
        hand::reference_card(),
    )
    .map_err(|e| e.to_string())?;
    println!("\n## Teacher-forced prompt agreement\n\n| Prompt | Top-1 hits | Top-5 shared | Final Pearson r |\n|---|---:|---:|---:|");
    for (i, prompt) in PROMPTS.iter().enumerate() {
        let ids = tok.encode(prompt, true)?;
        let (_, _, z) = forward(&n, &ids, false);
        let mut state = State::default();
        let mut h = vec![];
        let (mut a, mut b) = (0, 0);
        for (t, (&id, row)) in ids.iter().zip(z.chunks_exact(V)).enumerate() {
            let mut led = Ledger::default();
            h = cents(desk.step(&mut state, id, &mut led, |sheet, ans| {
                // Pass one complete live position through paper, including every predecessor and classifier band.
                if i == 0 && t == 8 {
                    let filled = sheet.render(Some(ans));
                    if examples.insert(sheet.id.stage) {
                            if sheet.id.stage=="in"{
                                fs::write(args.sheets.join("intake-card.md"),desk.clerk_card(sheet.id)?).map_err(|e|e.to_string())?;
                            }
                        for (suffix, text) in
                            [("blank", sheet.render(None)), ("completed", filled.clone())]
                        {
                            fs::write(
                                args.sheets.join(format!("{}-{suffix}.md", sheet.id.stage)),
                                text,
                            )
                            .map_err(|e| e.to_string())?;
                        }
                    }
                    return sheet.parse(&filled);
                }
                Ok(ans.to_vec())
            })?);
            if i == 0 && [0, 1, 2, 4, 8].contains(&t) {
                writeln!(
                    cost,
                    "| {t} | {} | {} | {} | {} | {} | {} | {} |",
                    led.sheets,
                    led.worker.adds,
                    led.worker.reads,
                    led.worker.shifts,
                    led.clerk.adds,
                    led.clerk.reads,
                    led.clerk.shifts
                )
                .unwrap();
            }
            let (f, k) = (top5(row), top5(&h));
            a += usize::from(f[0] == k[0]);
            b += f.iter().filter(|x| k.contains(x)).count();
        }
        let f = &z[z.len() - V..];
        let r = pearson(f, &h);
        println!(
            "| {prompt} | {a}/{} | {b}/{} | {r:.6} |",
            ids.len(),
            ids.len() * 5
        );
        suite.0 += a;
        suite.1 += b;
        suite.2 += ids.len();
        suite.3 += r;
        let mut fp = ids.clone();
        let mut fc = vec![];
        let mut hc = vec![];
        let (mut fid, mut hid) = (top5(f)[0], top5(&h)[0]);
        for j in 0..6 {
            if fc.last() != Some(&2) {
                fc.push(fid);
                fp.push(fid);
                if fid != 2 && j < 5 {
                    let (_, _, z) = forward(&n, &fp, false);
                    fid = top5(&z[z.len() - V..])[0];
                }
            }
            if hc.last() != Some(&2) {
                hc.push(hid);
                if hid != 2 && j < 5 {
                    h = cents(desk.step(&mut state, hid, &mut Ledger::default(), |_, a| {
                        Ok(a.to_vec())
                    })?);
                    hid = top5(&h)[0];
                }
            }
        }
        let prev = *ids.last().unwrap();
        writeln!(
            continuations,
            "| {} | `{}` | `{}` |",
            i + 1,
            decoded(tok, prev, &fc),
            decoded(tok, prev, &hc)
        )
        .unwrap();
    }
    println!(
        "| **Pooled** | {}/{} | {}/{} | {:.6} |",
        suite.0,
        suite.2,
        suite.1,
        suite.2 * 5,
        suite.3 / 10.
    );
    println!("\n| Prompt | Float, six greedy tokens | Hand, six greedy tokens |\n|---:|---|---|\n{continuations}");
    println!("| Position | Sheets | Worker adds | Card reads | Shifts | Clerk adds | Card reads | Shifts |\n|---:|---:|---:|---:|---:|---:|---:|---:|\n{cost}");
    // A longer unedited decode exposes loops and incomplete words hidden by six-token horizons.
    let mut state = State::default();
    let mut next = 1;
    let mut out = vec![];
    for _ in 0..100 {
        let z = cents(desk.step(&mut state, next, &mut Ledger::default(), |_, a| {
            Ok(a.to_vec())
        })?);
        next = top5(&z)[0];
        out.push(next);
        if next == 2 {
            break;
        }
    }
    println!(
        "From BOS, greedy, up to 100 tokens\n\n> {}",
        decoded(tok, 1, &out)
    );
    Ok(())
}
fn paper(args: &Args, tok: &Tokenizer) -> Result<(), String> {
    let model = read_model(args)?;
    let key = match &args.desk_key {
        None => [47; 32],
        Some(path) => fs::read(path)
            .map_err(|e| e.to_string())?
            .try_into()
            .map_err(|_| "expected 32 private bytes")?,
    };
    let desk = Desk::new(&model, key);
    let ids = tok.encode(&args.prompt, true)?;
    if args.position >= ids.len() {
        return Err("position beyond prompt".into());
    }
    let submitted = args
        .submission
        .as_ref()
        .map(fs::read_to_string)
        .transpose()
        .map_err(|e| e.to_string())?;
    let mut matched = false;
    let mut state = State::default();
    eprintln!("Desk commitment {}", desk.commitment());
    for &id in &ids[..=args.position] {
        desk.step(&mut state, id, &mut Ledger::default(), |s, a| {
            if s.id.position == args.position
                && s.id.layer == args.layer
                && s.id.stage == args.stage
                && s.id.row == args.row
            {
                matched = true;
                if let Some(text) = &submitted {
                    return s.parse(text);
                }
                if args.clerk_card { print!("{}",desk.clerk_card(s.id)?); }else{ print!("{}", s.render(None)); }
            }
            Ok(a.to_vec())
        })?;
    }
    if !matched {
        return Err("no sheet at this address".into());
    }
    if submitted.is_some() {
        println!("Accepted.");
    }
    Ok(())
}
/// The llama2.c encoder with a precomputed pair table. A leading space stands in
/// for the SentencePiece prefix, a character outside the vocabulary becomes its
/// UTF-8 byte pieces, and the best-scoring adjacent pair merges until none is
/// left, leftmost on ties.
struct Merger {
    piece: HashMap<String, u16>,
    pair: Vec<u16>,
    scores: Vec<f32>,
}
impl Merger {
    fn new(tok: &Tokenizer) -> Self {
        let mut piece = HashMap::new();
        for (i, v) in tok.vocab.iter().enumerate() {
            piece.entry(v.clone()).or_insert(i as u16);
        }
        let mut pair = vec![u16::MAX; V * V];
        for (a, left) in tok.vocab.iter().enumerate() {
            for (b, right) in tok.vocab.iter().enumerate() {
                if let Some(&id) = piece.get(&format!("{left}{right}")) {
                    pair[a * V + b] = id;
                }
            }
        }
        Self {
            piece,
            pair,
            scores: tok.scores.clone(),
        }
    }
    fn encode(&self, text: &str) -> Vec<u16> {
        let mut t = vec![1u16];
        let mut buf = [0; 4];
        for ch in std::iter::once(' ').chain(text.chars()) {
            let s = ch.encode_utf8(&mut buf);
            match self.piece.get(&*s) {
                Some(&id) => t.push(id),
                None => t.extend(s.bytes().map(|b| u16::from(b) + 3)),
            }
        }
        loop {
            let mut best = (-1e10f32, usize::MAX, 0);
            for i in 0..t.len() - 1 {
                let id = self.pair[t[i] as usize * V + t[i + 1] as usize];
                if id != u16::MAX && self.scores[id as usize] > best.0 {
                    best = (self.scores[id as usize], i, id);
                }
            }
            if best.1 == usize::MAX {
                return t;
            }
            t[best.1] = best.2;
            t.remove(best.1 + 1);
        }
    }
}
fn read_tokens(path: &Path) -> Result<Vec<Vec<usize>>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut docs: Vec<Vec<usize>> = vec![];
    for c in bytes.chunks_exact(2) {
        let id = usize::from(u16::from_le_bytes([c[0], c[1]]));
        if id == 1 {
            docs.push(vec![]);
        }
        docs.last_mut().ok_or("token file must start with BOS")?.push(id);
    }
    Ok(docs)
}
fn tokenize(args: &Args, tok: &Tokenizer) -> Result<(), String> {
    let text = fs::read(args.text.as_ref().ok_or("--text is required")?).map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&text);
    let mut parts: Vec<&str> = text.split("<|endoftext|>").collect();
    if args.drop_first {
        parts.remove(0);
    }
    if args.drop_last {
        parts.pop();
    }
    let parts: Vec<&str> = parts.into_iter().map(str::trim).filter(|s| !s.is_empty()).collect();
    let merger = Merger::new(tok);
    let docs: Vec<Vec<u16>> = parts.par_iter().map(|s| merger.encode(s)).collect();
    let mut seen: HashSet<Vec<u16>> = match &args.exclude {
        None => HashSet::new(),
        Some(path) => read_tokens(path)?
            .into_iter()
            .map(|d| d[..d.len() - 1].iter().map(|&v| v as u16).collect())
            .collect(),
    };
    let (mut out, mut kept, mut special, mut repeated, mut chars, mut bytes) =
        (vec![], 0usize, 0usize, 0usize, 0usize, 0usize);
    for (doc, part) in docs.into_iter().zip(&parts) {
        if doc.len() < 3 || doc[1..].iter().any(|&v| v < 3) {
            special += 1;
        } else if !seen.insert(doc.clone()) {
            repeated += 1;
        } else {
            kept += 1;
            chars += part.chars().count();
            bytes += doc.iter().filter(|&&v| (3..259).contains(&v) && v != 13).count();
            out.extend(doc.iter().chain(&[2]).flat_map(|v| v.to_le_bytes()));
        }
    }
    fs::write(args.tokens.as_ref().ok_or("--tokens is required")?, &out).map_err(|e| e.to_string())?;
    println!(
        "{kept} stories kept, {repeated} repeated or excluded, {special} holding a reserved id. {} tokens with BOS and EOS, {:.3} characters per piece, {bytes} byte pieces other than newline.",
        out.len() / 2,
        chars as f64 / (out.len() / 2 - 2 * kept) as f64
    );
    Ok(())
}
fn sha256(path: &Path) -> Result<String, String> {
    use sha2::Digest;
    Ok(hex::encode(sha2::Sha256::digest(
        fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?,
    )))
}
/// Start and period of a repetition that holds for at least three periods up to the last token.
fn looping(ids: &[usize]) -> Option<(usize, usize)> {
    for start in 0..ids.len() {
        for period in 1..=(ids.len() - start) / 3 {
            if (start + period..ids.len()).all(|i| ids[i] == ids[i - period]) {
                return Some((start, period));
            }
        }
    }
    None
}
#[derive(Default, Clone)]
struct Tally {
    /// Unigram, bigram, 98,816-parameter worksheets, teacher, float twin, worksheets.
    loss: [f64; 6],
    targets: u64,
    /// Sums, minima and maxima over tokens of sheets, rounds, then worker and clerk adds, reads, shifts.
    sum: [u64; 8],
    low: [u64; 8],
    high: [u64; 8],
    /// Largest observed magnitudes: in, out and head row totals, dot, dot difference, residual, group sum, logit.
    seen: [i64; 8],
    places: [u64; 6],
}
fn ledger_row(l: &Ledger) -> [u64; 8] {
    [
        l.sheets,
        l.rounds,
        l.worker.adds,
        l.worker.reads,
        l.worker.shifts,
        l.clerk.adds,
        l.clerk.reads,
        l.clerk.shifts,
    ]
}
impl Tally {
    fn new() -> Self {
        Self {
            low: [u64::MAX; 8],
            ..Self::default()
        }
    }
    fn join(mut self, o: Self) -> Self {
        for i in 0..6 {
            self.loss[i] += o.loss[i];
            self.places[i] += o.places[i];
        }
        self.targets += o.targets;
        for i in 0..8 {
            self.sum[i] += o.sum[i];
            self.low[i] = self.low[i].min(o.low[i]);
            self.high[i] = self.high[i].max(o.high[i]);
            self.seen[i] = self.seen[i].max(o.seen[i]);
        }
        self
    }
}
fn compare(args: &Args, tok: &Tokenizer) -> Result<(), String> {
    let train_path = args.train_tokens.as_ref().ok_or("--train-tokens is required")?;
    let valid_path = args.valid_tokens.as_ref().ok_or("--valid-tokens is required")?;
    let train = read_tokens(train_path)?;
    let mut valid = read_tokens(valid_path)?;
    let (all_stories, all_tokens) = (valid.len(), valid.iter().map(Vec::len).sum::<usize>());
    {
        let held: HashSet<&Vec<usize>> = valid.iter().collect();
        if train.iter().any(|d| held.contains(d)) {
            return Err("a held-out story is in the training file".into());
        }
    }
    valid.truncate(args.stories);
    let complete = valid.iter().filter(|d| d.len() <= args.window + 1).count();
    for d in &mut valid {
        d.truncate(args.window + 1);
    }
    let data = Corpus { train, valid };
    validate(&data)?;
    let counts = Counts::new(&data);
    let model = read_model(args)?;
    let base = HandModel::from_json(&fs::read(&args.baseline).map_err(|e| e.to_string())?)?;
    let teacher = Fp32Weights::load_llama2c_bin(&args.teacher)?;
    if teacher.cfg.vocab_size != V || teacher.cfg.seq_len < args.window {
        return Err("incompatible teacher".into());
    }
    let shape = model.shape();
    let twin = Net::from_model(&model);
    let desk = Desk::new(&model, [47; 32]); // public demonstration opening
    let base_desk = Desk::new(&base, [47; 32]);
    let a = shape.a;
    let eval = |s: &Vec<usize>| -> Result<Tally, String> {
        let mut t = Tally::new();
        let (_, _, z) = forward(&twin, &s[..s.len() - 1], false);
        let c = teacher.cfg;
        let n = c.n_layers * args.window * c.kv_dim();
        let mut sim = TeacherBatch {
            w: &teacher,
            limit: args.window,
            lanes: vec![TeacherLane {
                rng: Rng(0),
                story: vec![s[0]],
                stories: vec![],
                tokens: 0,
            }],
            keys: vec![0.; n],
            values: vec![0.; n],
        };
        let (mut state, mut base_state) = (State::default(), State::default());
        for (p, row) in s.windows(2).zip(z.chunks_exact(V)) {
            let mut led = Ledger::default();
            let seen = &mut t.seen;
            let places = &mut t.places;
            let h = cents(desk.step(&mut state, p[0], &mut led, |sheet, ans| {
                let peak = |v: &[i32]| v.iter().map(|x| i64::from(x.abs())).max().unwrap();
                match sheet.id.stage {
                    "in" => seen[0] = seen[0].max(peak(&ans[..GROUP])),
                    "out" => seen[1] = seen[1].max(peak(&ans[..GROUP])),
                    "head" => seen[2] = seen[2].max(peak(&ans[..GROUP])),
                    "attention" if ans.len() > a => {
                        seen[3] = seen[3].max(peak(&ans[..2]));
                        seen[4] = seen[4].max(i64::from((ans[1] - ans[0]).abs()));
                    }
                    "norm" => {
                        seen[5] = seen[5].max(peak(&ans[..GROUP]));
                        seen[6] = seen[6].max(i64::from(ans[GROUP]));
                        places[ans[GROUP + 1] as usize] += 1;
                    }
                    "logit" => seen[7] = seen[7].max(peak(ans)),
                    _ => {}
                }
                Ok(ans.to_vec())
            })?);
            let small = cents(base_desk.step(
                &mut base_state,
                p[0],
                &mut Ledger::default(),
                |_, a| Ok(a.to_vec()),
            )?);
            let taught = sim.step();
            sim.lanes[0].story.push(p[1]);
            // The teacher was trained with BOS as the delimiter between stories.
            let end = if p[1] == 2 { 1 } else { p[1] };
            t.loss[0] -= f64::from(counts.uni[p[1]]).ln();
            t.loss[1] -= f64::from(counts.bigram(p[0], p[1])).ln();
            t.loss[2] += f64::from(nll(&small, p[1]));
            t.loss[3] += f64::from(nll(&taught, end));
            t.loss[4] += f64::from(nll(row, p[1]));
            t.loss[5] += f64::from(nll(&h, p[1]));
            t.targets += 1;
            for (i, v) in ledger_row(&led).into_iter().enumerate() {
                t.sum[i] += v;
                t.low[i] = t.low[i].min(v);
                t.high[i] = t.high[i].max(v);
            }
        }
        Ok(t)
    };
    let start = Instant::now();
    let t = data
        .valid
        .par_iter()
        .map(eval)
        .try_reduce(Tally::new, |a, b| Ok(a.join(b)))?;
    let nt = t.targets as f64;
    let dims = shape.matrix_dims();
    println!("# Held-out TinyStories comparison\n");
    println!(
        "Shape: width {}, {} layers, {} attention channels per head, {} gate channels, {} routed coordinates per tap, {} parameters, {} cached digits.\n",
        shape.dim,
        shape.layers.len(),
        shape.a,
        shape.f,
        shape.shifted,
        shape.parameters(),
        shape.cache_digits()
    );
    println!("| Layer | Lags (penalty) | Input projection | Output projection |\n|---:|---|---:|---:|");
    for (l, taps) in shape.layers.iter().enumerate() {
        let lags: Vec<_> = taps.iter().map(|t| format!("{} ({})", t.lag, t.penalty)).collect();
        println!(
            "| {l} | {} | {}×{} | {}×{} |",
            lags.join(", "),
            dims[2 * l].0,
            dims[2 * l].1,
            dims[2 * l + 1].0,
            dims[2 * l + 1].1
        );
    }
    let slots: usize = model.matrices().iter().map(|w| w.signs().len()).sum();
    let live = model.matrices().iter().flat_map(|w| w.signs()).filter(|v| **v != 0).count();
    println!("\n{live} live signs in {slots} projection slots.\n");
    for (name, path) in [
        ("Checkpoint", &args.checkpoint),
        ("98,816-parameter checkpoint", &args.baseline),
        ("Teacher", &args.teacher),
        ("Tokenizer", &args.tokenizer),
        ("Training tokens", train_path),
        ("Held-out tokens", valid_path),
    ] {
        println!("- {name} SHA-256 `{}`", sha256(path)?);
    }
    println!(
        "\nTraining file: {} stories, {} next-token targets. Held-out file: {all_stories} stories, {} targets, none of them in the training file. Scored: the first {} held-out stories, each cut to at most {} input positions ({complete} complete, {} cut), {} targets, in {:.0} s.\n",
        data.train.len(),
        data.train.iter().map(|s| s.len() - 1).sum::<usize>(),
        all_tokens - all_stories,
        data.valid.len(),
        args.window,
        data.valid.len() - complete,
        t.targets,
        start.elapsed().as_secs_f32()
    );
    println!("## Next-token loss on the same {} targets\n\n| Predictor | NLL (nats) | Perplexity |\n|---|---:|---:|\n| Uniform | {:.5} | 512.00 |", t.targets, (V as f64).ln());
    for (i, name) in [
        "Smoothed unigram of the training file",
        "Interpolated bigram of the training file",
        "98,816-parameter hand model, integer worksheets",
        "stories260K teacher, float",
        "This checkpoint, float twin",
        "This checkpoint, integer worksheets",
    ]
    .iter()
    .enumerate()
    {
        println!("| {name} | {:.5} | {:.3} |", t.loss[i] / nt, (t.loss[i] / nt).exp());
    }
    println!("\n## Pencil work per token\n\nOver all {} scored positions.\n\n| | Sheets | Rounds | Worker adds | Worker card reads | Worker shifts | Clerk adds | Clerk card reads | Clerk shifts |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|", t.targets);
    let line = |name: &str, v: [u64; 8]| {
        let cells: Vec<_> = v.iter().map(u64::to_string).collect();
        println!("| {name} | {} |", cells.join(" | "));
    };
    line("Least", t.low);
    line("Mean, rounded", t.sum.map(|v| (v as f64 / nt).round() as u64));
    line("Most", t.high);
    println!("\nPositions of the first scored story.\n\n| Position | Sheets | Rounds | Worker adds | Worker card reads | Worker shifts | Clerk adds | Clerk card reads | Clerk shifts |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mut state = State::default();
    for (i, &id) in data.valid[0][..data.valid[0].len() - 1].iter().enumerate() {
        let mut led = Ledger::default();
        desk.step(&mut state, id, &mut led, |_, a| Ok(a.to_vec()))?;
        if [0, 1, 2, 4, 8, 16, 32, 64, 128, 256].contains(&i) {
            line(&i.to_string(), ledger_row(&led));
        }
    }
    println!("\n## Integer ranges\n\nBounds follow from inputs within ±99 and hold for any signs. Observed is the largest magnitude over the scored positions.\n\n| Quantity | Bound | Observed |\n|---|---:|---:|");
    // Layers differ only through their printed penalties; take the widest.
    let mut r = shape.ranges(0);
    for l in 1..shape.layers.len() {
        r.cents_unclipped = r.cents_unclipped.max(shape.ranges(l).cents_unclipped);
        if shape.ranges(l) != (hand::Ranges { cents_unclipped: shape.ranges(l).cents_unclipped, ..r }) {
            return Err("layers with different widths need one table each".into());
        }
    }
    let (head, logit) = shape.head_ranges();
    for (name, bound, seen) in [
        ("Routed input, scaled projection, gate input, cached key or value", 99, None),
        ("Input projection row total", r.in_raw, Some(t.seen[0])),
        ("The same after rounding and striking one digit, before the clip", r.in_struck, None),
        ("Query-key dot", r.dot, Some(t.seen[3])),
        ("Difference of two dots", r.dot_difference, Some(t.seen[4])),
        ("Past cents before the clip to [1,99]", r.cents_unclipped, None),
        ("Cent-weighted pair sum before striking two digits", r.value_mix, None),
        ("Gate product before striking one digit", r.gate_product, None),
        ("Output projection row total", r.out_raw, Some(t.seen[1])),
        ("Rounded correction", r.out_struck, None),
        ("Residual before DecNorm", r.residual, Some(t.seen[5])),
        ("Group magnitude sum", r.group_sum, Some(t.seen[6])),
        ("Places struck by DecNorm", r.places as i64, t.places.iter().rposition(|&n| n > 0).map(|v| v as i64)),
        ("Column foot of an eight-row input band", r.in_foot, None),
        ("Column foot of an eight-row output band", r.out_foot, None),
        ("Either side of the clerk's check, input band", r.in_check, None),
        ("Either side of the clerk's check, output band", r.out_check, None),
        ("Classifier row total", head, Some(t.seen[2])),
        ("Biased logit, for any 16-bit bias", logit, Some(t.seen[7])),
        ("Quarter-square card address / entry", 198, None),
    ] {
        println!("| {name} | {bound} | {} |", seen.map_or("".into(), |v| v.to_string()));
    }
    let groups: u64 = t.places.iter().sum();
    let hist: Vec<_> = t.places.iter().enumerate().map(|(e, n)| format!("{e} places {n}")).collect();
    println!("\nDecNorm groups by places struck, of {groups}: {}.\n", hist.join(", "));
    println!("## Samples from the integer worksheets\n\nEach decode starts from BOS alone and stops at EOS or after 200 tokens. ↵ is a newline.\n");
    let decode = |first: usize, heat: Option<u64>| -> Result<(), String> {
        let mut state = State::default();
        let mut rng = Rng(heat.unwrap_or(0));
        let (mut next, mut out) = (1, vec![]);
        while out.len() < 200 && next != 2 {
            let z = cents(desk.step(&mut state, next, &mut Ledger::default(), |_, a| Ok(a.to_vec()))?);
            next = match heat {
                Some(_) => draw(&probabilities(&z, 0.8), &mut rng),
                None if out.is_empty() => top5(&z)[first],
                None => top5(&z)[0],
            };
            out.push(next);
        }
        let end = match (next == 2, looping(&out)) {
            (true, _) => format!("Ends with EOS after {} tokens.", out.len()),
            (_, Some((at, period))) => format!("Reaches 200 tokens. From token {at} it repeats with period {period}."),
            _ => "Reaches 200 tokens without settling into a repetition.".into(),
        };
        println!("> {}\n\n{end}\n", decoded(tok, 1, &out));
        Ok(())
    };
    for first in 0..3 {
        println!("Greedy, first token of rank {}.\n", first + 1);
        decode(first, None)?;
    }
    for seed in 1..=3 {
        println!("Temperature 0.8, SplitMix64 seed {seed}.\n");
        decode(0, Some(seed))?;
    }
    Ok(())
}
fn run_student(args: &Args, tok: &Tokenizer) -> Result<(), String> {
    let data: Corpus = serde_json::from_slice(&fs::read(&args.corpus).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    validate(&data)?;
    let counts = Counts::new(&data);
    if matches!(args.mode, Mode::Train) {
        train(args, &data, &counts)
    } else {
        measure(args, tok, &data, &counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn checkpoint() -> HandModel {
        HandModel::load(
            serde_json::from_str(include_str!("../../examples/hand_stories_model.json")).unwrap(),
        )
        .unwrap()
    }
    #[test]
    fn cached_teacher_matches_repository_reference() {
        use femtosecond::model::ModelConfig;
        let c = ModelConfig {
            dim: 8,
            hidden_dim: 15,
            n_layers: 2,
            n_heads: 2,
            n_kv_heads: 1,
            vocab_size: V,
            seq_len: 12,
            shared_weights: true,
        };
        let mut rng = Rng(900);
        let mut vals = |n| {
            (0..n)
                .map(|_| (rng.unit() - 0.5) * 0.2)
                .collect::<Vec<f32>>()
        };
        let (d, h, l, k) = (c.dim, c.hidden_dim, c.n_layers, c.kv_dim());
        let w = Fp32Weights {
            cfg: c,
            tok_emb: vals(V * d),
            rms_att: vec![1.; l * d],
            wq: vals(l * d * d),
            wk: vals(l * k * d),
            wv: vals(l * k * d),
            wo: vals(l * d * d),
            rms_ffn: vec![1.; l * d],
            w1: vals(l * d * h),
            w2: vals(l * d * h),
            w3: vals(l * d * h),
            rms_final: vec![1.; d],
            freq_real: vals(c.seq_len * c.head_size() / 2),
            freq_imag: vals(c.seq_len * c.head_size() / 2),
            wcls: None,
        };
        let lanes = (0..2)
            .map(|_| TeacherLane {
                rng: Rng(1),
                story: vec![1],
                stories: vec![],
                tokens: 0,
            })
            .collect();
        let mut b = TeacherBatch {
            w: &w,
            limit: STORY_LIMIT,
            lanes,
            keys: vec![0.; l * 2 * STORY_LIMIT * k],
            values: vec![0.; l * 2 * STORY_LIMIT * k],
        };
        for t in 0..8 {
            let z = b.step();
            for (i, lane) in b.lanes.iter_mut().enumerate() {
                let (reference, _) = w.forward_fp32(&lane.story);
                for (u, v) in z[i * V..(i + 1) * V].iter().zip(reference) {
                    assert!((u - v).abs() < 1e-5);
                }
                lane.story.push(280 + i + t);
                if i == 0 && t == 3 {
                    lane.story = vec![1];
                }
            }
        }
    }
    #[test]
    fn hard_training_path_matches_all_worksheet_logits() {
        let model = checkpoint();
        let n = Net::from_model(&model);
        let desk = Desk::new(&model, [9; 32]);
        let ids = [
            1, 412, 319, 270, 420, 413, 411, 338, 397, 335, 401, 301, 337, 410, 13, 499, 423,
        ];
        let mut state = State::default();
        let (_, _, logits) = forward(&n, &ids, true);
        for (&id, row) in ids.iter().zip(logits.chunks_exact(V)) {
            let h = desk
                .step(
                    &mut state,
                    id,
                    &mut Ledger::default(),
                    |_, a| Ok(a.to_vec()),
                )
                .unwrap();
            for (z, f) in h.iter().zip(row) {
                assert_eq!(*z, (*f * 100.).round() as i32);
            }
        }
    }
    /// A two-layer member with two and three taps, unequal lags and penalties.
    fn several_taps() -> HandModel {
        use hand::Tap;
        let shape = Shape {
            dim: 24,
            a: 8,
            f: 16,
            shifted: 5,
            layers: vec![
                vec![Tap { lag: 1, penalty: 0 }, Tap { lag: 3, penalty: 2 }],
                vec![
                    Tap { lag: 2, penalty: 0 },
                    Tap { lag: 1, penalty: -3 },
                    Tap { lag: 4, penalty: 1 },
                ],
            ],
        };
        let mut rng = Rng(5);
        let matrices = shape
            .matrix_dims()
            .iter()
            .enumerate()
            .map(|(i, (r, c))| {
                // Sparse output projections keep most groups below the first threshold.
                let zero = if i % 2 == 1 { 0.8 } else { 0.4 };
                (0..r * c)
                    .map(|_| {
                        if rng.unit() < zero {
                            '0'
                        } else if rng.unit() < 0.5 {
                            '+'
                        } else {
                            '-'
                        }
                    })
                    .collect()
            })
            .collect();
        let p = PackedModel {
            version: 1,
            embeddings: (0..V * 24).map(|_| (rng.next() % 61) as i8 - 30).collect(),
            bias: (0..V).map(|_| (rng.next() % 401) as i16 - 200).collect(),
            matrices,
        };
        HandModel::load_shaped(shape, p).unwrap()
    }
    #[test]
    fn several_taps_match_worksheets_and_differentiate() {
        let model = several_taps();
        let mut n = Net::from_model(&model);
        let desk = Desk::new(&model, [9; 32]);
        let ids = [1, 412, 319, 270, 420, 413, 411, 338, 397, 335, 401, 301, 337];
        let mut state = State::default();
        let (_, _, logits) = forward(&n, &ids, true);
        for (&id, row) in ids.iter().zip(logits.chunks_exact(V)) {
            let h = desk
                .step(&mut state, id, &mut Ledger::default(), |_, a| Ok(a.to_vec()))
                .unwrap();
            for (z, f) in h.iter().zip(row) {
                assert_eq!(*z, (*f * 100.).round() as i32);
            }
        }
        let mut g = Net::zeros(&n.shape);
        backward(&n, &ids, false, &mut g);
        let objective = |n: &Net| {
            let (_, _, z) = forward(n, &ids[..ids.len() - 1], false);
            z.chunks_exact(V)
                .zip(&ids[1..])
                .map(|(r, &y)| nll(r, y) as f64)
                .sum::<f64>()
        };
        // Both matrices of both layers: every tap's route, query, key and value carry gradient.
        for k in 0..4 {
            let mut order: Vec<_> = (0..g.w[k].len()).collect();
            order.sort_by(|&i, &j| g.w[k][j].abs().total_cmp(&g.w[k][i].abs()));
            for &i in &order[..6] {
                let analytic = g.w[k][i];
                n.w[k][i] += 0.002;
                let plus = objective(&n);
                n.w[k][i] -= 0.004;
                let minus = objective(&n);
                n.w[k][i] += 0.002;
                let numeric = ((plus - minus) / 0.004) as f32;
                assert!(
                    (numeric - analytic).abs() < 0.025 + analytic.abs() * 0.06,
                    "matrix {k} slot {i} numeric {numeric}, analytic {analytic}"
                );
            }
        }
    }
    #[test]
    fn pair_table_encoder_matches_the_library_encoder() {
        // A synthetic vocabulary in the tokenizer's layout: reserved ids, bytes, then pieces.
        let mut vocab: Vec<String> = ["<unk>", "<s>", "</s>"].map(String::from).to_vec();
        vocab.extend((0..256).map(|b| format!("<0x{b:02X}>")));
        let pieces = [
            " ", "a", "b", "c", "d", "e", ".", "ab", " a", "bc", " ab", "abc", "cd", " abc", "de", "e.",
        ];
        vocab.extend(pieces.map(String::from));
        let mut rng = Rng(3);
        let mut scores: Vec<f32> = (0..vocab.len()).map(|_| -(rng.unit() * 8.).floor()).collect();
        while vocab.len() < V {
            vocab.push(format!("<pad{}>", vocab.len()));
            scores.push(0.);
        }
        let tok = Tokenizer { vocab, scores };
        let merger = Merger::new(&tok);
        for text in ["abc de. ab cd e.", "a", "ddd abcabc. e.e.", " ab  abcde"] {
            let wide: Vec<usize> = merger.encode(text).into_iter().map(usize::from).collect();
            assert_eq!(wide, tok.encode(&format!(" {text}"), true).unwrap());
            assert!(wide.len() < text.len() + 2);
        }
        // Characters outside the vocabulary become their bytes, offset past the reserved ids.
        assert_eq!(merger.encode("\né")[2..], [10 + 3, 0xC3 + 3, 0xA9 + 3]);
        assert_eq!(looping(&[7, 1, 2, 3, 1, 2, 3, 1, 2, 3]), Some((1, 3)));
        assert_eq!(looping(&[1, 2, 3, 1, 2, 3, 1, 2]), None);
    }
    #[test]
    fn differentiates_through_delayed_routes_and_attention() {
        let mut n = Net::from_model(&checkpoint());
        // Stay inside smooth pieces and perturb a shared direction to avoid
        // cancellation when differencing the vocabulary log partition in f32.
        let ids = [1, 412, 319, 270, 420, 413, 411, 338, 397, 335, 401, 301];
        let mut g = Net::zeros(&n.shape);
        backward(&n, &ids, false, &mut g);
        let objective = |n: &Net| {
            let (_, _, z) = forward(n, &ids[..ids.len() - 1], false);
            z.chunks_exact(V)
                .zip(&ids[1..])
                .map(|(r, &y)| nll(r, y) as f64)
                .sum::<f64>()
        };
        for k in [0, 3, 6, 8] {
            let epsilon = 0.002;
            let i = g.w[k]
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .unwrap()
                .0;

            let analytic = g.w[k][i];
            n.w[k][i] += epsilon;
            let plus = objective(&n);
            n.w[k][i] -= 2. * epsilon;
            let minus = objective(&n);
            n.w[k][i] += epsilon;
            let numeric = ((plus - minus) / 0.004) as f32;
            assert!(
                (numeric - analytic).abs() < 0.025 + analytic.abs() * 0.06,
                "matrix {k} numeric {numeric}, analytic {analytic}"
            );
        }
    }
}
