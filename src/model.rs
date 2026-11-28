//! Llama-2 Transformer loader, BPE tokenizer, exact milli-unit (`S = 1000`)
//! decimal fixed-point reference execution, FP32 reference execution, and
//! power-of-two-aligned multilinear arena packing for `com(W)` and `com(tau)`.

use ark_ff::PrimeField;
use std::fs;
use std::path::Path;

#[inline]
pub fn i64_to_field<F: PrimeField>(v: i64) -> F {
    if v >= 0 {
        F::from(v as u64)
    } else {
        -F::from(v.unsigned_abs())
    }
}

pub const SCALE: i64 = 1000;
pub const SCALE_SQ: i64 = 1_000_000;
pub const EXP_SCALE: i64 = 10_000;

#[inline]
pub fn div_round_euclid(z: i64, denom: i64) -> (i64, i64) {
    debug_assert!(denom > 0);
    let shifted = z + (denom / 2);
    let q = shifted.div_euclid(denom);
    let r = shifted.rem_euclid(denom);
    (q, r)
}

#[inline]
pub fn div_round_i128(z: i128, denom: i128) -> (i64, i64) {
    debug_assert!(denom > 0);
    let shifted = z + (denom / 2);
    let q = shifted.div_euclid(denom);
    let r = shifted.rem_euclid(denom);
    (q as i64, r as i64)
}

#[inline]
pub fn isqrt_u128(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros() + 1) / 2);
    loop {
        let nx = (x + n / x) / 2;
        if nx >= x {
            return x;
        }
        x = nx;
    }
}

/// Public 200-entry base-100 exponential postcard tables:
/// `T_hi[u] = round(10_000 * exp(-0.1 * u))` (`u in 0..100`),
/// `T_lo[v] = round(10_000 * exp(-0.001 * v))` (`v in 0..100`).
#[derive(Clone, Debug)]
pub struct ExpPostcard {
    pub t_hi: [i64; 100],
    pub t_lo: [i64; 100],
}

impl Default for ExpPostcard {
    fn default() -> Self {
        Self::new()
    }
}

impl ExpPostcard {
    pub fn new() -> Self {
        let mut t_hi = [0i64; 100];
        let mut t_lo = [0i64; 100];
        for u in 0..100 {
            t_hi[u] = (10_000.0 * (-0.1 * (u as f64)).exp()).round() as i64;
        }
        for v in 0..100 {
            t_lo[v] = (10_000.0 * (-0.001 * (v as f64)).exp()).round() as i64;
        }
        Self { t_hi, t_lo }
    }

    /// Evaluate `E(delta) = round_postcard(10_000 * exp(-delta / 1000))` for `delta >= 0`.
    /// Returns `(clipped, u, v, e_val, rem_10000)` such that:
    /// - if `delta >= 10_000`: `clipped = true`, `u = 0, v = 0, e_val = 0, rem_10000 = 0`;
    /// - if `0 <= delta < 10_000`: `clipped = false`, `delta = 100 * u + v`, and
    ///   `t_hi[u] * t_lo[v] + 5000 = 10_000 * e_val + rem_10000` with `rem_10000 in 0..10_000`.
    #[inline]
    pub fn eval_neg_milli(&self, delta: i64) -> (bool, usize, usize, i64, i64) {
        assert!(delta >= 0);
        if delta >= 10_000 {
            return (true, 0, 0, 0, 0);
        }
        let u = (delta / 100) as usize;
        let v = (delta % 100) as usize;
        let prod = self.t_hi[u] * self.t_lo[v];
        let (e_val, rem) = div_round_euclid(prod, EXP_SCALE);
        (false, u, v, e_val, rem)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelConfig {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    pub seq_len: usize,
    pub shared_weights: bool,
}

impl ModelConfig {
    pub fn head_size(&self) -> usize {
        self.dim / self.n_heads
    }
    pub fn kv_dim(&self) -> usize {
        (self.dim * self.n_kv_heads) / self.n_heads
    }
    pub fn kv_mul(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }
    pub fn attn_scale_kappa(&self) -> i64 {
        ((SCALE as f64) / (self.head_size() as f64).sqrt()).round() as i64
    }
    pub fn rms_eps_int(&self) -> u128 {
        std::cmp::max(
            1,
            ((self.dim as f64) * ((SCALE_SQ as f64)) * 1e-5).round() as u128,
        )
    }
    pub fn rms_numerator(&self) -> u128 {
        (self.dim as u128) * ((SCALE as u128).pow(4))
    }
}

pub struct Fp32Weights {
    pub cfg: ModelConfig,
    pub tok_emb: Vec<f32>,
    pub rms_att: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub rms_ffn: Vec<f32>,
    pub w1: Vec<f32>,
    pub w2: Vec<f32>,
    pub w3: Vec<f32>,
    pub rms_final: Vec<f32>,
    pub freq_real: Vec<f32>,
    pub freq_imag: Vec<f32>,
    pub wcls: Option<Vec<f32>>,
}

#[derive(Clone)]
pub struct QuantizedWeights {
    pub cfg: ModelConfig,
    pub tok_emb: Vec<i64>,
    pub rms_att: Vec<i64>,
    pub wq: Vec<i64>,
    pub wk: Vec<i64>,
    pub wv: Vec<i64>,
    pub wo: Vec<i64>,
    pub rms_ffn: Vec<i64>,
    pub w1: Vec<i64>,
    pub w2: Vec<i64>,
    pub w3: Vec<i64>,
    pub rms_final: Vec<i64>,
    pub freq_real: Vec<i64>,
    pub freq_imag: Vec<i64>,
    pub wcls: Option<Vec<i64>>,
}

impl QuantizedWeights {
    pub fn cls_weights(&self) -> &[i64] {
        self.wcls.as_deref().unwrap_or(&self.tok_emb)
    }
}

fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn read_f32_le(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

impl Fp32Weights {
    pub fn load_llama2c_bin(path: &Path) -> Result<Self, String> {
        let raw = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
        if raw.len() < 28 {
            return Err("checkpoint shorter than 28-byte llama2.c header".into());
        }
        let dim = read_i32_le(&raw, 0) as usize;
        let hidden_dim = read_i32_le(&raw, 4) as usize;
        let n_layers = read_i32_le(&raw, 8) as usize;
        let n_heads = read_i32_le(&raw, 12) as usize;
        let n_kv_heads = read_i32_le(&raw, 16) as usize;
        let raw_vocab = read_i32_le(&raw, 20);
        let shared_weights = raw_vocab > 0;
        let vocab_size = raw_vocab.unsigned_abs() as usize;
        let seq_len = read_i32_le(&raw, 24) as usize;

        let cfg = ModelConfig {
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            vocab_size,
            seq_len,
            shared_weights,
        };
        let head_size = cfg.head_size();
        let kv_dim = cfg.kv_dim();

        let n_floats = (raw.len() - 28) / 4;
        let mut fl = Vec::with_capacity(n_floats);
        for i in 0..n_floats {
            fl.push(read_f32_le(&raw, 28 + 4 * i));
        }

        let mut idx = 0usize;
        let mut take = |count: usize| -> Result<Vec<f32>, String> {
            if idx + count > fl.len() {
                return Err(format!(
                    "checkpoint truncated at float {} + {} > {}",
                    idx,
                    count,
                    fl.len()
                ));
            }
            let v = fl[idx..idx + count].to_vec();
            idx += count;
            Ok(v)
        };

        let tok_emb = take(vocab_size * dim)?;
        let rms_att = take(n_layers * dim)?;
        let wq = take(n_layers * dim * dim)?;
        let wk = take(n_layers * kv_dim * dim)?;
        let wv = take(n_layers * kv_dim * dim)?;
        let wo = take(n_layers * dim * dim)?;
        let rms_ffn = take(n_layers * dim)?;
        let w1 = take(n_layers * hidden_dim * dim)?;
        let w2 = take(n_layers * dim * hidden_dim)?;
        let w3 = take(n_layers * hidden_dim * dim)?;
        let rms_final = take(dim)?;
        let freq_real = take(seq_len * (head_size / 2))?;
        let freq_imag = take(seq_len * (head_size / 2))?;
        let wcls = if shared_weights {
            None
        } else {
            Some(take(vocab_size * dim)?)
        };

        if idx != fl.len() {
            return Err(format!("unread trailing floats: {} != {}", idx, fl.len()));
        }

        Ok(Self {
            cfg,
            tok_emb,
            rms_att,
            wq,
            wk,
            wv,
            wo,
            rms_ffn,
            w1,
            w2,
            w3,
            rms_final,
            freq_real,
            freq_imag,
            wcls,
        })
    }

    pub fn quantize_milli(&self) -> QuantizedWeights {
        let q = |xs: &[f32]| -> Vec<i64> {
            xs.iter()
                .map(|&v| (v * (SCALE as f32)).round() as i64)
                .collect()
        };
        QuantizedWeights {
            cfg: self.cfg,
            tok_emb: q(&self.tok_emb),
            rms_att: q(&self.rms_att),
            wq: q(&self.wq),
            wk: q(&self.wk),
            wv: q(&self.wv),
            wo: q(&self.wo),
            rms_ffn: q(&self.rms_ffn),
            w1: q(&self.w1),
            w2: q(&self.w2),
            w3: q(&self.w3),
            rms_final: q(&self.rms_final),
            freq_real: q(&self.freq_real),
            freq_imag: q(&self.freq_imag),
            wcls: self.wcls.as_ref().map(|v| q(v)),
        }
    }

    /// Reference FP32 forward pass returning final-position logits (`len = vocab_size`)
    /// and all-position top-1 token IDs (`len = T`).
    pub fn forward_fp32(&self, tokens: &[usize]) -> (Vec<f32>, Vec<usize>) {
        let c = &self.cfg;
        let t_len = tokens.len();
        let dim = c.dim;
        let kv_dim = c.kv_dim();
        let head_size = c.head_size();
        let kv_mul = c.kv_mul();
        let hidden = c.hidden_dim;

        let mut x = vec![0.0f32; t_len * dim];
        for (t, &tok) in tokens.iter().enumerate() {
            x[t * dim..(t + 1) * dim].copy_from_slice(&self.tok_emb[tok * dim..(tok + 1) * dim]);
        }

        let rms = |inp: &[f32], g: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; inp.len()];
            for t in 0..t_len {
                let ss = inp[t * dim..(t + 1) * dim]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
                    / (dim as f32)
                    + 1e-5;
                let inv = 1.0 / ss.sqrt();
                for i in 0..dim {
                    out[t * dim + i] = inp[t * dim + i] * inv * g[i];
                }
            }
            out
        };

        let mm = |inp: &[f32], w: &[f32], in_d: usize, out_d: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; t_len * out_d];
            for t in 0..t_len {
                for o in 0..out_d {
                    let mut acc = 0.0f32;
                    for k in 0..in_d {
                        acc += inp[t * in_d + k] * w[o * in_d + k];
                    }
                    out[t * out_d + o] = acc;
                }
            }
            out
        };

        for l in 0..c.n_layers {
            let xb = rms(&x, &self.rms_att[l * dim..(l + 1) * dim]);
            let mut q = mm(&xb, &self.wq[l * dim * dim..(l + 1) * dim * dim], dim, dim);
            let mut k = mm(
                &xb,
                &self.wk[l * kv_dim * dim..(l + 1) * kv_dim * dim],
                dim,
                kv_dim,
            );
            let v = mm(
                &xb,
                &self.wv[l * kv_dim * dim..(l + 1) * kv_dim * dim],
                dim,
                kv_dim,
            );
            for t in 0..t_len {
                for h in 0..c.n_heads {
                    for m in 0..(head_size / 2) {
                        let cr = self.freq_real[t * (head_size / 2) + m];
                        let ci = self.freq_imag[t * (head_size / 2) + m];
                        let q0 = q[t * dim + h * head_size + 2 * m];
                        let q1 = q[t * dim + h * head_size + 2 * m + 1];
                        q[t * dim + h * head_size + 2 * m] = q0 * cr - q1 * ci;
                        q[t * dim + h * head_size + 2 * m + 1] = q0 * ci + q1 * cr;
                    }
                }
                for h in 0..c.n_kv_heads {
                    for m in 0..(head_size / 2) {
                        let cr = self.freq_real[t * (head_size / 2) + m];
                        let ci = self.freq_imag[t * (head_size / 2) + m];
                        let k0 = k[t * kv_dim + h * head_size + 2 * m];
                        let k1 = k[t * kv_dim + h * head_size + 2 * m + 1];
                        k[t * kv_dim + h * head_size + 2 * m] = k0 * cr - k1 * ci;
                        k[t * kv_dim + h * head_size + 2 * m + 1] = k0 * ci + k1 * cr;
                    }
                }
            }
            let mut att_out = vec![0.0f32; t_len * dim];
            for h in 0..c.n_heads {
                let kvh = h / kv_mul;
                for t in 0..t_len {
                    let mut sc = vec![0.0f32; t + 1];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..=t {
                        let mut d = 0.0f32;
                        for r in 0..head_size {
                            d += q[t * dim + h * head_size + r]
                                * k[j * kv_dim + kvh * head_size + r];
                        }
                        sc[j] = d / (head_size as f32).sqrt();
                        if sc[j] > mx {
                            mx = sc[j];
                        }
                    }
                    let mut esum = 0.0f32;
                    for j in 0..=t {
                        sc[j] = (sc[j] - mx).exp();
                        esum += sc[j];
                    }
                    for j in 0..=t {
                        sc[j] /= esum;
                    }
                    for r in 0..head_size {
                        let mut acc = 0.0f32;
                        for j in 0..=t {
                            acc += sc[j] * v[j * kv_dim + kvh * head_size + r];
                        }
                        att_out[t * dim + h * head_size + r] = acc;
                    }
                }
            }
            let xo = mm(&att_out, &self.wo[l * dim * dim..(l + 1) * dim * dim], dim, dim);
            for i in 0..x.len() {
                x[i] += xo[i];
            }
            let xb2 = rms(&x, &self.rms_ffn[l * dim..(l + 1) * dim]);
            let hb = mm(
                &xb2,
                &self.w1[l * hidden * dim..(l + 1) * hidden * dim],
                dim,
                hidden,
            );
            let hb2 = mm(
                &xb2,
                &self.w3[l * hidden * dim..(l + 1) * hidden * dim],
                dim,
                hidden,
            );
            let mut gated = vec![0.0f32; hb.len()];
            for i in 0..hb.len() {
                let silu = hb[i] / (1.0 + (-hb[i]).exp());
                gated[i] = silu * hb2[i];
            }
            let x2 = mm(
                &gated,
                &self.w2[l * dim * hidden..(l + 1) * dim * hidden],
                hidden,
                dim,
            );
            for i in 0..x.len() {
                x[i] += x2[i];
            }
        }
        let xf = rms(&x, &self.rms_final);
        let cls = self.wcls.as_deref().unwrap_or(&self.tok_emb);
        let all_logits = mm(&xf, cls, dim, c.vocab_size);
        let mut top1 = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let row = &all_logits[t * c.vocab_size..(t + 1) * c.vocab_size];
            let best = (0..c.vocab_size)
                .max_by(|&a, &b| row[a].partial_cmp(&row[b]).unwrap())
                .unwrap();
            top1.push(best);
        }
        let last_logits = all_logits[(t_len - 1) * c.vocab_size..t_len * c.vocab_size].to_vec();
        (last_logits, top1)
    }
}

pub struct Tokenizer {
    pub vocab: Vec<String>,
    pub scores: Vec<f32>,
}

impl Tokenizer {
    pub fn load_llama2c(path: &Path, vocab_size: usize) -> Result<Self, String> {
        let b = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
        let mut off = 4usize;
        let mut vocab = Vec::with_capacity(vocab_size);
        let mut scores = Vec::with_capacity(vocab_size);
        for _ in 0..vocab_size {
            if off + 8 > b.len() {
                return Err("truncated tokenizer header".into());
            }
            let sc = read_f32_le(&b, off);
            let slen = read_i32_le(&b, off + 4) as usize;
            off += 8;
            if off + slen > b.len() {
                return Err("truncated tokenizer entry".into());
            }
            let s = String::from_utf8_lossy(&b[off..off + slen]).into_owned();
            off += slen;
            vocab.push(s);
            scores.push(sc);
        }
        Ok(Self { vocab, scores })
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<usize>, String> {
        let mut toks = Vec::new();
        if add_bos {
            toks.push(1usize);
        }
        for ch in text.chars() {
            let s = ch.to_string();
            let id = self
                .vocab
                .iter()
                .position(|v| v == &s)
                .ok_or_else(|| format!("unknown char token {:?}", s))?;
            toks.push(id);
        }
        loop {
            let mut best_sc = -1e10f32;
            let mut best_id = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..toks.len().saturating_sub(1) {
                let merged = format!("{}{}", self.vocab[toks[i]], self.vocab[toks[i + 1]]);
                if let Some(id) = self.vocab.iter().position(|v| v == &merged) {
                    if self.scores[id] > best_sc {
                        best_sc = self.scores[id];
                        best_id = id;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            toks[best_idx] = best_id;
            toks.remove(best_idx + 1);
        }
        Ok(toks)
    }

    pub fn decode_token(&self, prev_tok: usize, tok: usize) -> &str {
        let piece = self.vocab[tok].as_str();
        if prev_tok == 1 && piece.starts_with(' ') {
            &piece[1..]
        } else {
            piece
        }
    }
}

/// Power-of-two-aligned sub-slice handle inside a packed multilinear polynomial vector.
/// Because `offset` is a multiple of `2^log2_len`, the multilinear extension of this
/// sub-slice at `local_point` (`len = log2_len`) is identically equal to the multilinear
/// extension of the whole arena at `[local_point..., prefix_bits...]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArenaSlice {
    pub offset: usize,
    pub log2_len: u32,
    pub total_log2: u32,
}

impl ArenaSlice {
    pub fn len(&self) -> usize {
        1usize << self.log2_len
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    /// Lift a `log2_len`-variate evaluation point on this sub-slice to a `total_log2`-variate
    /// evaluation point on the enclosing arena polynomial (LSB-first index bits, matching
    /// `provekit-whir`'s `MultilinearExtension` convention).
    pub fn lift_point<F: PrimeField>(&self, local_point: &[F]) -> Vec<F> {
        assert_eq!(local_point.len(), self.log2_len as usize);
        let mut full = Vec::with_capacity(self.total_log2 as usize);
        full.extend_from_slice(local_point);
        let slot = self.offset >> self.log2_len;
        let high_bits = self.total_log2 - self.log2_len;
        for b in 0..high_bits {
            let bit = (slot >> b) & 1;
            full.push(if bit == 1 { F::ONE } else { F::ZERO });
        }
        full
    }
}

/// Builder that packs variable-size power-of-two tensors into a single aligned `Vec<F>`.
pub struct PowerOfTwoArena<F: PrimeField> {
    pending: Vec<(usize, u32, Vec<F>)>,
}

impl<F: PrimeField> Default for PowerOfTwoArena<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: PrimeField> PowerOfTwoArena<F> {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Register a power-of-two tensor (`vals.len() == 2^k`) and receive its reservation index.
    pub fn push(&mut self, vals: Vec<F>) -> usize {
        assert!(vals.len().is_power_of_two() && !vals.is_empty());
        let k = vals.len().trailing_zeros();
        let id = self.pending.len();
        self.pending.push((id, k, vals));
        id
    }

    /// Finalize into `(arena_evals, slices_by_id)` sorted largest-first so zero alignment
    /// holes occur between slices.
    pub fn finalize(mut self) -> (Vec<F>, Vec<ArenaSlice>) {
        assert!(!self.pending.is_empty());
        // Sort descending by log2_len, preserving id order on ties.
        self.pending.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let total_elems: usize = self.pending.iter().map(|(_, _, v)| v.len()).sum();
        let cap = total_elems.next_power_of_two();
        let total_log2 = cap.trailing_zeros();

        let mut buf = Vec::with_capacity(cap);
        let mut slices = vec![
            ArenaSlice {
                offset: 0,
                log2_len: 0,
                total_log2,
            };
            self.pending.len()
        ];

        for (id, k, vals) in self.pending {
            let offset = buf.len();
            debug_assert_eq!(offset & ((1usize << k) - 1), 0);
            buf.extend_from_slice(&vals);
            slices[id] = ArenaSlice {
                offset,
                log2_len: k,
                total_log2,
            };
        }
        buf.resize(cap, F::ZERO);
        (buf, slices)
    }
}

/// Pad a row-major `rows x cols` integer matrix (`i64`) into a `(rows_pad x cols_pad)`
/// `Vec<F>` where `rows_pad = rows.next_power_of_two()` and `cols_pad = cols.next_power_of_two()`.
pub fn pad_matrix_i64_to_field<F: PrimeField>(
    mat: &[i64],
    rows: usize,
    cols: usize,
) -> (Vec<F>, usize, usize) {
    assert_eq!(mat.len(), rows * cols);
    let rp = rows.next_power_of_two().max(1);
    let cp = cols.next_power_of_two().max(1);
    let mut out = vec![F::ZERO; rp * cp];
    for i in 0..rows {
        for j in 0..cols {
            out[i * cp + j] = i64_to_field(mat[i * cols + j]);
        }
    }
    (out, rp, cp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sumcheck::eval_mle;
    use whir::algebra::fields::Field128;

    #[test]
    fn arena_slice_lifting_exact() {
        let mut arena = PowerOfTwoArena::<Field128>::new();
        let a: Vec<Field128> = (0..4).map(|i| i64_to_field(i * 11 + 3)).collect();
        let b: Vec<Field128> = (0..16).map(|i| i64_to_field(-i * 7 + 50)).collect();
        let c: Vec<Field128> = (0..8).map(|i| i64_to_field(i * i + 1)).collect();

        let id_a = arena.push(a.clone());
        let id_b = arena.push(b.clone());
        let id_c = arena.push(c.clone());
        let (buf, slices) = arena.finalize();

        let pt_a = vec![Field128::from(9u64), i64_to_field(-4)];
        let pt_b = vec![
            Field128::from(3u64),
            Field128::from(5u64),
            Field128::from(7u64),
            Field128::from(11u64),
        ];
        let pt_c = vec![i64_to_field(-2), Field128::from(13u64), Field128::from(19u64)];

        assert_eq!(eval_mle(&buf, &slices[id_a].lift_point(&pt_a)), eval_mle(&a, &pt_a));
        assert_eq!(eval_mle(&buf, &slices[id_b].lift_point(&pt_b)), eval_mle(&b, &pt_b));
        assert_eq!(eval_mle(&buf, &slices[id_c].lift_point(&pt_c)), eval_mle(&c, &pt_c));
    }
}
