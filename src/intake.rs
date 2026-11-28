//! Batch intake for a shared weight block, reusable integer sketches, and
//! commit-then-beacon public audits. All matrices here use worksheet (A B) order.

use crate::model::QuantizedWeights;
use crate::worksheet::{MatmulRequest, MatmulResponse, Stage, WorksheetId, BK, BM};
use sha2::Sha256;
use std::collections::{HashMap, HashSet};

type Check<T> = Result<T, &'static str>;

fn mac(acc: i128, x: i128, y: i128) -> Check<i128> {
    x.checked_mul(y)
        .and_then(|v| acc.checked_add(v))
        .ok_or("intake accumulator overflow")
}

pub struct BatchSheet<const R: usize, const K: usize, const C: usize> {
    pub b: [[i64; C]; K],
    pub z: [[i64; C]; R],
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct BatchResult {
    pub rejected: Vec<usize>,
    pub multiplications: u128,
}

/// After hand-in, draw independent uniform dice in 1..=1024, also on each retry.
/// A singleton costs only R*K*C: compare its product exactly.
pub fn blanch_batch<const R: usize, const K: usize, const C: usize>(
    a: &[[i64; K]; R],
    sheets: &[BatchSheet<R, K, C>],
    mut draw: impl FnMut() -> u16,
) -> Check<BatchResult> {
    if R == 0 || K == 0 || C == 0 || sheets.is_empty() {
        return Err("empty batch dimension");
    }
    let mut result = BatchResult::default();
    let mut todo = vec![(0, sheets.len())];
    while let Some((start, end)) = todo.pop() {
        let n = end - start;
        let mut b = [[0i128; C]; K];
        let mut z = [[0i128; C]; R];
        if n == 1 {
            b = sheets[start].b.map(|row| row.map(i128::from));
            z = sheets[start].z.map(|row| row.map(i128::from));
        } else {
            for sheet in &sheets[start..end] {
                let alpha = draw();
                if !(1..=1024).contains(&alpha) {
                    return Err("batch die out of range");
                }
                for (dst, src) in b
                    .iter_mut()
                    .flatten()
                    .zip(sheet.b.iter().flatten())
                    .chain(z.iter_mut().flatten().zip(sheet.z.iter().flatten()))
                {
                    *dst = mac(*dst, alpha.into(), (*src).into())?;
                }
            }
            result.multiplications += n as u128 * (K + R) as u128 * C as u128;
        }
        let mut failed = false;
        for i in 0..R {
            for j in 0..C {
                let mut product = 0;
                for u in 0..K {
                    product = mac(product, a[i][u].into(), b[u][j])?;
                }
                failed |= product != z[i][j];
            }
        }
        result.multiplications += R as u128 * K as u128 * C as u128;
        if failed {
            if n == 1 {
                result.rejected.push(start);
            } else {
                let mid = start + n / 2;
                todo.push((mid, end));
                todo.push((start, mid));
            }
        }
    }
    Ok(result)
}

/// Exact under independent sheet errors with detectable dirty batches (e.g.
/// one common strict error sign); upper bound for arbitrary error values.
pub fn blanch_expected_per_sheet(r: usize, k: usize, c: usize, m: usize, p_err: f64) -> f64 {
    assert!(r > 0 && k > 0 && c > 0 && m > 0 && (0.0..=1.0).contains(&p_err));
    let cost = |n: usize| {
        r as f64 * k as f64 * c as f64
            + if n == 1 {
                0.0
            } else {
                n as f64 * (r + k) as f64 * c as f64
            }
    };
    let mut total = cost(m);
    let mut nodes = vec![m];
    while let Some(n) = nodes.pop() {
        if n > 1 {
            let left = n / 2;
            let dirty = -(n as f64 * (-p_err).ln_1p()).exp_m1();
            total += dirty * (cost(left) + cost(n - left));
            nodes.extend([left, n - left]);
        }
    }
    total / m as f64
}

#[derive(Clone, PartialEq, Eq)]
pub struct SketchOpening<const R: usize> {
    pub u: [u16; R],
    pub salt: [u8; 32],
}

impl<const R: usize> SketchOpening<R> {
    pub fn commitment(&self) -> [u8; 32] {
        use sha2::Digest;
        let mut h = Sha256::new();
        for x in self.u {
            h.update(x.to_le_bytes());
        }
        h.update(self.salt);
        h.finalize().into()
    }
}

pub struct WeightSketch<const R: usize, const K: usize> {
    opening: SketchOpening<R>,
    s: [i128; K],
}

impl<const R: usize, const K: usize> WeightSketch<R, K> {
    pub fn prepare(a: &[[i64; K]; R], opening: SketchOpening<R>) -> Check<Self> {
        if R == 0 || K == 0 || !opening.u.iter().all(|x| (1..=1024).contains(x)) {
            return Err("invalid integer sketch");
        }
        let mut s = [0i128; K];
        for (&u, row) in opening.u.iter().zip(a) {
            for (total, &x) in s.iter_mut().zip(row) {
                *total = mac(*total, u.into(), x.into())?;
            }
        }
        Ok(Self { opening, s })
    }

    pub fn commitment(&self) -> [u8; 32] {
        self.opening.commitment()
    }
    /// Release only once every sheet for this epoch is frozen.
    pub fn opening(&self) -> &SketchOpening<R> {
        &self.opening
    }

    /// Clerk-private until the epoch closes. Compare to a public recomputation at reveal.
    pub fn projected_weights(&self) -> &[i128; K] {
        &self.s
    }

    pub fn verify<const C: usize>(&self, b: &[[i64; C]; K], z: &[[i64; C]; R]) -> Check<()> {
        if C == 0 {
            return Err("empty sketch response");
        }
        for j in 0..C {
            let mut lhs = 0;
            let mut rhs = 0;
            for (row, &s) in b.iter().zip(&self.s) {
                lhs = mac(lhs, s, row[j].into())?;
            }
            for (row, &u) in z.iter().zip(&self.opening.u) {
                rhs = mac(rhs, u.into(), row[j].into())?;
            }
            if lhs != rhs {
                return Err("weight sketch mismatch");
            }
        }
        Ok(())
    }
}

pub(crate) fn weight_tile(
    w: &[i64],
    rows: usize,
    cols: usize,
    tm: usize,
    tk: usize,
) -> [[i64; BK]; BM] {
    std::array::from_fn(|i| {
        std::array::from_fn(|u| {
            let (r, k) = (tm * BM + i, tk * BK + u);
            if r < rows && k < cols {
                w[r * cols + k]
            } else {
                0
            }
        })
    })
}

/// Publish this roster before accepting any submissions. Codes use n=0 because
/// all token columns of a weight block share one opening.
pub struct SketchManifest {
    pub model_commitment: [u8; 32],
    pub block_commitments: std::collections::BTreeMap<String, [u8; 32]>,
}

impl SketchManifest {
    /// Supply the block read from the authenticated model. Rebuilding the sketch
    /// once per revealed key lets an auditor reuse it across every logged return.
    pub fn reopen(
        &self,
        expected_model: &[u8; 32],
        mut id: WorksheetId,
        a: &[[i64; BK]; BM],
        opening: SketchOpening<BM>,
    ) -> Check<WeightSketch<BM, BK>> {
        id.tile_n = 0;
        if expected_model != &self.model_commitment
            || self.block_commitments.get(&id.code()) != Some(&opening.commitment())
        {
            return Err("opening or model differs from published roster");
        }
        WeightSketch::prepare(a, opening)
    }
}

/// One immutable checkpoint and one sketch per physical weight block per epoch.
/// Choose a fresh private random epoch key before workers receive assignments.
pub struct SketchedModel<'a> {
    pub(crate) weights: &'a QuantizedWeights,
    blocks: HashMap<(u16, Stage), Vec<WeightSketch<BM, BK>>>,
}

impl<'a> SketchedModel<'a> {
    pub fn prepare(weights: &'a QuantizedWeights, epoch_key: &[u8; 32]) -> Check<Self> {
        let cfg = weights.cfg;
        let mut blocks = HashMap::new();
        if cfg.n_layers > u16::MAX as usize
            || cfg.seq_len > u16::MAX as usize
            || [cfg.dim, cfg.kv_dim(), cfg.hidden_dim, cfg.vocab_size]
                .into_iter()
                .any(|d| d.div_ceil(BM) > u16::MAX as usize + 1)
        {
            return Err("worksheet coordinates exceed identifier range");
        }
        let mut register = |layer, stage, w: &[i64], rows: usize, cols: usize| -> Check<()> {
            let mut sketches = Vec::new();
            for tm in 0..rows.div_ceil(BM) {
                for tk in 0..cols.div_ceil(BK) {
                    let id = WorksheetId {
                        layer,
                        stage,
                        tile_m: tm as u16,
                        tile_k: tk as u16,
                        tile_n: 0,
                    };
                    let mut h = blake3::Hasher::new_keyed(epoch_key);
                    h.update(b"femtosecond.integer-sketch.v1");
                    h.update(id.code().as_bytes());
                    let mut stream = h.finalize_xof();
                    let u = std::array::from_fn(|_| {
                        let mut bytes = [0; 2];
                        stream.fill(&mut bytes);
                        1 + (u16::from_le_bytes(bytes) & 1023)
                    });
                    let mut salt = [0; 32];
                    stream.fill(&mut salt);
                    sketches.push(WeightSketch::prepare(
                        &weight_tile(w, rows, cols, tm, tk),
                        SketchOpening { u, salt },
                    )?);
                }
            }
            blocks.insert((layer, stage), sketches);
            Ok(())
        };
        let d = cfg.dim;
        let h = cfg.hidden_dim;
        let kv = cfg.kv_dim();
        for l in 0..cfg.n_layers {
            for (stage, w, rows, cols) in [
                (Stage::QProj, &weights.wq, d, d),
                (Stage::KProj, &weights.wk, kv, d),
                (Stage::VProj, &weights.wv, kv, d),
                (Stage::OProj, &weights.wo, d, d),
                (Stage::W1Proj, &weights.w1, h, d),
                (Stage::W3Proj, &weights.w3, h, d),
                (Stage::W2Proj, &weights.w2, d, h),
            ] {
                register(
                    l as u16,
                    stage,
                    &w[l * rows * cols..(l + 1) * rows * cols],
                    rows,
                    cols,
                )?;
            }
        }
        register(
            cfg.n_layers as u16,
            Stage::LogitsProj,
            weights.cls_weights(),
            cfg.vocab_size,
            d,
        )?;
        Ok(Self { weights, blocks })
    }

    /// Associate the block commitments with the public model commitment supplied
    /// by the run coordinator. Coordinates are in canonical sorted order.
    pub fn manifest(&self, model_commitment: [u8; 32]) -> SketchManifest {
        let mut block_commitments = std::collections::BTreeMap::new();
        for (&(layer, stage), blocks) in &self.blocks {
            let width = if stage == Stage::W2Proj {
                self.weights.cfg.hidden_dim
            } else {
                self.weights.cfg.dim
            };
            let slices = width.div_ceil(BK);
            for (n, sketch) in blocks.iter().enumerate() {
                let id = WorksheetId {
                    layer,
                    stage,
                    tile_m: (n / slices) as u16,
                    tile_k: (n % slices) as u16,
                    tile_n: 0,
                };
                block_commitments.insert(id.code(), sketch.commitment());
            }
        }
        SketchManifest {
            model_commitment,
            block_commitments,
        }
    }

    /// Block order within a projection is tile-row major, then reduction slice.
    pub fn projection(&self, layer: u16, stage: Stage) -> Option<&[WeightSketch<BM, BK>]> {
        self.blocks.get(&(layer, stage)).map(Vec::as_slice)
    }
}

fn leaf<const C: usize>(req: &MatmulRequest<C>, resp: &MatmulResponse<C>) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key("femtosecond board sheet v1");
    // The text codec is for humans. Bind the typed payload with fixed-width
    // integers, length-framed IDs, and the annotation as the terminal field.
    h.update(&(C as u64).to_le_bytes());
    for id in [req.id, resp.id] {
        let code = id.code();
        h.update(&(code.len() as u64).to_le_bytes());
        h.update(code.as_bytes());
    }
    for v in req
        .a
        .iter()
        .flatten()
        .chain(req.b.iter().flatten())
        .chain(&req.col_sums_a)
        .chain(&req.row_sums_b)
        .chain(resp.z.iter().flatten())
        .chain(&resp.worker_row_sums)
        .chain(&resp.worker_col_sums)
    {
        h.update(&v.to_le_bytes());
    }
    h.update(resp.annotation.as_bytes());
    *h.finalize().as_bytes()
}

/// Append-only Merkle mountain range. Publish receipts and the closing root
/// externally; the board cannot itself enforce beacon timing or prevent forks.
#[derive(Default)]
pub struct BulletinBoard {
    assignments: HashSet<WorksheetId>,
    peaks: Vec<Option<[u8; 32]>>,
    leaves: Vec<[u8; 32]>,
}

impl BulletinBoard {
    pub fn append<const C: usize>(
        &mut self,
        req: &MatmulRequest<C>,
        resp: &MatmulResponse<C>,
    ) -> Check<usize> {
        if req.id != resp.id || !self.assignments.insert(req.id) {
            return Err("wrong or duplicate assignment in this board");
        }
        let mut node = leaf(req, resp);
        let index = self.leaves.len();
        self.leaves.push(node);
        for peak in &mut self.peaks {
            if let Some(left) = peak.take() {
                let mut h = blake3::Hasher::new_derive_key("femtosecond board node v1");
                h.update(&left);
                h.update(&node);
                node = *h.finalize().as_bytes();
            } else {
                *peak = Some(node);
                return Ok(index);
            }
        }
        self.peaks.push(Some(node));
        Ok(index)
    }
    pub fn close(self, run_context: [u8; 32]) -> ClosedBoard {
        let mut h = blake3::Hasher::new_derive_key("femtosecond board root v1");
        h.update(&run_context);
        h.update(&(self.leaves.len() as u64).to_le_bytes());
        for peak in self.peaks.iter().rev().flatten() {
            h.update(peak);
        }
        ClosedBoard {
            root: *h.finalize().as_bytes(),
            leaves: self.leaves,
        }
    }
}

pub struct ClosedBoard {
    root: [u8; 32],
    leaves: Vec<[u8; 32]>,
}
impl ClosedBoard {
    pub fn root(&self) -> [u8; 32] {
        self.root
    }

    /// Replay against the *published* closing root and its predesignated future beacon.
    pub fn audit<const C: usize>(
        &self,
        published: &[u8; 32],
        beacon: &[u8; 32],
        index: usize,
        req: &MatmulRequest<C>,
        resp: &MatmulResponse<C>,
    ) -> Check<()> {
        if published != &self.root || self.leaves.get(index) != Some(&leaf(req, resp)) {
            return Err("sheet or board differs from public commitment");
        }
        crate::worksheet::check_matmul_marginals(req, resp)?;
        let mut h = blake3::Hasher::new_derive_key("femtosecond board freivalds64 v1");
        h.update(published);
        h.update(beacon);
        h.update(&(index as u64).to_le_bytes());
        let mut stream = h.finalize_xof();
        let v: [i128; C] = std::array::from_fn(|_| {
            let mut buf = [0; 8];
            stream.fill(&mut buf);
            u64::from_le_bytes(buf) as i128
        });
        let mut bv = [0; BK];
        for (value, row) in bv.iter_mut().zip(&req.b) {
            for (&b, &probe) in row.iter().zip(&v) {
                *value = mac(*value, b.into(), probe)?;
            }
        }
        for (a, z) in req.a.iter().zip(&resp.z) {
            let mut lhs = 0;
            let mut rhs = 0;
            for (&x, &y) in a.iter().zip(&bv) {
                lhs = mac(lhs, x.into(), y)?;
            }
            for (&x, &y) in z.iter().zip(&v) {
                rhs = mac(rhs, x.into(), y)?;
            }
            if lhs != rhs {
                return Err("public Freivalds mismatch");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worksheet::{execute_matmul_tile, BN};

    #[test]
    fn batch_cost_and_localization_follow_the_visited_tree() {
        let a = [[2, 3]];
        let mut sheets: Vec<_> = (0..7)
            .map(|i| BatchSheet {
                b: [[i, 0], [1, 1]],
                z: [[2 * i + 3, 3]],
            })
            .collect();
        let clean = blanch_batch(&a, &sheets, || 7).unwrap();
        let cost = |n: u128| 4 + if n == 1 { 0 } else { 6 * n };
        assert_eq!(clean.multiplications, cost(7));
        assert!(clean.rejected.is_empty());
        sheets[5].z[0][1] += 1;
        let bad = blanch_batch(&a, &sheets, || 7).unwrap();
        assert_eq!(bad.rejected, [5]);
        assert_eq!(
            bad.multiplications,
            cost(7) + cost(3) + cost(4) + 2 * cost(2) + 2 * cost(1)
        );

        // Enumerate every independent unit-error pattern, including multiple bad leaves.
        let p: f64 = 0.13;
        let mut expectation = 0.;
        sheets[5].z[0][1] -= 1;
        for mask in 0..128u32 {
            for (i, s) in sheets.iter_mut().enumerate() {
                s.z[0][1] = 3 + i64::from((mask >> i) & 1);
            }
            let bad = mask.count_ones() as i32;
            let result = blanch_batch(&a, &sheets, || 2).unwrap();
            expectation +=
                p.powi(bad) * (1. - p).powi(7 - bad) * result.multiplications as f64 / 7.;
        }
        assert!((expectation - blanch_expected_per_sheet(1, 2, 2, 7, p)).abs() < 1e-10);
    }

    #[test]
    fn committed_sketch_replays_at_both_widths() {
        let a = [[1, 3], [-1, 4]];
        let opening = SketchOpening {
            u: [17, 21],
            salt: [9; 32],
        };
        let sketch = WeightSketch::prepare(&a, opening.clone()).unwrap();
        let digest = sketch.commitment();
        assert_eq!(digest, opening.commitment());
        let mut different = opening.clone();
        different.salt[0] ^= 1;
        assert_ne!(digest, different.commitment());
        let replay = WeightSketch::prepare(&a, sketch.opening().clone()).unwrap();
        for s in [&sketch, &replay] {
            assert!(s.verify(&[[2], [3]], &[[11], [10]]).is_ok());
            assert!(s.verify(&[[2, 1], [3, 1]], &[[11, 4], [10, 3]]).is_ok());
            assert!(s.verify(&[[2], [3]], &[[12], [9]]).is_err());
        }
    }

    #[test]
    fn board_replays_committed_annotations_order_and_inputs() {
        let req = MatmulRequest::new(
            WorksheetId {
                layer: 0,
                stage: Stage::QProj,
                tile_m: 0,
                tile_k: 0,
                tile_n: 0,
            },
            [[2; BK]; BM],
            [[3; BN]; BK],
        );
        let resp = execute_matmul_tile(&req, "pencil");
        let mut forged = resp.clone();
        forged.z[0][0] += 1;
        forged.worker_col_sums[0] += 1;
        forged.worker_row_sums[0] += 1;
        let mut changed = resp.clone();
        changed.annotation.push('!');
        let mut b = BulletinBoard::default();
        b.append(&req, &resp).unwrap();
        assert!(b.append(&req, &changed).is_err());
        let mut second = req.clone();
        second.id.tile_n += 1;
        forged.id = second.id;
        b.append(&second, &forged).unwrap();
        let mut third = req.clone();
        third.id.tile_n += 2;
        let third_resp = execute_matmul_tile(&third, "abacus");
        b.append(&third, &third_resp).unwrap();
        let board = b.close([0; 32]);
        let root = board.root();
        let beacon = [55; 32];
        assert!(board.audit(&root, &beacon, 0, &req, &resp).is_ok());
        assert!(board.audit(&root, &beacon, 0, &req, &changed).is_err());
        assert!(board.audit(&root, &beacon, 1, &req, &resp).is_err());
        assert!(board.audit(&root, &beacon, 1, &second, &forged).is_err());
        let mut other = BulletinBoard::default();
        other.append(&second, &forged).unwrap();
        other.append(&req, &resp).unwrap();
        other.append(&third, &third_resp).unwrap();
        assert_ne!(root, other.close([0; 32]).root());
        assert!(board.audit(&[0; 32], &beacon, 0, &req, &resp).is_err());
        assert!(mac(i128::MAX, 1, 1).is_err());
    }
}
