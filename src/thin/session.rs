//! One complete session: the statement, the dice, the crowd's messages, the
//! verifier's reduction and the final scan of the printed book.
use super::engine::*;
use super::field::*;
use super::hand::*;
use crate::hand_model::{HandModel, DIM, LAYERS, MIX, P as PROJ, VOCAB};

/// No true logit exceeds this in magnitude (64 inputs of at most 99 plus a 16-bit bias).
pub const LOGIT_BOUND: i64 = 64 * 99 + 32_768;

#[derive(Clone, Debug, PartialEq)]
pub struct Statement {
    /// Token ids in order, beginning-of-story included.
    pub tokens: Vec<usize>,
    /// The positions whose 512 raw integer logits are claimed, ascending.
    pub positions: Vec<usize>,
    pub logits: Vec<Vec<i64>>,
}

pub fn nt_for(len: usize) -> usize {
    let mut nt = 0;
    while (1usize << nt) < len {
        nt += 1;
    }
    nt
}

/// Ten-sided dice. A base coin is six digits: the first die is rerolled while
/// it shows 7, 8 or 9, the next five are kept, giving a uniform integer in
/// 0..=699999. An extension coin is DEG base coins.
pub struct Dice {
    state: u64,
    pub rolls: u64,
    pub base_coins: u64,
}
impl Dice {
    pub fn seeded(seed: u64) -> Self {
        Dice { state: seed, rolls: 0, base_coins: 0 }
    }
    fn d10(&mut self) -> u32 {
        loop {
            self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let v = (z >> 32) as u32;
            // reject the top sliver so that the digit is exactly uniform
            if v < 4_294_967_290 {
                self.rolls += 1;
                return v % 10;
            }
        }
    }
    pub fn base(&mut self) -> Fp {
        let mut first = self.d10();
        while first >= 7 {
            first = self.d10();
        }
        let mut v = first;
        for _ in 0..5 {
            v = 10 * v + self.d10();
        }
        self.base_coins += 1;
        Fp(v)
    }
    pub fn coin<E: Fld>(&mut self) -> E {
        let c: Vec<Fp> = (0..E::DEG).map(|_| self.base()).collect();
        E::from_coords(&c)
    }
}
/// The number of values a base coin can take.
pub const COIN_SET: u64 = 700_000;

fn check_statement(st: &Statement) -> Result<(), String> {
    if st.tokens.is_empty() || st.tokens.iter().any(|&t| t >= VOCAB) {
        return Err("token outside the vocabulary".into());
    }
    if st.positions.is_empty()
        || st.positions.windows(2).any(|w| w[0] >= w[1])
        || *st.positions.last().unwrap() >= st.tokens.len()
        || st.logits.len() != st.positions.len()
    {
        return Err("output positions are not an ascending list of token positions".into());
    }
    if st.logits.iter().any(|row| row.len() != VOCAB || row.iter().any(|v| v.abs() > LOGIT_BOUND)) {
        return Err("a claimed logit row has the wrong width or an inadmissible magnitude".into());
    }
    Ok(())
}

/// The claimed value of the masked logit array at the random point z = (z_v, z_t).
fn claim_value<F: Fld>(st: &Statement, nt: usize, z: &[F]) -> F {
    let (zv, zt) = z.split_at(9);
    let eqv = eq_table(zv);
    let mut acc = F::zero();
    for (row, &t) in st.logits.iter().zip(&st.positions) {
        let mut inner = F::zero();
        for (w, &y) in eqv.iter().zip(row) {
            if y != 0 {
                inner = inner.add(w.smul(Fp::new(y)));
            }
        }
        let mut wt = F::one();
        for i in 0..nt {
            let f = if t >> i & 1 == 1 { zt[i] } else { F::one().sub(zt[i]) };
            wt = if i == 0 { f } else { wt.mul(f) };
        }
        acc = acc.add(if nt == 0 { inner } else { wt.mul(inner) });
    }
    acc
}

/// The crowd. `tamper` may alter any message before it is sent.
pub fn prove_statement<E: Fld>(
    model: &HandModel,
    st: &Statement,
    dice: &mut Dice,
    tamper: &mut dyn FnMut(usize, &mut Vec<E>),
) -> Vec<Ev<E>> {
    let nt = nt_for(st.tokens.len());
    let hand = Hand::build(nt);
    let mut tabs = hand.tables(model, &st.tokens, &st.positions);
    hand.circ.fill(&mut tabs);
    prove_with(&hand, &tabs, st, dice, tamper)
}

/// The crowd's dialogue from prepared tables (every array of the circuit filled in).
pub fn prove_with<E: Fld>(
    hand: &Hand,
    tabs: &[Vec<Fp>],
    st: &Statement,
    dice: &mut Dice,
    tamper: &mut dyn FnMut(usize, &mut Vec<E>),
) -> Vec<Ev<E>> {
    let nt = hand.nt;
    let mut log: Vec<Ev<E>> = vec![];
    let z: Vec<E> = (0..9 + nt)
        .map(|_| {
            let c = dice.coin::<E>();
            log.push(Ev::V(c));
            c
        })
        .collect();
    let v0 = claim_value(st, nt, &z);
    prove(&hand.circ, tabs, hand.out, z, v0, &mut || dice.coin::<E>(), tamper, &mut log);
    log
}

/// The true statement for these tokens and positions.
pub fn honest_statement(model: &HandModel, tokens: &[usize], positions: &[usize]) -> Statement {
    let y = forward(model, tokens);
    Statement {
        tokens: tokens.to_vec(),
        positions: positions.to_vec(),
        logits: positions.iter().map(|&t| y[t].clone()).collect(),
    }
}

#[derive(Clone, Debug)]
pub struct Report {
    pub ext_degree: usize,
    pub nt: usize,
    pub tokens: usize,
    pub positions: usize,
    pub stats: Stats,
    /// Forming the first claim from the claimed logits.
    pub ops_statement: Ops,
    /// The layer-by-layer reduction (all sum-checks).
    pub ops_reduction: Ops,
    /// The final scan of the printed book.
    pub ops_book: Ops,
    pub coins: u64,
    pub received: u64,
    /// The acceptance probability of any false statement is at most this over COIN_SET^ext_degree.
    pub soundness_numerator: u64,
    /// Entries of the book the verifier reads: signs, embedding digits, biases.
    pub book_reads: u64,
}
impl Report {
    pub fn ops_total(&self) -> Ops {
        self.ops_statement.plus(self.ops_reduction).plus(self.ops_book)
    }
    pub fn error_bound(&self) -> f64 {
        self.soundness_numerator as f64 / (COIN_SET as f64).powi(self.ext_degree as i32)
    }
    /// Base-field operations for an operation count in the extension:
    /// (six-digit multiplications, multiplications by a number below 13, additions).
    pub fn base_ops(&self, o: Ops) -> (u64, u64, u64) {
        match self.ext_degree {
            // (a + bX)(c + dX) with X^2 = 3: four products, one tripling, two additions
            2 => (4 * o.mul + 2 * o.smul, o.mul + 2 * o.small, 2 * o.mul + 2 * o.add),
            // schoolbook cubic with X^3 = X + 2: nine products, two doublings, eight additions
            3 => (9 * o.mul + 3 * o.smul, 2 * o.mul + 3 * o.small, 8 * o.mul + 3 * o.add),
            _ => unreachable!(),
        }
    }
}

struct Scan<'a, E: Fld> {
    model: &'a HandModel,
    reads: u64,
    _e: std::marker::PhantomData<E>,
}
impl<'a, E: Fld> Scan<'a, E> {
    /// Evaluate the plus-sign and minus-sign indicator arrays of one ternary
    /// matrix at (column point, row point): additions inside each row, two
    /// multiplications per row.
    fn matrix(
        &mut self,
        idx: usize,
        rows: usize,
        cols: usize,
        row_slot: impl Fn(usize) -> usize,
        col_slot: impl Fn(usize) -> usize,
        cpt: &[Cv<E>],
        rpt: &[Cv<E>],
    ) -> (Cv<E>, Cv<E>) {
        let eqc = eq_table(cpt);
        let eqr = eq_table(rpt);
        let w = self.model.matrices()[idx].signs();
        let mut pos: Option<Cv<E>> = None;
        let mut neg: Option<Cv<E>> = None;
        let push = |acc: &mut Option<Cv<E>>, v: Cv<E>| {
            *acc = Some(match *acc {
                None => v,
                Some(a) => a.add(v),
            })
        };
        for r in 0..rows {
            let (mut sp, mut sn) = (None, None);
            for j in 0..cols {
                self.reads += 1;
                match w[r * cols + j] {
                    1 => push(&mut sp, eqc[col_slot(j)]),
                    -1 => push(&mut sn, eqc[col_slot(j)]),
                    _ => {}
                }
            }
            if let Some(s) = sp {
                push(&mut pos, eqr[row_slot(r)].mul(s));
            }
            if let Some(s) = sn {
                push(&mut neg, eqr[row_slot(r)].mul(s));
            }
        }
        (pos.unwrap_or(Cv::zero()), neg.unwrap_or(Cv::zero()))
    }
}

/// The verifier. Reads the dialogue, redoes its own arithmetic, and settles
/// every remaining claim against the book it holds.
pub fn verify_statement<E: Fld>(model: &HandModel, st: &Statement, evs: &[Ev<E>]) -> Result<Report, String> {
    check_statement(st)?;
    let nt = nt_for(st.tokens.len());
    let hand = Hand::build(nt);
    ops_reset();
    let mut rd = Reader { evs, pos: 0 };
    let mut stats = Stats::default();
    let z: Vec<Cv<E>> = (0..9 + nt).map(|_| rd.coin()).collect::<Result<_, _>>()?;
    stats.coins += z.len() as u64;
    stats.soundness_numerator += z.len() as u64;
    let v0 = claim_value(st, nt, &z);
    let ops_statement = ops_now();
    let positions = st.positions.clone();
    let public = |a: Arr, pt: &[Cv<E>]| hand.public(a, pt, &positions);
    let left = verify(&hand.circ, hand.out, z, v0, &mut rd, &public, &mut stats)?;
    if rd.pos != evs.len() {
        return Err("the dialogue continues past the end of the protocol".into());
    }
    let ops_reduction = ops_now().minus(ops_statement);
    let before_book = ops_now();
    // the book scan
    let mut scan = Scan::<E> { model, reads: 0, _e: std::marker::PhantomData };
    let find = |a: Arr| -> Vec<&Claim<Cv<E>>> { left.iter().filter(|(x, _)| *x == a).map(|(_, c)| c).collect() };
    let settle = |scan: &mut Scan<E>,
                      pa: Arr,
                      na: Arr,
                      idx: usize,
                      rows: usize,
                      cols: usize,
                      rs: &dyn Fn(usize) -> usize,
                      cs: &dyn Fn(usize) -> usize|
     -> Result<(), String> {
        let mut pts: Vec<Vec<Cv<E>>> = vec![];
        for c in find(pa).into_iter().chain(find(na)) {
            if !pts.contains(&c.point) {
                pts.push(c.point.clone());
            }
        }
        for pt in pts {
            let (cpt, rpt) = pt.split_at(6);
            let (p, n) = scan.matrix(idx, rows, cols, rs, cs, cpt, rpt);
            for (arr, val) in [(pa, p), (na, n)] {
                for c in find(arr) {
                    if c.point == pt && c.value != val {
                        return Err(format!("the book contradicts a claim on matrix {idx}"));
                    }
                }
            }
        }
        Ok(())
    };
    for l in 0..LAYERS {
        settle(&mut scan, hand.pos_in[l], hand.neg_in[l], 2 * l, PROJ, DIM, &unit_of_row, &|j| j)?;
        settle(&mut scan, hand.pos_out[l], hand.neg_out[l], 2 * l + 1, DIM, MIX, &|i| i, &col_of_mix)?;
    }
    settle(&mut scan, hand.pos_head, hand.neg_head, 2 * LAYERS, VOCAB, DIM, &|v| v, &|j| j)?;
    for c in find(hand.bias) {
        let eqv = eq_table(&c.point);
        let mut acc = Cv::<E>::zero();
        for (w, &b) in eqv.iter().zip(model.bias()) {
            scan.reads += 1;
            if b != 0 {
                acc = acc.add(w.smul(Fp::new(b as i64)));
            }
        }
        if acc != c.value {
            return Err("the book contradicts the bias claim".into());
        }
    }
    // embedding digits of the public tokens: bucket the weights by sign and digit
    let mut epts: Vec<Vec<Cv<E>>> = vec![];
    let mut earrs = vec![hand.emb.n];
    earrs.extend(hand.emb.t);
    earrs.extend(hand.emb.u);
    for &a in &earrs {
        for c in find(a) {
            if !epts.contains(&c.point) {
                epts.push(c.point.clone());
            }
        }
    }
    for pt in epts {
        let (jp, tp) = pt.split_at(6);
        let eqj = eq_table(jp);
        let eqt = eq_table(tp);
        let mut wtok: Vec<Option<Cv<E>>> = vec![None; VOCAB];
        for (t, &w) in eqt.iter().enumerate() {
            let tok = st.tokens.get(t).copied().unwrap_or(0);
            wtok[tok] = Some(match wtok[tok] {
                None => w,
                Some(a) => a.add(w),
            });
        }
        let mut bn = Cv::<E>::zero();
        let mut bt = [Cv::<E>::zero(); 10];
        let mut bu = [Cv::<E>::zero(); 10];
        for (tok, w) in wtok.iter().enumerate() {
            let Some(w) = w else { continue };
            for j in 0..DIM {
                scan.reads += 1;
                let e = model.embeddings()[tok * DIM + j] as i64;
                let x = w.mul(eqj[j]);
                if e < 0 {
                    bn = bn.add(x);
                }
                let (a, b) = ((e.abs() / 10) as usize, (e.abs() % 10) as usize);
                bt[a] = bt[a].add(x);
                bu[b] = bu[b].add(x);
            }
        }
        let mut want = vec![bn];
        want.extend(bt);
        want.extend(bu);
        for (&a, v) in earrs.iter().zip(want) {
            for c in find(a) {
                if c.point == pt && c.value != v {
                    return Err("the book contradicts an embedding claim".into());
                }
            }
        }
    }
    let known: Vec<Arr> = {
        let mut k = earrs.clone();
        k.extend(hand.pos_in.iter().chain(&hand.neg_in).chain(&hand.pos_out).chain(&hand.neg_out));
        k.extend([hand.pos_head, hand.neg_head, hand.bias]);
        k
    };
    if left.iter().any(|(a, _)| !known.contains(a)) {
        return Err("a claim was left on an unknown array".into());
    }
    let ops_book = ops_now().minus(before_book);
    Ok(Report {
        ext_degree: E::DEG,
        nt,
        tokens: st.tokens.len(),
        positions: st.positions.len(),
        coins: stats.coins,
        received: stats.received,
        soundness_numerator: stats.soundness_numerator,
        stats,
        ops_statement,
        ops_reduction,
        ops_book,
        book_reads: scan.reads,
    })
}

#[cfg(test)]
mod tests {
    use super::super::hand::tests_support::*;
    use super::*;
    type E2 = Ext<2>;
    type E3 = Ext<3>;

    fn run<E: Fld>(m: &HandModel, st: &Statement, seed: u64, bad: Option<usize>) -> (Result<Report, String>, usize) {
        let mut dice = Dice::seeded(seed);
        let evs = prove_statement::<E>(m, st, &mut dice, &mut |i, msg| {
            if Some(i) == bad && !msg.is_empty() {
                let k = i % msg.len();
                msg[k] = msg[k].add(E::one());
            }
        });
        (verify_statement(m, st, &evs), evs.len())
    }

    #[test]
    fn honest_sessions_accept_in_both_fields() {
        let m = model();
        for (len, positions) in [(1usize, vec![0usize]), (5, vec![4]), (11, vec![0, 3, 10])] {
            let st = honest_statement(&m, &tokens(len, 40 + len as u64), &positions);
            let (r, _) = run::<E2>(&m, &st, 1, None);
            let r = r.unwrap();
            assert!(r.error_bound() < 1e-5, "bound {}", r.error_bound());
            let (r3, _) = run::<E3>(&m, &st, 2, None);
            assert!(r3.unwrap().error_bound() < 1e-11);
        }
    }

    #[test]
    fn false_statements_and_altered_books_reject() {
        let m = model();
        let toks = tokens(6, 9);
        let st = honest_statement(&m, &toks, &[5]);
        // a logit off by one, off by the characteristic, and a swapped pair
        for (v, d) in [(0usize, 1i64), (17, -1), (300, 700_001), (511, 3)] {
            let mut bad = st.clone();
            bad.logits[0][v] += d;
            assert!(run::<E2>(&m, &bad, 3, None).0.is_err(), "logit {v} shifted by {d} accepted");
        }
        let mut bad = st.clone();
        bad.logits[0].swap(1, 2);
        if bad != st {
            assert!(run::<E2>(&m, &bad, 4, None).0.is_err());
        }
        // a different token sequence with the same claimed logits
        let mut bad = st.clone();
        bad.tokens[5] = (bad.tokens[5] + 1) % VOCAB;
        assert_ne!(honest_statement(&m, &bad.tokens, &[5]).logits, st.logits);
        assert!(run::<E2>(&m, &bad, 5, None).0.is_err());
        // an earlier token: reject exactly when it changes the claimed row
        for t in 0..5 {
            let mut bad = st.clone();
            bad.tokens[t] = (bad.tokens[t] + 7) % VOCAB;
            let same = honest_statement(&m, &bad.tokens, &[5]).logits == st.logits;
            assert_eq!(run::<E2>(&m, &bad, 5, None).0.is_ok(), same, "token {t}");
        }
        // the verifier holds a book with one sign flipped
        let mut packed: crate::hand_model::PackedModel =
            serde_json::from_str(include_str!("../../examples/hand_stories_model.json")).unwrap();
        let mut bytes = std::mem::take(&mut packed.matrices[3]).into_bytes();
        let k = bytes.iter().position(|&b| b == b'+').unwrap();
        bytes[k] = b'-';
        packed.matrices[3] = String::from_utf8(bytes).unwrap();
        let other = HandModel::load(packed).unwrap();
        let mut dice = Dice::seeded(6);
        let evs = prove_statement::<E2>(&m, &st, &mut dice, &mut |_, _| {});
        assert!(verify_statement(&m, &st, &evs).is_ok());
        assert!(verify_statement(&other, &st, &evs).is_err());
    }

    #[test]
    fn every_altered_prover_message_rejects() {
        let m = model();
        let st = honest_statement(&m, &tokens(3, 21), &[2]);
        let hand = Hand::build(nt_for(st.tokens.len()));
        let mut tabs = hand.tables(&m, &st.tokens, &st.positions);
        hand.circ.fill(&mut tabs);
        let go = |bad: Option<usize>| {
            let mut dice = Dice::seeded(7);
            prove_with::<E2>(&hand, &tabs, &st, &mut dice, &mut |i, msg| {
                if Some(i) == bad && !msg.is_empty() {
                    let k = i % msg.len();
                    msg[k] = msg[k].add(E2::one());
                }
            })
        };
        let evs = go(None);
        verify_statement(&m, &st, &evs).unwrap();
        let mut tried = 0;
        for i in (0..evs.len()).step_by(29) {
            if matches!(&evs[i], Ev::P(msg) if !msg.is_empty()) {
                assert!(verify_statement(&m, &st, &go(Some(i))).is_err(), "altered message {i} accepted");
                tried += 1;
            }
        }
        assert!(tried > 40, "only {tried} messages tried");
    }
}
