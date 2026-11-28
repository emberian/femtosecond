//! A four-layer predictor whose physical operators are signed sums, decimal
//! shifts, clipping, and reads from one quarter-square card.
use serde::{Deserialize, Serialize};
use std::{collections::VecDeque, fmt::Write};

pub const DIM: usize = 64;
pub const VOCAB: usize = 512;
pub const LAYERS: usize = 4;
pub const A: usize = 8;
pub const F: usize = 32;
pub const P: usize = 3 * A + 2 * F;
pub const MIX: usize = A + F;
pub const GROUP: usize = 8;
pub const SHIFTED: usize = 24;
pub const THRESHOLDS: [i32; 6] = [400, 4000, 40000, 400000, 4000000, 40000000];
const fn postcard() -> [i32; 199] {
    let mut q = [0; 199];
    let mut i = 2;
    while i < 199 {
        q[i] = q[i - 1] + (i as i32 / 2);
        i += 1;
    }
    q
}
pub const QUARTER_SQUARE: [i32; 199] = postcard();
pub fn quarter_square_mul(a: i32, b: i32) -> i32 {
    assert!((-99..=99).contains(&a) && (-99..=99).contains(&b));
    QUARTER_SQUARE[(a + b).unsigned_abs() as usize]
        - QUARTER_SQUARE[(a - b).unsigned_abs() as usize]
}
pub fn reference_card() -> String {
    let mut s=String::from("# Quarter squares and decimal shifts\n\nRead the tens prefix down the left and the units digit across. To combine two signed values a and b, subtract the entry at |a − b| from the entry at |a + b|.\n\n```text\ntens     0    1    2    3    4    5    6    7    8    9\n");
    for (i, row) in QUARTER_SQUARE.chunks(10).enumerate() {
        write!(s, "{i:>4}  ").unwrap();
        for v in row {
            write!(s, "{v:5}").unwrap();
        }
        s.push('\n');
    }
    s.push_str("```\n\nFor DecNorm, stop at the first threshold at least as large as the sum of magnitudes.\n\n| Places to strike | Threshold |\n|---:|---:|\n");
    for (i, t) in THRESHOLDS.iter().enumerate() {
        writeln!(s, "| {i} | {t} |").unwrap();
    }
    s
}
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cost {
    pub adds: u64,
    pub reads: u64,
    pub shifts: u64,
}
impl Cost {
    fn product(&mut self, a: i32, b: i32) -> i32 {
        self.adds += 3;
        self.reads += 2;
        quarter_square_mul(a, b)
    }
    fn shift(&mut self, z: i32, e: usize, nearest: bool) -> i32 {
        if e == 0 {
            return z;
        }
        self.shifts += 1;
        let mut a = z.abs();
        if nearest {
            self.adds += 1;
            a += [0, 5, 50][e];
        }
        // Each branch represents a fixed number of trailing digits to strike.
        let n = match e {
            1 => a / 10, 2 => a / 100, 3 => a / 1_000,
            4 => a / 10_000, 5 => a / 100_000, _ => unreachable!(),
        };
        if z < 0 {
            -n
        } else {
            n
        }
    }
    fn update(&mut self, z: &mut i32, sign: i8, x: i32) {
        match sign {
            1 => *z += x,
            -1 => *z -= x,
            0 => return,
            _ => unreachable!(),
        };
        self.adds += 1;
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackedModel {
    pub version: u8,
    pub embeddings: Vec<i8>,
    pub bias: Vec<i16>,
    /// Row-major '+'/'-'/'0' strings, two matrices per layer followed by the head.
    pub matrices: Vec<String>,
}
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    signs: Vec<i8>,
}
impl Matrix {
    pub fn signs(&self) -> &[i8] {
        &self.signs
    }
}
pub struct HandModel {
    embeddings: Vec<i8>,
    bias: Vec<i16>,
    matrices: Vec<Matrix>,
}
impl HandModel {
    pub fn load(p: PackedModel) -> Result<Self, String> {
        if p.version != 1
            || p.embeddings.len() != VOCAB * DIM
            || p.bias.len() != VOCAB
            || p.embeddings.iter().any(|v| !(-99..=99).contains(v))
            || p.matrices.len() != 2 * LAYERS + 1
        {
            return Err("invalid model shape or embedding".into());
        }
        let mut matrices = vec![];
        for (i, s) in p.matrices.into_iter().enumerate() {
            let (rows, cols) = if i == 2 * LAYERS {
                (VOCAB, DIM)
            } else if i % 2 == 0 {
                (P, DIM)
            } else {
                (DIM, MIX)
            };
            if s.len() != rows * cols {
                return Err("invalid matrix length".into());
            }
            let signs = s
                .bytes()
                .map(|b| match b {
                    b'+' => Ok(1),
                    b'-' => Ok(-1),
                    b'0' => Ok(0),
                    _ => Err("invalid ternary sign"),
                })
                .collect::<Result<_, _>>()?;
            matrices.push(Matrix { rows, cols, signs });
        }
        Ok(Self {
            embeddings: p.embeddings,
            bias: p.bias,
            matrices,
        })
    }
    pub fn embeddings(&self) -> &[i8] {
        &self.embeddings
    }
    pub fn bias(&self) -> &[i16] {
        &self.bias
    }
    pub fn matrices(&self) -> &[Matrix] {
        &self.matrices
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Id {
    pub position: usize,
    pub layer: usize,
    pub stage: &'static str,
    pub row: usize,
}
enum Task<'a> {
    Projection {
        w: &'a [i8],
        x: &'a [i32],
    },
    Scale(&'a [i32]),
    Attention {
        q: &'a [i32],
        k: &'a [i32],
        v: &'a [i32],
        past: Option<(&'a [i32], &'a [i32])>,
        lag: i32,
    },
    Gate {
        one: &'a [i32],
        three: &'a [i32],
    },
    Residual {
        raw: &'a [i32],
        skip: &'a [i32],
    },
    Head {
        raw: &'a [i32],
        bias: &'a [i16],
    },
}
pub struct Sheet<'a> {
    pub id: Id,
    task: Task<'a>,
}
pub type Answer = Vec<i32>;
type Fields = Vec<(&'static str, usize)>;
impl Sheet<'_> {
    fn fields(&self) -> Fields {
        match &self.task {
            Task::Projection { .. } => vec![("Row sums", GROUP), ("Column sum", 1)],
            Task::Attention { past, .. } if past.is_some() => vec![
                ("Self dot", 1),
                ("Past dot", 1),
                ("Past cents", 1),
                ("Output", A),
            ],
            Task::Residual { .. } => vec![
                ("Residual", GROUP),
                ("Magnitude sum", 1),
                ("Places", 1),
                ("Output", GROUP),
            ],
            Task::Attention { .. } => vec![("Output", A)],
            _ => vec![("Output", GROUP)],
        }
    }
    pub fn execute(&self, c: &mut Cost) -> Answer {
        match &self.task {
            Task::Projection { w, x } => {
                let mut out = Vec::with_capacity(GROUP + 1);
                let mut foot = 0;
                for row in w.chunks_exact(x.len()) {
                    let mut z = 0;
                    for (&s, &v) in row.iter().zip(*x) {
                        c.update(&mut z, s, v);
                    }
                    out.push(z);
                    foot += z;
                    c.adds += 1;
                }
                out.push(foot);
                out
            }
            Task::Scale(raw) => raw
                .iter()
                .map(|&v| c.shift(v, 1, true).clamp(-99, 99))
                .collect(),
            Task::Attention { q, k, v, past, lag } => {
                let Some((pk, pv)) = past else {
                    return v.to_vec();
                };
                let mut dot = |key: &[i32]| -> i32 {
                    let mut sum = 0;
                    for (&a, &b) in q.iter().zip(key) {
                        sum += c.product(a, b);
                        c.adds += 1;
                    }
                    sum
                };
                let now = dot(k);
                let old = dot(pk);
                let p = (50 + c.shift(old - now, 2, true) - lag).clamp(1, 99);
                let self_p = 100 - p;
                c.adds += 4;
                let mut out = vec![now, old, p];
                for (&a, &b) in v.iter().zip(*pv) {
                    let mix = c.product(p, b) + c.product(self_p, a);
                    c.adds += 1;
                    out.push(c.shift(mix, 2, true));
                }
                out
            }
            Task::Gate { one, three } => one
                .iter()
                .zip(*three)
                .map(|(&a, &b)| {
                    c.adds += 1;
                    let z = c.product((24 + a).clamp(0, 99), b);
                    c.shift(z, 1, true).clamp(-99, 99)
                })
                .collect(),
            Task::Residual { raw, skip } => {
                let mut z = Vec::with_capacity(2 * GROUP + 2);
                let mut sum = 0;
                for (&v, &r) in raw.iter().zip(*skip) {
                    let a = r + c.shift(v, 1, true);
                    z.push(a);
                    sum += a.abs();
                    c.adds += 2;
                }
                let e = THRESHOLDS.iter().position(|&b| sum <= b).unwrap();
                c.reads += e as u64 + 1;
                z.extend([sum, e as i32]);
                for i in 0..GROUP {
                    z.push(c.shift(z[i], e, false).clamp(-99, 99));
                }
                z
            }
            Task::Head { raw, bias } => raw
                .iter()
                .zip(*bias)
                .map(|(a, &b)| {
                    c.adds += 1;
                    a + i32::from(b)
                })
                .collect(),
        }
    }
    pub fn render(&self, answer: Option<&[i32]>) -> String {
        let id = self.id;
        let mut s = format!(
            "# Token {} · layer {} · {} · row {}\n\n",
            id.position, id.layer, id.stage, id.row
        );
        let rule=match self.task{
            Task::Projection{..}=>"Start each row at zero. Read each sign and add or subtract its input. Skip zeros. Copy the eight row totals and sum them down the column.",
            Task::Scale(_)=>"Round each signed raw sum to tens, strike one digit, and clip to ±99.",
            Task::Attention{past:None,..}=>"The delayed position is empty. Copy the current value vector.",
            Task::Attention{..}=>"Use the postcard for the two query-key dots. Subtract the self dot from the past dot, round and strike two digits, add 50, subtract the lag and clip to [1,99]. For each value pair use the postcard for past cents with past value and (100 minus past cents) with self value. Add, round and strike two digits.",
            Task::Gate{..}=>"Add 24 to the first input and clip to [0,99]. Combine with the second input using the postcard, round and strike one digit, then clip to ±99.",
            Task::Residual{..}=>"Round each raw sum and strike one digit. Add its skip input. Sum the eight magnitudes and select the first sufficient threshold on the card. Strike that many digits from each magnitude, restore its sign and clip to ±99.",
            Task::Head{..}=>"Add the bias to each raw logit. Read the result in hundredths."
        };
        writeln!(s,"{rule} Rounding adds half a unit to the magnitude before striking digits and restoring the sign.\n\n```text").unwrap();
        fn line<T: std::fmt::Display>(s: &mut String, label: &str, row: &[T]) {
            for (i, part) in row.chunks(16).enumerate() {
                write!(s, "{label}[{}]", i * 16).unwrap();
                for v in part {
                    write!(s, " {v}").unwrap();
                }
                s.push('\n');
            }
        }
        match &self.task {
            Task::Projection { w, x } => {
                line(&mut s, "Input", x);
                for (i, row) in w.chunks_exact(x.len()).enumerate() {
                    let signs: Vec<_> = row
                        .iter()
                        .map(|&v| match v {
                            -1 => '-',
                            1 => '+',
                            _ => '.',
                        })
                        .collect();
                    line(&mut s, &format!("Row {i}"), &signs);
                }
            }
            Task::Scale(x) => line(&mut s, "Raw", x),
            Task::Attention { q, k, v, past, lag } => {
                line(&mut s, "Value", v);
                if let Some((pk, pv)) = past {
                    line(&mut s, "Lag", &[*lag]);
                    line(&mut s, "Query", q);
                    line(&mut s, "Key", k);
                    line(&mut s, "Past key", pk);
                    line(&mut s, "Past value", pv);
                }
            }
            Task::Gate { one, three } => {
                line(&mut s, "First", one);
                line(&mut s, "Second", three);
            }
            Task::Residual { raw, skip } => {
                line(&mut s, "Raw", raw);
                line(&mut s, "Skip", skip);
            }
            Task::Head { raw, bias } => {
                line(&mut s, "Raw", raw);
                line(&mut s, "Bias", bias);
            }
        }
        s.push_str("```\n\n## Return\n\n```text\n");
        let mut offset = 0;
        for (label, len) in self.fields() {
            write!(s, "{label} =").unwrap();
            for _ in 0..len {
                if let Some(v) = answer {
                    write!(s, " {}", v[offset]).unwrap()
                } else {
                    s.push_str(" ______")
                };
                offset += 1;
            }
            s.push('\n');
        }
        s.push_str("```\n");
        s
    }
    pub fn parse(&self, text: &str) -> Result<Answer, String> {
        let blank = self.render(None);
        let marker = "\n## Return\n\n```text\n";
        let text = text.replace("\r\n", "\n");
        let (head, rows) = text.split_once(marker).ok_or("missing return")?;
        if head != blank.split_once(marker).unwrap().0 {
            return Err("assignment mismatch".into());
        }
        let mut rows = rows
            .trim_end()
            .strip_suffix("```")
            .ok_or("unterminated return")?
            .trim_end()
            .lines();
        let mut out = vec![];
        for (label, n) in self.fields() {
            let (name, nums) = rows
                .next()
                .and_then(|r| r.split_once(" ="))
                .ok_or("missing field")?;
            if name != label {
                return Err("incorrect field".into());
            }
            let start = out.len();
            for v in nums.split_whitespace() {
                out.push(v.parse::<i32>().map_err(|_| "invalid integer")?);
            }
            if out.len() != start + n {
                return Err("incorrect width".into());
            }
        }
        if rows.next().is_some() {
            return Err("extra fields".into());
        }
        Ok(out)
    }
}
/// Desk cards are derived before issue. The commitment binds the entire key,
/// including its model fingerprint. Use a fresh secret for each sealed epoch.
pub struct Desk<'a> {
    model: &'a HandModel,
    cards: Vec<Vec<Card>>,
    commitment: blake3::Hash,
}
struct Card {
    u: [i8; GROUP],
    s: Vec<i32>,
}
impl<'a> Desk<'a> {
    pub fn new(model: &'a HandModel, key: [u8; 32]) -> Self {
        let mut h = blake3::Hasher::new_derive_key("hand model desk v1");
        h.update(&key);
        for &x in &model.embeddings {
            h.update(&x.to_le_bytes());
        }
        for &x in &model.bias {
            h.update(&x.to_le_bytes());
        }
        for w in &model.matrices {
            for x in &w.signs {
                h.update(&x.to_le_bytes());
            }
        }
        let commitment = h.finalize();
        // Derive secret probes from the unopened key, never from the public digest.
        let mut h = blake3::Hasher::new_keyed(&key);
        h.update(commitment.as_bytes());
        let mut stream = h.finalize_xof();
        let mut cards = vec![];
        for w in &model.matrices {
            let mut bands = vec![];
            for tile in w.signs.chunks_exact(GROUP * w.cols) {
                let mut bits = [0];
                stream.fill(&mut bits);
                let u = std::array::from_fn(|i| if bits[0] & (1 << i) == 0 { -1 } else { 1 });
                let mut s = vec![0; w.cols];
                for (row, &sign) in tile.chunks_exact(w.cols).zip(&u) {
                    for (v, &a) in s.iter_mut().zip(row) {
                        if a == 0 { continue; }
                        if sign == 1 {
                            *v += i32::from(a)
                        } else {
                            *v -= i32::from(a)
                        }
                    }
                }
                bands.push(Card { u, s });
            }
            cards.push(bands);
        }
        Self {
            model,
            cards,
            commitment,
        }
    }
    pub fn commitment(&self) -> blake3::Hash {
        self.commitment
    }
    fn card(&self,id:Id)->Result<(&Card,u32),String>{
        let (idx,bound)=match (id.stage,id.layer){
            ("in",l) if l<LAYERS=>(2*l,6336),
            ("out",l) if l<LAYERS=>(2*l+1,3960),
            ("head",LAYERS)=>(2*LAYERS,6336),
            _=>return Err("unknown projection".into()),
        };
        if id.row%GROUP!=0{return Err("misaligned row".into());}
        Ok((self.cards[idx].get(id.row/GROUP).ok_or("unknown band")?,bound))
    }
    /// A clerk keeps these coefficients private during a live epoch.
    pub fn clerk_card(&self,id:Id)->Result<String,String>{
        let (card,bound)=self.card(id)?;
        let mut s=format!("# Intake card · layer {} · {} · row {}\n\nDesk commitment `{}`. Reuse this band only within its sealed epoch.\n\nCheck eight row totals within ±{bound} and sum them down the column. Starting at zero, add or subtract each row total according to its row sign below. In a second column use the postcard to combine each printed coefficient with the matching issued input and sum the results. Accept when the column foot and both signed totals agree with their counterparts.\n\n```text\nRow signs",id.layer,id.stage,id.row,self.commitment);
        for sign in card.u{write!(s," {sign:+}").unwrap();}
        s.push('\n');
        for (i,row) in card.s.chunks(16).enumerate(){
            write!(s,"Coefficient[{}]",i*16).unwrap();
            for v in row{write!(s," {v:+}").unwrap();}
            s.push('\n');
        }
        s.push_str("```\n"); Ok(s)
    }
    fn check(&self, s: &Sheet, ans: &[i32], c: &mut Cost) -> Result<(), String> {
        match &s.task {
            Task::Projection { x, .. } => {
                let (card,bound) = self.card(s.id)?;
                if ans.len() != GROUP + 1
                    || ans[..GROUP]
                        .iter()
                        .any(|v| v.unsigned_abs() > bound)
                {
                    return Err("invalid projection range".into());
                }
                let mut foot = 0;
                let mut rhs = 0;
                for (&v, &u) in ans.iter().zip(&card.u) {
                    foot += v;
                    c.adds += 1;
                    c.update(&mut rhs, u, v);
                }
                let mut lhs = 0;
                for (&a, &b) in card.s.iter().zip(*x) {
                    lhs += c.product(a, b);
                    c.adds += 1;
                }
                if foot != ans[GROUP] || lhs != rhs {
                    return Err("projection check failed".into());
                }
            }
            Task::Residual { raw, skip } => {
                if ans.len() != 2 * GROUP + 2 {
                    return Err("bad norm width".into());
                }
                let e = usize::try_from(ans[GROUP + 1]).map_err(|_| "bad exponent")?;
                let hi = THRESHOLDS.get(e).ok_or("bad exponent")?;
                let mut sum = 0;
                for (i, (&v, &r)) in raw.iter().zip(*skip).enumerate() {
                    let z = r + c.shift(v, 1, true);
                    sum += z.abs();
                    c.adds += 2;
                    if ans[i] != z || ans[GROUP + 2 + i] != c.shift(z, e, false).clamp(-99, 99) {
                        return Err("bad norm digit".into());
                    }
                }
                c.reads += 1 + u64::from(e > 0);
                if sum != ans[GROUP] || sum > *hi || (e > 0 && sum <= THRESHOLDS[e - 1]) {
                    return Err("bad threshold bracket".into());
                }
            }
            _ => {
                if s.execute(c) != ans {
                    return Err("nonlinear return mismatch".into());
                }
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct History {
    route: VecDeque<Vec<i32>>,
    kv: VecDeque<(Vec<i32>, Vec<i32>)>,
}
#[derive(Default)]
pub struct State {
    layers: [History; LAYERS],
    position: usize,
    epoch: Option<blake3::Hash>,
}
#[derive(Default, Debug)]
pub struct Ledger {
    pub worker: Cost,
    pub clerk: Cost,
    pub sheets: u64,
}
/// The callback receives the issued operands and the simulated worker's return.
/// A paper adapter can substitute a parsed hand-in. Only accepted outputs flow
/// to later sheets. State advances atomically after the complete classifier.
impl Desk<'_> {
    pub fn step(
        &self,
        state: &mut State,
        token: usize,
        ledger: &mut Ledger,
        mut exchange: impl FnMut(&Sheet, &[i32]) -> Result<Answer, String>,
    ) -> Result<Vec<i32>, String> {
        if state.epoch.is_some_and(|h| h != self.commitment) {
            return Err("cache belongs to a different model or desk epoch".into());
        }
        if token >= VOCAB {
            return Err("token outside vocabulary".into());
        }
        let mut x: Vec<_> = self.model.embeddings[token * DIM..(token + 1) * DIM]
            .iter()
            .copied()
            .map(i32::from)
            .collect();
        let pos = state.position;
        let mut issue = |l, stage, row, task: Task<'_>| {
            let sheet = Sheet {
                id: Id {
                    position: pos,
                    layer: l,
                    stage,
                    row,
                },
                task,
            };
            let proposed = sheet.execute(&mut ledger.worker);
            let ans = exchange(&sheet, &proposed)?;
            self.check(&sheet, &ans, &mut ledger.clerk)?;
            ledger.sheets += 1;
            Ok::<_, String>(ans)
        };
        let mut pending = Vec::with_capacity(LAYERS);
        for l in 0..=LAYERS {
            let mut project = |idx: usize, stage, input: &[i32]| -> Result<Vec<i32>, String> {
                let w = &self.model.matrices[idx];
                let mut out = Vec::with_capacity(w.rows);
                for (band, signs) in w.signs.chunks_exact(GROUP * w.cols).enumerate() {
                    let ans = issue(
                        l,
                        stage,
                        band * GROUP,
                        Task::Projection { w: signs, x: input },
                    )?;
                    out.extend_from_slice(&ans[..GROUP]);
                }
                Ok(out)
            };
            if l == LAYERS {
                let raw = project(2 * l, "head", &x)?;
                let mut y = Vec::with_capacity(VOCAB);
                for i in (0..VOCAB).step_by(GROUP) {
                    y.extend(issue(
                        l,
                        "logit",
                        i,
                        Task::Head {
                            raw: &raw[i..i + GROUP],
                            bias: &self.model.bias[i..i + GROUP],
                        },
                    )?);
                }
                for (l, (route, kv)) in pending.into_iter().enumerate() {
                    let h = &mut state.layers[l];
                    let lag = 1 << l;
                    if h.route.len() == lag {
                        h.route.pop_front();
                        h.kv.pop_front();
                    }
                    h.route.push_back(route);
                    h.kv.push_back(kv);
                }
                state.position += 1;
                state.epoch = Some(self.commitment);
                return Ok(y);
            }
            let lag = 1 << l;
            let h = &state.layers[l];
            let mut routed = x.clone();
            if h.route.len() == lag {
                routed[..SHIFTED].copy_from_slice(&h.route[0]);
            } else {
                routed[..SHIFTED].fill(0);
            }
            let raw = project(2 * l, "in", &routed)?;
            let mut p = Vec::with_capacity(P);
            for i in (0..P).step_by(GROUP) {
                p.extend(issue(l, "scale", i, Task::Scale(&raw[i..i + GROUP]))?);
            }
            let (q, k, v) = (&p[..A], &p[A..2 * A], &p[2 * A..3 * A]);
            let past = (h.kv.len() == lag).then(|| (h.kv[0].0.as_slice(), h.kv[0].1.as_slice()));
            let ans = issue(
                l,
                "attention",
                0,
                Task::Attention {
                    q,
                    k,
                    v,
                    past,
                    lag: lag as i32,
                },
            )?;
            let mut mix = ans[ans.len() - A..].to_vec();
            for i in (0..F).step_by(GROUP) {
                mix.extend(issue(
                    l,
                    "gate",
                    i,
                    Task::Gate {
                        one: &p[3 * A + i..3 * A + i + GROUP],
                        three: &p[3 * A + F + i..3 * A + F + i + GROUP],
                    },
                )?);
            }
            let w = &self.model.matrices[2 * l + 1];
            let mut next = Vec::with_capacity(DIM);
            for (band, signs) in w.signs.chunks_exact(GROUP * w.cols).enumerate() {
                let i = band * GROUP;
                let raw = issue(l, "out", i, Task::Projection { w: signs, x: &mix })?;
                let n = issue(
                    l,
                    "norm",
                    i,
                    Task::Residual {
                        raw: &raw[..GROUP],
                        skip: &x[i..i + GROUP],
                    },
                )?;
                next.extend_from_slice(&n[GROUP + 2..]);
            }
            pending.push((x[..SHIFTED].to_vec(), (k.to_vec(), v.to_vec())));
            x = next;
        }
        unreachable!()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn model() -> HandModel {
        HandModel::load(
            serde_json::from_str(include_str!("../examples/hand_stories_model.json")).unwrap(),
        )
        .unwrap()
    }
    #[test]
    fn every_signed_postcard_product_and_printed_entry() {
        for a in -99..=99 {
            for b in -99..=99 {
                assert_eq!(quarter_square_mul(a, b), a * b);
            }
        }
        let card = reference_card();
        let entries: Vec<i32> = card
            .lines()
            .skip_while(|l| !l.starts_with("tens "))
            .skip(1)
            .take_while(|l| !l.starts_with("```"))
            .flat_map(|l| l.split_whitespace().skip(1).map(|x| x.parse().unwrap()))
            .collect();
        assert_eq!(entries, QUARTER_SQUARE);
    }
    #[test]
    fn paper_pipeline_and_atomic_retry() {
        let m = model();
        let desk = Desk::new(&m, [6; 32]);
        let mut paper = State::default();
        let mut fast = State::default();
        for token in [1, 400, 270, 320, 401, 470, 415, 390, 433] {
            let direct = desk
                .step(&mut fast, token, &mut Ledger::default(), |_, a| {
                    Ok(a.to_vec())
                })
                .unwrap();
            let res = desk.step(&mut paper, token, &mut Ledger::default(), |s, ans| {
                if s.id.stage == "logit" && s.id.row == VOCAB - GROUP {
                    let mut fake = ans.to_vec();
                    fake[0] += 1;
                    return Ok(fake);
                }
                Ok(ans.to_vec())
            });
            assert!(res.is_err());
            let read = desk
                .step(&mut paper, token, &mut Ledger::default(), |s, ans| {
                    let text = s.render(Some(ans));
                    assert!(s.parse(&s.render(None)).is_err());
                    assert!(s.parse(&text.replacen("# Token", "# Other", 1)).is_err());
                    let parsed = s.parse(&text)?;
                    assert_eq!(parsed, ans);
                    Ok(parsed)
                })
                .unwrap();
            assert_eq!(read, direct);
        }
    }
    #[test]
    fn bounded_committed_column_and_norm_checks() {
        let m = model();
        let desk = Desk::new(&m, [17; 32]);
        assert_ne!(desk.commitment(), Desk::new(&m, [19; 32]).commitment());
        assert_eq!(desk.commitment(), Desk::new(&m, [17; 32]).commitment());
        let w = &m.matrices[0];
        let x = [99; DIM];
        let id = Id {
            position: 0,
            layer: 0,
            stage: "in",
            row: 0,
        };
        let sheet = Sheet {
            id,
            task: Task::Projection {
                w: &w.signs[..GROUP * DIM],
                x: &x,
            },
        };
        let mut ans = sheet.execute(&mut Cost::default());
        let u = desk.cards[0][0].u;
        let j = (1..GROUP).find(|&i| u[i] != u[0]).unwrap();
        ans[0] += 1;
        ans[j] -= 1;
        assert!(desk.check(&sheet, &ans, &mut Cost::default()).is_err());
        ans[0] = i32::MIN;
        assert!(desk.check(&sheet, &ans, &mut Cost::default()).is_err());
        for (raw, expected) in [
            ([500; GROUP], 0),
            ([505; GROUP], 1),
            ([-505; GROUP], 1),
            ([0; GROUP], 0),
        ] {
            let sheet = Sheet {
                id,
                task: Task::Residual {
                    raw: &raw,
                    skip: &[0; GROUP],
                },
            };
            let mut ans = sheet.execute(&mut Cost::default());
            assert_eq!(ans[GROUP + 1], expected);
            desk.check(&sheet, &ans, &mut Cost::default()).unwrap();
            let bad = expected + 1;
            ans[GROUP + 1] = bad;
            for i in 0..GROUP {
                ans[GROUP + 2 + i] = Cost::default().shift(ans[i], bad as usize, false);
            }
            assert!(desk.check(&sheet, &ans, &mut Cost::default()).is_err());
            ans[GROUP + 1] = i32::MAX;
            assert!(desk.check(&sheet, &ans, &mut Cost::default()).is_err());
        }
    }
}
