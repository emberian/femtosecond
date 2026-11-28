//! Print an interactive paper session, or independently replay the published messages.
use clap::Parser;
use femtosecond::human_ip::{run, Book, Packet, Paper, E, P};
use femtosecond::model::Fp32Weights;
use femtosecond::worksheet::{execute_forward_pass_by_worksheets_with_mode, OutputMode};
use serde::{Deserialize, Serialize};
use std::io::{self, Write};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    /// llama2.c checkpoint used to print the quantized model book.
    #[arg(long)]
    model: PathBuf,
    /// Public token IDs in order.
    #[arg(long, value_delimiter = ',', default_value = "1,42")]
    tokens: Vec<usize>,
    /// Request each six-digit d10 group from standard input.
    #[arg(long, conflicts_with = "replay")]
    dice: bool,
    /// Independently verify a worked Markdown transcript using its recorded coins.
    #[arg(long, conflicts_with = "book")]
    replay: Option<PathBuf>,
    /// Print the ordered weight book instead of a proof.
    #[arg(long)]
    book: bool,
    /// In replay, authenticate a separate JSON array of raw logits as the statement.
    #[arg(long, requires = "replay")]
    logits: Option<PathBuf>,
}
#[derive(Serialize, Deserialize)]
struct Statement {
    tokens: Vec<usize>,
    logits: Vec<i64>,
}
struct Live {
    physical: bool,
    state: u64,
    rolls: u64,
    polys: u64,
}
impl Live {
    fn group(&mut self) -> Result<u32, String> {
        if self.physical {
            eprint!("Enter six d10 digits in roll order, including leading zeros > ");
            io::stderr().flush().map_err(|e| e.to_string())?;
            let mut s = String::new();
            io::stdin().read_line(&mut s).map_err(|e| e.to_string())?;
            let s = s.trim();
            if s.len() != 6 || !s.bytes().all(|v| v.is_ascii_digit()) {
                return Err("expected six digits".into());
            }
            s.parse().map_err(|_| "invalid decimal group".into())
        } else {
            // Published, reproducible example only. Live soundness requires physical coins.
            self.state ^= self.state << 13;
            self.state ^= self.state >> 7;
            self.state ^= self.state << 17;
            Ok((self.state % 1_000_000) as u32)
        }
    }
}
impl Paper for Live {
    fn proving(&self) -> bool {
        true
    }
    fn row(&mut self, label: &str, v: &[E]) -> Result<Vec<E>, String> {
        if label == "polynomial" {
            self.polys += 1
        }
        println!("P {label} {}", serde_json::to_string(v).unwrap());
        Ok(v.to_vec())
    }
    fn roll(&mut self, label: &str) -> Result<E, String> {
        self.rolls += 1;
        let mut xs = [0; 3];
        let mut groups = Vec::new();
        io::stdout().flush().map_err(|e| e.to_string())?;
        for x in &mut xs {
            loop {
                let n = self.group()?;
                groups.push(format!("{n:06}"));
                if n < P as u32 {
                    *x = n;
                    break;
                }
            }
        }
        println!("V {label} {}", groups.join(" "));
        E::new(xs)
    }
}
struct Replay<'a> {
    lines: std::str::Lines<'a>,
}
impl Paper for Replay<'_> {
    fn proving(&self) -> bool {
        false
    }
    fn row(&mut self, label: &str, _: &[E]) -> Result<Vec<E>, String> {
        let line = self.lines.next().ok_or("missing prover row")?;
        let s = line
            .strip_prefix(&format!("P {label} "))
            .ok_or("wrong prover row")?;
        serde_json::from_str(s).map_err(|e| e.to_string())
    }
    fn roll(&mut self, label: &str) -> Result<E, String> {
        let line = self.lines.next().ok_or("missing roll")?;
        let s = line
            .strip_prefix(&format!("V {label} "))
            .ok_or("wrong roll")?;
        let mut xs = Vec::new();
        for str in s.split(' ') {
            if xs.len() == 3 || str.len() != 6 || !str.bytes().all(|c| c.is_ascii_digit()) {
                return Err("bad dice tape".into());
            }
            let n = str.parse::<u32>().map_err(|e| e.to_string())?;
            if n < P as u32 {
                xs.push(n)
            }
        }
        E::new(xs.try_into().map_err(|_| "incomplete dice tape")?)
    }
}
fn main() -> Result<(), String> {
    let a = Args::parse();
    let w = Fp32Weights::load_llama2c_bin(&a.model)?.quantize_milli();
    let book = Book::new(&w)?;
    if a.book {
        return book
            .print(&mut io::stdout().lock())
            .map_err(|e| e.to_string());
    }
    if let Some(path) = a.replay {
        let doc = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let (_, body) = doc
            .split_once("\n```text\nSTATEMENT ")
            .ok_or("missing statement")?;
        let (statement, rest) = body.split_once('\n').ok_or("incomplete statement")?;
        let statement: Statement = serde_json::from_str(statement).map_err(|e| e.to_string())?;
        if a.tokens != statement.tokens {
            return Err("unexpected public prompt".into());
        }
        let logits = if let Some(f) = a.logits {
            serde_json::from_reader(std::fs::File::open(f).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?
        } else {
            statement.logits
        };
        let (first, rest) = rest.split_once("END PACKET\n").ok_or("unfinished packet")?;
        let p: Packet =
            serde_json::from_str(first.strip_prefix("PACKET\n").ok_or("missing packet")?)
                .map_err(|e| e.to_string())?;
        let (msgs, tail) = rest.split_once("\n```\n").ok_or("unfinished transcript")?;
        if tail
            .lines()
            .any(|s| s.starts_with("P ") || s.starts_with("V "))
        {
            return Err("trailing protocol messages".into());
        }
        let mut c = Replay {
            lines: msgs.lines(),
        };
        run(&book, &a.tokens, &logits, &p, &mut c)?;
        if c.lines.next().is_some() {
            return Err("extra protocol rows".into());
        }
        println!("ACCEPT recorded challenges, {} public logits", logits.len());
        return Ok(());
    }
    let t = execute_forward_pass_by_worksheets_with_mode(
        &w,
        &a.tokens,
        OutputMode::LastPosition,
        &[0; 32],
    )
    .map_err(str::to_string)?;
    let p = Packet::prepare(&book, &t)?;
    println!("# Worked decimal forward-pass verification\n");
    println!("The book contains {} integers in {} dyadic slots. The prompt is {:?}. Output token {} has raw logit {}. The crowd used {} worksheets.\n",
        book.active,book.padded(),a.tokens,t.top1_per_pos[0],t.last_pos_logits[t.top1_per_pos[0]],t.total_worksheets);
    println!("{} Each P row gives coefficients or openings in the cubic basis. Each V row lists six-digit groups in roll order. Polynomial coefficients start at the constant. The packet precedes every challenge.\n",
        if a.dice{"The operator entered the dice groups."}else{"These reproducible simulated dice are for arithmetic practice only."});
    println!(
        "```text\nSTATEMENT {}",
        serde_json::to_string(&Statement {
            tokens: a.tokens.clone(),
            logits: t.last_pos_logits.clone()
        })
        .unwrap()
    );
    println!("PACKET");
    let data = serde_json::to_string(&p).unwrap();
    // Wrap the printable numerical first flight at JSON separators.
    let mut line = 0;
    for part in data.split_inclusive(',') {
        print!("{part}");
        line += part.len();
        if line >= 110 {
            println!();
            line = 0
        }
    }
    println!("\nEND PACKET");
    let mut c = Live {
        physical: a.dice,
        state: 0x123456789abcdef,
        rolls: 0,
        polys: 0,
    };
    run(&book, &a.tokens, &t.last_pos_logits, &p, &mut c)?;
    println!(
        "```\n\nACCEPT. {} polynomial rounds and {} extension-field draws.",
        c.polys, c.rolls
    );
    Ok(())
}
