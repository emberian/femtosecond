//! Measure the exact worksheet arithmetic on pretrained llama2.c checkpoints.
use clap::Parser;
use femtosecond::intake::{blanch_expected_per_sheet, SketchedModel};
use femtosecond::model::{ExpPostcard, Fp32Weights, QuantizedWeights, Tokenizer, SCALE, SCALE_SQ};
use femtosecond::worksheet::*;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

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
const STEPS: usize = 6;
// Fixed keys reproduce an honest numerical experiment. Live clerks draw private keys.
const SEED: [u8; 32] = [71; 32];

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    tokenizer: PathBuf,
    /// Export a two-token layer-zero packet from the first prompt.
    #[arg(long)]
    sample_dir: Option<PathBuf>,
}

fn sha256(path: &Path) -> Result<String, String> {
    Ok(hex::encode(Sha256::digest(
        std::fs::read(path).map_err(|e| e.to_string())?,
    )))
}

fn top5(len: usize, cmp: impl Fn(usize, usize) -> std::cmp::Ordering) -> Vec<usize> {
    let mut ids: Vec<_> = (0..len).collect();
    let count = len.min(5);
    ids.select_nth_unstable_by(count - 1, |&a, &b| cmp(b, a).then(b.cmp(&a)));
    ids.truncate(count);
    ids
}

fn pearson(x: &[f32], y: &[i64]) -> f64 {
    let n = x.len() as f64;
    let mx = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let my = y.iter().map(|&v| v as f64).sum::<f64>() / n;
    let (mut xx, mut yy, mut xy) = (0., 0., 0.);
    for (&a, &b) in x.iter().zip(y) {
        let (a, b) = (a as f64 - mx, b as f64 - my);
        xx += a * a;
        yy += b * b;
        xy += a * b;
    }
    xy / (xx * yy).sqrt()
}

// Recover unscaled QK and PV exactly from Euclidean witnesses; the score
// scale cancels. This works for the last cached row as well as full prefill.
fn max_accumulators(trace: &CrowdExecutionTrace) -> (u64, u64) {
    let mut projection = trace
        .final_logits_z
        .iter()
        .map(|x| x.unsigned_abs())
        .max()
        .unwrap();
    let mut attention = 0;
    let kappa = trace.cfg.attn_scale_kappa();
    for l in &trace.layers {
        for v in [&l.q_z, &l.k_z, &l.v_z, &l.o_z, &l.w1_z, &l.w3_z, &l.w2_z] {
            projection = projection.max(v.iter().map(|x| x.unsigned_abs()).max().unwrap());
        }
        for head in &l.attn_heads {
            for row in &head.rows {
                for (&s, &r) in row.scores.iter().zip(&row.score_rems) {
                    attention =
                        attention.max(((s * SCALE_SQ + r - SCALE_SQ / 2) / kappa).unsigned_abs());
                }
            }
            for (&v, &r) in head.att_out.iter().zip(&head.att_out_rems) {
                attention = attention.max((v * SCALE + r - SCALE / 2).unsigned_abs());
            }
        }
    }
    (projection, attention)
}

fn piece_string(tok: &Tokenizer, mut prev: usize, tokens: &[usize]) -> String {
    let mut text = String::new();
    for &id in tokens {
        text.push_str(tok.decode_token(prev, id));
        prev = id;
    }
    text.replace('\n', "\\n").replace('|', "\\|")
}

fn export_packet(dir: &Path, w: &QuantizedWeights, tokens: &[usize]) -> Result<(), String> {
    let trace =
        execute_forward_pass_by_worksheets_with_mode(w, tokens, OutputMode::LastPosition, &SEED)?;
    let l = &trace.layers[0];
    let c = w.cfg;
    let pc = ExpPostcard::new();
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let write =
        |name: &str, text: String| std::fs::write(dir.join(name), text).map_err(|e| e.to_string());
    let pair = |name: &str, blank: String, filled: String| -> Result<(), String> {
        write(&format!("{name}-blank.md"), blank)?;
        write(&format!("{name}-completed.md"), filled)
    };
    pair(
        "matmul",
        trace.sample_rendered_sheet,
        trace.sample_completed_sheet,
    )?;
    let norm = &l.attn_norm[0];
    let nr = RmsNormRequest {
        id: norm.id,
        dim: c.dim,
        eps_int: c.rms_eps_int(),
        numerator: c.rms_numerator(),
        x_row: l.x_in[..c.dim].to_vec(),
        gamma: w.rms_att[..c.dim].to_vec(),
    };
    let filled = norm.render_completed_sheet(&nr);
    if &RmsNormResponse::parse_completed_sheet(&nr, &filled)? != norm {
        return Err("norm packet mismatch".into());
    }
    pair("rmsnorm", nr.render_human_sheet(), filled)?;
    let head = &l.attn_heads[0];
    let hs = c.head_size();
    let head0 = |x: &[i64], width| {
        x.chunks_exact(width)
            .flat_map(|row| row[..hs].iter().copied())
            .collect()
    };
    let ar = AttentionHeadRequest {
        id: head.id,
        head_idx: 0,
        head_size: hs,
        seq_len_t: tokens.len(),
        kappa: c.attn_scale_kappa(),
        q_head: head0(&l.q, c.dim),
        k_head: head0(&l.k, c.kv_dim()),
        v_head: head0(&l.v, c.kv_dim()),
        freq_real: w.freq_real[..tokens.len() * (hs / 2)].to_vec(),
        freq_imag: w.freq_imag[..tokens.len() * (hs / 2)].to_vec(),
    };
    let filled = head.render_completed_sheet(&ar);
    if &AttentionHeadResponse::parse_completed_sheet(&ar, &filled)? != head {
        return Err("attention packet mismatch".into());
    }
    pair("attention", ar.render_human_sheet(), filled)?;
    let gate = l.swiglu_tiles.last().unwrap();
    let from = gate.id.tile_m as usize * SWIGLU_BLOCK;
    let sr = SwiGluRequest {
        id: gate.id,
        h1: l.hb1[from..].to_vec(),
        h3: l.hb3[from..].to_vec(),
    };
    let filled = gate.render_completed_sheet(&sr);
    if &SwiGluResponse::parse_completed_sheet(&sr, &filled)? != gate {
        return Err("gate packet mismatch".into());
    }
    pair("swiglu", sr.render_human_sheet(), filled)?;
    write("exp-postcard.md", pc.render_reference_card())
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    let fp = Fp32Weights::load_llama2c_bin(&args.model)?;
    let tok = Tokenizer::load_llama2c(&args.tokenizer, fp.cfg.vocab_size)?;
    let w = fp.quantize_milli();
    if let Some(dir) = &args.sample_dir {
        export_packet(dir, &w, &tok.encode(PROMPTS[0], true)?[..2])?;
    }
    let model = SketchedModel::prepare(&w, &SEED)?;
    println!(
        "## {}",
        args.model
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Checkpoint")
    );
    println!(
        "\nCheckpoint SHA-256 `{}`. Tokenizer SHA-256 `{}`.\n",
        sha256(&args.model)?,
        sha256(&args.tokenizer)?
    );
    println!("| Prompt | Top-1 hits / T | Top-5 shared / 5T | Final Pearson r | Peak projection | Peak QK or PV |");
    println!("|---|---:|---:|---:|---:|---:|");
    let (mut top1_hits, mut positions, mut top5_shared) = (0usize, 0usize, 0usize);
    let mut peaks = (0, 0);
    let mut corr = 0.;
    let mut generated = Vec::new();
    let mut gen_agree = 0;
    let mut gen_total = 0;
    let mut whole = 0;
    for prompt in PROMPTS {
        let tokens = tok.encode(prompt, true)?;
        if tokens.len() + STEPS - 1 > w.cfg.seq_len {
            return Err("prompt exceeds checkpoint context".into());
        }
        let (mut cache, trace) =
            KvCache::prefill(&model, &tokens, OutputMode::AllPositions, &SEED)?;
        let (logits, top1) = fp.forward_fp32(&tokens);
        let hits = top1
            .iter()
            .zip(&trace.top1_per_pos)
            .filter(|(a, b)| a == b)
            .count();
        let mut overlap = 0;
        for (t, dec) in trace
            .final_logits_z
            .chunks_exact(w.cfg.vocab_size)
            .enumerate()
        {
            let prefix;
            let row = if t + 1 == tokens.len() {
                &logits
            } else {
                prefix = fp.forward_fp32(&tokens[..=t]).0;
                &prefix
            };
            let ft = top5(row.len(), |a, b| row[a].total_cmp(&row[b]));
            let dt = top5(dec.len(), |a, b| dec[a].cmp(&dec[b]));
            overlap += ft.iter().filter(|i| dt.contains(i)).count();
        }
        let r = pearson(&logits, &trace.last_pos_logits);
        corr += r;
        let (proj, att) = max_accumulators(&trace);
        peaks = (peaks.0.max(proj), peaks.1.max(att));
        println!(
            "| {} | {}/{} | {}/{} | {:.8} | {} | {} |",
            prompt,
            hits,
            tokens.len(),
            overlap,
            5 * tokens.len(),
            r,
            proj,
            att
        );
        top1_hits += hits;
        positions += tokens.len();
        top5_shared += overlap;
        let last = *tokens.last().unwrap();
        let mut f = vec![*top1.last().unwrap()];
        let mut d = vec![*trace.top1_per_pos.last().unwrap()];
        let mut replay_tokens = tokens.clone();
        let mut generated_logits = trace.last_pos_logits.clone();
        let mut run_peaks = (proj, att);
        let mut context = tokens;
        for _ in 1..STEPS {
            if f.last() != Some(&2) {
                context.push(*f.last().unwrap());
                f.push(*fp.forward_fp32(&context).1.last().unwrap());
            }
            if d.last() != Some(&2) {
                let step =
                    execute_decode_step_by_worksheets(&mut cache, *d.last().unwrap(), &SEED)?;
                replay_tokens.push(*d.last().unwrap());
                generated_logits.extend_from_slice(&step.last_pos_logits);
                let (proj, att) = max_accumulators(&step);
                run_peaks = (run_peaks.0.max(proj), run_peaks.1.max(att));
                d.push(step.top1_per_pos[0]);
            }
        }
        let replay = execute_forward_pass_by_worksheets_with_mode(
            &w,
            &replay_tokens,
            OutputMode::AllPositions,
            &SEED,
        )?;
        let offset = (trace.prompt_tokens.len() - 1) * w.cfg.vocab_size;
        if replay.final_logits_z[offset..] != generated_logits {
            return Err(format!("KV replay mismatch for {prompt}"));
        }
        gen_agree += f.iter().zip(&d).filter(|(a, b)| a == b).count();
        gen_total += f.len().max(d.len());
        whole += usize::from(f == d);
        generated.push((
            piece_string(&tok, last, &f),
            piece_string(&tok, last, &d),
            f,
            d,
            run_peaks,
        ));
    }
    println!(
        "| **Suite** | **{}/{} ({:.2}%)** | **{}/{} ({:.2}%)** | **{:.8}** | **{}** | **{}** |",
        top1_hits,
        positions,
        100. * top1_hits as f64 / positions as f64,
        top5_shared,
        5 * positions,
        20. * top5_shared as f64 / positions as f64,
        corr / PROMPTS.len() as f64,
        peaks.0,
        peaks.1
    );
    println!("\n| Prompt | FP32 continuation | Worksheet continuation | FP32 token IDs | Worksheet token IDs | Run peak projection | Run peak QK or PV |\n|---:|---|---|---|---|---:|---:|");
    for (i, (f, d, fi, di, (proj, att))) in generated.iter().enumerate() {
        println!(
            "| {} | `{}` | `{}` | {:?} | {:?} | {proj} | {att} |",
            i + 1,
            f,
            d,
            fi,
            di
        );
    }
    let run_peaks = generated
        .iter()
        .fold((0, 0), |(p, a), (_, _, _, _, (proj, att))| {
            (p.max(*proj), a.max(*att))
        });
    println!("\nRun maxima including decode: {} for projections and {} for QK or PV. All generated-position worksheet logit vectors matched full-prefix replay exactly.",run_peaks.0,run_peaks.1);
    println!("\nIdentical continuations {whole}/10. Aligned generated token matches {gen_agree}/{gen_total}.");
    println!("\nWorksheet barriers per layer 12. Final norm, classifier and reduction add 3. Forward depth **{}**.",12*w.cfg.n_layers+3);
    let tree_depth = |n: usize| n.div_ceil(BK).next_power_of_two().ilog2() as usize;
    let per_layer = 8 + 3 * tree_depth(w.cfg.dim) + tree_depth(w.cfg.hidden_dim);
    println!(
        "With binary reduction rounds: {per_layer} per layer, {} per forward pass.",
        per_layer * w.cfg.n_layers + 2 + tree_depth(w.cfg.dim)
    );
    println!("\n| Columns | Worker | Freivalds | Blanch M=8 | Blanch M=16 | Sketch |\n|---:|---:|---:|---:|---:|---:|");
    for c in [8, 1] {
        println!(
            "| {c} | {} | {} | {} | {} | {} |",
            BM * BK * c,
            BM * BK + (BM + BK) * c,
            blanch_expected_per_sheet(BM, BK, c, 8, 0.),
            blanch_expected_per_sheet(BM, BK, c, 16, 0.),
            (BK + BM) * c
        );
    }
    Ok(())
}
