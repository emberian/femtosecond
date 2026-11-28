use clap::{Parser, Subcommand, ValueEnum};
use femtosecond::{
    accumulator::{
        commit_model_weights, size_report, verify, verify_extension, Checkpoint, ModelManifest, StepAccumulator, WeightState,
    },
    model::{Fp32Weights, Tokenizer},
};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};
#[derive(Parser)]
#[command(about = "Commit a quantized model and verify incremental inference checkpoints")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}
#[derive(Clone, Copy, ValueEnum)]
enum Mode {
    LastPosition,
    AllPositions,
}
#[derive(Subcommand)]
enum Command {
    CommitModel {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        state: PathBuf,
    },
    ProveRun {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        w_state: PathBuf,
        #[arg(long)]
        prompt: String,
        /// Number of completed transformer layers (zero certifies the embedding).
        #[arg(long)]
        checkpoint_after_layer: Option<usize>,
        #[arg(long, value_enum, default_value = "last-position")]
        output_mode: Mode,
        /// Resume a published checkpoint, or a bare head, using its saved activation array.
        #[arg(long, requires = "resume_boundary")]
        resume: Option<PathBuf>,
        #[arg(long, requires = "resume")]
        resume_boundary: Option<PathBuf>,
        /// Save the current activation array for a later resume.
        #[arg(long, requires = "checkpoint_after_layer")]
        boundary_state: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        /// Also publish the bounded head (the checkpoint without its step records) after every step.
        #[arg(long)]
        head_out: Option<PathBuf>,
    },
    Verify {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        proof: PathBuf,
        /// A head this verifier already checked. Only the step records after it are then read.
        #[arg(long)]
        from: Option<PathBuf>,
    },
    /// Drop the step records of a checkpoint and keep its bounded head.
    Head {
        #[arg(long)]
        proof: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Verify a checkpoint and print its byte accounting by component as JSON.
    Inspect {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        proof: PathBuf,
    },
}
// Readers opening the public path always see one complete prefix.
fn publish(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let name = path
        .file_name()
        .ok_or_else(|| std::io::Error::other("missing output filename"))?;
    let mut temp = name.to_os_string();
    temp.push(format!(".{}.partial", std::process::id()));
    let temp = path.with_file_name(temp);
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = (|| {
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&temp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let start = Instant::now();
    match cli.cmd {
        Command::CommitModel { model, out, state } => {
            let w = Fp32Weights::load_llama2c_bin(&model)?.quantize_milli();
            let s = commit_model_weights(&w)?;
            let commit = start.elapsed();
            s.save(&state)?;
            fs::write(out, serde_json::to_string_pretty(&s.manifest)? + "\n")?;
            println!(
                "root={} commitment_ms={} total_ms={}",
                s.manifest.root,
                commit.as_millis(),
                start.elapsed().as_millis()
            );
        }
        Command::ProveRun {
            model,
            tokenizer,
            w_state,
            prompt,
            checkpoint_after_layer,
            output_mode,
            resume,
            resume_boundary,
            boundary_state,
            out,
            head_out,
        } => {
            let w = Fp32Weights::load_llama2c_bin(&model)?.quantize_milli();
            let state = WeightState::load(&w_state)?;
            let tokens =
                Tokenizer::load_llama2c(&tokenizer, w.cfg.vocab_size)?.encode(&prompt, true)?;
            let stop = match checkpoint_after_layer {
                Some(l) if l <= w.cfg.n_layers => l + 1,
                Some(_) => return Err("layer count exceeds model depth".into()),
                None => w.cfg.n_layers + 2,
            };
            let all = matches!(output_mode, Mode::AllPositions);
            let mut run = if let Some(path) = resume {
                let pf = Checkpoint::from_bytes(&fs::read(path)?)?;
                if !pf
                    .tokens()
                    .iter()
                    .copied()
                    .eq(tokens.iter().map(|&x| x as u64))
                    || pf.all_positions() != all
                {
                    return Err("resume instance mismatch".into());
                }
                // A standalone checkpoint is cheap to check before extending it.
                // A bare head cannot be checked here: its holder verified it.
                if pf.first() == 0 {
                    verify(&state.manifest, &pf)?;
                }
                StepAccumulator::resume(&w, &state, pf, &fs::read(resume_boundary.unwrap())?)?
            } else {
                StepAccumulator::new(&w, &state, &tokens, all)?
            };
            if stop < run.steps() {
                return Err("requested prefix precedes resume checkpoint".into());
            }
            loop {
                let tick = Instant::now();
                if run.steps() < stop {
                    run.advance()?;
                }
                let step_ms = tick.elapsed().as_millis();
                let pf = run.checkpoint()?;
                let bytes = pf.to_bytes();
                if run.steps() == stop {
                    if let Some(path) = &boundary_state {
                        publish(path, &run.boundary_state()?)?;
                    }
                }
                publish(&out, &bytes)?;
                let head = pf.without_records().to_bytes();
                if let Some(path) = &head_out {
                    publish(path, &head)?;
                }
                eprintln!(
                    "step={} reduction_and_openings_ms={} checkpoint_bytes={} head_bytes={} elapsed_ms={}",
                    run.steps() - 1,
                    step_ms,
                    bytes.len(),
                    head.len(),
                    start.elapsed().as_millis()
                );
                if run.steps() == stop {
                    break;
                }
            }
        }
        Command::Inspect { manifest, proof } => {
            let m: ModelManifest = serde_json::from_slice(&fs::read(manifest)?)?;
            let pf = Checkpoint::from_bytes(&fs::read(proof)?)?;
            println!("{}", serde_json::to_string_pretty(&size_report(&m, &pf)?)?);
        }
        Command::Head { proof, out } => {
            let pf = Checkpoint::from_bytes(&fs::read(proof)?)?;
            publish(&out, &pf.without_records().to_bytes())?;
        }
        Command::Verify {
            manifest,
            proof,
            from,
        } => {
            let m: ModelManifest = serde_json::from_slice(&fs::read(manifest)?)?;
            let pf = Checkpoint::from_bytes(&fs::read(proof)?)?;
            match from {
                Some(path) => {
                    let trusted = Checkpoint::from_bytes(&fs::read(path)?)?;
                    verify_extension(&m, trusted.head(), &pf)?
                }
                None => verify(&m, &pf)?,
            }
            let result = if pf.logits().is_empty() {
                format!("boundary={}", hex::encode(pf.boundary()))
            } else {
                let final_row = &pf.logits()[pf.logits().len() - m.config.vocab_size..];
                let (top, logit) = final_row
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, v)| *v)
                    .unwrap();
                format!(
                    "logits={} last_top_id={top} last_top_logit={logit}",
                    pf.logits().len()
                )
            };
            println!(
                "verified {} records={}..{} layers={}/{} mode={} tokens={:?} {result} total_ms={}",
                if pf.logits().is_empty() {
                    "prefix"
                } else {
                    "classifier"
                },
                pf.first(),
                pf.steps(),
                (pf.steps() - 1).min(m.config.n_layers),
                m.config.n_layers,
                if pf.all_positions() {
                    "all-positions"
                } else {
                    "last-position"
                },
                pf.tokens(),
                start.elapsed().as_millis()
            );
        }
    }
    Ok(())
}
