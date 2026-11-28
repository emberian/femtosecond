use clap::{Parser,Subcommand,ValueEnum};
use femtosecond::{accumulator::{commit_model_weights,verify,Checkpoint,ModelManifest,StepAccumulator,WeightState},model::{Fp32Weights,Tokenizer}};
use std::{fs,path::PathBuf,time::Instant};
#[derive(Parser)]
#[command(about="Commit a quantized model and verify incremental inference checkpoints")]
struct Cli{#[command(subcommand)] cmd:Command}
#[derive(Clone,Copy,ValueEnum)]
enum Mode{LastPosition,AllPositions}
#[derive(Subcommand)]
enum Command{
    CommitModel{#[arg(long)]model:PathBuf,#[arg(long)]out:PathBuf,#[arg(long)]state:PathBuf},
    ProveRun{
        #[arg(long)]model:PathBuf,#[arg(long)]tokenizer:PathBuf,#[arg(long)]w_state:PathBuf,#[arg(long)]prompt:String,
        /// Number of completed transformer layers (zero certifies the embedding).
        #[arg(long)]checkpoint_after_layer:Option<usize>,#[arg(long,value_enum,default_value="last-position")]output_mode:Mode,
        /// Resume a published checkpoint using its saved activation array.
        #[arg(long,requires="resume_boundary")]resume:Option<PathBuf>,#[arg(long,requires="resume")]resume_boundary:Option<PathBuf>,
        /// Save the current activation array for a later resume.
        #[arg(long,requires="checkpoint_after_layer")]boundary_state:Option<PathBuf>,#[arg(long)]out:PathBuf,
    },
    Verify{#[arg(long)]manifest:PathBuf,#[arg(long)]proof:PathBuf},
}
fn main()->Result<(),Box<dyn std::error::Error>>{
    let cli=Cli::parse();let start=Instant::now();
    match cli.cmd{
        Command::CommitModel{model,out,state}=>{
            let w=Fp32Weights::load_llama2c_bin(&model)?.quantize_milli();let s=commit_model_weights(&w)?;
            let commit=start.elapsed();s.save(&state)?;fs::write(out,serde_json::to_string_pretty(&s.manifest)?+"\n")?;
            println!("root={} commitment_ms={} total_ms={}",s.manifest.root,commit.as_millis(),start.elapsed().as_millis());
        }
        Command::ProveRun{model,tokenizer,w_state,prompt,checkpoint_after_layer,output_mode,resume,resume_boundary,boundary_state,out}=>{
            let w=Fp32Weights::load_llama2c_bin(&model)?.quantize_milli();let state=WeightState::load(&w_state)?;
            let tokens=Tokenizer::load_llama2c(&tokenizer,w.cfg.vocab_size)?.encode(&prompt,true)?;
            let stop=match checkpoint_after_layer{Some(l) if l<=w.cfg.n_layers=>l+1,Some(_)=>return Err("layer count exceeds model depth".into()),None=>w.cfg.n_layers+2};
            let all=matches!(output_mode,Mode::AllPositions);
            let mut run=if let Some(path)=resume{
                let pf=Checkpoint::from_bytes(&fs::read(path)?)?;
                if !pf.tokens().iter().copied().eq(tokens.iter().map(|&x|x as u64))||pf.all_positions()!=all{return Err("resume instance mismatch".into())}
                StepAccumulator::resume(&w,&state,pf,&fs::read(resume_boundary.unwrap())?)?
            }else{StepAccumulator::new(&w,&state,&tokens,all)?};
            if stop<run.steps(){return Err("requested prefix precedes resume checkpoint".into())}
            while run.steps()<stop{let tick=Instant::now();run.advance()?;eprintln!("step={} reduction_and_openings_ms={}",run.steps()-1,tick.elapsed().as_millis());}
            let pf=run.checkpoint()?;if let Some(path)=boundary_state{fs::write(path,run.boundary_state()?)?}
            let bytes=pf.to_bytes();fs::write(out,&bytes)?;
            println!("steps={} proof_bytes={} total_ms={}",pf.steps(),bytes.len(),start.elapsed().as_millis());
        }
        Command::Verify{manifest,proof}=>{
            let m:ModelManifest=serde_json::from_slice(&fs::read(manifest)?)?;let pf=Checkpoint::from_bytes(&fs::read(proof)?)?;
            verify(&m,&pf)?;
            println!("verified steps={} tokens={:?} logits={} boundary={} total_ms={}",pf.steps(),pf.tokens(),pf.logits().len(),hex::encode(pf.boundary()),start.elapsed().as_millis());
        }
    }Ok(())
}
