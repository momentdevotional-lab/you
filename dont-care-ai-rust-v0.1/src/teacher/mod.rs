//! `teacher` CLI: audit, import, transfer, distill, run, status.
//!
//! `audit` and `status` are executed against real data. `transfer` and
//! `import` refuse to run and explain why, because the measured teachers are
//! incompatible with the student (see `docs/TRANSFER_BLOCKED.md`). Refusing is
//! the honest behaviour; silently doing nothing, or shape-matching with random
//! projections, would not be.

pub mod compatibility;
pub mod metadata;

use compatibility::{audit, known_teachers, StudentArch, Verdict};
use metadata::parse_config_json;
use std::env;
use std::fs;
use std::process::ExitCode;

fn usage() {
    println!("teacher subcommands:");
    println!("  audit [--config FILE ...]   compare teacher config.json against the student");
    println!("  status                      what data and checkpoints exist right now");
    println!("  transfer                    attempt direct weight transfer (refuses if incompatible)");
    println!("  import                      import teacher tensors into a student checkpoint (refuses)");
    println!("  distill --data FILE         response-level distillation summary");
    println!("  run --mode hybrid           pick the best valid method and report it");
}

fn student_line(s: &StudentArch) {
    println!("  student      d={} L={} heads={} kv={} ffn={} vocab={} head_dim={}",
        s.hidden_size, s.num_layers, s.num_heads, s.num_kv_heads, s.ffn_size,
        s.vocab_size, s.head_dim);
}

fn audit_cmd(rest: &[String]) -> ExitCode {
    let student = StudentArch::from_config();
    println!("teacher audit");
    student_line(&student);

    let mut files = Vec::new();
    let mut i = 0;
    while i < rest.len() {
        if rest[i] == "--config" && i + 1 < rest.len() {
            files.push(rest[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
    }

    let mut teachers = known_teachers();
    if !files.is_empty() {
        teachers.clear();
        for f in &files {
            match fs::read_to_string(f) {
                Ok(body) => match parse_config_json(f, &body) {
                    Ok(t) => teachers.push(t),
                    Err(e) => {
                        eprintln!("{f}: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                Err(e) => {
                    eprintln!("{f}: cannot read: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    let mut any_compatible = false;
    for t in &teachers {
        println!();
        println!("teacher {}", t.name);
        println!("  d={} L={} heads={} kv={} ffn={} vocab={} head_dim={}",
            t.hidden_size, t.num_layers, t.num_heads, t.num_kv_heads, t.ffn_size,
            t.vocab_size, t.head_dim);
        println!("  rope={} rmsnorm={} swiglu={} hybrid={} gated_attn_out={}",
            t.rope, t.rmsnorm, t.swiglu, t.hybrid_attention, t.gated_attn_output);
        match audit(t, &student) {
            Verdict::Compatible => {
                any_compatible = true;
                println!("  verdict      COMPATIBLE (per-tensor shape checks still required)");
            }
            Verdict::Incompatible(reasons) => {
                println!("  verdict      INCOMPATIBLE ({})", reasons.len());
                for r in reasons {
                    println!("    - {}", r.describe());
                }
            }
        }
    }

    println!();
    if any_compatible {
        println!("at least one teacher is structurally compatible; weight transfer is admissible");
        ExitCode::SUCCESS
    } else {
        println!("no compatible teacher: direct weight transfer is BLOCKED, use response distillation");
        ExitCode::SUCCESS
    }
}

fn status_cmd() -> ExitCode {
    let student = StudentArch::from_config();
    println!("teacher status");
    student_line(&student);
    println!("  student params (arch.rs) 150004736");
    for (label, path) in [
        ("regen prompts", "training/data/bank/regen_prompts.jsonl"),
        ("phi answers", "training/data/bank/regen_phi_partial.jsonl"),
        ("qwen answers", "training/data/bank/regen_qwen_partial.jsonl"),
        ("questions", "training/data/bank/questions.jsonl"),
        ("teacher answers", "training/data/bank/phi4_answers_full.jsonl"),
    ] {
        match count_lines(path) {
            Some(n) => println!("  {label:16} {n:>6} rows  ({path})"),
            None => println!("  {label:16}      -        ({path} not found)"),
        }
    }
    println!("  rust checkpoints  none known (no DCAICKP2 trained file in the repo)");
    ExitCode::SUCCESS
}

fn count_lines(path: &str) -> Option<usize> {
    let body = fs::read_to_string(path).ok()?;
    Some(body.lines().filter(|l| !l.trim().is_empty()).count())
}

fn refuse_transfer() -> ExitCode {
    let student = StudentArch::from_config();
    println!("teacher transfer");
    student_line(&student);
    let worst = known_teachers();
    let mut n = 0;
    for t in &worst {
        if let Verdict::Incompatible(reasons) = audit(t, &student) {
            n += reasons.len();
            println!("  {}: {} mismatches", t.name, reasons.len());
            for r in reasons.iter().take(3) {
                println!("    - {}", r.describe());
            }
        }
    }
    eprintln!();
    eprintln!("REFUSED: {n} structural mismatches across {} teachers.", worst.len());
    eprintln!("Copying these weights would produce correctly-shaped random tensors.");
    eprintln!("Use `teacher run --mode hybrid` (response distillation) instead.");
    eprintln!("See docs/TRANSFER_BLOCKED.md for the measured table.");
    ExitCode::FAILURE
}

fn distill_cmd(rest: &[String]) -> ExitCode {
    let mut i = 0;
    let mut data: Option<String> = None;
    while i < rest.len() {
        if rest[i] == "--data" && i + 1 < rest.len() {
            data = Some(rest[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
    }
    let Some(path) = data else {
        eprintln!("distill: --data FILE is required");
        return ExitCode::FAILURE;
    };
    let body = match fs::read_to_string(&path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("distill: cannot read {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let rows = body.lines().filter(|l| l.trim_start().starts_with('{')).count();
    println!("distill plan: {rows} examples from {path}");
    println!("  this module reports the plan only; training runs via `train`/`train2`");
    println!("  the Python pipeline (training/train_150m.py) is the measured path today");
    ExitCode::SUCCESS
}

fn run_cmd(rest: &[String]) -> ExitCode {
    let mode = rest
        .iter()
        .position(|a| a == "--mode")
        .and_then(|i| rest.get(i + 1))
        .map(|s| s.as_str())
        .unwrap_or("hybrid");
    let student = StudentArch::from_config();
    let teachers = known_teachers();
    let compatible: Vec<_> = teachers
        .iter()
        .filter(|t| matches!(audit(t, &student), Verdict::Compatible))
        .collect();

    println!("teacher run --mode {mode}");
    println!("  teachers found     {}", teachers.len());
    println!("  weight-compatible  {}", compatible.len());
    let method = if compatible.is_empty() {
        "response_distillation"
    } else {
        "direct_weight_transfer"
    };
    println!("  selected method    {method}");
    if mode == "weight" && method != "direct_weight_transfer" {
        eprintln!("mode=weight requested but no compatible teacher exists");
        return ExitCode::FAILURE;
    }
    println!("  next step          {}", if method == "response_distillation" {
        "generate teacher answers, build verified dataset, train the student"
    } else {
        "map tensors, verify numerically, reload and compare"
    });
    ExitCode::SUCCESS
}

pub fn teacher_cli(args: &[String]) -> ExitCode {
    if args.is_empty() {
        usage();
        return ExitCode::SUCCESS;
    }
    match args[0].as_str() {
        "audit" => audit_cmd(&args[1..]),
        "status" => status_cmd(),
        "transfer" | "import" => refuse_transfer(),
        "distill" => distill_cmd(&args[1..]),
        "run" => run_cmd(&args[1..]),
        "-h" | "--help" | "help" => {
            usage();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("unknown teacher subcommand '{other}'");
            usage();
            let _ = env::var("CARGO_PKG_NAME");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn transfer_refuses_and_fails() {
        assert_eq!(refuse_transfer(), ExitCode::FAILURE);
    }

    #[test]
    fn run_picks_distillation_because_nothing_is_compatible() {
        assert_eq!(run_cmd(&v(&["--mode", "hybrid"])), ExitCode::SUCCESS);
        // Asking specifically for weight transfer must fail, not silently pass.
        assert_eq!(run_cmd(&v(&["--mode", "weight"])), ExitCode::FAILURE);
    }

    #[test]
    fn distill_requires_data() {
        assert_eq!(distill_cmd(&[]), ExitCode::FAILURE);
        assert_eq!(distill_cmd(&v(&["--data", "/definitely/not/here.jsonl"])), ExitCode::FAILURE);
    }

    #[test]
    fn audit_with_missing_config_fails() {
        assert_eq!(audit_cmd(&v(&["--config", "/nope/config.json"])), ExitCode::FAILURE);
    }

    #[test]
    fn status_runs() {
        assert_eq!(status_cmd(), ExitCode::SUCCESS);
    }

    #[test]
    fn known_subcommands_do_not_panic() {
        for sub in ["audit", "status", "distill", "run", "transfer", "import", "help"] {
            let _ = teacher_cli(&v(&[sub]));
        }
        assert_eq!(teacher_cli(&v(&["bogus"])), ExitCode::FAILURE);
    }
}