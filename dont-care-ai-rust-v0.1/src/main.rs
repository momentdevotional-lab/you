mod config;
pub mod arch;
mod core;
pub mod model;
pub mod tensor;
pub mod fast;
mod bpe;
pub mod realtime;
pub mod tools;
pub mod sandbox;
pub mod computer;
pub mod checkpoint_v4;
pub mod train_transformer;
pub mod agent;
pub mod search;
pub mod webresearch;
mod reasoning;
mod coding;
pub mod data;
pub mod checkpoint;
pub mod openrouter;
pub mod train;
pub mod generate;
pub mod eval;
pub mod harvest_docs;
pub mod voice;
pub mod teacher;

use std::{env, process::ExitCode};
use std::io::Write;
const VERSION: &str = env!("CARGO_PKG_VERSION");

fn help() {
    println!(
        "Don't Care AI {VERSION}\n\nUSAGE:\n  dont-care-ai [--help] [--version] [--config PATH]\n  dont-care-ai train2 --data FILE.jsonl [--config P] [--out DIR] [--steps N] [--lr F]\n                     [--seed N] [--clip F] [--eval-every N] [--resume FILE]\n  dont-care-ai distill --prompts FILE.txt --out FILE.jsonl [--model ID]\n                       [--endpoint URL] [--api-key-env NAME | --no-api-key]\n                       [--domain general|coding|math|cybersecurity|web|automation]\n                       [--limit N] [--max-tokens N] [--temperature F] [--category NAME]\n                       [--system TEXT] [--append]\n  dont-care-ai voice transcribe --input AUDIO [--out TRANSCRIPT.txt]\n  dont-care-ai voice speak --text TEXT --out REPLY.wav [--voice NAME]\n  dont-care-ai voice reply --ckpt FILE --tokenizer FILE --out REPLY.wav\n                           [--input AUDIO | --seconds N] [--voice NAME] [--max-new N]\n  dont-care-ai computer [check|exec|write|read|ls|launch|screenshot|vnc]\n  dont-care-ai tool --request JSON [--store FILE]\n  dont-care-ai web --query TEXT [--limit N] [--read IDX]\n  dont-care-ai harvest [--out FILE.jsonl] [--std-version V]\n  dont-care-ai generate --ckpt FILE --tokenizer FILE --prompt TEXT [--max-new N]\n                      [--greedy | --temp F --top-k N] [--tool-with JSON]\n  dont-care-ai train [--out DIR] [--steps N] [--lr F] [--seed N] [--clip F]\n                      [--data FILE.jsonl] [--resume FILE]\n\n`distill` sends prompts to an OpenAI-compatible teacher and writes student-trainer JSONL.\n`voice reply` records or transcribes speech, runs the local checkpoint, and synthesizes a spoken answer."
    );
}

fn arg_opt(args: &[String], key: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].clone())
}

fn domain_prompt(domain: &str) -> Option<&'static str> {
    match domain {
        "general" => Some(
            "Answer accurately and clearly. State uncertainty rather than inventing facts.",
        ),
        "coding" => Some(
            "Solve the programming task with correct, secure, idiomatic code. Explain assumptions and include focused tests when useful.",
        ),
        "math" => Some(
            "Solve the mathematics problem step by step, check the result, and clearly state assumptions and the final answer.",
        ),
        "cybersecurity" => Some(
            "Help with defensive cybersecurity, authorized testing, secure configuration, and remediation. Keep guidance within lawful authorized environments; refuse instructions that enable unauthorized access, theft, persistence, or harm.",
        ),
        "web" => Some(
            "Build accessible, responsive, secure websites. Provide complete relevant code, explain file placement, and note how to test the result.",
        ),
        "automation" => Some(
            "Design reliable, least-privilege automations with validation, bounded retries, safe failure behavior, logging, and clear rollback guidance.",
        ),
        _ => None,
    }
}

fn distill_cmd(args: &[String]) -> ExitCode {
    let Some(prompts_path) = arg_opt(args, "--prompts") else {
        eprintln!("distill: --prompts FILE.txt is required");
        return ExitCode::FAILURE;
    };
    let Some(out_path) = arg_opt(args, "--out") else {
        eprintln!("distill: --out FILE.jsonl is required");
        return ExitCode::FAILURE;
    };
    let prompts_text = match std::fs::read_to_string(&prompts_path) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("distill: cannot read prompts: {error}");
            return ExitCode::FAILURE;
        }
    };
    let prompts: Vec<(usize, &str)> = prompts_text
        .lines()
        .enumerate()
        .filter_map(|(index, line)| {
            let prompt = line.trim();
            (!prompt.is_empty()).then_some((index + 1, prompt))
        })
        .collect();
    if prompts.is_empty() {
        eprintln!("distill: prompt file has no nonblank lines");
        return ExitCode::FAILURE;
    }
    if let Some((line, _)) = prompts.iter().find(|(_, prompt)| prompt.len() < 4 || prompt.len() > 8_000) {
        eprintln!("distill: prompt line {line} must be between 4 and 8000 bytes");
        return ExitCode::FAILURE;
    }

    let model = arg_opt(args, "--model")
        .unwrap_or_else(|| openrouter::TEACHER_MODEL.to_string());
    let endpoint = arg_opt(args, "--endpoint")
        .unwrap_or_else(|| openrouter::API_URL.to_string());
    let limit = match arg_opt(args, "--limit") {
        Some(value) => match value.parse::<usize>() {
            Ok(value) if (1..=200).contains(&value) => value,
            _ => {
                eprintln!("distill: --limit must be between 1 and 200");
                return ExitCode::FAILURE;
            }
        },
        None => 20,
    };
    let max_tokens = match arg_opt(args, "--max-tokens") {
        Some(value) => match value.parse::<u32>() {
            Ok(value) if value > 0 => value,
            _ => {
                eprintln!("distill: --max-tokens must be a positive integer");
                return ExitCode::FAILURE;
            }
        },
        None => 384,
    };
    let temperature = match arg_opt(args, "--temperature") {
        Some(value) => match value.parse::<f32>() {
            Ok(value) if value.is_finite() && (0.0..=2.0).contains(&value) => value,
            _ => {
                eprintln!("distill: --temperature must be between 0 and 2");
                return ExitCode::FAILURE;
            }
        },
        None => 0.3,
    };
    let api_key_env = if args.iter().any(|arg| arg == "--no-api-key") {
        None
    } else {
        Some(arg_opt(args, "--api-key-env").unwrap_or_else(|| {
            if endpoint == openrouter::API_URL {
                "OPENROUTER_API_KEY".to_string()
            } else {
                "API_KEY".to_string()
            }
        }))
    };
    let mut teacher_cfg = openrouter::TeacherConfig::default();
    teacher_cfg.model = model.clone();
    teacher_cfg.endpoint = endpoint.clone();
    teacher_cfg.api_key_env = api_key_env;
    teacher_cfg.max_requests = limit;
    teacher_cfg.max_tokens = max_tokens;
    teacher_cfg.temperature = temperature;
    teacher_cfg.max_retries = 2;
    if let Err(error) = teacher_cfg.validate() {
        eprintln!("distill: {error}");
        return ExitCode::FAILURE;
    }
    let mut teacher = match openrouter::TeacherClient::from_env(teacher_cfg) {
        Ok(client) => client,
        Err(error) => {
            eprintln!("distill: {error}");
            return ExitCode::FAILURE;
        }
    };
    let domain = arg_opt(args, "--domain").unwrap_or_else(|| "general".into());
    let Some(domain_system) = domain_prompt(&domain) else {
        eprintln!("distill: unsupported --domain; choose general, coding, math, cybersecurity, web, or automation");
        return ExitCode::FAILURE;
    };
    let system = arg_opt(args, "--system").unwrap_or_else(|| domain_system.into());
    let category = arg_opt(args, "--category").unwrap_or_else(|| domain.clone());
    if category.trim().is_empty() || system.trim().is_empty() {
        eprintln!("distill: --category and --system must not be empty");
        return ExitCode::FAILURE;
    }

    let append = args.iter().any(|arg| arg == "--append");
    let output_exists = std::path::Path::new(&out_path).exists();
    let existing_count = if append && output_exists {
        match data::load_jsonl(&out_path) {
            Ok(rows) => rows.len(),
            Err(error) => {
                eprintln!("distill: cannot append to invalid dataset: {error}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        0
    };
    let needs_separator = if append && output_exists {
        match std::fs::read(&out_path) {
            Ok(bytes) => !bytes.is_empty() && !bytes.ends_with(b"\n"),
            Err(error) => {
                eprintln!("distill: cannot inspect existing output: {error}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        false
    };
    if !append && output_exists {
        eprintln!("distill: output already exists; choose another path or pass --append");
        return ExitCode::FAILURE;
    }
    if let Some(parent) = std::path::Path::new(&out_path)
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
    {
        if let Err(error) = std::fs::create_dir_all(parent) {
            eprintln!("distill: cannot create output directory: {error}");
            return ExitCode::FAILURE;
        }
    }
    let output = if append {
        std::fs::OpenOptions::new().create(true).append(true).open(&out_path)
    } else {
        std::fs::OpenOptions::new().write(true).create_new(true).open(&out_path)
    };
    let output = match output {
        Ok(file) => file,
        Err(error) => {
            eprintln!("distill: cannot open output: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut writer = std::io::BufWriter::new(output);
    if needs_separator {
        if let Err(error) = writer.write_all(b"\n") {
            eprintln!("distill: failed to separate appended JSONL rows: {error}");
            return ExitCode::FAILURE;
        }
    }
    println!(
        "teacher: {model} via {endpoint}; processing at most {} of {} prompts",
        prompts.len().min(limit),
        prompts.len()
    );

    for (index, (line_number, prompt)) in prompts.iter().take(limit).enumerate() {
        let response = match teacher.complete(&system, prompt) {
            Ok(response) => response,
            Err(error) => {
                eprintln!("distill: teacher request failed at prompt line {line_number}: {error}");
                return ExitCode::FAILURE;
            }
        };
        let example = data::Example {
            id: format!("teacher-{:08}", existing_count + index + 1),
            category: category.clone(),
            prompt: (*prompt).to_string(),
            response,
            teacher_model: model.clone(),
            generation_metadata: format!(
                "{{\"endpoint\":{},\"temperature\":{},\"max_tokens\":{}}}",
                jstr(&endpoint),
                temperature,
                max_tokens
            ),
            provenance: format!("teacher-api:{endpoint}"),
        };
        if let Err(error) = example.validate() {
            eprintln!("distill: invalid teacher answer for prompt line {line_number}: {error}");
            return ExitCode::FAILURE;
        }
        if let Err(error) = writeln!(writer, "{}", example.to_jsonl()).and_then(|()| writer.flush()) {
            eprintln!("distill: failed to persist prompt line {line_number}: {error}");
            return ExitCode::FAILURE;
        }
        println!("saved prompt {}/{}", index + 1, prompts.len().min(limit));
    }
    println!("dataset: {out_path}");
    ExitCode::SUCCESS
}

fn voice_cmd(args: &[String]) -> ExitCode {
    let Some(action) = args.first().map(String::as_str) else {
        eprintln!("voice: choose transcribe, speak, or reply");
        return ExitCode::FAILURE;
    };
    match action {
        "transcribe" => {
            let Some(input) = arg_opt(&args[1..], "--input") else {
                eprintln!("voice transcribe: --input AUDIO is required");
                return ExitCode::FAILURE;
            };
            if let Some(output) = arg_opt(&args[1..], "--out") {
                if let Err(error) =
                    voice::validate_transcript_destination(std::path::Path::new(&output))
                {
                    eprintln!("voice transcribe: {error}");
                    return ExitCode::FAILURE;
                }
            }
            println!("Audio is sent to OpenAI for transcription.");
            let transcript = match voice::transcribe_file(std::path::Path::new(&input)) {
                Ok(text) => text,
                Err(error) => {
                    eprintln!("voice transcribe: {error}");
                    return ExitCode::FAILURE;
                }
            };
            if let Some(output) = arg_opt(&args[1..], "--out") {
                if let Err(error) =
                    voice::save_transcript(std::path::Path::new(&output), &transcript)
                {
                    eprintln!("voice transcribe: {error}");
                    return ExitCode::FAILURE;
                }
            }
            println!("{transcript}");
            ExitCode::SUCCESS
        }
        "speak" => {
            let (Some(text), Some(output)) =
                (arg_opt(&args[1..], "--text"), arg_opt(&args[1..], "--out"))
            else {
                eprintln!("voice speak: --text TEXT and --out AUDIO.wav are required");
                return ExitCode::FAILURE;
            };
            let voice_name = arg_opt(&args[1..], "--voice").unwrap_or_else(|| "alloy".into());
            if let Err(error) = voice::validate_voice(&voice_name) {
                eprintln!("voice speak: {error}");
                return ExitCode::FAILURE;
            }
            println!("Text is sent to OpenAI for speech synthesis.");
            match voice::speak_to_file(
                &text,
                std::path::Path::new(&output),
                &voice_name,
            ) {
                Ok(()) => {
                    println!("speech audio saved to {output}");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("voice speak: {error}");
                    ExitCode::FAILURE
                }
            }
        }
        "reply" => {
            let (Some(checkpoint), Some(tokenizer), Some(output)) = (
                arg_opt(&args[1..], "--ckpt"),
                arg_opt(&args[1..], "--tokenizer"),
                arg_opt(&args[1..], "--out"),
            ) else {
                eprintln!("voice reply: --ckpt, --tokenizer, and --out are required");
                return ExitCode::FAILURE;
            };
            let input = arg_opt(&args[1..], "--input");
            let seconds = match arg_opt(&args[1..], "--seconds") {
                Some(value) => match value.parse::<u64>() {
                    Ok(seconds) if (1..=30).contains(&seconds) => Some(seconds),
                    _ => {
                        eprintln!("voice reply: --seconds must be between 1 and 30");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            if input.is_some() && seconds.is_some() {
                eprintln!("voice reply: use either --input AUDIO or --seconds, not both");
                return ExitCode::FAILURE;
            }
            let voice_name = arg_opt(&args[1..], "--voice").unwrap_or_else(|| "alloy".into());
            if let Err(error) = voice::validate_voice(&voice_name) {
                eprintln!("voice reply: {error}");
                return ExitCode::FAILURE;
            }
            let max_new = match arg_opt(&args[1..], "--max-new") {
                Some(value) => match value.parse::<usize>() {
                    Ok(tokens) if (1..=generate::MAX_NEW_TOKENS).contains(&tokens) => tokens,
                    _ => {
                        eprintln!("voice reply: --max-new must be between 1 and 200");
                        return ExitCode::FAILURE;
                    }
                },
                None => 80,
            };
            if let Err(error) = voice::validate_credentials() {
                eprintln!("voice reply: {error}");
                return ExitCode::FAILURE;
            }
            let output_path = std::path::Path::new(&output);
            if let Err(error) = voice::validate_speech_destination(output_path) {
                eprintln!("voice reply: {error}");
                return ExitCode::FAILURE;
            }
            let _checkpoint_summary = match generate::describe_checkpoint(&checkpoint) {
                Ok(description) => description,
                Err(error) => {
                    eprintln!("voice reply: cannot load checkpoint: {error}");
                    return ExitCode::FAILURE;
                }
            };
            println!("Voice audio is sent to OpenAI for transcription and speech synthesis.");
            let transcript = if let Some(input) = input {
                match voice::transcribe_file(std::path::Path::new(&input)) {
                    Ok(text) => text,
                    Err(error) => {
                        eprintln!("voice reply: transcription failed: {error}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                let seconds = seconds.unwrap_or(5);
                println!("Listening for {seconds} seconds...");
                match voice::capture_transcribe(seconds) {
                    Ok(text) => text,
                    Err(error) => {
                        eprintln!("voice reply: {error}");
                        return ExitCode::FAILURE;
                    }
                }
            };
            println!("You: {transcript}");
            let prompt = format!(
                "You are Don't Care AI. Respond helpfully and conversationally in concise spoken language.\n\nUser: {transcript}\nAssistant:"
            );
            let generated = match generate::generate(&checkpoint, &tokenizer, &prompt, max_new) {
                Ok(report) if !report.text.trim().is_empty() => report.text,
                Ok(_) => {
                    eprintln!("voice reply: the model generated an empty response");
                    return ExitCode::FAILURE;
                }
                Err(error) => {
                    eprintln!("voice reply: local generation failed: {error}");
                    return ExitCode::FAILURE;
                }
            };
            println!("Assistant: {}", generated.trim());
            if let Err(error) = voice::speak_to_file(
                generated.trim(),
                output_path,
                &voice_name,
            ) {
                eprintln!("voice reply: speech synthesis failed: {error}");
                return ExitCode::FAILURE;
            }
            match voice::play_file(output_path) {
                Ok(()) => {
                    println!("Spoken reply played (saved to {output}).");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("voice reply: {error}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!("voice: choose transcribe, speak, or reply");
            ExitCode::FAILURE
        }
    }
}

fn train_cmd(args: &[String]) -> ExitCode {
    let out = arg_opt(args, "--out").unwrap_or_else(|| "runs/pilot01".to_string());
    let steps: usize = arg_opt(args, "--steps").and_then(|v| v.parse().ok()).unwrap_or(300);
    let lr: f32 = arg_opt(args, "--lr").and_then(|v| v.parse().ok()).unwrap_or(3e-4);
    let seed: u64 = arg_opt(args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(42);
    let clip: f32 = arg_opt(args, "--clip").and_then(|v| v.parse().ok())
        .unwrap_or(train::MAX_GRAD_NORM);
    if let Err(e) = std::fs::create_dir_all(&out) {
        eprintln!("cannot create {out}: {e}");
        return ExitCode::FAILURE;
    }

    // Dataset source: an explicit JSONL file, or the built-in hand-authored
    // seeds.  `--data` is never silently ignored: a missing or unparsable file
    // is a hard failure, not a fallback to the seed corpus.
    let rows = match arg_opt(args, "--data") {
        Some(path) => match data::load_jsonl(&path) {
            Ok(r) => {
                println!("data: loaded {} examples from {path}", r.len());
                if r.is_empty() {
                    eprintln!("data file {path} contained zero examples");
                    return ExitCode::FAILURE;
                }
                r
            }
            Err(e) => {
                eprintln!("data: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => train::local_seed_examples(),
    };
    let n_seed = rows.len();
    let (clean, log) = data::clean(rows);
    let (tr, va, te) = data::split(&clean);
    println!("seed {n_seed} -> clean {} (dropped {})", clean.len(), log.len());
    let (ntr, ctr, cattr) = data::stats(&tr);
    println!("split: train {ntr} ({ctr} chars, {cattr} categories) / val {} / test {}",
             va.len(), te.len());
    for l in log.iter().take(5) { println!("  filter: {l}"); }

    let write = |name: &str, rows: &[data::Example]| {
        if let Err(e) = data::write_jsonl(&format!("{out}/{name}"), rows) {
            eprintln!("write {name}: {e}");
        }
    };
    write("train.jsonl", &tr);
    write("val.jsonl", &va);
    write("test.jsonl", &te);

    let bpe = match train::build_tokenizer(&tr, &format!("{out}/tokenizer.bpe")) {
        Ok(b) => b,
        Err(e) => { eprintln!("tokenizer: {e}"); return ExitCode::FAILURE; }
    };
    println!("tokenizer: vocab {} (ctx {})", bpe.vocab_size(), train::CTX);

    let resume = arg_opt(args, "--resume");
    match train::run(&out, &tr, &va, &bpe, steps, lr, seed, clip, resume.as_deref()) {
        Ok(r) => {
            println!("\n--- training report ---");
            println!("params            {}", r.params);
            println!("tokens seen       {}", r.tokens);
            println!("steps             {}", r.steps);
            println!("train loss        {:.4} -> {:.4}", r.train_loss_first, r.train_loss_last);
            println!("val loss          {:.4} -> {:.4}", r.val_loss_first, r.val_loss_last);
            println!("best val loss     {:.4}", r.best_val_loss);
            println!("best checkpoint   {}", r.best_checkpoint);
            println!("checkpoint bytes  {}", r.checkpoint_bytes);
            println!("fp16 / int8 / q4  {} / {} / {} bytes", r.fp16_bytes, r.int8_bytes, r.q4_bytes);
            println!("grad clip events  {}", r.grad_clip_events);
            println!("elapsed           {:.1}s", r.elapsed_secs);
            println!("note: pipeline validation only. No capability is claimed.");
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("training failed: {e}"); ExitCode::FAILURE }
    }
}

fn generate_cmd(args: &[String]) -> ExitCode {
    let ckpt = match arg_opt(args, "--ckpt") {
        Some(v) => v,
        None => { eprintln!("generate: --ckpt FILE is required"); return ExitCode::FAILURE; }
    };
    let tok = match arg_opt(args, "--tokenizer") {
        Some(v) => v,
        None => { eprintln!("generate: --tokenizer FILE is required"); return ExitCode::FAILURE; }
    };
    let prompt = arg_opt(args, "--prompt").unwrap_or_default();
    let n: usize = arg_opt(args, "--max-new")
        .and_then(|v| v.parse().ok())
        .unwrap_or(50);

    // Optional retrieval: run the tool, inject evidence, then generate.
    let mut context = String::new();
    if let Some(req_json) = arg_opt(args, "--tool-with") {
        match realtime::parse_request(&req_json) {
            Ok(req) => {
                let mut rt = tools::Retriever::new();
                let (res, t) = rt.run(&req);
                match res {
                    Ok(items) => {
                        eprintln!("retrieved {} sources in {} ms (cache_hit={})",
                                  items.len(), t.retrieval_ms, t.cache_hit);
                        context = tools::injection_block(&items, 1200);
                    }
                    Err(e) => eprintln!("retrieval failed, generating without context: {e}"),
                }
            }
            Err(e) => { eprintln!("generate: invalid --tool-with request: {e}"); return ExitCode::FAILURE; }
        }
    }

    let sampling = if let Some(t) = arg_opt(args, "--temp").and_then(|v| v.parse::<f32>().ok()) {
        generate::Sampling::Temperature { temp: t, top_k: arg_opt(args, "--top-k").and_then(|v| v.parse().ok()).unwrap_or(40) }
    } else if args.iter().any(|a| a == "--greedy") {
        generate::Sampling::Greedy
    } else {
        generate::Sampling::default()
    };
    match generate::generate_with(&ckpt, &tok, &prompt, n, &context, sampling) {
        Ok(r) => {
            println!("ckpt {ckpt}");
            println!("prompt tokens {} (truncated: {})", r.prompt_tokens, r.truncated_input);
            println!("new tokens    {}", r.new_tokens);
            if r.context_chars > 0 { println!("context chars {}", r.context_chars); }
            println!("--- generated ---");
            print!("{}", r.text);
            if !r.text.ends_with('\n') { println!(); }
            println!("--- end ---");
            println!("stopped: {} | distinct tokens {}/{} | diversity {:.2}",
                     r.stopped_reason, r.distinct_tokens, r.new_tokens, r.diversity);
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("generate failed: {e}"); ExitCode::FAILURE }
    }
}

fn harvest_cmd(args: &[String]) -> ExitCode {
    use std::io::Write;
    let out = arg_opt(args, "--out").unwrap_or_else(|| "data/docs.jsonl".to_string());
    let version = arg_opt(args, "--std-version").unwrap_or_else(|| "latest".to_string());
    if let Some(dir) = std::path::Path::new(&out).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let mut f = match std::fs::File::create(&out) {
        Ok(f) => f,
        Err(e) => { eprintln!("cannot create {out}: {e}"); return ExitCode::FAILURE; }
    };
    let mut ok = 0usize;
    let mut skip = 0usize;
    for (module, item, kind) in harvest_docs::ITEMS {
        // doc.rust-lang.org serves the rendered std docs; docs.rs does not
        // expose a /std/<version>/std/<module>/<Item>.html route at all.
        // rustdoc file naming: struct.X / enum.X / trait.X / primitive.X
        let file = if *kind == "primitive" {
            item.to_string()
        } else {
            format!("{kind}.{item}")
        };
        let url = format!("https://doc.rust-lang.org/std/{module}/{file}.html");
        // Plain curl subprocess: no credentials, no redirect following into
        // unknown hosts beyond what curl's default policy allows.
        let out_html = std::process::Command::new("curl")
            .arg("-sSL").arg("--max-time").arg("30")
            .arg("-w").arg("\n%{http_code}")
            .arg("-A").arg("dont-care-ai-harvester/0.1 (offline training corpus)")
            .arg(&url)
            .output();
        let html = match out_html {
            Ok(o) if o.status.success() => {
                let raw = String::from_utf8_lossy(&o.stdout).to_string();
                // curl -w appends the HTTP status; a 404 body must never be
                // treated as documentation.
                let (body, status) = match raw.rfind('\n') {
                    Some(i) => (raw[..i].to_string(), raw[i + 1..].trim().to_string()),
                    None => (raw.clone(), "000".to_string()),
                };
                if status != "200" {
                    skip += 1;
                    eprintln!("http {status}: {url}");
                    continue;
                }
                body
            }
            _ => { skip += 1; eprintln!("fetch failed: {url}"); continue; }
        };
        match harvest_docs::example_from_page(module, item, &url, &html, &version,
                                              "2026-12-28T00:00:00Z") {
            Some(e) => {
                if let Err(msg) = e.validate() {
                    skip += 1;
                    eprintln!("validate reject {item}: {msg}");
                    continue;
                }
                if let Err(err) = writeln!(f, "{}", e.to_jsonl()) {
                    eprintln!("write error: {err}");
                    return ExitCode::FAILURE;
                }
                ok += 1;
            }
            None => { skip += 1; eprintln!("no docblock: {url}"); }
        }
        // Be a polite client: one request per second.
        std::thread::sleep(std::time::Duration::from_millis(1000));
    }
    println!("harvested {ok} examples -> {out} (skipped {skip})");
    if ok == 0 { ExitCode::FAILURE } else { ExitCode::SUCCESS }
}

fn web_cmd(args: &[String]) -> ExitCode {
    let query = match arg_opt(args, "--query").or_else(|| args.first().cloned()) {
        Some(q) => q,
        None => { eprintln!("web: --query TEXT required"); return ExitCode::FAILURE; }
    };
    let limit: usize = arg_opt(args, "--limit").and_then(|v| v.parse().ok()).unwrap_or(5);
    match search::search(&query, limit) {
        Ok(rs) => {
            println!("{} results for {query:?}", rs.len());
            for (i, r) in rs.iter().enumerate() {
                println!("[{i}] {}", r.title);
                println!("    {}", r.url);
                if !r.snippet.is_empty() { println!("    {}", r.snippet); }
            }
            if let Some(read) = arg_opt(args, "--read") {
                let idx: usize = read.parse().unwrap_or(0);
                if let Some(r) = rs.get(idx) {
                    println!("\n=== reading {} ===", r.url);
                    match search::fetch_page(&r.url) {
                        Ok(p) => {
                            println!("title: {}", p.title);
                            println!("chars: {} (truncated: {})", p.text.len(), p.truncated);
                            println!("---");
                            for line in p.text.lines().take(25) { println!("{line}"); }
                            println!("---");
                        }
                        Err(e) => { eprintln!("read failed: {e}"); return ExitCode::FAILURE; }
                    }
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("search failed: {e}"); ExitCode::FAILURE }
    }
}

/// Keyless research: `research --query TEXT [--pages N] [--per-source N]` or
/// `research --url URL` to read one public page.
fn research_cmd(args: &[String]) -> ExitCode {
    use webresearch::{fetch::Fetcher, pipeline};
    let fetcher = match Fetcher::new() {
        Ok(f) => f,
        Err(e) => { eprintln!("research: {e}"); return ExitCode::FAILURE; }
    };
    if let Some(url) = arg_opt(args, "--url") {
        return match pipeline::read_url(&fetcher, &url) {
            Ok((final_url, ex)) => {
                println!("url:       {final_url}");
                println!("title:     {}", ex.title);
                println!("published: {}", ex.published.as_deref().unwrap_or("undated"));
                println!("canonical: {}", ex.canonical.as_deref().unwrap_or("(none)"));
                println!("links:     {} found", ex.links.len());
                println!("chars:     {} (truncated: {})", ex.text.chars().count(), ex.truncated);
                println!("---");
                let terms = pipeline::query_terms(&ex.title);
                println!("{}", pipeline::excerpt_for(&terms, &ex.text, 1200));
                ExitCode::SUCCESS
            }
            Err(e) => { eprintln!("read failed: {e}"); ExitCode::FAILURE }
        };
    }
    let query = match arg_opt(args, "--query").or_else(|| args.first().cloned()) {
        Some(q) => q,
        None => { eprintln!("research: --query TEXT or --url URL required"); return ExitCode::FAILURE; }
    };
    let mut cfg = webresearch::Config::default();
    if let Some(v) = arg_opt(args, "--pages").and_then(|v| v.parse().ok()) { cfg.max_pages = v; }
    if let Some(v) = arg_opt(args, "--per-source").and_then(|v| v.parse().ok()) { cfg.per_source = v; }
    let report = webresearch::research(&query, &sources_list(), &fetcher, &cfg);
    println!("query: {query:?}  (research needed: {})", webresearch::needs_research(&query));
    for (name, n) in &report.sources_ok { println!("source ok:     {name} ({n} candidates)"); }
    for (name, why) in &report.sources_failed { println!("source failed: {name}: {why}"); }
    println!("candidates after dedupe: {}", report.candidates);
    for s in &report.skipped { println!("skipped: {} ({})", s.url, s.reason); }
    println!("=== evidence ({}) ===", report.evidence.len());
    print!("{}", webresearch::to_context(&report));
    if report.evidence.is_empty() { ExitCode::FAILURE } else { ExitCode::SUCCESS }
}

fn sources_list() -> Vec<Box<dyn webresearch::sources::Source>> {
    webresearch::default_sources()
}

fn tool_cmd(args: &[String]) -> ExitCode {
    let raw = match arg_opt(args, "--request").or_else(|| args.first().cloned()) {
        Some(r) => r,
        None => { eprintln!("tool: --request '{{\"tool\":...}}' required"); return ExitCode::FAILURE; }
    };
    let req = match realtime::parse_request(&raw) {
        Ok(r) => r,
        Err(e) => { eprintln!("invalid tool request: {e}"); return ExitCode::FAILURE; }
    };
    let mut rt = tools::Retriever::new();
    let (res, t) = rt.run(&req);
    match res {
        Ok(items) => {
            println!("tool {} -> {} results ({} ms, cache_hit={})",
                     req.tool.name(), items.len(), t.retrieval_ms, t.cache_hit);
            for (i, r) in items.iter().enumerate() {
                println!("[{i}] {}", r.title);
                println!("    url: {}", r.url);
                let pubdate = r.published.map(realtime::format_utc).unwrap_or_else(|| "undated".into());
                println!("    published: {pubdate}");
                println!("    snippet_chars={} first_line={:?}", r.snippet.len(),
                         r.snippet.lines().next().unwrap_or(""));
            }
            if let Some(store_path) = arg_opt(args, "--store") {
                let mut st = match realtime::KnowledgeStore::open(std::path::Path::new(&store_path)) {
                    Ok(s) => s,
                    Err(e) => { eprintln!("store: {e}"); return ExitCode::FAILURE; }
                };
                match st.append(&items) {
                    Ok(n) => println!("stored {n} records (store now {} total)", st.len()),
                    Err(e) => { eprintln!("store append: {e}"); return ExitCode::FAILURE; }
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("retrieval failed: {e}"); ExitCode::FAILURE }
    }
}

fn train2_cmd(args: &[String]) -> ExitCode {
    let data_path = match arg_opt(args, "--data") {
        Some(v) => v,
        None => { eprintln!("train2: --data FILE.jsonl is required"); return ExitCode::FAILURE; }
    };
    let cfg_path = arg_opt(args, "--config").unwrap_or_else(|| "config/default.toml".to_string());
    let cfg = match config::load(&cfg_path) {
        Ok(c) => c,
        Err(e) => { eprintln!("Configuration error: {e}"); return ExitCode::FAILURE; }
    };
    if !cfg.model.fits_target() {
        eprintln!("warning: {} MB at {} exceeds the {} MB target",
                  cfg.model.serialized_mb(), cfg.model.quantization, cfg.model.target_weight_size_mb);
    }
    let ta = train_transformer::TrainArgs {
        out_dir: arg_opt(args, "--out").unwrap_or_else(|| "runs/transformer".to_string()),
        steps: arg_opt(args, "--steps").and_then(|v| v.parse().ok()).unwrap_or(200),
        lr: arg_opt(args, "--lr").and_then(|v| v.parse().ok()).unwrap_or(3e-4),
        seed: arg_opt(args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(42),
        clip: arg_opt(args, "--clip").and_then(|v| v.parse().ok()).unwrap_or(1.0),
        eval_every: arg_opt(args, "--eval-every").and_then(|v| v.parse().ok()).unwrap_or(25),
        resume: arg_opt(args, "--resume"),
    };
    let (tr, va) = match train_transformer::load_corpus(&data_path) {
        Ok(v) => v,
        Err(e) => { eprintln!("data: {e}"); return ExitCode::FAILURE; }
    };
    println!("corpus: {} train / {} val examples", tr.len(), va.len());
    println!("arch:   {}L x {}d x {}h/{}kv, ffn {}, ctx {}, vocab {}",
             cfg.model.num_layers, cfg.model.hidden_size, cfg.model.num_heads, cfg.model.num_kv_heads,
             cfg.model.ffn_hidden_size, cfg.model.context_length, cfg.model.vocab_size);
    match train_transformer::run(&cfg.model, &tr, &va, &ta) {
        Ok(r) => {
            println!("\n--- training report ---");
            println!("params            {}", r.params);
            println!("windows           {} train / {} val", r.windows_train, r.windows_val);
            println!("positions trained {}", r.positions_trained);
            println!("train loss        {:.4} -> {:.4}", r.first_train, r.last_train);
            println!("val loss          {:.4} -> {:.4} (best {:.4} at step {})",
                     r.first_val, r.final_val, r.best_val, r.best_step);
            println!("checkpoint        {} bytes", r.checkpoint_bytes);
            println!("model size        fp16 {} / int8 {} / q4 {} bytes",
                     r.model_bytes_fp16, r.model_bytes_int8, r.model_bytes_q4);
            println!("grad clip events  {}", r.clip_events);
            println!("non-finite steps  {}", r.nonfinite_events);
            println!("elapsed           {:.1}s", r.elapsed_secs);
            println!("note: loss curves measure corpus fit, not capability.");
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("training failed: {e}"); ExitCode::FAILURE }
    }
}

fn computer_cmd(args: &[String]) -> ExitCode {
    let comp = computer::Computer::new(
        std::path::Path::new(&arg_opt(args, "--root").unwrap_or_else(|| computer::DEFAULT_ROOT.to_string())),
        &arg_opt(args, "--display").unwrap_or_else(|| computer::DEFAULT_DISPLAY.to_string()),
    );
    let action = args.first().map(|s| s.as_str()).unwrap_or("check");
    match action {
        "check" => match comp.check() {
            Ok(os) => { println!("computer: {os}"); println!("root: {}", comp.root().display()); ExitCode::SUCCESS }
            Err(e) => { eprintln!("computer unavailable: {e}"); ExitCode::FAILURE }
        },
        "exec" => {
            let cmd = match arg_opt(args, "--cmd") {
                Some(c) => c,
                None => { eprintln!("exec needs --cmd '...'"); return ExitCode::FAILURE; }
            };
            match comp.exec(&cmd, 30) {
                Ok(o) => {
                    print!("{}", o.stdout);
                    if !o.stderr.is_empty() { eprint!("{}", o.stderr); }
                    println!("[exit={:?} {}ms]", o.exit_code, o.duration_ms);
                    if o.exit_code == Some(0) { ExitCode::SUCCESS } else { ExitCode::FAILURE }
                }
                Err(e) => { eprintln!("exec failed: {e}"); ExitCode::FAILURE }
            }
        }
        "write" => {
            let (Some(path), Some(text)) = (arg_opt(args, "--path"), arg_opt(args, "--text")) else {
                eprintln!("write needs --path and --text");
                return ExitCode::FAILURE;
            };
            match comp.write_file(&path, &text) {
                Ok(n) => { println!("wrote {n} bytes to {path}"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("write failed: {e}"); ExitCode::FAILURE }
            }
        }
        "read" => {
            let path = arg_opt(args, "--path").unwrap_or_default();
            match comp.read_file(&path) {
                Ok(t) => { print!("{t}"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("read failed: {e}"); ExitCode::FAILURE }
            }
        }
        "ls" => {
            let path = arg_opt(args, "--path").unwrap_or_else(|| "/".to_string());
            match comp.list_dir(&path) {
                Ok(v) => { for n in v { println!("{n}"); } ExitCode::SUCCESS }
                Err(e) => { eprintln!("ls failed: {e}"); ExitCode::FAILURE }
            }
        }
        "launch" => {
            let prog = arg_opt(args, "--program").unwrap_or_default();
            match comp.launch(&prog, &[]) {
                Ok(pid) => { println!("launched {prog} pid={pid}"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("launch failed: {e}"); ExitCode::FAILURE }
            }
        }
        "screenshot" => {
            let out = arg_opt(args, "--out").unwrap_or_else(|| "/var/minis/workspace/aios/desktop.png".to_string());
            match comp.screenshot(&out) {
                Ok(n) => { println!("captured {n} bytes -> {out}"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("screenshot failed: {e}"); ExitCode::FAILURE }
            }
        }
        "vnc" => {
            let port: u16 = arg_opt(args, "--port").and_then(|v| v.parse().ok()).unwrap_or(5900);
            match comp.vnc_alive(port) {
                Ok(b) => { println!("VNC live on :{port} ({b})"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("VNC not available: {e}"); ExitCode::FAILURE }
            }
        }
        other => { eprintln!("computer: unknown action {other:?}"); ExitCode::FAILURE }
    }
}

fn eval_cmd(args: &[String]) -> ExitCode {
    let ckpt = match arg_opt(args, "--ckpt") {
        Some(v) => v,
        None => { eprintln!("eval: --ckpt FILE is required"); return ExitCode::FAILURE; }
    };
    let tok = match arg_opt(args, "--tokenizer") {
        Some(v) => v,
        None => { eprintln!("eval: --tokenizer FILE is required"); return ExitCode::FAILURE; }
    };
    let bench = arg_opt(args, "--benchmark").unwrap_or_else(|| "data/eval_benchmark.txt".to_string());
    let refs = arg_opt(args, "--references").unwrap_or_else(|| "data/eval_reference.txt".to_string());
    let max_new: usize = arg_opt(args, "--max-new").and_then(|v| v.parse().ok()).unwrap_or(64);
    let json = format!("{}.items.json", ckpt);
    let bm = match eval::load(&bench, &refs) {
        Ok(b) => b,
        Err(e) => { eprintln!("benchmark: {e}"); return ExitCode::FAILURE; }
    };
    let t0 = std::time::Instant::now();
    let scored = if ckpt.ends_with(".i8.bin") {
        eval::run_int8(&ckpt, &tok, &bm, max_new)
    } else {
        eval::run(&ckpt, &tok, &bm, max_new)
    };
    match scored {
        Ok(s) => {
            println!("checkpoint      {ckpt}");
            println!("questions       {}", s.total);
            println!("correct         {}", s.correct);
            println!("accuracy        {:.3}", s.accuracy());
            println!("empty outputs   {}", s.empty_outputs);
            println!("elapsed         {:.1}s", t0.elapsed().as_secs_f64());
            for it in &s.items {
                let mark = if it.correct { "PASS" } else { "fail" };
                let first = eval::first_answer_line(&it.output);
                let shown: String = first.chars().take(70).collect();
                println!("{mark} | {:<58} | ref {:<18} | got {:?}", trunc(&it.question, 58), trunc(&it.reference, 18), shown);
            }
            let items: Vec<String> = s.items.iter().map(|i| {
                format!("{{\"question\":{},\"reference\":{},\"output\":{},\"correct\":{}}}",
                    jstr(&i.question), jstr(&i.reference), jstr(&i.output), i.correct)
            }).collect();
            if let Err(e) = std::fs::write(&json, format!("{{\"checkpoint\":{},\"correct\":{},\"total\":{},\"items\":[{}]}}",
                    jstr(&ckpt), s.correct, s.total, items.join(","))) {
                eprintln!("warning: could not write {json}: {e}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("eval failed: {e}"); ExitCode::FAILURE }
    }
}

fn trunc(s: &str, n: usize) -> String {
    let t: String = s.chars().take(n).collect();
    if s.chars().count() > n { format!("{t}…") } else { t }
}

fn jstr(s: &str) -> String {
    format!("\"{}\"", openrouter::serde_jsonish::escape(s))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") { help(); return ExitCode::SUCCESS; }
    if args.iter().any(|a| a == "--version" || a == "-V") { println!("Don't Care AI {VERSION}"); return ExitCode::SUCCESS; }
    if args.len() > 1 && args[1] == "train" { return train_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "train2" { return train2_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "distill" { return distill_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "voice" { return voice_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "generate" { return generate_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "eval" { return eval_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "harvest" { return harvest_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "web" { return web_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "research" { return research_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "tool" { return tool_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "computer" { return computer_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "teacher" { return teacher::teacher_cli(&args[2..]); }
    // An explicit --config path must exist; only the absent-flag case defaults.
    let path = match arg_opt(&args, "--config") {
        Some(p) => p,
        None => "config/default.toml".to_string(),
    };
    match config::load(&path) {
        Ok(c) => {
            println!("{} v{VERSION}", c.name);
            let m = &c.model;
            println!("config: {path}");
            println!("params: {}  ({:.2} MB at {})", m.param_count(), m.serialized_mb(), m.quantization);
            println!("target: {} MB -> {}", m.target_weight_size_mb,
                     if m.fits_target() { "fits" } else { "OVER BUDGET" });
            println!("arch:   {layers}L x {d}d x {heads}h/{kv}kv, ffn {ff}, ctx {ctx}, vocab {v}",
                     layers = m.num_layers, d = m.hidden_size, heads = m.num_heads, kv = m.num_kv_heads,
                     ff = m.ffn_hidden_size, ctx = m.context_length, v = m.vocab_size);
            println!("norm {}, act {}, pos {}, tied {}, quant {}",
                     m.norm, m.activation, m.positional_encoding,
                     m.tie_embeddings, m.quantization);
            core::orchestrator::status(&c);
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("Configuration error: {e}"); ExitCode::FAILURE }
    }
}
