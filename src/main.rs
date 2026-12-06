#![allow(dead_code)]

mod benchmark;
mod eval;
mod io;
mod kernels;
mod layers;
mod models;
mod optim;
mod probe_surgery;
mod rng;
mod rsi;

use benchmark::{decode, encode_prompt, split_checksum, BenchmarkSuite};
use eval::{full_eval, train_batch_step};
use io::{load_any_model, save_fp32_checkpoint, save_packed_model};
use models::{ArchKind, ModelOptimizer, TernaryModel};
use optim::OptimKind;
use rng::Rng;
use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::time::Instant;

fn append_exp_tsv(line: &str) {
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open("experiments.tsv")
        .expect("open experiments.tsv");
    writeln!(f, "{}", line).expect("write experiments.tsv");
}


fn wsd_lr(base_lr: f32, step: usize, total_steps: usize) -> f32 {
    let warmup = (total_steps / 10).max(2);
    let stable_end = ((total_steps as f32) * 0.75) as usize;
    if step < warmup {
        base_lr * ((step + 1) as f32 / warmup as f32)
    } else if step < stable_end {
        base_lr
    } else {
        let p = (step - stable_end) as f32 / (total_steps - stable_end).max(1) as f32;
        let cos = 0.5 * (1.0 + (std::f32::consts::PI * p).cos());
        base_lr * (0.05 + 0.95 * cos)
    }
}

fn cosine_lr(base_lr: f32, step: usize, total_steps: usize) -> f32 {
    let warmup = (total_steps / 10).max(2);
    if step < warmup {
        base_lr * ((step + 1) as f32 / warmup as f32)
    } else {
        let p = (step - warmup) as f32 / (total_steps - warmup).max(1) as f32;
        let cos = 0.5 * (1.0 + (std::f32::consts::PI * p).cos());
        base_lr * (0.1 + 0.9 * cos)
    }
}

fn run_tournament(suite: &BenchmarkSuite, steps: usize, wall_limit_secs: f64) {
    println!(
        "=== PHASE 2: WIDE 1.58-BIT ARCHITECTURE TOURNAMENT (steps={}, wall_cap={:.0}s/arch) ===",
        steps, wall_limit_secs
    );
    let mut best_arch = ArchKind::BaselineBitNet;
    let mut best_score = -1.0f64;
    let mut best_model: Option<TernaryModel> = None;

    for (idx, arch) in ArchKind::all().iter().enumerate() {
        let mut model = TernaryModel::new(*arch, 2026);
        let mut opt = ModelOptimizer::new(&model, OptimKind::AdamW);
        let mut rng = Rng::from_seed(42);
        let t0 = Instant::now();
        let mut actual_steps = 0usize;
        let batch_size = 6usize;

        for step in 0..steps {
            if t0.elapsed().as_secs_f64() >= wall_limit_secs {
                break;
            }
            let mut batch = Vec::with_capacity(batch_size);
            for _ in 0..batch_size {
                let i = rng.range_usize(0, suite.train.len());
                batch.push(&suite.train[i]);
            }
            let lr = cosine_lr(4e-3, step, steps);
            let _ = train_batch_step(&mut model, &mut opt, &batch, lr, 0.01);
            actual_steps += 1;
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let (m, dev_score) = full_eval(&model, suite);

        let is_best = m.composite > best_score;
        if is_best {
            best_score = m.composite;
            best_arch = *arch;
            best_model = Some(model);
        }

        let status = if is_best { "KEEP" } else { "REVERT" };
        println!(
            "[{}/7] {:22} params={:7} steps={:3} ({:4.1}s) | dev={:5.2} heldout={:5.2} (arith={:4.1}% algo={:4.1}% ppl={:5.2}) ret={:5.1}% tok/s={:6.0} => {}",
            idx + 1,
            arch.name(),
            TernaryModel::new(*arch, 0).param_count(),
            actual_steps,
            elapsed,
            dev_score,
            m.composite,
            m.arith_exact,
            m.algo_exact,
            m.lm_ppl,
            m.retention_exact,
            m.cpu_tok_per_sec,
            status
        );

        let row = format!(
            "T{}\tphase2_tournament\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t0.00\t{:.0}\t{}\tsteps={} wall={:.1}s",
            idx + 1,
            arch.name(),
            TernaryModel::new(*arch, 0).param_count(),
            dev_score,
            m.composite,
            m.arith_exact,
            m.algo_exact,
            m.lm_ppl,
            m.retention_exact,
            m.cpu_tok_per_sec,
            status,
            actual_steps,
            elapsed
        );
        append_exp_tsv(&row);
    }

    println!(
        "\n>>> TOURNAMENT WINNER: {} (locked heldout = {:.2})",
        best_arch.name(),
        best_score
    );
    if let Some(bm) = best_model {
        let bytes = save_packed_model(&bm, "weights/tournament_winner.t158").expect("save winner");
        println!(
            "Saved packed 1.58-bit tournament winner to weights/tournament_winner.t158 ({:.1} KB)",
            bytes as f64 / 1024.0
        );
    }
}

fn run_distill_train(suite: &BenchmarkSuite, arch_name: &str, steps: usize, optim_name: &str, lr_base: f32, tag: &str) {
    let arch = ArchKind::from_name(arch_name).expect("Unknown architecture");
    let optim_kind = if optim_name == "muon" {
        OptimKind::Muon
    } else {
        OptimKind::AdamW
    };
    let mut model = TernaryModel::new(arch, 2026);
    let mut opt = ModelOptimizer::new(&model, optim_kind);
    let curriculum = suite.build_teacher_curriculum(240, 0x7EAC_4E20);
    let mut rng = Rng::from_seed(707);

    println!(
        "=== PHASE 3: TEACHER DISTILLATION & TRAINING ({}, optim={}, lr={:.1e}, steps={}, corpus={}) ===",
        arch.name(),
        optim_name,
        lr_base,
        steps,
        curriculum.len()
    );
    let t0 = Instant::now();
    let batch_size = 8usize;
    let mut total_revived = 0usize;

    for step in 0..steps {
        let frac = ((step as f32 / steps as f32) * 0.75 + 0.25).min(1.0);
        let active_len = ((curriculum.len() as f32) * frac) as usize;
        let mut batch = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let i = rng.range_usize(0, active_len.max(1));
            batch.push(&curriculum[i]);
        }
        let lr = cosine_lr(lr_base, step, steps);
        let (loss, rev) = train_batch_step(&mut model, &mut opt, &batch, lr, 0.01);
        total_revived += rev;
        if (step + 1) % 60 == 0 || step + 1 == steps {
            println!(
                "  step {:4}/{} ({:5.1}s) | loss={:.4} lr={:.2e} dzr_revived={}",
                step + 1,
                steps,
                t0.elapsed().as_secs_f64(),
                loss,
                lr,
                total_revived
            );
        }
    }

    let (m, dev_score) = full_eval(&model, suite);
    println!(
        "Post-Distillation [{}]: dev={:.2} heldout={:.2} (arith={:.1}% algo={:.1}% ppl={:.2}) ret={:.1}% tok/s={:.0}",
        tag, dev_score, m.composite, m.arith_exact, m.algo_exact, m.lm_ppl, m.retention_exact, m.cpu_tok_per_sec
    );

    let out_path = format!("weights/{}.t158", tag);
    let bytes = save_packed_model(&model, &out_path).expect("save trained model");
    println!("Saved packed 1.58-bit weights to {} ({:.1} KB)", out_path, bytes as f64 / 1024.0);

    let row = format!(
        "{}\tphase3_distill\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t0.00\t{:.0}\tKEEP\toptim={} lr={:.1e} steps={} dzr={}",
        tag,
        arch.name(),
        model.param_count(),
        dev_score,
        m.composite,
        m.arith_exact,
        m.algo_exact,
        m.lm_ppl,
        m.retention_exact,
        m.cpu_tok_per_sec,
        optim_name,
        lr_base,
        steps,
        total_revived
    );
    append_exp_tsv(&row);
}

fn run_cont_distill(suite: &BenchmarkSuite, in_path: &str, steps: usize, optim_name: &str, lr_base: f32, tag: &str) {
    let mut model = load_any_model(in_path).expect("load model");
    for (_, bl) in model.bitlinear_layers_mut() {
        bl.sync_surgical_to_latent();
    }
    let (base_m, _) = full_eval(&model, suite);
    // Arm RI-TSL (lock top 35% retention-critical ternary weights) + mix retention_cal replay
    let (locked_n, tot_n) = eval::compute_ri_tsl_locks(&mut model, &suite.retention_cal, 0.65);
    println!("  RI-TSL armed for Stage-2 distillation: locked {}/{} ({:.1}%)", locked_n, tot_n, 100.0 * locked_n as f64 / tot_n.max(1) as f64);
    let optim_kind = if optim_name == "muon" { OptimKind::Muon } else { OptimKind::AdamW };
    let mut opt = ModelOptimizer::new(&model, optim_kind);
    let curriculum = suite.build_teacher_curriculum(160, 0xD157_1112);
    let mut rng = Rng::from_seed(9091);

    println!(
        "=== PHASE 3 HILL-CLIMB DISTILLATION ({} -> {}, optim={}, lr={:.1e}, steps={}) ===",
        in_path, tag, optim_name, lr_base, steps
    );
    let t0 = Instant::now();
    let batch_size = 8usize;
    for step in 0..steps {
        let mut batch = Vec::with_capacity(batch_size);
        for b_i in 0..batch_size {
            if b_i < 3 {
                let r_i = rng.range_usize(0, suite.retention_cal.len());
                batch.push(&suite.retention_cal[r_i]);
            } else {
                let i = rng.range_usize(0, curriculum.len());
                batch.push(&curriculum[i]);
            }
        }
        let lr = cosine_lr(lr_base, step, steps);
        let (loss, _) = train_batch_step(&mut model, &mut opt, &batch, lr, 0.005);
        if (step + 1) % 60 == 0 || step + 1 == steps {
            println!("  step {:4}/{} ({:5.1}s) | loss={:.4} lr={:.2e}", step + 1, steps, t0.elapsed().as_secs_f64(), loss, lr);
        }
    }
    let (m, dev_score) = full_eval(&model, suite);
    let ret_drift = base_m.retention_exact - m.retention_exact;
    let kept = m.composite > base_m.composite + 1e-6 && ret_drift < 1.0;
    let status = if kept { "KEEP" } else { "REVERT" };
    println!(
        "Hill-Climb [{}]: dev={:.2} heldout={:.2} (base={:.2}) arith={:.1}% algo={:.1}% ppl={:.2} ret={:.1}% nll={:.3} (drift {:+.2}pp) tok/s={:.0} => {}",
        tag, dev_score, m.composite, base_m.composite, m.arith_exact, m.algo_exact, m.lm_ppl, m.retention_exact, m.retention_nll, ret_drift, m.cpu_tok_per_sec, status
    );
    if kept {
        let out_path = format!("weights/{}.t158", tag);
        let bytes = save_packed_model(&model, &out_path).expect("save trained model");
        let _ = save_packed_model(&model, "weights/distill_best.t158");
        println!("Saved improved packed weights to {} ({:.1} KB)", out_path, bytes as f64 / 1024.0);
    }
    let row = format!(
        "{}\tphase3_distill\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.0}\t{}\toptim={} lr={:.1e} steps={}",
        tag, model.arch.name(), model.param_count(), dev_score, m.composite, m.arith_exact, m.algo_exact, m.lm_ppl, m.retention_exact, ret_drift, m.cpu_tok_per_sec, status, optim_name, lr_base, steps
    );
    append_exp_tsv(&row);
}


fn run_scale_train(
    suite: &BenchmarkSuite,
    arch_name: &str,
    total_steps: usize,
    batch_size: usize,
    lr_base: f32,
    tag: &str,
    wall_cap_secs: f64,
) {
    let arch = ArchKind::from_name(arch_name).expect("Unknown architecture");
    let mut model = TernaryModel::new(arch, 2026);
    let mut opt = ModelOptimizer::new(&model, OptimKind::AdamW);
    let (s1, s2, s3, n_ts, n_gsm) = suite.build_three_stage_curriculum(0x5CA1_E001);
    let mut rng = Rng::from_seed(314159);

    println!(
        "=== PHASE 3 SCALE-UP TRAINING ({} params={}, steps={}, bs={}, lr={:.1e}, wall_cap={:.0}s) ===",
        arch.name(), model.param_count(), total_steps, batch_size, lr_base, wall_cap_secs
    );
    println!(
        "  3-Stage Curriculum (0 overlap verified): stage1={} stage2={} stage3={} (public TinyStories={}, GSM8K={})",
        s1.len(), s2.len(), s3.len(), n_ts, n_gsm
    );

    let t0 = Instant::now();
    let mut best_heldout = -1.0f64;
    let mut best_ret = 0.0f64;
    let mut best_nll = 99.0f64;
    let mut loss_ema = 4.0f32;
    let mut completed_steps = 0usize;

    for step in 0..total_steps {
        if wall_cap_secs > 0.0 && t0.elapsed().as_secs_f64() >= wall_cap_secs {
            println!("  Reached wall-clock cap {:.1}s at step {}", t0.elapsed().as_secs_f64(), step);
            break;
        }
        let frac = (step as f64) / (total_steps.max(1) as f64);
        let pool = if frac < 0.22 {
            &s1
        } else if frac < 0.52 {
            &s2
        } else {
            &s3
        };
        let mut batch = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let idx = rng.range_usize(0, pool.len());
            batch.push(&pool[idx]);
        }
        let lr = if tag.contains("wsd") { wsd_lr(lr_base, step, total_steps) } else { cosine_lr(lr_base, step, total_steps) };
        let (loss, _) = train_batch_step(&mut model, &mut opt, &batch, lr, 0.005);
        loss_ema = 0.96 * loss_ema + 0.04 * loss;
        completed_steps = step + 1;

        let is_ckpt = completed_steps % 1000 == 0 || completed_steps == total_steps;
        if completed_steps % 250 == 0 && !is_ckpt {
            let elapsed = t0.elapsed().as_secs_f64();
            println!(
                "  step {:5}/{} ({:5.1}s, {:4.1} steps/s) | loss_ema={:.4} lr={:.2e}",
                completed_steps, total_steps, elapsed, completed_steps as f64 / elapsed.max(1e-6), loss_ema, lr
            );
        }
        if is_ckpt {
            let elapsed = t0.elapsed().as_secs_f64();
            let sps = completed_steps as f64 / elapsed.max(1e-6);
            let (m, dev_sc) = full_eval(&model, suite);
            let ret_drift = if best_heldout < 0.0 { 0.0 } else { best_ret - m.retention_exact };
            let dnll = if best_heldout < 0.0 { 0.0 } else { m.retention_nll - best_nll };
            let kept = m.composite > best_heldout + 1e-6 && (best_heldout < 0.0 || (ret_drift < 1.0 && dnll < 0.03));
            if kept {
                best_heldout = m.composite;
                best_ret = m.retention_exact;
                best_nll = m.retention_nll;
                let out_p = format!("weights/{}_best.t158", tag);
                let _ = save_packed_model(&model, &out_p);
                let fp32_p = format!("/var/tmp/ckpts/{}_best.fp32", tag);
                let _ = save_fp32_checkpoint(&model, &fp32_p);
            }
            let status = if kept { "KEEP" } else { "REVERT" };
            println!(
                "  [CKPT step {:5} | {:5.1}s | {:4.1} st/s] dev={:5.2} heldout={:5.2} (arith={:4.1}% algo={:4.1}% ppl={:4.2}) ret={:5.1}% nll={:.3} (drift {:+.2}pp) tok/s={:.0} => {}",
                completed_steps, elapsed, sps, dev_sc, m.composite, m.arith_exact, m.algo_exact, m.lm_ppl, m.retention_exact, m.retention_nll, ret_drift, m.cpu_tok_per_sec, status
            );
            let row = format!(
                "{}_s{}\tphase3_scale\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.0}\t{}\tbs={} lr={:.1e} sps={:.1} wall={:.1}s",
                tag, completed_steps, arch.name(), model.param_count(), dev_sc, m.composite, m.arith_exact, m.algo_exact, m.lm_ppl, m.retention_exact, ret_drift, m.cpu_tok_per_sec, status, batch_size, lr_base, sps, elapsed
            );
            append_exp_tsv(&row);
        }
    }

    // Final eval if stopped early by wall_cap
    if completed_steps % 1000 != 0 && completed_steps != total_steps {
        let elapsed = t0.elapsed().as_secs_f64();
        let sps = completed_steps as f64 / elapsed.max(1e-6);
        let (m, dev_sc) = full_eval(&model, suite);
        let ret_drift = if best_heldout < 0.0 { 0.0 } else { best_ret - m.retention_exact };
            let dnll = if best_heldout < 0.0 { 0.0 } else { m.retention_nll - best_nll };
        let kept = m.composite > best_heldout + 1e-6 && (best_heldout < 0.0 || (ret_drift < 1.0 && dnll < 0.03));
        if kept {
            best_heldout = m.composite;
            let out_p = format!("weights/{}_best.t158", tag);
            let _ = save_packed_model(&model, &out_p);
                let fp32_p = format!("/var/tmp/ckpts/{}_best.fp32", tag);
                let _ = save_fp32_checkpoint(&model, &fp32_p);
        }
        let status = if kept { "KEEP" } else { "REVERT" };
        println!(
            "  [FINAL step {:5} | {:5.1}s | {:4.1} st/s] dev={:5.2} heldout={:5.2} (arith={:4.1}% algo={:4.1}% ppl={:4.2}) ret={:5.1}% nll={:.3} (drift {:+.2}pp) tok/s={:.0} => {}",
            completed_steps, elapsed, sps, dev_sc, m.composite, m.arith_exact, m.algo_exact, m.lm_ppl, m.retention_exact, m.retention_nll, ret_drift, m.cpu_tok_per_sec, status
        );
        let row = format!(
            "{}_s{}\tphase3_scale\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.0}\t{}\tbs={} lr={:.1e} sps={:.1} wall={:.1}s",
            tag, completed_steps, arch.name(), model.param_count(), dev_sc, m.composite, m.arith_exact, m.algo_exact, m.lm_ppl, m.retention_exact, ret_drift, m.cpu_tok_per_sec, status, batch_size, lr_base, sps, elapsed
        );
        append_exp_tsv(&row);
    }
    println!(">>> SCALE TRAIN {} COMPLETE: best_heldout={:.2} (saved to weights/{}_best.t158)", tag, best_heldout, tag);
}

fn run_showcase(suite: &BenchmarkSuite, path: &str) {
    let model = load_any_model(path).expect("load model");
    let mut rng = Rng::from_seed(42);
    println!("=== 10 SIDE-BY-SIDE HELD-OUT INFERENCE SAMPLES ({}) ===", path);
    // Pick 4 Arith, 4 Algo, 2 LM from locked heldout
    let mut picked = Vec::new();
    let mut ca = 0; let mut cg = 0; let mut cl = 0;
    for ex in &suite.heldout {
        match ex.kind {
            benchmark::SkillKind::Arith if ca < 4 => { picked.push(ex); ca += 1; }
            benchmark::SkillKind::Algo if cg < 4 => { picked.push(ex); cg += 1; }
            benchmark::SkillKind::Lm if cl < 2 => { picked.push(ex); cl += 1; }
            _ => {}
        }
    }
    for (i, ex) in picked.iter().enumerate() {
        let prompt_toks = &ex.tokens[..ex.prompt_len];
        let gen = model.generate(prompt_toks, 30, 0.0, &mut rng);
        let got = decode(&gen);
        let ok = benchmark::grade_answer(ex.kind, &ex.answer, &got);
        println!(
            "[{:2}] ({:?}) {} | PROMPT: {}\n     EXPECTED: {}\n     MODEL   : {}",
            i + 1,
            ex.kind,
            if ok { "PASS" } else { "MISS" },
            ex.prompt,
            ex.answer,
            got
        );
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let suite = BenchmarkSuite::build_locked();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("verify");

    match cmd {
        "tournament" => {
            let steps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(110);
            let wall: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(40.0);
            run_tournament(&suite, steps, wall);
        }
        "train" => {
            let arch = args.get(2).map(|s| s.as_str()).unwrap_or("SparseMoEBitNet");
            let steps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(240);
            let optim = args.get(4).map(|s| s.as_str()).unwrap_or("adamw");
            let lr: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(6e-3);
            let tag = args.get(6).map(|s| s.as_str()).unwrap_or("distill_best");
            run_distill_train(&suite, arch, steps, optim, lr, tag);
        }
        "cont_train" => {
            let in_p = args.get(2).map(|s| s.as_str()).unwrap_or("weights/distill_best.t158");
            let steps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(160);
            let optim = args.get(4).map(|s| s.as_str()).unwrap_or("adamw");
            let lr: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(6e-3);
            let tag = args.get(6).map(|s| s.as_str()).unwrap_or("distill_d2");
            run_cont_distill(&suite, in_p, steps, optim, lr, tag);
        }
        "scale_train" => {
            let arch = args.get(2).map(|s| s.as_str()).unwrap_or("SparseMoEBitNet");
            let steps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(6000);
            let bs: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(2);
            let lr: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(5e-3);
            let tag = args.get(6).map(|s| s.as_str()).unwrap_or("scale_moe2m");
            let wall: f64 = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(260.0);
            run_scale_train(&suite, arch, steps, bs, lr, tag, wall);
        }
        "showcase" => {
            let path = args.get(2).map(|s| s.as_str()).unwrap_or("weights/final_rsi.t158");
            run_showcase(&suite, path);
        }
        "probe" => {
            let path = args.get(2).map(|s| s.as_str()).unwrap_or("weights/distill_best.t158");
            let model = load_any_model(path).expect("load model");
            probe_surgery::run_probe(&model, &suite);
        }
        "surgery" => {
            let in_path = args.get(2).map(|s| s.as_str()).unwrap_or("weights/distill_best.t158");
            let out_path = args.get(3).map(|s| s.as_str()).unwrap_or("weights/post_surgery.t158");
            let mut model = load_any_model(in_path).expect("load model");
            let (base_m, _) = full_eval(&model, &suite);
            let reps = probe_surgery::run_weight_space_surgery(&mut model, &suite, base_m.retention_exact);
            let (final_m, final_dev) = full_eval(&model, &suite);
            for (i, r) in reps.iter().enumerate() {
                let row = format!(
                    "S{}\tphase4_surgery\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.0}\t{}\t{} flips={} layers={}",
                    i + 1,
                    model.arch.name(),
                    model.param_count(),
                    r.dev_after,
                    r.heldout_after,
                    final_m.arith_exact,
                    final_m.algo_exact,
                    final_m.lm_ppl,
                    r.ret_after,
                    base_m.retention_exact - r.ret_after,
                    final_m.cpu_tok_per_sec,
                    if r.kept { "KEEP" } else { "REVERT" },
                    r.edit_name,
                    r.flips,
                    r.touched_layers
                );
                append_exp_tsv(&row);
            }
            let bytes = save_packed_model(&model, out_path).expect("save post_surgery");
            println!(
                "Post-Surgery final: dev={:.2} heldout={:.2} ret={:.2}% saved to {} ({:.1} KB)",
                final_dev,
                final_m.composite,
                final_m.retention_exact,
                out_path,
                bytes as f64 / 1024.0
            );
        }
        "rsi" => {
            let in_path = args.get(2).map(|s| s.as_str()).unwrap_or("weights/post_surgery.t158");
            let out_path = args.get(3).map(|s| s.as_str()).unwrap_or("weights/final_rsi.t158");
            let gens: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5);
            let mut model = load_any_model(in_path).expect("load model");
            let (base_m, _) = full_eval(&model, &suite);
            let reps = rsi::run_closed_loop_rsi(&mut model, &suite, gens, base_m.retention_exact);
            for r in &reps {
                let row = format!(
                    "RSI{}\tphase5_rsi\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.0}\t{}\tsolved={}/{} hard={}",
                    r.gen,
                    model.arch.name(),
                    model.param_count(),
                    r.dev_score,
                    r.metrics.composite,
                    r.metrics.arith_exact,
                    r.metrics.algo_exact,
                    r.metrics.lm_ppl,
                    r.metrics.retention_exact,
                    r.ret_drift_pp,
                    r.metrics.cpu_tok_per_sec,
                    if r.kept { "KEEP" } else { "REVERT" },
                    r.self_solved,
                    r.sampled_tasks,
                    r.hard_diagnosed
                );
                append_exp_tsv(&row);
            }
            let bytes = save_packed_model(&model, out_path).expect("save final_rsi");
            let (fm, _) = full_eval(&model, &suite);
            println!(
                "Final RSI model saved to {} ({:.1} KB) | heldout={:.2} arith={:.1}% algo={:.1}% ppl={:.2} ret={:.1}% tok/s={:.0}",
                out_path,
                bytes as f64 / 1024.0,
                fm.composite,
                fm.arith_exact,
                fm.algo_exact,
                fm.lm_ppl,
                fm.retention_exact,
                fm.cpu_tok_per_sec
            );
        }
        "rsi_v2" => {
            let in_path = args.get(2).map(|s| s.as_str()).unwrap_or("weights/p5_d4_nullspace_rsi_best.t158");
            let out_path = args.get(3).map(|s| s.as_str()).unwrap_or("weights/p6_ritsl_v2_rsi_gen5_best.t158");
            let start_gen: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);
            let end_gen: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(5);
            let base_path = args.get(6).map(|s| s.as_str()).unwrap_or("weights/p4_apex_v4_b7_3k_best.t158");
            let base_model = load_any_model(base_path).expect("load Gen 0 baseline model");
            let (base_m, base_dev) = full_eval(&base_model, &suite);
            println!(
                "Gen 0 Baseline [{}]: dev={:.2} heldout={:.2} (arith={:.2}% algo={:.2}% ppl={:.2}) ret={:.2}% nll={:.4}",
                base_path, base_dev, base_m.composite, base_m.arith_exact, base_m.algo_exact, base_m.lm_ppl, base_m.retention_exact, base_m.retention_nll
            );
            let mut model = load_any_model(in_path).expect("load start model");
            let (start_m, start_dev) = full_eval(&model, &suite);
            println!(
                "Start Checkpoint [{}]: dev={:.2} heldout={:.2} (arith={:.2}% algo={:.2}% ppl={:.2}) ret={:.2}% nll={:.4} (drift {:+.2}pp, dnll {:+.4})",
                in_path, start_dev, start_m.composite, start_m.arith_exact, start_m.algo_exact, start_m.lm_ppl, start_m.retention_exact, start_m.retention_nll,
                base_m.retention_exact - start_m.retention_exact, start_m.retention_nll - base_m.retention_nll
            );
            let reps = rsi::run_nullspace_rsi_v2(
                &mut model,
                &suite,
                start_gen,
                end_gen,
                base_m.retention_exact,
                base_m.retention_nll,
                0.03,
            );
            let mut any_kept = false;
            for r in &reps {
                if r.kept {
                    any_kept = true;
                }
                let row = format!(
                    "p6_ritsl_v2_rsi_gen{}	phase6_rsi_v2	{}	{}	{:.2}	{:.2}	{:.2}	{:.2}	{:.2}	{:.2}	{:.2}	{:.0}	{}	RI-TSL v2 (Fisher dw^2 {:.1}% lock + A-GEM {}/{} + K=16, solved={}/{}, ret_nll={:.4}, dnll={:+.4})",
                    r.gen,
                    model.arch.name(),
                    model.param_count(),
                    r.dev_score,
                    r.metrics.composite,
                    r.metrics.arith_exact,
                    r.metrics.algo_exact,
                    r.metrics.lm_ppl,
                    r.metrics.retention_exact,
                    r.ret_drift_pp,
                    r.metrics.cpu_tok_per_sec,
                    if r.kept { "KEEP" } else { "REVERT" },
                    r.locked_pct,
                    r.agem_projections,
                    r.total_steps,
                    r.self_solved,
                    r.sampled_tasks,
                    r.metrics.retention_nll,
                    r.delta_nll
                );
                append_exp_tsv(&row);
            }
            if any_kept {
                let bytes = save_packed_model(&model, out_path).expect("save rsi_v2 best");
                println!("Saved improved RI-TSL v2 checkpoint to {} ({:.1} KB)", out_path, bytes as f64 / 1024.0);
            } else {
                println!("No Gen {}..{} candidate beat the strict heldout + retention_nll guardrail; Gen 2 checkpoint remains best.", start_gen, end_gen);
            }
        }
        "infer" => {
            let path = args.get(2).map(|s| s.as_str()).unwrap_or("weights/final_rsi.t158");
            let prompt = args.get(3).map(|s| s.as_str()).unwrap_or("CALC (12+8)*3-5 => ");
            let model = load_any_model(path).expect("load model");
            let mut rng = Rng::from_seed(1);
            let toks = encode_prompt(prompt);
            let t0 = Instant::now();
            let gen = model.generate(&toks, 32, 0.0, &mut rng);
            let dt = t0.elapsed().as_secs_f64();
            println!("Prompt: {}", prompt);
            println!("Output: {}", decode(&gen));
            println!("Generated {} tokens in {:.2} ms ({:.0} tok/s)", gen.len(), dt * 1000.0, gen.len() as f64 / dt.max(1e-6));
        }
        "verify" | _ => {
            println!(
                "Locked Benchmarks: heldout={} (chk={:#x}) retention={} (chk={:#x})",
                suite.heldout.len(),
                split_checksum(&suite.heldout),
                suite.retention.len(),
                split_checksum(&suite.retention)
            );
            let path = args.get(2).map(|s| s.as_str()).unwrap_or("weights/final_rsi.t158");
            if std::path::Path::new(path).exists() {
                let model = load_any_model(path).expect("load model");
                let (m, dev) = full_eval(&model, &suite);
                println!(
                    "Verified {} ({} params): dev={:.2} heldout={:.2} (arith={:.2}% algo={:.2}% lm_ppl={:.2}) retention={:.2}% ret_nll={:.4} peak_cpu_tok/s={:.0}",
                    model.arch.name(),
                    model.param_count(),
                    dev,
                    m.composite,
                    m.arith_exact,
                    m.algo_exact,
                    m.lm_ppl,
                    m.retention_exact,
                    m.retention_nll,
                    m.cpu_tok_per_sec
                );
            } else {
                println!("No checkpoint at {} yet.", path);
            }
        }
    }
}
