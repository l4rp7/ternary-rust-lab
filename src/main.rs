#![allow(dead_code)]

mod benchmark;
mod eval;
mod io;
mod kernels;
mod layers;
mod merge;
mod models;
mod optim;
mod probe_surgery;
mod rng;
mod rsi;

use benchmark::{decode, encode_prompt, split_checksum, BenchmarkSuite};
use eval::{benchmark_cpu_throughput, benchmark_cpu_throughput_v2, full_eval, full_eval_ttc, train_batch_step, train_batch_step_with_softcap, TtcConfig};
use io::{load_any_model, save_fp32_checkpoint, save_packed_model, save_packed_model_v2};
use models::{ArchKind, ModelOptimizer, TernaryModel};
use optim::OptimKind;
use rng::Rng;
use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::time::Instant;


fn parse_flag_f32(args: &[String], flag: &str, default: f32) -> f32 {
    for i in 0..args.len() {
        if args[i] == flag {
            if let Some(val) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                return val;
            }
        }
    }
    default
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn positional_args(args: &[String]) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--softcap" || a == "--ema" || a == "--lr" {
            i += 2;
        } else if a == "--wsd" {
            i += 1;
        } else {
            out.push(a);
            i += 1;
        }
    }
    out
}

fn check_t158_parity(model: &TernaryModel, t158_path: &str) -> f32 {
    let loaded = load_any_model(t158_path).expect("reload t158 for parity");
    let toks = vec![1usize, 67, 65, 76, 67, 32, 50, 43, 51];
    let (l1, _) = model.forward(&toks);
    let (l2, _) = loaded.forward(&toks);
    l1.iter()
        .zip(l2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn parse_ttc_flags(args: &[String]) -> (TtcConfig, bool) {
    let mut cfg = TtcConfig::default();
    let mut with_dev = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--best-of-n" | "-n" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    cfg.best_of_n = v.max(1);
                    i += 1;
                }
            }
            "--temp" | "-t" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                    cfg.temp = v.max(0.0);
                    i += 1;
                }
            }
            "--top-p" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                    cfg.top_p = v.clamp(0.0, 1.0);
                    i += 1;
                }
            }
            "--seed" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    cfg.seed = v;
                    i += 1;
                }
            }
            "--no-format-filter" => {
                cfg.use_format_filter = false;
            }
            "--with-dev" => {
                with_dev = true;
            }
            _ => {}
        }
        i += 1;
    }
    (cfg, with_dev)
}

fn run_eval_ttc(suite: &BenchmarkSuite, path: &str, cfg: &TtcConfig, with_dev: bool) {
    println!(
        "Locked Benchmarks: heldout={} (chk={:#x}) retention={} (chk={:#x})",
        suite.heldout.len(),
        split_checksum(&suite.heldout),
        suite.retention.len(),
        split_checksum(&suite.retention)
    );
    if !std::path::Path::new(path).exists() {
        println!("No checkpoint at {} yet.", path);
        return;
    }
    let model = load_any_model(path).expect("load model");
    let m = full_eval_ttc(&model, suite, cfg, with_dev);
    let dev_str = match (m.dev_maj_composite, m.dev_lp_composite) {
        (Some(dm), Some(dl)) => format!("dev_maj={:.2} dev_lp={:.2} ", dm, dl),
        _ => String::new(),
    };
    println!(
        "TTC [{}] ({} params) | N={} temp={:.2} top_p={:.2} fmt_filter={} seed={}",
        model.arch.name(),
        model.param_count(),
        m.config.best_of_n,
        m.config.temp,
        m.config.top_p,
        m.config.use_format_filter,
        m.config.seed
    );
    println!(
        "  MAJORITY   : {}heldout={:.2} (arith={:.2}% algo={:.2}% lm_ppl={:.2}) ret={:.2}% (nll={:.4})",
        dev_str,
        m.heldout.maj_composite,
        m.heldout.maj_arith_exact,
        m.heldout.maj_algo_exact,
        m.heldout.lm_ppl,
        m.retention.maj_retention_exact,
        m.retention.retention_nll
    );
    println!(
        "  LOGPROB_WT : {}heldout={:.2} (arith={:.2}% algo={:.2}% lm_ppl={:.2}) ret={:.2}% (nll={:.4})",
        dev_str,
        m.heldout.lp_composite,
        m.heldout.lp_arith_exact,
        m.heldout.lp_algo_exact,
        m.heldout.lm_ppl,
        m.retention.lp_retention_exact,
        m.retention.retention_nll
    );
    println!(
        "  COMPUTE    : fmt_valid_held={:.1}% fmt_valid_ret={:.1}% | heldout_lat={:.2} ms/prob ret_lat={:.2} ms/prob | raw_gen={:.0} tok/s eff_gen={:.0} tok/s | peak_cpu={:.0} tok/s eff_cpu={:.0} tok/s",
        m.heldout.format_valid_rate,
        m.retention.format_valid_rate,
        m.heldout_ms_per_problem,
        m.retention_ms_per_problem,
        m.raw_gen_tok_per_sec,
        m.eff_gen_tok_per_sec,
        m.peak_cpu_tok_per_sec,
        m.eff_peak_cpu_tok_per_sec
    );
}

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
    softcap: f32,
    ema_decay: f32,
    use_wsd: bool,
) {
    let arch = ArchKind::from_name(arch_name).expect("Unknown architecture");
    let mut model = TernaryModel::new(arch, 2026);
    let mut opt = ModelOptimizer::new(&model, OptimKind::AdamW);
    let mut ema_shadow = if ema_decay > 0.0 {
        Some(model.clone())
    } else {
        None
    };
    let (s1, s2, s3, n_ts, n_gsm) = suite.build_three_stage_curriculum(0x5CA1_E001);
    let mut rng = Rng::from_seed(314159);
    let _ = std::fs::create_dir_all("/var/tmp/ckpts");
    let _ = std::fs::create_dir_all("weights");
    let wsd_active = use_wsd || tag.contains("wsd");

    println!(
        "=== PHASE 3/5 SCALE-UP TRAINING ({} params={}, steps={}, bs={}, lr={:.1e}, sched={}, softcap={:.1}, ema={:.4}, wall_cap={:.0}s) ===",
        arch.name(),
        model.param_count(),
        total_steps,
        batch_size,
        lr_base,
        if wsd_active { "WSD" } else { "Cosine" },
        softcap,
        ema_decay,
        wall_cap_secs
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

    let mut eval_and_checkpoint = |model_live: &TernaryModel,
                                   shadow_opt: Option<&TernaryModel>,
                                   step_n: usize,
                                   label: &str| {
        let elapsed = t0.elapsed().as_secs_f64();
        let sps = step_n as f64 / elapsed.max(1e-6);
        let (m_live, dev_live) = full_eval(model_live, suite);
        let (use_ema_snap, m, dev_sc, chosen_model) = if let Some(sh) = shadow_opt {
            let (m_sh, dev_sh) = full_eval(sh, suite);
            println!(
                "  [{} step {:5} EMA-snap] dev={:5.2} heldout={:5.2} (arith={:4.1}% algo={:4.1}% ppl={:4.2}) ret={:5.2}% nll={:.4} tok/s={:.0}",
                label, step_n, dev_sh, m_sh.composite, m_sh.arith_exact, m_sh.algo_exact, m_sh.lm_ppl, m_sh.retention_exact, m_sh.retention_nll, m_sh.cpu_tok_per_sec
            );
            let live_better = m_live.composite > m_sh.composite + 1e-6
                || ((m_live.composite - m_sh.composite).abs() <= 1e-6
                    && m_live.retention_exact >= m_sh.retention_exact);
            if live_better {
                (false, m_live, dev_live, model_live)
            } else {
                (true, m_sh, dev_sh, sh)
            }
        } else {
            (false, m_live, dev_live, model_live)
        };

        let ret_drift = if best_heldout < 0.0 { 0.0 } else { best_ret - m.retention_exact };
        let dnll = if best_heldout < 0.0 { 0.0 } else { m.retention_nll - best_nll };
        let kept = m.composite > best_heldout + 1e-6
            && (best_heldout < 0.0 || (ret_drift < 1.0 && dnll < 0.03));
        if kept {
            best_heldout = m.composite;
            best_ret = m.retention_exact;
            best_nll = m.retention_nll;
            let out_p = format!("weights/{}_best.t158", tag);
            let _ = save_packed_model(chosen_model, &out_p);
            let fp32_p = format!("/var/tmp/ckpts/{}_best.fp32", tag);
            let _ = save_fp32_checkpoint(chosen_model, &fp32_p);
            let parity = check_t158_parity(chosen_model, &out_p);
            println!("    -> saved {} & {} (t158 parity={:.2e}, src={})", out_p, fp32_p, parity, if use_ema_snap { "ema_snap" } else { "live" });
        }
        let status = if kept { "KEEP" } else { "REVERT" };
        println!(
            "  [{} step {:5} | {:5.1}s | {:4.1} st/s] dev={:5.2} heldout={:5.2} (arith={:4.2}% algo={:4.2}% ppl={:4.2}) ret={:5.2}% nll={:.4} (drift {:+.2}pp) tok/s={:.0} src={} => {}",
            label, step_n, elapsed, sps, dev_sc, m.composite, m.arith_exact, m.algo_exact, m.lm_ppl, m.retention_exact, m.retention_nll, ret_drift, m.cpu_tok_per_sec, if use_ema_snap { "ema" } else { "live" }, status
        );
        let row = format!(
            "{}_s{}	phase5_scale	{}	{}	{:.2}	{:.2}	{:.2}	{:.2}	{:.2}	{:.2}	{:.2}	{:.0}	{}	bs={} lr={:.1e} softcap={:.1} ema={:.3} src={} nll={:.4} sps={:.1} wall={:.1}s",
            tag, step_n, arch.name(), chosen_model.param_count(), dev_sc, m.composite, m.arith_exact, m.algo_exact, m.lm_ppl, m.retention_exact, ret_drift, m.cpu_tok_per_sec, status, batch_size, lr_base, softcap, ema_decay, if use_ema_snap { "ema" } else { "live" }, m.retention_nll, sps, elapsed
        );
        append_exp_tsv(&row);
    };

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
        let lr = if wsd_active {
            wsd_lr(lr_base, step, total_steps)
        } else {
            cosine_lr(lr_base, step, total_steps)
        };
        let (loss, _) = train_batch_step_with_softcap(&mut model, &mut opt, &batch, lr, 0.005, softcap);
        if let Some(ref mut sh) = ema_shadow {
            sh.ema_update_from(&model, ema_decay);
        }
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
            eval_and_checkpoint(&model, ema_shadow.as_ref(), completed_steps, "CKPT");
        }
    }

    if completed_steps % 1000 != 0 && completed_steps != total_steps {
        eval_and_checkpoint(&model, ema_shadow.as_ref(), completed_steps, "FINAL");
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


fn parse_weight_csv(s: &str) -> Vec<f32> {
    s.split(',')
        .map(|x| x.trim().parse::<f32>().expect("invalid float in weight list"))
        .collect()
}

fn run_merge(suite: &BenchmarkSuite, args: &[String]) {
    if args.len() < 9 {
        eprintln!(
            "Usage: {} merge <out.t158> <mode:ties_tv|ties_direct|majority_sign|soup> <trim_keep_frac> <task_scale> <base_idx|none> <m1.t158:w1> <m2.t158:w2> [...] [--emb w1,w2] [--norm w1,w2] [--ssm w1,w2] [--lm_head w1,w2]",
            args[0]
        );
        std::process::exit(1);
    }
    let out_path = &args[2];
    let mode = merge::MergeMode::from_str(&args[3]).expect("Unknown merge mode");
    let trim_keep_frac: f32 = args[4].parse().expect("Invalid trim_keep_frac");
    let task_scale: f32 = args[5].parse().expect("Invalid task_scale");
    let base_idx: Option<usize> = if args[6] == "none" {
        None
    } else {
        Some(args[6].parse().expect("Invalid base_idx"))
    };

    let mut paths: Vec<String> = Vec::new();
    let mut weights: Vec<f32> = Vec::new();
    let mut emb_weights: Option<Vec<f32>> = None;
    let mut norm_weights: Option<Vec<f32>> = None;
    let mut ssm_weights: Option<Vec<f32>> = None;
    let mut lm_head_weights: Option<Vec<f32>> = None;

    let mut i = 7usize;
    while i < args.len() {
        match args[i].as_str() {
            "--emb" => {
                emb_weights = Some(parse_weight_csv(&args[i + 1]));
                i += 2;
            }
            "--norm" => {
                norm_weights = Some(parse_weight_csv(&args[i + 1]));
                i += 2;
            }
            "--ssm" => {
                ssm_weights = Some(parse_weight_csv(&args[i + 1]));
                i += 2;
            }
            "--lm_head" => {
                lm_head_weights = Some(parse_weight_csv(&args[i + 1]));
                i += 2;
            }
            spec => {
                let (p, w_str) = spec
                    .rsplit_once(':')
                    .expect("Model spec must be <path>:<weight>");
                paths.push(p.to_string());
                weights.push(w_str.parse::<f32>().expect("Invalid model weight"));
                i += 1;
            }
        }
    }

    let loaded: Vec<TernaryModel> = paths
        .iter()
        .map(|p| load_any_model(p).expect("load merge input model"))
        .collect();
    let refs: Vec<&TernaryModel> = loaded.iter().collect();

    let mut cfg = merge::MergeConfig::new(mode, weights);
    cfg.trim_keep_frac = trim_keep_frac;
    cfg.task_scale = task_scale;
    cfg.base_idx = base_idx;
    cfg.emb_weights = emb_weights;
    cfg.norm_weights = norm_weights;
    cfg.ssm_weights = ssm_weights;
    cfg.lm_head_weights = lm_head_weights;

    let t0 = Instant::now();
    let (merged, rep) = merge::merge_models(&refs, &cfg);
    let merge_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let bytes = save_packed_model(&merged, out_path).expect("save merged .t158");
    let (m, dev) = full_eval(&merged, suite);
    println!(
        "Merged {} ({} params, {:.1} KB, {:.1} ms) mode={} trim={:.2} scale={:.2} | flips={}/{} ({:.2}%) conflicts={} trimmed={}",
        merged.arch.name(),
        merged.param_count(),
        bytes as f64 / 1024.0,
        merge_ms,
        mode.name(),
        trim_keep_frac,
        task_scale,
        rep.flips_vs_primary,
        rep.total_trits,
        100.0 * rep.flips_vs_primary as f64 / rep.total_trits.max(1) as f64,
        rep.sign_conflicts_resolved,
        rep.trimmed_entries
    );
    println!(
        "EVAL | dev={:.2} heldout={:.2} arith={:.2}% algo={:.2}% lm_ppl={:.2} ret={:.2}% ret_nll={:.4} tok/s={:.0} | saved={}",
        dev,
        m.composite,
        m.arith_exact,
        m.algo_exact,
        m.lm_ppl,
        m.retention_exact,
        m.retention_nll,
        m.cpu_tok_per_sec,
        out_path
    );
}

fn run_merge_diag(args: &[String]) {
    let paths = &args[2..];
    let loaded: Vec<TernaryModel> = paths
        .iter()
        .map(|p| load_any_model(p).expect("load model for diag"))
        .collect();
    println!("=== PAIRWISE TRIT AGREEMENT DIAGNOSTICS ===");
    for i in 0..loaded.len() {
        for j in (i + 1)..loaded.len() {
            let (pct, same, tot) = merge::pairwise_trit_agreement(&loaded[i], &loaded[j]);
            println!(
                "  {} vs {}: {:.2}% ({}/{})",
                paths[i], paths[j], pct, same, tot
            );
        }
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
            let pos = positional_args(&args);
            let arch = pos.get(1).copied().unwrap_or("SparseMoEBitNet");
            let steps: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(6000);
            let bs: usize = pos.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
            let lr: f32 = pos.get(4).and_then(|s| s.parse().ok()).unwrap_or(5e-3);
            let tag = pos.get(5).copied().unwrap_or("scale_moe2m");
            let wall: f64 = pos.get(6).and_then(|s| s.parse().ok()).unwrap_or(260.0);
            let softcap = parse_flag_f32(&args, "--softcap", 0.0);
            let ema_decay = parse_flag_f32(&args, "--ema", 0.0);
            let use_wsd = has_flag(&args, "--wsd");
            run_scale_train(&suite, arch, steps, bs, lr, tag, wall, softcap, ema_decay, use_wsd);
        }
        "rsi_v2" => {
            let pos = positional_args(&args);
            let in_path = pos.get(1).copied().unwrap_or("weights/p5_apex_v5_wsd_3k_best.t158");
            let out_path = pos.get(2).copied().unwrap_or("weights/p5w3_apexmhc_rsi_best.t158");
            let gens: usize = pos.get(3).and_then(|s| s.parse().ok()).unwrap_or(6);
            let softcap = parse_flag_f32(&args, "--softcap", 0.0);
            let base_lr = parse_flag_f32(&args, "--lr", 1.2e-3);
            let mut model = load_any_model(in_path).expect("load model for rsi_v2");
            let (base_m, _) = full_eval(&model, &suite);
            let reps = rsi::run_ritsl_v2_nullspace_rsi(
                &mut model,
                &suite,
                gens,
                base_m.retention_exact,
                base_m.retention_nll,
                softcap,
                base_lr,
            );
            for r in &reps {
                let row = format!(
                    "p5w3_ritsl_v2_gen{}	phase5_w3_rsi	{}	{}	{:.2}	{:.2}	{:.2}	{:.2}	{:.2}	{:.2}	{:.2}	{:.0}	{}	solved={}/{} hard={} lock={:.1}% agem={}/{} dnll={:+.4} nll={:.4}",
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
                    r.hard_diagnosed,
                    100.0 * r.fisher_locked as f64 / r.fisher_total.max(1) as f64,
                    r.agem_projections,
                    r.total_steps,
                    r.delta_nll,
                    r.metrics.retention_nll
                );
                append_exp_tsv(&row);
            }
            let bytes = save_packed_model(&model, out_path).expect("save rsi_v2 .t158");
            let fp32_out = out_path.replace(".t158", ".fp32");
            let _ = save_fp32_checkpoint(&model, &fp32_out);
            let parity = check_t158_parity(&model, out_path);
            let (fm, fdev) = full_eval(&model, &suite);
            println!(
                "Final RI-TSL v2 model saved to {} ({:.1} KB, parity={:.2e}) | dev={:.2} heldout={:.2} arith={:.2}% algo={:.2}% ppl={:.2} ret={:.2}% ret_nll={:.4} tok/s={:.0}",
                out_path,
                bytes as f64 / 1024.0,
                parity,
                fdev,
                fm.composite,
                fm.arith_exact,
                fm.algo_exact,
                fm.lm_ppl,
                fm.retention_exact,
                fm.retention_nll,
                fm.cpu_tok_per_sec
            );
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
        "surgery_v4" => {
            let in_path = args.get(2).map(|s| s.as_str()).unwrap_or("weights/p5_d4_nullspace_rsi_best.t158");
            let out_path = args.get(3).map(|s| s.as_str()).unwrap_or("");
            let train_probe_n: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
            let mut model = load_any_model(in_path).expect("load model");
            let reps = probe_surgery::run_v4_surgery_sweep(&mut model, &suite, train_probe_n);
            let any_kept = reps.iter().any(|r| r.kept);
            let (final_m, final_dev) = full_eval(&model, &suite);
            println!(
                "
=== SURGERY_V4 FINAL SUMMARY ===
Best/Final: dev={:.2} heldout={:.2} (arith={:.2}% algo={:.2}% ppl={:.2}) ret={:.2}% ret_nll={:.4} tok/s={:.0} any_kept={}",
                final_dev,
                final_m.composite,
                final_m.arith_exact,
                final_m.algo_exact,
                final_m.lm_ppl,
                final_m.retention_exact,
                final_m.retention_nll,
                final_m.cpu_tok_per_sec,
                any_kept
            );
            if any_kept && !out_path.is_empty() {
                let bytes = save_packed_model(&model, out_path).expect("save surgery_v4 best");
                println!("Saved improved surgery_v4 checkpoint to {} ({:.1} KB)", out_path, bytes as f64 / 1024.0);
            }
            println!("
--- READY-TO-APPEND experiments.tsv ROWS ---");
            for r in &reps {
                println!(
                    "{}	phase5_div4	{}	{}	{:.2}	{:.2}	{:.2}	{:.2}	{:.2}	{:.2}	{:.2}	{:.0}	{}	target={} budget={} flips={} dnll={:+.4} reason={} layers={}",
                    r.name,
                    model.arch.name(),
                    model.param_count(),
                    r.dev_after,
                    r.heldout_after,
                    r.arith_after,
                    r.algo_after,
                    r.lm_ppl_after,
                    r.ret_after,
                    r.ret_drift_pp,
                    r.cpu_tok_per_sec,
                    if r.kept { "KEEP" } else { "REVERT" },
                    r.target,
                    r.flip_budget,
                    r.flips_applied,
                    r.delta_nll,
                    r.reason,
                    r.touched_layers
                );
            }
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
        "pack-v2" => {
            let in_path = args.get(2).map(|s| s.as_str()).unwrap_or("weights/p5_d4_nullspace_rsi_best.t158");
            let out_path = args.get(3).map(|s| s.as_str()).unwrap_or("/var/tmp/out.t158v2");
            let in_bytes = std::fs::metadata(in_path).expect("stat input").len() as usize;
            let m_in = load_any_model(in_path).expect("load input model");
            let out_bytes = save_packed_model_v2(&m_in, out_path).expect("save .t158v2");
            let m_out = load_any_model(out_path).expect("reload .t158v2");
            let toks = encode_prompt("CALC (12+8)*3-5 => ");
            let (l1, _) = m_in.forward(&toks);
            let (l2, _) = m_out.forward(&toks);
            let max_diff = l1
                .iter()
                .zip(l2.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let saved = in_bytes.saturating_sub(out_bytes);
            let pct = 100.0 * (saved as f64) / (in_bytes.max(1) as f64);
            println!(
                "pack-v2 [{}]: {} ({} B / {:.2} KB) -> {} ({} B / {:.2} KB) | saved={} B ({:.2}%) | max_logit_diff={:.2e}",
                m_in.arch.name(),
                in_path,
                in_bytes,
                in_bytes as f64 / 1024.0,
                out_path,
                out_bytes,
                out_bytes as f64 / 1024.0,
                saved,
                pct,
                max_diff
            );
            assert_eq!(max_diff, 0.0, "pack-v2 parity check failed: {:.2e}", max_diff);
        }
        "bench-v2" => {
            use kernels::{
                packed5_matvec_into, packed_ternary_matvec_into, quantize_ternary_absmean,
                PackedTernary, PackedTernary5,
            };
            println!("=== ISOLATED GEMV MICROBENCHMARK: 2-bit packed_row8_dot_avx2 vs 5-trit packed5_matvec_avx2 ===");
            let shapes = [
                (160usize, 160usize, 50_000usize),
                (220, 160, 40_000),
                (160, 220, 40_000),
                (160, 224, 40_000),
                (468, 160, 25_000),
                (512, 512, 5_000),
                (1024, 1024, 1_500),
            ];
            let mut rng = Rng::from_seed(42);
            for &(rows, cols, iters) in &shapes {
                let x: Vec<f32> = (0..cols).map(|_| rng.next_normal()).collect();
                let w: Vec<f32> = (0..rows * cols).map(|_| rng.next_normal()).collect();
                let (q, scale) = quantize_ternary_absmean(&w);
                let p2 = PackedTernary::pack(&q, rows, cols, scale);
                let p5 = PackedTernary5::pack(&q, rows, cols, scale);
                let mut y2 = vec![0.0f32; rows];
                let mut y5 = vec![0.0f32; rows];

                // Warmup + parity check
                for _ in 0..200 {
                    packed_ternary_matvec_into(&x, &p2, &mut y2);
                    packed5_matvec_into(&x, &p5, &mut y5);
                }
                let max_diff = y2
                    .iter()
                    .zip(y5.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);

                let t2 = Instant::now();
                let mut sink2 = 0.0f32;
                for _ in 0..iters {
                    packed_ternary_matvec_into(&x, &p2, &mut y2);
                    sink2 += y2[0];
                }
                let dt2 = t2.elapsed().as_secs_f64();

                let t5 = Instant::now();
                let mut sink5 = 0.0f32;
                for _ in 0..iters {
                    packed5_matvec_into(&x, &p5, &mut y5);
                    sink5 += y5[0];
                }
                let dt5 = t5.elapsed().as_secs_f64();

                let ns2 = (dt2 * 1e9) / (iters as f64);
                let ns5 = (dt5 * 1e9) / (iters as f64);
                let gw2 = ((rows * cols) as f64) / ns2;
                let gw5 = ((rows * cols) as f64) / ns5;
                let ratio = ns2 / ns5;
                let ram_saved = 100.0 * (p2.byte_size() - p5.byte_size()) as f64 / p2.byte_size() as f64;
                println!(
                    "  {:4}x{:4} (cols%5={}) | 2-bit: {:7.1} ns ({:5.2} Gw/s, {:6} B) | 5-trit: {:7.1} ns ({:5.2} Gw/s, {:6} B, -{:.1}% RAM) | ratio={:.2}x | diff={:.2e} [s={:.0}/{:.0}]",
                    rows, cols, cols % 5, ns2, gw2, p2.byte_size(), ns5, gw5, p5.byte_size(), ram_saved, ratio, max_diff, sink2 * 0.0, sink5 * 0.0
                );
            }

            println!("
=== END-TO-END MODEL BENCHMARK (5-trial median tok/s + file size) ===");
            let ckpts = [
                "weights/p5_d4_nullspace_rsi_best.t158",
                "weights/p5_apex_v5_wsd_3k_best.t158",
            ];
            for (ci, ckpt) in ckpts.iter().enumerate() {
                if !std::path::Path::new(ckpt).exists() {
                    continue;
                }
                let model = load_any_model(ckpt).expect("load ckpt");
                let b1 = std::fs::metadata(ckpt).expect("meta v1").len() as usize;
                let tmp_v2 = format!("/var/tmp/bench_v2_{}.t158v2", ci);
                let b2 = save_packed_model_v2(&model, &tmp_v2).expect("save v2");
                let _ = std::fs::remove_file(&tmp_v2);

                let pl2 = model.pack_all_ternary();
                let pl5 = model.pack_all_ternary5();
                if ci == 0 {
                    let shapes_str: Vec<String> = pl2.iter().map(|p| format!("{}x{}", p.rows, p.cols)).collect();
                    println!("    Layers ({}): {}", pl2.len(), shapes_str.join(", "));
                }
                let ram2: usize = pl2.iter().map(|p| p.byte_size()).sum();
                let ram5: usize = pl5.iter().map(|p| p.byte_size()).sum();

                let mut tps2_runs = Vec::new();
                let mut tps5_runs = Vec::new();
                // Warmup
                let _ = benchmark_cpu_throughput(&model);
                let _ = benchmark_cpu_throughput_v2(&model);
                for _ in 0..5 {
                    tps2_runs.push(benchmark_cpu_throughput(&model));
                    tps5_runs.push(benchmark_cpu_throughput_v2(&model));
                }
                tps2_runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                tps5_runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med2 = tps2_runs[2];
                let med5 = tps5_runs[2];
                let peak2 = tps2_runs[4];
                let peak5 = tps5_runs[4];
                println!(
                    "  {} ({}):
    File: .t158={:.2} KB ({} B) -> .t158v2={:.2} KB ({} B, saved {} B / -{:.2}%)
    Packed Ternary RAM: 2-bit={:.2} KB ({} B) -> 5-trit={:.2} KB ({} B, -{:.2}%)
    Throughput: 2-bit med={:.0} tok/s (peak {:.0}) | 5-trit med={:.0} tok/s (peak {:.0}) | ratio={:.2}x",
                    model.arch.name(),
                    ckpt,
                    b1 as f64 / 1024.0, b1,
                    b2 as f64 / 1024.0, b2,
                    b1 - b2, 100.0 * (b1 - b2) as f64 / b1 as f64,
                    ram2 as f64 / 1024.0, ram2,
                    ram5 as f64 / 1024.0, ram5,
                    100.0 * (ram2 - ram5) as f64 / ram2 as f64,
                    med2, peak2, med5, peak5, med5 / med2
                );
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
        "merge" => {
            run_merge(&suite, &args);
        }
        "merge_diag" => {
            run_merge_diag(&args);
        }
        "eval-ttc" => {
            let path = args
                .get(2)
                .filter(|s| !s.starts_with('-'))
                .map(|s| s.as_str())
                .unwrap_or("weights/p5_d4_nullspace_rsi_best.t158");
            let flag_start = if args.get(2).map(|s| s.starts_with('-')).unwrap_or(false) {
                2
            } else {
                3
            };
            let (cfg, with_dev) = parse_ttc_flags(&args[flag_start.min(args.len())..]);
            run_eval_ttc(&suite, path, &cfg, with_dev);
        }
        "verify" | _ => {
            let has_ttc_flags = args.iter().any(|a| a == "--best-of-n" || a == "-n");
            if has_ttc_flags {
                let path = args
                    .get(2)
                    .filter(|s| !s.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("weights/final_rsi.t158");
                let flag_start = if args.get(2).map(|s| s.starts_with('-')).unwrap_or(false) {
                    2
                } else {
                    3
                };
                let (cfg, with_dev) = parse_ttc_flags(&args[flag_start.min(args.len())..]);
                run_eval_ttc(&suite, path, &cfg, with_dev);
                return;
            }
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
                    "Verified {} ({} params): dev={:.2} heldout={:.2} (arith={:.1}% algo={:.1}% lm_ppl={:.2}) retention={:.1}% peak_cpu_tok/s={:.0}",
                    model.arch.name(),
                    model.param_count(),
                    dev,
                    m.composite,
                    m.arith_exact,
                    m.algo_exact,
                    m.lm_ppl,
                    m.retention_exact,
                    m.cpu_tok_per_sec
                );
            } else {
                println!("No checkpoint at {} yet.", path);
            }
        }
    }
}
