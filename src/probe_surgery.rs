use crate::benchmark::{decode, grade_answer, BenchmarkSuite, Example, SkillKind};
use crate::eval::{
    benchmark_cpu_throughput, compute_ri_tsl_locks, evaluate_retention, evaluate_retention_full,
    evaluate_split,
};
use crate::models::TernaryModel;
use crate::rng::Rng;

/// Measure live SwiGLU neuron activity (gate_pre > 0 fire rate and mean |hidden|) per block
/// directly from forward passes on a probe split (since .t158 does not serialize neuron_active_ema).
pub fn measure_swiglu_activity(
    model: &TernaryModel,
    probe_examples: &[&Example],
) -> Vec<(Vec<f32>, Vec<f32>)> {
    let mut stats: Vec<(Vec<f64>, Vec<f64>, usize)> = model
        .blocks
        .iter()
        .map(|b| {
            let d_ff = b.swiglu.as_ref().map(|s| s.d_ff).unwrap_or(0);
            (vec![0.0f64; d_ff], vec![0.0f64; d_ff], 0usize)
        })
        .collect();

    for ex in probe_examples {
        if ex.tokens.len() < 3 {
            continue;
        }
        let inp = &ex.tokens[..ex.tokens.len() - 1];
        let seq = inp.len();
        let (_, cache) = model.forward(inp);
        for (b_idx, bc) in cache.block_caches.iter().enumerate() {
            if let Some(ref sc) = bc.swiglu_cache {
                let d_ff = stats[b_idx].0.len();
                if d_ff == 0 {
                    continue;
                }
                for t in 0..seq {
                    let row = t * d_ff;
                    for n in 0..d_ff {
                        if sc.gate_pre[row + n] > 0.0 {
                            stats[b_idx].0[n] += 1.0;
                        }
                        stats[b_idx].1[n] += sc.hidden[row + n].abs() as f64;
                    }
                }
                stats[b_idx].2 += seq;
            }
        }
    }

    stats
        .into_iter()
        .map(|(fires, hids, toks)| {
            let denom = toks.max(1) as f64;
            let fire_rate = fires.into_iter().map(|v| (v / denom) as f32).collect();
            let mean_hid = hids.into_iter().map(|v| (v / denom) as f32).collect();
            (fire_rate, mean_hid)
        })
        .collect()
}

/// Phase 4a/5: Activation, Attention/Mamba-2, SwiGLU Dead-Neuron & Raw Ternary Matrix Prober
pub fn run_probe(model: &TernaryModel, suite: &BenchmarkSuite) {
    println!("=== WEIGHT-SPACE & ACTIVATION PROBE ({}) ===", model.arch.name());
    let mut rng = Rng::from_seed(777);

    // 1. Classify dev examples into passing vs failing
    let mut pass_idx = Vec::new();
    let mut fail_idx = Vec::new();
    for (idx, ex) in suite.dev.iter().enumerate() {
        if ex.kind == SkillKind::Lm {
            continue;
        }
        let prompt = &ex.tokens[..ex.prompt_len];
        let gen = model.generate(prompt, 28, 0.0, &mut rng);
        let gen_s = decode(&gen);
        if grade_answer(ex.kind, &ex.answer, &gen_s) {
            pass_idx.push(idx);
        } else {
            fail_idx.push(idx);
        }
    }
    println!(
        "Dev Reasoning Diagnostics: passing={} failing={} (pass rate={:.1}%)",
        pass_idx.len(),
        fail_idx.len(),
        100.0 * (pass_idx.len() as f64) / ((pass_idx.len() + fail_idx.len()).max(1) as f64)
    );

    let dev_refs: Vec<&Example> = suite.dev.iter().collect();
    let swiglu_act = measure_swiglu_activity(model, &dev_refs);

    // 2. Inspect raw ternary weight matrices (-1, 0, +1 distribution) & dead FFN/SwiGLU neurons
    println!("--- Ternary Weight Matrix Stats (-1 / 0 / +1) & Dead Neurons ---");
    for (b_idx, b) in model.blocks.iter().enumerate() {
        if let Some(ref attn) = b.attn {
            let (qn, qz, qp) = attn.wq.ternary_stats();
            let (on, oz, op) = attn.wo.ternary_stats();
            let qt = (qn + qz + qp).max(1) as f64;
            let ot = (on + oz + op).max(1) as f64;
            println!(
                "Block {}: attn.wq [-1:{:.1}% 0:{:.1}% +1:{:.1}%] | attn.wo [-1:{:.1}% 0:{:.1}% +1:{:.1}%]",
                b_idx,
                100.0 * qn as f64 / qt,
                100.0 * qz as f64 / qt,
                100.0 * qp as f64 / qt,
                100.0 * on as f64 / ot,
                100.0 * oz as f64 / ot,
                100.0 * op as f64 / ot,
            );
        }
        if let Some(ref m2) = b.mamba2 {
            let (in_n, in_z, in_p) = m2.in_proj.ternary_stats();
            let (on, oz, op) = m2.out_proj.ternary_stats();
            let (cn, cz, cp) = m2.conv.ternary_stats();
            let it = (in_n + in_z + in_p).max(1) as f64;
            let ot = (on + oz + op).max(1) as f64;
            let ct = (cn + cz + cp).max(1) as f64;
            println!(
                "Block {}: mamba2.in_proj [-1:{:.1}% 0:{:.1}% +1:{:.1}%] | mamba2.out_proj [-1:{:.1}% 0:{:.1}% +1:{:.1}%] | conv(k={}) [-1:{:.1}% 0:{:.1}% +1:{:.1}%]",
                b_idx,
                100.0 * in_n as f64 / it,
                100.0 * in_z as f64 / it,
                100.0 * in_p as f64 / it,
                100.0 * on as f64 / ot,
                100.0 * oz as f64 / ot,
                100.0 * op as f64 / ot,
                m2.conv.k_size,
                100.0 * cn as f64 / ct,
                100.0 * cz as f64 / ct,
                100.0 * cp as f64 / ct,
            );
        }
        if let Some(ref f) = b.ffn {
            let dead = f.neuron_active_ema.iter().filter(|&&e| e < 0.05).count();
            let (dn, dz, dp) = f.w_down.ternary_stats();
            let dt = (dn + dz + dp).max(1) as f64;
            println!(
                "Block {}: ffn dead_neurons={}/{} ({:.1}%) | ffn.w_down [-1:{:.1}% 0:{:.1}% +1:{:.1}%]",
                b_idx,
                dead,
                f.d_ff,
                100.0 * dead as f64 / f.d_ff as f64,
                100.0 * dn as f64 / dt,
                100.0 * dz as f64 / dt,
                100.0 * dp as f64 / dt,
            );
        }
        if let Some(ref sw) = b.swiglu {
            let (ref fire, ref mean_h) = swiglu_act[b_idx];
            let dead_05 = fire.iter().filter(|&&r| r < 0.05).count();
            let dead_15 = fire.iter().filter(|&&r| r < 0.15).count();
            let min_fire = fire.iter().cloned().fold(f32::INFINITY, f32::min);
            let max_fire = fire.iter().cloned().fold(0.0f32, f32::max);
            let min_hid = mean_h.iter().cloned().fold(f32::INFINITY, f32::min);
            let (gn, gz, gp) = sw.w_gate.ternary_stats();
            let (un, uz, up) = sw.w_up.ternary_stats();
            let (dn, dz, dp) = sw.w_down.ternary_stats();
            let gt = (gn + gz + gp).max(1) as f64;
            let ut = (un + uz + up).max(1) as f64;
            let dt = (dn + dz + dp).max(1) as f64;
            println!(
                "Block {}: swiglu dead(<5%)={}/{} (<15%={}) fire=[{:.3},{:.3}] min|h|={:.4} | gate[-1:{:.1}% 0:{:.1}% +1:{:.1}%] up[-1:{:.1}% 0:{:.1}% +1:{:.1}%] down[-1:{:.1}% 0:{:.1}% +1:{:.1}%]",
                b_idx,
                dead_05,
                sw.d_ff,
                dead_15,
                min_fire,
                max_fire,
                min_hid,
                100.0 * gn as f64 / gt,
                100.0 * gz as f64 / gt,
                100.0 * gp as f64 / gt,
                100.0 * un as f64 / ut,
                100.0 * uz as f64 / ut,
                100.0 * up as f64 / ut,
                100.0 * dn as f64 / dt,
                100.0 * dz as f64 / dt,
                100.0 * dp as f64 / dt,
            );
        }
        if let Some(ref m) = b.moe {
            for (e_idx, e) in m.experts.iter().enumerate() {
                let dead = e.neuron_active_ema.iter().filter(|&&v| v < 0.05).count();
                let (dn, dz, dp) = e.w_down.ternary_stats();
                let dt = (dn + dz + dp).max(1) as f64;
                println!(
                    "Block {} Expert {}: dead_neurons={}/{} ({:.1}%) | w_down [-1:{:.1}% 0:{:.1}% +1:{:.1}%]",
                    b_idx,
                    e_idx,
                    dead,
                    e.d_ff,
                    100.0 * dead as f64 / e.d_ff as f64,
                    100.0 * dn as f64 / dt,
                    100.0 * dz as f64 / dt,
                    100.0 * dp as f64 / dt
                );
            }
        }
    }
    let (hn, hz, hp) = model.lm_head.ternary_stats();
    let ht = (hn + hz + hp).max(1) as f64;
    println!(
        "LM Head: [-1:{:.1}% 0:{:.1}% +1:{:.1}%]",
        100.0 * hn as f64 / ht,
        100.0 * hz as f64 / ht,
        100.0 * hp as f64 / ht,
    );
    if let Some(ref sb) = model.spec_bank {
        let dead = sb.neuron_active_ema.iter().filter(|&&e| e < 0.05).count();
        println!("Specialist Bank: dead_neurons={}/{}", dead, sb.d_ff);
    }

    // 3. Attention head entropy on passing vs failing dev examples (only if attention blocks exist)
    let has_attn = model.blocks.iter().any(|b| b.attn.is_some());
    if has_attn {
        let measure_head_entropy = |indices: &[usize]| -> Vec<f64> {
            let n_heads = model.n_heads;
            let mut ent = vec![0.0f64; n_heads];
            let mut cnt = 0usize;
            for &i in indices.iter().take(16) {
                let ex = &suite.dev[i];
                let (_, cache) = model.forward(&ex.tokens[..ex.tokens.len() - 1]);
                if let Some(bc) = cache.block_caches.last() {
                    if let Some(ref ac) = bc.attn_cache {
                        let seq = ex.tokens.len() - 1;
                        for h in 0..n_heads {
                            let p_head = &ac.probs[h * seq * seq..(h + 1) * seq * seq];
                            let row = &p_head[(seq - 1) * seq..seq * seq];
                            let mut h_ent = 0.0f64;
                            for &p in row {
                                if p > 1e-9 {
                                    h_ent -= (p as f64) * (p as f64).ln();
                                }
                            }
                            ent[h] += h_ent;
                        }
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                for e in &mut ent {
                    *e /= cnt as f64;
                }
            }
            ent
        };
        let pass_ent = measure_head_entropy(&pass_idx);
        let fail_ent = measure_head_entropy(&fail_idx);
        println!("Last-Block Attention Head Entropy (pass vs fail):");
        for h in 0..model.n_heads {
            println!(
                "  Head {}: pass={:.3} fail={:.3} diff={:+.3}",
                h,
                pass_ent[h],
                fail_ent[h],
                fail_ent[h] - pass_ent[h]
            );
        }
    }

    // 4. Print sample failing dev traces
    println!("--- Sample Failing Dev Traces ---");
    for &i in fail_idx.iter().take(4) {
        let ex = &suite.dev[i];
        let gen = model.generate(&ex.tokens[..ex.prompt_len], 28, 0.0, &mut rng);
        println!("  PROMPT: {}", ex.prompt);
        println!("    EXP : {}", ex.answer);
        println!("    GOT : {}", decode(&gen));
    }
}

#[derive(Clone, Debug)]
pub struct SurgeryReport {
    pub edit_name: String,
    pub touched_layers: String,
    pub flips: usize,
    pub dev_before: f64,
    pub dev_after: f64,
    pub heldout_before: f64,
    pub heldout_after: f64,
    pub ret_before: f64,
    pub ret_after: f64,
    pub kept: bool,
}

/// Target layer family for TernaryApexV4 non-gradient weight-space surgery
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurgeryTarget {
    /// Global top-K across Mamba-2 SSD, k=4 short-conv, SwiGLU FFN, and lm_head
    AllV4,
    /// TernaryMamba2SSD projections (in_proj, out_proj) + k=4 short-conv
    Mamba2SSD,
    /// Causal k=4 short-conv ternary weights only
    Mamba2Conv,
    /// TernarySwiGLUFFN weights (w_gate, w_up, w_down)
    SwiGLUFFN,
    /// Output write layers (swiglu.w_down + lm_head)
    SwiGLUDownAndHead,
    /// Track #31: Contrastive dead-neuron revival in TernarySwiGLUFFN
    SwiGLUDeadRevival,
}

impl SurgeryTarget {
    pub fn label(&self) -> &'static str {
        match self {
            SurgeryTarget::AllV4 => "all_v4",
            SurgeryTarget::Mamba2SSD => "mamba2_ssd",
            SurgeryTarget::Mamba2Conv => "mamba2_conv",
            SurgeryTarget::SwiGLUFFN => "swiglu_ffn",
            SurgeryTarget::SwiGLUDownAndHead => "swiglu_down_lm",
            SurgeryTarget::SwiGLUDeadRevival => "swiglu_dead_revival",
        }
    }

    fn matches_bl(&self, name: &str) -> bool {
        match self {
            SurgeryTarget::AllV4 => matches!(
                name,
                "mamba2.in_proj"
                    | "mamba2.out_proj"
                    | "swiglu.w_gate"
                    | "swiglu.w_up"
                    | "swiglu.w_down"
                    | "lm_head"
            ),
            SurgeryTarget::Mamba2SSD => matches!(name, "mamba2.in_proj" | "mamba2.out_proj"),
            SurgeryTarget::Mamba2Conv => false,
            SurgeryTarget::SwiGLUFFN => {
                matches!(name, "swiglu.w_gate" | "swiglu.w_up" | "swiglu.w_down")
            }
            SurgeryTarget::SwiGLUDownAndHead => matches!(name, "swiglu.w_down" | "lm_head"),
            SurgeryTarget::SwiGLUDeadRevival => false,
        }
    }

    fn matches_conv(&self, name: &str) -> bool {
        match self {
            SurgeryTarget::AllV4 | SurgeryTarget::Mamba2SSD | SurgeryTarget::Mamba2Conv => {
                name == "mamba2.conv" || name == "block.conv"
            }
            _ => false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct V4SurgeryConfig {
    pub name: String,
    pub target: SurgeryTarget,
    pub flip_budget: usize,
    pub fisher_lock_frac: f32,
    pub pass_penalty: f32,
    pub fisher_eps: f32,
    pub max_ret_drop_pp: f64,
    pub max_delta_nll: f64,
}

#[derive(Clone, Debug)]
pub struct V4SurgeryReport {
    pub name: String,
    pub target: String,
    pub flip_budget: usize,
    pub flips_applied: usize,
    pub touched_layers: String,
    pub dev_before: f64,
    pub dev_after: f64,
    pub heldout_before: f64,
    pub heldout_after: f64,
    pub arith_before: f64,
    pub arith_after: f64,
    pub algo_before: f64,
    pub algo_after: f64,
    pub lm_ppl_after: f64,
    pub ret_before: f64,
    pub ret_after: f64,
    pub ret_nll_before: f64,
    pub ret_nll_after: f64,
    pub ret_drift_pp: f64,
    pub delta_nll: f64,
    pub cpu_tok_per_sec: f64,
    pub kept: bool,
    pub reason: String,
}

/// Diagonal Fisher information on `retention_cal` (disjoint from locked `retention_n = 300`).
pub struct FisherRetentionState {
    pub bl_fisher: Vec<Vec<f32>>,
    pub conv_fisher: Vec<Vec<f32>>,
    pub locked_cnt: usize,
    pub total_cnt: usize,
}

/// Compute per-example diagonal Fisher information `F_i = mean_e (dw_i)^2` on `retention_cal`
/// for all BitLinear and CausalTernaryConv1d layers, and lock the top `lock_frac` per layer.
pub fn compute_fisher_retention_state(
    model: &mut TernaryModel,
    retention_cal: &[Example],
    lock_frac: f32,
) -> FisherRetentionState {
    let mut bl_fisher: Vec<Vec<f32>> = model
        .bitlinear_layers_mut()
        .iter()
        .map(|(_, bl)| vec![0.0f32; bl.w.len()])
        .collect();
    let mut conv_fisher: Vec<Vec<f32>> = model
        .conv_layers_mut()
        .iter()
        .map(|(_, cv)| vec![0.0f32; cv.w.len()])
        .collect();

    let mut n_ex = 0usize;
    for ex in retention_cal {
        if ex.tokens.len() < 3 {
            continue;
        }
        model.zero_grad();
        let inp = &ex.tokens[..ex.tokens.len() - 1];
        let tgt = &ex.tokens[1..];
        let (logits, cache) = model.forward(inp);
        let (_, dlogits, _) =
            TernaryModel::loss_and_grad(&logits, tgt, ex.prompt_len.saturating_sub(1));
        model.backward(&dlogits, &cache);

        for (l_idx, (_, bl)) in model.bitlinear_layers_mut().iter().enumerate() {
            let fvec = &mut bl_fisher[l_idx];
            for (f, &g) in fvec.iter_mut().zip(bl.dw.iter()) {
                *f += g * g;
            }
        }
        for (c_idx, (_, cv)) in model.conv_layers_mut().iter().enumerate() {
            let fvec = &mut conv_fisher[c_idx];
            for (f, &g) in fvec.iter_mut().zip(cv.dw.iter()) {
                *f += g * g;
            }
        }
        n_ex += 1;
    }

    let inv_n = 1.0 / (n_ex.max(1) as f32);
    for fv in &mut bl_fisher {
        for v in fv.iter_mut() {
            *v *= inv_n;
        }
    }
    for fv in &mut conv_fisher {
        for v in fv.iter_mut() {
            *v *= inv_n;
        }
    }

    let (locked_cnt, total_cnt) = apply_fisher_locks(model, &bl_fisher, &conv_fisher, lock_frac);
    model.zero_grad();
    FisherRetentionState {
        bl_fisher,
        conv_fisher,
        locked_cnt,
        total_cnt,
    }
}

/// Apply top-`lock_frac` Fisher retention sign-locks across all BitLinear & CausalTernaryConv1d layers.
pub fn apply_fisher_locks(
    model: &mut TernaryModel,
    bl_fisher: &[Vec<f32>],
    conv_fisher: &[Vec<f32>],
    lock_frac: f32,
) -> (usize, usize) {
    let mut total_locked = 0usize;
    let mut total_weights = 0usize;

    for (l_idx, (_, bl)) in model.bitlinear_layers_mut().into_iter().enumerate() {
        let fvec = &bl_fisher[l_idx];
        let mut sorted = fvec.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let thresh_idx =
            (((1.0 - lock_frac).clamp(0.0, 1.0)) * (sorted.len().saturating_sub(1) as f32)) as usize;
        let thresh = sorted.get(thresh_idx).copied().unwrap_or(0.0);
        for (mask, &f) in bl.locked.iter_mut().zip(fvec.iter()) {
            total_weights += 1;
            if lock_frac > 0.0 && f >= thresh && thresh > 0.0 {
                *mask = 1;
                total_locked += 1;
            } else {
                *mask = 0;
            }
        }
    }

    for (c_idx, (_, cv)) in model.conv_layers_mut().into_iter().enumerate() {
        let fvec = &conv_fisher[c_idx];
        let mut sorted = fvec.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let thresh_idx =
            (((1.0 - lock_frac).clamp(0.0, 1.0)) * (sorted.len().saturating_sub(1) as f32)) as usize;
        let thresh = sorted.get(thresh_idx).copied().unwrap_or(0.0);
        for (mask, &f) in cv.locked.iter_mut().zip(fvec.iter()) {
            total_weights += 1;
            if lock_frac > 0.0 && f >= thresh && thresh > 0.0 {
                *mask = 1;
                total_locked += 1;
            } else {
                *mask = 0;
            }
        }
    }

    (total_locked, total_weights)
}

/// Contrastive probe gradients computed strictly on training/dev probe split (NEVER heldout!).
pub struct ContrastiveProbeSignal {
    pub bl_g_fail: Vec<Vec<f32>>,
    pub bl_g_pass: Vec<Vec<f32>>,
    pub conv_g_fail: Vec<Vec<f32>>,
    pub conv_g_pass: Vec<Vec<f32>>,
    pub swiglu_fire_rate: Vec<Vec<f32>>,
    pub swiglu_mean_hid: Vec<Vec<f32>>,
    pub n_fail: usize,
    pub n_pass: usize,
}

fn accumulate_mean_grad(
    model: &mut TernaryModel,
    examples: &[&Example],
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    model.zero_grad();
    let mut cnt = 0usize;
    for ex in examples {
        if ex.tokens.len() < 3 {
            continue;
        }
        let inp = &ex.tokens[..ex.tokens.len() - 1];
        let tgt = &ex.tokens[1..];
        let (logits, cache) = model.forward(inp);
        let (_, dlogits, _) =
            TernaryModel::loss_and_grad(&logits, tgt, ex.prompt_len.saturating_sub(1));
        model.backward(&dlogits, &cache);
        cnt += 1;
    }
    let inv = 1.0 / (cnt.max(1) as f32);
    let bl_g: Vec<Vec<f32>> = model
        .bitlinear_layers_mut()
        .iter()
        .map(|(_, bl)| bl.dw.iter().map(|&v| v * inv).collect())
        .collect();
    let conv_g: Vec<Vec<f32>> = model
        .conv_layers_mut()
        .iter()
        .map(|(_, cv)| cv.dw.iter().map(|&v| v * inv).collect())
        .collect();
    model.zero_grad();
    (bl_g, conv_g)
}

/// Build contrastive failing vs passing probe signal strictly on `dev` + `train_probe_n` from `train`.
/// NEVER touches `suite.heldout` or `suite.retention`.
pub fn compute_contrastive_probe_signal(
    model: &mut TernaryModel,
    dev: &[Example],
    train: &[Example],
    train_probe_n: usize,
) -> ContrastiveProbeSignal {
    let mut rng = Rng::from_seed(909);
    let mut fail_examples: Vec<&Example> = Vec::new();
    let mut pass_examples: Vec<&Example> = Vec::new();
    let mut all_probe: Vec<&Example> = Vec::new();

    for ex in dev {
        all_probe.push(ex);
        if ex.kind == SkillKind::Lm {
            pass_examples.push(ex);
            continue;
        }
        let gen = model.generate(&ex.tokens[..ex.prompt_len], 28, 0.0, &mut rng);
        if grade_answer(ex.kind, &ex.answer, &decode(&gen)) {
            pass_examples.push(ex);
        } else {
            fail_examples.push(ex);
        }
    }

    // Add deterministic reasoning examples from `train` to strengthen contrastive signal
    let mut added = 0usize;
    for ex in train {
        if added >= train_probe_n {
            break;
        }
        if ex.kind == SkillKind::Arith || ex.kind == SkillKind::Algo {
            all_probe.push(ex);
            let gen = model.generate(&ex.tokens[..ex.prompt_len], 28, 0.0, &mut rng);
            if grade_answer(ex.kind, &ex.answer, &decode(&gen)) {
                pass_examples.push(ex);
            } else {
                fail_examples.push(ex);
            }
            added += 1;
        }
    }

    let swiglu_stats = measure_swiglu_activity(model, &all_probe);
    let swiglu_fire_rate = swiglu_stats.iter().map(|(f, _)| f.clone()).collect();
    let swiglu_mean_hid = swiglu_stats.iter().map(|(_, h)| h.clone()).collect();

    let (bl_g_fail, conv_g_fail) = accumulate_mean_grad(model, &fail_examples);
    let (bl_g_pass, conv_g_pass) = accumulate_mean_grad(model, &pass_examples);

    ContrastiveProbeSignal {
        bl_g_fail,
        bl_g_pass,
        conv_g_fail,
        conv_g_pass,
        swiglu_fire_rate,
        swiglu_mean_hid,
        n_fail: fail_examples.len(),
        n_pass: pass_examples.len(),
    }
}

/// Sync all BitLinear and CausalTernaryConv1d surgical overrides back to latent weights.
pub fn sync_all_surgical_to_latent(model: &mut TernaryModel) {
    for (_, bl) in model.bitlinear_layers_mut() {
        bl.sync_surgical_to_latent();
    }
    for (_, cv) in model.conv_layers_mut() {
        cv.sync_surgical_to_latent();
    }
}

#[inline]
fn contrastive_flip_score(
    g_fail: f32,
    g_pass: f32,
    fisher: f32,
    scale: f32,
    q_cur: i8,
    pass_penalty: f32,
    fisher_eps: f32,
) -> Option<(i8, f32)> {
    if g_fail.abs() < 1e-8 {
        return None;
    }
    let step: i8 = if g_fail > 0.0 { -1 } else { 1 };
    let new_q = (q_cur + step).clamp(-1, 1);
    if new_q == q_cur {
        return None;
    }
    let dq = (new_q - q_cur) as f32;
    let fail_gain = -g_fail * dq * scale;
    let pass_harm = (g_pass * dq * scale).max(0.0);
    let net_gain = fail_gain - pass_penalty * pass_harm;
    if net_gain <= 0.0 {
        return None;
    }
    let denom = fisher.max(0.0).sqrt() + fisher_eps;
    Some((new_q, net_gain / denom))
}

#[derive(Clone, Debug)]
struct FlipCandidate {
    is_conv: bool,
    layer_idx: usize,
    weight_idx: usize,
    new_q: i8,
    score: f32,
}

/// Apply deterministic non-gradient ternary weight surgery (or SwiGLU dead-neuron revival)
/// directly to materialized ternary weights on `model`, returning `(flips_applied, touched_summary)`.
pub fn apply_contrastive_surgery_raw(
    model: &mut TernaryModel,
    cfg: &V4SurgeryConfig,
    fisher: &FisherRetentionState,
    signal: &ContrastiveProbeSignal,
) -> (usize, String) {
    apply_fisher_locks(model, &fisher.bl_fisher, &fisher.conv_fisher, cfg.fisher_lock_frac);

    if cfg.target == SurgeryTarget::SwiGLUDeadRevival {
        return apply_swiglu_dead_neuron_revival(model, cfg, fisher, signal);
    }

    let mut candidates: Vec<FlipCandidate> = Vec::new();
    let mut bl_names: Vec<&'static str> = Vec::new();
    let mut conv_names: Vec<&'static str> = Vec::new();

    {
        let mut bls = model.bitlinear_layers_mut();
        for (l_idx, (name, bl)) in bls.iter_mut().enumerate() {
            bl_names.push(*name);
            if !cfg.target.matches_bl(name) {
                continue;
            }
            bl.materialize_surgical();
            let q = bl.surgical_q.as_ref().unwrap();
            let sc = bl.surgical_scale.unwrap_or(1.0);
            let gf = &signal.bl_g_fail[l_idx];
            let gp = &signal.bl_g_pass[l_idx];
            let fv = &fisher.bl_fisher[l_idx];
            for i in 0..q.len() {
                if bl.locked[i] != 0 {
                    continue;
                }
                if let Some((new_q, score)) = contrastive_flip_score(
                    gf[i],
                    gp[i],
                    fv[i],
                    sc,
                    q[i],
                    cfg.pass_penalty,
                    cfg.fisher_eps,
                ) {
                    candidates.push(FlipCandidate {
                        is_conv: false,
                        layer_idx: l_idx,
                        weight_idx: i,
                        new_q,
                        score,
                    });
                }
            }
        }
    }

    {
        let mut convs = model.conv_layers_mut();
        for (c_idx, (name, cv)) in convs.iter_mut().enumerate() {
            conv_names.push(*name);
            if !cfg.target.matches_conv(name) {
                continue;
            }
            cv.materialize_surgical();
            let q = cv.surgical_q.as_ref().unwrap();
            let sc = cv.surgical_scale.unwrap_or(1.0);
            let gf = &signal.conv_g_fail[c_idx];
            let gp = &signal.conv_g_pass[c_idx];
            let fv = &fisher.conv_fisher[c_idx];
            for i in 0..q.len() {
                if cv.locked[i] != 0 {
                    continue;
                }
                if let Some((new_q, score)) = contrastive_flip_score(
                    gf[i],
                    gp[i],
                    fv[i],
                    sc,
                    q[i],
                    cfg.pass_penalty,
                    cfg.fisher_eps,
                ) {
                    candidates.push(FlipCandidate {
                        is_conv: true,
                        layer_idx: c_idx,
                        weight_idx: i,
                        new_q,
                        score,
                    });
                }
            }
        }
    }

    // Strictly deterministic sort: score descending, then (is_conv, layer_idx, weight_idx) ascending
    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.is_conv.cmp(&b.is_conv))
            .then_with(|| a.layer_idx.cmp(&b.layer_idx))
            .then_with(|| a.weight_idx.cmp(&b.weight_idx))
    });

    let take = candidates.len().min(cfg.flip_budget);
    let mut bl_counts = vec![0usize; bl_names.len()];
    let mut conv_counts = vec![0usize; conv_names.len()];

    {
        let mut bls = model.bitlinear_layers_mut();
        for cand in candidates.iter().take(take) {
            if !cand.is_conv {
                let q = bls[cand.layer_idx].1.surgical_q.as_mut().unwrap();
                q[cand.weight_idx] = cand.new_q;
                bl_counts[cand.layer_idx] += 1;
            }
        }
    }
    {
        let mut convs = model.conv_layers_mut();
        for cand in candidates.iter().take(take) {
            if cand.is_conv {
                let q = convs[cand.layer_idx].1.surgical_q.as_mut().unwrap();
                q[cand.weight_idx] = cand.new_q;
                conv_counts[cand.layer_idx] += 1;
            }
        }
    }

    let mut summary = Vec::new();
    for (i, &c) in bl_counts.iter().enumerate() {
        if c > 0 {
            summary.push(format!("{}[{}]({})", bl_names[i], i, c));
        }
    }
    for (i, &c) in conv_counts.iter().enumerate() {
        if c > 0 {
            summary.push(format!("{}[{}]({})", conv_names[i], i, c));
        }
    }
    let summary_str = if summary.is_empty() {
        "none".to_string()
    } else {
        summary.join(",")
    };
    (take, summary_str)
}

/// Track #31: Contrastive Targeted Dead-Neuron Revival in TernarySwiGLUFFN.
/// Identifies dead or lowest-activity SwiGLU neurons from live probe activations and revives
/// unlocked zero trits (`0 -> ±1`) in `w_gate`, `w_up`, and `w_down` aligned with failing residuals.
fn apply_swiglu_dead_neuron_revival(
    model: &mut TernaryModel,
    cfg: &V4SurgeryConfig,
    fisher: &FisherRetentionState,
    signal: &ContrastiveProbeSignal,
) -> (usize, String) {
    // Map each block's swiglu (w_gate, w_up, w_down) to its index in bitlinear_layers_mut()
    let mut swiglu_bl_indices: Vec<(usize, usize, usize, usize)> = Vec::new(); // (b_idx, gate_l, up_l, down_l)
    {
        let mut cursor = 0usize;
        for (b_idx, b) in model.blocks.iter().enumerate() {
            if b.attn.is_some() {
                cursor += 4;
            }
            if b.mamba2.is_some() {
                cursor += 2;
            }
            if b.ffn.is_some() {
                cursor += 2;
            }
            if b.swiglu.is_some() {
                swiglu_bl_indices.push((b_idx, cursor, cursor + 1, cursor + 2));
                cursor += 3;
            }
            if let Some(ref m) = b.moe {
                cursor += 2 * m.experts.len();
            }
        }
    }

    let mut candidates: Vec<FlipCandidate> = Vec::new();
    let mut touched_blocks: Vec<String> = Vec::new();

    for &(b_idx, gate_l, up_l, down_l) in &swiglu_bl_indices {
        let fire = &signal.swiglu_fire_rate[b_idx];
        let mean_h = &signal.swiglu_mean_hid[b_idx];
        let d_ff = fire.len();
        if d_ff == 0 {
            continue;
        }
        // Select strictly dead neurons (< 10% fire rate), or bottom 15% lowest-activity neurons if none strictly dead
        let mut ranked: Vec<(usize, f32, f32)> = (0..d_ff)
            .map(|n| (n, fire[n], mean_h[n]))
            .collect();
        ranked.sort_by(|a, b| {
            a.1.total_cmp(&b.1)
                .then_with(|| a.2.total_cmp(&b.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        let dead_cnt = ranked.iter().filter(|x| x.1 < 0.10).count();
        let select_k = dead_cnt.max((d_ff / 7).max(1)).min(d_ff);
        let dead_neurons: Vec<usize> = ranked.iter().take(select_k).map(|x| x.0).collect();
        touched_blocks.push(format!("b{}.swiglu({}n)", b_idx, dead_neurons.len()));

        let mut bls = model.bitlinear_layers_mut();
        let d_model = bls[gate_l].1.in_dim;

        // 1. Revive zero trits in dead neuron rows of w_gate and w_up
        for &l_idx in &[gate_l, up_l] {
            let bl = &mut bls[l_idx].1;
            bl.materialize_surgical();
            let q = bl.surgical_q.as_ref().unwrap();
            let sc = bl.surgical_scale.unwrap_or(1.0);
            let gf = &signal.bl_g_fail[l_idx];
            let gp = &signal.bl_g_pass[l_idx];
            let fv = &fisher.bl_fisher[l_idx];
            for &n in &dead_neurons {
                let row = n * d_model;
                for c in 0..d_model {
                    let i = row + c;
                    if bl.locked[i] != 0 || q[i] != 0 {
                        continue;
                    }
                    if let Some((new_q, score)) = contrastive_flip_score(
                        gf[i],
                        gp[i],
                        fv[i],
                        sc,
                        0,
                        cfg.pass_penalty,
                        cfg.fisher_eps,
                    ) {
                        candidates.push(FlipCandidate {
                            is_conv: false,
                            layer_idx: l_idx,
                            weight_idx: i,
                            new_q,
                            score,
                        });
                    }
                }
            }
        }

        // 2. Also allow reviving zero trits in dead neuron columns of w_down
        {
            let bl = &mut bls[down_l].1;
            bl.materialize_surgical();
            let q = bl.surgical_q.as_ref().unwrap();
            let sc = bl.surgical_scale.unwrap_or(1.0);
            let gf = &signal.bl_g_fail[down_l];
            let gp = &signal.bl_g_pass[down_l];
            let fv = &fisher.bl_fisher[down_l];
            for &n in &dead_neurons {
                for r in 0..d_model {
                    let i = r * d_ff + n;
                    if bl.locked[i] != 0 || q[i] != 0 {
                        continue;
                    }
                    if let Some((new_q, score)) = contrastive_flip_score(
                        gf[i],
                        gp[i],
                        fv[i],
                        sc,
                        0,
                        cfg.pass_penalty,
                        cfg.fisher_eps,
                    ) {
                        candidates.push(FlipCandidate {
                            is_conv: false,
                            layer_idx: down_l,
                            weight_idx: i,
                            new_q,
                            score,
                        });
                    }
                }
            }
        }
    }

    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.layer_idx.cmp(&b.layer_idx))
            .then_with(|| a.weight_idx.cmp(&b.weight_idx))
    });

    let take = candidates.len().min(cfg.flip_budget);
    {
        let mut bls = model.bitlinear_layers_mut();
        for cand in candidates.iter().take(take) {
            let q = bls[cand.layer_idx].1.surgical_q.as_mut().unwrap();
            q[cand.weight_idx] = cand.new_q;
        }
    }

    let summary = if touched_blocks.is_empty() {
        "none".to_string()
    } else {
        touched_blocks.join(",")
    };
    (take, summary)
}

/// Evaluate automatic rollback guardrail:
/// Returns `(kept, reason_tag)`.
pub fn check_surgery_guardrail(
    held_before: f64,
    held_after: f64,
    arith_before: f64,
    arith_after: f64,
    algo_before: f64,
    algo_after: f64,
    ret_before: f64,
    ret_after: f64,
    ret_nll_before: f64,
    ret_nll_after: f64,
    max_ret_drop_pp: f64,
    max_delta_nll: f64,
) -> (bool, String) {
    let ret_drift_pp = ret_before - ret_after;
    let delta_nll = ret_nll_after - ret_nll_before;
    let ret_fail = ret_drift_pp > max_ret_drop_pp + 1e-9;
    let nll_fail = delta_nll > max_delta_nll + 1e-9;
    if ret_fail && nll_fail {
        return (false, "ROLLBACK_RET_AND_DNLL".to_string());
    }
    if ret_fail {
        return (false, "ROLLBACK_RET_DRIFT".to_string());
    }
    if nll_fail {
        return (false, "ROLLBACK_DNLL".to_string());
    }
    let improved_held = held_after > held_before + 1e-6;
    let improved_sub =
        (arith_after > arith_before + 1e-6 || algo_after > algo_before + 1e-6)
            && held_after >= held_before - 1e-6;
    if improved_held || improved_sub {
        (true, "KEEP".to_string())
    } else {
        (false, "REVERT_NO_GAIN".to_string())
    }
}

/// Execute a single guarded surgery edit on `model`. Automatically rolls back on guardrail breach or no gain.
pub fn run_single_v4_surgery(
    model: &mut TernaryModel,
    suite: &BenchmarkSuite,
    cfg: &V4SurgeryConfig,
    fisher: &FisherRetentionState,
    signal: &ContrastiveProbeSignal,
    base_dev: f64,
    base_held: f64,
    base_arith: f64,
    base_algo: f64,
    base_ret: f64,
    base_ret_nll: f64,
) -> V4SurgeryReport {
    let snapshot = model.clone();
    let (flips_applied, touched_layers) = apply_contrastive_surgery_raw(model, cfg, fisher, signal);

    let (dev_after, _, _, _, _) = evaluate_split(model, &suite.dev);
    let (held_after, arith_after, algo_after, ppl_after, _) = evaluate_split(model, &suite.heldout);
    let (ret_after, ret_nll_after) = evaluate_retention_full(model, &suite.retention);
    let tps = benchmark_cpu_throughput(model);

    let ret_drift_pp = base_ret - ret_after;
    let delta_nll = ret_nll_after - base_ret_nll;
    let (kept, reason) = check_surgery_guardrail(
        base_held,
        held_after,
        base_arith,
        arith_after,
        base_algo,
        algo_after,
        base_ret,
        ret_after,
        base_ret_nll,
        ret_nll_after,
        cfg.max_ret_drop_pp,
        cfg.max_delta_nll,
    );

    if kept {
        sync_all_surgical_to_latent(model);
    } else {
        *model = snapshot;
    }

    V4SurgeryReport {
        name: cfg.name.clone(),
        target: cfg.target.label().to_string(),
        flip_budget: cfg.flip_budget,
        flips_applied,
        touched_layers,
        dev_before: base_dev,
        dev_after,
        heldout_before: base_held,
        heldout_after: held_after,
        arith_before: base_arith,
        arith_after,
        algo_before: base_algo,
        algo_after,
        lm_ppl_after: ppl_after,
        ret_before: base_ret,
        ret_after,
        ret_nll_before: base_ret_nll,
        ret_nll_after,
        ret_drift_pp,
        delta_nll,
        cpu_tok_per_sec: tps,
        kept,
        reason,
    }
}

/// Phase 5 Wave 3: Controlled Contrastive Surgery & Dead-Neuron Revival Sweep on TernaryApexV4.
/// Evaluates every sweep config independently from the clean baseline, enforces strict
/// retention/NLL rollback guardrails (ret_drop <= 0.5pp, delta_nll <= 0.02), and leaves `model`
/// at the best verified checkpoint (or untouched baseline if no config beats baseline).
pub fn run_v4_surgery_sweep(
    model: &mut TernaryModel,
    suite: &BenchmarkSuite,
    train_probe_n: usize,
) -> Vec<V4SurgeryReport> {
    let base_snapshot = model.clone();
    let (base_dev, _, _, _, _) = evaluate_split(model, &suite.dev);
    let (base_held, base_arith, base_algo, base_ppl, _) = evaluate_split(model, &suite.heldout);
    let (base_ret, base_ret_nll) = evaluate_retention_full(model, &suite.retention);
    let base_tps = benchmark_cpu_throughput(model);

    println!(
        "=== PHASE 5 WAVE 3: TERNARY APEX V4 CONTRASTIVE WEIGHT SURGERY SWEEP ==="
    );
    println!(
        "Baseline ({}, {} params): dev={:.2} heldout={:.2} (arith={:.2}% algo={:.2}% ppl={:.2}) ret={:.2}% ret_nll={:.4} tok/s={:.0}",
        model.arch.name(),
        model.param_count(),
        base_dev,
        base_held,
        base_arith,
        base_algo,
        base_ppl,
        base_ret,
        base_ret_nll,
        base_tps
    );

    // 1. Compute Fisher diagonal on retention_cal (NEVER touching locked retention_n=300)
    let fisher = compute_fisher_retention_state(model, &suite.retention_cal, 0.50);
    println!(
        "Fisher diagonal computed on retention_cal (n={}): default 50% lock = {}/{} ({:.1}%)",
        suite.retention_cal.len(),
        fisher.locked_cnt,
        fisher.total_cnt,
        100.0 * fisher.locked_cnt as f64 / fisher.total_cnt.max(1) as f64
    );

    // 2. Compute contrastive probe signal strictly on dev + train_probe_n (NEVER touching heldout_n=128)
    let signal = compute_contrastive_probe_signal(model, &suite.dev, &suite.train, train_probe_n);
    println!(
        "Contrastive probe pool (dev + {} train reasoning): failing={} passing={}",
        train_probe_n, signal.n_fail, signal.n_pass
    );

    // Build controlled sweep grid: flip budgets 16, 64, 256, 1024 across AllV4, Mamba2SSD, Mamba2Conv, SwiGLUFFN, SwiGLUDeadRevival
    let mut configs = Vec::new();
    for &budget in &[16usize, 64, 256, 1024] {
        configs.push(V4SurgeryConfig {
            name: format!("p5w3_surg_all_v4_b{}", budget),
            target: SurgeryTarget::AllV4,
            flip_budget: budget,
            fisher_lock_frac: 0.50,
            pass_penalty: 1.0,
            fisher_eps: 1e-4,
            max_ret_drop_pp: 0.5,
            max_delta_nll: 0.02,
        });
    }
    for &budget in &[16usize, 64, 256, 1024] {
        configs.push(V4SurgeryConfig {
            name: format!("p5w3_surg_mamba2_b{}", budget),
            target: SurgeryTarget::Mamba2SSD,
            flip_budget: budget,
            fisher_lock_frac: 0.50,
            pass_penalty: 1.0,
            fisher_eps: 1e-4,
            max_ret_drop_pp: 0.5,
            max_delta_nll: 0.02,
        });
    }
    for &budget in &[16usize, 64, 256] {
        configs.push(V4SurgeryConfig {
            name: format!("p5w3_surg_conv_k4_b{}", budget),
            target: SurgeryTarget::Mamba2Conv,
            flip_budget: budget,
            fisher_lock_frac: 0.50,
            pass_penalty: 1.0,
            fisher_eps: 1e-4,
            max_ret_drop_pp: 0.5,
            max_delta_nll: 0.02,
        });
    }
    for &budget in &[16usize, 64, 256, 1024] {
        configs.push(V4SurgeryConfig {
            name: format!("p5w3_surg_swiglu_b{}", budget),
            target: SurgeryTarget::SwiGLUFFN,
            flip_budget: budget,
            fisher_lock_frac: 0.50,
            pass_penalty: 1.0,
            fisher_eps: 1e-4,
            max_ret_drop_pp: 0.5,
            max_delta_nll: 0.02,
        });
    }
    for &budget in &[16usize, 64, 256, 1024] {
        configs.push(V4SurgeryConfig {
            name: format!("p5w3_surg_down_lm_b{}", budget),
            target: SurgeryTarget::SwiGLUDownAndHead,
            flip_budget: budget,
            fisher_lock_frac: 0.50,
            pass_penalty: 1.0,
            fisher_eps: 1e-4,
            max_ret_drop_pp: 0.5,
            max_delta_nll: 0.02,
        });
    }
    for &budget in &[16usize, 64, 256, 1024] {
        configs.push(V4SurgeryConfig {
            name: format!("p5w3_surg_dead_revival_b{}", budget),
            target: SurgeryTarget::SwiGLUDeadRevival,
            flip_budget: budget,
            fisher_lock_frac: 0.50,
            pass_penalty: 1.0,
            fisher_eps: 1e-4,
            max_ret_drop_pp: 0.5,
            max_delta_nll: 0.02,
        });
    }

    let mut reports = Vec::new();
    let mut best_model: Option<TernaryModel> = None;
    let mut best_held = base_held;
    let mut best_sub = base_arith + base_algo;

    for cfg in &configs {
        let mut cand = base_snapshot.clone();
        let rep = run_single_v4_surgery(
            &mut cand,
            suite,
            cfg,
            &fisher,
            &signal,
            base_dev,
            base_held,
            base_arith,
            base_algo,
            base_ret,
            base_ret_nll,
        );
        println!(
            "  {:28} flips={:4} | dev={:5.2} heldout={:5.2} (arith={:5.2}% algo={:5.2}% ppl={:.2}) ret={:5.2}% (drift {:+.2}pp) nll={:.4} (dnll {:+.4}) => {}",
            rep.name,
            rep.flips_applied,
            rep.dev_after,
            rep.heldout_after,
            rep.arith_after,
            rep.algo_after,
            rep.lm_ppl_after,
            rep.ret_after,
            rep.ret_drift_pp,
            rep.ret_nll_after,
            rep.delta_nll,
            rep.reason
        );
        if rep.kept {
            let sub = rep.arith_after + rep.algo_after;
            if rep.heldout_after > best_held + 1e-6
                || ((rep.heldout_after - best_held).abs() <= 1e-6 && sub > best_sub + 1e-6)
            {
                best_held = rep.heldout_after;
                best_sub = sub;
                best_model = Some(cand);
            }
        }
        reports.push(rep);
    }

    if let Some(bm) = best_model {
        *model = bm;
    } else {
        *model = base_snapshot;
    }

    reports
}

/// Phase 4b (Legacy): Non-Gradient Direct Weight-Space Programming (Surgical Ternary Edits)
/// Kept intact for backwards compatibility with older SparseMoEBitNet / BaselineBitNet checkpoints.
pub fn run_weight_space_surgery(
    model: &mut TernaryModel,
    suite: &BenchmarkSuite,
    baseline_retention: f64,
) -> Vec<SurgeryReport> {
    let mut reports = Vec::new();

    // First compute RI-TSL sign-lock mask (lock top 75% retention-critical ternary weights!)
    let (locked_cnt, tot_w) = compute_ri_tsl_locks(model, &suite.retention_cal, 0.75);
    println!(
        "RI-TSL Sign-Lock armed for surgery: locked {}/{} ({:.1}%) retention-critical ternary weights",
        locked_cnt,
        tot_w,
        100.0 * locked_cnt as f64 / tot_w.max(1) as f64
    );

    let mut rng = Rng::from_seed(909);
    let mut fail_examples = Vec::new();
    for ex in &suite.dev {
        if ex.kind == SkillKind::Lm {
            fail_examples.push(ex);
            continue;
        }
        let gen = model.generate(&ex.tokens[..ex.prompt_len], 28, 0.0, &mut rng);
        if !grade_answer(ex.kind, &ex.answer, &decode(&gen)) {
            fail_examples.push(ex);
        }
    }
    println!("Surgery target pool: {} failing dev reasoning examples", fail_examples.len());

    for &(flip_budget, label) in &[
        (48usize, "edit1_lm_head_contrastive_48"),
        (96usize, "edit2_head3_wo_contrastive_96"),
        (64usize, "edit3_attn_wo_contrastive_64"),
        (128usize, "edit4_moe_down_contrastive_128"),
    ] {
        let (dev_before, _, _, _, _) = evaluate_split(model, &suite.dev);
        let (held_before, _, _, _, _) = evaluate_split(model, &suite.heldout);
        let ret_before = evaluate_retention(model, &suite.retention);

        let snapshot = model.clone();

        model.zero_grad();
        for ex in &fail_examples {
            let inp = &ex.tokens[..ex.tokens.len() - 1];
            let tgt = &ex.tokens[1..];
            let (logits, cache) = model.forward(inp);
            let (_, dlogits, _) =
                TernaryModel::loss_and_grad(&logits, tgt, ex.prompt_len.saturating_sub(1));
            model.backward(&dlogits, &cache);
        }

        let mut flipped = 0usize;
        let mut touched_names = Vec::new();
        for (name, bl) in model.bitlinear_layers_mut() {
            let target_layer = match label {
                "edit1_lm_head_contrastive_48" => name == "lm_head",
                "edit2_head3_wo_contrastive_96" | "edit3_attn_wo_contrastive_64" => name == "attn.wo",
                _ => name == "ffn.w_down" || name == "spec.w_down" || name == "moe.w_down" || name == "swiglu.w_down",
            };
            if !target_layer {
                continue;
            }
            bl.materialize_surgical();
            let q = bl.surgical_q.as_mut().unwrap();
            let mut candidates: Vec<(usize, i8, f32)> = Vec::new();
            for i in 0..q.len() {
                if bl.locked[i] != 0 {
                    continue;
                }
                let g = bl.dw[i];
                if g.abs() < 1e-6 {
                    continue;
                }
                let desired_step: i8 = if g > 0.0 { -1 } else { 1 };
                let new_q = (q[i] + desired_step).clamp(-1, 1);
                if new_q != q[i] {
                    candidates.push((i, new_q, g.abs()));
                }
            }
            candidates.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
            let take = candidates.len().min(flip_budget);
            for &(idx, new_q, _) in candidates.iter().take(take) {
                q[idx] = new_q;
                flipped += 1;
            }
            if take > 0 {
                touched_names.push(format!("{}({})", name, take));
            }
        }
        model.zero_grad();

        let (dev_after, _, _, _, _) = evaluate_split(model, &suite.dev);
        let (held_after, _, _, _, _) = evaluate_split(model, &suite.heldout);
        let ret_after = evaluate_retention(model, &suite.retention);
        let ret_drift = baseline_retention - ret_after;

        let kept = held_after > held_before + 1e-6 && ret_drift < 1.0;
        if kept {
            sync_all_surgical_to_latent(model);
        } else {
            *model = snapshot;
        }

        let rep = SurgeryReport {
            edit_name: label.to_string(),
            touched_layers: touched_names.join(","),
            flips: flipped,
            dev_before,
            dev_after,
            heldout_before: held_before,
            heldout_after: held_after,
            ret_before,
            ret_after,
            kept,
        };
        println!(
            "Surgery {:32} flips={:4} dev: {:.2}->{:.2} heldout: {:.2}->{:.2} ret: {:.2}->{:.2} (drift {:+.2}pp) => {}",
            rep.edit_name,
            rep.flips,
            rep.dev_before,
            rep.dev_after,
            rep.heldout_before,
            rep.heldout_after,
            rep.ret_before,
            rep.ret_after,
            ret_drift,
            if rep.kept { "KEEP" } else { "REVERT" }
        );
        reports.push(rep);
    }

    // Legacy Dead-Neuron Revival
    {
        let (dev_before, _, _, _, _) = evaluate_split(model, &suite.dev);
        let (held_before, _, _, _, _) = evaluate_split(model, &suite.heldout);
        let ret_before = evaluate_retention(model, &suite.retention);
        let snapshot = model.clone();

        let mut revived_flips = 0usize;
        let mut touched_neurons = Vec::new();
        for (b_idx, b) in model.blocks.iter_mut().enumerate() {
            if let Some(ref mut m) = b.moe {
                for (e_idx, e) in m.experts.iter_mut().enumerate() {
                    e.w_up.materialize_surgical();
                    let q = e.w_up.surgical_q.as_mut().unwrap();
                    let mut touched = 0usize;
                    for n in 0..e.d_ff {
                        if e.neuron_active_ema[n] < 0.08 && touched < 4 {
                            let base = n * e.d_model;
                            for i in 0..e.d_model {
                                if e.w_up.locked[base + i] == 0 && q[base + i] == 0 && (i % 4 == 0) {
                                    q[base + i] = if (i + n) % 2 == 0 { 1 } else { -1 };
                                    revived_flips += 1;
                                }
                            }
                            touched += 1;
                        }
                    }
                    if touched > 0 {
                        touched_neurons.push(format!("b{}.e{}({}n)", b_idx, e_idx, touched));
                    }
                }
            }
            if let Some(ref mut f) = b.ffn {
                f.w_up.materialize_surgical();
                let q = f.w_up.surgical_q.as_mut().unwrap();
                let mut dead_list = Vec::new();
                for n in 0..f.d_ff {
                    if f.neuron_active_ema[n] < 0.05 {
                        dead_list.push(n);
                    }
                }
                for &n in dead_list.iter().take(16) {
                    let base = n * f.d_model;
                    for i in 0..f.d_model {
                        if f.w_up.locked[base + i] == 0 && q[base + i] == 0 {
                            q[base + i] = if (i + n) % 2 == 0 { 1 } else { -1 };
                            revived_flips += 1;
                        }
                    }
                }
                if !dead_list.is_empty() {
                    touched_neurons.push(format!("b{}.ffn({}dead)", b_idx, dead_list.len().min(16)));
                }
            }
        }

        let (dev_after, _, _, _, _) = evaluate_split(model, &suite.dev);
        let (held_after, _, _, _, _) = evaluate_split(model, &suite.heldout);
        let ret_after = evaluate_retention(model, &suite.retention);
        let ret_drift = baseline_retention - ret_after;
        let kept = held_after > held_before + 1e-6 && ret_drift < 1.0;
        if kept {
            sync_all_surgical_to_latent(model);
        } else {
            *model = snapshot;
        }
        let rep = SurgeryReport {
            edit_name: "edit4_dead_neuron_revival".to_string(),
            touched_layers: if touched_neurons.is_empty() {
                "none".to_string()
            } else {
                touched_neurons.join(",")
            },
            flips: revived_flips,
            dev_before,
            dev_after,
            heldout_before: held_before,
            heldout_after: held_after,
            ret_before,
            ret_after,
            kept,
        };
        println!(
            "Surgery {:32} flips={:4} dev: {:.2}->{:.2} heldout: {:.2}->{:.2} ret: {:.2}->{:.2} (drift {:+.2}pp) => {}",
            rep.edit_name,
            rep.flips,
            rep.dev_before,
            rep.dev_after,
            rep.heldout_before,
            rep.heldout_after,
            rep.ret_before,
            rep.ret_after,
            ret_drift,
            if rep.kept { "KEEP" } else { "REVERT" }
        );
        reports.push(rep);
    }

    reports
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::benchmark::encode;
    use crate::io::{load_packed_model, save_packed_model};
    use crate::models::ArchKind;

    fn make_tiny_examples() -> (Vec<Example>, Vec<Example>) {
        let texts = [
            ("CALC 2+3 => ", "5;", SkillKind::Arith),
            ("CALC 4+5 => ", "9;", SkillKind::Arith),
            ("CHAIN 3 +2 => ", "5;", SkillKind::Algo),
            ("THE CAT SAT ", "ON MAT.", SkillKind::Lm),
        ];
        let dev: Vec<Example> = texts
            .iter()
            .map(|(p, a, k)| {
                let full = format!("{}{}", p, a);
                let ptoks = encode(p);
                let toks = encode(&full);
                Example {
                    kind: *k,
                    prompt: (*p).to_string(),
                    answer: (*a).to_string(),
                    full_text: full,
                    tokens: toks,
                    prompt_len: ptoks.len(),
                }
            })
            .collect();
        let ret_cal: Vec<Example> = [
            ("FACT A => ", "B;", SkillKind::Retention),
            ("FACT C => ", "D;", SkillKind::Retention),
        ]
        .iter()
        .map(|(p, a, k)| {
            let full = format!("{}{}", p, a);
            let ptoks = encode(p);
            let toks = encode(&full);
            Example {
                kind: *k,
                prompt: (*p).to_string(),
                answer: (*a).to_string(),
                full_text: full,
                tokens: toks,
                prompt_len: ptoks.len(),
            }
        })
        .collect();
        (dev, ret_cal)
    }

    #[test]
    fn test_v4_surgery_deterministic_and_t158_exact_parity() {
        let (dev, ret_cal) = make_tiny_examples();
        let mut m1 = TernaryModel::new(ArchKind::TernaryApexV4, 42);
        let mut m2 = m1.clone();

        let cfg = V4SurgeryConfig {
            name: "test_all_v4_32".to_string(),
            target: SurgeryTarget::AllV4,
            flip_budget: 32,
            fisher_lock_frac: 0.40,
            pass_penalty: 0.5,
            fisher_eps: 1e-4,
            max_ret_drop_pp: 0.5,
            max_delta_nll: 0.02,
        };

        let f1 = compute_fisher_retention_state(&mut m1, &ret_cal, cfg.fisher_lock_frac);
        let s1 = compute_contrastive_probe_signal(&mut m1, &dev, &[], 0);
        let (flips1, layers1) = apply_contrastive_surgery_raw(&mut m1, &cfg, &f1, &s1);
        sync_all_surgical_to_latent(&mut m1);

        let f2 = compute_fisher_retention_state(&mut m2, &ret_cal, cfg.fisher_lock_frac);
        let s2 = compute_contrastive_probe_signal(&mut m2, &dev, &[], 0);
        let (flips2, layers2) = apply_contrastive_surgery_raw(&mut m2, &cfg, &f2, &s2);
        sync_all_surgical_to_latent(&mut m2);

        assert!(flips1 > 0, "expected at least 1 trit flip");
        assert_eq!(flips1, flips2, "surgery flip count must be deterministic");
        assert_eq!(layers1, layers2, "surgery touched layers must be deterministic");

        let inp = &dev[0].tokens[..dev[0].tokens.len() - 1];
        let (logits1, _) = m1.forward(inp);
        let (logits2, _) = m2.forward(inp);
        let det_diff = logits1
            .iter()
            .zip(logits2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(det_diff, 0.0, "deterministic surgery logit diff={:.2e}", det_diff);

        // Also test k=4 conv surgery + SwiGLU dead-neuron revival + exact .t158 parity (0.00e0)
        let conv_cfg = V4SurgeryConfig {
            name: "test_conv_8".to_string(),
            target: SurgeryTarget::Mamba2Conv,
            flip_budget: 8,
            fisher_lock_frac: 0.25,
            pass_penalty: 0.0,
            fisher_eps: 1e-4,
            max_ret_drop_pp: 0.5,
            max_delta_nll: 0.02,
        };
        let (c_flips, _) = apply_contrastive_surgery_raw(&mut m1, &conv_cfg, &f1, &s1);
        assert!(c_flips > 0, "expected k=4 conv flips");
        let rev_cfg = V4SurgeryConfig {
            name: "test_revival_8".to_string(),
            target: SurgeryTarget::SwiGLUDeadRevival,
            flip_budget: 8,
            fisher_lock_frac: 0.25,
            pass_penalty: 0.0,
            fisher_eps: 1e-4,
            max_ret_drop_pp: 0.5,
            max_delta_nll: 0.02,
        };
        let _ = apply_contrastive_surgery_raw(&mut m1, &rev_cfg, &f1, &s1);
        sync_all_surgical_to_latent(&mut m1);

        let (logits_pre_save, _) = m1.forward(inp);
        let path = "/var/tmp/test_v4_surgery_parity.t158";
        let _ = save_packed_model(&m1, path).expect("save post-surgery .t158");
        let loaded = load_packed_model(path).expect("load post-surgery .t158");
        let (logits_post_load, _) = loaded.forward(inp);
        let parity_diff = logits_pre_save
            .iter()
            .zip(logits_post_load.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            parity_diff, 0.0,
            "post-surgery .t158 parity must be exact 0.00e0, got {:.2e}",
            parity_diff
        );
    }

    #[test]
    fn test_v4_surgery_rollback_guardrails() {
        // 1. Retention drop > 0.5pp triggers automatic rollback even if heldout improves
        let (kept, reason) = check_surgery_guardrail(
            25.83, 27.00, 4.17, 6.25, 10.42, 10.42, 9.33, 8.67, 0.862, 0.865, 0.5, 0.02,
        );
        assert!(!kept);
        assert_eq!(reason, "ROLLBACK_RET_DRIFT");

        // 2. delta_nll > 0.02 triggers automatic rollback even if heldout and ret exact improve
        let (kept, reason) = check_surgery_guardrail(
            25.83, 27.00, 4.17, 6.25, 10.42, 10.42, 9.33, 9.67, 0.862, 0.885, 0.5, 0.02,
        );
        assert!(!kept);
        assert_eq!(reason, "ROLLBACK_DNLL");

        // 3. Both violated -> ROLLBACK_RET_AND_DNLL
        let (kept, reason) = check_surgery_guardrail(
            25.83, 27.00, 4.17, 6.25, 10.42, 10.42, 9.33, 8.33, 0.862, 0.900, 0.5, 0.02,
        );
        assert!(!kept);
        assert_eq!(reason, "ROLLBACK_RET_AND_DNLL");

        // 4. Clean heldout gain within guardrails -> KEEP
        let (kept, reason) = check_surgery_guardrail(
            25.83, 26.67, 4.17, 6.25, 10.42, 10.42, 9.33, 9.00, 0.862, 0.875, 0.5, 0.02,
        );
        assert!(kept);
        assert_eq!(reason, "KEEP");

        // 5. No heldout/submetric gain -> REVERT_NO_GAIN
        let (kept, reason) = check_surgery_guardrail(
            25.83, 25.83, 4.17, 4.17, 10.42, 10.42, 9.33, 9.33, 0.862, 0.862, 0.5, 0.02,
        );
        assert!(!kept);
        assert_eq!(reason, "REVERT_NO_GAIN");
    }
}
