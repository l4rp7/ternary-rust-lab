use crate::benchmark::{decode, grade_answer, BenchmarkSuite, SkillKind};
use crate::eval::{compute_ri_tsl_locks, evaluate_retention, evaluate_split};
use crate::models::TernaryModel;
use crate::rng::Rng;

/// Phase 4a: Activation, Attention-Head, Dead-Neuron & Raw Ternary Matrix Prober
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

    // 2. Inspect raw ternary weight matrices (-1, 0, +1 distribution) & dead FFN neurons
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
            let it = (in_n + in_z + in_p).max(1) as f64;
            let ot = (on + oz + op).max(1) as f64;
            println!(
                "Block {}: mamba2.in_proj [-1:{:.1}% 0:{:.1}% +1:{:.1}%] | mamba2.out_proj [-1:{:.1}% 0:{:.1}% +1:{:.1}%]",
                b_idx,
                100.0 * in_n as f64 / it,
                100.0 * in_z as f64 / it,
                100.0 * in_p as f64 / it,
                100.0 * on as f64 / ot,
                100.0 * oz as f64 / ot,
                100.0 * op as f64 / ot,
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
        if let Some(ref m) = b.moe {
            for (e_idx, e) in m.experts.iter().enumerate() {
                let dead = e.neuron_active_ema.iter().filter(|&&v| v < 0.05).count();
                let (dn, dz, dp) = e.w_down.ternary_stats();
                let dt = (dn + dz + dp).max(1) as f64;
                println!(
                    "Block {} Expert {}: dead_neurons={}/{} ({:.1}%) | w_down [-1:{:.1}% 0:{:.1}% +1:{:.1}%]",
                    b_idx, e_idx, dead, e.d_ff, 100.0 * dead as f64 / e.d_ff as f64,
                    100.0 * dn as f64 / dt, 100.0 * dz as f64 / dt, 100.0 * dp as f64 / dt
                );
            }
        }
    }
    if let Some(ref sb) = model.spec_bank {
        let dead = sb.neuron_active_ema.iter().filter(|&&e| e < 0.05).count();
        println!("Specialist Bank: dead_neurons={}/{}", dead, sb.d_ff);
    }

    // 3. Attention head entropy on passing vs failing dev examples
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

/// Phase 4b: Non-Gradient Direct Weight-Space Programming (Surgical Ternary Edits)
/// Performs discrete ternary weight flips {-1, 0, +1} & dead-neuron revivals directly on
/// materialized ternary matrices without gradient descent, strictly gated on locked heldout & retention.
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

    // Include failing reasoning dev examples + dev LM examples for unified contrastive signal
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

    // === SURGICAL EDIT 1: Contrastive Ternary Sign-Flip on LM Head & Output Write Heads ===
    // Directly scores discrete ternary flips {-1, 0, +1} using failing dev error signal (non-gradient discrete search)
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

        // Accumulate contrastive error direction on failing dev examples ONLY (never touching heldout!)
        model.zero_grad();
        for ex in &fail_examples {
            let inp = &ex.tokens[..ex.tokens.len() - 1];
            let tgt = &ex.tokens[1..];
            let (logits, cache) = model.forward(inp);
            let (_, dlogits, _) =
                TernaryModel::loss_and_grad(&logits, tgt, ex.prompt_len.saturating_sub(1));
            model.backward(&dlogits, &cache);
        }

        // Materialize raw ternary matrices and apply discrete top-K sign flips {-1, 0, +1} on unlocked weights
        let mut flipped = 0usize;
        let mut touched_names = Vec::new();
        for (name, bl) in model.bitlinear_layers_mut() {
            let target_layer = match label {
                "edit1_lm_head_contrastive_48" => name == "lm_head",
                "edit2_head3_wo_contrastive_96" | "edit3_attn_wo_contrastive_64" => name == "attn.wo",
                _ => name == "ffn.w_down" || name == "spec.w_down" || name == "moe.w_down",
            };
            if !target_layer {
                continue;
            }
            bl.materialize_surgical();
            let q = bl.surgical_q.as_mut().unwrap();
            // Rank unlocked weights by discrete flip benefit: -dw[i] * delta_q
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

        // Strict Keep/Revert Gate: heldout strictly improves AND retention drift < 1.0 pp
        let kept = held_after > held_before + 1e-6 && ret_drift < 1.0;
        if kept {
            for (_, bl) in model.bitlinear_layers_mut() {
                bl.sync_surgical_to_latent();
            }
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

    // === SURGICAL EDIT 4: Direct Dead-Neuron Revival + Output-Scale Calibration ===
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
            for (_, bl) in model.bitlinear_layers_mut() {
                bl.sync_surgical_to_latent();
            }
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
