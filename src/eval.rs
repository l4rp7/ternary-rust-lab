use crate::benchmark::{decode, extract_final_answer, grade_answer, BenchmarkSuite, Example, SkillKind};
use crate::kernels::{packed5_matvec_into, packed_ternary_matvec_into};
use std::collections::BTreeMap;
use crate::models::TernaryModel;
use crate::rng::Rng;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct EvalMetrics {
    pub composite: f64,
    pub arith_exact: f64,
    pub algo_exact: f64,
    pub lm_ppl: f64,
    pub lm_score: f64,
    pub retention_exact: f64,
    pub retention_nll: f64,
    pub cpu_tok_per_sec: f64,
}

/// Evaluate a model on a split (dev or heldout) using greedy decoding for Arith/Algo and exact CE/PPL for LM.
pub fn evaluate_split(model: &TernaryModel, examples: &[Example]) -> (f64, f64, f64, f64, f64) {
    let mut arith_ok = 0usize;
    let mut arith_tot = 0usize;
    let mut algo_ok = 0usize;
    let mut algo_tot = 0usize;
    let mut lm_loss_sum = 0.0f64;
    let mut lm_tok_cnt = 0usize;
    let mut rng = Rng::from_seed(12345);

    for ex in examples {
        match ex.kind {
            SkillKind::Arith | SkillKind::Algo => {
                let prompt_toks = &ex.tokens[..ex.prompt_len];
                let gen_toks = model.generate(prompt_toks, 28, 0.0, &mut rng);
                let gen_str = decode(&gen_toks);
                let ok = grade_answer(ex.kind, &ex.answer, &gen_str);
                if ex.kind == SkillKind::Arith {
                    arith_tot += 1;
                    if ok {
                        arith_ok += 1;
                    }
                } else {
                    algo_tot += 1;
                    if ok {
                        algo_ok += 1;
                    }
                }
            }
            SkillKind::Lm => {
                if ex.tokens.len() > 2 {
                    let inp = &ex.tokens[..ex.tokens.len() - 1];
                    let tgt = &ex.tokens[1..];
                    let (logits, _) = model.forward(inp);
                    let start = ex.prompt_len.saturating_sub(1);
                    let (loss, _, cnt) = TernaryModel::loss_and_grad(&logits, tgt, start);
                    lm_loss_sum += (loss as f64) * (cnt as f64);
                    lm_tok_cnt += cnt;
                }
            }
            SkillKind::Retention => {}
        }
    }

    let arith_pct = if arith_tot > 0 {
        100.0 * (arith_ok as f64) / (arith_tot as f64)
    } else {
        0.0
    };
    let algo_pct = if algo_tot > 0 {
        100.0 * (algo_ok as f64) / (algo_tot as f64)
    } else {
        0.0
    };
    let avg_lm_loss = if lm_tok_cnt > 0 {
        lm_loss_sum / (lm_tok_cnt as f64)
    } else {
        5.0
    };
    let lm_ppl = avg_lm_loss.min(20.0).exp();
    // Smooth normalized LM score in [0, 100]: 100 at loss <= 0.25, decays cleanly with excess NLL
    let lm_score = 100.0 * (-((avg_lm_loss - 0.25).max(0.0))).exp();
    let composite = 0.40 * arith_pct + 0.40 * algo_pct + 0.20 * lm_score;
    (composite, arith_pct, algo_pct, lm_ppl, lm_score)
}

pub fn evaluate_retention_full(model: &TernaryModel, retention: &[Example]) -> (f64, f64) {
    let mut ok = 0usize;
    let mut nll_sum = 0.0f64;
    let mut tok_cnt = 0usize;
    let mut rng = Rng::from_seed(54321);
    for ex in retention {
        let prompt_toks = &ex.tokens[..ex.prompt_len];
        let gen_toks = model.generate(prompt_toks, 10, 0.0, &mut rng);
        let gen_str = decode(&gen_toks);
        if grade_answer(SkillKind::Retention, &ex.answer, &gen_str) {
            ok += 1;
        }
        if ex.tokens.len() > 2 {
            let inp = &ex.tokens[..ex.tokens.len() - 1];
            let tgt = &ex.tokens[1..];
            let (logits, _) = model.forward(inp);
            let (loss, _, cnt) = TernaryModel::loss_and_grad(&logits, tgt, ex.prompt_len.saturating_sub(1));
            nll_sum += (loss as f64) * (cnt as f64);
            tok_cnt += cnt;
        }
    }
    let exact = 100.0 * (ok as f64) / (retention.len().max(1) as f64);
    let avg_nll = if tok_cnt > 0 { nll_sum / (tok_cnt as f64) } else { 5.0 };
    (exact, avg_nll)
}

pub fn evaluate_retention(model: &TernaryModel, retention: &[Example]) -> f64 {
    evaluate_retention_full(model, retention).0
}

/// Measure real CPU inference tokens/sec using packed 1.58-bit ternary matvecs (zero float multiplies)
/// with a zero-allocation scratchpad arena inside the inner token decode loop (Track #40).
pub fn benchmark_cpu_throughput(model: &TernaryModel) -> f64 {
    let packed_layers = model.pack_all_ternary();
    let n_tokens = 200usize;
    let max_rows = packed_layers
        .iter()
        .map(|pl| pl.rows)
        .max()
        .unwrap_or(model.d_model)
        .max(model.d_model);
    let max_cols = packed_layers
        .iter()
        .map(|pl| pl.cols)
        .max()
        .unwrap_or(model.d_model)
        .max(model.d_model);
    let mut x = vec![0.25f32; model.d_model];
    let alt_in = vec![0.1f32; max_cols];
    let mut out_arena = vec![0.0f32; max_rows];
    let loops = model.n_loops.max(1);
    let t0 = Instant::now();
    for step in 0..n_tokens {
        // Simulate single-token decode across all packed ternary projections (with n_loops factor)
        for _ in 0..loops {
            for pl in &packed_layers {
                let out_slice = &mut out_arena[..pl.rows];
                if pl.cols == x.len() {
                    packed_ternary_matvec_into(&x, pl, out_slice);
                    if pl.rows == x.len() {
                        x[0] = (out_slice[0] + (step as f32) * 1e-4).tanh();
                    }
                } else {
                    packed_ternary_matvec_into(&alt_in[..pl.cols], pl, out_slice);
                }
            }
        }
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    (n_tokens as f64) / dt
}

/// Measure real CPU inference tokens/sec using 5-trit packed (.t158v2, 1.60 bits/weight)
/// AVX2/FMA L1-resident LUT matvecs with a zero-allocation scratchpad arena.
pub fn benchmark_cpu_throughput_v2(model: &TernaryModel) -> f64 {
    let packed_layers = model.pack_all_ternary5();
    let n_tokens = 200usize;
    let max_rows = packed_layers
        .iter()
        .map(|pl| pl.rows)
        .max()
        .unwrap_or(model.d_model)
        .max(model.d_model);
    let max_cols = packed_layers
        .iter()
        .map(|pl| pl.cols)
        .max()
        .unwrap_or(model.d_model)
        .max(model.d_model);
    let mut x = vec![0.25f32; model.d_model];
    let alt_in = vec![0.1f32; max_cols];
    let mut out_arena = vec![0.0f32; max_rows];
    let loops = model.n_loops.max(1);
    let t0 = Instant::now();
    for step in 0..n_tokens {
        for _ in 0..loops {
            for pl in &packed_layers {
                let out_slice = &mut out_arena[..pl.rows];
                if pl.cols == x.len() {
                    packed5_matvec_into(&x, pl, out_slice);
                    if pl.rows == x.len() {
                        x[0] = (out_slice[0] + (step as f32) * 1e-4).tanh();
                    }
                } else {
                    packed5_matvec_into(&alt_in[..pl.cols], pl, out_slice);
                }
            }
        }
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    (n_tokens as f64) / dt
}

pub fn full_eval(model: &TernaryModel, suite: &BenchmarkSuite) -> (EvalMetrics, f64) {
    let (dev_comp, _, _, _, _) = evaluate_split(model, &suite.dev);
    let (held_comp, arith, algo, ppl, lm_sc) = evaluate_split(model, &suite.heldout);
    let (ret, ret_nll) = evaluate_retention_full(model, &suite.retention);
    let tps = benchmark_cpu_throughput(model);
    (
        EvalMetrics {
            composite: held_comp,
            arith_exact: arith,
            algo_exact: algo,
            lm_ppl: ppl,
            lm_score: lm_sc,
            retention_exact: ret,
            retention_nll: ret_nll,
            cpu_tok_per_sec: tps,
        },
        dev_comp,
    )
}

/// ORIGINAL INNOVATION #3: Retention-Importance Ternary Sign-Lock (RI-TSL).
/// Computes per-weight gradient magnitude sensitivity on `suite.retention_cal` (disjoint from locked retention!)
/// and hard-locks the top `lock_frac` most critical ternary signs so surgery & RSI cannot cause forgetting.
pub fn compute_ri_tsl_locks(model: &mut TernaryModel, retention_cal: &[Example], lock_frac: f32) -> (usize, usize) {
    model.zero_grad();
    for ex in retention_cal {
        if ex.tokens.len() < 3 {
            continue;
        }
        let inp = &ex.tokens[..ex.tokens.len() - 1];
        let tgt = &ex.tokens[1..];
        let (logits, cache) = model.forward(inp);
        let (_, dlogits, _) = TernaryModel::loss_and_grad(&logits, tgt, ex.prompt_len.saturating_sub(1));
        model.backward(&dlogits, &cache);
    }

    let mut total_locked = 0usize;
    let mut total_weights = 0usize;
    for (_, bl) in model.bitlinear_layers_mut() {
        let mut mags: Vec<f32> = bl.dw.iter().map(|v| v.abs()).collect();
        mags.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let thresh_idx = (((1.0 - lock_frac).clamp(0.0, 1.0)) * (mags.len().saturating_sub(1) as f32)) as usize;
        let thresh = mags[thresh_idx];
        for (mask, &g) in bl.locked.iter_mut().zip(bl.dw.iter()) {
            total_weights += 1;
            if g.abs() >= thresh && thresh > 0.0 {
                *mask = 1;
                total_locked += 1;
            } else {
                *mask = 0;
            }
        }
    }
    model.zero_grad();
    (total_locked, total_weights)
}

pub fn clear_ri_tsl_locks(model: &mut TernaryModel) {
    for (_, bl) in model.bitlinear_layers_mut() {
        bl.locked.fill(0);
    }
}

/// RI-TSL v2: Empirical Fisher diagonal (dw^2) top-`lock_frac` ternary sign-lock
/// + averaged retention calibration gradient vector `g_ref` for A-GEM null-space projection.
/// Strictly computed on `retention_cal` (disjoint from locked `retention` n=300).
pub fn compute_ri_tsl_v2_fisher_and_ref_grad(
    model: &mut TernaryModel,
    retention_cal: &[Example],
    lock_frac: f32,
    softcap: f32,
) -> (usize, usize, Vec<f32>) {
    let n_layers = model.bitlinear_layers_mut().len();
    let mut fisher: Vec<Vec<f32>> = model
        .bitlinear_layers_mut()
        .iter()
        .map(|(_, bl)| vec![0.0f32; bl.w.len()])
        .collect();
    let mut ref_grad = vec![0.0f32; model.param_count()];
    let mut valid_n = 0usize;

    for ex in retention_cal {
        if ex.tokens.len() < 3 {
            continue;
        }
        model.zero_grad();
        let inp = &ex.tokens[..ex.tokens.len() - 1];
        let tgt = &ex.tokens[1..];
        let (logits, cache) = model.forward(inp);
        let (_, dlogits, _) =
            TernaryModel::loss_and_grad_softcap(&logits, tgt, ex.prompt_len.saturating_sub(1), softcap);
        model.backward(&dlogits, &cache);

        let g_ex = model.collect_grad_vec();
        for (dst, &gv) in ref_grad.iter_mut().zip(g_ex.iter()) {
            *dst += gv;
        }
        for (li, (_, bl)) in model.bitlinear_layers_mut().into_iter().enumerate() {
            debug_assert!(li < n_layers);
            for (fi, &dw) in fisher[li].iter_mut().zip(bl.dw.iter()) {
                *fi += dw * dw;
            }
        }
        valid_n += 1;
    }

    let inv_n = 1.0 / (valid_n.max(1) as f32);
    for v in &mut ref_grad {
        *v *= inv_n;
    }

    let mut total_locked = 0usize;
    let mut total_weights = 0usize;
    for (li, (_, bl)) in model.bitlinear_layers_mut().into_iter().enumerate() {
        let mut scores = fisher[li].clone();
        scores.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let thresh_idx = (((1.0 - lock_frac).clamp(0.0, 1.0))
            * (scores.len().saturating_sub(1) as f32)) as usize;
        let thresh = scores[thresh_idx];
        for (mask, &f_val) in bl.locked.iter_mut().zip(fisher[li].iter()) {
            total_weights += 1;
            if f_val >= thresh && thresh > 0.0 {
                *mask = 1;
                total_locked += 1;
            } else {
                *mask = 0;
            }
        }
    }
    model.zero_grad();
    (total_locked, total_weights, ref_grad)
}

/// Helper: single supervised batch step over a slice of examples
pub fn train_batch_step(
    model: &mut TernaryModel,
    opt: &mut crate::models::ModelOptimizer,
    batch: &[&Example],
    lr: f32,
    wd: f32,
) -> (f32, usize) {
    train_batch_step_with_softcap(model, opt, batch, lr, wd, 0.0)
}

/// Supervised batch step with optional Gemma-2 logit soft-capping
pub fn train_batch_step_with_softcap(
    model: &mut TernaryModel,
    opt: &mut crate::models::ModelOptimizer,
    batch: &[&Example],
    lr: f32,
    wd: f32,
    softcap: f32,
) -> (f32, usize) {
    model.zero_grad();
    // Cache ternary quantization ONCE for the whole batch (eliminates redundant absmean passes)
    for (_, bl) in model.bitlinear_layers_mut() {
        bl.materialize_surgical();
    }
    let mut loss_sum = 0.0f32;
    let inv_b = 1.0 / (batch.len().max(1) as f32);
    for ex in batch {
        if ex.tokens.len() < 3 {
            continue;
        }
        let inp = &ex.tokens[..ex.tokens.len() - 1];
        let tgt = &ex.tokens[1..];
        let (logits, cache) = model.forward(inp);
        // Train primarily on answer tokens + slight prompt grounding
        let start = ex.prompt_len.saturating_sub(2);
        let (loss, mut dlogits, _) =
            TernaryModel::loss_and_grad_softcap(&logits, tgt, start, softcap);
        for v in &mut dlogits {
            *v *= inv_b;
        }
        model.backward(&dlogits, &cache);
        loss_sum += loss * inv_b;
    }
    // Clear cached surgical_q so updated latent master weights re-quantize on next step
    for (_, bl) in model.bitlinear_layers_mut() {
        bl.surgical_q = None;
        bl.surgical_scale = None;
    }
    let revived = opt.update(model, lr, wd, 1.0);
    (loss_sum, revived)
}

/// RI-TSL v2 batch step with A-GEM orthogonal gradient projection onto the retention null-space
pub fn train_batch_step_agem(
    model: &mut TernaryModel,
    opt: &mut crate::models::ModelOptimizer,
    batch: &[&Example],
    lr: f32,
    wd: f32,
    softcap: f32,
    g_ref: &[f32],
) -> (f32, usize, bool) {
    model.zero_grad();
    for (_, bl) in model.bitlinear_layers_mut() {
        bl.materialize_surgical();
    }
    let mut loss_sum = 0.0f32;
    let inv_b = 1.0 / (batch.len().max(1) as f32);
    for ex in batch {
        if ex.tokens.len() < 3 {
            continue;
        }
        let inp = &ex.tokens[..ex.tokens.len() - 1];
        let tgt = &ex.tokens[1..];
        let (logits, cache) = model.forward(inp);
        let start = ex.prompt_len.saturating_sub(2);
        let (loss, mut dlogits, _) =
            TernaryModel::loss_and_grad_softcap(&logits, tgt, start, softcap);
        for v in &mut dlogits {
            *v *= inv_b;
        }
        model.backward(&dlogits, &cache);
        loss_sum += loss * inv_b;
    }
    let projected = model.project_grad_agem(g_ref);
    for (_, bl) in model.bitlinear_layers_mut() {
        bl.surgical_q = None;
        bl.surgical_scale = None;
    }
    let revived = opt.update(model, lr, wd, 1.0);
    (loss_sum, revived, projected)
}


// ============================================================================
// Division 2 Track #14: Test-Time Compute Scaling (Best-of-N Self-Consistency
// & Zero-Leakage Syntactic/Format-Verifier Decoding)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoteMode {
    Majority,
    LogProbWeighted,
}

#[derive(Clone, Debug)]
pub struct TtcConfig {
    pub best_of_n: usize,
    pub temp: f32,
    pub top_p: f32,
    pub seed: u64,
    pub use_format_filter: bool,
}

impl Default for TtcConfig {
    fn default() -> Self {
        Self {
            best_of_n: 1,
            temp: 0.0,
            top_p: 0.90,
            seed: 12345,
            use_format_filter: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TtcCandidate {
    pub text: String,
    pub extracted: String,
    pub token_count: usize,
    pub sum_logprob: f64,
    pub mean_logprob: f64,
    pub format_valid: bool,
    pub numeric_valid: bool,
}

#[derive(Clone, Debug)]
pub struct TtcSplitReport {
    pub maj_composite: f64,
    pub maj_arith_exact: f64,
    pub maj_algo_exact: f64,
    pub lp_composite: f64,
    pub lp_arith_exact: f64,
    pub lp_algo_exact: f64,
    pub lm_ppl: f64,
    pub lm_score: f64,
    pub format_valid_rate: f64,
    pub total_gen_tokens: usize,
    pub gen_secs: f64,
    pub num_gen_problems: usize,
}

#[derive(Clone, Debug)]
pub struct TtcRetentionReport {
    pub maj_retention_exact: f64,
    pub lp_retention_exact: f64,
    pub retention_nll: f64,
    pub format_valid_rate: f64,
    pub total_gen_tokens: usize,
    pub gen_secs: f64,
    pub num_problems: usize,
}

#[derive(Clone, Debug)]
pub struct TtcEvalMetrics {
    pub config: TtcConfig,
    pub dev_maj_composite: Option<f64>,
    pub dev_lp_composite: Option<f64>,
    pub heldout: TtcSplitReport,
    pub retention: TtcRetentionReport,
    pub peak_cpu_tok_per_sec: f64,
    pub eff_peak_cpu_tok_per_sec: f64,
    pub raw_gen_tok_per_sec: f64,
    pub eff_gen_tok_per_sec: f64,
    pub heldout_ms_per_problem: f64,
    pub retention_ms_per_problem: f64,
}

/// Strictly syntactic integer check (optional leading '-', followed by 1..=6 ASCII digits).
/// Never inspects ground truth or evaluates any arithmetic.
pub fn is_clean_integer(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return false;
    }
    let digits = t.strip_prefix('-').unwrap_or(t);
    !digits.is_empty() && digits.len() <= 6 && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Strictly zero-leakage syntactic/format verifier.
/// Checks ONLY that the generated string terminates cleanly with `;`, matches the prompt's
/// expected syntactic delimiter schema, and extracts a clean integer answer token.
/// NEVER reads ground-truth labels and NEVER evaluates arithmetic or algorithmic expressions.
pub fn is_format_valid(kind: SkillKind, prompt: &str, gen_str: &str) -> bool {
    let semi_pos = match gen_str.find(';') {
        Some(p) => p,
        None => return false,
    };
    let body = gen_str[..semi_pos].trim();
    if body.is_empty() {
        return false;
    }
    match kind {
        SkillKind::Lm => true,
        SkillKind::Retention => is_clean_integer(body),
        SkillKind::Arith | SkillKind::Algo => {
            let ans = extract_final_answer(gen_str);
            if !is_clean_integer(&ans) {
                return false;
            }
            if prompt.starts_with("CHAIN ") {
                body.contains("->")
            } else if prompt.starts_with("FN ") {
                body.starts_with("T:") || body.starts_with("F:")
            } else if prompt.starts_with("CALC ")
                || prompt.starts_with("EVAL ")
                || prompt.starts_with("STACK ")
                || prompt.starts_with("SEQ ")
            {
                body.contains('=')
            } else {
                true
            }
        }
    }
}

#[inline]
fn ttc_sample_seed(base_seed: u64, ex_idx: usize, sample_idx: usize) -> u64 {
    let mut x = base_seed
        ^ ((ex_idx as u64).wrapping_mul(0x9e3779b97f4a7c15))
        ^ ((sample_idx as u64).wrapping_mul(0xbf58476d1ce4e5b9));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Deterministically select the winning candidate from `candidates` using either:
/// - `VoteMode::Majority`: self-consistency majority vote over extracted final answers,
///   breaking ties by highest mean log-prob and then earliest sample index.
/// - `VoteMode::LogProbWeighted`: length-normalized log-prob weighted vote where each
///   candidate contributes `exp(mean_logprob - max_mean_logprob)` to its answer group.
/// When `use_format_filter` is true, restricts voting to `format_valid` candidates with
/// graceful fallback to `numeric_valid` and then all candidates.
pub fn select_best_candidate<'a>(
    candidates: &'a [TtcCandidate],
    vote_mode: VoteMode,
    use_format_filter: bool,
) -> &'a TtcCandidate {
    assert!(!candidates.is_empty(), "select_best_candidate requires >= 1 candidate");
    if candidates.len() == 1 {
        return &candidates[0];
    }

    let active: Vec<(usize, &'a TtcCandidate)> = if use_format_filter {
        let fmt: Vec<(usize, &'a TtcCandidate)> = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| c.format_valid)
            .collect();
        if !fmt.is_empty() {
            fmt
        } else {
            let num: Vec<(usize, &'a TtcCandidate)> = candidates
                .iter()
                .enumerate()
                .filter(|(_, c)| c.numeric_valid)
                .collect();
            if !num.is_empty() {
                num
            } else {
                candidates.iter().enumerate().collect()
            }
        }
    } else {
        candidates.iter().enumerate().collect()
    };

    let max_lp = active
        .iter()
        .map(|(_, c)| c.mean_logprob)
        .fold(f64::NEG_INFINITY, f64::max);

    // Group deterministically by extracted answer string using BTreeMap.
    // Tuple: (count, weight_sum, best_mean_logprob, best_cand_idx, first_seen_idx)
    let mut groups: BTreeMap<&'a str, (usize, f64, f64, usize, usize)> = BTreeMap::new();
    for &(idx, c) in &active {
        let w = (c.mean_logprob - max_lp).exp();
        let entry = groups
            .entry(c.extracted.as_str())
            .or_insert((0, 0.0, f64::NEG_INFINITY, idx, idx));
        entry.0 += 1;
        entry.1 += w;
        if c.mean_logprob > entry.2 {
            entry.2 = c.mean_logprob;
            entry.3 = idx;
        }
    }

    let mut best_rep_idx = active[0].0;
    let mut best_key: Option<(usize, f64, f64, usize)> = None;
    for (_, (cnt, w_sum, best_lp, rep_idx, first_idx)) in groups {
        let is_better = match (vote_mode, best_key) {
            (_, None) => true,
            (VoteMode::Majority, Some((b_cnt, _, b_lp, b_first))) => {
                if cnt != b_cnt {
                    cnt > b_cnt
                } else if (best_lp - b_lp).abs() > 1e-12 {
                    best_lp > b_lp
                } else {
                    first_idx < b_first
                }
            }
            (VoteMode::LogProbWeighted, Some((b_cnt, b_w, b_lp, b_first))) => {
                if (w_sum - b_w).abs() > 1e-12 {
                    w_sum > b_w
                } else if cnt != b_cnt {
                    cnt > b_cnt
                } else if (best_lp - b_lp).abs() > 1e-12 {
                    best_lp > b_lp
                } else {
                    first_idx < b_first
                }
            }
        };
        if is_better {
            best_key = Some((cnt, w_sum, best_lp, first_idx));
            best_rep_idx = rep_idx;
        }
    }

    &candidates[best_rep_idx]
}

fn sample_candidates_for_example(
    model: &TernaryModel,
    ex: &Example,
    ex_idx: usize,
    max_new: usize,
    cfg: &TtcConfig,
) -> (Vec<TtcCandidate>, usize) {
    let n = cfg.best_of_n.max(1);
    let prompt_toks = &ex.tokens[..ex.prompt_len];
    let mut cands = Vec::with_capacity(n);
    let mut total_toks = 0usize;

    if n == 1 || cfg.temp <= 1e-4 {
        // Greedy path (bit-exact with evaluate_split / evaluate_retention_full)
        let mut rng = Rng::from_seed(ttc_sample_seed(cfg.seed, ex_idx, 0));
        let (gen_toks, sum_lp, mean_lp) =
            model.generate_with_logprob(prompt_toks, max_new, 0.0, 1.0, &mut rng);
        total_toks += gen_toks.len();
        let text = decode(&gen_toks);
        let extracted = extract_final_answer(&text);
        let format_valid = is_format_valid(ex.kind, &ex.prompt, &text);
        let numeric_valid = is_clean_integer(&extracted);
        cands.push(TtcCandidate {
            text,
            extracted,
            token_count: gen_toks.len(),
            sum_logprob: sum_lp,
            mean_logprob: mean_lp,
            format_valid,
            numeric_valid,
        });
    } else {
        for k in 0..n {
            let mut rng = Rng::from_seed(ttc_sample_seed(cfg.seed, ex_idx, k));
            let (gen_toks, sum_lp, mean_lp) =
                model.generate_with_logprob(prompt_toks, max_new, cfg.temp, cfg.top_p, &mut rng);
            total_toks += gen_toks.len();
            let text = decode(&gen_toks);
            let extracted = extract_final_answer(&text);
            let format_valid = is_format_valid(ex.kind, &ex.prompt, &text);
            let numeric_valid = is_clean_integer(&extracted);
            cands.push(TtcCandidate {
                text,
                extracted,
                token_count: gen_toks.len(),
                sum_logprob: sum_lp,
                mean_logprob: mean_lp,
                format_valid,
                numeric_valid,
            });
        }
    }

    (cands, total_toks)
}

/// Evaluate a split (dev or heldout) using Best-of-N Self-Consistency & Format-Verifier Decoding.
/// Computes both Majority Vote and Length-Normalized Log-Prob Weighted Vote from the same N samples.
pub fn evaluate_split_ttc(
    model: &TernaryModel,
    examples: &[Example],
    cfg: &TtcConfig,
) -> TtcSplitReport {
    let mut maj_arith_ok = 0usize;
    let mut lp_arith_ok = 0usize;
    let mut arith_tot = 0usize;
    let mut maj_algo_ok = 0usize;
    let mut lp_algo_ok = 0usize;
    let mut algo_tot = 0usize;
    let mut lm_loss_sum = 0.0f64;
    let mut lm_tok_cnt = 0usize;
    let mut fmt_valid_cnt = 0usize;
    let mut total_cand_cnt = 0usize;
    let mut total_gen_tokens = 0usize;
    let mut gen_secs = 0.0f64;

    for (ex_idx, ex) in examples.iter().enumerate() {
        match ex.kind {
            SkillKind::Arith | SkillKind::Algo => {
                let t0 = Instant::now();
                let (cands, toks) = sample_candidates_for_example(model, ex, ex_idx, 28, cfg);
                gen_secs += t0.elapsed().as_secs_f64();
                total_gen_tokens += toks;
                total_cand_cnt += cands.len();
                fmt_valid_cnt += cands.iter().filter(|c| c.format_valid).count();

                let maj_best =
                    select_best_candidate(&cands, VoteMode::Majority, cfg.use_format_filter);
                let lp_best =
                    select_best_candidate(&cands, VoteMode::LogProbWeighted, cfg.use_format_filter);

                let maj_ok = grade_answer(ex.kind, &ex.answer, &maj_best.text);
                let lp_ok = grade_answer(ex.kind, &ex.answer, &lp_best.text);
                if ex.kind == SkillKind::Arith {
                    arith_tot += 1;
                    if maj_ok {
                        maj_arith_ok += 1;
                    }
                    if lp_ok {
                        lp_arith_ok += 1;
                    }
                } else {
                    algo_tot += 1;
                    if maj_ok {
                        maj_algo_ok += 1;
                    }
                    if lp_ok {
                        lp_algo_ok += 1;
                    }
                }
            }
            SkillKind::Lm => {
                if ex.tokens.len() > 2 {
                    let inp = &ex.tokens[..ex.tokens.len() - 1];
                    let tgt = &ex.tokens[1..];
                    let (logits, _) = model.forward(inp);
                    let start = ex.prompt_len.saturating_sub(1);
                    let (loss, _, cnt) = TernaryModel::loss_and_grad(&logits, tgt, start);
                    lm_loss_sum += (loss as f64) * (cnt as f64);
                    lm_tok_cnt += cnt;
                }
            }
            SkillKind::Retention => {}
        }
    }

    let pct = |ok: usize, tot: usize| -> f64 {
        if tot > 0 {
            100.0 * (ok as f64) / (tot as f64)
        } else {
            0.0
        }
    };
    let maj_arith = pct(maj_arith_ok, arith_tot);
    let maj_algo = pct(maj_algo_ok, algo_tot);
    let lp_arith = pct(lp_arith_ok, arith_tot);
    let lp_algo = pct(lp_algo_ok, algo_tot);

    let avg_lm_loss = if lm_tok_cnt > 0 {
        lm_loss_sum / (lm_tok_cnt as f64)
    } else {
        5.0
    };
    let lm_ppl = avg_lm_loss.min(20.0).exp();
    let lm_score = 100.0 * (-((avg_lm_loss - 0.25).max(0.0))).exp();
    let maj_composite = 0.40 * maj_arith + 0.40 * maj_algo + 0.20 * lm_score;
    let lp_composite = 0.40 * lp_arith + 0.40 * lp_algo + 0.20 * lm_score;
    let format_valid_rate = pct(fmt_valid_cnt, total_cand_cnt);

    TtcSplitReport {
        maj_composite,
        maj_arith_exact: maj_arith,
        maj_algo_exact: maj_algo,
        lp_composite,
        lp_arith_exact: lp_arith,
        lp_algo_exact: lp_algo,
        lm_ppl,
        lm_score,
        format_valid_rate,
        total_gen_tokens,
        gen_secs,
        num_gen_problems: arith_tot + algo_tot,
    }
}

/// Evaluate locked retention split using Best-of-N Self-Consistency & Format-Verifier Decoding.
pub fn evaluate_retention_ttc(
    model: &TernaryModel,
    retention: &[Example],
    cfg: &TtcConfig,
) -> TtcRetentionReport {
    let mut maj_ok = 0usize;
    let mut lp_ok = 0usize;
    let mut nll_sum = 0.0f64;
    let mut tok_cnt = 0usize;
    let mut fmt_valid_cnt = 0usize;
    let mut total_cand_cnt = 0usize;
    let mut total_gen_tokens = 0usize;
    let mut gen_secs = 0.0f64;

    let ret_cfg = TtcConfig {
        seed: cfg.seed ^ 0x54321,
        ..cfg.clone()
    };

    for (ex_idx, ex) in retention.iter().enumerate() {
        let t0 = Instant::now();
        let (cands, toks) = sample_candidates_for_example(model, ex, ex_idx, 10, &ret_cfg);
        gen_secs += t0.elapsed().as_secs_f64();
        total_gen_tokens += toks;
        total_cand_cnt += cands.len();
        fmt_valid_cnt += cands.iter().filter(|c| c.format_valid).count();

        let maj_best = select_best_candidate(&cands, VoteMode::Majority, ret_cfg.use_format_filter);
        let lp_best =
            select_best_candidate(&cands, VoteMode::LogProbWeighted, ret_cfg.use_format_filter);
        if grade_answer(SkillKind::Retention, &ex.answer, &maj_best.text) {
            maj_ok += 1;
        }
        if grade_answer(SkillKind::Retention, &ex.answer, &lp_best.text) {
            lp_ok += 1;
        }
        if ex.tokens.len() > 2 {
            let inp = &ex.tokens[..ex.tokens.len() - 1];
            let tgt = &ex.tokens[1..];
            let (logits, _) = model.forward(inp);
            let (loss, _, cnt) =
                TernaryModel::loss_and_grad(&logits, tgt, ex.prompt_len.saturating_sub(1));
            nll_sum += (loss as f64) * (cnt as f64);
            tok_cnt += cnt;
        }
    }

    let denom = retention.len().max(1) as f64;
    let maj_retention_exact = 100.0 * (maj_ok as f64) / denom;
    let lp_retention_exact = 100.0 * (lp_ok as f64) / denom;
    let retention_nll = if tok_cnt > 0 {
        nll_sum / (tok_cnt as f64)
    } else {
        5.0
    };
    let format_valid_rate = if total_cand_cnt > 0 {
        100.0 * (fmt_valid_cnt as f64) / (total_cand_cnt as f64)
    } else {
        0.0
    };

    TtcRetentionReport {
        maj_retention_exact,
        lp_retention_exact,
        retention_nll,
        format_valid_rate,
        total_gen_tokens,
        gen_secs,
        num_problems: retention.len(),
    }
}

pub fn full_eval_ttc(
    model: &TernaryModel,
    suite: &BenchmarkSuite,
    cfg: &TtcConfig,
    include_dev: bool,
) -> TtcEvalMetrics {
    let (dev_maj, dev_lp) = if include_dev {
        let d = evaluate_split_ttc(model, &suite.dev, cfg);
        (Some(d.maj_composite), Some(d.lp_composite))
    } else {
        (None, None)
    };
    let heldout = evaluate_split_ttc(model, &suite.heldout, cfg);
    let retention = evaluate_retention_ttc(model, &suite.retention, cfg);
    let peak_cpu_tok_per_sec = benchmark_cpu_throughput(model);
    let n_f = (cfg.best_of_n.max(1)) as f64;
    let total_toks = (heldout.total_gen_tokens + retention.total_gen_tokens) as f64;
    let total_secs = (heldout.gen_secs + retention.gen_secs).max(1e-9);
    let raw_gen_tok_per_sec = total_toks / total_secs;
    let eff_gen_tok_per_sec = raw_gen_tok_per_sec / n_f;
    let eff_peak_cpu_tok_per_sec = peak_cpu_tok_per_sec / n_f;
    let heldout_ms_per_problem =
        1000.0 * heldout.gen_secs / (heldout.num_gen_problems.max(1) as f64);
    let retention_ms_per_problem =
        1000.0 * retention.gen_secs / (retention.num_problems.max(1) as f64);

    TtcEvalMetrics {
        config: cfg.clone(),
        dev_maj_composite: dev_maj,
        dev_lp_composite: dev_lp,
        heldout,
        retention,
        peak_cpu_tok_per_sec,
        eff_peak_cpu_tok_per_sec,
        raw_gen_tok_per_sec,
        eff_gen_tok_per_sec,
        heldout_ms_per_problem,
        retention_ms_per_problem,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ArchKind;

    #[test]
    fn test_ttc_n1_greedy_bit_exact_equivalence() {
        let suite = BenchmarkSuite::build_locked();
        let held_slice = &suite.heldout[..12];
        let ret_slice = &suite.retention[..12];

        for arch in [ArchKind::TernaryApexV4, ArchKind::ApexMHC] {
            let model = TernaryModel::new(arch, 2026);
            let (base_comp, base_arith, base_algo, base_ppl, base_lm) =
                evaluate_split(&model, held_slice);
            let (base_ret, base_ret_nll) = evaluate_retention_full(&model, ret_slice);

            let cfg = TtcConfig {
                best_of_n: 1,
                temp: 0.7, // Must still use greedy when N == 1
                top_p: 0.9,
                seed: 12345,
                use_format_filter: true,
            };
            let ttc_h = evaluate_split_ttc(&model, held_slice, &cfg);
            let ttc_r = evaluate_retention_ttc(&model, ret_slice, &cfg);

            assert_eq!((ttc_h.maj_composite - base_comp).abs(), 0.0);
            assert_eq!((ttc_h.lp_composite - base_comp).abs(), 0.0);
            assert_eq!((ttc_h.maj_arith_exact - base_arith).abs(), 0.0);
            assert_eq!((ttc_h.maj_algo_exact - base_algo).abs(), 0.0);
            assert_eq!((ttc_h.lm_ppl - base_ppl).abs(), 0.0);
            assert_eq!((ttc_h.lm_score - base_lm).abs(), 0.0);
            assert_eq!((ttc_r.maj_retention_exact - base_ret).abs(), 0.0);
            assert_eq!((ttc_r.lp_retention_exact - base_ret).abs(), 0.0);
            assert_eq!((ttc_r.retention_nll - base_ret_nll).abs(), 0.0);

            // Also verify token-for-token parity between generate() and generate_with_logprob()
            let prompt = &held_slice[0].tokens[..held_slice[0].prompt_len];
            let mut r1 = Rng::from_seed(1);
            let mut r2 = Rng::from_seed(999);
            let g1 = model.generate(prompt, 28, 0.0, &mut r1);
            let (g2, sum_lp, mean_lp) = model.generate_with_logprob(prompt, 28, 0.0, 1.0, &mut r2);
            assert_eq!(g1, g2);
            assert!(sum_lp <= 0.0 && mean_lp <= 0.0);
        }
    }

    #[test]
    fn test_ttc_deterministic_seeded_majority_and_logprob_voting() {
        // 1. Unit-level voting & format-filter logic
        let cands = vec![
            TtcCandidate {
                text: "garbage without semi".to_string(),
                extracted: "99".to_string(),
                token_count: 10,
                sum_logprob: -1.0,
                mean_logprob: -0.1,
                format_valid: false,
                numeric_valid: true,
            },
            TtcCandidate {
                text: "10*3-2=30-2= 28;".to_string(),
                extracted: "28".to_string(),
                token_count: 17,
                sum_logprob: -17.0,
                mean_logprob: -1.0,
                format_valid: true,
                numeric_valid: true,
            },
            TtcCandidate {
                text: "10*3-2=30-2= 28;".to_string(),
                extracted: "28".to_string(),
                token_count: 17,
                sum_logprob: -15.3,
                mean_logprob: -0.9,
                format_valid: true,
                numeric_valid: true,
            },
            TtcCandidate {
                text: "10*3-2=30-2= 29;".to_string(),
                extracted: "29".to_string(),
                token_count: 17,
                sum_logprob: -1.7,
                mean_logprob: -0.1,
                format_valid: true,
                numeric_valid: true,
            },
        ];

        // Majority vote with format filter: "28" has 2 valid votes vs "29" with 1
        let maj = select_best_candidate(&cands, VoteMode::Majority, true);
        assert_eq!(maj.extracted, "28");

        // Log-prob weighted vote with format filter:
        // "29" has weight exp(0) = 1.0; "28" has exp(-0.9) + exp(-0.8) = 0.4066 + 0.4493 = 0.8559
        // So "29" wins under length-normalized log-prob weighting!
        let lp = select_best_candidate(&cands, VoteMode::LogProbWeighted, true);
        assert_eq!(lp.extracted, "29");

        // Without format filter, "99" has exp(0)=1.0 and "29" has exp(0)=1.0, earliest tie-break picks "99"
        let lp_unfiltered = select_best_candidate(&cands, VoteMode::LogProbWeighted, false);
        assert_eq!(lp_unfiltered.extracted, "99");

        // 2. End-to-end deterministic seeded sampling reproducibility
        let suite = BenchmarkSuite::build_locked();
        let model = TernaryModel::new(ArchKind::TernaryApexV4, 2026);
        let cfg = TtcConfig {
            best_of_n: 4,
            temp: 0.7,
            top_p: 0.9,
            seed: 4242,
            use_format_filter: true,
        };
        let r1 = evaluate_split_ttc(&model, &suite.heldout[..6], &cfg);
        let r2 = evaluate_split_ttc(&model, &suite.heldout[..6], &cfg);
        assert_eq!(r1.maj_composite, r2.maj_composite);
        assert_eq!(r1.lp_composite, r2.lp_composite);
        assert_eq!(r1.total_gen_tokens, r2.total_gen_tokens);
        assert_eq!(r1.format_valid_rate, r2.format_valid_rate);
    }

    #[test]
    fn test_ttc_format_validator_zero_leakage() {
        // Well-formed syntactic outputs pass even when arithmetic is wrong (zero leakage!)
        assert!(is_format_valid(SkillKind::Arith, "CALC (5+3)*2-1 => ", "8*2-1=16-1= 999;"));
        assert!(is_format_valid(SkillKind::Arith, "CHAIN 10 +2 -1 *3 => ", "12->11->999;"));
        assert!(is_format_valid(SkillKind::Algo, "FN a=5 b=2 if a>b {2a+b} else {2b+a} => ", "F:999;"));
        assert!(is_format_valid(SkillKind::Retention, "RET ADD 5+7 => ", "-42;"));

        // Malformed outputs fail strictly on syntax
        assert!(!is_format_valid(SkillKind::Arith, "CALC (5+3)*2-1 => ", "8*2-1=16-1= 15")); // missing ';'
        assert!(!is_format_valid(SkillKind::Arith, "CHAIN 10 +2 -1 *3 => ", "12=11=33;")); // wrong delimiter
        assert!(!is_format_valid(SkillKind::Algo, "FN a=5 b=2 if a>b {2a+b} else {2b+a} => ", "X:12;")); // bad branch
        assert!(!is_format_valid(SkillKind::Retention, "RET ADD 5+7 => ", "12+0;")); // non-integer body
    }
}
