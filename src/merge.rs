use crate::kernels::quantize_ternary_absmean;
use crate::layers::BitLinear;
use crate::models::TernaryModel;

/// Merging strategy for 1.58-bit BitLinear ternary layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeMode {
    /// TIES-Merging on task vectors relative to a base model:
    /// 1. tau_m = dequant(m) - dequant(base)
    /// 2. Trim bottom (1 - trim_keep_frac) magnitudes per model
    /// 3. Elect sign via weighted sum of trimmed task vectors
    /// 4. Disjoint weighted average of agreeing task vectors
    /// 5. Reconstruct base + task_scale * tau_merged, then exact absmean re-quantize
    TiesTaskVector,
    /// Direct TIES-Merging on dequantized ternary weights (alpha_m * q_m) without a base model:
    /// Trim -> Weighted Sign Election -> Disjoint Weighted Mean -> Absmean Re-quantize.
    TiesDirect,
    /// Ternary-native Weighted Majority-Sign Vote on trits {-1, 0, +1} with weighted scale alpha.
    MajoritySignVote,
    /// Direct weighted linear soup of dequantized ternary weights (sum_m w_m * alpha_m * q_m)
    /// followed by exact absmean re-quantization.
    WeightedSoup,
}

impl MergeMode {
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "ties_tv" | "ties" => Some(MergeMode::TiesTaskVector),
            "ties_direct" => Some(MergeMode::TiesDirect),
            "majority_sign" | "majority" => Some(MergeMode::MajoritySignVote),
            "soup" | "weighted_soup" => Some(MergeMode::WeightedSoup),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            MergeMode::TiesTaskVector => "ties_tv",
            MergeMode::TiesDirect => "ties_direct",
            MergeMode::MajoritySignVote => "majority_sign",
            MergeMode::WeightedSoup => "soup",
        }
    }
}

/// Configuration for Ternary TIES-Merging and per-component FP32 alpha blending.
#[derive(Clone, Debug)]
pub struct MergeConfig {
    pub mode: MergeMode,
    /// Default blending weights for each input model (auto-normalized to sum to 1.0).
    pub weights: Vec<f32>,
    /// Fraction of non-zero entries to keep per model during TIES Trim step, in (0.0, 1.0].
    pub trim_keep_frac: f32,
    /// Scaling factor for merged task vector in TiesTaskVector mode (default 1.0).
    pub task_scale: f32,
    /// Index of the base model in `models` for TiesTaskVector mode (default 0).
    pub base_idx: Option<usize>,
    /// Optional per-component FP32 blending weight overrides.
    pub emb_weights: Option<Vec<f32>>,
    pub norm_weights: Option<Vec<f32>>,
    pub ssm_weights: Option<Vec<f32>>,
    pub lm_head_weights: Option<Vec<f32>>,
    /// Optional per-block blending weight overrides (outer len == n_blocks, inner len == n_models).
    pub block_weights: Option<Vec<Vec<f32>>>,
}

impl MergeConfig {
    pub fn new(mode: MergeMode, weights: Vec<f32>) -> Self {
        Self {
            mode,
            weights,
            trim_keep_frac: 1.0,
            task_scale: 1.0,
            base_idx: Some(0),
            emb_weights: None,
            norm_weights: None,
            ssm_weights: None,
            lm_head_weights: None,
            block_weights: None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct MergeReport {
    pub total_trits: usize,
    pub nonzero_trits: usize,
    pub sign_conflicts_resolved: usize,
    pub trimmed_entries: usize,
    pub flips_vs_primary: usize,
}

fn normalize_weights(weights: &[f32]) -> Vec<f32> {
    assert!(!weights.is_empty(), "Merge weights cannot be empty");
    let sum: f32 = weights.iter().copied().sum();
    if sum.abs() < 1e-12 {
        vec![1.0 / weights.len() as f32; weights.len()]
    } else {
        weights.iter().map(|&w| w / sum).collect()
    }
}

/// Blend FP32 parameter slices using normalized weights.
pub fn blend_f32_slices(slices: &[&[f32]], weights: &[f32]) -> Vec<f32> {
    assert!(!slices.is_empty());
    assert_eq!(slices.len(), weights.len());
    let len = slices[0].len();
    for s in slices {
        assert_eq!(s.len(), len, "FP32 slice length mismatch during merge");
    }
    let nw = normalize_weights(weights);
    let mut out = vec![0.0f32; len];
    for (s, &w) in slices.iter().zip(nw.iter()) {
        if w == 0.0 {
            continue;
        }
        for (dst, &val) in out.iter_mut().zip(s.iter()) {
            *dst += w * val;
        }
    }
    out
}

/// Deterministic TIES Trim step: keep only the top `keep_frac` fraction of non-zero entries by |v|.
/// Returns the number of non-zero entries zeroed out.
pub fn trim_top_k_abs(v: &mut [f32], keep_frac: f32) -> usize {
    let kf = keep_frac.clamp(0.0, 1.0);
    if kf >= 1.0 {
        return 0;
    }
    if kf <= 0.0 {
        let mut trimmed = 0usize;
        for x in v.iter_mut() {
            if *x != 0.0 {
                *x = 0.0;
                trimmed += 1;
            }
        }
        return trimmed;
    }

    let mut nz_mags: Vec<f32> = v.iter().map(|x| x.abs()).filter(|&a| a > 0.0).collect();
    if nz_mags.is_empty() {
        return 0;
    }
    nz_mags.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n_nz = nz_mags.len();
    let keep_n = ((n_nz as f32) * kf).ceil() as usize;
    let keep_n = keep_n.clamp(1, n_nz);
    let drop_n = n_nz - keep_n;
    if drop_n == 0 {
        return 0;
    }
    let thresh = nz_mags[drop_n];

    // Drop strictly below thresh first; if ties exist at thresh, drop deterministically from left
    // until drop_n entries are trimmed.
    let mut strictly_below = 0usize;
    for x in v.iter_mut() {
        let a = x.abs();
        if a > 0.0 && a < thresh {
            *x = 0.0;
            strictly_below += 1;
        }
    }
    let mut trimmed = strictly_below;
    if trimmed < drop_n {
        let mut need = drop_n - trimmed;
        for x in v.iter_mut() {
            if need == 0 {
                break;
            }
            if x.abs() == thresh && *x != 0.0 {
                *x = 0.0;
                trimmed += 1;
                need -= 1;
            }
        }
    }
    trimmed
}

/// Core TIES Trim -> Weighted Sign Election -> Disjoint Merge on a set of FP32 vectors.
/// Returns (merged_vec, sign_conflicts_resolved, trimmed_entries).
pub fn ties_disjoint_merge_vectors(
    vecs: &[Vec<f32>],
    weights: &[f32],
    trim_keep_frac: f32,
) -> (Vec<f32>, usize, usize) {
    assert!(!vecs.is_empty());
    assert_eq!(vecs.len(), weights.len());
    let n = vecs[0].len();
    let nw = normalize_weights(weights);

    let mut trimmed_vecs: Vec<Vec<f32>> = vecs.to_vec();
    let mut total_trimmed = 0usize;
    for tv in &mut trimmed_vecs {
        assert_eq!(tv.len(), n);
        total_trimmed += trim_top_k_abs(tv, trim_keep_frac);
    }

    let mut out = vec![0.0f32; n];
    let mut conflicts = 0usize;

    for i in 0..n {
        let mut signed_mass = 0.0f32;
        let mut has_pos = false;
        let mut has_neg = false;
        for (m, tv) in trimmed_vecs.iter().enumerate() {
            let val = tv[i];
            if val > 0.0 {
                has_pos = true;
            } else if val < 0.0 {
                has_neg = true;
            }
            signed_mass += nw[m] * val;
        }
        if has_pos && has_neg {
            conflicts += 1;
        }
        let elected_sign = if signed_mass > 0.0 {
            1.0f32
        } else if signed_mass < 0.0 {
            -1.0f32
        } else {
            0.0f32
        };
        if elected_sign == 0.0 {
            out[i] = 0.0;
            continue;
        }
        let mut agree_sum = 0.0f32;
        let mut agree_w = 0.0f32;
        for (m, tv) in trimmed_vecs.iter().enumerate() {
            let val = tv[i];
            if (elected_sign > 0.0 && val > 0.0) || (elected_sign < 0.0 && val < 0.0) {
                agree_sum += nw[m] * val;
                agree_w += nw[m];
            }
        }
        out[i] = if agree_w > 0.0 { agree_sum / agree_w } else { 0.0 };
    }

    (out, conflicts, total_trimmed)
}

/// Dequantize a BitLinear layer to its exact effective ternary FP32 matrix (alpha * q).
/// Exact absmean ternary quantization with least-squares optimal operator scale:
/// 1. q = absmean_quantize(w) in {-1, 0, +1}
/// 2. alpha* = argmin_alpha ||alpha * q - w||_2^2 = dot(w, q) / ||q||_2^2
/// Guarantees exact operator-norm preservation: quantize(alpha * q_in) == (q_in, alpha).
pub fn quantize_ternary_optimal_scale(w: &[f32]) -> (Vec<i8>, f32) {
    let (q, gamma) = quantize_ternary_absmean(w);
    let mut dot = 0.0f64;
    let mut nz = 0usize;
    for (&wi, &qi) in w.iter().zip(q.iter()) {
        if qi != 0 {
            dot += (wi as f64) * (qi as f64);
            nz += 1;
        }
    }
    let scale = if nz > 0 && dot > 0.0 {
        (dot / (nz as f64)) as f32
    } else {
        gamma
    };
    (q, scale.max(1e-5))
}

pub fn dequantize_bitlinear(bl: &BitLinear) -> Vec<f32> {
    let (q, sc) = bl.effective_ternary();
    q.into_iter().map(|v| (v as f32) * sc).collect()
}

/// Set a BitLinear layer's ternary weights & latent weights consistently so .t158 save/load
/// preserves 0.00e0 bit-exact parity.
fn apply_ternary_to_bitlinear(bl: &mut BitLinear, q: Vec<i8>, scale: f32) {
    assert_eq!(q.len(), bl.w.len());
    let nz = q.iter().filter(|&&v| v != 0).count().max(1) as f32;
    let p_nz = nz / (q.len().max(1) as f32);
    let latent_mag = scale / p_nz;
    for (w_val, &qv) in bl.w.iter_mut().zip(q.iter()) {
        *w_val = (qv as f32) * latent_mag;
    }
    bl.surgical_q = Some(q);
    bl.surgical_scale = Some(scale);
}

/// Merge a single BitLinear layer across models according to `cfg`.
/// Returns (q_merged, scale_merged, sign_conflicts_resolved, trimmed_entries).
pub fn merge_bitlinear_layer(
    layers: &[&BitLinear],
    weights: &[f32],
    cfg: &MergeConfig,
) -> (Vec<i8>, f32, usize, usize) {
    assert!(!layers.is_empty());
    assert_eq!(layers.len(), weights.len());
    let n = layers[0].w.len();
    let nw = normalize_weights(weights);

    match cfg.mode {
        MergeMode::TiesTaskVector => {
            let base_i = cfg.base_idx.unwrap_or(0).min(layers.len() - 1);
            let base_deq = dequantize_bitlinear(layers[base_i]);

            // Build task vectors for all models (excluding base if there are other models with non-zero weight;
            // if only 1 model or all weights on base, task vectors are zero).
            let mut tv_list: Vec<Vec<f32>> = Vec::new();
            let mut tv_weights: Vec<f32> = Vec::new();
            for (m, bl) in layers.iter().enumerate() {
                if m == base_i {
                    continue;
                }
                let deq = dequantize_bitlinear(bl);
                let tv: Vec<f32> = deq
                    .iter()
                    .zip(base_deq.iter())
                    .map(|(&v, &b)| v - b)
                    .collect();
                tv_list.push(tv);
                tv_weights.push(weights[m]);
            }

            if tv_list.is_empty() || tv_weights.iter().all(|&w| w == 0.0) {
                let (q, sc) = layers[base_i].effective_ternary();
                return (q, sc, 0, 0);
            }

            // Effective total delta weight = 1.0 - nw[base_i] (scales naturally with base weight!)
            let non_base_mass = (1.0 - nw[base_i]).max(0.0);
            let (merged_tv, conflicts, trimmed) =
                ties_disjoint_merge_vectors(&tv_list, &tv_weights, cfg.trim_keep_frac);

            let mut recon = vec![0.0f32; n];
            let eff_scale = cfg.task_scale * non_base_mass;
            for i in 0..n {
                recon[i] = base_deq[i] + eff_scale * merged_tv[i];
            }
            let (q, sc) = quantize_ternary_optimal_scale(&recon);
            (q, sc, conflicts, trimmed)
        }
        MergeMode::TiesDirect => {
            let deqs: Vec<Vec<f32>> = layers.iter().map(|bl| dequantize_bitlinear(bl)).collect();
            let (merged, conflicts, trimmed) =
                ties_disjoint_merge_vectors(&deqs, &nw, cfg.trim_keep_frac);
            let (q, sc) = quantize_ternary_optimal_scale(&merged);
            (q, sc, conflicts, trimmed)
        }
        MergeMode::MajoritySignVote => {
            let mut qs: Vec<Vec<i8>> = Vec::with_capacity(layers.len());
            let mut merged_scale = 0.0f32;
            for (m, bl) in layers.iter().enumerate() {
                let (q, sc) = bl.effective_ternary();
                qs.push(q);
                merged_scale += nw[m] * sc;
            }
            let mut out_q = vec![0i8; n];
            let mut conflicts = 0usize;
            for i in 0..n {
                let mut vote = 0.0f32;
                let mut has_pos = false;
                let mut has_neg = false;
                for (m, q) in qs.iter().enumerate() {
                    let qv = q[i];
                    if qv > 0 {
                        has_pos = true;
                    } else if qv < 0 {
                        has_neg = true;
                    }
                    vote += nw[m] * (qv as f32);
                }
                if has_pos && has_neg {
                    conflicts += 1;
                }
                // Threshold at +/- 0.5 for exact ternary majority rounding
                out_q[i] = if vote >= 0.5 {
                    1
                } else if vote <= -0.5 {
                    -1
                } else {
                    0
                };
            }
            (out_q, merged_scale.max(1e-5), conflicts, 0)
        }
        MergeMode::WeightedSoup => {
            let mut acc = vec![0.0f32; n];
            for (m, bl) in layers.iter().enumerate() {
                if nw[m] == 0.0 {
                    continue;
                }
                let deq = dequantize_bitlinear(bl);
                let wm = nw[m];
                for (dst, &val) in acc.iter_mut().zip(deq.iter()) {
                    *dst += wm * val;
                }
            }
            let (q, sc) = quantize_ternary_optimal_scale(&acc);
            (q, sc, 0, 0)
        }
    }
}

/// Merge multiple compatible `TernaryModel` checkpoints into a single `TernaryModel`.
pub fn merge_models(models: &[&TernaryModel], cfg: &MergeConfig) -> (TernaryModel, MergeReport) {
    assert!(!models.is_empty(), "At least one model is required for merging");
    assert_eq!(models.len(), cfg.weights.len(), "Model count must match weights length");
    let arch = models[0].arch;
    let n_blocks = models[0].blocks.len();
    for m in models {
        assert_eq!(m.arch, arch, "All models must share the same architecture");
        assert_eq!(m.blocks.len(), n_blocks, "Block count mismatch");
    }

    let mut out = models[0].clone();
    let mut report = MergeReport::default();

    let emb_w = cfg.emb_weights.as_deref().unwrap_or(&cfg.weights);
    let norm_w = cfg.norm_weights.as_deref().unwrap_or(&cfg.weights);
    let ssm_w = cfg.ssm_weights.as_deref().unwrap_or(&cfg.weights);
    let lm_w = cfg.lm_head_weights.as_deref().unwrap_or(&cfg.weights);

    // 1. Embeddings (FP32)
    let emb_slices: Vec<&[f32]> = models.iter().map(|m| m.emb.as_slice()).collect();
    out.emb = blend_f32_slices(&emb_slices, emb_w);

    // Helper closure to merge a BitLinear layer and record stats
    let mut merge_bl = |dst: &mut BitLinear, srcs: Vec<&BitLinear>, w: &[f32]| {
        let (orig_q, _) = srcs[0].effective_ternary();
        let (q, sc, conflicts, trimmed) = merge_bitlinear_layer(&srcs, w, cfg);
        report.total_trits += q.len();
        report.nonzero_trits += q.iter().filter(|&&v| v != 0).count();
        report.sign_conflicts_resolved += conflicts;
        report.trimmed_entries += trimmed;
        report.flips_vs_primary += orig_q.iter().zip(q.iter()).filter(|(a, b)| a != b).count();
        apply_ternary_to_bitlinear(dst, q, sc);
    };

    // 2. Transformer / Mamba2 Blocks
    for bi in 0..n_blocks {
        let bw: &[f32] = cfg
            .block_weights
            .as_ref()
            .and_then(|v| v.get(bi))
            .map(|v| v.as_slice())
            .unwrap_or(&cfg.weights);

        // norm1
        let s: Vec<&[f32]> = models.iter().map(|m| m.blocks[bi].norm1.g.as_slice()).collect();
        out.blocks[bi].norm1.g = blend_f32_slices(&s, norm_w);

        // attn
        if let Some(ref mut dst_attn) = out.blocks[bi].attn {
            let wqs: Vec<&BitLinear> = models.iter().map(|m| &m.blocks[bi].attn.as_ref().unwrap().wq).collect();
            merge_bl(&mut dst_attn.wq, wqs, bw);
            let wks: Vec<&BitLinear> = models.iter().map(|m| &m.blocks[bi].attn.as_ref().unwrap().wk).collect();
            merge_bl(&mut dst_attn.wk, wks, bw);
            let wvs: Vec<&BitLinear> = models.iter().map(|m| &m.blocks[bi].attn.as_ref().unwrap().wv).collect();
            merge_bl(&mut dst_attn.wv, wvs, bw);
            let wos: Vec<&BitLinear> = models.iter().map(|m| &m.blocks[bi].attn.as_ref().unwrap().wo).collect();
            merge_bl(&mut dst_attn.wo, wos, bw);
        }

        // mamba2
        if let Some(ref mut dst_m2) = out.blocks[bi].mamba2 {
            let ips: Vec<&BitLinear> = models.iter().map(|m| &m.blocks[bi].mamba2.as_ref().unwrap().in_proj).collect();
            merge_bl(&mut dst_m2.in_proj, ips, bw);
            let ops: Vec<&BitLinear> = models.iter().map(|m| &m.blocks[bi].mamba2.as_ref().unwrap().out_proj).collect();
            merge_bl(&mut dst_m2.out_proj, ops, bw);

            let cw: Vec<&[f32]> = models.iter().map(|m| m.blocks[bi].mamba2.as_ref().unwrap().conv.w.as_slice()).collect();
            dst_m2.conv.w = blend_f32_slices(&cw, ssm_w);
            let al: Vec<&[f32]> = models.iter().map(|m| m.blocks[bi].mamba2.as_ref().unwrap().a_log.as_slice()).collect();
            dst_m2.a_log = blend_f32_slices(&al, ssm_w);
            let dt: Vec<&[f32]> = models.iter().map(|m| m.blocks[bi].mamba2.as_ref().unwrap().dt_bias.as_slice()).collect();
            dst_m2.dt_bias = blend_f32_slices(&dt, ssm_w);
            let ds: Vec<&[f32]> = models.iter().map(|m| m.blocks[bi].mamba2.as_ref().unwrap().d_skip.as_slice()).collect();
            dst_m2.d_skip = blend_f32_slices(&ds, ssm_w);
            let on: Vec<&[f32]> = models.iter().map(|m| m.blocks[bi].mamba2.as_ref().unwrap().out_norm.g.as_slice()).collect();
            dst_m2.out_norm.g = blend_f32_slices(&on, norm_w);
        }

        // conv
        if let Some(ref mut dst_cv) = out.blocks[bi].conv {
            let cw: Vec<&[f32]> = models.iter().map(|m| m.blocks[bi].conv.as_ref().unwrap().w.as_slice()).collect();
            dst_cv.w = blend_f32_slices(&cw, ssm_w);
        }

        // post_norm1
        if let Some(ref mut dst_pn1) = out.blocks[bi].post_norm1 {
            let s: Vec<&[f32]> = models.iter().map(|m| m.blocks[bi].post_norm1.as_ref().unwrap().g.as_slice()).collect();
            dst_pn1.g = blend_f32_slices(&s, norm_w);
        }

        // norm2
        let s: Vec<&[f32]> = models.iter().map(|m| m.blocks[bi].norm2.g.as_slice()).collect();
        out.blocks[bi].norm2.g = blend_f32_slices(&s, norm_w);

        // ffn
        if let Some(ref mut dst_ffn) = out.blocks[bi].ffn {
            let ups: Vec<&BitLinear> = models.iter().map(|m| &m.blocks[bi].ffn.as_ref().unwrap().w_up).collect();
            merge_bl(&mut dst_ffn.w_up, ups, bw);
            let dns: Vec<&BitLinear> = models.iter().map(|m| &m.blocks[bi].ffn.as_ref().unwrap().w_down).collect();
            merge_bl(&mut dst_ffn.w_down, dns, bw);
        }

        // swiglu
        if let Some(ref mut dst_sw) = out.blocks[bi].swiglu {
            let gs: Vec<&BitLinear> = models.iter().map(|m| &m.blocks[bi].swiglu.as_ref().unwrap().w_gate).collect();
            merge_bl(&mut dst_sw.w_gate, gs, bw);
            let ups: Vec<&BitLinear> = models.iter().map(|m| &m.blocks[bi].swiglu.as_ref().unwrap().w_up).collect();
            merge_bl(&mut dst_sw.w_up, ups, bw);
            let dns: Vec<&BitLinear> = models.iter().map(|m| &m.blocks[bi].swiglu.as_ref().unwrap().w_down).collect();
            merge_bl(&mut dst_sw.w_down, dns, bw);
        }

        // post_norm2
        if let Some(ref mut dst_pn2) = out.blocks[bi].post_norm2 {
            let s: Vec<&[f32]> = models.iter().map(|m| m.blocks[bi].post_norm2.as_ref().unwrap().g.as_slice()).collect();
            dst_pn2.g = blend_f32_slices(&s, norm_w);
        }

        // moe
        if let Some(ref mut dst_moe) = out.blocks[bi].moe {
            let rw: Vec<&[f32]> = models.iter().map(|m| m.blocks[bi].moe.as_ref().unwrap().router_w.as_slice()).collect();
            dst_moe.router_w = blend_f32_slices(&rw, bw);
            for ei in 0..dst_moe.experts.len() {
                let ups: Vec<&BitLinear> = models.iter().map(|m| &m.blocks[bi].moe.as_ref().unwrap().experts[ei].w_up).collect();
                merge_bl(&mut dst_moe.experts[ei].w_up, ups, bw);
                let dns: Vec<&BitLinear> = models.iter().map(|m| &m.blocks[bi].moe.as_ref().unwrap().experts[ei].w_down).collect();
                merge_bl(&mut dst_moe.experts[ei].w_down, dns, bw);
            }
        }
    }

    // 3. TALSG gates
    for gi in 0..out.talsg_gates.len() {
        let us: Vec<&[f32]> = models.iter().map(|m| m.talsg_gates[gi].u.as_slice()).collect();
        out.talsg_gates[gi].u = blend_f32_slices(&us, &cfg.weights);
        let vs: Vec<&[f32]> = models.iter().map(|m| m.talsg_gates[gi].v.as_slice()).collect();
        out.talsg_gates[gi].v = blend_f32_slices(&vs, &cfg.weights);
        let als: Vec<&[f32]> = models.iter().map(|m| m.talsg_gates[gi].alpha.as_slice()).collect();
        out.talsg_gates[gi].alpha = blend_f32_slices(&als, &cfg.weights);
    }

    // 4. Birkhoff mHC gates
    for gi in 0..out.mhc_gates.len() {
        let rs: Vec<&[f32]> = models.iter().map(|m| m.mhc_gates[gi].res_logit.as_slice()).collect();
        out.mhc_gates[gi].res_logit = blend_f32_slices(&rs, &cfg.weights);
        let ps: Vec<&[f32]> = models.iter().map(|m| m.mhc_gates[gi].pre_logit.as_slice()).collect();
        out.mhc_gates[gi].pre_logit = blend_f32_slices(&ps, &cfg.weights);
        let pos: Vec<&[f32]> = models.iter().map(|m| m.mhc_gates[gi].post_logit.as_slice()).collect();
        out.mhc_gates[gi].post_logit = blend_f32_slices(&pos, &cfg.weights);
    }

    // 5. Specialist bank
    if let Some(ref mut sn) = out.spec_norm {
        let s: Vec<&[f32]> = models.iter().map(|m| m.spec_norm.as_ref().unwrap().g.as_slice()).collect();
        sn.g = blend_f32_slices(&s, norm_w);
    }
    if let Some(ref mut sb) = out.spec_bank {
        let ups: Vec<&BitLinear> = models.iter().map(|m| &m.spec_bank.as_ref().unwrap().w_up).collect();
        merge_bl(&mut sb.w_up, ups, &cfg.weights);
        let dns: Vec<&BitLinear> = models.iter().map(|m| &m.spec_bank.as_ref().unwrap().w_down).collect();
        merge_bl(&mut sb.w_down, dns, &cfg.weights);
        let gs: Vec<&[f32]> = models.iter().map(|m| m.spec_gate.as_slice()).collect();
        out.spec_gate = blend_f32_slices(&gs, &cfg.weights);
    }

    // 6. Final norm + LM head
    let fn_s: Vec<&[f32]> = models.iter().map(|m| m.final_norm.g.as_slice()).collect();
    out.final_norm.g = blend_f32_slices(&fn_s, norm_w);
    let lm_srcs: Vec<&BitLinear> = models.iter().map(|m| &m.lm_head).collect();
    merge_bl(&mut out.lm_head, lm_srcs, lm_w);

    (out, report)
}

/// Compute exact trit-level agreement fraction between two models of the same architecture.
pub fn pairwise_trit_agreement(a: &TernaryModel, b: &TernaryModel) -> (f64, usize, usize) {
    let mut ma = a.clone();
    let mut mb = b.clone();
    let la = ma.bitlinear_layers_mut();
    let lb = mb.bitlinear_layers_mut();
    assert_eq!(la.len(), lb.len());
    let mut same = 0usize;
    let mut total = 0usize;
    for ((_, bla), (_, blb)) in la.iter().zip(lb.iter()) {
        let (qa, _) = bla.effective_ternary();
        let (qb, _) = blb.effective_ternary();
        for (&va, &vb) in qa.iter().zip(qb.iter()) {
            total += 1;
            if va == vb {
                same += 1;
            }
        }
    }
    let pct = 100.0 * (same as f64) / (total.max(1) as f64);
    (pct, same, total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{load_packed_model, save_packed_model};
    use crate::models::ArchKind;

    #[test]
    fn test_ties_trim_top_k_exact() {
        let mut v = vec![0.1, -0.5, 0.0, 0.9, -0.2, 0.4];
        // 5 non-zero entries: magnitudes [0.1, 0.2, 0.4, 0.5, 0.9]
        // keep_frac = 0.4 -> ceil(2.0) = 2 kept -> keep -0.5 and 0.9, drop 3
        let trimmed = trim_top_k_abs(&mut v, 0.4);
        assert_eq!(trimmed, 3);
        assert_eq!(v, vec![0.0, -0.5, 0.0, 0.9, 0.0, 0.0]);
    }

    #[test]
    fn test_ties_sign_election_and_disjoint_merge_math() {
        // 3 task vectors of length 4:
        // coord 0: [+1.0, +0.5, -0.2] with weights [0.5, 0.3, 0.2]
        //   signed_mass = 0.5 + 0.15 - 0.04 = +0.61 > 0 -> elect +1
        //   disjoint mean over agreeing (m=0, m=1): (0.5*1.0 + 0.3*0.5) / (0.5 + 0.3) = 0.65 / 0.8 = 0.8125
        // coord 1: [-0.8, +0.1, -0.4] -> signed_mass = -0.4 + 0.03 - 0.08 = -0.45 < 0 -> elect -1
        //   disjoint mean over agreeing (m=0, m=2): (0.5*(-0.8) + 0.2*(-0.4)) / (0.5 + 0.2) = -0.48 / 0.7
        // coord 2: [0.0, 0.0, 0.0] -> 0.0
        // coord 3: [+0.4, -0.4, 0.0] with weights [0.5, 0.5, 0.0] -> let's test [0.5, 0.3, 0.2]:
        //   +0.2 - 0.12 = +0.08 > 0 -> elect +1 -> only m=0 agrees -> 0.4
        let vecs = vec![
            vec![1.0, -0.8, 0.0, 0.4],
            vec![0.5, 0.1, 0.0, -0.4],
            vec![-0.2, -0.4, 0.0, 0.0],
        ];
        let w = vec![0.5, 0.3, 0.2];
        let (merged, conflicts, trimmed) = ties_disjoint_merge_vectors(&vecs, &w, 1.0);
        assert_eq!(trimmed, 0);
        assert_eq!(conflicts, 3); // coords 0, 1, 3 had sign conflicts
        assert!((merged[0] - 0.8125).abs() < 1e-6);
        assert!((merged[1] - (-0.48 / 0.7)).abs() < 1e-6);
        assert_eq!(merged[2], 0.0);
        assert!((merged[3] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn test_majority_sign_vote_and_absmean_math() {
        let mut bl1 = BitLinear::new(4, 1, &mut crate::rng::Rng::from_seed(1));
        let mut bl2 = bl1.clone();
        let mut bl3 = bl1.clone();
        apply_ternary_to_bitlinear(&mut bl1, vec![1, -1, 1, 0], 0.4);
        apply_ternary_to_bitlinear(&mut bl2, vec![1, -1, -1, 1], 0.2);
        apply_ternary_to_bitlinear(&mut bl3, vec![-1, 1, 1, 0], 0.3);

        // Equal weights [1, 1, 1]:
        // idx 0: (1 + 1 - 1)/3 = +0.333 -> 0 (below 0.5 threshold!)
        // With weights [0.5, 0.3, 0.2]:
        // idx 0: 0.5 + 0.3 - 0.2 = +0.6 >= 0.5 -> +1
        // idx 1: -0.5 - 0.3 + 0.2 = -0.6 <= -0.5 -> -1
        // idx 2: 0.5 - 0.3 + 0.2 = +0.4 -> 0
        // idx 3: 0.0 + 0.3 + 0.0 = +0.3 -> 0
        // scale: 0.5*0.4 + 0.3*0.2 + 0.2*0.3 = 0.20 + 0.06 + 0.06 = 0.32
        let cfg = MergeConfig::new(MergeMode::MajoritySignVote, vec![0.5, 0.3, 0.2]);
        let (q, sc, conflicts, trimmed) =
            merge_bitlinear_layer(&[&bl1, &bl2, &bl3], &cfg.weights, &cfg);
        assert_eq!(q, vec![1, -1, 0, 0]);
        assert!((sc - 0.32).abs() < 1e-6);
        assert_eq!(conflicts, 3);
        assert_eq!(trimmed, 0);
    }

    #[test]
    fn test_per_component_fp32_alpha_blending() {
        let m1 = TernaryModel::new_tiny(ArchKind::TernaryApexV4, 11);
        let m2 = TernaryModel::new_tiny(ArchKind::TernaryApexV4, 22);
        let mut cfg = MergeConfig::new(MergeMode::TiesDirect, vec![0.7, 0.3]);
        cfg.emb_weights = Some(vec![1.0, 0.0]); // Keep m1 embeddings verbatim
        cfg.norm_weights = Some(vec![0.0, 1.0]); // Keep m2 norms verbatim
        cfg.ssm_weights = Some(vec![0.5, 0.5]); // 50/50 SSM continuous params

        let (merged, _) = merge_models(&[&m1, &m2], &cfg);
        assert_eq!(merged.emb, m1.emb);
        assert_eq!(merged.final_norm.g, m2.final_norm.g);
        let m1_alog = &m1.blocks[0].mamba2.as_ref().unwrap().a_log;
        let m2_alog = &m2.blocks[0].mamba2.as_ref().unwrap().a_log;
        let mg_alog = &merged.blocks[0].mamba2.as_ref().unwrap().a_log;
        for i in 0..mg_alog.len() {
            let expected = 0.5 * m1_alog[i] + 0.5 * m2_alog[i];
            assert!((mg_alog[i] - expected).abs() < 1e-6);
        }
    }


    #[test]
    fn test_merge_identity_zero_logit_diff() {
        let m = TernaryModel::new(ArchKind::TernaryApexV4, 77);
        let p = "/var/tmp/test_identity_base.t158";
        let _ = save_packed_model(&m, p).expect("save");
        let m_loaded = load_packed_model(p).expect("load");
        let _ = std::fs::remove_file(p);

        let toks = vec![1usize, 67, 65, 76, 67, 32, 50, 43, 51];
        let (l_ref, _) = m_loaded.forward(&toks);

        for mode in [
            MergeMode::TiesTaskVector,
            MergeMode::TiesDirect,
            MergeMode::MajoritySignVote,
            MergeMode::WeightedSoup,
        ] {
            let mut cfg = MergeConfig::new(mode, vec![0.7, 0.3]);
            cfg.trim_keep_frac = if mode == MergeMode::TiesDirect { 1.0 } else { 0.5 };
            cfg.task_scale = 1.0;
            cfg.base_idx = Some(0);
            let (merged, rep) = merge_models(&[&m_loaded, &m_loaded], &cfg);
            assert_eq!(rep.flips_vs_primary, 0, "Identity merge flipped trits in mode {}", mode.name());
            let (l_m, _) = merged.forward(&toks);
            let max_diff = l_ref
                .iter()
                .zip(l_m.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "Identity merge failed for mode {}: max_diff={:.2e}",
                mode.name(),
                max_diff
            );
        }
    }

    #[test]
    fn test_merged_t158_bit_exact_serialization_parity() {
        let m1 = TernaryModel::new(ArchKind::TernaryApexV4, 101);
        let m2 = TernaryModel::new(ArchKind::TernaryApexV4, 202);
        let m3 = TernaryModel::new(ArchKind::TernaryApexV4, 303);

        for mode in [
            MergeMode::TiesTaskVector,
            MergeMode::TiesDirect,
            MergeMode::MajoritySignVote,
            MergeMode::WeightedSoup,
        ] {
            let mut cfg = MergeConfig::new(mode, vec![0.5, 0.3, 0.2]);
            cfg.trim_keep_frac = 0.6;
            cfg.task_scale = 1.0;
            cfg.base_idx = Some(0);
            let (merged, rep) = merge_models(&[&m1, &m2, &m3], &cfg);
            assert!(rep.total_trits > 0);

            let path = format!("/var/tmp/test_ties_merge_{}.t158", mode.name());
            let _ = save_packed_model(&merged, &path).expect("save merged .t158");
            let reloaded = load_packed_model(&path).expect("load merged .t158");
            let _ = std::fs::remove_file(&path);

            let toks = vec![1usize, 67, 65, 76, 67, 32, 50, 43, 51];
            let (l1, _) = merged.forward(&toks);
            let (l2, _) = reloaded.forward(&toks);
            let max_diff = l1
                .iter()
                .zip(l2.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!(
                "Merged TernaryApexV4 [{}] .t158 save/load max_diff = {:.2e} (flips={}/{})",
                mode.name(),
                max_diff,
                rep.flips_vs_primary,
                rep.total_trits
            );
            assert_eq!(
                max_diff, 0.0,
                "Bit-exact .t158 parity failed for mode {}: diff={:.2e}",
                mode.name(),
                max_diff
            );
        }
    }
}
