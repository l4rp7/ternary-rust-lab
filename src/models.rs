use crate::benchmark::VOCAB_SIZE;
use crate::kernels::PackedTernary;
use crate::layers::{
    AttnCache, BitLinear, CausalAttention, CausalTernaryConv1d, FfnCache, MoeCache, RMSNorm,
    ReLU2FFN, SparseMoE, TalsgCache, TalsgGate,
};
use crate::optim::{adamw_step, apply_dead_zone_revival, muon_step_2d, OptimKind, ParamState};
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchKind {
    BaselineBitNet,
    LoopedBitNet,
    SparseMoEBitNet,
    HybridConvAttnBitNet,
    TalsgLoopedBitNet,
    TernaryWaveLoop,
    TernaryDualPath,
    SparseMoEBitNetLarge,
    TernaryWaveLoopSlim,
    BaselineBitNetSlim,
}

impl ArchKind {
    pub fn name(&self) -> &'static str {
        match self {
            ArchKind::BaselineBitNet => "BaselineBitNet",
            ArchKind::LoopedBitNet => "LoopedBitNet",
            ArchKind::SparseMoEBitNet => "SparseMoEBitNet",
            ArchKind::HybridConvAttnBitNet => "HybridConvAttnBitNet",
            ArchKind::TalsgLoopedBitNet => "TalsgLoopedBitNet",
            ArchKind::TernaryWaveLoop => "TernaryWaveLoop",
            ArchKind::TernaryDualPath => "TernaryDualPath",
            ArchKind::SparseMoEBitNetLarge => "SparseMoEBitNetLarge",
            ArchKind::TernaryWaveLoopSlim => "TernaryWaveLoopSlim",
            ArchKind::BaselineBitNetSlim => "BaselineBitNetSlim",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "BaselineBitNet" => Some(ArchKind::BaselineBitNet),
            "LoopedBitNet" => Some(ArchKind::LoopedBitNet),
            "SparseMoEBitNet" => Some(ArchKind::SparseMoEBitNet),
            "HybridConvAttnBitNet" => Some(ArchKind::HybridConvAttnBitNet),
            "TalsgLoopedBitNet" => Some(ArchKind::TalsgLoopedBitNet),
            "TernaryWaveLoop" => Some(ArchKind::TernaryWaveLoop),
            "TernaryDualPath" => Some(ArchKind::TernaryDualPath),
            "SparseMoEBitNetLarge" => Some(ArchKind::SparseMoEBitNetLarge),
            "TernaryWaveLoopSlim" => Some(ArchKind::TernaryWaveLoopSlim),
            "BaselineBitNetSlim" => Some(ArchKind::BaselineBitNetSlim),
            _ => None,
        }
    }

    pub fn all() -> [ArchKind; 7] {
        [
            ArchKind::BaselineBitNet,
            ArchKind::LoopedBitNet,
            ArchKind::SparseMoEBitNet,
            ArchKind::HybridConvAttnBitNet,
            ArchKind::TalsgLoopedBitNet,
            ArchKind::TernaryWaveLoop,
            ArchKind::TernaryDualPath,
        ]
    }
}

#[derive(Clone, Debug)]
pub struct TransformerBlock {
    pub norm1: RMSNorm,
    pub attn: CausalAttention,
    pub conv: Option<CausalTernaryConv1d>,
    pub norm2: RMSNorm,
    pub ffn: Option<ReLU2FFN>,
    pub moe: Option<SparseMoE>,
}

pub struct BlockCache {
    pub x_in: Vec<f32>,
    pub n1_out: Vec<f32>,
    pub n1_ir: Vec<f32>,
    pub attn_cache: AttnCache,
    pub conv_q: Option<(Vec<i8>, f32)>,
    pub h_mid: Vec<f32>,
    pub n2_out: Vec<f32>,
    pub n2_ir: Vec<f32>,
    pub ffn_cache: Option<FfnCache>,
    pub moe_cache: Option<MoeCache>,
}

impl TransformerBlock {
    pub fn new(
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
        use_conv: bool,
        use_moe: bool,
        rng: &mut Rng,
    ) -> Self {
        Self {
            norm1: RMSNorm::new(d_model),
            attn: CausalAttention::new(d_model, n_heads, rng),
            conv: if use_conv {
                Some(CausalTernaryConv1d::new(d_model, 4, rng))
            } else {
                None
            },
            norm2: RMSNorm::new(d_model),
            ffn: if !use_moe {
                Some(ReLU2FFN::new(d_model, d_ff, rng))
            } else {
                None
            },
            moe: if use_moe {
                Some(SparseMoE::new(d_model, d_ff, 4, rng))
            } else {
                None
            },
        }
    }

    pub fn param_count(&self) -> usize {
        let mut c = self.norm1.dim + self.attn.param_count() + self.norm2.dim;
        if let Some(ref cv) = self.conv {
            c += cv.param_count();
        }
        if let Some(ref f) = self.ffn {
            c += f.param_count();
        }
        if let Some(ref m) = self.moe {
            c += m.param_count();
        }
        c
    }

    pub fn zero_grad(&mut self) {
        self.norm1.zero_grad();
        self.attn.zero_grad();
        if let Some(ref mut cv) = self.conv {
            cv.zero_grad();
        }
        self.norm2.zero_grad();
        if let Some(ref mut f) = self.ffn {
            f.zero_grad();
        }
        if let Some(ref mut m) = self.moe {
            m.zero_grad();
        }
    }

    /// Computes block delta: delta(x) = Attn(+Conv)(norm1(x)) + FFN/MoE(norm2(x + Attn(+Conv)))
    /// Returns (output_delta, cache) so caller can apply either standard residual or TALSG gate!
    pub fn forward_delta(&self, x: &[f32], seq_len: usize) -> (Vec<f32>, BlockCache) {
        let (n1_out, n1_ir) = self.norm1.forward(x, seq_len);
        let (attn_out, attn_cache) = self.attn.forward(&n1_out, seq_len);
        let mut sub1 = attn_out;
        let conv_q = if let Some(ref cv) = self.conv {
            let (cv_out, q, sc) = cv.forward(&n1_out, seq_len);
            for i in 0..sub1.len() {
                sub1[i] += cv_out[i];
            }
            Some((q, sc))
        } else {
            None
        };

        let mut h_mid = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            h_mid[i] = x[i] + sub1[i];
        }

        let (n2_out, n2_ir) = self.norm2.forward(&h_mid, seq_len);
        let (sub2, ffn_cache, moe_cache) = if let Some(ref f) = self.ffn {
            let (fo, fc) = f.forward(&n2_out, seq_len);
            (fo, Some(fc), None)
        } else if let Some(ref m) = self.moe {
            let (mo, mc) = m.forward(&n2_out, seq_len);
            (mo, None, Some(mc))
        } else {
            unreachable!()
        };

        let mut delta = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            delta[i] = sub1[i] + sub2[i];
        }

        (
            delta,
            BlockCache {
                x_in: x.to_vec(),
                n1_out,
                n1_ir,
                attn_cache,
                conv_q,
                h_mid,
                n2_out,
                n2_ir,
                ffn_cache,
                moe_cache,
            },
        )
    }

    pub fn backward_delta(&mut self, d_delta: &[f32], cache: &BlockCache, seq_len: usize) -> Vec<f32> {
        // delta = sub1 + sub2, h_mid = x + sub1, sub2 = ffn(norm2(h_mid))
        let dn2 = if let (Some(ref mut f), Some(ref fc)) = (&mut self.ffn, &cache.ffn_cache) {
            f.backward(d_delta, fc, seq_len)
        } else if let (Some(ref mut m), Some(ref mc)) = (&mut self.moe, &cache.moe_cache) {
            m.backward(d_delta, mc, seq_len)
        } else {
            unreachable!()
        };

        let dh_mid = self.norm2.backward(&cache.h_mid, &cache.n2_ir, &dn2, seq_len);

        let mut dsub1 = vec![0.0f32; d_delta.len()];
        for i in 0..dsub1.len() {
            dsub1[i] = d_delta[i] + dh_mid[i];
        }

        let mut dn1 = self.attn.backward(&dsub1, &cache.attn_cache, seq_len);
        if let (Some(ref mut cv), Some((ref q, sc))) = (&mut self.conv, &cache.conv_q) {
            let dcv = cv.backward(&cache.n1_out, &dsub1, q, *sc, seq_len);
            for i in 0..dn1.len() {
                dn1[i] += dcv[i];
            }
        }

        let dx_norm1 = self.norm1.backward(&cache.x_in, &cache.n1_ir, &dn1, seq_len);
        let mut dx = vec![0.0f32; d_delta.len()];
        for i in 0..dx.len() {
            dx[i] = dh_mid[i] + dx_norm1[i];
        }
        dx
    }
}

/// Complete 1.58-bit Rust Language Model supporting all 7 architectures.
#[derive(Clone, Debug)]
pub struct TernaryModel {
    pub arch: ArchKind,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_loops: usize,
    pub use_dzr: bool,
    pub emb: Vec<f32>, // [VOCAB_SIZE, d_model]
    pub demb: Vec<f32>,
    pub blocks: Vec<TransformerBlock>,
    pub talsg_gates: Vec<TalsgGate>,
    /// Optional DualPath Specialist Bank (Original Innovation #3)
    pub spec_norm: Option<RMSNorm>,
    pub spec_bank: Option<ReLU2FFN>,
    pub spec_gate: Vec<f32>,
    pub dspec_gate: Vec<f32>,
    pub final_norm: RMSNorm,
    pub lm_head: BitLinear,
}

pub struct ForwardCache {
    pub tokens: Vec<usize>,
    pub h0: Vec<f32>,
    pub block_caches: Vec<BlockCache>,
    pub talsg_caches: Vec<TalsgCache>,
    pub h_pre_spec: Vec<f32>,
    pub spec_n_out: Vec<f32>,
    pub spec_n_ir: Vec<f32>,
    pub spec_ffn_cache: Option<FfnCache>,
    pub spec_out: Vec<f32>,
    pub h_pre_norm: Vec<f32>,
    pub fn_out: Vec<f32>,
    pub fn_ir: Vec<f32>,
    pub head_q: Vec<i8>,
    pub head_s: f32,
}

impl TernaryModel {
    pub fn new(arch: ArchKind, seed: u64) -> Self {
        let mut rng = Rng::from_seed(seed);
        let (d_model, n_heads, n_blocks, n_loops, d_ff, use_conv, use_moe, use_talsg, use_dzr, spec_dff) =
            match arch {
                ArchKind::BaselineBitNet => (256, 4, 4, 1, 640, false, false, false, false, 0),
                ArchKind::LoopedBitNet => (448, 8, 1, 4, 1700, false, false, false, false, 0),
                ArchKind::SparseMoEBitNet => (256, 4, 2, 1, 456, false, true, false, false, 0),
                ArchKind::HybridConvAttnBitNet => (256, 4, 4, 1, 640, true, false, false, false, 0),
                ArchKind::TalsgLoopedBitNet => (448, 8, 1, 4, 1696, false, false, true, false, 0),
                ArchKind::TernaryWaveLoop => (448, 8, 1, 4, 1694, true, false, true, true, 0),
                ArchKind::TernaryDualPath => (256, 4, 3, 1, 640, false, false, false, true, 1168),
                ArchKind::SparseMoEBitNetLarge => (320, 5, 3, 1, 512, false, true, false, false, 0),
                ArchKind::TernaryWaveLoopSlim => (224, 4, 1, 2, 1024, true, false, true, true, 0),
                ArchKind::BaselineBitNetSlim => (192, 4, 2, 1, 488, false, false, false, false, 0),
            };
        Self::build_with_dims(
            arch, d_model, n_heads, n_blocks, n_loops, d_ff, use_conv, use_moe, use_talsg, use_dzr,
            spec_dff, &mut rng,
        )
    }

    /// Compact micro-config for ultra-fast finite-difference gradient unit testing
    pub fn new_tiny(arch: ArchKind, seed: u64) -> Self {
        let mut rng = Rng::from_seed(seed);
        let (use_conv, use_moe, use_talsg, n_loops, spec_dff) = match arch {
            ArchKind::BaselineBitNet => (false, false, false, 1, 0),
            ArchKind::LoopedBitNet => (false, false, false, 2, 0),
            ArchKind::SparseMoEBitNet => (false, true, false, 1, 0),
            ArchKind::HybridConvAttnBitNet => (true, false, false, 1, 0),
            ArchKind::TalsgLoopedBitNet => (false, false, true, 2, 0),
            ArchKind::TernaryWaveLoop => (true, false, true, 2, 0),
            ArchKind::TernaryDualPath => (false, false, false, 1, 8),
            ArchKind::SparseMoEBitNetLarge => (false, true, false, 1, 0),
            ArchKind::TernaryWaveLoopSlim => (true, false, true, 2, 0),
            ArchKind::BaselineBitNetSlim => (false, false, false, 1, 0),
        };
        Self::build_with_dims(arch, 8, 2, 1, n_loops, 12, use_conv, use_moe, use_talsg, false, spec_dff, &mut rng)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_with_dims(
        arch: ArchKind,
        d_model: usize,
        n_heads: usize,
        n_blocks: usize,
        n_loops: usize,
        d_ff: usize,
        use_conv: bool,
        use_moe: bool,
        use_talsg: bool,
        use_dzr: bool,
        spec_dff: usize,
        rng: &mut Rng,
    ) -> Self {
        let emb_std = 0.05f32;
        let emb: Vec<f32> = (0..VOCAB_SIZE * d_model)
            .map(|_| rng.next_normal() * emb_std)
            .collect();
        let blocks = (0..n_blocks)
            .map(|_| TransformerBlock::new(d_model, n_heads, d_ff, use_conv, use_moe, rng))
            .collect();
        let talsg_gates = if use_talsg {
            (0..n_loops).map(|_| TalsgGate::new(d_model)).collect()
        } else {
            Vec::new()
        };
        let (spec_norm, spec_bank, spec_gate, dspec_gate) = if spec_dff > 0 {
            (
                Some(RMSNorm::new(d_model)),
                Some(ReLU2FFN::new(d_model, spec_dff, rng)),
                vec![0.0f32; d_model],
                vec![0.0f32; d_model],
            )
        } else {
            (None, None, Vec::new(), Vec::new())
        };
        Self {
            arch,
            d_model,
            n_heads,
            n_loops,
            use_dzr,
            demb: vec![0.0; emb.len()],
            emb,
            blocks,
            talsg_gates,
            spec_norm,
            spec_bank,
            spec_gate,
            dspec_gate,
            final_norm: RMSNorm::new(d_model),
            lm_head: BitLinear::new(d_model, VOCAB_SIZE, rng),
        }
    }

    pub fn param_count(&self) -> usize {
        let mut c = self.emb.len() + self.final_norm.dim + self.lm_head.param_count();
        for b in &self.blocks {
            c += b.param_count();
        }
        for g in &self.talsg_gates {
            c += g.param_count();
        }
        if let Some(ref sn) = self.spec_norm {
            c += sn.dim;
        }
        if let Some(ref sb) = self.spec_bank {
            c += sb.param_count();
        }
        c += self.spec_gate.len();
        c
    }

    pub fn zero_grad(&mut self) {
        self.demb.fill(0.0);
        for b in &mut self.blocks {
            b.zero_grad();
        }
        for g in &mut self.talsg_gates {
            g.zero_grad();
        }
        if let Some(ref mut sn) = self.spec_norm {
            sn.zero_grad();
        }
        if let Some(ref mut sb) = self.spec_bank {
            sb.zero_grad();
        }
        self.dspec_gate.fill(0.0);
        self.final_norm.zero_grad();
        self.lm_head.zero_grad();
    }

    pub fn forward(&self, tokens: &[usize]) -> (Vec<f32>, ForwardCache) {
        let seq_len = tokens.len();
        let mut h = vec![0.0f32; seq_len * self.d_model];
        for (t, &tok) in tokens.iter().enumerate() {
            let tid = tok.min(VOCAB_SIZE - 1);
            let src = &self.emb[tid * self.d_model..(tid + 1) * self.d_model];
            h[t * self.d_model..(t + 1) * self.d_model].copy_from_slice(src);
        }
        let h0 = h.clone();

        let mut block_caches = Vec::new();
        let mut talsg_caches = Vec::new();

        if self.n_loops > 1 && self.blocks.len() == 1 {
            for step in 0..self.n_loops {
                let (delta, bc) = self.blocks[0].forward_delta(&h, seq_len);
                block_caches.push(bc);
                if !self.talsg_gates.is_empty() {
                    let (h_next, tc) = self.talsg_gates[step].forward(&h, &h0, &delta, seq_len);
                    talsg_caches.push(tc);
                    h = h_next;
                } else {
                    for i in 0..h.len() {
                        h[i] += delta[i];
                    }
                }
            }
        } else {
            for b in &self.blocks {
                let (delta, bc) = b.forward_delta(&h, seq_len);
                block_caches.push(bc);
                for i in 0..h.len() {
                    h[i] += delta[i];
                }
            }
        }

        let h_pre_spec = h.clone();
        let (spec_n_out, spec_n_ir, spec_ffn_cache, spec_out) =
            if let (Some(ref sn), Some(ref sb)) = (&self.spec_norm, &self.spec_bank) {
                let (sno, snir) = sn.forward(&h, seq_len);
                let (so, sfc) = sb.forward(&sno, seq_len);
                for t in 0..seq_len {
                    for d in 0..self.d_model {
                        let g = 1.0 / (1.0 + (-self.spec_gate[d]).exp());
                        h[t * self.d_model + d] += g * so[t * self.d_model + d];
                    }
                }
                (sno, snir, Some(sfc), so)
            } else {
                (Vec::new(), Vec::new(), None, Vec::new())
            };

        let h_pre_norm = h.clone();
        let (fn_out, fn_ir) = self.final_norm.forward(&h, seq_len);
        let (logits, head_q, head_s) = self.lm_head.forward(&fn_out, seq_len);

        (
            logits,
            ForwardCache {
                tokens: tokens.to_vec(),
                h0,
                block_caches,
                talsg_caches,
                h_pre_spec,
                spec_n_out,
                spec_n_ir,
                spec_ffn_cache,
                spec_out,
                h_pre_norm,
                fn_out,
                fn_ir,
                head_q,
                head_s,
            },
        )
    }

    pub fn backward(&mut self, dlogits: &[f32], cache: &ForwardCache) {
        let seq_len = cache.tokens.len();
        let dfn = self
            .lm_head
            .backward(&cache.fn_out, dlogits, &cache.head_q, cache.head_s, seq_len);
        let mut dh = self
            .final_norm
            .backward(&cache.h_pre_norm, &cache.fn_ir, &dfn, seq_len);

        if let (Some(ref mut sn), Some(ref mut sb), Some(ref sfc)) =
            (&mut self.spec_norm, &mut self.spec_bank, &cache.spec_ffn_cache)
        {
            let mut dso = vec![0.0f32; seq_len * self.d_model];
            for t in 0..seq_len {
                for d in 0..self.d_model {
                    let idx = t * self.d_model + d;
                    let g = 1.0 / (1.0 + (-self.spec_gate[d]).exp());
                    dso[idx] = dh[idx] * g;
                    self.dspec_gate[d] += dh[idx] * cache.spec_out[idx] * g * (1.0 - g);
                }
            }
            let dsno = sb.backward(&dso, sfc, seq_len);
            let dh_spec = sn.backward(&cache.h_pre_spec, &cache.spec_n_ir, &dsno, seq_len);
            for i in 0..dh.len() {
                dh[i] += dh_spec[i];
            }
        }

        let mut dh0_accum = vec![0.0f32; seq_len * self.d_model];
        if self.n_loops > 1 && self.blocks.len() == 1 {
            for step in (0..self.n_loops).rev() {
                if !self.talsg_gates.is_empty() {
                    let (dh_prev, dh0_step, ddelta) =
                        self.talsg_gates[step].backward(&dh, &cache.talsg_caches[step], seq_len);
                    for i in 0..dh0_accum.len() {
                        dh0_accum[i] += dh0_step[i];
                    }
                    let dx_block =
                        self.blocks[0].backward_delta(&ddelta, &cache.block_caches[step], seq_len);
                    for i in 0..dh.len() {
                        dh[i] = dh_prev[i] + dx_block[i];
                    }
                } else {
                    let dx_block =
                        self.blocks[0].backward_delta(&dh, &cache.block_caches[step], seq_len);
                    for i in 0..dh.len() {
                        dh[i] += dx_block[i];
                    }
                }
            }
        } else {
            for (idx, b) in self.blocks.iter_mut().enumerate().rev() {
                let dx_block = b.backward_delta(&dh, &cache.block_caches[idx], seq_len);
                for i in 0..dh.len() {
                    dh[i] += dx_block[i];
                }
            }
        }

        for i in 0..dh.len() {
            dh[i] += dh0_accum[i];
        }

        for (t, &tok) in cache.tokens.iter().enumerate() {
            let tid = tok.min(VOCAB_SIZE - 1);
            let dst = &mut self.demb[tid * self.d_model..(tid + 1) * self.d_model];
            let src = &dh[t * self.d_model..(t + 1) * self.d_model];
            for d in 0..self.d_model {
                dst[d] += src[d];
            }
        }
    }

    /// Compute cross-entropy loss & dlogits over target positions (optionally weighting answer tokens higher)
    pub fn loss_and_grad(
        logits: &[f32],
        targets: &[usize],
        loss_start: usize,
    ) -> (f32, Vec<f32>, usize) {
        let seq_len = targets.len();
        let mut dlogits = vec![0.0f32; seq_len * VOCAB_SIZE];
        let mut total_loss = 0.0f32;
        let mut count = 0usize;

        for t in loss_start..seq_len {
            let tgt = targets[t].min(VOCAB_SIZE - 1);
            let row = &logits[t * VOCAB_SIZE..(t + 1) * VOCAB_SIZE];
            let mut max_v = f32::NEG_INFINITY;
            for &v in row {
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum_e = 0.0f32;
            let mut probs = [0.0f32; VOCAB_SIZE];
            for i in 0..VOCAB_SIZE {
                let e = (row[i] - max_v).exp();
                probs[i] = e;
                sum_e += e;
            }
            let inv_s = 1.0 / sum_e.max(1e-12);
            for i in 0..VOCAB_SIZE {
                probs[i] *= inv_s;
            }
            total_loss -= probs[tgt].max(1e-12).ln();
            let drow = &mut dlogits[t * VOCAB_SIZE..(t + 1) * VOCAB_SIZE];
            for i in 0..VOCAB_SIZE {
                drow[i] = probs[i];
            }
            drow[tgt] -= 1.0;
            count += 1;
        }
        if count > 0 {
            let inv_c = 1.0 / count as f32;
            for v in &mut dlogits {
                *v *= inv_c;
            }
            (total_loss * inv_c, dlogits, count)
        } else {
            (0.0, dlogits, 0)
        }
    }

    /// Collect mutable references to all BitLinear layers (for probing, surgery, RI-TSL, packing)
    pub fn bitlinear_layers_mut(&mut self) -> Vec<(&'static str, &mut BitLinear)> {
        let mut out = Vec::new();
        for b in &mut self.blocks {
            out.push(("attn.wq", &mut b.attn.wq));
            out.push(("attn.wk", &mut b.attn.wk));
            out.push(("attn.wv", &mut b.attn.wv));
            out.push(("attn.wo", &mut b.attn.wo));
            if let Some(ref mut f) = b.ffn {
                out.push(("ffn.w_up", &mut f.w_up));
                out.push(("ffn.w_down", &mut f.w_down));
            }
            if let Some(ref mut m) = b.moe {
                for e in &mut m.experts {
                    out.push(("moe.w_up", &mut e.w_up));
                    out.push(("moe.w_down", &mut e.w_down));
                }
            }
        }
        if let Some(ref mut sb) = self.spec_bank {
            out.push(("spec.w_up", &mut sb.w_up));
            out.push(("spec.w_down", &mut sb.w_down));
        }
        out.push(("lm_head", &mut self.lm_head));
        out
    }

    pub fn pack_all_ternary(&self) -> Vec<PackedTernary> {
        let mut out = Vec::new();
        for b in &self.blocks {
            out.push(b.attn.wq.pack());
            out.push(b.attn.wk.pack());
            out.push(b.attn.wv.pack());
            out.push(b.attn.wo.pack());
            if let Some(ref f) = b.ffn {
                out.push(f.w_up.pack());
                out.push(f.w_down.pack());
            }
            if let Some(ref m) = b.moe {
                for e in &m.experts {
                    out.push(e.w_up.pack());
                    out.push(e.w_down.pack());
                }
            }
        }
        if let Some(ref sb) = self.spec_bank {
            out.push(sb.w_up.pack());
            out.push(sb.w_down.pack());
        }
        out.push(self.lm_head.pack());
        out
    }

    /// Greedy or temperature-sampled autoregressive generation from prompt tokens.
    pub fn generate(&self, prompt_tokens: &[usize], max_new: usize, temp: f32, rng: &mut Rng) -> Vec<usize> {
        let mut seq = prompt_tokens.to_vec();
        for _ in 0..max_new {
            let (logits, _) = self.forward(&seq);
            let last = &logits[(seq.len() - 1) * VOCAB_SIZE..seq.len() * VOCAB_SIZE];
            let next_tok = if temp <= 1e-4 {
                let mut best_i = 0;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &v) in last.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                best_i
            } else {
                let mut max_v = f32::NEG_INFINITY;
                for &v in last {
                    if v > max_v {
                        max_v = v;
                    }
                }
                let mut probs = [0.0f32; VOCAB_SIZE];
                let mut sum_e = 0.0f32;
                for i in 0..VOCAB_SIZE {
                    let e = ((last[i] - max_v) / temp).exp();
                    probs[i] = e;
                    sum_e += e;
                }
                let r = rng.next_f32() * sum_e;
                let mut acc = 0.0f32;
                let mut chosen = 0;
                for i in 0..VOCAB_SIZE {
                    acc += probs[i];
                    if acc >= r {
                        chosen = i;
                        break;
                    }
                }
                chosen
            };
            seq.push(next_tok);
            if next_tok == crate::benchmark::EOS_ID || next_tok == b';' as usize {
                break;
            }
        }
        seq[prompt_tokens.len()..].to_vec()
    }
}

/// Optimizer state matching a TernaryModel
pub struct ModelOptimizer {
    pub kind: OptimKind,
    pub step: usize,
    pub states: Vec<ParamState>,
}

impl ModelOptimizer {
    pub fn new(model: &TernaryModel, kind: OptimKind) -> Self {
        let mut states = Vec::new();
        states.push(ParamState::new(model.emb.len()));
        for b in &model.blocks {
            states.push(ParamState::new(b.norm1.g.len()));
            states.push(ParamState::new(b.attn.wq.w.len()));
            states.push(ParamState::new(b.attn.wk.w.len()));
            states.push(ParamState::new(b.attn.wv.w.len()));
            states.push(ParamState::new(b.attn.wo.w.len()));
            if let Some(ref cv) = b.conv {
                states.push(ParamState::new(cv.w.len()));
            }
            states.push(ParamState::new(b.norm2.g.len()));
            if let Some(ref f) = b.ffn {
                states.push(ParamState::new(f.w_up.w.len()));
                states.push(ParamState::new(f.w_down.w.len()));
            }
            if let Some(ref m) = b.moe {
                states.push(ParamState::new(m.router_w.len()));
                for e in &m.experts {
                    states.push(ParamState::new(e.w_up.w.len()));
                    states.push(ParamState::new(e.w_down.w.len()));
                }
            }
        }
        for g in &model.talsg_gates {
            states.push(ParamState::new(g.u.len()));
            states.push(ParamState::new(g.v.len()));
            states.push(ParamState::new(g.alpha.len()));
        }
        if let Some(ref sn) = model.spec_norm {
            states.push(ParamState::new(sn.g.len()));
        }
        if let Some(ref sb) = model.spec_bank {
            states.push(ParamState::new(sb.w_up.w.len()));
            states.push(ParamState::new(sb.w_down.w.len()));
            states.push(ParamState::new(model.spec_gate.len()));
        }
        states.push(ParamState::new(model.final_norm.g.len()));
        states.push(ParamState::new(model.lm_head.w.len()));
        Self {
            kind,
            step: 0,
            states,
        }
    }

    pub fn update(&mut self, model: &mut TernaryModel, lr: f32, wd: f32, max_grad_norm: f32) -> usize {
        self.step += 1;
        // Compute global gradient norm for clipping
        let mut norm2 = 0.0f32;
        norm2 += model.demb.iter().map(|v| v * v).sum::<f32>();
        for b in &model.blocks {
            norm2 += b.norm1.dg.iter().map(|v| v * v).sum::<f32>();
            norm2 += b.attn.wq.dw.iter().map(|v| v * v).sum::<f32>();
            norm2 += b.attn.wk.dw.iter().map(|v| v * v).sum::<f32>();
            norm2 += b.attn.wv.dw.iter().map(|v| v * v).sum::<f32>();
            norm2 += b.attn.wo.dw.iter().map(|v| v * v).sum::<f32>();
            if let Some(ref cv) = b.conv {
                norm2 += cv.dw.iter().map(|v| v * v).sum::<f32>();
            }
            norm2 += b.norm2.dg.iter().map(|v| v * v).sum::<f32>();
            if let Some(ref f) = b.ffn {
                norm2 += f.w_up.dw.iter().map(|v| v * v).sum::<f32>();
                norm2 += f.w_down.dw.iter().map(|v| v * v).sum::<f32>();
            }
            if let Some(ref m) = b.moe {
                norm2 += m.router_dw.iter().map(|v| v * v).sum::<f32>();
                for e in &m.experts {
                    norm2 += e.w_up.dw.iter().map(|v| v * v).sum::<f32>();
                    norm2 += e.w_down.dw.iter().map(|v| v * v).sum::<f32>();
                }
            }
        }
        for g in &model.talsg_gates {
            norm2 += g.du.iter().map(|v| v * v).sum::<f32>();
            norm2 += g.dv.iter().map(|v| v * v).sum::<f32>();
            norm2 += g.dalpha.iter().map(|v| v * v).sum::<f32>();
        }
        if let Some(ref sn) = model.spec_norm {
            norm2 += sn.dg.iter().map(|v| v * v).sum::<f32>();
        }
        if let Some(ref sb) = model.spec_bank {
            norm2 += sb.w_up.dw.iter().map(|v| v * v).sum::<f32>();
            norm2 += sb.w_down.dw.iter().map(|v| v * v).sum::<f32>();
            norm2 += model.dspec_gate.iter().map(|v| v * v).sum::<f32>();
        }
        norm2 += model.final_norm.dg.iter().map(|v| v * v).sum::<f32>();
        norm2 += model.lm_head.dw.iter().map(|v| v * v).sum::<f32>();

        let norm = norm2.sqrt();
        let gs = if norm > max_grad_norm {
            max_grad_norm / norm
        } else {
            1.0
        };

        let mut idx = 0usize;
        let st = self.step;
        let kind = self.kind;

        let step_2d = |bl: &mut BitLinear, state: &mut ParamState| {
            match kind {
                OptimKind::AdamW => adamw_step(&mut bl.w, &bl.dw, Some(&bl.locked), state, lr, wd, st, gs),
                OptimKind::Muon => muon_step_2d(
                    &mut bl.w,
                    &bl.dw,
                    Some(&bl.locked),
                    state,
                    bl.out_dim,
                    bl.in_dim,
                    lr,
                    wd,
                    gs,
                ),
            }
        };

        adamw_step(&mut model.emb, &model.demb, None, &mut self.states[idx], lr, 0.0, st, gs);
        idx += 1;

        let mut revived_total = 0usize;
        for b in &mut model.blocks {
            adamw_step(&mut b.norm1.g, &b.norm1.dg, None, &mut self.states[idx], lr, 0.0, st, gs);
            idx += 1;
            step_2d(&mut b.attn.wq, &mut self.states[idx]); idx += 1;
            step_2d(&mut b.attn.wk, &mut self.states[idx]); idx += 1;
            step_2d(&mut b.attn.wv, &mut self.states[idx]); idx += 1;
            step_2d(&mut b.attn.wo, &mut self.states[idx]); idx += 1;
            if let Some(ref mut cv) = b.conv {
                adamw_step(&mut cv.w, &cv.dw, Some(&cv.locked), &mut self.states[idx], lr, wd, st, gs);
                idx += 1;
            }
            adamw_step(&mut b.norm2.g, &b.norm2.dg, None, &mut self.states[idx], lr, 0.0, st, gs);
            idx += 1;
            if let Some(ref mut f) = b.ffn {
                step_2d(&mut f.w_up, &mut self.states[idx]); idx += 1;
                step_2d(&mut f.w_down, &mut self.states[idx]); idx += 1;
                if model.use_dzr && st % 10 == 0 {
                    revived_total += apply_dead_zone_revival(
                        &mut f.w_up.w,
                        &f.w_up.dw,
                        &f.w_up.locked,
                        &f.neuron_active_ema,
                        f.d_model,
                        0.35,
                    );
                }
            }
            if let Some(ref mut m) = b.moe {
                adamw_step(&mut m.router_w, &m.router_dw, None, &mut self.states[idx], lr, 0.0, st, gs);
                idx += 1;
                for e in &mut m.experts {
                    step_2d(&mut e.w_up, &mut self.states[idx]); idx += 1;
                    step_2d(&mut e.w_down, &mut self.states[idx]); idx += 1;
                }
            }
        }
        for g in &mut model.talsg_gates {
            adamw_step(&mut g.u, &g.du, None, &mut self.states[idx], lr * 1.5, 0.0, st, gs); idx += 1;
            adamw_step(&mut g.v, &g.dv, None, &mut self.states[idx], lr * 1.5, 0.0, st, gs); idx += 1;
            adamw_step(&mut g.alpha, &g.dalpha, None, &mut self.states[idx], lr * 1.5, 0.0, st, gs); idx += 1;
        }
        if let Some(ref mut sn) = model.spec_norm {
            adamw_step(&mut sn.g, &sn.dg, None, &mut self.states[idx], lr, 0.0, st, gs); idx += 1;
        }
        if let Some(ref mut sb) = model.spec_bank {
            step_2d(&mut sb.w_up, &mut self.states[idx]); idx += 1;
            step_2d(&mut sb.w_down, &mut self.states[idx]); idx += 1;
            adamw_step(&mut model.spec_gate, &model.dspec_gate, None, &mut self.states[idx], lr * 2.0, 0.0, st, gs); idx += 1;
        }
        adamw_step(&mut model.final_norm.g, &model.final_norm.dg, None, &mut self.states[idx], lr, 0.0, st, gs);
        idx += 1;
        adamw_step(&mut model.lm_head.w, &model.lm_head.dw, Some(&model.lm_head.locked), &mut self.states[idx], lr, wd, st, gs);
        revived_total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ce_loss_f64(logits: &[f32], targets: &[usize]) -> f64 {
        let mut total = 0.0f64;
        for (t, &tgt) in targets.iter().enumerate() {
            let row = &logits[t * VOCAB_SIZE..(t + 1) * VOCAB_SIZE];
            let max_v = row.iter().cloned().fold(f64::NEG_INFINITY, |a, b| a.max(b as f64));
            let sum_e: f64 = row.iter().map(|&v| ((v as f64) - max_v).exp()).sum();
            let log_p = (row[tgt] as f64) - max_v - sum_e.ln();
            total -= log_p;
        }
        total / (targets.len() as f64)
    }

    fn vec_rel_l2(ana: &[f32], num: &[f32]) -> f64 {
        let mut diff2 = 0.0f64;
        let mut norm2 = 0.0f64;
        for (&a, &b) in ana.iter().zip(num.iter()) {
            let d = (a as f64) - (b as f64);
            diff2 += d * d;
            norm2 += (a as f64) * (a as f64) + (b as f64) * (b as f64);
        }
        diff2.sqrt() / (0.5 * norm2).sqrt().max(1e-12)
    }

    #[test]
    fn test_all_7_architectures_param_budget() {
        for arch in ArchKind::all() {
            let m = TernaryModel::new(arch, 7);
            let p = m.param_count();
            assert!(
                p >= 2_350_000 && p <= 2_550_000,
                "Arch {} param count {} outside [2.35M, 2.55M]",
                arch.name(),
                p
            );
        }
    }

    #[test]
    fn test_full_model_end_to_end_embedding_finite_diff() {
        let tokens = vec![1usize, 65, 66, 67, 68];
        let targets = vec![65usize, 66, 67, 68, 2];
        let eps = 2e-3f32;

        for arch in ArchKind::all() {
            let mut m = TernaryModel::new_tiny(arch, 99);
            for v in &mut m.emb { *v *= 5.0; }
            m.zero_grad();
            let (logits, cache) = m.forward(&tokens);
            let (_, dlogits, _) = TernaryModel::loss_and_grad(&logits, &targets, 0);
            m.backward(&dlogits, &cache);

            let mut ana = Vec::new();
            let mut num = Vec::new();
            for &tok in &[1usize, 65, 67] {
                for d in 0..m.d_model {
                    let idx = tok * m.d_model + d;
                    let orig = m.emb[idx];
                    let ep = orig + eps;
                    let em = orig - eps;
                    let h = (ep as f64) - (em as f64);
                    m.emb[idx] = ep;
                    let (lp_log, _) = m.forward(&tokens);
                    let lp = ce_loss_f64(&lp_log, &targets);
                    m.emb[idx] = em;
                    let (lm_log, _) = m.forward(&tokens);
                    let lm = ce_loss_f64(&lm_log, &targets);
                    m.emb[idx] = orig;
                    ana.push(m.demb[idx]);
                    num.push(((lp - lm) / h) as f32);
                }
            }
            let err = vec_rel_l2(&ana, &num);
            println!("End-to-end {:22} emb grad rel_l2 = {:.2e}", arch.name(), err);
            assert!(err < 1e-4, "End-to-end {} rel_l2 = {:.2e}", arch.name(), err);
        }
    }
}
