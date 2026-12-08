use crate::benchmark::VOCAB_SIZE;
use crate::kernels::{PackedTernary, PackedTernary5};
use crate::layers::{
    AttnCache, BirkhoffMHC2, BirkhoffMHC2Cache, BitLinear, CausalAttention, CausalTernaryConv1d,
    FfnCache, Mamba2Cache, MoeCache, RMSNorm, ReLU2FFN, SparseMoE, SwiGLUCache, TalsgCache,
    TalsgGate, TernaryMamba2SSD, TernarySwiGLUFFN,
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
    TernaryMamba2,
    TernaryApexV4,
    ApexMHC,
    ApexSSM3to1,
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
            ArchKind::TernaryMamba2 => "TernaryMamba2",
            ArchKind::TernaryApexV4 => "TernaryApexV4",
            ArchKind::ApexMHC => "ApexMHC",
            ArchKind::ApexSSM3to1 => "ApexSSM3to1",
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
            "TernaryMamba2" => Some(ArchKind::TernaryMamba2),
            "TernaryApexV4" => Some(ArchKind::TernaryApexV4),
            "ApexMHC" => Some(ArchKind::ApexMHC),
            "ApexSSM3to1" => Some(ArchKind::ApexSSM3to1),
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
    pub attn: Option<CausalAttention>,
    pub mamba2: Option<TernaryMamba2SSD>,
    pub conv: Option<CausalTernaryConv1d>,
    pub post_norm1: Option<RMSNorm>,
    pub norm2: RMSNorm,
    pub ffn: Option<ReLU2FFN>,
    pub swiglu: Option<TernarySwiGLUFFN>,
    pub moe: Option<SparseMoE>,
    pub post_norm2: Option<RMSNorm>,
}

pub struct BlockCache {
    pub x_in: Vec<f32>,
    pub n1_out: Vec<f32>,
    pub n1_ir: Vec<f32>,
    pub attn_cache: Option<AttnCache>,
    pub mamba2_cache: Option<Mamba2Cache>,
    pub conv_q: Option<(Vec<i8>, f32)>,
    pub h_mid: Vec<f32>,
    pub n2_out: Vec<f32>,
    pub sub1_pre_pn: Vec<f32>,
    pub pn1_ir: Vec<f32>,
    pub n2_ir: Vec<f32>,
    pub ffn_cache: Option<FfnCache>,
    pub swiglu_cache: Option<SwiGLUCache>,
    pub moe_cache: Option<MoeCache>,
    pub sub2_pre_pn: Vec<f32>,
    pub pn2_ir: Vec<f32>,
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
            attn: Some(CausalAttention::new(d_model, n_heads, rng)),
            mamba2: None,
            conv: if use_conv {
                Some(CausalTernaryConv1d::new(d_model, 4, rng))
            } else {
                None
            },
            post_norm1: None,
            norm2: RMSNorm::new(d_model),
            ffn: if !use_moe {
                Some(ReLU2FFN::new(d_model, d_ff, rng))
            } else {
                None
            },
            swiglu: None,
            moe: if use_moe {
                Some(SparseMoE::new(d_model, d_ff, 4, rng))
            } else {
                None
            },
            post_norm2: None,
        }
    }


    pub fn new_apex_v4(
        d_model: usize,
        d_inner: usize,
        n_heads: usize,
        d_state: usize,
        _k_size: usize,
        d_ff_swiglu: usize,
        rng: &mut Rng,
    ) -> Self {
        Self {
            norm1: RMSNorm::new(d_model),
            attn: None,
            mamba2: Some(TernaryMamba2SSD::new(d_model, d_inner, n_heads, d_state, rng)),
            conv: None,
            post_norm1: Some(RMSNorm::new(d_model)),
            norm2: RMSNorm::new(d_model),
            ffn: None,
            swiglu: Some(TernarySwiGLUFFN::new(d_model, d_ff_swiglu, rng)),
            moe: None,
            post_norm2: Some(RMSNorm::new(d_model)),
        }
    }


    pub fn new_apex_attn_conv(
        d_model: usize,
        n_heads: usize,
        k_size: usize,
        d_ff_swiglu: usize,
        rng: &mut Rng,
    ) -> Self {
        Self {
            norm1: RMSNorm::new(d_model),
            attn: Some(CausalAttention::new(d_model, n_heads, rng)),
            mamba2: None,
            conv: Some(CausalTernaryConv1d::new(d_model, k_size, rng)),
            post_norm1: Some(RMSNorm::new(d_model)),
            norm2: RMSNorm::new(d_model),
            ffn: None,
            swiglu: Some(TernarySwiGLUFFN::new(d_model, d_ff_swiglu, rng)),
            moe: None,
            post_norm2: Some(RMSNorm::new(d_model)),
        }
    }

    pub fn new_mamba2(
        d_model: usize,
        d_inner: usize,
        n_heads: usize,
        d_state: usize,
        d_ff: usize,
        rng: &mut Rng,
    ) -> Self {
        Self {
            norm1: RMSNorm::new(d_model),
            attn: None,
            mamba2: Some(TernaryMamba2SSD::new(d_model, d_inner, n_heads, d_state, rng)),
            conv: None,
            post_norm1: None,
            norm2: RMSNorm::new(d_model),
            ffn: Some(ReLU2FFN::new(d_model, d_ff, rng)),
            swiglu: None,
            moe: None,
            post_norm2: None,
        }
    }

    pub fn param_count(&self) -> usize {
        let mut c = self.norm1.dim + self.norm2.dim;
        if let Some(ref attn) = self.attn {
            c += attn.param_count();
        }
        if let Some(ref m2) = self.mamba2 {
            c += m2.param_count();
        }
        if let Some(ref cv) = self.conv {
            c += cv.param_count();
        }
        if let Some(ref pn1) = self.post_norm1 { c += pn1.dim; }
        if let Some(ref f) = self.ffn {
            c += f.param_count();
        }
        if let Some(ref sw) = self.swiglu { c += sw.param_count(); }
        if let Some(ref pn2) = self.post_norm2 { c += pn2.dim; }
        if let Some(ref m) = self.moe {
            c += m.param_count();
        }
        c
    }

    pub fn zero_grad(&mut self) {
        self.norm1.zero_grad();
        if let Some(ref mut attn) = self.attn {
            attn.zero_grad();
        }
        if let Some(ref mut m2) = self.mamba2 {
            m2.zero_grad();
        }
        if let Some(ref mut cv) = self.conv {
            cv.zero_grad();
        }
        self.norm2.zero_grad();
        if let Some(ref mut pn1) = self.post_norm1 { pn1.zero_grad(); }
        if let Some(ref mut f) = self.ffn {
            f.zero_grad();
        }
        if let Some(ref mut sw) = self.swiglu { sw.zero_grad(); }
        if let Some(ref mut pn2) = self.post_norm2 { pn2.zero_grad(); }
        if let Some(ref mut m) = self.moe {
            m.zero_grad();
        }
    }

    /// Computes block delta: delta(x) = Mixer(+Conv)(norm1(x)) + FFN/MoE(norm2(x + Mixer(+Conv)))
    /// Returns (output_delta, cache) so caller can apply either standard residual or TALSG gate!
    pub fn forward_delta(&self, x: &[f32], seq_len: usize) -> (Vec<f32>, BlockCache) {
        let (n1_out, n1_ir) = self.norm1.forward(x, seq_len);
        let (mut sub1, attn_cache, mamba2_cache) = if let Some(ref attn) = self.attn {
            let (ao, ac) = attn.forward(&n1_out, seq_len);
            (ao, Some(ac), None)
        } else if let Some(ref m2) = self.mamba2 {
            let (mo, mc) = m2.forward(&n1_out, seq_len);
            (mo, None, Some(mc))
        } else {
            unreachable!()
        };
        let conv_q = if let Some(ref cv) = self.conv {
            let (cv_out, q, sc) = cv.forward(&n1_out, seq_len);
            for i in 0..sub1.len() {
                sub1[i] += cv_out[i];
            }
            Some((q, sc))
        } else {
            None
        };

        let (sub1_final, sub1_pre_pn, pn1_ir) = if let Some(ref pn1) = self.post_norm1 {
            let (y, ir) = pn1.forward(&sub1, seq_len);
            (y, sub1, ir)
        } else {
            (sub1, Vec::new(), Vec::new())
        };

        let mut h_mid = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            h_mid[i] = x[i] + sub1_final[i];
        }

        let (n2_out, n2_ir) = self.norm2.forward(&h_mid, seq_len);
        let (sub2_raw, ffn_cache, swiglu_cache, moe_cache) = if let Some(ref f) = self.ffn {
            let (fo, fc) = f.forward(&n2_out, seq_len);
            (fo, Some(fc), None, None)
        } else if let Some(ref sw) = self.swiglu {
            let (so, sc) = sw.forward(&n2_out, seq_len);
            (so, None, Some(sc), None)
        } else if let Some(ref m) = self.moe {
            let (mo, mc) = m.forward(&n2_out, seq_len);
            (mo, None, None, Some(mc))
        } else {
            unreachable!()
        };

        let (sub2_final, sub2_pre_pn, pn2_ir) = if let Some(ref pn2) = self.post_norm2 {
            let (y, ir) = pn2.forward(&sub2_raw, seq_len);
            (y, sub2_raw, ir)
        } else {
            (sub2_raw, Vec::new(), Vec::new())
        };

        let mut delta = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            delta[i] = sub1_final[i] + sub2_final[i];
        }

        (
            delta,
            BlockCache {
                x_in: x.to_vec(),
                n1_out,
                n1_ir,
                attn_cache,
                mamba2_cache,
                conv_q,
                sub1_pre_pn,
                pn1_ir,
                h_mid,
                n2_out,
                n2_ir,
                ffn_cache,
                swiglu_cache,
                moe_cache,
                sub2_pre_pn,
                pn2_ir,
            },
        )
    }

    pub fn backward_delta(&mut self, d_delta: &[f32], cache: &BlockCache, seq_len: usize) -> Vec<f32> {
        // delta = sub1 + sub2, h_mid = x + sub1, sub2 = ffn(norm2(h_mid))
        let dsub2_raw = if let Some(ref mut pn2) = self.post_norm2 {
            pn2.backward(&cache.sub2_pre_pn, &cache.pn2_ir, d_delta, seq_len)
        } else {
            d_delta.to_vec()
        };

        let dn2 = if let (Some(ref mut f), Some(ref fc)) = (&mut self.ffn, &cache.ffn_cache) {
            f.backward(&dsub2_raw, fc, seq_len)
        } else if let (Some(ref mut sw), Some(ref sc)) = (&mut self.swiglu, &cache.swiglu_cache) {
            sw.backward(&dsub2_raw, sc, seq_len)
        } else if let (Some(ref mut m), Some(ref mc)) = (&mut self.moe, &cache.moe_cache) {
            m.backward(&dsub2_raw, mc, seq_len)
        } else {
            unreachable!()
        };

        let dh_mid = self.norm2.backward(&cache.h_mid, &cache.n2_ir, &dn2, seq_len);

        let mut dsub1_final = vec![0.0f32; d_delta.len()];
        for i in 0..dsub1_final.len() {
            dsub1_final[i] = d_delta[i] + dh_mid[i];
        }
        let dsub1 = if let Some(ref mut pn1) = self.post_norm1 {
            pn1.backward(&cache.sub1_pre_pn, &cache.pn1_ir, &dsub1_final, seq_len)
        } else {
            dsub1_final
        };

        let mut dn1 = if let (Some(ref mut attn), Some(ref ac)) = (&mut self.attn, &cache.attn_cache) {
            attn.backward(&dsub1, ac, seq_len)
        } else if let (Some(ref mut m2), Some(ref mc)) = (&mut self.mamba2, &cache.mamba2_cache) {
            m2.backward(&dsub1, mc, seq_len)
        } else {
            unreachable!()
        };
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
    pub mhc_gates: Vec<BirkhoffMHC2>,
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
    pub mhc_caches: Vec<BirkhoffMHC2Cache>,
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
        if arch == ArchKind::TernaryMamba2 {
            return Self::build_mamba2(arch, 160, 224, 4, 8, 3, 332, true, &mut rng);
        }
        if arch == ArchKind::TernaryApexV4 {
            return Self::build_apex_v4(160, 224, 4, 8, 4, 3, 220, true, &mut rng);
        }
        if arch == ArchKind::ApexMHC {
            return Self::build_apex_mhc(160, 224, 4, 8, 4, 3, 220, true, &mut rng);
        }
        if arch == ArchKind::ApexSSM3to1 {
            return Self::build_apex_ssm3to1(160, 224, 4, 8, 4, 232, true, &mut rng);
        }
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
                ArchKind::TernaryMamba2 | ArchKind::TernaryApexV4 | ArchKind::ApexMHC | ArchKind::ApexSSM3to1 => unreachable!(),
            };
        Self::build_with_dims(
            arch, d_model, n_heads, n_blocks, n_loops, d_ff, use_conv, use_moe, use_talsg, use_dzr,
            spec_dff, &mut rng,
        )
    }

    /// Compact micro-config for ultra-fast finite-difference gradient unit testing
    pub fn new_tiny(arch: ArchKind, seed: u64) -> Self {
        let mut rng = Rng::from_seed(seed);
        if arch == ArchKind::TernaryMamba2 {
            return Self::build_mamba2(arch, 8, 12, 3, 4, 1, 12, false, &mut rng);
        }
        if arch == ArchKind::TernaryApexV4 {
            return Self::build_apex_v4(8, 12, 3, 4, 4, 1, 8, false, &mut rng);
        }
        if arch == ArchKind::ApexMHC {
            return Self::build_apex_mhc(8, 12, 3, 4, 4, 2, 8, false, &mut rng);
        }
        if arch == ArchKind::ApexSSM3to1 {
            return Self::build_apex_ssm3to1(8, 12, 4, 4, 4, 8, false, &mut rng);
        }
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
            ArchKind::TernaryMamba2 | ArchKind::TernaryApexV4 | ArchKind::ApexMHC | ArchKind::ApexSSM3to1 => unreachable!(),
        };
        Self::build_with_dims(arch, 8, 2, 1, n_loops, 12, use_conv, use_moe, use_talsg, false, spec_dff, &mut rng)
    }

    #[allow(clippy::too_many_arguments)]

    #[allow(clippy::too_many_arguments)]
    fn build_apex_v4(
        d_model: usize,
        d_inner: usize,
        n_heads: usize,
        d_state: usize,
        _k_size: usize,
        n_blocks: usize,
        d_ff_swiglu: usize,
        use_dzr: bool,
        rng: &mut Rng,
    ) -> Self {
        let emb_std = 0.05f32;
        let emb: Vec<f32> = (0..VOCAB_SIZE * d_model)
            .map(|_| rng.next_normal() * emb_std)
            .collect();
        let blocks = (0..n_blocks)
            .map(|_| TransformerBlock::new_apex_v4(d_model, d_inner, n_heads, d_state, _k_size, d_ff_swiglu, rng))
            .collect();
        Self {
            arch: ArchKind::TernaryApexV4,
            d_model,
            n_heads,
            n_loops: 1,
            use_dzr,
            demb: vec![0.0; emb.len()],
            emb,
            blocks,
            talsg_gates: Vec::new(),
            mhc_gates: Vec::new(),
            spec_norm: None,
            spec_bank: None,
            spec_gate: Vec::new(),
            dspec_gate: Vec::new(),
            final_norm: RMSNorm::new(d_model),
            lm_head: BitLinear::new(d_model, VOCAB_SIZE, rng),
        }
    }


    #[allow(clippy::too_many_arguments)]
    fn build_apex_mhc(
        d_model: usize,
        d_inner: usize,
        n_heads: usize,
        d_state: usize,
        _k_size: usize,
        n_blocks: usize,
        d_ff_swiglu: usize,
        use_dzr: bool,
        rng: &mut Rng,
    ) -> Self {
        let emb_std = 0.05f32;
        let emb: Vec<f32> = (0..VOCAB_SIZE * d_model)
            .map(|_| rng.next_normal() * emb_std)
            .collect();
        let blocks = (0..n_blocks)
            .map(|_| TransformerBlock::new_apex_v4(d_model, d_inner, n_heads, d_state, _k_size, d_ff_swiglu, rng))
            .collect();
        let mhc_gates = (0..n_blocks)
            .map(|bi| BirkhoffMHC2::new(d_model, bi))
            .collect();
        Self {
            arch: ArchKind::ApexMHC,
            d_model,
            n_heads,
            n_loops: 1,
            use_dzr,
            demb: vec![0.0; emb.len()],
            emb,
            blocks,
            talsg_gates: Vec::new(),
            mhc_gates,
            spec_norm: None,
            spec_bank: None,
            spec_gate: Vec::new(),
            dspec_gate: Vec::new(),
            final_norm: RMSNorm::new(d_model),
            lm_head: BitLinear::new(d_model, VOCAB_SIZE, rng),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_apex_ssm3to1(
        d_model: usize,
        d_inner: usize,
        n_heads: usize,
        d_state: usize,
        k_size: usize,
        d_ff_swiglu: usize,
        use_dzr: bool,
        rng: &mut Rng,
    ) -> Self {
        let emb_std = 0.05f32;
        let emb: Vec<f32> = (0..VOCAB_SIZE * d_model)
            .map(|_| rng.next_normal() * emb_std)
            .collect();
        let blocks = vec![
            TransformerBlock::new_apex_v4(d_model, d_inner, n_heads, d_state, k_size, d_ff_swiglu, rng),
            TransformerBlock::new_apex_v4(d_model, d_inner, n_heads, d_state, k_size, d_ff_swiglu, rng),
            TransformerBlock::new_apex_attn_conv(d_model, n_heads, k_size, d_ff_swiglu, rng),
        ];
        Self {
            arch: ArchKind::ApexSSM3to1,
            d_model,
            n_heads,
            n_loops: 1,
            use_dzr,
            demb: vec![0.0; emb.len()],
            emb,
            blocks,
            talsg_gates: Vec::new(),
            mhc_gates: Vec::new(),
            spec_norm: None,
            spec_bank: None,
            spec_gate: Vec::new(),
            dspec_gate: Vec::new(),
            final_norm: RMSNorm::new(d_model),
            lm_head: BitLinear::new(d_model, VOCAB_SIZE, rng),
        }
    }

    fn build_mamba2(
        arch: ArchKind,
        d_model: usize,
        d_inner: usize,
        n_heads: usize,
        d_state: usize,
        n_blocks: usize,
        d_ff: usize,
        use_dzr: bool,
        rng: &mut Rng,
    ) -> Self {
        let emb_std = 0.05f32;
        let emb: Vec<f32> = (0..VOCAB_SIZE * d_model)
            .map(|_| rng.next_normal() * emb_std)
            .collect();
        let blocks = (0..n_blocks)
            .map(|_| TransformerBlock::new_mamba2(d_model, d_inner, n_heads, d_state, d_ff, rng))
            .collect();
        Self {
            arch,
            d_model,
            n_heads,
            n_loops: 1,
            use_dzr,
            demb: vec![0.0; emb.len()],
            emb,
            blocks,
            talsg_gates: Vec::new(),
            mhc_gates: Vec::new(),
            spec_norm: None,
            spec_bank: None,
            spec_gate: Vec::new(),
            dspec_gate: Vec::new(),
            final_norm: RMSNorm::new(d_model),
            lm_head: BitLinear::new(d_model, VOCAB_SIZE, rng),
        }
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
            mhc_gates: Vec::new(),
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
        for g in &self.mhc_gates {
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
        for g in &mut self.mhc_gates {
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
        let mut mhc_caches = Vec::new();

        if !self.mhc_gates.is_empty() {
            let mut h_a = h.clone();
            let mut h_b = h;
            for (idx, b) in self.blocks.iter().enumerate() {
                let x_in = self.mhc_gates[idx].forward_pre(&h_a, &h_b, seq_len);
                let (delta, bc) = b.forward_delta(&x_in, seq_len);
                block_caches.push(bc);
                let (ha_next, hb_next, mc) = self.mhc_gates[idx].forward_mix(&h_a, &h_b, &delta, seq_len);
                mhc_caches.push(mc);
                h_a = ha_next;
                h_b = hb_next;
            }
            h = h_a.iter().zip(h_b.iter()).map(|(&a, &b)| 0.5 * (a + b)).collect();
        } else if self.n_loops > 1 && self.blocks.len() == 1 {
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
                mhc_caches,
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
        if !self.mhc_gates.is_empty() {
            let mut dha: Vec<f32> = dh.iter().map(|&v| 0.5 * v).collect();
            let mut dhb: Vec<f32> = dh.iter().map(|&v| 0.5 * v).collect();
            for idx in (0..self.blocks.len()).rev() {
                let (mut dha_prev, mut dhb_prev, d_delta) =
                    self.mhc_gates[idx].backward_mix(&dha, &dhb, &cache.mhc_caches[idx], seq_len);
                let dx_in = self.blocks[idx].backward_delta(&d_delta, &cache.block_caches[idx], seq_len);
                self.mhc_gates[idx].backward_pre(
                    &dx_in,
                    &cache.mhc_caches[idx],
                    seq_len,
                    &mut dha_prev,
                    &mut dhb_prev,
                );
                dha = dha_prev;
                dhb = dhb_prev;
            }
            for i in 0..dh.len() {
                dh[i] = dha[i] + dhb[i];
            }
        } else if self.n_loops > 1 && self.blocks.len() == 1 {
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

    /// Compute cross-entropy loss & dlogits over target positions
    pub fn loss_and_grad(
        logits: &[f32],
        targets: &[usize],
        loss_start: usize,
    ) -> (f32, Vec<f32>, usize) {
        Self::loss_and_grad_softcap(logits, targets, loss_start, 0.0)
    }

    /// Cross-entropy loss & exact analytical dlogits with optional Gemma-2 logit soft-capping:
    ///   y = cap * tanh(x / cap),   dy/dx = 1 - tanh(x / cap)^2
    pub fn loss_and_grad_softcap(
        logits: &[f32],
        targets: &[usize],
        loss_start: usize,
        softcap: f32,
    ) -> (f32, Vec<f32>, usize) {
        let seq_len = targets.len();
        let mut dlogits = vec![0.0f32; seq_len * VOCAB_SIZE];
        let mut total_loss = 0.0f32;
        let mut count = 0usize;
        let use_cap = softcap > 0.0;
        let inv_cap = if use_cap { 1.0 / softcap } else { 0.0 };

        for t in loss_start..seq_len {
            let tgt = targets[t].min(VOCAB_SIZE - 1);
            let row = &logits[t * VOCAB_SIZE..(t + 1) * VOCAB_SIZE];
            let mut capped = [0.0f32; VOCAB_SIZE];
            let mut tanh_vals = [0.0f32; VOCAB_SIZE];
            let mut max_v = f32::NEG_INFINITY;
            if use_cap {
                for i in 0..VOCAB_SIZE {
                    let tv = (row[i] * inv_cap).tanh();
                    let cv = softcap * tv;
                    tanh_vals[i] = tv;
                    capped[i] = cv;
                    if cv > max_v {
                        max_v = cv;
                    }
                }
            } else {
                for i in 0..VOCAB_SIZE {
                    let v = row[i];
                    capped[i] = v;
                    if v > max_v {
                        max_v = v;
                    }
                }
            }
            let mut sum_e = 0.0f32;
            let mut probs = [0.0f32; VOCAB_SIZE];
            for i in 0..VOCAB_SIZE {
                let e = (capped[i] - max_v).exp();
                probs[i] = e;
                sum_e += e;
            }
            let inv_s = 1.0 / sum_e.max(1e-12);
            for i in 0..VOCAB_SIZE {
                probs[i] *= inv_s;
            }
            total_loss -= probs[tgt].max(1e-12).ln();
            let drow = &mut dlogits[t * VOCAB_SIZE..(t + 1) * VOCAB_SIZE];
            if use_cap {
                for i in 0..VOCAB_SIZE {
                    let dy = if i == tgt { probs[i] - 1.0 } else { probs[i] };
                    let tv = tanh_vals[i];
                    drow[i] = dy * (1.0 - tv * tv);
                }
            } else {
                for i in 0..VOCAB_SIZE {
                    drow[i] = probs[i];
                }
                drow[tgt] -= 1.0;
            }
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

    /// Update EMA shadow parameters: self = decay * self + (1 - decay) * src
    pub fn ema_update_from(&mut self, src: &TernaryModel, decay: f32) {
        let one_m = 1.0 - decay;
        let blend = |dst: &mut [f32], s: &[f32]| {
            for (d, &sv) in dst.iter_mut().zip(s.iter()) {
                *d = decay * (*d) + one_m * sv;
            }
        };
        blend(&mut self.emb, &src.emb);
        for (db, sb) in self.blocks.iter_mut().zip(src.blocks.iter()) {
            blend(&mut db.norm1.g, &sb.norm1.g);
            if let (Some(ref mut da), Some(ref sa)) = (&mut db.attn, &sb.attn) {
                blend(&mut da.wq.w, &sa.wq.w); da.wq.surgical_q = None; da.wq.surgical_scale = None;
                blend(&mut da.wk.w, &sa.wk.w); da.wk.surgical_q = None; da.wk.surgical_scale = None;
                blend(&mut da.wv.w, &sa.wv.w); da.wv.surgical_q = None; da.wv.surgical_scale = None;
                blend(&mut da.wo.w, &sa.wo.w); da.wo.surgical_q = None; da.wo.surgical_scale = None;
            }
            if let (Some(ref mut dm), Some(ref sm)) = (&mut db.mamba2, &sb.mamba2) {
                blend(&mut dm.in_proj.w, &sm.in_proj.w); dm.in_proj.surgical_q = None; dm.in_proj.surgical_scale = None;
                blend(&mut dm.conv.w, &sm.conv.w);
                blend(&mut dm.a_log, &sm.a_log);
                blend(&mut dm.dt_bias, &sm.dt_bias);
                blend(&mut dm.d_skip, &sm.d_skip);
                blend(&mut dm.out_norm.g, &sm.out_norm.g);
                blend(&mut dm.out_proj.w, &sm.out_proj.w); dm.out_proj.surgical_q = None; dm.out_proj.surgical_scale = None;
            }
            if let (Some(ref mut dc), Some(ref sc)) = (&mut db.conv, &sb.conv) {
                blend(&mut dc.w, &sc.w);
            }
            if let (Some(ref mut dp), Some(ref sp)) = (&mut db.post_norm1, &sb.post_norm1) {
                blend(&mut dp.g, &sp.g);
            }
            blend(&mut db.norm2.g, &sb.norm2.g);
            if let (Some(ref mut df), Some(ref sf)) = (&mut db.ffn, &sb.ffn) {
                blend(&mut df.w_up.w, &sf.w_up.w); df.w_up.surgical_q = None; df.w_up.surgical_scale = None;
                blend(&mut df.w_down.w, &sf.w_down.w); df.w_down.surgical_q = None; df.w_down.surgical_scale = None;
            }
            if let (Some(ref mut dsw), Some(ref ssw)) = (&mut db.swiglu, &sb.swiglu) {
                blend(&mut dsw.w_gate.w, &ssw.w_gate.w); dsw.w_gate.surgical_q = None; dsw.w_gate.surgical_scale = None;
                blend(&mut dsw.w_up.w, &ssw.w_up.w); dsw.w_up.surgical_q = None; dsw.w_up.surgical_scale = None;
                blend(&mut dsw.w_down.w, &ssw.w_down.w); dsw.w_down.surgical_q = None; dsw.w_down.surgical_scale = None;
            }
            if let (Some(ref mut dp), Some(ref sp)) = (&mut db.post_norm2, &sb.post_norm2) {
                blend(&mut dp.g, &sp.g);
            }
            if let (Some(ref mut dmoe), Some(ref smoe)) = (&mut db.moe, &sb.moe) {
                blend(&mut dmoe.router_w, &smoe.router_w);
                for (de, se) in dmoe.experts.iter_mut().zip(smoe.experts.iter()) {
                    blend(&mut de.w_up.w, &se.w_up.w); de.w_up.surgical_q = None; de.w_up.surgical_scale = None;
                    blend(&mut de.w_down.w, &se.w_down.w); de.w_down.surgical_q = None; de.w_down.surgical_scale = None;
                }
            }
        }
        for (dg, sg) in self.talsg_gates.iter_mut().zip(src.talsg_gates.iter()) {
            blend(&mut dg.u, &sg.u);
            blend(&mut dg.v, &sg.v);
            blend(&mut dg.alpha, &sg.alpha);
        }
        for (dg, sg) in self.mhc_gates.iter_mut().zip(src.mhc_gates.iter()) {
            blend(&mut dg.res_logit, &sg.res_logit);
            blend(&mut dg.pre_logit, &sg.pre_logit);
            blend(&mut dg.post_logit, &sg.post_logit);
        }
        if let (Some(ref mut dsn), Some(ref ssn)) = (&mut self.spec_norm, &src.spec_norm) {
            blend(&mut dsn.g, &ssn.g);
        }
        if let (Some(ref mut dsb), Some(ref ssb)) = (&mut self.spec_bank, &src.spec_bank) {
            blend(&mut dsb.w_up.w, &ssb.w_up.w); dsb.w_up.surgical_q = None; dsb.w_up.surgical_scale = None;
            blend(&mut dsb.w_down.w, &ssb.w_down.w); dsb.w_down.surgical_q = None; dsb.w_down.surgical_scale = None;
            blend(&mut self.spec_gate, &src.spec_gate);
        }
        blend(&mut self.final_norm.g, &src.final_norm.g);
        blend(&mut self.lm_head.w, &src.lm_head.w);
        self.lm_head.surgical_q = None;
        self.lm_head.surgical_scale = None;
    }

    /// Flatten all parameter gradients into a single contiguous Vec<f32> (for A-GEM null-space projection)
    pub fn collect_grad_vec(&self) -> Vec<f32> {
        let mut g = Vec::with_capacity(self.param_count());
        g.extend_from_slice(&self.demb);
        for b in &self.blocks {
            g.extend_from_slice(&b.norm1.dg);
            if let Some(ref attn) = b.attn {
                g.extend_from_slice(&attn.wq.dw);
                g.extend_from_slice(&attn.wk.dw);
                g.extend_from_slice(&attn.wv.dw);
                g.extend_from_slice(&attn.wo.dw);
            }
            if let Some(ref m2) = b.mamba2 {
                g.extend_from_slice(&m2.in_proj.dw);
                g.extend_from_slice(&m2.conv.dw);
                g.extend_from_slice(&m2.da_log);
                g.extend_from_slice(&m2.ddt_bias);
                g.extend_from_slice(&m2.dd_skip);
                g.extend_from_slice(&m2.out_norm.dg);
                g.extend_from_slice(&m2.out_proj.dw);
            }
            if let Some(ref cv) = b.conv {
                g.extend_from_slice(&cv.dw);
            }
            if let Some(ref pn1) = b.post_norm1 {
                g.extend_from_slice(&pn1.dg);
            }
            g.extend_from_slice(&b.norm2.dg);
            if let Some(ref f) = b.ffn {
                g.extend_from_slice(&f.w_up.dw);
                g.extend_from_slice(&f.w_down.dw);
            }
            if let Some(ref sw) = b.swiglu {
                g.extend_from_slice(&sw.w_gate.dw);
                g.extend_from_slice(&sw.w_up.dw);
                g.extend_from_slice(&sw.w_down.dw);
            }
            if let Some(ref pn2) = b.post_norm2 {
                g.extend_from_slice(&pn2.dg);
            }
            if let Some(ref m) = b.moe {
                g.extend_from_slice(&m.router_dw);
                for e in &m.experts {
                    g.extend_from_slice(&e.w_up.dw);
                    g.extend_from_slice(&e.w_down.dw);
                }
            }
        }
        for tg in &self.talsg_gates {
            g.extend_from_slice(&tg.du);
            g.extend_from_slice(&tg.dv);
            g.extend_from_slice(&tg.dalpha);
        }
        for mg in &self.mhc_gates {
            g.extend_from_slice(&mg.dres_logit);
            g.extend_from_slice(&mg.dpre_logit);
            g.extend_from_slice(&mg.dpost_logit);
        }
        if let Some(ref sn) = self.spec_norm {
            g.extend_from_slice(&sn.dg);
        }
        if let Some(ref sb) = self.spec_bank {
            g.extend_from_slice(&sb.w_up.dw);
            g.extend_from_slice(&sb.w_down.dw);
            g.extend_from_slice(&self.dspec_gate);
        }
        g.extend_from_slice(&self.final_norm.dg);
        g.extend_from_slice(&self.lm_head.dw);
        g
    }

    /// A-GEM Orthogonal Null-Space Projection:
    /// If <g, g_ref> < 0, project g <- g - (<g, g_ref> / <g_ref, g_ref>) * g_ref so <g_proj, g_ref> = 0.
    pub fn project_grad_agem(&mut self, g_ref: &[f32]) -> bool {
        let g_cur = self.collect_grad_vec();
        if g_cur.len() != g_ref.len() || g_ref.is_empty() {
            return false;
        }
        let mut dot = 0.0f64;
        let mut ref_norm2 = 0.0f64;
        for (&gc, &gr) in g_cur.iter().zip(g_ref.iter()) {
            dot += (gc as f64) * (gr as f64);
            ref_norm2 += (gr as f64) * (gr as f64);
        }
        if dot >= 0.0 || ref_norm2 <= 1e-18 {
            return false;
        }
        let coeff = (dot / ref_norm2) as f32;
        let mut off = 0usize;
        let mut sub_slice = |dst: &mut [f32]| {
            let n = dst.len();
            let r = &g_ref[off..off + n];
            for (d, &rv) in dst.iter_mut().zip(r.iter()) {
                *d -= coeff * rv;
            }
            off += n;
        };
        sub_slice(&mut self.demb);
        for b in &mut self.blocks {
            sub_slice(&mut b.norm1.dg);
            if let Some(ref mut attn) = b.attn {
                sub_slice(&mut attn.wq.dw);
                sub_slice(&mut attn.wk.dw);
                sub_slice(&mut attn.wv.dw);
                sub_slice(&mut attn.wo.dw);
            }
            if let Some(ref mut m2) = b.mamba2 {
                sub_slice(&mut m2.in_proj.dw);
                sub_slice(&mut m2.conv.dw);
                sub_slice(&mut m2.da_log);
                sub_slice(&mut m2.ddt_bias);
                sub_slice(&mut m2.dd_skip);
                sub_slice(&mut m2.out_norm.dg);
                sub_slice(&mut m2.out_proj.dw);
            }
            if let Some(ref mut cv) = b.conv {
                sub_slice(&mut cv.dw);
            }
            if let Some(ref mut pn1) = b.post_norm1 {
                sub_slice(&mut pn1.dg);
            }
            sub_slice(&mut b.norm2.dg);
            if let Some(ref mut f) = b.ffn {
                sub_slice(&mut f.w_up.dw);
                sub_slice(&mut f.w_down.dw);
            }
            if let Some(ref mut sw) = b.swiglu {
                sub_slice(&mut sw.w_gate.dw);
                sub_slice(&mut sw.w_up.dw);
                sub_slice(&mut sw.w_down.dw);
            }
            if let Some(ref mut pn2) = b.post_norm2 {
                sub_slice(&mut pn2.dg);
            }
            if let Some(ref mut m) = b.moe {
                sub_slice(&mut m.router_dw);
                for e in &mut m.experts {
                    sub_slice(&mut e.w_up.dw);
                    sub_slice(&mut e.w_down.dw);
                }
            }
        }
        for tg in &mut self.talsg_gates {
            sub_slice(&mut tg.du);
            sub_slice(&mut tg.dv);
            sub_slice(&mut tg.dalpha);
        }
        for mg in &mut self.mhc_gates {
            sub_slice(&mut mg.dres_logit);
            sub_slice(&mut mg.dpre_logit);
            sub_slice(&mut mg.dpost_logit);
        }
        if let Some(ref mut sn) = self.spec_norm {
            sub_slice(&mut sn.dg);
        }
        if let Some(ref mut sb) = self.spec_bank {
            sub_slice(&mut sb.w_up.dw);
            sub_slice(&mut sb.w_down.dw);
            sub_slice(&mut self.dspec_gate);
        }
        sub_slice(&mut self.final_norm.dg);
        sub_slice(&mut self.lm_head.dw);
        debug_assert_eq!(off, g_ref.len());
        true
    }

    /// Collect mutable references to all BitLinear layers (for probing, surgery, RI-TSL, packing)
    pub fn bitlinear_layers_mut(&mut self) -> Vec<(&'static str, &mut BitLinear)> {
        let mut out = Vec::new();
        for b in &mut self.blocks {
            if let Some(ref mut attn) = b.attn {
                out.push(("attn.wq", &mut attn.wq));
                out.push(("attn.wk", &mut attn.wk));
                out.push(("attn.wv", &mut attn.wv));
                out.push(("attn.wo", &mut attn.wo));
            }
            if let Some(ref mut m2) = b.mamba2 {
                out.push(("mamba2.in_proj", &mut m2.in_proj));
                out.push(("mamba2.out_proj", &mut m2.out_proj));
            }
            if let Some(ref mut f) = b.ffn {
                out.push(("ffn.w_up", &mut f.w_up));
                out.push(("ffn.w_down", &mut f.w_down));
            }
            if let Some(ref mut sw) = b.swiglu {
                out.push(("swiglu.w_gate", &mut sw.w_gate));
                out.push(("swiglu.w_up", &mut sw.w_up));
                out.push(("swiglu.w_down", &mut sw.w_down));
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

    /// Collect mutable references to all CausalTernaryConv1d layers (Mamba-2 k=4 short-conv & block conv)
    pub fn conv_layers_mut(&mut self) -> Vec<(&'static str, &mut CausalTernaryConv1d)> {
        let mut out = Vec::new();
        for b in &mut self.blocks {
            if let Some(ref mut m2) = b.mamba2 {
                out.push(("mamba2.conv", &mut m2.conv));
            }
            if let Some(ref mut cv) = b.conv {
                out.push(("block.conv", cv));
            }
        }
        out
    }

    pub fn pack_all_ternary(&self) -> Vec<PackedTernary> {
        let mut out = Vec::new();
        for b in &self.blocks {
            if let Some(ref attn) = b.attn {
                out.push(attn.wq.pack());
                out.push(attn.wk.pack());
                out.push(attn.wv.pack());
                out.push(attn.wo.pack());
            }
            if let Some(ref m2) = b.mamba2 {
                out.push(m2.in_proj.pack());
                out.push(m2.out_proj.pack());
            }
            if let Some(ref f) = b.ffn {
                out.push(f.w_up.pack());
                out.push(f.w_down.pack());
            }
            if let Some(ref sw) = b.swiglu {
                out.push(sw.w_gate.pack());
                out.push(sw.w_up.pack());
                out.push(sw.w_down.pack());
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

    pub fn pack_all_ternary5(&self) -> Vec<PackedTernary5> {
        let mut out = Vec::new();
        for b in &self.blocks {
            if let Some(ref attn) = b.attn {
                out.push(attn.wq.pack5());
                out.push(attn.wk.pack5());
                out.push(attn.wv.pack5());
                out.push(attn.wo.pack5());
            }
            if let Some(ref m2) = b.mamba2 {
                out.push(m2.in_proj.pack5());
                out.push(m2.out_proj.pack5());
            }
            if let Some(ref f) = b.ffn {
                out.push(f.w_up.pack5());
                out.push(f.w_down.pack5());
            }
            if let Some(ref sw) = b.swiglu {
                out.push(sw.w_gate.pack5());
                out.push(sw.w_up.pack5());
                out.push(sw.w_down.pack5());
            }
            if let Some(ref m) = b.moe {
                for e in &m.experts {
                    out.push(e.w_up.pack5());
                    out.push(e.w_down.pack5());
                }
            }
        }
        if let Some(ref sb) = self.spec_bank {
            out.push(sb.w_up.pack5());
            out.push(sb.w_down.pack5());
        }
        out.push(self.lm_head.pack5());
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

    /// Greedy (temp <= 1e-4) or deterministic temperature + top-p (nucleus) sampling
    /// returning `(generated_tokens, sum_logprob, mean_logprob)` under the model's
    /// true un-tempered log-softmax distribution.
    /// When `temp <= 1e-4`, produces bit-exact identical tokens to `generate(..., 0.0, ...)`.
    pub fn generate_with_logprob(
        &self,
        prompt_tokens: &[usize],
        max_new: usize,
        temp: f32,
        top_p: f32,
        rng: &mut Rng,
    ) -> (Vec<usize>, f64, f64) {
        let mut seq = prompt_tokens.to_vec();
        let mut sum_logprob = 0.0f64;
        for _ in 0..max_new {
            let (logits, _) = self.forward(&seq);
            let last = &logits[(seq.len() - 1) * VOCAB_SIZE..seq.len() * VOCAB_SIZE];
            let mut max_v = f32::NEG_INFINITY;
            for &v in last {
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum_true_e = 0.0f64;
            for &v in last {
                sum_true_e += ((v - max_v) as f64).exp();
            }
            let log_z_true = sum_true_e.ln();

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
                let mut probs = [0.0f32; VOCAB_SIZE];
                let mut sum_e = 0.0f32;
                for i in 0..VOCAB_SIZE {
                    let e = ((last[i] - max_v) / temp).exp();
                    probs[i] = e;
                    sum_e += e;
                }
                if top_p > 0.0 && top_p < 1.0 && sum_e > 0.0 {
                    let inv_sum = 1.0 / sum_e;
                    let mut idx_probs: [(usize, f32); VOCAB_SIZE] = [(0, 0.0); VOCAB_SIZE];
                    for i in 0..VOCAB_SIZE {
                        idx_probs[i] = (i, probs[i] * inv_sum);
                    }
                    idx_probs.sort_by(|a, b| {
                        b.1.partial_cmp(&a.1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    let mut cum = 0.0f32;
                    let mut keep = 0usize;
                    for &(_, p) in &idx_probs {
                        cum += p;
                        keep += 1;
                        if cum >= top_p {
                            break;
                        }
                    }
                    let keep = keep.max(1);
                    let r = rng.next_f32() * cum;
                    let mut acc = 0.0f32;
                    let mut chosen = idx_probs[0].0;
                    for &(tok, p) in &idx_probs[..keep] {
                        acc += p;
                        if acc >= r {
                            chosen = tok;
                            break;
                        }
                    }
                    chosen
                } else {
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
                }
            };

            let tok_logprob = ((last[next_tok] - max_v) as f64) - log_z_true;
            sum_logprob += tok_logprob;
            seq.push(next_tok);
            if next_tok == crate::benchmark::EOS_ID || next_tok == b';' as usize {
                break;
            }
        }
        let gen = seq[prompt_tokens.len()..].to_vec();
        let mean_logprob = if gen.is_empty() {
            -100.0
        } else {
            sum_logprob / (gen.len() as f64)
        };
        (gen, sum_logprob, mean_logprob)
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
            if let Some(ref attn) = b.attn {
                states.push(ParamState::new(attn.wq.w.len()));
                states.push(ParamState::new(attn.wk.w.len()));
                states.push(ParamState::new(attn.wv.w.len()));
                states.push(ParamState::new(attn.wo.w.len()));
            }
            if let Some(ref m2) = b.mamba2 {
                states.push(ParamState::new(m2.in_proj.w.len()));
                states.push(ParamState::new(m2.conv.w.len()));
                states.push(ParamState::new(m2.a_log.len()));
                states.push(ParamState::new(m2.dt_bias.len()));
                states.push(ParamState::new(m2.d_skip.len()));
                states.push(ParamState::new(m2.out_norm.g.len()));
                states.push(ParamState::new(m2.out_proj.w.len()));
            }
            if let Some(ref cv) = b.conv {
                states.push(ParamState::new(cv.w.len()));
            }
            if let Some(ref pn1) = b.post_norm1 { states.push(ParamState::new(pn1.g.len())); }
            states.push(ParamState::new(b.norm2.g.len()));
            if let Some(ref f) = b.ffn {
                states.push(ParamState::new(f.w_up.w.len()));
                states.push(ParamState::new(f.w_down.w.len()));
            }
            if let Some(ref sw) = b.swiglu {
                states.push(ParamState::new(sw.w_gate.w.len()));
                states.push(ParamState::new(sw.w_up.w.len()));
                states.push(ParamState::new(sw.w_down.w.len()));
            }
            if let Some(ref pn2) = b.post_norm2 { states.push(ParamState::new(pn2.g.len())); }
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
        for g in &model.mhc_gates {
            states.push(ParamState::new(g.res_logit.len()));
            states.push(ParamState::new(g.pre_logit.len()));
            states.push(ParamState::new(g.post_logit.len()));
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
            if let Some(ref attn) = b.attn {
                norm2 += attn.wq.dw.iter().map(|v| v * v).sum::<f32>();
                norm2 += attn.wk.dw.iter().map(|v| v * v).sum::<f32>();
                norm2 += attn.wv.dw.iter().map(|v| v * v).sum::<f32>();
                norm2 += attn.wo.dw.iter().map(|v| v * v).sum::<f32>();
            }
            if let Some(ref m2) = b.mamba2 {
                norm2 += m2.in_proj.dw.iter().map(|v| v * v).sum::<f32>();
                norm2 += m2.conv.dw.iter().map(|v| v * v).sum::<f32>();
                norm2 += m2.da_log.iter().map(|v| v * v).sum::<f32>();
                norm2 += m2.ddt_bias.iter().map(|v| v * v).sum::<f32>();
                norm2 += m2.dd_skip.iter().map(|v| v * v).sum::<f32>();
                norm2 += m2.out_norm.dg.iter().map(|v| v * v).sum::<f32>();
                norm2 += m2.out_proj.dw.iter().map(|v| v * v).sum::<f32>();
            }
            if let Some(ref cv) = b.conv {
                norm2 += cv.dw.iter().map(|v| v * v).sum::<f32>();
            }
            if let Some(ref pn1) = b.post_norm1 { norm2 += pn1.dg.iter().map(|v| v * v).sum::<f32>(); }
            norm2 += b.norm2.dg.iter().map(|v| v * v).sum::<f32>();
            if let Some(ref f) = b.ffn {
                norm2 += f.w_up.dw.iter().map(|v| v * v).sum::<f32>();
                norm2 += f.w_down.dw.iter().map(|v| v * v).sum::<f32>();
            }
            if let Some(ref sw) = b.swiglu {
                norm2 += sw.w_gate.dw.iter().map(|v| v * v).sum::<f32>();
                norm2 += sw.w_up.dw.iter().map(|v| v * v).sum::<f32>();
                norm2 += sw.w_down.dw.iter().map(|v| v * v).sum::<f32>();
            }
            if let Some(ref pn2) = b.post_norm2 { norm2 += pn2.dg.iter().map(|v| v * v).sum::<f32>(); }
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
        for g in &model.mhc_gates {
            norm2 += g.dres_logit.iter().map(|v| v * v).sum::<f32>();
            norm2 += g.dpre_logit.iter().map(|v| v * v).sum::<f32>();
            norm2 += g.dpost_logit.iter().map(|v| v * v).sum::<f32>();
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
            if let Some(ref mut attn) = b.attn {
                step_2d(&mut attn.wq, &mut self.states[idx]); idx += 1;
                step_2d(&mut attn.wk, &mut self.states[idx]); idx += 1;
                step_2d(&mut attn.wv, &mut self.states[idx]); idx += 1;
                step_2d(&mut attn.wo, &mut self.states[idx]); idx += 1;
            }
            if let Some(ref mut m2) = b.mamba2 {
                step_2d(&mut m2.in_proj, &mut self.states[idx]); idx += 1;
                adamw_step(&mut m2.conv.w, &m2.conv.dw, Some(&m2.conv.locked), &mut self.states[idx], lr, wd, st, gs); idx += 1;
                adamw_step(&mut m2.a_log, &m2.da_log, None, &mut self.states[idx], lr, 0.0, st, gs); idx += 1;
                adamw_step(&mut m2.dt_bias, &m2.ddt_bias, None, &mut self.states[idx], lr, 0.0, st, gs); idx += 1;
                adamw_step(&mut m2.d_skip, &m2.dd_skip, None, &mut self.states[idx], lr, 0.0, st, gs); idx += 1;
                adamw_step(&mut m2.out_norm.g, &m2.out_norm.dg, None, &mut self.states[idx], lr, 0.0, st, gs); idx += 1;
                step_2d(&mut m2.out_proj, &mut self.states[idx]); idx += 1;
            }
            if let Some(ref mut cv) = b.conv {
                adamw_step(&mut cv.w, &cv.dw, Some(&cv.locked), &mut self.states[idx], lr, wd, st, gs);
                idx += 1;
            }
            if let Some(ref mut pn1) = b.post_norm1 {
                adamw_step(&mut pn1.g, &pn1.dg, None, &mut self.states[idx], lr, 0.0, st, gs);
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
            if let Some(ref mut sw) = b.swiglu {
                step_2d(&mut sw.w_gate, &mut self.states[idx]); idx += 1;
                step_2d(&mut sw.w_up, &mut self.states[idx]); idx += 1;
                step_2d(&mut sw.w_down, &mut self.states[idx]); idx += 1;
                if model.use_dzr && st % 10 == 0 {
                    revived_total += apply_dead_zone_revival(
                        &mut sw.w_gate.w,
                        &sw.w_gate.dw,
                        &sw.w_gate.locked,
                        &sw.neuron_active_ema,
                        sw.d_model,
                        0.35,
                    );
                }
            }
            if let Some(ref mut pn2) = b.post_norm2 {
                adamw_step(&mut pn2.g, &pn2.dg, None, &mut self.states[idx], lr, 0.0, st, gs);
                idx += 1;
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
        for g in &mut model.mhc_gates {
            adamw_step(&mut g.res_logit, &g.dres_logit, None, &mut self.states[idx], lr, 0.0, st, gs); idx += 1;
            adamw_step(&mut g.pre_logit, &g.dpre_logit, None, &mut self.states[idx], lr, 0.0, st, gs); idx += 1;
            adamw_step(&mut g.post_logit, &g.dpost_logit, None, &mut self.states[idx], lr, 0.0, st, gs); idx += 1;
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

    #[test]
    fn test_ternary_mamba2_param_budget_and_end_to_end_grad() {
        let m_full = TernaryModel::new(ArchKind::TernaryMamba2, 7);
        let p = m_full.param_count();
        let target = 719_712usize;
        let lo = (target as f64 * 0.95) as usize;
        let hi = (target as f64 * 1.05) as usize;
        println!("TernaryMamba2 param count = {} (target ~{}, range [{}, {}])", p, target, lo, hi);
        assert!(p >= lo && p <= hi, "TernaryMamba2 params {} outside +/-5% of {}", p, target);

        let tokens = vec![1usize, 65, 66, 67, 68];
        let targets = vec![65usize, 66, 67, 68, 2];
        let eps = 2e-3f32;
        let mut m = TernaryModel::new_tiny(ArchKind::TernaryMamba2, 99);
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
        println!("End-to-end TernaryMamba2 emb grad rel_l2 = {:.2e}", err);
        assert!(err < 1e-4, "End-to-end TernaryMamba2 rel_l2 = {:.2e}", err);
    }

    #[test]
    fn test_ternary_apex_v4_param_budget_and_end_to_end_grad() {
        let m_full = TernaryModel::new(ArchKind::TernaryApexV4, 7);
        let p = m_full.param_count();
        println!("TernaryApexV4 param count = {} (target ~720K)", p);
        assert!(p >= 683_000 && p <= 756_000, "TernaryApexV4 params {} out of budget", p);

        let tokens = vec![1usize, 65, 66, 67, 68];
        let targets = vec![65usize, 66, 67, 68, 2];
        let eps = 2e-3f32;
        let mut m = TernaryModel::new_tiny(ArchKind::TernaryApexV4, 99);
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
                let (ep, em) = (orig + eps, orig - eps);
                let h = (ep as f64) - (em as f64);
                m.emb[idx] = ep;
                let lp = ce_loss_f64(&m.forward(&tokens).0, &targets);
                m.emb[idx] = em;
                let lm = ce_loss_f64(&m.forward(&tokens).0, &targets);
                m.emb[idx] = orig;
                ana.push(m.demb[idx]);
                num.push(((lp - lm) / h) as f32);
            }
        }
        let err = vec_rel_l2(&ana, &num);
        println!("End-to-end TernaryApexV4 emb grad rel_l2 = {:.2e}", err);
        assert!(err < 1e-4, "TernaryApexV4 emb grad rel_l2 = {:.2e}", err);
    }

    #[test]
    fn test_apex_mhc_param_budget_and_end_to_end_grad() {
        let m_full = TernaryModel::new(ArchKind::ApexMHC, 7);
        let p = m_full.param_count();
        let target = 719_204usize;
        let lo = (target as f64 * 0.95) as usize;
        let hi = (target as f64 * 1.05) as usize;
        println!("ApexMHC param count = {} (target ~{}, range [{}, {}])", p, target, lo, hi);
        assert!(p >= lo && p <= hi, "ApexMHC params {} outside +/-5% of {}", p, target);

        let tokens = vec![1usize, 65, 66, 67, 68];
        let targets = vec![65usize, 66, 67, 68, 2];
        let eps = 2e-3f32;
        let mut m = TernaryModel::new_tiny(ArchKind::ApexMHC, 99);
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
                let (ep, em) = (orig + eps, orig - eps);
                let h = (ep as f64) - (em as f64);
                m.emb[idx] = ep;
                let lp = ce_loss_f64(&m.forward(&tokens).0, &targets);
                m.emb[idx] = em;
                let lm = ce_loss_f64(&m.forward(&tokens).0, &targets);
                m.emb[idx] = orig;
                ana.push(m.demb[idx]);
                num.push(((lp - lm) / h) as f32);
            }
        }
        let err_emb = vec_rel_l2(&ana, &num);

        // 4th-order central finite diff on mhc_gates[1] (res_logit, pre_logit, post_logit)
        let eps_m = 4e-2f32;
        let mut ana_mhc = Vec::new();
        let mut num_mhc = Vec::new();
        for d in 0..m.d_model {
            for kind in 0..3 {
                let (orig, ana_g) = match kind {
                    0 => (m.mhc_gates[1].res_logit[d], m.mhc_gates[1].dres_logit[d]),
                    1 => (m.mhc_gates[1].pre_logit[d], m.mhc_gates[1].dpre_logit[d]),
                    _ => (m.mhc_gates[1].post_logit[d], m.mhc_gates[1].dpost_logit[d]),
                };
                let p1 = orig + eps_m; let m1 = orig - eps_m;
                let p2 = orig + 2.0 * eps_m; let m2 = orig - 2.0 * eps_m;
                let h = ((p1 as f64) - (m1 as f64)) * 0.5;
                let mut eval_at = |val: f32| -> f64 {
                    match kind {
                        0 => m.mhc_gates[1].res_logit[d] = val,
                        1 => m.mhc_gates[1].pre_logit[d] = val,
                        _ => m.mhc_gates[1].post_logit[d] = val,
                    }
                    ce_loss_f64(&m.forward(&tokens).0, &targets)
                };
                let f_m2 = eval_at(m2);
                let f_m1 = eval_at(m1);
                let f_p1 = eval_at(p1);
                let f_p2 = eval_at(p2);
                let _ = eval_at(orig);
                ana_mhc.push(ana_g);
                num_mhc.push(((f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)) as f32);
            }
        }
        let err_mhc = vec_rel_l2(&ana_mhc, &num_mhc);
        println!("End-to-end ApexMHC grad rel_l2: emb={:.2e} mhc_gates={:.2e}", err_emb, err_mhc);
        assert!(err_emb < 1e-4, "ApexMHC emb grad rel_l2 = {:.2e}", err_emb);
        assert!(err_mhc < 1e-4, "ApexMHC mhc_gates grad rel_l2 = {:.2e}", err_mhc);
    }

    #[test]
    fn test_apex_ssm3to1_param_budget_and_end_to_end_grad() {
        let m_full = TernaryModel::new(ArchKind::ApexSSM3to1, 7);
        let p = m_full.param_count();
        let target = 719_204usize;
        let lo = (target as f64 * 0.95) as usize;
        let hi = (target as f64 * 1.05) as usize;
        println!("ApexSSM3to1 param count = {} (target ~{}, range [{}, {}])", p, target, lo, hi);
        assert!(p >= lo && p <= hi, "ApexSSM3to1 params {} outside +/-5% of {}", p, target);

        let tokens = vec![1usize, 65, 66, 67, 68];
        let targets = vec![65usize, 66, 67, 68, 2];
        let eps = 8e-4f32;
        let mut m = TernaryModel::new_tiny(ArchKind::ApexSSM3to1, 99);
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
                let p1 = orig + eps; let m1 = orig - eps;
                let p2 = orig + 2.0 * eps; let m2 = orig - 2.0 * eps;
                let h = ((p1 as f64) - (m1 as f64)) * 0.5;
                m.emb[idx] = m2; let f_m2 = ce_loss_f64(&m.forward(&tokens).0, &targets);
                m.emb[idx] = m1; let f_m1 = ce_loss_f64(&m.forward(&tokens).0, &targets);
                m.emb[idx] = p1; let f_p1 = ce_loss_f64(&m.forward(&tokens).0, &targets);
                m.emb[idx] = p2; let f_p2 = ce_loss_f64(&m.forward(&tokens).0, &targets);
                m.emb[idx] = orig;
                ana.push(m.demb[idx]);
                num.push(((f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)) as f32);
            }
        }
        let err = vec_rel_l2(&ana, &num);
        println!("End-to-end ApexSSM3to1 emb grad rel_l2 = {:.2e}", err);
        assert!(err < 1e-4, "ApexSSM3to1 emb grad rel_l2 = {:.2e}", err);
    }

    #[test]
    fn test_logit_softcap_finite_diff() {
        // 1. Direct logit soft-cap CE finite-difference grad check (cap = 30.0)
        let cap = 30.0f32;
        let seq_len = 3usize;
        let targets = vec![65usize, 66, 2];
        let mut rng = Rng::from_seed(20261208);
        let mut logits: Vec<f32> = (0..seq_len * VOCAB_SIZE)
            .map(|_| rng.next_normal() * 18.0) // wide logits so tanh curvature is strongly exercised
            .collect();

        let ce_softcap_f64 = |lg: &[f32]| -> f64 {
            let mut tot = 0.0f64;
            for t in 0..seq_len {
                let row = &lg[t * VOCAB_SIZE..(t + 1) * VOCAB_SIZE];
                let mut capped = [0.0f64; VOCAB_SIZE];
                let mut mx = f64::NEG_INFINITY;
                for i in 0..VOCAB_SIZE {
                    let c = (cap as f64) * ((row[i] as f64) / (cap as f64)).tanh();
                    capped[i] = c;
                    if c > mx { mx = c; }
                }
                let mut s = 0.0f64;
                for i in 0..VOCAB_SIZE { s += (capped[i] - mx).exp(); }
                tot += mx + s.ln() - capped[targets[t]];
            }
            tot / (seq_len as f64)
        };

        let (_, dlogits, _) = TernaryModel::loss_and_grad_softcap(&logits, &targets, 0, cap);
        let eps = 5e-3f32;
        let mut ana = Vec::new();
        let mut num = Vec::new();
        for t in 0..seq_len {
            for &i in &[0usize, 2, 17, 65, 66, 95] {
                let idx = t * VOCAB_SIZE + i;
                let orig = logits[idx];
                let p1 = orig + eps; let m1 = orig - eps;
                let p2 = orig + 2.0 * eps; let m2 = orig - 2.0 * eps;
                let h = ((p1 as f64) - (m1 as f64)) * 0.5;
                logits[idx] = m2; let f_m2 = ce_softcap_f64(&logits);
                logits[idx] = m1; let f_m1 = ce_softcap_f64(&logits);
                logits[idx] = p1; let f_p1 = ce_softcap_f64(&logits);
                logits[idx] = p2; let f_p2 = ce_softcap_f64(&logits);
                logits[idx] = orig;
                ana.push(dlogits[idx]);
                num.push(((f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)) as f32);
            }
        }
        let err_direct = vec_rel_l2(&ana, &num);

        // 2. End-to-end ApexMHC + softcap=30.0 embedding finite-difference grad check
        let tokens = vec![1usize, 65, 66, 67, 68];
        let targets2 = vec![65usize, 66, 67, 68, 2];
        let mut m = TernaryModel::new_tiny(ArchKind::ApexMHC, 123);
        for v in &mut m.emb { *v *= 5.0; }
        m.zero_grad();
        let (lg2, cache2) = m.forward(&tokens);
        let (_, dlg2, _) = TernaryModel::loss_and_grad_softcap(&lg2, &targets2, 0, cap);
        m.backward(&dlg2, &cache2);

        let ce_e2e_f64 = |lg: &[f32]| -> f64 {
            let mut tot = 0.0f64;
            for t in 0..targets2.len() {
                let row = &lg[t * VOCAB_SIZE..(t + 1) * VOCAB_SIZE];
                let mut capped = [0.0f64; VOCAB_SIZE];
                let mut mx = f64::NEG_INFINITY;
                for i in 0..VOCAB_SIZE {
                    let c = (cap as f64) * ((row[i] as f64) / (cap as f64)).tanh();
                    capped[i] = c;
                    if c > mx { mx = c; }
                }
                let mut s = 0.0f64;
                for i in 0..VOCAB_SIZE { s += (capped[i] - mx).exp(); }
                tot += mx + s.ln() - capped[targets2[t]];
            }
            tot / (targets2.len() as f64)
        };
        let mut ana_e2e = Vec::new();
        let mut num_e2e = Vec::new();
        let eps2 = 2e-3f32;
        for &tok in &[1usize, 65, 67] {
            for d in 0..m.d_model {
                let idx = tok * m.d_model + d;
                let orig = m.emb[idx];
                let p1 = orig + eps2; let m1 = orig - eps2;
                let p2 = orig + 2.0 * eps2; let m2 = orig - 2.0 * eps2;
                let h = ((p1 as f64) - (m1 as f64)) * 0.5;
                m.emb[idx] = m2; let f_m2 = ce_e2e_f64(&m.forward(&tokens).0);
                m.emb[idx] = m1; let f_m1 = ce_e2e_f64(&m.forward(&tokens).0);
                m.emb[idx] = p1; let f_p1 = ce_e2e_f64(&m.forward(&tokens).0);
                m.emb[idx] = p2; let f_p2 = ce_e2e_f64(&m.forward(&tokens).0);
                m.emb[idx] = orig;
                ana_e2e.push(m.demb[idx]);
                num_e2e.push(((f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)) as f32);
            }
        }
        let err_e2e = vec_rel_l2(&ana_e2e, &num_e2e);
        println!("Gemma-2 softcap=30.0 grad rel_l2: direct={:.2e} apex_mhc_e2e={:.2e}", err_direct, err_e2e);
        assert!(err_direct < 1e-4, "softcap direct grad rel_l2 = {:.2e}", err_direct);
        assert!(err_e2e < 1e-4, "softcap ApexMHC e2e grad rel_l2 = {:.2e}", err_e2e);
    }

    #[test]
    fn test_ema_shadow_and_agem_projection_apex_mhc() {
        let mut m = TernaryModel::new_tiny(ArchKind::ApexMHC, 42);
        let mut shadow = m.clone();
        let orig_e0 = m.emb[0];
        m.emb[0] = orig_e0 + 2.0;
        shadow.ema_update_from(&m, 0.995);
        let expected = 0.995 * orig_e0 + 0.005 * (orig_e0 + 2.0);
        assert!((shadow.emb[0] - expected).abs() < 1e-6, "EMA mismatch");

        // A-GEM orthogonal projection test on ApexMHC
        let tokens = vec![1usize, 65, 66, 67];
        let targets = vec![65usize, 66, 67, 2];
        m.zero_grad();
        let (lg, cache) = m.forward(&tokens);
        let (_, dlg, _) = TernaryModel::loss_and_grad(&lg, &targets, 0);
        m.backward(&dlg, &cache);
        let g_orig = m.collect_grad_vec();
        // Reference grad opposing g_orig
        let g_ref: Vec<f32> = g_orig.iter().enumerate().map(|(i, &v)| if i % 2 == 0 { -v } else { 0.5 * v }).collect();
        let dot_before: f64 = g_orig.iter().zip(g_ref.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        assert!(dot_before < 0.0, "expected opposing reference gradient");
        let projected = m.project_grad_agem(&g_ref);
        assert!(projected, "A-GEM should project opposing gradient");
        let g_after = m.collect_grad_vec();
        let dot_after: f64 = g_after.iter().zip(g_ref.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        assert!(dot_after.abs() < 1e-4, "A-GEM orthogonal dot should be ~0, got {:.2e}", dot_after);
    }
}
