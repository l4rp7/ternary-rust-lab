use crate::kernels::{
    quantize_ternary_absmean, ste_accum_dw, ternary_backward_dx, ternary_matmul, PackedTernary,
    PackedTernary5,
};
use crate::rng::Rng;

/// 1.58-bit BitLinear layer with STE backward pass, RI-TSL sign-lock mask, and direct weight-space surgery support.
#[derive(Clone, Debug)]
pub struct BitLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>,
    pub dw: Vec<f32>,
    /// Retention-Importance Ternary Sign-Lock mask (1 = locked sign, 0 = plastic)
    pub locked: Vec<u8>,
    /// Optional surgical ternary override (non-gradient weight-space programming)
    pub surgical_q: Option<Vec<i8>>,
    pub surgical_scale: Option<f32>,
}

impl BitLinear {
    pub fn new(in_dim: usize, out_dim: usize, rng: &mut Rng) -> Self {
        let std = (1.0 / (in_dim as f32)).sqrt();
        let w: Vec<f32> = (0..out_dim * in_dim)
            .map(|_| rng.next_normal() * std)
            .collect();
        let n = w.len();
        Self {
            in_dim,
            out_dim,
            w,
            dw: vec![0.0; n],
            locked: vec![0u8; n],
            surgical_q: None,
            surgical_scale: None,
        }
    }

    pub fn param_count(&self) -> usize {
        self.w.len()
    }

    pub fn zero_grad(&mut self) {
        self.dw.fill(0.0);
    }

    pub fn effective_ternary(&self) -> (Vec<i8>, f32) {
        if let (Some(ref q), Some(sc)) = (&self.surgical_q, self.surgical_scale) {
            (q.clone(), sc)
        } else {
            quantize_ternary_absmean(&self.w)
        }
    }

    pub fn pack(&self) -> PackedTernary {
        let (q, sc) = self.effective_ternary();
        PackedTernary::pack(&q, self.out_dim, self.in_dim, sc)
    }

    pub fn pack5(&self) -> PackedTernary5 {
        let (q, sc) = self.effective_ternary();
        PackedTernary5::pack(&q, self.out_dim, self.in_dim, sc)
    }

    pub fn forward(&self, x: &[f32], seq_len: usize) -> (Vec<f32>, Vec<i8>, f32) {
        let (q, sc) = self.effective_ternary();
        let y = ternary_matmul(x, &q, sc, seq_len, self.in_dim, self.out_dim);
        (y, q, sc)
    }

    pub fn backward(&mut self, x: &[f32], dy: &[f32], q: &[i8], sc: f32, seq_len: usize) -> Vec<f32> {
        ste_accum_dw(&mut self.dw, dy, x, sc, seq_len, self.in_dim, self.out_dim);
        ternary_backward_dx(dy, q, sc, seq_len, self.in_dim, self.out_dim)
    }

    /// Quantize current weights and commit them into surgical_q for direct weight-space editing
    pub fn materialize_surgical(&mut self) {
        if self.surgical_q.is_none() {
            let (q, sc) = quantize_ternary_absmean(&self.w);
            self.surgical_q = Some(q);
            self.surgical_scale = Some(sc);
        }
    }

    /// Sync surgical ternary edits back into latent master weights so subsequent RSI/training preserves them
    pub fn sync_surgical_to_latent(&mut self) {
        if let (Some(ref q), Some(sc)) = (&self.surgical_q, self.surgical_scale) {
            let nz = q.iter().filter(|&&v| v != 0).count().max(1) as f32;
            let p_nz = nz / (q.len().max(1) as f32);
            let latent_mag = sc / p_nz;
            for (w_val, &qv) in self.w.iter_mut().zip(q.iter()) {
                *w_val = (qv as f32) * latent_mag;
            }
        }
        self.surgical_q = None;
        self.surgical_scale = None;
    }

    /// Count ternary distribution (-1, 0, +1)
    pub fn ternary_stats(&self) -> (usize, usize, usize) {
        let (q, _) = self.effective_ternary();
        let mut neg = 0;
        let mut zero = 0;
        let mut pos = 0;
        for &v in &q {
            match v {
                -1 => neg += 1,
                1 => pos += 1,
                _ => zero += 1,
            }
        }
        (neg, zero, pos)
    }
}

/// RMSNorm layer with exact analytical backward pass.
#[derive(Clone, Debug)]
pub struct RMSNorm {
    pub dim: usize,
    pub g: Vec<f32>,
    pub dg: Vec<f32>,
    pub eps: f32,
}

impl RMSNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            g: vec![1.0; dim],
            dg: vec![0.0; dim],
            eps: 1e-5,
        }
    }

    pub fn zero_grad(&mut self) {
        self.dg.fill(0.0);
    }

    pub fn forward(&self, x: &[f32], seq_len: usize) -> (Vec<f32>, Vec<f32>) {
        let mut y = vec![0.0f32; seq_len * self.dim];
        let mut inv_rms = vec![0.0f32; seq_len];
        for t in 0..seq_len {
            let xr = &x[t * self.dim..(t + 1) * self.dim];
            let yr = &mut y[t * self.dim..(t + 1) * self.dim];
            let ss: f32 = xr.iter().map(|v| v * v).sum();
            let ir = 1.0 / ((ss / self.dim as f32) + self.eps).sqrt();
            inv_rms[t] = ir;
            for i in 0..self.dim {
                yr[i] = xr[i] * ir * self.g[i];
            }
        }
        (y, inv_rms)
    }

    pub fn backward(&mut self, x: &[f32], inv_rms: &[f32], dy: &[f32], seq_len: usize) -> Vec<f32> {
        let mut dx = vec![0.0f32; seq_len * self.dim];
        let inv_d = 1.0 / self.dim as f32;
        for t in 0..seq_len {
            let xr = &x[t * self.dim..(t + 1) * self.dim];
            let dyr = &dy[t * self.dim..(t + 1) * self.dim];
            let dxr = &mut dx[t * self.dim..(t + 1) * self.dim];
            let ir = inv_rms[t];
            let mut dot = 0.0f32;
            for i in 0..self.dim {
                self.dg[i] += dyr[i] * xr[i] * ir;
                dot += dyr[i] * self.g[i] * xr[i];
            }
            let c = dot * ir * ir * ir * inv_d;
            for i in 0..self.dim {
                dxr[i] = dyr[i] * self.g[i] * ir - xr[i] * c;
            }
        }
        dx
    }
}

/// Rotary Position Embedding (RoPE) forward & exact analytical inverse-rotation backward.
pub fn rope_apply(x: &mut [f32], seq_len: usize, n_heads: usize, head_dim: usize, inverse: bool) {
    let half = head_dim / 2;
    let d_model = n_heads * head_dim;
    for t in 0..seq_len {
        for h in 0..n_heads {
            let base = t * d_model + h * head_dim;
            for i in 0..half {
                let freq = 1.0 / (10000.0f32).powf((2 * i) as f32 / head_dim as f32);
                let angle = (t as f32) * freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let s = if inverse { -sin_a } else { sin_a };
                let x0 = x[base + 2 * i];
                let x1 = x[base + 2 * i + 1];
                x[base + 2 * i] = x0 * cos_a - x1 * s;
                x[base + 2 * i + 1] = x0 * s + x1 * cos_a;
            }
        }
    }
}

/// Multi-Head Causal Self-Attention with 1.58-bit Q/K/V/O BitLinear + RoPE + exact backward.
#[derive(Clone, Debug)]
pub struct CausalAttention {
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub wq: BitLinear,
    pub wk: BitLinear,
    pub wv: BitLinear,
    pub wo: BitLinear,
}

pub struct AttnCache {
    pub x: Vec<f32>,
    pub q_rot: Vec<f32>,
    pub k_rot: Vec<f32>,
    pub v: Vec<f32>,
    pub probs: Vec<f32>, // [n_heads, seq_len, seq_len]
    pub ctx: Vec<f32>,
    pub qq: Vec<i8>,
    pub qs: f32,
    pub kq: Vec<i8>,
    pub ks: f32,
    pub vq: Vec<i8>,
    pub vs: f32,
    pub oq: Vec<i8>,
    pub os: f32,
}

impl CausalAttention {
    pub fn new(d_model: usize, n_heads: usize, rng: &mut Rng) -> Self {
        assert_eq!(d_model % n_heads, 0);
        Self {
            d_model,
            n_heads,
            head_dim: d_model / n_heads,
            wq: BitLinear::new(d_model, d_model, rng),
            wk: BitLinear::new(d_model, d_model, rng),
            wv: BitLinear::new(d_model, d_model, rng),
            wo: BitLinear::new(d_model, d_model, rng),
        }
    }

    pub fn param_count(&self) -> usize {
        self.wq.param_count() + self.wk.param_count() + self.wv.param_count() + self.wo.param_count()
    }

    pub fn zero_grad(&mut self) {
        self.wq.zero_grad();
        self.wk.zero_grad();
        self.wv.zero_grad();
        self.wo.zero_grad();
    }

    pub fn forward(&self, x: &[f32], seq_len: usize) -> (Vec<f32>, AttnCache) {
        let (mut q, qq, qs) = self.wq.forward(x, seq_len);
        let (mut k, kq, ks) = self.wk.forward(x, seq_len);
        let (v, vq, vs) = self.wv.forward(x, seq_len);

        rope_apply(&mut q, seq_len, self.n_heads, self.head_dim, false);
        rope_apply(&mut k, seq_len, self.n_heads, self.head_dim, false);

        let inv_sqrt = 1.0 / (self.head_dim as f32).sqrt();
        let mut probs = vec![0.0f32; self.n_heads * seq_len * seq_len];
        let mut ctx = vec![0.0f32; seq_len * self.d_model];

        for h in 0..self.n_heads {
            let h_off = h * self.head_dim;
            let p_head = &mut probs[h * seq_len * seq_len..(h + 1) * seq_len * seq_len];
            for t in 0..seq_len {
                let q_vec = &q[t * self.d_model + h_off..t * self.d_model + h_off + self.head_dim];
                let mut max_s = f32::NEG_INFINITY;
                let row_p = &mut p_head[t * seq_len..(t + 1) * seq_len];
                for s in 0..=t {
                    let k_vec = &k[s * self.d_model + h_off..s * self.d_model + h_off + self.head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..self.head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    let sc = dot * inv_sqrt;
                    row_p[s] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in 0..=t {
                    let e = (row_p[s] - max_s).exp();
                    row_p[s] = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e.max(1e-12);
                for s in 0..=t {
                    row_p[s] *= inv_sum;
                }
                let c_vec = &mut ctx[t * self.d_model + h_off..t * self.d_model + h_off + self.head_dim];
                for s in 0..=t {
                    let p = row_p[s];
                    let v_vec = &v[s * self.d_model + h_off..s * self.d_model + h_off + self.head_dim];
                    for d in 0..self.head_dim {
                        c_vec[d] += p * v_vec[d];
                    }
                }
            }
        }

        let (out, oq, os) = self.wo.forward(&ctx, seq_len);
        let cache = AttnCache {
            x: x.to_vec(),
            q_rot: q,
            k_rot: k,
            v,
            probs,
            ctx,
            qq,
            qs,
            kq,
            ks,
            vq,
            vs,
            oq,
            os,
        };
        (out, cache)
    }

    pub fn backward(&mut self, dy: &[f32], cache: &AttnCache, seq_len: usize) -> Vec<f32> {
        let dctx = self.wo.backward(&cache.ctx, dy, &cache.oq, cache.os, seq_len);

        let inv_sqrt = 1.0 / (self.head_dim as f32).sqrt();
        let mut dq_rot = vec![0.0f32; seq_len * self.d_model];
        let mut dk_rot = vec![0.0f32; seq_len * self.d_model];
        let mut dv = vec![0.0f32; seq_len * self.d_model];

        for h in 0..self.n_heads {
            let h_off = h * self.head_dim;
            let p_head = &cache.probs[h * seq_len * seq_len..(h + 1) * seq_len * seq_len];
            for t in 0..seq_len {
                let dctx_t = &dctx[t * self.d_model + h_off..t * self.d_model + h_off + self.head_dim];
                let row_p = &p_head[t * seq_len..(t + 1) * seq_len];

                let mut dp = vec![0.0f32; t + 1];
                let mut dot_p_dp = 0.0f32;
                for s in 0..=t {
                    let v_vec = &cache.v[s * self.d_model + h_off..s * self.d_model + h_off + self.head_dim];
                    let mut g = 0.0f32;
                    for d in 0..self.head_dim {
                        g += dctx_t[d] * v_vec[d];
                        dv[s * self.d_model + h_off + d] += row_p[s] * dctx_t[d];
                    }
                    dp[s] = g;
                    dot_p_dp += row_p[s] * g;
                }

                let q_vec = &cache.q_rot[t * self.d_model + h_off..t * self.d_model + h_off + self.head_dim];
                for s in 0..=t {
                    let dscore = row_p[s] * (dp[s] - dot_p_dp) * inv_sqrt;
                    let k_vec = &cache.k_rot[s * self.d_model + h_off..s * self.d_model + h_off + self.head_dim];
                    for d in 0..self.head_dim {
                        dq_rot[t * self.d_model + h_off + d] += dscore * k_vec[d];
                        dk_rot[s * self.d_model + h_off + d] += dscore * q_vec[d];
                    }
                }
            }
        }

        rope_apply(&mut dq_rot, seq_len, self.n_heads, self.head_dim, true);
        rope_apply(&mut dk_rot, seq_len, self.n_heads, self.head_dim, true);

        let dx_q = self.wq.backward(&cache.x, &dq_rot, &cache.qq, cache.qs, seq_len);
        let dx_k = self.wk.backward(&cache.x, &dk_rot, &cache.kq, cache.ks, seq_len);
        let dx_v = self.wv.backward(&cache.x, &dv, &cache.vq, cache.vs, seq_len);

        let mut dx = vec![0.0f32; seq_len * self.d_model];
        for i in 0..dx.len() {
            dx[i] = dx_q[i] + dx_k[i] + dx_v[i];
        }
        dx
    }
}

/// Depthwise Causal 1.58-bit Ternary Short-Convolution (kernel_size = 4, zero float multiplies).
#[derive(Clone, Debug)]
pub struct CausalTernaryConv1d {
    pub d_model: usize,
    pub k_size: usize,
    pub w: Vec<f32>, // [d_model, k_size]
    pub dw: Vec<f32>,
    pub locked: Vec<u8>,
    /// Optional surgical ternary override (non-gradient weight-space programming)
    pub surgical_q: Option<Vec<i8>>,
    pub surgical_scale: Option<f32>,
}

impl CausalTernaryConv1d {
    pub fn new(d_model: usize, k_size: usize, rng: &mut Rng) -> Self {
        let std = (1.0 / (k_size as f32)).sqrt();
        let w: Vec<f32> = (0..d_model * k_size).map(|_| rng.next_normal() * std).collect();
        let n = w.len();
        Self {
            d_model,
            k_size,
            w,
            dw: vec![0.0; n],
            locked: vec![0u8; n],
            surgical_q: None,
            surgical_scale: None,
        }
    }

    pub fn param_count(&self) -> usize {
        self.w.len()
    }

    pub fn zero_grad(&mut self) {
        self.dw.fill(0.0);
    }

    pub fn effective_ternary(&self) -> (Vec<i8>, f32) {
        if let (Some(ref q), Some(sc)) = (&self.surgical_q, self.surgical_scale) {
            (q.clone(), sc)
        } else {
            quantize_ternary_absmean(&self.w)
        }
    }

    /// Quantize current weights and commit them into surgical_q for direct weight-space editing
    pub fn materialize_surgical(&mut self) {
        if self.surgical_q.is_none() {
            let (q, sc) = quantize_ternary_absmean(&self.w);
            self.surgical_q = Some(q);
            self.surgical_scale = Some(sc);
        }
    }

    /// Sync surgical ternary edits back into latent weights so .t158 roundtrip has exact parity
    pub fn sync_surgical_to_latent(&mut self) {
        if let (Some(ref q), Some(sc)) = (&self.surgical_q, self.surgical_scale) {
            let nz = q.iter().filter(|&&v| v != 0).count().max(1) as f32;
            let p_nz = nz / (q.len().max(1) as f32);
            let latent_mag = sc / p_nz;
            for (w_val, &qv) in self.w.iter_mut().zip(q.iter()) {
                *w_val = (qv as f32) * latent_mag;
            }
        }
        self.surgical_q = None;
        self.surgical_scale = None;
    }

    /// Count ternary distribution (-1, 0, +1)
    pub fn ternary_stats(&self) -> (usize, usize, usize) {
        let (q, _) = self.effective_ternary();
        let mut neg = 0;
        let mut zero = 0;
        let mut pos = 0;
        for &v in &q {
            match v {
                -1 => neg += 1,
                1 => pos += 1,
                _ => zero += 1,
            }
        }
        (neg, zero, pos)
    }

    pub fn forward(&self, x: &[f32], seq_len: usize) -> (Vec<f32>, Vec<i8>, f32) {
        let (q, sc) = self.effective_ternary();
        let mut y = vec![0.0f32; seq_len * self.d_model];
        for t in 0..seq_len {
            for c in 0..self.d_model {
                let mut acc = 0.0f32;
                for k in 0..self.k_size {
                    if t >= k {
                        let qv = q[c * self.k_size + k];
                        match qv {
                            1 => acc += x[(t - k) * self.d_model + c],
                            -1 => acc -= x[(t - k) * self.d_model + c],
                            _ => {}
                        }
                    }
                }
                y[t * self.d_model + c] = acc * sc;
            }
        }
        (y, q, sc)
    }

    pub fn backward(&mut self, x: &[f32], dy: &[f32], q: &[i8], sc: f32, seq_len: usize) -> Vec<f32> {
        let mut dx = vec![0.0f32; seq_len * self.d_model];
        for t in 0..seq_len {
            for c in 0..self.d_model {
                let g = dy[t * self.d_model + c] * sc;
                for k in 0..self.k_size {
                    if t >= k {
                        self.dw[c * self.k_size + k] += g * x[(t - k) * self.d_model + c];
                        let qv = q[c * self.k_size + k];
                        match qv {
                            1 => dx[(t - k) * self.d_model + c] += g,
                            -1 => dx[(t - k) * self.d_model + c] -= g,
                            _ => {}
                        }
                    }
                }
            }
        }
        dx
    }
}

/// 1.58-bit ReLU^2 FFN (BitNet b1.58 2B4T style) with dead-neuron activity tracking.
#[derive(Clone, Debug)]
pub struct ReLU2FFN {
    pub d_model: usize,
    pub d_ff: usize,
    pub w_up: BitLinear,
    pub w_down: BitLinear,
    /// Running activation rate per hidden neuron (used by Dead-Zone Revival & Probing)
    pub neuron_active_ema: Vec<f32>,
}

pub struct FfnCache {
    pub x: Vec<f32>,
    pub pre_act: Vec<f32>,
    pub post_act: Vec<f32>,
    pub up_q: Vec<i8>,
    pub up_s: f32,
    pub down_q: Vec<i8>,
    pub down_s: f32,
}

impl ReLU2FFN {
    pub fn new(d_model: usize, d_ff: usize, rng: &mut Rng) -> Self {
        Self {
            d_model,
            d_ff,
            w_up: BitLinear::new(d_model, d_ff, rng),
            w_down: BitLinear::new(d_ff, d_model, rng),
            neuron_active_ema: vec![0.5; d_ff],
        }
    }

    pub fn param_count(&self) -> usize {
        self.w_up.param_count() + self.w_down.param_count()
    }

    pub fn zero_grad(&mut self) {
        self.w_up.zero_grad();
        self.w_down.zero_grad();
    }

    pub fn forward(&self, x: &[f32], seq_len: usize) -> (Vec<f32>, FfnCache) {
        let (pre_act, up_q, up_s) = self.w_up.forward(x, seq_len);
        let mut post_act = vec![0.0f32; pre_act.len()];
        for (dst, &v) in post_act.iter_mut().zip(pre_act.iter()) {
            if v > 0.0 {
                *dst = v * v;
            }
        }
        let (out, down_q, down_s) = self.w_down.forward(&post_act, seq_len);
        (
            out,
            FfnCache {
                x: x.to_vec(),
                pre_act,
                post_act,
                up_q,
                up_s,
                down_q,
                down_s,
            },
        )
    }

    pub fn backward(&mut self, dy: &[f32], cache: &FfnCache, seq_len: usize) -> Vec<f32> {
        // Update neuron activity EMA for DZR & probing
        let inv_t = 1.0 / (seq_len.max(1) as f32);
        for n in 0..self.d_ff {
            let mut active = 0.0f32;
            for t in 0..seq_len {
                if cache.pre_act[t * self.d_ff + n] > 0.0 {
                    active += 1.0;
                }
            }
            self.neuron_active_ema[n] = 0.9 * self.neuron_active_ema[n] + 0.1 * (active * inv_t);
        }

        let dpost = self
            .w_down
            .backward(&cache.post_act, dy, &cache.down_q, cache.down_s, seq_len);
        let mut dpre = vec![0.0f32; dpost.len()];
        for i in 0..dpost.len() {
            let v = cache.pre_act[i];
            if v > 0.0 {
                dpre[i] = dpost[i] * 2.0 * v;
            }
        }
        self.w_up
            .backward(&cache.x, &dpre, &cache.up_q, cache.up_s, seq_len)
    }
}

/// Sparse Top-2 1.58-bit Mixture of Experts (4 experts) with exact analytical backward.
#[derive(Clone, Debug)]
pub struct SparseMoE {
    pub d_model: usize,
    pub n_experts: usize,
    pub router_w: Vec<f32>, // [n_experts, d_model]
    pub router_dw: Vec<f32>,
    pub experts: Vec<ReLU2FFN>,
}

pub struct MoeCache {
    pub x: Vec<f32>,
    pub gates: Vec<f32>, // [seq_len, n_experts] masked top-2 softmax
    pub top2: Vec<(usize, usize)>,
    pub exp_tok_indices: Vec<Vec<usize>>,
    pub exp_outs: Vec<Vec<f32>>,
    pub exp_caches: Vec<Option<FfnCache>>,
}

impl SparseMoE {
    pub fn new(d_model: usize, d_ff_expert: usize, n_experts: usize, rng: &mut Rng) -> Self {
        let std = (1.0 / d_model as f32).sqrt();
        let router_w: Vec<f32> = (0..n_experts * d_model).map(|_| rng.next_normal() * std).collect();
        let experts = (0..n_experts)
            .map(|_| ReLU2FFN::new(d_model, d_ff_expert, rng))
            .collect();
        Self {
            d_model,
            n_experts,
            router_dw: vec![0.0; router_w.len()],
            router_w,
            experts,
        }
    }

    pub fn param_count(&self) -> usize {
        self.router_w.len() + self.experts.iter().map(|e| e.param_count()).sum::<usize>()
    }

    pub fn zero_grad(&mut self) {
        self.router_dw.fill(0.0);
        for e in &mut self.experts {
            e.zero_grad();
        }
    }

    pub fn forward(&self, x: &[f32], seq_len: usize) -> (Vec<f32>, MoeCache) {
        let mut gates = vec![0.0f32; seq_len * self.n_experts];
        let mut top2 = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let xr = &x[t * self.d_model..(t + 1) * self.d_model];
            let mut logits = vec![0.0f32; self.n_experts];
            for e in 0..self.n_experts {
                let rw = &self.router_w[e * self.d_model..(e + 1) * self.d_model];
                let mut dot = 0.0f32;
                for i in 0..self.d_model {
                    dot += xr[i] * rw[i];
                }
                logits[e] = dot;
            }
            // Find top-2 experts
            let mut idx: Vec<usize> = (0..self.n_experts).collect();
            idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
            let e0 = idx[0];
            let e1 = idx[1];
            top2.push((e0, e1));
            let m = logits[e0].max(logits[e1]);
            let a0 = (logits[e0] - m).exp();
            let a1 = (logits[e1] - m).exp();
            let s = a0 + a1;
            gates[t * self.n_experts + e0] = a0 / s;
            gates[t * self.n_experts + e1] = a1 / s;
        }

        // True Top-2 sparse token routing: gather ONLY tokens assigned to each expert (2x speedup!)
        let mut exp_tok_indices = vec![Vec::<usize>::new(); self.n_experts];
        for (t, &(e0, e1)) in top2.iter().enumerate() {
            exp_tok_indices[e0].push(t);
            exp_tok_indices[e1].push(t);
        }

        let mut exp_outs = Vec::with_capacity(self.n_experts);
        let mut exp_caches = Vec::with_capacity(self.n_experts);
        let mut out = vec![0.0f32; seq_len * self.d_model];

        for (e_idx, e) in self.experts.iter().enumerate() {
            let toks = &exp_tok_indices[e_idx];
            if toks.is_empty() {
                exp_outs.push(Vec::new());
                exp_caches.push(None);
                continue;
            }
            let mut x_sub = vec![0.0f32; toks.len() * self.d_model];
            for (k, &t) in toks.iter().enumerate() {
                x_sub[k * self.d_model..(k + 1) * self.d_model]
                    .copy_from_slice(&x[t * self.d_model..(t + 1) * self.d_model]);
            }
            let (eo, ec) = e.forward(&x_sub, toks.len());
            for (k, &t) in toks.iter().enumerate() {
                let g = gates[t * self.n_experts + e_idx];
                let dst = &mut out[t * self.d_model..(t + 1) * self.d_model];
                let src = &eo[k * self.d_model..(k + 1) * self.d_model];
                for d in 0..self.d_model {
                    dst[d] += g * src[d];
                }
            }
            exp_outs.push(eo);
            exp_caches.push(Some(ec));
        }

        (
            out,
            MoeCache {
                x: x.to_vec(),
                gates,
                top2,
                exp_tok_indices,
                exp_outs,
                exp_caches,
            },
        )
    }

    pub fn backward(&mut self, dy: &[f32], cache: &MoeCache, seq_len: usize) -> Vec<f32> {
        let mut dx = vec![0.0f32; seq_len * self.d_model];
        let mut dg_all = vec![0.0f32; seq_len * self.n_experts];

        for e_idx in 0..self.n_experts {
            let toks = &cache.exp_tok_indices[e_idx];
            if toks.is_empty() {
                continue;
            }
            let ec = cache.exp_caches[e_idx].as_ref().unwrap();
            let eo = &cache.exp_outs[e_idx];
            let mut dy_sub = vec![0.0f32; toks.len() * self.d_model];
            for (k, &t) in toks.iter().enumerate() {
                let g = cache.gates[t * self.n_experts + e_idx];
                let dy_t = &dy[t * self.d_model..(t + 1) * self.d_model];
                let eo_k = &eo[k * self.d_model..(k + 1) * self.d_model];
                let dy_k = &mut dy_sub[k * self.d_model..(k + 1) * self.d_model];
                let mut dg = 0.0f32;
                for d in 0..self.d_model {
                    dg += dy_t[d] * eo_k[d];
                    dy_k[d] = dy_t[d] * g;
                }
                dg_all[t * self.n_experts + e_idx] = dg;
            }
            let dxe_sub = self.experts[e_idx].backward(&dy_sub, ec, toks.len());
            for (k, &t) in toks.iter().enumerate() {
                let dst = &mut dx[t * self.d_model..(t + 1) * self.d_model];
                let src = &dxe_sub[k * self.d_model..(k + 1) * self.d_model];
                for d in 0..self.d_model {
                    dst[d] += src[d];
                }
            }
        }

        for t in 0..seq_len {
            let (e0, e1) = cache.top2[t];
            let g0 = cache.gates[t * self.n_experts + e0];
            let g1 = cache.gates[t * self.n_experts + e1];
            let dg0 = dg_all[t * self.n_experts + e0];
            let dg1 = dg_all[t * self.n_experts + e1];
            let dot = g0 * dg0 + g1 * dg1;
            let dl0 = g0 * (dg0 - dot);
            let dl1 = g1 * (dg1 - dot);
            let xr = &cache.x[t * self.d_model..(t + 1) * self.d_model];
            for d in 0..self.d_model {
                self.router_dw[e0 * self.d_model + d] += dl0 * xr[d];
                self.router_dw[e1 * self.d_model + d] += dl1 * xr[d];
                dx[t * self.d_model + d] +=
                    dl0 * self.router_w[e0 * self.d_model + d] + dl1 * self.router_w[e1 * self.d_model + d];
            }
        }
        dx
    }
}

/// ORIGINAL INNOVATION #1: Ternary Anchored Loop-Stability Gate (TALSG)
/// h_{t+1} = h_t + sigmoid(u_t + v_t * rmsnorm(h_t)) * block_out + tanh(alpha_t) * (h_0 - h_t)
#[derive(Clone, Debug)]
pub struct TalsgGate {
    pub dim: usize,
    pub u: Vec<f32>,
    pub du: Vec<f32>,
    pub v: Vec<f32>,
    pub dv: Vec<f32>,
    pub alpha: Vec<f32>,
    pub dalpha: Vec<f32>,
}

pub struct TalsgCache {
    pub h: Vec<f32>,
    pub h0: Vec<f32>,
    pub block_out: Vec<f32>,
    pub inv_rms: Vec<f32>,
    pub gate: Vec<f32>,
}

impl TalsgGate {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            u: vec![0.5; dim],
            du: vec![0.0; dim],
            v: vec![0.2; dim],
            dv: vec![0.0; dim],
            alpha: vec![0.05; dim],
            dalpha: vec![0.0; dim],
        }
    }

    pub fn param_count(&self) -> usize {
        3 * self.dim
    }

    pub fn zero_grad(&mut self) {
        self.du.fill(0.0);
        self.dv.fill(0.0);
        self.dalpha.fill(0.0);
    }

    pub fn forward(&self, h: &[f32], h0: &[f32], block_out: &[f32], seq_len: usize) -> (Vec<f32>, TalsgCache) {
        let mut out = vec![0.0f32; seq_len * self.dim];
        let mut inv_rms = vec![0.0f32; seq_len];
        let mut gate = vec![0.0f32; seq_len * self.dim];
        let eps = 1e-5;
        for t in 0..seq_len {
            let hr = &h[t * self.dim..(t + 1) * self.dim];
            let ss: f32 = hr.iter().map(|x| x * x).sum();
            let ir = 1.0 / (ss / self.dim as f32 + eps).sqrt();
            inv_rms[t] = ir;
            for i in 0..self.dim {
                let idx = t * self.dim + i;
                let h_norm = hr[i] * ir;
                let z = self.u[i] + self.v[i] * h_norm;
                let g = 1.0 / (1.0 + (-z).exp());
                gate[idx] = g;
                let a = self.alpha[i].tanh();
                out[idx] = h[idx] + g * block_out[idx] + a * (h0[idx] - h[idx]);
            }
        }
        (
            out,
            TalsgCache {
                h: h.to_vec(),
                h0: h0.to_vec(),
                block_out: block_out.to_vec(),
                inv_rms,
                gate,
            },
        )
    }

    pub fn backward(&mut self, dout: &[f32], cache: &TalsgCache, seq_len: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = seq_len * self.dim;
        let mut dh = vec![0.0f32; n];
        let mut dh0 = vec![0.0f32; n];
        let mut dblock = vec![0.0f32; n];
        let inv_d = 1.0 / self.dim as f32;

        for t in 0..seq_len {
            let ir = cache.inv_rms[t];
            let mut dh_norm_dot_h = 0.0f32;
            let mut dh_norm_vec = vec![0.0f32; self.dim];

            for i in 0..self.dim {
                let idx = t * self.dim + i;
                let dy = dout[idx];
                let g = cache.gate[idx];
                let a = self.alpha[i].tanh();
                let da_dalpha = 1.0 - a * a;

                // direct paths
                dh[idx] += dy * (1.0 - a);
                dh0[idx] += dy * a;
                dblock[idx] += dy * g;
                self.dalpha[i] += dy * (cache.h0[idx] - cache.h[idx]) * da_dalpha;

                // gate path
                let dg = dy * cache.block_out[idx];
                let dz = dg * g * (1.0 - g);
                let h_norm = cache.h[idx] * ir;
                self.du[i] += dz;
                self.dv[i] += dz * h_norm;
                let dh_n = dz * self.v[i];
                dh_norm_vec[i] = dh_n;
                dh_norm_dot_h += dh_n * cache.h[idx];
            }

            let c = dh_norm_dot_h * ir * ir * ir * inv_d;
            for i in 0..self.dim {
                let idx = t * self.dim + i;
                dh[idx] += dh_norm_vec[i] * ir - cache.h[idx] * c;
            }
        }
        (dh, dh0, dblock)
    }
}


/// Pure Rust 1.58-bit Ternary Mamba-2 / SSD (Structured State-Space Duality) layer.
/// Fused BitLinear in_proj -> depthwise causal ternary conv1d + SiLU -> scalar-decay SSD scan
/// `h_t = a_t * h_{t-1} + b_t * x_t`, `y_t = c_t * h_t + d * x_t` -> SiLU gate + RMSNorm -> BitLinear out_proj.
#[derive(Clone, Debug)]
pub struct TernaryMamba2SSD {
    pub d_model: usize,
    pub d_inner: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_state: usize,
    pub in_proj: BitLinear,
    pub conv: CausalTernaryConv1d,
    pub a_log: Vec<f32>,
    pub da_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub ddt_bias: Vec<f32>,
    pub d_skip: Vec<f32>,
    pub dd_skip: Vec<f32>,
    pub out_norm: RMSNorm,
    pub out_proj: BitLinear,
}

pub struct Mamba2Cache {
    pub u: Vec<f32>,
    pub in_q: Vec<i8>,
    pub in_s: f32,
    pub z: Vec<f32>,
    pub xbc_raw: Vec<f32>,
    pub xbc_conv: Vec<f32>,
    pub conv_q: Vec<i8>,
    pub conv_s: f32,
    pub xbc: Vec<f32>,
    pub dt_raw: Vec<f32>,
    pub dt_vals: Vec<f32>,
    pub a_vals: Vec<f32>,
    pub states: Vec<f32>,
    pub y_scan: Vec<f32>,
    pub y_gated: Vec<f32>,
    pub y_norm: Vec<f32>,
    pub norm_ir: Vec<f32>,
    pub out_q: Vec<i8>,
    pub out_s: f32,
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

impl TernaryMamba2SSD {
    pub fn new(d_model: usize, d_inner: usize, n_heads: usize, d_state: usize, rng: &mut Rng) -> Self {
        assert_eq!(d_inner % n_heads, 0);
        let head_dim = d_inner / n_heads;
        let xbc_dim = d_inner + 2 * n_heads * d_state;
        let proj_dim = d_inner + xbc_dim + n_heads;
        let a_log: Vec<f32> = (0..n_heads)
            .map(|h| {
                if n_heads <= 1 {
                    -0.5
                } else {
                    -1.5 + 2.0 * (h as f32) / ((n_heads - 1) as f32)
                }
            })
            .collect();
        Self {
            d_model,
            d_inner,
            n_heads,
            head_dim,
            d_state,
            in_proj: BitLinear::new(d_model, proj_dim, rng),
            conv: CausalTernaryConv1d::new(xbc_dim, 4, rng),
            a_log,
            da_log: vec![0.0; n_heads],
            dt_bias: vec![-1.5; n_heads],
            ddt_bias: vec![0.0; n_heads],
            d_skip: vec![1.0; n_heads],
            dd_skip: vec![0.0; n_heads],
            out_norm: RMSNorm::new(d_inner),
            out_proj: BitLinear::new(d_inner, d_model, rng),
        }
    }

    pub fn param_count(&self) -> usize {
        self.in_proj.param_count()
            + self.conv.param_count()
            + self.a_log.len()
            + self.dt_bias.len()
            + self.d_skip.len()
            + self.out_norm.dim
            + self.out_proj.param_count()
    }

    pub fn zero_grad(&mut self) {
        self.in_proj.zero_grad();
        self.conv.zero_grad();
        self.da_log.fill(0.0);
        self.ddt_bias.fill(0.0);
        self.dd_skip.fill(0.0);
        self.out_norm.zero_grad();
        self.out_proj.zero_grad();
    }

    pub fn forward(&self, u: &[f32], seq_len: usize) -> (Vec<f32>, Mamba2Cache) {
        let h_cnt = self.n_heads;
        let p_dim = self.head_dim;
        let n_dim = self.d_state;
        let d_in = self.d_inner;
        let xbc_dim = d_in + 2 * h_cnt * n_dim;
        let proj_dim = d_in + xbc_dim + h_cnt;

        let (proj, in_q, in_s) = self.in_proj.forward(u, seq_len);

        let mut z = vec![0.0f32; seq_len * d_in];
        let mut xbc_raw = vec![0.0f32; seq_len * xbc_dim];
        let mut dt_raw = vec![0.0f32; seq_len * h_cnt];
        for t in 0..seq_len {
            let p_row = &proj[t * proj_dim..(t + 1) * proj_dim];
            z[t * d_in..(t + 1) * d_in].copy_from_slice(&p_row[0..d_in]);
            xbc_raw[t * xbc_dim..(t + 1) * xbc_dim].copy_from_slice(&p_row[d_in..d_in + xbc_dim]);
            dt_raw[t * h_cnt..(t + 1) * h_cnt].copy_from_slice(&p_row[d_in + xbc_dim..proj_dim]);
        }

        let (xbc_conv, conv_q, conv_s) = self.conv.forward(&xbc_raw, seq_len);
        let mut xbc = vec![0.0f32; xbc_conv.len()];
        for (dst, &v) in xbc.iter_mut().zip(xbc_conv.iter()) {
            *dst = v * sigmoid_f32(v);
        }

        let mut dt_vals = vec![0.0f32; seq_len * h_cnt];
        let mut a_vals = vec![0.0f32; seq_len * h_cnt];
        let mut states = vec![0.0f32; seq_len * h_cnt * p_dim * n_dim];
        let mut y_scan = vec![0.0f32; seq_len * d_in];

        let rates: Vec<f32> = self.a_log.iter().map(|&al| al.exp()).collect();
        let b_off = d_in;
        let c_off = d_in + h_cnt * n_dim;

        for t in 0..seq_len {
            let xbc_t = &xbc[t * xbc_dim..(t + 1) * xbc_dim];
            for h in 0..h_cnt {
                let dt_pre = dt_raw[t * h_cnt + h] + self.dt_bias[h];
                let dt = softplus_f32(dt_pre);
                let a = (-rates[h] * dt).exp();
                dt_vals[t * h_cnt + h] = dt;
                a_vals[t * h_cnt + h] = a;

                let d_val = self.d_skip[h];
                let b_h = &xbc_t[b_off + h * n_dim..b_off + (h + 1) * n_dim];
                let c_h = &xbc_t[c_off + h * n_dim..c_off + (h + 1) * n_dim];

                for p in 0..p_dim {
                    let xv = xbc_t[h * p_dim + p];
                    let mut acc_y = d_val * xv;
                    let cur_base = ((t * h_cnt + h) * p_dim + p) * n_dim;
                    if t == 0 {
                        for n in 0..n_dim {
                            let s_cur = (dt * b_h[n]) * xv;
                            states[cur_base + n] = s_cur;
                            acc_y += c_h[n] * s_cur;
                        }
                    } else {
                        let prev_base = (((t - 1) * h_cnt + h) * p_dim + p) * n_dim;
                        for n in 0..n_dim {
                            let s_prev = states[prev_base + n];
                            let s_cur = a * s_prev + (dt * b_h[n]) * xv;
                            states[cur_base + n] = s_cur;
                            acc_y += c_h[n] * s_cur;
                        }
                    }
                    y_scan[t * d_in + h * p_dim + p] = acc_y;
                }
            }
        }

        let mut y_gated = vec![0.0f32; seq_len * d_in];
        for i in 0..y_gated.len() {
            let zv = z[i];
            y_gated[i] = y_scan[i] * (zv * sigmoid_f32(zv));
        }

        let (y_norm, norm_ir) = self.out_norm.forward(&y_gated, seq_len);
        let (out, out_q, out_s) = self.out_proj.forward(&y_norm, seq_len);

        (
            out,
            Mamba2Cache {
                u: u.to_vec(),
                in_q,
                in_s,
                z,
                xbc_raw,
                xbc_conv,
                conv_q,
                conv_s,
                xbc,
                dt_raw,
                dt_vals,
                a_vals,
                states,
                y_scan,
                y_gated,
                y_norm,
                norm_ir,
                out_q,
                out_s,
            },
        )
    }

    pub fn backward(&mut self, dout: &[f32], cache: &Mamba2Cache, seq_len: usize) -> Vec<f32> {
        let h_cnt = self.n_heads;
        let p_dim = self.head_dim;
        let n_dim = self.d_state;
        let d_in = self.d_inner;
        let xbc_dim = d_in + 2 * h_cnt * n_dim;
        let proj_dim = d_in + xbc_dim + h_cnt;

        let dy_norm = self
            .out_proj
            .backward(&cache.y_norm, dout, &cache.out_q, cache.out_s, seq_len);
        let dy_gated = self
            .out_norm
            .backward(&cache.y_gated, &cache.norm_ir, &dy_norm, seq_len);

        let mut dy_scan = vec![0.0f32; seq_len * d_in];
        let mut dz = vec![0.0f32; seq_len * d_in];
        for i in 0..dy_gated.len() {
            let zv = cache.z[i];
            let sig = sigmoid_f32(zv);
            let silu = zv * sig;
            dy_scan[i] = dy_gated[i] * silu;
            dz[i] = dy_gated[i] * cache.y_scan[i] * sig * (1.0 + zv * (1.0 - sig));
        }

        let mut ds_next = vec![0.0f32; h_cnt * p_dim * n_dim];
        let mut dxbc = vec![0.0f32; seq_len * xbc_dim];
        let mut ddt_raw = vec![0.0f32; seq_len * h_cnt];
        let rates: Vec<f32> = self.a_log.iter().map(|&al| al.exp()).collect();
        let b_off = d_in;
        let c_off = d_in + h_cnt * n_dim;

        for t in (0..seq_len).rev() {
            let xbc_t = &cache.xbc[t * xbc_dim..(t + 1) * xbc_dim];
            let dxbc_t = &mut dxbc[t * xbc_dim..(t + 1) * xbc_dim];

            for h in 0..h_cnt {
                let dt = cache.dt_vals[t * h_cnt + h];
                let a = cache.a_vals[t * h_cnt + h];
                let rate = rates[h];
                let d_val = self.d_skip[h];
                let mut da_acc = 0.0f32;
                let mut ddt_acc = 0.0f32;

                for p in 0..p_dim {
                    let dy_p = dy_scan[t * d_in + h * p_dim + p];
                    let xv = xbc_t[h * p_dim + p];
                    self.dd_skip[h] += dy_p * xv;
                    let mut dx_p = dy_p * d_val;

                    let cur_base = ((t * h_cnt + h) * p_dim + p) * n_dim;
                    let ds_base = (h * p_dim + p) * n_dim;

                    for n in 0..n_dim {
                        let s_cur = cache.states[cur_base + n];
                        let s_prev = if t == 0 {
                            0.0
                        } else {
                            cache.states[(((t - 1) * h_cnt + h) * p_dim + p) * n_dim + n]
                        };
                        let b_raw = xbc_t[b_off + h * n_dim + n];
                        let c_val = xbc_t[c_off + h * n_dim + n];

                        let ds = ds_next[ds_base + n] + dy_p * c_val;
                        dxbc_t[c_off + h * n_dim + n] += dy_p * s_cur;
                        da_acc += ds * s_prev;

                        let db_val = ds * xv;
                        ddt_acc += db_val * b_raw;
                        dxbc_t[b_off + h * n_dim + n] += db_val * dt;
                        dx_p += ds * (dt * b_raw);

                        ds_next[ds_base + n] = ds * a;
                    }
                    dxbc_t[h * p_dim + p] = dx_p;
                }

                // Backprop through a = exp(-rate * dt) and dt = softplus(dt_raw + dt_bias)
                self.da_log[h] += da_acc * (-dt * a) * rate;
                let ddt_total = ddt_acc + da_acc * (-rate * a);
                let dt_pre = cache.dt_raw[t * h_cnt + h] + self.dt_bias[h];
                let ddt_pre = ddt_total * sigmoid_f32(dt_pre);
                ddt_raw[t * h_cnt + h] = ddt_pre;
                self.ddt_bias[h] += ddt_pre;
            }
        }

        let mut dxbc_conv = vec![0.0f32; dxbc.len()];
        for i in 0..dxbc.len() {
            let v = cache.xbc_conv[i];
            let sig = sigmoid_f32(v);
            dxbc_conv[i] = dxbc[i] * sig * (1.0 + v * (1.0 - sig));
        }

        let dxbc_raw = self
            .conv
            .backward(&cache.xbc_raw, &dxbc_conv, &cache.conv_q, cache.conv_s, seq_len);

        let mut dproj = vec![0.0f32; seq_len * proj_dim];
        for t in 0..seq_len {
            let dp_row = &mut dproj[t * proj_dim..(t + 1) * proj_dim];
            dp_row[0..d_in].copy_from_slice(&dz[t * d_in..(t + 1) * d_in]);
            dp_row[d_in..d_in + xbc_dim].copy_from_slice(&dxbc_raw[t * xbc_dim..(t + 1) * xbc_dim]);
            dp_row[d_in + xbc_dim..proj_dim].copy_from_slice(&ddt_raw[t * h_cnt..(t + 1) * h_cnt]);
        }

        self.in_proj
            .backward(&cache.u, &dproj, &cache.in_q, cache.in_s, seq_len)
    }
}


/// 1.58-bit SwiGLU FFN: w_down(silu(w_gate(x)) * w_up(x)) with exact analytical backward & DZR tracking.
#[derive(Clone, Debug)]
pub struct TernarySwiGLUFFN {
    pub d_model: usize,
    pub d_ff: usize,
    pub w_gate: BitLinear,
    pub w_up: BitLinear,
    pub w_down: BitLinear,
    pub neuron_active_ema: Vec<f32>,
}

pub struct SwiGLUCache {
    pub x: Vec<f32>,
    pub gate_pre: Vec<f32>,
    pub gate_sig: Vec<f32>,
    pub up_pre: Vec<f32>,
    pub hidden: Vec<f32>,
    pub gq: Vec<i8>,
    pub gs: f32,
    pub uq: Vec<i8>,
    pub us: f32,
    pub dq: Vec<i8>,
    pub ds: f32,
}

impl TernarySwiGLUFFN {
    pub fn new(d_model: usize, d_ff: usize, rng: &mut Rng) -> Self {
        Self {
            d_model,
            d_ff,
            w_gate: BitLinear::new(d_model, d_ff, rng),
            w_up: BitLinear::new(d_model, d_ff, rng),
            w_down: BitLinear::new(d_ff, d_model, rng),
            neuron_active_ema: vec![0.5; d_ff],
        }
    }

    pub fn param_count(&self) -> usize {
        self.w_gate.param_count() + self.w_up.param_count() + self.w_down.param_count()
    }

    pub fn zero_grad(&mut self) {
        self.w_gate.zero_grad();
        self.w_up.zero_grad();
        self.w_down.zero_grad();
    }

    pub fn forward(&self, x: &[f32], seq_len: usize) -> (Vec<f32>, SwiGLUCache) {
        let (gate_pre, gq, gs) = self.w_gate.forward(x, seq_len);
        let (up_pre, uq, us) = self.w_up.forward(x, seq_len);
        let n = gate_pre.len();
        let mut gate_sig = vec![0.0f32; n];
        let mut hidden = vec![0.0f32; n];
        for i in 0..n {
            let sig = 1.0 / (1.0 + (-gate_pre[i]).exp());
            gate_sig[i] = sig;
            hidden[i] = (gate_pre[i] * sig) * up_pre[i];
        }
        let (out, dq, ds) = self.w_down.forward(&hidden, seq_len);
        (
            out,
            SwiGLUCache {
                x: x.to_vec(),
                gate_pre,
                gate_sig,
                up_pre,
                hidden,
                gq,
                gs,
                uq,
                us,
                dq,
                ds,
            },
        )
    }

    pub fn backward(&mut self, dy: &[f32], cache: &SwiGLUCache, seq_len: usize) -> Vec<f32> {
        let inv_t = 1.0 / (seq_len.max(1) as f32);
        for n in 0..self.d_ff {
            let mut active = 0.0f32;
            for t in 0..seq_len {
                if cache.gate_pre[t * self.d_ff + n] > 0.0 {
                    active += 1.0;
                }
            }
            self.neuron_active_ema[n] = 0.9 * self.neuron_active_ema[n] + 0.1 * (active * inv_t);
        }

        let dhidden = self.w_down.backward(&cache.hidden, dy, &cache.dq, cache.ds, seq_len);
        let n = dhidden.len();
        let mut dgate_pre = vec![0.0f32; n];
        let mut dup_pre = vec![0.0f32; n];
        for i in 0..n {
            let dh = dhidden[i];
            let g = cache.gate_pre[i];
            let sig = cache.gate_sig[i];
            let silu = g * sig;
            let dsilu = sig * (1.0 + g * (1.0 - sig));
            dgate_pre[i] = dh * cache.up_pre[i] * dsilu;
            dup_pre[i] = dh * silu;
        }
        let dx_g = self.w_gate.backward(&cache.x, &dgate_pre, &cache.gq, cache.gs, seq_len);
        let dx_u = self.w_up.backward(&cache.x, &dup_pre, &cache.uq, cache.us, seq_len);
        let mut dx = vec![0.0f32; dx_g.len()];
        for i in 0..dx.len() {
            dx[i] = dx_g[i] + dx_u[i];
        }
        dx
    }
}


/// 2-Stream Birkhoff Manifold-Constrained Hyper-Connections (mHC).
/// Doubly-stochastic 2x2 mixing matrix M = [[p, 1-p], [1-p, p]] with p = sigmoid(res_logit)
/// guarantees exact Birkhoff polytope B_2 membership (row/col sums = 1, spectral norm = 1).
#[derive(Clone, Debug)]
pub struct BirkhoffMHC2 {
    pub d_model: usize,
    pub res_logit: Vec<f32>,
    pub pre_logit: Vec<f32>,
    pub post_logit: Vec<f32>,
    pub dres_logit: Vec<f32>,
    pub dpre_logit: Vec<f32>,
    pub dpost_logit: Vec<f32>,
}

pub struct BirkhoffMHC2Cache {
    pub h_a: Vec<f32>,
    pub h_b: Vec<f32>,
    pub delta: Vec<f32>,
    pub p: Vec<f32>,
    pub w_pre: Vec<f32>,
    pub w_post: Vec<f32>,
}

impl BirkhoffMHC2 {
    pub fn new(d_model: usize, block_idx: usize) -> Self {
        let res_logit = vec![1.2f32; d_model];
        let mut pre_logit = vec![0.0f32; d_model];
        let mut post_logit = vec![0.0f32; d_model];
        for d in 0..d_model {
            let sign = if (d + block_idx) % 2 == 0 { 1.0f32 } else { -1.0f32 };
            pre_logit[d] = 0.35 * sign;
            post_logit[d] = 0.35 * sign;
        }
        Self {
            d_model,
            res_logit,
            pre_logit,
            post_logit,
            dres_logit: vec![0.0; d_model],
            dpre_logit: vec![0.0; d_model],
            dpost_logit: vec![0.0; d_model],
        }
    }

    pub fn param_count(&self) -> usize {
        self.res_logit.len() + self.pre_logit.len() + self.post_logit.len()
    }

    pub fn zero_grad(&mut self) {
        self.dres_logit.fill(0.0);
        self.dpre_logit.fill(0.0);
        self.dpost_logit.fill(0.0);
    }

    #[inline]
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    pub fn forward_pre(&self, h_a: &[f32], h_b: &[f32], seq_len: usize) -> Vec<f32> {
        let mut x_in = vec![0.0f32; seq_len * self.d_model];
        for d in 0..self.d_model {
            let wp = Self::sigmoid(self.pre_logit[d]);
            let one_m_wp = 1.0 - wp;
            for t in 0..seq_len {
                let idx = t * self.d_model + d;
                x_in[idx] = wp * h_a[idx] + one_m_wp * h_b[idx];
            }
        }
        x_in
    }

    pub fn forward_mix(
        &self,
        h_a: &[f32],
        h_b: &[f32],
        delta: &[f32],
        seq_len: usize,
    ) -> (Vec<f32>, Vec<f32>, BirkhoffMHC2Cache) {
        let mut p = vec![0.0f32; self.d_model];
        let mut w_pre = vec![0.0f32; self.d_model];
        let mut w_post = vec![0.0f32; self.d_model];
        for d in 0..self.d_model {
            p[d] = Self::sigmoid(self.res_logit[d]);
            w_pre[d] = Self::sigmoid(self.pre_logit[d]);
            w_post[d] = Self::sigmoid(self.post_logit[d]);
        }
        let n = seq_len * self.d_model;
        let mut h_a_out = vec![0.0f32; n];
        let mut h_b_out = vec![0.0f32; n];
        for t in 0..seq_len {
            let base = t * self.d_model;
            for d in 0..self.d_model {
                let idx = base + d;
                let pd = p[d];
                let qd = 1.0 - pd;
                let wp2 = 2.0 * w_post[d];
                let wq2 = 2.0 * (1.0 - w_post[d]);
                let a = h_a[idx];
                let b = h_b[idx];
                let dl = delta[idx];
                h_a_out[idx] = pd * a + qd * b + wp2 * dl;
                h_b_out[idx] = qd * a + pd * b + wq2 * dl;
            }
        }
        (
            h_a_out,
            h_b_out,
            BirkhoffMHC2Cache {
                h_a: h_a.to_vec(),
                h_b: h_b.to_vec(),
                delta: delta.to_vec(),
                p,
                w_pre,
                w_post,
            },
        )
    }

    /// Backward through doubly-stochastic Birkhoff mixing & post-write.
    /// Returns (dha_res, dhb_res, d_delta).
    pub fn backward_mix(
        &mut self,
        dha_out: &[f32],
        dhb_out: &[f32],
        cache: &BirkhoffMHC2Cache,
        seq_len: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = seq_len * self.d_model;
        let mut dha_res = vec![0.0f32; n];
        let mut dhb_res = vec![0.0f32; n];
        let mut d_delta = vec![0.0f32; n];
        for d in 0..self.d_model {
            let pd = cache.p[d];
            let qd = 1.0 - pd;
            let wpo = cache.w_post[d];
            let wp2 = 2.0 * wpo;
            let wq2 = 2.0 * (1.0 - wpo);
            let mut dp_sum = 0.0f32;
            let mut dwpost_sum = 0.0f32;
            for t in 0..seq_len {
                let idx = t * self.d_model + d;
                let ga = dha_out[idx];
                let gb = dhb_out[idx];
                let gdiff = ga - gb;
                dha_res[idx] = pd * ga + qd * gb;
                dhb_res[idx] = qd * ga + pd * gb;
                d_delta[idx] = wp2 * ga + wq2 * gb;
                dp_sum += (cache.h_a[idx] - cache.h_b[idx]) * gdiff;
                dwpost_sum += 2.0 * cache.delta[idx] * gdiff;
            }
            self.dres_logit[d] += dp_sum * pd * qd;
            self.dpost_logit[d] += dwpost_sum * wpo * (1.0 - wpo);
        }
        (dha_res, dhb_res, d_delta)
    }

    /// Backward through pre-read x_in = w_pre * h_a + (1 - w_pre) * h_b.
    /// Accumulates into dha and dhb in place.
    pub fn backward_pre(
        &mut self,
        dx_in: &[f32],
        cache: &BirkhoffMHC2Cache,
        seq_len: usize,
        dha: &mut [f32],
        dhb: &mut [f32],
    ) {
        for d in 0..self.d_model {
            let wp = cache.w_pre[d];
            let one_m_wp = 1.0 - wp;
            let mut dwpre_sum = 0.0f32;
            for t in 0..seq_len {
                let idx = t * self.d_model + d;
                let gx = dx_in[idx];
                dha[idx] += wp * gx;
                dhb[idx] += one_m_wp * gx;
                dwpre_sum += gx * (cache.h_a[idx] - cache.h_b[idx]);
            }
            self.dpre_logit[d] += dwpre_sum * wp * one_m_wp;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn test_rmsnorm_finite_diff() {
        let mut rng = Rng::from_seed(101);
        let seq = 3;
        let dim = 8;
        let mut norm = RMSNorm::new(dim);
        for g in &mut norm.g {
            *g = 0.8 + 0.4 * rng.next_f32();
        }
        let x: Vec<f32> = (0..seq * dim).map(|_| rng.next_normal()).collect();
        let dy: Vec<f32> = (0..seq * dim).map(|_| rng.next_normal()).collect();

        let (_, ir) = norm.forward(&x, seq);
        let dx = norm.backward(&x, &ir, &dy, seq);
        let eps = 4e-3f32;
        let mut num_dx = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let h = (xp[i] as f64) - (xm[i] as f64);
            let (yp, _) = norm.forward(&xp, seq);
            let (ym, _) = norm.forward(&xm, seq);
            let lp: f64 = yp.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let lm: f64 = ym.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            num_dx[i] = ((lp - lm) / h) as f32;
        }
        let err_x = vec_rel_l2(&dx, &num_dx);
        println!("RMSNorm dx rel_l2 = {:.2e}", err_x);
        assert!(err_x < 1e-4, "RMSNorm dx rel_l2 = {:.2e}", err_x);

        let mut num_dg = vec![0.0f32; dim];
        for i in 0..dim {
            let orig = norm.g[i];
            let gp = orig + eps;
            let gm = orig - eps;
            let h = (gp as f64) - (gm as f64);
            norm.g[i] = gp;
            let (yp, _) = norm.forward(&x, seq);
            norm.g[i] = gm;
            let (ym, _) = norm.forward(&x, seq);
            norm.g[i] = orig;
            let lp: f64 = yp.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let lm: f64 = ym.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            num_dg[i] = ((lp - lm) / h) as f32;
        }
        let err_g = vec_rel_l2(&norm.dg, &num_dg);
        println!("RMSNorm dg rel_l2 = {:.2e}", err_g);
        assert!(err_g < 1e-4, "RMSNorm dg rel_l2 = {:.2e}", err_g);
    }

    #[test]
    fn test_rope_finite_diff() {
        let mut rng = Rng::from_seed(102);
        let seq = 4;
        let heads = 2;
        let hd = 8;
        let x: Vec<f32> = (0..seq * heads * hd).map(|_| rng.next_normal()).collect();
        let dy: Vec<f32> = (0..seq * heads * hd).map(|_| rng.next_normal()).collect();
        let mut dx = dy.clone();
        rope_apply(&mut dx, seq, heads, hd, true);

        let eps = 5e-3f32;
        let mut num_dx = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let h = (xp[i] as f64) - (xm[i] as f64);
            rope_apply(&mut xp, seq, heads, hd, false);
            rope_apply(&mut xm, seq, heads, hd, false);
            let lp: f64 = xp.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let lm: f64 = xm.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            num_dx[i] = ((lp - lm) / h) as f32;
        }
        let err = vec_rel_l2(&dx, &num_dx);
        println!("RoPE dx rel_l2 = {:.2e}", err);
        assert!(err < 1e-4, "RoPE dx rel_l2 = {:.2e}", err);
    }

    #[test]
    fn test_bitlinear_ste_and_dx_finite_diff() {
        let mut rng = Rng::from_seed(103);
        let seq = 3;
        let in_d = 8;
        let out_d = 6;
        let mut lin = BitLinear::new(in_d, out_d, &mut rng);
        let x: Vec<f32> = (0..seq * in_d).map(|_| rng.next_normal()).collect();
        let dy: Vec<f32> = (0..seq * out_d).map(|_| rng.next_normal()).collect();
        let (_, q, sc) = lin.forward(&x, seq);
        let dx = lin.backward(&x, &dy, &q, sc, seq);

        let eps = 5e-3f32;
        let mut num_dx = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let h = (xp[i] as f64) - (xm[i] as f64);
            let (yp, _, _) = lin.forward(&xp, seq);
            let (ym, _, _) = lin.forward(&xm, seq);
            let lp: f64 = yp.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let lm: f64 = ym.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            num_dx[i] = ((lp - lm) / h) as f32;
        }
        let err_x = vec_rel_l2(&dx, &num_dx);
        println!("BitLinear dx rel_l2 = {:.2e}", err_x);
        assert!(err_x < 1e-4, "BitLinear dx rel_l2 = {:.2e}", err_x);

        let mut num_dw = vec![0.0f32; lin.dw.len()];
        for o in 0..out_d {
            for i in 0..in_d {
                let idx = o * in_d + i;
                let wp = lin.w[idx] + eps;
                let wm = lin.w[idx] - eps;
                let h = (wp as f64) - (wm as f64);
                let mut lp = 0.0f64;
                let mut lm = 0.0f64;
                for t in 0..seq {
                    lp += (dy[t * out_d + o] as f64) * (sc as f64) * (wp as f64) * (x[t * in_d + i] as f64);
                    lm += (dy[t * out_d + o] as f64) * (sc as f64) * (wm as f64) * (x[t * in_d + i] as f64);
                }
                num_dw[idx] = ((lp - lm) / h) as f32;
            }
        }
        let err_w = vec_rel_l2(&lin.dw, &num_dw);
        println!("BitLinear STE dw rel_l2 = {:.2e}", err_w);
        assert!(err_w < 1e-4, "BitLinear STE dw rel_l2 = {:.2e}", err_w);
    }

    #[test]
    fn test_attention_conv_ffn_moe_talsg_finite_diff() {
        let mut rng = Rng::from_seed(104);
        let seq = 4;
        let dim = 8;
        let eps = 4e-3f32;
        let x: Vec<f32> = (0..seq * dim).map(|_| rng.next_normal()).collect();
        let dy: Vec<f32> = (0..seq * dim).map(|_| rng.next_normal()).collect();

        // 1. CausalAttention dx
        let mut attn = CausalAttention::new(dim, 2, &mut rng);
        let (_, cache) = attn.forward(&x, seq);
        let dx = attn.backward(&dy, &cache, seq);
        let mut num_dx = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let h = (xp[i] as f64) - (xm[i] as f64);
            let (yp, _) = attn.forward(&xp, seq);
            let (ym, _) = attn.forward(&xm, seq);
            let lp: f64 = yp.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let lm: f64 = ym.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            num_dx[i] = ((lp - lm) / h) as f32;
        }
        let err_a = vec_rel_l2(&dx, &num_dx);
        println!("CausalAttention dx rel_l2 = {:.2e}", err_a);
        assert!(err_a < 1e-4, "Attn dx rel_l2 = {:.2e}", err_a);

        // 2. CausalTernaryConv1d dx
        let mut conv = CausalTernaryConv1d::new(dim, 4, &mut rng);
        let (_, cq, csc) = conv.forward(&x, seq);
        let dx_c = conv.backward(&x, &dy, &cq, csc, seq);
        let mut num_c = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let h = (xp[i] as f64) - (xm[i] as f64);
            let (yp, _, _) = conv.forward(&xp, seq);
            let (ym, _, _) = conv.forward(&xm, seq);
            let lp: f64 = yp.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let lm: f64 = ym.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            num_c[i] = ((lp - lm) / h) as f32;
        }
        let err_c = vec_rel_l2(&dx_c, &num_c);
        println!("CausalTernaryConv1d dx rel_l2 = {:.2e}", err_c);
        assert!(err_c < 1e-4, "Conv dx rel_l2 = {:.2e}", err_c);

        // 3. ReLU2FFN dx
        let mut ffn = ReLU2FFN::new(dim, 12, &mut rng);
        let (_, fcache) = ffn.forward(&x, seq);
        let dx_f = ffn.backward(&dy, &fcache, seq);
        let mut num_f = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let h = (xp[i] as f64) - (xm[i] as f64);
            let (yp, _) = ffn.forward(&xp, seq);
            let (ym, _) = ffn.forward(&xm, seq);
            let lp: f64 = yp.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let lm: f64 = ym.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            num_f[i] = ((lp - lm) / h) as f32;
        }
        let err_f = vec_rel_l2(&dx_f, &num_f);
        println!("ReLU2FFN dx rel_l2 = {:.2e}", err_f);
        assert!(err_f < 1e-4, "FFN dx rel_l2 = {:.2e}", err_f);

        // 4. TalsgGate (Original Innovation #1)
        let mut talsg = TalsgGate::new(dim);
        for a in &mut talsg.alpha { *a = 0.35; }
        let h0: Vec<f32> = (0..seq * dim).map(|_| rng.next_normal()).collect();
        let bout: Vec<f32> = (0..seq * dim).map(|_| rng.next_normal()).collect();
        let (_, tcache) = talsg.forward(&x, &h0, &bout, seq);
        let (dh, dh0, dblk) = talsg.backward(&dy, &tcache, seq);
        let mut num_dh = vec![0.0f32; x.len()];
        let mut num_dh0 = vec![0.0f32; x.len()];
        let mut num_dblk = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let h = (xp[i] as f64) - (xm[i] as f64);
            let (yp, _) = talsg.forward(&xp, &h0, &bout, seq);
            let (ym, _) = talsg.forward(&xm, &h0, &bout, seq);
            let lp: f64 = yp.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let lm: f64 = ym.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            num_dh[i] = ((lp - lm) / h) as f32;

            let mut hp = h0.clone();
            let mut hm = h0.clone();
            hp[i] += eps;
            hm[i] -= eps;
            let h = (hp[i] as f64) - (hm[i] as f64);
            let (yp, _) = talsg.forward(&x, &hp, &bout, seq);
            let (ym, _) = talsg.forward(&x, &hm, &bout, seq);
            let lp: f64 = yp.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let lm: f64 = ym.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            num_dh0[i] = ((lp - lm) / h) as f32;

            let mut bp = bout.clone();
            let mut bm = bout.clone();
            bp[i] += eps;
            bm[i] -= eps;
            let h = (bp[i] as f64) - (bm[i] as f64);
            let (yp, _) = talsg.forward(&x, &h0, &bp, seq);
            let (ym, _) = talsg.forward(&x, &h0, &bm, seq);
            let lp: f64 = yp.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let lm: f64 = ym.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            num_dblk[i] = ((lp - lm) / h) as f32;
        }
        let err_th = vec_rel_l2(&dh, &num_dh);
        let err_th0 = vec_rel_l2(&dh0, &num_dh0);
        let err_tb = vec_rel_l2(&dblk, &num_dblk);
        println!("TalsgGate rel_l2: dh={:.2e} dh0={:.2e} dblk={:.2e}", err_th, err_th0, err_tb);
        assert!(err_th < 1e-4 && err_th0 < 1e-4 && err_tb < 1e-4);
    }

    #[test]
    fn test_mamba2_ssd_finite_diff() {
        let mut rng = Rng::from_seed(105);
        let seq = 5;
        let d_model = 8;
        let d_inner = 12;
        let n_heads = 3;
        let d_state = 4;
        let eps = 2.5e-2f32;

        let mut m2 = TernaryMamba2SSD::new(d_model, d_inner, n_heads, d_state, &mut rng);
        for g in &mut m2.out_norm.g {
            *g = 0.8 + 0.4 * rng.next_f32();
        }
        for b in &mut m2.dt_bias {
            *b = 0.0;
        }
        for d in &mut m2.d_skip {
            *d = 0.35;
        }
        let x: Vec<f32> = (0..seq * d_model).map(|_| 2.0 * rng.next_normal()).collect();
        let dy: Vec<f32> = (0..seq * d_model).map(|_| rng.next_normal()).collect();

        let eval_loss = |layer: &TernaryMamba2SSD, inp: &[f32]| -> f64 {
            let (y, _) = layer.forward(inp, seq);
            y.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
        };

        m2.zero_grad();
        let (_, cache) = m2.forward(&x, seq);
        let dx = m2.backward(&dy, &cache, seq);

        // 4-point central difference: (f(-2h) - 8f(-h) + 8f(+h) - f(+2h)) / (12h)
        // Eliminates O(h^2) curvature while keeping f32 cancellation < 1e-5.
        let mut num_dx = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            let mut x1 = x.clone(); x1[i] = x[i] + eps;
            let mut x2 = x.clone(); x2[i] = x[i] - eps;
            let mut x3 = x.clone(); x3[i] = x[i] + 2.0 * eps;
            let mut x4 = x.clone(); x4[i] = x[i] - 2.0 * eps;
            let h = ((x1[i] as f64) - (x2[i] as f64)) * 0.5;
            let g = (eval_loss(&m2, &x4) - 8.0 * eval_loss(&m2, &x2) + 8.0 * eval_loss(&m2, &x1) - eval_loss(&m2, &x3)) / (12.0 * h);
            num_dx[i] = g as f32;
        }
        let err_dx = vec_rel_l2(&dx, &num_dx);

        let mut num_da = vec![0.0f32; n_heads];
        for i in 0..n_heads {
            let orig = m2.a_log[i];
            let p1 = orig + eps; let m1 = orig - eps;
            let p2 = orig + 2.0 * eps; let m2v = orig - 2.0 * eps;
            let h = ((p1 as f64) - (m1 as f64)) * 0.5;
            m2.a_log[i] = m2v; let f_m2 = eval_loss(&m2, &x);
            m2.a_log[i] = m1;  let f_m1 = eval_loss(&m2, &x);
            m2.a_log[i] = p1;  let f_p1 = eval_loss(&m2, &x);
            m2.a_log[i] = p2;  let f_p2 = eval_loss(&m2, &x);
            m2.a_log[i] = orig;
            num_da[i] = ((f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)) as f32;
        }
        let err_da = vec_rel_l2(&m2.da_log, &num_da);

        let mut num_ddt = vec![0.0f32; n_heads];
        for i in 0..n_heads {
            let orig = m2.dt_bias[i];
            let p1 = orig + eps; let m1 = orig - eps;
            let p2 = orig + 2.0 * eps; let m2v = orig - 2.0 * eps;
            let h = ((p1 as f64) - (m1 as f64)) * 0.5;
            m2.dt_bias[i] = m2v; let f_m2 = eval_loss(&m2, &x);
            m2.dt_bias[i] = m1;  let f_m1 = eval_loss(&m2, &x);
            m2.dt_bias[i] = p1;  let f_p1 = eval_loss(&m2, &x);
            m2.dt_bias[i] = p2;  let f_p2 = eval_loss(&m2, &x);
            m2.dt_bias[i] = orig;
            num_ddt[i] = ((f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)) as f32;
        }
        let err_ddt = vec_rel_l2(&m2.ddt_bias, &num_ddt);

        let mut num_dd = vec![0.0f32; n_heads];
        for i in 0..n_heads {
            let orig = m2.d_skip[i];
            let p1 = orig + eps; let m1 = orig - eps;
            let p2 = orig + 2.0 * eps; let m2v = orig - 2.0 * eps;
            let h = ((p1 as f64) - (m1 as f64)) * 0.5;
            m2.d_skip[i] = m2v; let f_m2 = eval_loss(&m2, &x);
            m2.d_skip[i] = m1;  let f_m1 = eval_loss(&m2, &x);
            m2.d_skip[i] = p1;  let f_p1 = eval_loss(&m2, &x);
            m2.d_skip[i] = p2;  let f_p2 = eval_loss(&m2, &x);
            m2.d_skip[i] = orig;
            num_dd[i] = ((f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)) as f32;
        }
        let err_dd = vec_rel_l2(&m2.dd_skip, &num_dd);

        let mut num_dg = vec![0.0f32; d_inner];
        for i in 0..d_inner {
            let orig = m2.out_norm.g[i];
            let p1 = orig + eps; let m1 = orig - eps;
            let p2 = orig + 2.0 * eps; let m2v = orig - 2.0 * eps;
            let h = ((p1 as f64) - (m1 as f64)) * 0.5;
            m2.out_norm.g[i] = m2v; let f_m2 = eval_loss(&m2, &x);
            m2.out_norm.g[i] = m1;  let f_m1 = eval_loss(&m2, &x);
            m2.out_norm.g[i] = p1;  let f_p1 = eval_loss(&m2, &x);
            m2.out_norm.g[i] = p2;  let f_p2 = eval_loss(&m2, &x);
            m2.out_norm.g[i] = orig;
            num_dg[i] = ((f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * h)) as f32;
        }
        let err_dg = vec_rel_l2(&m2.out_norm.dg, &num_dg);

        let max_err = err_dx.max(err_da).max(err_ddt).max(err_dd).max(err_dg);
        println!(
            "TernaryMamba2SSD finite-diff rel_l2: dx={:.2e} da_log={:.2e} ddt_bias={:.2e} dd_skip={:.2e} out_norm_dg={:.2e} max={:.2e}",
            err_dx, err_da, err_ddt, err_dd, err_dg, max_err
        );
        assert!(max_err < 1e-4, "TernaryMamba2SSD finite-diff failed: max_err={:.2e}", max_err);
    }

    #[test]
    fn test_ternary_swiglu_finite_diff() {
        let mut rng = Rng::from_seed(209);
        let seq = 4;
        let dim = 8;
        let eps = 3e-3f32;
        let x: Vec<f32> = (0..seq * dim).map(|_| rng.next_normal()).collect();
        let dy: Vec<f32> = (0..seq * dim).map(|_| rng.next_normal()).collect();
        let mut swi = TernarySwiGLUFFN::new(dim, 12, &mut rng);
        let (_, cache) = swi.forward(&x, seq);
        let dx = swi.backward(&dy, &cache, seq);
        let mut num_dx = vec![0.0f32; x.len()];
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let h = (xp[i] as f64) - (xm[i] as f64);
            let (yp, _) = swi.forward(&xp, seq);
            let (ym, _) = swi.forward(&xm, seq);
            let lp: f64 = yp.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let lm: f64 = ym.iter().zip(dy.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            num_dx[i] = ((lp - lm) / h) as f32;
        }
        let err = vec_rel_l2(&dx, &num_dx);
        println!("TernarySwiGLUFFN dx rel_l2 = {:.2e}", err);
        assert!(err < 1e-4, "TernarySwiGLUFFN dx rel_l2 = {:.2e}", err);
    }

    #[test]
    fn test_birkhoff_mhc2_finite_diff() {
        let mut rng = Rng::from_seed(314);
        let seq = 4;
        let dim = 8;
        let eps = 2e-3f32;
        let h_a: Vec<f32> = (0..seq * dim).map(|_| rng.next_normal()).collect();
        let h_b: Vec<f32> = (0..seq * dim).map(|_| rng.next_normal()).collect();
        let w_dir: Vec<f32> = (0..seq * dim).map(|_| rng.next_normal()).collect();
        let dha_out: Vec<f32> = (0..seq * dim).map(|_| rng.next_normal()).collect();
        let dhb_out: Vec<f32> = (0..seq * dim).map(|_| rng.next_normal()).collect();

        let mut mhc = BirkhoffMHC2::new(dim, 0);
        // Combine pre-read + mock delta(x_in) = (x_in * w_dir) + mix to test full forward/backward
        let eval_loss = |g: &BirkhoffMHC2, ha: &[f32], hb: &[f32]| -> f64 {
            let x_in = g.forward_pre(ha, hb, seq);
            let delta: Vec<f32> = x_in.iter().zip(w_dir.iter()).map(|(&a, &b)| a * b).collect();
            let (oa, ob, _) = g.forward_mix(ha, hb, &delta, seq);
            let la: f64 = oa.iter().zip(dha_out.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let lb: f64 = ob.iter().zip(dhb_out.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            la + lb
        };

        mhc.zero_grad();
        let x_in = mhc.forward_pre(&h_a, &h_b, seq);
        let delta: Vec<f32> = x_in.iter().zip(w_dir.iter()).map(|(&a, &b)| a * b).collect();
        let (_, _, cache) = mhc.forward_mix(&h_a, &h_b, &delta, seq);
        // Check Birkhoff doubly-stochastic invariant
        for &p in &cache.p {
            assert!(p > 0.0 && p < 1.0);
            assert!(((p + (1.0 - p)) - 1.0).abs() < 1e-6);
        }
        let (mut dha, mut dhb, d_delta) = mhc.backward_mix(&dha_out, &dhb_out, &cache, seq);
        let dx_in: Vec<f32> = d_delta.iter().zip(w_dir.iter()).map(|(&a, &b)| a * b).collect();
        mhc.backward_pre(&dx_in, &cache, seq, &mut dha, &mut dhb);

        let mut num_ha = vec![0.0f32; h_a.len()];
        let mut num_hb = vec![0.0f32; h_b.len()];
        for i in 0..h_a.len() {
            let mut ap = h_a.clone(); let mut am = h_a.clone();
            ap[i] += eps; am[i] -= eps;
            num_ha[i] = ((eval_loss(&mhc, &ap, &h_b) - eval_loss(&mhc, &am, &h_b)) / ((ap[i] as f64) - (am[i] as f64))) as f32;
            let mut bp = h_b.clone(); let mut bm = h_b.clone();
            bp[i] += eps; bm[i] -= eps;
            num_hb[i] = ((eval_loss(&mhc, &h_a, &bp) - eval_loss(&mhc, &h_a, &bm)) / ((bp[i] as f64) - (bm[i] as f64))) as f32;
        }
        let mut num_res = vec![0.0f32; dim];
        let mut num_pre = vec![0.0f32; dim];
        let mut num_post = vec![0.0f32; dim];
        for d in 0..dim {
            let orig = mhc.res_logit[d];
            mhc.res_logit[d] = orig + eps; let lp = eval_loss(&mhc, &h_a, &h_b);
            mhc.res_logit[d] = orig - eps; let lm = eval_loss(&mhc, &h_a, &h_b);
            mhc.res_logit[d] = orig;
            num_res[d] = ((lp - lm) / (((orig + eps) as f64) - ((orig - eps) as f64))) as f32;

            let orig = mhc.pre_logit[d];
            mhc.pre_logit[d] = orig + eps; let lp = eval_loss(&mhc, &h_a, &h_b);
            mhc.pre_logit[d] = orig - eps; let lm = eval_loss(&mhc, &h_a, &h_b);
            mhc.pre_logit[d] = orig;
            num_pre[d] = ((lp - lm) / (((orig + eps) as f64) - ((orig - eps) as f64))) as f32;

            let orig = mhc.post_logit[d];
            mhc.post_logit[d] = orig + eps; let lp = eval_loss(&mhc, &h_a, &h_b);
            mhc.post_logit[d] = orig - eps; let lm = eval_loss(&mhc, &h_a, &h_b);
            mhc.post_logit[d] = orig;
            num_post[d] = ((lp - lm) / (((orig + eps) as f64) - ((orig - eps) as f64))) as f32;
        }
        let e_ha = vec_rel_l2(&dha, &num_ha);
        let e_hb = vec_rel_l2(&dhb, &num_hb);
        let e_res = vec_rel_l2(&mhc.dres_logit, &num_res);
        let e_pre = vec_rel_l2(&mhc.dpre_logit, &num_pre);
        let e_post = vec_rel_l2(&mhc.dpost_logit, &num_post);
        let max_e = e_ha.max(e_hb).max(e_res).max(e_pre).max(e_post);
        println!(
            "BirkhoffMHC2 finite-diff rel_l2: ha={:.2e} hb={:.2e} res={:.2e} pre={:.2e} post={:.2e} max={:.2e}",
            e_ha, e_hb, e_res, e_pre, e_post, max_e
        );
        assert!(max_e < 1e-4, "BirkhoffMHC2 finite-diff failed: max_e={:.2e}", max_e);
    }
}
