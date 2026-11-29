# ternary_rust_lab

A pure-Rust, CPU-scale **1.58-bit (`{-1, 0, +1}`) ternary neural network architecture, AVX2/FMA SIMD kernel, and continual-learning testbed**.

`ternary_rust_lab` implements end-to-end ternary training (Straight-Through Estimator + AdamW/Muon), 2-bit packed `.t158` serialization, zero-multiply AVX2/FMA inference kernels, weight-space surgery, and gated closed-loop continual updates with zero Python in the training or inference hot loop (only `rayon` in `Cargo.toml`).

---

## Scope & Limitations

This repository is a **systems, kernel, and continual-learning testbed at CPU scale**—not a general-purpose reasoning model:

- **Toy-scale data regime:** Models are byte-level LMs trained on 400-row public shards (`data/tinystories_train.txt`, `data/gsm8k_train.tsv`) paired with synthetic arithmetic and algorithmic probes.
- **Memorization vs. reasoning:** On the Phase 3a rematch, `TernaryWaveLoopSlim` (0.72M params) reaches `lm_ppl = 1.21` and `heldout = 21.67`, but `arith_exact = 0.00%` and `algo_exact = 4.17%`. Low perplexity here reflects fast small-shard LM fitting rather than emergent general reasoning.
- **Locked evaluation splits:** All reported runs are evaluated against deterministic FNV-1a locked splits:
  - `heldout_n = 128` (`0x1760f1b01332f672`)
  - `retention_n = 300` (`0x376b4bffa12852d3`, expanded from `n = 60` after observing a granularity cliff)

---

## Verified Systems & Kernel Engineering

Measured on a 2-core Intel Xeon Platinum 8481C VM (7.8 GiB RAM, `rustc 1.100.1`, release build):

- **2-bit packed AVX2/FMA inference (`91` -> `2,347 tok/s`):** 4 ternary weights per byte (`{-1, 0, +1}`), eliminating floating-point weight multiplies in `BitLinear` forward passes and lifting single-VM throughput from `91 tok/s` (unoptimized tournament baseline) to `2,347 tok/s` on `TernaryWaveLoopSlim` (`2,184 tok/s` on 2.46M `SparseMoEBitNet`).
- **`6.05x` training speedup:** Vectorized AVX2/FMA forward/backward kernels and cache-friendly layouts across the pure-Rust STE training loop.
- **`12/12` finite-difference gradient checks `< 1e-4`:** Verified end-to-end analytical vs. numerical gradients across `BitLinear`, `RMSNorm`, attention, short-conv, TALSG loop gates, and MoE routing.
- **`0.00e0` `.t158` / `.fp32` parity:** Exact bit-for-bit forward logit parity between full-precision latent checkpoints (`.fp32`) and 2-bit packed ternary checkpoints (`.t158`).
- **Full scalar tail-loop safety:** Every AVX2/FMA SIMD inner loop falls back to an exact scalar tail loop, ensuring correctness for arbitrary hidden/vocab/expert dimensions (not restricted to multiples of 8 or 32).

---

## Ternary-Specific Architectural & Continual-Learning Adaptations

Rather than claiming new foundational paradigms, the lab evaluates three ternary-specific adaptations of established mechanisms:

1. **TALSG (Ternary Anchored Loop-Stability Gate)** — *ternary adaptation of gated residual loops.* Uses a depth-conditioned per-channel contraction gate $g_t = \sigma(u_t + v_t \cdot \mathrm{RMSNorm}(h_t))$ and an input-anchor skip $\alpha_t (h_0 - h_t)$ to damp norm drift and limit cycles in recurrent 1.58-bit blocks at `< 0.22%` parameter overhead.
2. **WaveLoop + DZR (Ternary WaveLoop + Dead-Zone Revival)** — *ternary adaptation of parallel short-convolution + attention.* Runs a zero-multiply causal depthwise ternary short-conv ($k=4$) in parallel with causal attention inside a TALSG-gated looped block, paired with a Dead-Zone Revival heuristic that nudges zero-trapped STE weights via deterministic sign-aligned momentum kicks.
3. **RI-TSL (Retention-Importance Ternary Sign-Lock)** — *ternary adaptation of Fisher/EWC-style importance locking.* Computes gradient-magnitude importance scores on a calibration split and locks the top-$p\%$ retention-critical ternary signs during non-gradient weight surgery and closed-loop RSI updates to enforce `< 1.0 pp` retention drift.

---

## Phase 3a Rematch Comparison

Protocol: `1,000` steps, `bs = 6`, `lr = 8.0e-3`, locked `heldout_n = 128` (`0x1760f1b01332f672`) and `retention_n = 300` (`0x376b4bffa12852d3`).

| Architecture | Params | Dev Score | Heldout Score | Arith Exact | Algo Exact | LM PPL | Retention (`n=300`) | Peak CPU tok/s | Wall Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SparseMoEBitNet` | 2,460,928 (2.46M) | 3.38 | 2.39 | 0.00% | 0.00% | 10.75 | 0.00% | 1,383 | 121.6s |
| `TernaryWaveLoopSlim` | 719,712 (0.72M) | 23.33 | 21.67 | 0.00% | 4.17% | 1.21 | 3.00% | 2,347 | 110.3s |
| `BaselineBitNetSlim` (matched control) | 719,808 (0.72M) | 5.73 | 4.17 | 2.08% | 2.08% | 10.28 | 0.33% | 2,299 | 72.7s |

*Note: `TernaryWaveLoopSlim` packs to `298.6 KB` (`weights/rematch_waveloop_best.t158`) vs. `751.0 KB` for `SparseMoEBitNet` (`weights/rematch_moe_best.t158`).*

---

## Engineering Findings & Negative Results

All accepted and reverted runs are logged verbatim in [`experiments.tsv`](experiments.tsv):

- **Absmean reload shrinkage bug (`scale / p_nz`):** Early `.t158` reload logic reconstructed latent weights directly from quantized ternary values `q * scale`, which shrank the effective absmean scale on subsequent re-quantization by the non-zero density `p_nz` (drifting perplexity from `6.53` to `8.57` across a save/load round-trip). Dividing reconstructed non-zero weights by `p_nz` (and storing exact latent `.fp32` state when resuming training) restored exact `0.00e0` reload parity.
- **`n = 60` retention granularity cliff:** On the original 60-item retention split (`0x6c329329ea3a995b`), a single flipped example moved retention by `1.67 pp`, immediately tripping the `1.0 pp` drift gate (causing valid distillation and surgery candidates such as `distill_d3_adamw_s2`, `distill_d4_ritsl`, and `S4` to revert on 1-item noise). Expanding the locked retention split to `n = 300` (`0x376b4bffa12852d3`) reduced single-item granularity to `0.33 pp`.
- **`bs = 2` STE sign-thrashing:** In the `scale_moe2m` scaling runs (`s1000`–`s4000`), training with `bs = 2` and `lr = 5.0e-3` caused persistent STE sign oscillations, stalling heldout score at `1.42–2.55` (`lm_ppl = 14.94–18.09`) over 4,000 steps. Raising batch size to `bs = 6` stabilized ternary sign updates across both architectures.
- **Reverted weight-surgery & closed-loop RSI runs:** Under the strict gate (heldout improvement + `<= 1.0 pp` retention drift), most naive sign-flip edits in Phase 4 (`S1`–`S4` in early sweeps, plus `edit4_moe_down_contrastive_128`) and early Phase 5 RSI generations (`RSI1`–`RSI3`) degraded either heldout score or retention and were automatically reverted. Only contrastive `attn.wo` micro-edits + dead-neuron revival (`S2`/`S3`/`S5`, 612 kept flips) and `RSI4` (`heldout 4.98 -> 5.77`, `0.00 pp` drift) passed the gate.

---

## Quickstart (Build, Test, Verify, Infer)

Enable native AVX2/FMA codegen with `RUSTFLAGS="-C target-cpu=native"`:

```bash
# 1. Build release binary (AVX2/FMA enabled)
RUSTFLAGS="-C target-cpu=native" cargo build --release

# 2. Run finite-difference gradient checks & .t158/.fp32 parity tests
RUSTFLAGS="-C target-cpu=native" cargo test --release

# 3. Verify locked benchmark checksums and evaluate a packed .t158 checkpoint
RUSTFLAGS="-C target-cpu=native" cargo run --release -- verify weights/rematch_waveloop_best.t158

# 4. Run greedy inference from a packed 1.58-bit checkpoint
RUSTFLAGS="-C target-cpu=native" cargo run --release -- infer weights/rematch_waveloop_best.t158 "CALC (12+8)*3-5 => "
```

---

## References

- [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764)
- [BitNet b1.58 2B4T Technical Report](https://arxiv.org/html/2504.12285v1)
- [Bitnet.cpp: Efficient Edge Inference for Ternary LLMs](https://arxiv.org/html/2502.11880v1)
- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)
- [DeepLoop: Depth Scaling for Looped Transformers](https://arxiv.org/html/2607.13491v2)
- [Looped Weight-Space Programming: LLM-Written Transformers](https://mbzuai-oryx.github.io/LoopedWSP/)
- [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
- [Why Do Neural Networks Forget: A Study of Collapse in Continual Learning](https://arxiv.org/abs/2603.04580)
