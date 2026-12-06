#![allow(dead_code)]

#[path = "../rng.rs"]
mod rng;
#[path = "../kernels.rs"]
mod kernels;

use kernels::{
    packed_ternary_matvec_into, quantize_ternary_absmean, PackedTernary, PackedTernary5,
};
use rayon::prelude::*;
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Deterministic xorshift64* PRNG for reproducible benchmark matrices and vectors.
struct BenchRng(u64);

impl BenchRng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_f32_signed(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

// ============================================================================
// 1. PackedTernary5 (1.60 bpw, 5-trits/byte) Fast LUT-Unpack + AVX2 GEMV
// ============================================================================

/// Compile-time/init 256-entry decode table: byte -> 5 ternary weights in {-1, 0, +1}.
fn build_trit5_decode_table() -> [[i8; 5]; 256] {
    let mut tbl = [[0i8; 5]; 256];
    for b in 0..256usize {
        let mut rem = b;
        for k in 0..5 {
            let d = rem % 3;
            rem /= 3;
            tbl[b][k] = match d {
                0 => -1,
                1 => 0,
                _ => 1,
            };
        }
    }
    tbl
}

/// Row-major `PackedTernary5` (1.60 bpw) with per-row byte alignment for fast SIMD GEMV.
struct RowPackedTernary5 {
    rows: usize,
    cols: usize,
    row_bytes: usize,
    scale: f32,
    data: Vec<u8>,
    decode_tbl: [[i8; 5]; 256],
}

impl RowPackedTernary5 {
    fn pack(q: &[i8], rows: usize, cols: usize, scale: f32) -> Self {
        assert_eq!(q.len(), rows * cols);
        let row_bytes = (cols + 4) / 5;
        let mut data = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            let row = &q[r * cols..(r + 1) * cols];
            let dst = &mut data[r * row_bytes..(r + 1) * row_bytes];
            for (c_idx, chunk) in row.chunks(5).enumerate() {
                let mut code: u8 = 0;
                let mut pow: u8 = 1;
                for &v in chunk {
                    let d: u8 = match v {
                        -1 => 0,
                        0 => 1,
                        _ => 2,
                    };
                    code += d * pow;
                    pow = pow.wrapping_mul(3);
                }
                dst[c_idx] = code;
            }
        }
        Self {
            rows,
            cols,
            row_bytes,
            scale,
            data,
            decode_tbl: build_trit5_decode_table(),
        }
    }

    fn byte_size(&self) -> usize {
        self.data.len() + 4
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_row_avx2(&self, x: &[f32], row_data: &[u8]) -> f32 {
        let cols = self.cols;
        let mut acc = _mm256_setzero_ps();
        let zero_ps = _mm256_setzero_ps();
        let sign_bit = _mm256_set1_ps(-0.0f32);
        let one_i32 = _mm256_set1_epi32(1);
        let neg_one_i32 = _mm256_set1_epi32(-1);
        let mut buf = [0i8; 40];
        let mut c = 0usize;
        let mut b_idx = 0usize;
        let xp = x.as_ptr();

        // Decode 8 bytes -> 40 trits -> 5 x 8-wide AVX2 blendv/add_ps
        while c + 40 <= cols {
            for k in 0..8 {
                let d = *self.decode_tbl.get_unchecked(*row_data.get_unchecked(b_idx + k) as usize);
                let base = k * 5;
                buf[base] = d[0];
                buf[base + 1] = d[1];
                buf[base + 2] = d[2];
                buf[base + 3] = d[3];
                buf[base + 4] = d[4];
            }
            let bp = buf.as_ptr();
            for chunk in 0..5 {
                let off = chunk * 8;
                let vx = _mm256_loadu_ps(xp.add(c + off));
                let vx_neg = _mm256_xor_ps(vx, sign_bit);
                let q32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(bp.add(off) as *const __m128i));
                let m_pos = _mm256_castsi256_ps(_mm256_cmpeq_epi32(q32, one_i32));
                let m_neg = _mm256_castsi256_ps(_mm256_cmpeq_epi32(q32, neg_one_i32));
                let t = _mm256_blendv_ps(zero_ps, vx, m_pos);
                let t = _mm256_blendv_ps(t, vx_neg, m_neg);
                acc = _mm256_add_ps(acc, t);
            }
            c += 40;
            b_idx += 8;
        }

        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

        while c < cols {
            let d = self.decode_tbl[row_data[b_idx] as usize];
            for k in 0..5 {
                if c >= cols {
                    break;
                }
                match d[k] {
                    1 => total += *xp.add(c),
                    -1 => total -= *xp.add(c),
                    _ => {}
                }
                c += 1;
            }
            b_idx += 1;
        }
        total * self.scale
    }

    fn matvec_into(&self, x: &[f32], out: &mut [f32], parallel: bool) {
        let rb = self.row_bytes;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let run_chunk = |row_start: usize, y_blk: &mut [f32]| {
            for (k, dst) in y_blk.iter_mut().enumerate() {
                let r = row_start + k;
                let row_data = &self.data[r * rb..(r + 1) * rb];
                if use_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        *dst = self.dot_row_avx2(x, row_data);
                    }
                } else {
                    let mut total = 0.0f32;
                    let mut c = 0usize;
                    for &byte in row_data {
                        let d = self.decode_tbl[byte as usize];
                        for &w in &d {
                            if c >= self.cols {
                                break;
                            }
                            match w {
                                1 => total += x[c],
                                -1 => total -= x[c],
                                _ => {}
                            }
                            c += 1;
                        }
                    }
                    *dst = total * self.scale;
                }
            }
        };

        if parallel && self.rows >= 64 {
            out.par_chunks_mut(64).enumerate().for_each(|(c_idx, y_blk)| {
                run_chunk(c_idx * 64, y_blk);
            });
        } else {
            run_chunk(0, out);
        }
    }
}

// ============================================================================
// 2. Faithful bitnet.cpp TL1 AVX2 LUT Reference Kernel (2.00 bpw, 2-w vpshufb)
// ============================================================================

/// Faithful bitnet.cpp TL1 layout:
/// - Groups 2 ternary weights `(w0, w1) in {-1,0,+1}^2` into a 4-bit LUT index `0..=8`.
/// - Packs 2 indices (4 weights) per byte: low nibble = pair `2p`, high nibble = pair `2p+1`.
/// - Tiles 32 output rows contiguously per pair-group so AVX2 `_mm256_shuffle_epi8`
///   evaluates 32 output rows in a single `vpshufb` instruction.
struct BitNetTL1 {
    rows: usize,
    cols: usize,
    padded_rows: usize,
    n_pair_groups: usize, // ceil(cols / 4)
    scale: f32,
    /// Layout: [tile = padded_rows/32][pair_group = n_pair_groups][32 bytes]
    data: Vec<u8>,
}

impl BitNetTL1 {
    #[inline]
    fn pair_code(w0: i8, w1: i8) -> u8 {
        ((w0 + 1) * 3 + (w1 + 1)) as u8
    }

    fn pack(q: &[i8], rows: usize, cols: usize, scale: f32) -> Self {
        assert_eq!(q.len(), rows * cols);
        let padded_rows = ((rows + 31) / 32) * 32;
        let n_pair_groups = (cols + 3) / 4;
        let n_tiles = padded_rows / 32;
        let mut data = vec![0u8; n_tiles * n_pair_groups * 32];

        for t in 0..n_tiles {
            for pg in 0..n_pair_groups {
                let c0 = pg * 4;
                let dst_off = (t * n_pair_groups + pg) * 32;
                for lane in 0..32 {
                    let r = t * 32 + lane;
                    if r < rows {
                        let base = r * cols;
                        let w0 = if c0 < cols { q[base + c0] } else { 0 };
                        let w1 = if c0 + 1 < cols { q[base + c0 + 1] } else { 0 };
                        let w2 = if c0 + 2 < cols { q[base + c0 + 2] } else { 0 };
                        let w3 = if c0 + 3 < cols { q[base + c0 + 3] } else { 0 };
                        let lo = Self::pair_code(w0, w1);
                        let hi = Self::pair_code(w2, w3);
                        data[dst_off + lane] = lo | (hi << 4);
                    } else {
                        // (0,0) -> code 4
                        data[dst_off + lane] = 4 | (4 << 4);
                    }
                }
            }
        }
        Self {
            rows,
            cols,
            padded_rows,
            n_pair_groups,
            scale,
            data,
        }
    }

    fn byte_size(&self) -> usize {
        self.data.len() + 4
    }

    /// Quantize FP32 activations into safe int8 range `[-63, 63]` and build 16-byte TL1 LUTs.
    fn build_luts(x: &[f32], cols: usize, n_pair_groups: usize) -> (Vec<[i8; 16]>, f32) {
        let mut max_abs = 0.0f32;
        for &v in x.iter().take(cols) {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let act_scale = if max_abs > 1e-12 { max_abs / 63.0 } else { 1.0 };
        let inv_scale = 1.0 / act_scale;

        let n_pairs = n_pair_groups * 2;
        let mut luts = vec![[0i8; 16]; n_pairs];
        for p in 0..n_pairs {
            let c0 = p * 2;
            let a0 = if c0 < cols {
                (x[c0] * inv_scale).round().clamp(-63.0, 63.0) as i8
            } else {
                0
            };
            let a1 = if c0 + 1 < cols {
                (x[c0 + 1] * inv_scale).round().clamp(-63.0, 63.0) as i8
            } else {
                0
            };
            let tbl = &mut luts[p];
            tbl[0] = -a0 - a1;
            tbl[1] = -a0;
            tbl[2] = -a0 + a1;
            tbl[3] = -a1;
            tbl[4] = 0;
            tbl[5] = a1;
            tbl[6] = a0 - a1;
            tbl[7] = a0;
            tbl[8] = a0 + a1;
        }
        (luts, act_scale)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_tile_avx2(
        tile_data: &[u8],
        luts: &[[i8; 16]],
        n_pair_groups: usize,
        combined_scale: f32,
        out_tile: &mut [f32],
    ) {
        let mask_0f = _mm256_set1_epi8(0x0F);
        let mut acc32_0 = _mm256_setzero_si256();
        let mut acc32_1 = _mm256_setzero_si256();
        let mut acc32_2 = _mm256_setzero_si256();
        let mut acc32_3 = _mm256_setzero_si256();

        let dp = tile_data.as_ptr();
        let mut pg = 0usize;
        while pg < n_pair_groups {
            // Flush i16 accumulators every 64 pair-groups (128 pairs * 126 = 16128 < 32767)
            let block_end = (pg + 64).min(n_pair_groups);
            let mut acc16_lo = _mm256_setzero_si256();
            let mut acc16_hi = _mm256_setzero_si256();

            while pg < block_end {
                let w_vec = _mm256_loadu_si256(dp.add(pg * 32) as *const __m256i);
                let idx_lo = _mm256_and_si256(w_vec, mask_0f);
                let idx_hi = _mm256_and_si256(_mm256_srli_epi16(w_vec, 4), mask_0f);

                let lut0_128 = _mm_loadu_si128(luts.get_unchecked(pg * 2).as_ptr() as *const __m128i);
                let lut1_128 = _mm_loadu_si128(luts.get_unchecked(pg * 2 + 1).as_ptr() as *const __m128i);
                let lut0 = _mm256_broadcastsi128_si256(lut0_128);
                let lut1 = _mm256_broadcastsi128_si256(lut1_128);

                let v0 = _mm256_shuffle_epi8(lut0, idx_lo);
                let v1 = _mm256_shuffle_epi8(lut1, idx_hi);

                // Widen low 16 lanes and high 16 lanes from i8 -> i16 and accumulate
                let v0_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0));
                let v0_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v0, 1));
                let v1_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1));
                let v1_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v1, 1));

                acc16_lo = _mm256_add_epi16(acc16_lo, _mm256_add_epi16(v0_lo, v1_lo));
                acc16_hi = _mm256_add_epi16(acc16_hi, _mm256_add_epi16(v0_hi, v1_hi));
                pg += 1;
            }

            acc32_0 = _mm256_add_epi32(acc32_0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_lo)));
            acc32_1 = _mm256_add_epi32(acc32_1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_lo, 1)));
            acc32_2 = _mm256_add_epi32(acc32_2, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_hi)));
            acc32_3 = _mm256_add_epi32(acc32_3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_hi, 1)));
        }

        let mut tmp = [0i32; 32];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc32_0);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(8) as *mut __m256i, acc32_1);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(16) as *mut __m256i, acc32_2);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(24) as *mut __m256i, acc32_3);

        for (i, dst) in out_tile.iter_mut().enumerate() {
            *dst = (tmp[i] as f32) * combined_scale;
        }
    }

    fn matvec_into(&self, x: &[f32], out: &mut [f32], parallel: bool) {
        let (luts, act_scale) = Self::build_luts(x, self.cols, self.n_pair_groups);
        let combined_scale = act_scale * self.scale;
        let tile_bytes = self.n_pair_groups * 32;

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let eval_tile = |t: usize, out_tile: &mut [f32]| {
            let td = &self.data[t * tile_bytes..(t + 1) * tile_bytes];
            if use_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    Self::eval_tile_avx2(td, &luts, self.n_pair_groups, combined_scale, out_tile);
                }
            } else {
                for (lane, dst) in out_tile.iter_mut().enumerate() {
                    let mut sum = 0i32;
                    for pg in 0..self.n_pair_groups {
                        let b = td[pg * 32 + lane];
                        sum += luts[pg * 2][(b & 0x0F) as usize] as i32;
                        sum += luts[pg * 2 + 1][(b >> 4) as usize] as i32;
                    }
                    *dst = (sum as f32) * combined_scale;
                }
            }
        };

        if parallel && self.rows >= 64 {
            out.par_chunks_mut(32).enumerate().for_each(|(t, out_tile)| {
                eval_tile(t, out_tile);
            });
        } else {
            for (t, out_tile) in out.chunks_mut(32).enumerate() {
                eval_tile(t, out_tile);
            }
        }
    }
}

// ============================================================================
// 3. Faithful bitnet.cpp TL2 AVX2 LUT Reference Kernel (1.67 bpw, 3-w vpshufb+vpsignb)
// ============================================================================

/// Faithful bitnet.cpp TL2 sign-symmetric 3-weight LUT layout (5 bits / 3 weights = 1.667 bpw):
/// - 27 ternary triples `(w0, w1, w2)` collapse via sign symmetry into 14 canonical LUT indices `0..=13`
///   plus 1 sign bit (`0 => +1, 1 => -1`).
/// - Tiled 32 output rows per triple-pair (6 weights/iter):
///   - `idx_data`: 32 bytes per pair of triples (low nibble = triple `2g`, high nibble = triple `2g+1`)
///   - `sign_data`: 8 bytes per pair of triples (4 bytes = 32 sign bits for `2g`, 4 bytes = 32 sign bits for `2g+1`)
///   - Total = 40 bytes per 32 rows x 6 weights = 40*8 / 192 = 1.667 bpw!
struct BitNetTL2 {
    rows: usize,
    cols: usize,
    padded_rows: usize,
    n_triple_groups: usize, // ceil(cols / 6)
    scale: f32,
    idx_data: Vec<u8>,  // [tile][triple_group][32 bytes]
    sign_data: Vec<u8>, // [tile][triple_group][8 bytes] (4 bytes lo + 4 bytes hi)
}

impl BitNetTL2 {
    /// Map `(w0, w1, w2) in {-1,0,+1}^3` to `(mag_idx in 0..=13, is_neg: bool)`.
    /// Canonical positive-leading set has the first non-zero element equal to `+1`:
    /// 0: (0,0,0)
    /// 1: (0,0,1)
    /// 2..=4: (0,1,-1..=1)
    /// 5..=13: (1,-1..=1,-1..=1)
    #[inline]
    fn encode_triple(w0: i8, w1: i8, w2: i8) -> (u8, bool) {
        if w0 == 0 && w1 == 0 && w2 == 0 {
            return (0, false);
        }
        let first_nz = if w0 != 0 {
            w0
        } else if w1 != 0 {
            w1
        } else {
            w2
        };
        let is_neg = first_nz < 0;
        let (a, b, c) = if is_neg { (-w0, -w1, -w2) } else { (w0, w1, w2) };
        let idx = if a == 0 && b == 0 {
            1
        } else if a == 0 {
            (2 + (c + 1)) as u8
        } else {
            (5 + (b + 1) * 3 + (c + 1)) as u8
        };
        (idx, is_neg)
    }

    fn pack(q: &[i8], rows: usize, cols: usize, scale: f32) -> Self {
        assert_eq!(q.len(), rows * cols);
        let padded_rows = ((rows + 31) / 32) * 32;
        let n_triple_groups = (cols + 5) / 6;
        let n_tiles = padded_rows / 32;
        let mut idx_data = vec![0u8; n_tiles * n_triple_groups * 32];
        let mut sign_data = vec![0u8; n_tiles * n_triple_groups * 8];

        for t in 0..n_tiles {
            for tg in 0..n_triple_groups {
                let c0 = tg * 6;
                let i_off = (t * n_triple_groups + tg) * 32;
                let s_off = (t * n_triple_groups + tg) * 8;
                let mut s_lo_bits = 0u32;
                let mut s_hi_bits = 0u32;
                for lane in 0..32 {
                    let r = t * 32 + lane;
                    let (lo_idx, lo_neg, hi_idx, hi_neg) = if r < rows {
                        let base = r * cols;
                        let get_w = |c: usize| if c < cols { q[base + c] } else { 0 };
                        let (i0, n0) = Self::encode_triple(get_w(c0), get_w(c0 + 1), get_w(c0 + 2));
                        let (i1, n1) =
                            Self::encode_triple(get_w(c0 + 3), get_w(c0 + 4), get_w(c0 + 5));
                        (i0, n0, i1, n1)
                    } else {
                        (0, false, 0, false)
                    };
                    idx_data[i_off + lane] = lo_idx | (hi_idx << 4);
                    if lo_neg {
                        s_lo_bits |= 1u32 << lane;
                    }
                    if hi_neg {
                        s_hi_bits |= 1u32 << lane;
                    }
                }
                sign_data[s_off..s_off + 4].copy_from_slice(&s_lo_bits.to_le_bytes());
                sign_data[s_off + 4..s_off + 8].copy_from_slice(&s_hi_bits.to_le_bytes());
            }
        }
        Self {
            rows,
            cols,
            padded_rows,
            n_triple_groups,
            scale,
            idx_data,
            sign_data,
        }
    }

    fn byte_size(&self) -> usize {
        self.idx_data.len() + self.sign_data.len() + 4
    }

    /// Quantize FP32 activations into safe int8 range `[-42, 42]` so `|a0|+|a1|+|a2| <= 126 <= 127`.
    fn build_luts(x: &[f32], cols: usize, n_triple_groups: usize) -> (Vec<[i8; 16]>, f32) {
        let mut max_abs = 0.0f32;
        for &v in x.iter().take(cols) {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let act_scale = if max_abs > 1e-12 { max_abs / 42.0 } else { 1.0 };
        let inv_scale = 1.0 / act_scale;

        let n_triples = n_triple_groups * 2;
        let mut luts = vec![[0i8; 16]; n_triples];
        for t in 0..n_triples {
            let c0 = t * 3;
            let q_act = |c: usize| -> i8 {
                if c < cols {
                    (x[c] * inv_scale).round().clamp(-42.0, 42.0) as i8
                } else {
                    0
                }
            };
            let a0 = q_act(c0);
            let a1 = q_act(c0 + 1);
            let a2 = q_act(c0 + 2);
            let tbl = &mut luts[t];
            tbl[0] = 0;
            tbl[1] = a2;
            tbl[2] = a1 - a2;
            tbl[3] = a1;
            tbl[4] = a1 + a2;
            tbl[5] = a0 - a1 - a2;
            tbl[6] = a0 - a1;
            tbl[7] = a0 - a1 + a2;
            tbl[8] = a0 - a2;
            tbl[9] = a0;
            tbl[10] = a0 + a2;
            tbl[11] = a0 + a1 - a2;
            tbl[12] = a0 + a1;
            tbl[13] = a0 + a1 + a2;
        }
        (luts, act_scale)
    }

    /// Expand a 32-bit sign mask into 32 `i8` lanes: bit=0 -> `+1`, bit=1 -> `-1` (for `_mm256_sign_epi8`).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn expand_sign_bits_32(bits: u32) -> __m256i {
        // Broadcast the 4 bytes so each 8-byte lane gets its corresponding byte
        let b_vec = _mm256_set1_epi32(bits as i32);
        let shuf = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        );
        let dup = _mm256_shuffle_epi8(b_vec, shuf);
        let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        let tested = _mm256_and_si256(dup, bit_mask);
        let is_set = _mm256_cmpeq_epi8(tested, bit_mask); // 0xFF (-1) if neg, 0x00 if pos
        // Map 0xFF -> -1, 0x00 -> +1: (is_set | 1) gives -1 when 0xFF, +1 when 0x00!
        _mm256_or_si256(is_set, _mm256_set1_epi8(1))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_tile_avx2(
        idx_tile: &[u8],
        sign_tile: &[u8],
        luts: &[[i8; 16]],
        n_triple_groups: usize,
        combined_scale: f32,
        out_tile: &mut [f32],
    ) {
        let mask_0f = _mm256_set1_epi8(0x0F);
        let mut acc32_0 = _mm256_setzero_si256();
        let mut acc32_1 = _mm256_setzero_si256();
        let mut acc32_2 = _mm256_setzero_si256();
        let mut acc32_3 = _mm256_setzero_si256();

        let ip = idx_tile.as_ptr();
        let sp = sign_tile.as_ptr();
        let mut tg = 0usize;

        while tg < n_triple_groups {
            let block_end = (tg + 64).min(n_triple_groups);
            let mut acc16_lo = _mm256_setzero_si256();
            let mut acc16_hi = _mm256_setzero_si256();

            while tg < block_end {
                let w_vec = _mm256_loadu_si256(ip.add(tg * 32) as *const __m256i);
                let idx_lo = _mm256_and_si256(w_vec, mask_0f);
                let idx_hi = _mm256_and_si256(_mm256_srli_epi16(w_vec, 4), mask_0f);

                let lut0_128 = _mm_loadu_si128(luts.get_unchecked(tg * 2).as_ptr() as *const __m128i);
                let lut1_128 = _mm_loadu_si128(luts.get_unchecked(tg * 2 + 1).as_ptr() as *const __m128i);
                let lut0 = _mm256_broadcastsi128_si256(lut0_128);
                let lut1 = _mm256_broadcastsi128_si256(lut1_128);

                let s_lo_bits = (sp.add(tg * 8) as *const u32).read_unaligned();
                let s_hi_bits = (sp.add(tg * 8 + 4) as *const u32).read_unaligned();
                let s_lo = Self::expand_sign_bits_32(s_lo_bits);
                let s_hi = Self::expand_sign_bits_32(s_hi_bits);

                let v0 = _mm256_sign_epi8(_mm256_shuffle_epi8(lut0, idx_lo), s_lo);
                let v1 = _mm256_sign_epi8(_mm256_shuffle_epi8(lut1, idx_hi), s_hi);

                let v0_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0));
                let v0_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v0, 1));
                let v1_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1));
                let v1_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v1, 1));

                acc16_lo = _mm256_add_epi16(acc16_lo, _mm256_add_epi16(v0_lo, v1_lo));
                acc16_hi = _mm256_add_epi16(acc16_hi, _mm256_add_epi16(v0_hi, v1_hi));
                tg += 1;
            }

            acc32_0 = _mm256_add_epi32(acc32_0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_lo)));
            acc32_1 = _mm256_add_epi32(acc32_1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_lo, 1)));
            acc32_2 = _mm256_add_epi32(acc32_2, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_hi)));
            acc32_3 = _mm256_add_epi32(acc32_3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_hi, 1)));
        }

        let mut tmp = [0i32; 32];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc32_0);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(8) as *mut __m256i, acc32_1);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(16) as *mut __m256i, acc32_2);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(24) as *mut __m256i, acc32_3);

        for (i, dst) in out_tile.iter_mut().enumerate() {
            *dst = (tmp[i] as f32) * combined_scale;
        }
    }

    fn matvec_into(&self, x: &[f32], out: &mut [f32], parallel: bool) {
        let (luts, act_scale) = Self::build_luts(x, self.cols, self.n_triple_groups);
        let combined_scale = act_scale * self.scale;
        let idx_stride = self.n_triple_groups * 32;
        let sign_stride = self.n_triple_groups * 8;

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let eval_tile = |t: usize, out_tile: &mut [f32]| {
            let it = &self.idx_data[t * idx_stride..(t + 1) * idx_stride];
            let st = &self.sign_data[t * sign_stride..(t + 1) * sign_stride];
            if use_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    Self::eval_tile_avx2(it, st, &luts, self.n_triple_groups, combined_scale, out_tile);
                }
            } else {
                for (lane, dst) in out_tile.iter_mut().enumerate() {
                    let mut sum = 0i32;
                    for tg in 0..self.n_triple_groups {
                        let b = it[tg * 32 + lane];
                        let s_lo = u32::from_le_bytes(st[tg * 8..tg * 8 + 4].try_into().unwrap());
                        let s_hi = u32::from_le_bytes(st[tg * 8 + 4..tg * 8 + 8].try_into().unwrap());
                        let v0 = luts[tg * 2][(b & 0x0F) as usize] as i32;
                        let v1 = luts[tg * 2 + 1][(b >> 4) as usize] as i32;
                        sum += if ((s_lo >> lane) & 1) != 0 { -v0 } else { v0 };
                        sum += if ((s_hi >> lane) & 1) != 0 { -v1 } else { v1 };
                    }
                    *dst = (sum as f32) * combined_scale;
                }
            }
        };

        if parallel && self.rows >= 64 {
            out.par_chunks_mut(32).enumerate().for_each(|(t, out_tile)| {
                eval_tile(t, out_tile);
            });
        } else {
            for (t, out_tile) in out.chunks_mut(32).enumerate() {
                eval_tile(t, out_tile);
            }
        }
    }
}

// ============================================================================
// Benchmark Harness
// ============================================================================

fn rel_l2_err(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&u, &v) in a.iter().zip(b.iter()) {
        let d = (u - v) as f64;
        num += d * d;
        den += (v as f64) * (v as f64);
    }
    (num / den.max(1e-12)).sqrt()
}

fn time_median_us<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    samples[samples.len() / 2]
}

fn main() {
    let threads = rayon::current_num_threads();
    println!("=== ternary_rust_lab Head-to-Head AVX2 Ternary GEMV Benchmark ===");
    println!(
        "Rayon threads: {} | AVX2 detected: {}",
        threads,
        {
            #[cfg(target_arch = "x86_64")]
            {
                is_x86_feature_detected!("avx2")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        }
    );
    println!(
        "Note: GOPS = (2 * M * N) / latency_s / 1e9; Eff. tok/s (24L) = 1e6 / (latency_us * 7 * 24) [7 linear projections/layer x 24 layers];\n\
         TL1/TL2 timings INCLUDE online FP32->int8 activation quantization & LUT construction on every call.\n"
    );

    let shapes: [(usize, usize, usize, usize); 4] = [
        (160, 432, 40, 200),    // TernaryApexV4 FFN (L1-resident)
        (2048, 2048, 10, 60),   // BitNet-2B attention projection
        (1536, 4096, 10, 50),   // BitNet-2B FFN gate/up projection
        (4096, 4096, 6, 30),    // 7B-class attention projection
    ];

    println!(
        "{:<10} | {:<32} | {:>5} | {:>8} | {:>9} | {:>7} | {:>10} | {:>10} | {:>8}",
        "Shape", "Kernel", "bpw", "Size KB", "Lat (us)", "GOPS", "Proj/s", "Eff tok/s", "RelL2"
    );
    println!("{}", "-".repeat(118));

    let mut sink = 0.0f64;

    for &(rows, cols, warmup, iters) in &shapes {
        let mut rng = BenchRng::new(0x158_CAFE_0000 ^ ((rows as u64) << 16) ^ (cols as u64));
        let w_fp32: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32_signed()).collect();
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32_signed()).collect();
        let (q, scale) = quantize_ternary_absmean(&w_fp32);

        // Exact FP32 reference output
        let mut y_ref = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f32;
            let row = &q[r * cols..(r + 1) * cols];
            for c in 0..cols {
                match row[c] {
                    1 => acc += x[c],
                    -1 => acc -= x[c],
                    _ => {}
                }
            }
            y_ref[r] = acc * scale;
        }

        let packed2 = PackedTernary::pack(&q, rows, cols, scale);
        let packed5_storage = PackedTernary5::pack(&q, rows, cols, scale);
        let packed5 = RowPackedTernary5::pack(&q, rows, cols, scale);
        let tl1 = BitNetTL1::pack(&q, rows, cols, scale);
        let tl2 = BitNetTL2::pack(&q, rows, cols, scale);

        let mut y_out = vec![0.0f32; rows];
        let flops = 2.0 * (rows as f64) * (cols as f64);
        let shape_str = format!("{}x{}", rows, cols);

        // 1. ternary-rust-lab 8-row AVX2 (packed_row8_dot_avx2, 2.00 bpw, FP32 act)
        let lat_row8 = time_median_us(warmup, iters, || {
            packed_ternary_matvec_into(&x, &packed2, &mut y_out);
            sink += y_out[0] as f64;
        });
        let err_row8 = rel_l2_err(&y_out, &y_ref);
        let gops_row8 = flops / (lat_row8 * 1e-6) / 1e9;
        let proj_row8 = 1e6 / lat_row8;
        let tok_row8 = proj_row8 / (7.0 * 24.0);
        println!(
            "{:<10} | {:<32} | {:>5.2} | {:>8.1} | {:>9.1} | {:>7.2} | {:>10.0} | {:>10.2} | {:>8.2e}",
            shape_str,
            "ternary-rust-lab row8 AVX2",
            2.00,
            packed2.byte_size() as f64 / 1024.0,
            lat_row8,
            gops_row8,
            proj_row8,
            tok_row8,
            err_row8
        );

        // 2. ternary-rust-lab PackedTernary5 (1.60 bpw, 5-trits/byte, AVX2 unpack)
        let lat_t5 = time_median_us(warmup, iters, || {
            packed5.matvec_into(&x, &mut y_out, true);
            sink += y_out[0] as f64;
        });
        let err_t5 = rel_l2_err(&y_out, &y_ref);
        let gops_t5 = flops / (lat_t5 * 1e-6) / 1e9;
        let proj_t5 = 1e6 / lat_t5;
        let tok_t5 = proj_t5 / (7.0 * 24.0);
        println!(
            "{:<10} | {:<32} | {:>5.2} | {:>8.1} | {:>9.1} | {:>7.2} | {:>10.0} | {:>10.2} | {:>8.2e}",
            shape_str,
            "ternary-rust-lab PackedTernary5",
            1.60,
            packed5_storage.byte_size() as f64 / 1024.0,
            lat_t5,
            gops_t5,
            proj_t5,
            tok_t5,
            err_t5
        );

        // 3. bitnet.cpp-style TL1 AVX2 LUT (2.00 bpw, 2-w vpshufb, int8 act)
        let lat_tl1 = time_median_us(warmup, iters, || {
            tl1.matvec_into(&x, &mut y_out, true);
            sink += y_out[0] as f64;
        });
        let err_tl1 = rel_l2_err(&y_out, &y_ref);
        let gops_tl1 = flops / (lat_tl1 * 1e-6) / 1e9;
        let proj_tl1 = 1e6 / lat_tl1;
        let tok_tl1 = proj_tl1 / (7.0 * 24.0);
        println!(
            "{:<10} | {:<32} | {:>5.2} | {:>8.1} | {:>9.1} | {:>7.2} | {:>10.0} | {:>10.2} | {:>8.2e}",
            shape_str,
            "bitnet.cpp-ref TL1 AVX2 LUT",
            2.00,
            tl1.byte_size() as f64 / 1024.0,
            lat_tl1,
            gops_tl1,
            proj_tl1,
            tok_tl1,
            err_tl1
        );

        // 4. bitnet.cpp-style TL2 AVX2 LUT (1.67 bpw, 3-w vpshufb+vpsignb, int8 act)
        let lat_tl2 = time_median_us(warmup, iters, || {
            tl2.matvec_into(&x, &mut y_out, true);
            sink += y_out[0] as f64;
        });
        let err_tl2 = rel_l2_err(&y_out, &y_ref);
        let gops_tl2 = flops / (lat_tl2 * 1e-6) / 1e9;
        let proj_tl2 = 1e6 / lat_tl2;
        let tok_tl2 = proj_tl2 / (7.0 * 24.0);
        println!(
            "{:<10} | {:<32} | {:>5.2} | {:>8.1} | {:>9.1} | {:>7.2} | {:>10.0} | {:>10.2} | {:>8.2e}",
            shape_str,
            "bitnet.cpp-ref TL2 AVX2 LUT",
            1.67,
            tl2.byte_size() as f64 / 1024.0,
            lat_tl2,
            gops_tl2,
            proj_tl2,
            tok_tl2,
            err_tl2
        );
        println!("{}", "-".repeat(118));
    }

    // Prevent dead-code elimination of benchmark loop
    if sink.is_nan() {
        eprintln!("NaN detected!");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tl1_tl2_packed5_avx2_parity() {
        let mut rng = BenchRng::new(0xDEAD_BEEF);
        for &(rows, cols) in &[(37, 53), (64, 128), (128, 256)] {
            let w_fp32: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32_signed()).collect();
            let x: Vec<f32> = (0..cols).map(|_| rng.next_f32_signed()).collect();
            let (q, scale) = quantize_ternary_absmean(&w_fp32);

            let mut y_ref = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    match q[r * cols + c] {
                        1 => acc += x[c],
                        -1 => acc -= x[c],
                        _ => {}
                    }
                }
                y_ref[r] = acc * scale;
            }

            let p2 = PackedTernary::pack(&q, rows, cols, scale);
            let mut y2 = vec![0.0f32; rows];
            packed_ternary_matvec_into(&x, &p2, &mut y2);
            assert!(rel_l2_err(&y2, &y_ref) < 1e-5, "row8 parity failed");

            let p5 = RowPackedTernary5::pack(&q, rows, cols, scale);
            let mut y5 = vec![0.0f32; rows];
            p5.matvec_into(&x, &mut y5, false);
            assert!(rel_l2_err(&y5, &y_ref) < 1e-5, "PackedTernary5 parity failed");

            let tl1 = BitNetTL1::pack(&q, rows, cols, scale);
            let mut y_tl1 = vec![0.0f32; rows];
            tl1.matvec_into(&x, &mut y_tl1, false);
            // int8 quantization noise (63 levels) -> ~1-2% relative L2
            assert!(
                rel_l2_err(&y_tl1, &y_ref) < 0.03,
                "TL1 parity failed: {}",
                rel_l2_err(&y_tl1, &y_ref)
            );

            let tl2 = BitNetTL2::pack(&q, rows, cols, scale);
            let mut y_tl2 = vec![0.0f32; rows];
            tl2.matvec_into(&x, &mut y_tl2, false);
            // int8 quantization noise (42 levels) -> ~1.5-3% relative L2
            assert!(
                rel_l2_err(&y_tl2, &y_ref) < 0.04,
                "TL2 parity failed: {}",
                rel_l2_err(&y_tl2, &y_ref)
            );
        }
    }
}
