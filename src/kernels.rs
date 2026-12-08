use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// 2-bit packed ternary matrix: 4 ternary weights {-1, 0, +1} per byte.
/// Encoding per 2-bit slot: 0b00 => 0, 0b01 => +1, 0b10 => -1.
#[derive(Clone, Debug)]
pub struct PackedTernary {
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
    pub data: Vec<u8>,
}

impl PackedTernary {
    pub fn pack(q: &[i8], rows: usize, cols: usize, scale: f32) -> Self {
        assert_eq!(q.len(), rows * cols);
        let packed_len = (q.len() + 3) / 4;
        let mut data = vec![0u8; packed_len];
        for (idx, &val) in q.iter().enumerate() {
            let code: u8 = match val {
                1 => 0b01,
                -1 => 0b10,
                _ => 0b00,
            };
            data[idx >> 2] |= code << ((idx & 3) * 2);
        }
        Self {
            rows,
            cols,
            scale,
            data,
        }
    }

    pub fn unpack(&self) -> Vec<i8> {
        let total = self.rows * self.cols;
        let mut out = vec![0i8; total];
        for idx in 0..total {
            let code = (self.data[idx >> 2] >> ((idx & 3) * 2)) & 0b11;
            out[idx] = match code {
                0b01 => 1,
                0b10 => -1,
                _ => 0,
            };
        }
        out
    }

    pub fn byte_size(&self) -> usize {
        self.data.len() + 4
    }
}


/// D5 Track #42: Ultra-compact 5-trits-in-1-byte packing (3^5 = 243 < 256 -> 1.60 bits/weight, 20% smaller than 2-bit).
#[derive(Clone, Debug)]
pub struct PackedTernary5 {
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
    pub data: Vec<u8>,
}

impl PackedTernary5 {
    pub fn pack(q: &[i8], rows: usize, cols: usize, scale: f32) -> Self {
        assert_eq!(q.len(), rows * cols);
        let packed_len = (q.len() + 4) / 5;
        let mut data = vec![0u8; packed_len];
        for (chunk_idx, chunk) in q.chunks(5).enumerate() {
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
            data[chunk_idx] = code;
        }
        Self { rows, cols, scale, data }
    }

    pub fn unpack(&self) -> Vec<i8> {
        let total = self.rows * self.cols;
        let mut out = vec![0i8; total];
        for (chunk_idx, &byte) in self.data.iter().enumerate() {
            let base = chunk_idx * 5;
            let trits = &LUT5_I8[byte as usize];
            let end = (base + 5).min(total);
            for idx in base..end {
                out[idx] = trits[idx - base];
            }
        }
        out
    }

    pub fn byte_size(&self) -> usize {
        self.data.len() + 4
    }
}

/// Compile-time 256-entry L1-resident LUT decoding 1 packed 5-trit byte -> 5 ternary weights in {-1, 0, +1}.
const fn build_lut5_i8() -> [[i8; 5]; 256] {
    let mut table = [[0i8; 5]; 256];
    let mut code = 0usize;
    while code < 243 {
        let mut rem = code;
        let mut k = 0usize;
        while k < 5 {
            let d = rem % 3;
            rem /= 3;
            table[code][k] = if d == 0 {
                -1
            } else if d == 1 {
                0
            } else {
                1
            };
            k += 1;
        }
        code += 1;
    }
    table
}

static LUT5_I8: [[i8; 5]; 256] = build_lut5_i8();

/// 32-byte aligned 256-entry L1-resident FP32 LUT (8 KB) for AVX2/FMA 5-trit decode.
/// Lanes 0..5 hold {-1.0, 0.0, +1.0}; lanes 5..8 are padded with 0.0 so a single
/// `_mm256_fmadd_ps(vw, vx, acc)` accumulates 5 weights with zero lane contamination.
#[repr(C, align(32))]
struct Lut5F32([[f32; 8]; 256]);

const fn build_lut5_f32() -> Lut5F32 {
    let mut table = [[0.0f32; 8]; 256];
    let mut code = 0usize;
    while code < 243 {
        let mut rem = code;
        let mut k = 0usize;
        while k < 5 {
            let d = rem % 3;
            rem /= 3;
            table[code][k] = if d == 0 {
                -1.0
            } else if d == 1 {
                0.0
            } else {
                1.0
            };
            k += 1;
        }
        code += 1;
    }
    Lut5F32(table)
}

static LUT5_F32: Lut5F32 = build_lut5_f32();


/// BitNet b1.58 absmean ternary quantization:
/// gamma = mean(|W|), W_q = round_clip(W / gamma, -1, 1) in {-1, 0, +1}.
pub fn quantize_ternary_absmean(w: &[f32]) -> (Vec<i8>, f32) {
    let n = w.len().max(1) as f32;
    let sum_abs: f32 = w.iter().map(|v| v.abs()).sum();
    let gamma = (sum_abs / n).max(1e-5);
    let inv_gamma = 1.0 / gamma;
    let mut q = vec![0i8; w.len()];
    for (dst, &val) in q.iter_mut().zip(w.iter()) {
        let scaled = val * inv_gamma;
        *dst = if scaled >= 0.5 {
            1
        } else if scaled <= -0.5 {
            -1
        } else {
            0
        };
    }
    (q, gamma)
}

/// Scalar reference ternary matmul: Y[t, o] = scale * sum_i X[t, i] * Q[o, i]
pub fn ternary_matmul_scalar_ref(
    x: &[f32],
    q: &[i8],
    scale: f32,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; seq_len * out_dim];
    for t in 0..seq_len {
        let x_row = &x[t * in_dim..(t + 1) * in_dim];
        let y_row = &mut y[t * out_dim..(t + 1) * out_dim];
        for o in 0..out_dim {
            let q_row = &q[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0f32;
            for i in 0..in_dim {
                match q_row[i] {
                    1 => acc += x_row[i],
                    -1 => acc -= x_row[i],
                    _ => {}
                }
            }
            y_row[o] = acc * scale;
        }
    }
    y
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// 4-row register-blocked AVX2 pure add/sub ternary dot products:
/// Loads vx once and accumulates 4 output rows simultaneously (4x less X bandwidth, zero float multiplies).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ternary_dot4_avx2(
    x: &[f32],
    q0: &[i8],
    q1: &[i8],
    q2: &[i8],
    q3: &[i8],
) -> (f32, f32, f32, f32) {
    let len = x.len();
    let mut p0 = _mm256_setzero_ps();
    let mut n0 = _mm256_setzero_ps();
    let mut p1 = _mm256_setzero_ps();
    let mut n1 = _mm256_setzero_ps();
    let mut p2 = _mm256_setzero_ps();
    let mut n2 = _mm256_setzero_ps();
    let mut p3 = _mm256_setzero_ps();
    let mut n3 = _mm256_setzero_ps();

    let one = _mm256_set1_epi32(1);
    let neg_one = _mm256_set1_epi32(-1);

    let xp = x.as_ptr();
    let qp0 = q0.as_ptr();
    let qp1 = q1.as_ptr();
    let qp2 = q2.as_ptr();
    let qp3 = q3.as_ptr();
    let mut i = 0usize;

    while i + 8 <= len {
        let vx = _mm256_loadu_ps(xp.add(i));

        let vq0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(qp0.add(i) as *const __m128i));
        p0 = _mm256_add_ps(p0, _mm256_and_ps(vx, _mm256_castsi256_ps(_mm256_cmpeq_epi32(vq0, one))));
        n0 = _mm256_add_ps(n0, _mm256_and_ps(vx, _mm256_castsi256_ps(_mm256_cmpeq_epi32(vq0, neg_one))));

        let vq1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(qp1.add(i) as *const __m128i));
        p1 = _mm256_add_ps(p1, _mm256_and_ps(vx, _mm256_castsi256_ps(_mm256_cmpeq_epi32(vq1, one))));
        n1 = _mm256_add_ps(n1, _mm256_and_ps(vx, _mm256_castsi256_ps(_mm256_cmpeq_epi32(vq1, neg_one))));

        let vq2 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(qp2.add(i) as *const __m128i));
        p2 = _mm256_add_ps(p2, _mm256_and_ps(vx, _mm256_castsi256_ps(_mm256_cmpeq_epi32(vq2, one))));
        n2 = _mm256_add_ps(n2, _mm256_and_ps(vx, _mm256_castsi256_ps(_mm256_cmpeq_epi32(vq2, neg_one))));

        let vq3 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(qp3.add(i) as *const __m128i));
        p3 = _mm256_add_ps(p3, _mm256_and_ps(vx, _mm256_castsi256_ps(_mm256_cmpeq_epi32(vq3, one))));
        n3 = _mm256_add_ps(n3, _mm256_and_ps(vx, _mm256_castsi256_ps(_mm256_cmpeq_epi32(vq3, neg_one))));

        i += 8;
    }

    let mut t0 = hsum256_ps(_mm256_sub_ps(p0, n0));
    let mut t1 = hsum256_ps(_mm256_sub_ps(p1, n1));
    let mut t2 = hsum256_ps(_mm256_sub_ps(p2, n2));
    let mut t3 = hsum256_ps(_mm256_sub_ps(p3, n3));

    while i < len {
        let xv = *xp.add(i);
        match *qp0.add(i) { 1 => t0 += xv, -1 => t0 -= xv, _ => {} }
        match *qp1.add(i) { 1 => t1 += xv, -1 => t1 -= xv, _ => {} }
        match *qp2.add(i) { 1 => t2 += xv, -1 => t2 -= xv, _ => {} }
        match *qp3.add(i) { 1 => t3 += xv, -1 => t3 -= xv, _ => {} }
        i += 1;
    }
    (t0, t1, t2, t3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ternary_dot_avx2(x: &[f32], q: &[i8]) -> f32 {
    let len = x.len();
    let mut acc_pos = _mm256_setzero_ps();
    let mut acc_neg = _mm256_setzero_ps();
    let one_i32 = _mm256_set1_epi32(1);
    let neg_one_i32 = _mm256_set1_epi32(-1);

    let mut i = 0usize;
    let xp = x.as_ptr();
    let qp = q.as_ptr();

    while i + 8 <= len {
        let vx = _mm256_loadu_ps(xp.add(i));
        let q8 = _mm_loadl_epi64(qp.add(i) as *const __m128i);
        let q32 = _mm256_cvtepi8_epi32(q8);
        let pos_mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(q32, one_i32));
        let neg_mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(q32, neg_one_i32));
        acc_pos = _mm256_add_ps(acc_pos, _mm256_and_ps(vx, pos_mask));
        acc_neg = _mm256_add_ps(acc_neg, _mm256_and_ps(vx, neg_mask));
        i += 8;
    }
    let mut total = hsum256_ps(_mm256_sub_ps(acc_pos, acc_neg));
    while i < len {
        match *qp.add(i) {
            1 => total += *xp.add(i),
            -1 => total -= *xp.add(i),
            _ => {}
        }
        i += 1;
    }
    total
}

#[inline]
fn compute_matmul_row(x_row: &[f32], q: &[i8], scale: f32, in_dim: usize, out_dim: usize, y_row: &mut [f32], use_avx2: bool) {
    let mut o = 0usize;
    if use_avx2 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            while o + 4 <= out_dim {
                let (d0, d1, d2, d3) = ternary_dot4_avx2(
                    x_row,
                    &q[o * in_dim..(o + 1) * in_dim],
                    &q[(o + 1) * in_dim..(o + 2) * in_dim],
                    &q[(o + 2) * in_dim..(o + 3) * in_dim],
                    &q[(o + 3) * in_dim..(o + 4) * in_dim],
                );
                y_row[o] = d0 * scale;
                y_row[o + 1] = d1 * scale;
                y_row[o + 2] = d2 * scale;
                y_row[o + 3] = d3 * scale;
                o += 4;
            }
            while o < out_dim {
                y_row[o] = ternary_dot_avx2(x_row, &q[o * in_dim..(o + 1) * in_dim]) * scale;
                o += 1;
            }
        }
    } else {
        for oo in 0..out_dim {
            let q_row = &q[oo * in_dim..(oo + 1) * in_dim];
            let mut acc = 0.0f32;
            for i in 0..in_dim {
                match q_row[i] {
                    1 => acc += x_row[i],
                    -1 => acc -= x_row[i],
                    _ => {}
                }
            }
            y_row[oo] = acc * scale;
        }
    }
}

/// Fast 4-row register-blocked AVX2 + Rayon multithreaded ternary matmul.
pub fn ternary_matmul(
    x: &[f32],
    q: &[i8],
    scale: f32,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; seq_len * out_dim];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    if seq_len >= 8 && out_dim >= 64 {
        y.par_chunks_mut(out_dim).enumerate().for_each(|(t, y_row)| {
            let x_row = &x[t * in_dim..(t + 1) * in_dim];
            compute_matmul_row(x_row, q, scale, in_dim, out_dim, y_row, use_avx2);
        });
    } else {
        for t in 0..seq_len {
            let x_row = &x[t * in_dim..(t + 1) * in_dim];
            let y_row = &mut y[t * out_dim..(t + 1) * out_dim];
            compute_matmul_row(x_row, q, scale, in_dim, out_dim, y_row, use_avx2);
        }
    }
    y
}

/// AVX2 SIMD packed 2-bit ternary row dot product (zero float multiplies).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn packed_row_dot_avx2(x: &[f32], data: &[u8], base: usize, cols: usize) -> f32 {
    let mut acc_pos = _mm256_setzero_ps();
    let mut acc_neg = _mm256_setzero_ps();
    let one_i32 = _mm256_set1_epi32(1);
    let two_i32 = _mm256_set1_epi32(2);
    let xp = x.as_ptr();
    let dp = data.as_ptr();
    let mut i = 0usize;

    if (base & 3) == 0 {
        let byte_base = base >> 2;
        while i + 8 <= cols {
            let b0 = *dp.add(byte_base + (i >> 2)) as i32;
            let b1 = *dp.add(byte_base + (i >> 2) + 1) as i32;
            let codes = _mm256_setr_epi32(
                b0 & 3,
                (b0 >> 2) & 3,
                (b0 >> 4) & 3,
                (b0 >> 6) & 3,
                b1 & 3,
                (b1 >> 2) & 3,
                (b1 >> 4) & 3,
                (b1 >> 6) & 3,
            );
            let vx = _mm256_loadu_ps(xp.add(i));
            let pos_mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(codes, one_i32));
            let neg_mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(codes, two_i32));
            acc_pos = _mm256_add_ps(acc_pos, _mm256_and_ps(vx, pos_mask));
            acc_neg = _mm256_add_ps(acc_neg, _mm256_and_ps(vx, neg_mask));
            i += 8;
        }
    }

    let mut total = hsum256_ps(_mm256_sub_ps(acc_pos, acc_neg));
    while i < cols {
        let idx = base + i;
        let code = (*dp.add(idx >> 2) >> ((idx & 3) * 2)) & 0b11;
        match code {
            0b01 => total += *xp.add(i),
            0b10 => total -= *xp.add(i),
            _ => {}
        }
        i += 1;
    }
    total
}

/// D16: 4-row register-blocked AVX2 packed 2-bit ternary GEMV kernel.
/// Loads activation vector vx ONCE and unpacks 4 packed rows (32 ternary weights/iter) in registers,
/// with full bounds-safe scalar tail handling for arbitrary cols and unaligned bases.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn packed_row4_dot_avx2(
    x: &[f32],
    data: &[u8],
    b0_bit: usize,
    b1_bit: usize,
    b2_bit: usize,
    b3_bit: usize,
    cols: usize,
) -> (f32, f32, f32, f32) {
    if (b0_bit & 3) != 0 || (b1_bit & 3) != 0 || (b2_bit & 3) != 0 || (b3_bit & 3) != 0 {
        return (
            packed_row_dot_avx2(x, data, b0_bit, cols),
            packed_row_dot_avx2(x, data, b1_bit, cols),
            packed_row_dot_avx2(x, data, b2_bit, cols),
            packed_row_dot_avx2(x, data, b3_bit, cols),
        );
    }
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let zero_ps = _mm256_setzero_ps();
    let sign_bit = _mm256_set1_ps(-0.0f32);
    let shifts_l = _mm256_setr_epi32(30, 28, 26, 24, 22, 20, 18, 16);
    let xp = x.as_ptr();
    let dp = data.as_ptr();
    let (r0, r1, r2, r3) = (b0_bit >> 2, b1_bit >> 2, b2_bit >> 2, b3_bit >> 2);
    let mut i = 0usize;

    while i + 8 <= cols {
        let vx = _mm256_loadu_ps(xp.add(i));
        let vx_neg = _mm256_xor_ps(vx, sign_bit);
        let off = i >> 2;

        macro_rules! accum_row {
            ($acc:ident, $row_off:expr) => {
                let w = (dp.add($row_off + off) as *const u16).read_unaligned() as i32;
                let s = _mm256_sllv_epi32(_mm256_set1_epi32(w), shifts_l);
                let s_pos = _mm256_add_epi32(s, s);
                let t = _mm256_blendv_ps(zero_ps, vx, _mm256_castsi256_ps(s_pos));
                let t = _mm256_blendv_ps(t, vx_neg, _mm256_castsi256_ps(s));
                $acc = _mm256_add_ps($acc, t);
            };
        }

        accum_row!(a0, r0);
        accum_row!(a1, r1);
        accum_row!(a2, r2);
        accum_row!(a3, r3);

        i += 8;
    }

    let mut t0 = hsum256_ps(a0);
    let mut t1 = hsum256_ps(a1);
    let mut t2 = hsum256_ps(a2);
    let mut t3 = hsum256_ps(a3);

    while i < cols {
        let xv = *xp.add(i);
        let idx0 = b0_bit + i;
        match (*dp.add(idx0 >> 2) >> ((idx0 & 3) * 2)) & 3 { 1 => t0 += xv, 2 => t0 -= xv, _ => {} }
        let idx1 = b1_bit + i;
        match (*dp.add(idx1 >> 2) >> ((idx1 & 3) * 2)) & 3 { 1 => t1 += xv, 2 => t1 -= xv, _ => {} }
        let idx2 = b2_bit + i;
        match (*dp.add(idx2 >> 2) >> ((idx2 & 3) * 2)) & 3 { 1 => t2 += xv, 2 => t2 -= xv, _ => {} }
        let idx3 = b3_bit + i;
        match (*dp.add(idx3 >> 2) >> ((idx3 & 3) * 2)) & 3 { 1 => t3 += xv, 2 => t3 -= xv, _ => {} }
        i += 1;
    }
    (t0, t1, t2, t3)
}

/// Track #36: 8-row register-blocked AVX2 packed 2-bit ternary GEMV kernel.
/// Loads activation vector vx ONCE and unpacks 8 packed rows (64 ternary weights per vx load)
/// using single-accumulator bit-31 sign/blendv selection (zero float multiplies, zero YMM spills)
/// with `_mm_prefetch` and full bounds-safe scalar tail handling for arbitrary cols and unaligned bases.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn packed_row8_dot_avx2(
    x: &[f32],
    data: &[u8],
    bases: [usize; 8],
    cols: usize,
) -> [f32; 8] {
    if ((bases[0] | bases[1] | bases[2] | bases[3] | bases[4] | bases[5] | bases[6] | bases[7]) & 3) != 0 {
        return [
            packed_row_dot_avx2(x, data, bases[0], cols),
            packed_row_dot_avx2(x, data, bases[1], cols),
            packed_row_dot_avx2(x, data, bases[2], cols),
            packed_row_dot_avx2(x, data, bases[3], cols),
            packed_row_dot_avx2(x, data, bases[4], cols),
            packed_row_dot_avx2(x, data, bases[5], cols),
            packed_row_dot_avx2(x, data, bases[6], cols),
            packed_row_dot_avx2(x, data, bases[7], cols),
        ];
    }

    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut a4 = _mm256_setzero_ps();
    let mut a5 = _mm256_setzero_ps();
    let mut a6 = _mm256_setzero_ps();
    let mut a7 = _mm256_setzero_ps();

    let zero_ps = _mm256_setzero_ps();
    let sign_bit = _mm256_set1_ps(-0.0f32);
    let shifts_l = _mm256_setr_epi32(30, 28, 26, 24, 22, 20, 18, 16);

    let xp = x.as_ptr();
    let dp = data.as_ptr();
    let r0 = bases[0] >> 2;
    let r1 = bases[1] >> 2;
    let r2 = bases[2] >> 2;
    let r3 = bases[3] >> 2;
    let r4 = bases[4] >> 2;
    let r5 = bases[5] >> 2;
    let r6 = bases[6] >> 2;
    let r7 = bases[7] >> 2;

    // Prefetch initial cachelines for all 8 rows
    _mm_prefetch(dp.add(r0) as *const i8, _MM_HINT_T0);
    _mm_prefetch(dp.add(r1) as *const i8, _MM_HINT_T0);
    _mm_prefetch(dp.add(r2) as *const i8, _MM_HINT_T0);
    _mm_prefetch(dp.add(r3) as *const i8, _MM_HINT_T0);
    _mm_prefetch(dp.add(r4) as *const i8, _MM_HINT_T0);
    _mm_prefetch(dp.add(r5) as *const i8, _MM_HINT_T0);
    _mm_prefetch(dp.add(r6) as *const i8, _MM_HINT_T0);
    _mm_prefetch(dp.add(r7) as *const i8, _MM_HINT_T0);

    let mut i = 0usize;

    // 64-weight inner loop per activation load (8 rows x 8 lanes = 64 ternary weights/iter)
    while i + 8 <= cols {
        let vx = _mm256_loadu_ps(xp.add(i));
        let vx_neg = _mm256_xor_ps(vx, sign_bit);
        let off = i >> 2;

        if (off & 63) == 0 && (i + 256) < cols {
            _mm_prefetch(dp.add(r0 + off + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(dp.add(r1 + off + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(dp.add(r2 + off + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(dp.add(r3 + off + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(dp.add(r4 + off + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(dp.add(r5 + off + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(dp.add(r6 + off + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(dp.add(r7 + off + 64) as *const i8, _MM_HINT_T0);
        }

        macro_rules! accum_row8 {
            ($acc:ident, $row_off:expr) => {
                let w = (dp.add($row_off + off) as *const u16).read_unaligned() as i32;
                let s = _mm256_sllv_epi32(_mm256_set1_epi32(w), shifts_l);
                let s_pos = _mm256_add_epi32(s, s);
                let t = _mm256_blendv_ps(zero_ps, vx, _mm256_castsi256_ps(s_pos));
                let t = _mm256_blendv_ps(t, vx_neg, _mm256_castsi256_ps(s));
                $acc = _mm256_add_ps($acc, t);
            };
        }

        accum_row8!(a0, r0);
        accum_row8!(a1, r1);
        accum_row8!(a2, r2);
        accum_row8!(a3, r3);
        accum_row8!(a4, r4);
        accum_row8!(a5, r5);
        accum_row8!(a6, r6);
        accum_row8!(a7, r7);

        i += 8;
    }

    let mut out = [
        hsum256_ps(a0),
        hsum256_ps(a1),
        hsum256_ps(a2),
        hsum256_ps(a3),
        hsum256_ps(a4),
        hsum256_ps(a5),
        hsum256_ps(a6),
        hsum256_ps(a7),
    ];

    // Bounds-safe scalar tail for remaining cols % 8
    while i < cols {
        let xv = *xp.add(i);
        for k in 0..8 {
            let idx = bases[k] + i;
            match (*dp.add(idx >> 2) >> ((idx & 3) * 2)) & 3 {
                1 => out[k] += xv,
                2 => out[k] -= xv,
                _ => {}
            }
        }
        i += 1;
    }
    out
}

/// Track #40: Zero-allocation packed 2-bit ternary matvec into caller-provided output buffer.
/// Uses 8-row register-blocked AVX2 (`packed_row8_dot_avx2`, 64 weights/iter) with 4-row/1-row
/// SIMD + bounds-safe scalar tail handling, and avoids Rayon overhead on small L1/L2-resident matrices.
pub fn packed_ternary_matvec_into(x: &[f32], packed: &PackedTernary, out: &mut [f32]) {
    let rows = packed.rows;
    let cols = packed.cols;
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    let scale = packed.scale;
    let data = &packed.data;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let compute_block = |row_start: usize, y_block: &mut [f32]| {
        let mut local_o = 0usize;
        let len = y_block.len();
        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                while local_o + 8 <= len {
                    let o0 = row_start + local_o;
                    let bases = [
                        o0 * cols,
                        (o0 + 1) * cols,
                        (o0 + 2) * cols,
                        (o0 + 3) * cols,
                        (o0 + 4) * cols,
                        (o0 + 5) * cols,
                        (o0 + 6) * cols,
                        (o0 + 7) * cols,
                    ];
                    let dots = packed_row8_dot_avx2(x, data, bases, cols);
                    for k in 0..8 {
                        y_block[local_o + k] = dots[k] * scale;
                    }
                    local_o += 8;
                }
                while local_o + 4 <= len {
                    let o0 = row_start + local_o;
                    let (d0, d1, d2, d3) = packed_row4_dot_avx2(
                        x,
                        data,
                        o0 * cols,
                        (o0 + 1) * cols,
                        (o0 + 2) * cols,
                        (o0 + 3) * cols,
                        cols,
                    );
                    y_block[local_o] = d0 * scale;
                    y_block[local_o + 1] = d1 * scale;
                    y_block[local_o + 2] = d2 * scale;
                    y_block[local_o + 3] = d3 * scale;
                    local_o += 4;
                }
                while local_o < len {
                    let o0 = row_start + local_o;
                    y_block[local_o] = packed_row_dot_avx2(x, data, o0 * cols, cols) * scale;
                    local_o += 1;
                }
                return;
            }
        }
        for (k, dst) in y_block.iter_mut().enumerate() {
            let base = (row_start + k) * cols;
            let mut acc = 0.0f32;
            for i in 0..cols {
                let idx = base + i;
                let code = (data[idx >> 2] >> ((idx & 3) * 2)) & 0b11;
                match code {
                    0b01 => acc += x[i],
                    0b10 => acc -= x[i],
                    _ => {}
                }
            }
            *dst = acc * scale;
        }
    };

    // Only pay Rayon fork-join overhead when total work exceeds L1/L2 single-thread sweet spot
    if rows >= 128 && rows * cols >= 65536 {
        out.par_chunks_mut(64).enumerate().for_each(|(c_idx, y_block)| {
            compute_block(c_idx * 64, y_block);
        });
    } else {
        compute_block(0, out);
    }
}

/// Direct packed 2-bit ternary matvec for ultra-fast CPU inference (8-row AVX2 + adaptive Rayon, zero float multiplies).
pub fn packed_ternary_matvec(x: &[f32], packed: &PackedTernary) -> Vec<f32> {
    let mut y = vec![0.0f32; packed.rows];
    packed_ternary_matvec_into(x, packed, &mut y);
    y
}

/// Scalar LUT-based 5-trit single-row dot product (bounds-safe for arbitrary base & cols).
#[inline]
fn packed5_row_dot_scalar(x: &[f32], data: &[u8], base: usize, cols: usize) -> f32 {
    if cols == 0 {
        return 0.0;
    }
    let mut acc = 0.0f32;
    let rem = base % 5;
    let lead = if rem == 0 { 0 } else { 5 - rem };
    let prefix = lead.min(cols);
    if prefix > 0 {
        let trits = &LUT5_I8[data[base / 5] as usize];
        for c in 0..prefix {
            match trits[rem + c] {
                1 => acc += x[c],
                -1 => acc -= x[c],
                _ => {}
            }
        }
    }
    let mut i = prefix;
    let mut bi = (base + prefix) / 5;
    while i + 5 <= cols {
        let trits = &LUT5_I8[data[bi] as usize];
        for k in 0..5 {
            match trits[k] {
                1 => acc += x[i + k],
                -1 => acc -= x[i + k],
                _ => {}
            }
        }
        i += 5;
        bi += 1;
    }
    if i < cols {
        let trits = &LUT5_I8[data[bi] as usize];
        for k in 0..(cols - i) {
            match trits[k] {
                1 => acc += x[i + k],
                -1 => acc -= x[i + k],
                _ => {}
            }
        }
    }
    acc
}

/// D5 Track #42+: Single-row AVX2/FMA 5-trit LUT dot product with arbitrary base alignment and scalar tail.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn packed5_row_dot_avx2(x: &[f32], data: &[u8], base: usize, cols: usize) -> f32 {
    if cols == 0 {
        return 0.0;
    }
    let xp = x.as_ptr();
    let dp = data.as_ptr();
    let lut = LUT5_F32.0.as_ptr() as *const f32;

    let rem = base % 5;
    let lead = if rem == 0 { 0 } else { 5 - rem };
    let prefix = lead.min(cols);
    let mut total = 0.0f32;
    if prefix > 0 {
        let trits = &LUT5_I8[*dp.add(base / 5) as usize];
        for c in 0..prefix {
            match trits[rem + c] {
                1 => total += *xp.add(c),
                -1 => total -= *xp.add(c),
                _ => {}
            }
        }
    }

    let mut acc = _mm256_setzero_ps();
    let mut i = prefix;
    let mut bi = (base + prefix) / 5;

    while i + 8 <= cols {
        let vx = _mm256_loadu_ps(xp.add(i));
        let b = *dp.add(bi) as usize;
        let vw = _mm256_load_ps(lut.add(b << 3));
        acc = _mm256_fmadd_ps(vw, vx, acc);
        i += 5;
        bi += 1;
    }

    total += hsum256_ps(acc);

    while i < cols {
        let trits = &LUT5_I8[*dp.add(bi) as usize];
        let take = (cols - i).min(5);
        for k in 0..take {
            match trits[k] {
                1 => total += *xp.add(i + k),
                -1 => total -= *xp.add(i + k),
                _ => {}
            }
        }
        i += take;
        bi += 1;
    }
    total
}

/// D5 Track #42+: 4-row register-blocked AVX2/FMA 5-trit LUT GEMV kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn packed5_row4_dot_avx2(
    x: &[f32],
    data: &[u8],
    bases: [usize; 4],
    cols: usize,
) -> [f32; 4] {
    if cols == 0 {
        return [0.0; 4];
    }
    if (bases[0] % 5) == 0 && (bases[1] % 5) == 0 && (bases[2] % 5) == 0 && (bases[3] % 5) == 0 {
        let xp = x.as_ptr();
        let dp = data.as_ptr();
        let lut = LUT5_F32.0.as_ptr() as *const f32;
        let r0 = bases[0] / 5;
        let r1 = bases[1] / 5;
        let r2 = bases[2] / 5;
        let r3 = bases[3] / 5;

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        let mut i = 0usize;
        let mut bi = 0usize;
        while i + 8 <= cols {
            let vx = _mm256_loadu_ps(xp.add(i));
            a0 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r0 + bi) as usize) << 3)), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r1 + bi) as usize) << 3)), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r2 + bi) as usize) << 3)), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r3 + bi) as usize) << 3)), vx, a3);
            i += 5;
            bi += 1;
        }

        let mut out = [hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3)];
        let rs = [r0, r1, r2, r3];
        while i < cols {
            let take = (cols - i).min(5);
            for r in 0..4 {
                let trits = &LUT5_I8[*dp.add(rs[r] + bi) as usize];
                for k in 0..take {
                    match trits[k] {
                        1 => out[r] += *xp.add(i + k),
                        -1 => out[r] -= *xp.add(i + k),
                        _ => {}
                    }
                }
            }
            i += take;
            bi += 1;
        }
        out
    } else {
        [
            packed5_row_dot_avx2(x, data, bases[0], cols),
            packed5_row_dot_avx2(x, data, bases[1], cols),
            packed5_row_dot_avx2(x, data, bases[2], cols),
            packed5_row_dot_avx2(x, data, bases[3], cols),
        ]
    }
}

/// D5 Track #42+: 8-row register-blocked AVX2/FMA 5-trit LUT GEMV kernel (fast path for byte-aligned rows).
/// Loads activation vector vx ONCE and decodes 8 rows (40 ternary weights per vx load, 80 per 2x unrolled iter)
/// via a 32-byte-aligned 8 KB L1-resident FP32 LUT (`vfmadd231ps` with memory operand).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn packed5_row8_aligned_avx2(
    x: &[f32],
    data: &[u8],
    bases: [usize; 8],
    cols: usize,
) -> [f32; 8] {
    let xp = x.as_ptr();
    let dp = data.as_ptr();
    let lut = LUT5_F32.0.as_ptr() as *const f32;

    let r0 = bases[0] / 5;
    let r1 = bases[1] / 5;
    let r2 = bases[2] / 5;
    let r3 = bases[3] / 5;
    let r4 = bases[4] / 5;
    let r5 = bases[5] / 5;
    let r6 = bases[6] / 5;
    let r7 = bases[7] / 5;

    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut a4 = _mm256_setzero_ps();
    let mut a5 = _mm256_setzero_ps();
    let mut a6 = _mm256_setzero_ps();
    let mut a7 = _mm256_setzero_ps();

    let mut i = 0usize;
    let mut bi = 0usize;

    // 2x unrolled inner loop: 8 rows x 10 weights = 80 ternary weights per iteration
    while i + 13 <= cols {
        let vx0 = _mm256_loadu_ps(xp.add(i));
        let vx1 = _mm256_loadu_ps(xp.add(i + 5));

        a0 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r0 + bi) as usize) << 3)), vx0, a0);
        a1 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r1 + bi) as usize) << 3)), vx0, a1);
        a2 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r2 + bi) as usize) << 3)), vx0, a2);
        a3 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r3 + bi) as usize) << 3)), vx0, a3);
        a4 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r4 + bi) as usize) << 3)), vx0, a4);
        a5 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r5 + bi) as usize) << 3)), vx0, a5);
        a6 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r6 + bi) as usize) << 3)), vx0, a6);
        a7 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r7 + bi) as usize) << 3)), vx0, a7);

        let bi1 = bi + 1;
        a0 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r0 + bi1) as usize) << 3)), vx1, a0);
        a1 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r1 + bi1) as usize) << 3)), vx1, a1);
        a2 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r2 + bi1) as usize) << 3)), vx1, a2);
        a3 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r3 + bi1) as usize) << 3)), vx1, a3);
        a4 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r4 + bi1) as usize) << 3)), vx1, a4);
        a5 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r5 + bi1) as usize) << 3)), vx1, a5);
        a6 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r6 + bi1) as usize) << 3)), vx1, a6);
        a7 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r7 + bi1) as usize) << 3)), vx1, a7);

        i += 10;
        bi += 2;
    }

    while i + 8 <= cols {
        let vx = _mm256_loadu_ps(xp.add(i));
        a0 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r0 + bi) as usize) << 3)), vx, a0);
        a1 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r1 + bi) as usize) << 3)), vx, a1);
        a2 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r2 + bi) as usize) << 3)), vx, a2);
        a3 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r3 + bi) as usize) << 3)), vx, a3);
        a4 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r4 + bi) as usize) << 3)), vx, a4);
        a5 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r5 + bi) as usize) << 3)), vx, a5);
        a6 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r6 + bi) as usize) << 3)), vx, a6);
        a7 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r7 + bi) as usize) << 3)), vx, a7);
        i += 5;
        bi += 1;
    }

    let mut out = [
        hsum256_ps(a0),
        hsum256_ps(a1),
        hsum256_ps(a2),
        hsum256_ps(a3),
        hsum256_ps(a4),
        hsum256_ps(a5),
        hsum256_ps(a6),
        hsum256_ps(a7),
    ];

    let rs = [r0, r1, r2, r3, r4, r5, r6, r7];
    while i < cols {
        let take = (cols - i).min(5);
        for r in 0..8 {
            let trits = &LUT5_I8[*dp.add(rs[r] + bi) as usize];
            for k in 0..take {
                match trits[k] {
                    1 => out[r] += *xp.add(i + k),
                    -1 => out[r] -= *xp.add(i + k),
                    _ => {}
                }
            }
        }
        i += take;
        bi += 1;
    }
    out
}

/// D5 Track #42+: 8-row register-blocked AVX2/FMA 5-trit LUT GEMV kernel for unaligned row starts (`cols % 5 != 0`).
/// Peels 0..4 prefix trits per row, runs full AVX2/FMA across all 8 rows, and finishes with bounds-safe scalar tails.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn packed5_row8_unaligned_avx2(
    x: &[f32],
    data: &[u8],
    bases: [usize; 8],
    cols: usize,
) -> [f32; 8] {
    let xp = x.as_ptr();
    let dp = data.as_ptr();
    let lut = LUT5_F32.0.as_ptr() as *const f32;

    let mut out = [0.0f32; 8];
    let mut leads = [0usize; 8];
    let mut rs = [0usize; 8];

    for k in 0..8 {
        let rem = bases[k] % 5;
        let lead = if rem == 0 { 0 } else { 5 - rem };
        leads[k] = lead;
        let prefix = lead.min(cols);
        if prefix > 0 {
            let trits = &LUT5_I8[*dp.add(bases[k] / 5) as usize];
            for c in 0..prefix {
                match trits[rem + c] {
                    1 => out[k] += *xp.add(c),
                    -1 => out[k] -= *xp.add(c),
                    _ => {}
                }
            }
        }
        rs[k] = (bases[k] + prefix) / 5;
    }

    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut a4 = _mm256_setzero_ps();
    let mut a5 = _mm256_setzero_ps();
    let mut a6 = _mm256_setzero_ps();
    let mut a7 = _mm256_setzero_ps();

    let (r0, r1, r2, r3, r4, r5, r6, r7) = (rs[0], rs[1], rs[2], rs[3], rs[4], rs[5], rs[6], rs[7]);
    let (l0, l1, l2, l3, l4, l5, l6, l7) = (leads[0], leads[1], leads[2], leads[3], leads[4], leads[5], leads[6], leads[7]);

    let mut j = 0usize;
    let mut bi = 0usize;
    // Since leads[k] <= 4, j + 12 <= cols guarantees leads[k] + j + 8 <= cols for all 8 rows.
    while j + 12 <= cols {
        a0 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r0 + bi) as usize) << 3)), _mm256_loadu_ps(xp.add(l0 + j)), a0);
        a1 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r1 + bi) as usize) << 3)), _mm256_loadu_ps(xp.add(l1 + j)), a1);
        a2 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r2 + bi) as usize) << 3)), _mm256_loadu_ps(xp.add(l2 + j)), a2);
        a3 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r3 + bi) as usize) << 3)), _mm256_loadu_ps(xp.add(l3 + j)), a3);
        a4 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r4 + bi) as usize) << 3)), _mm256_loadu_ps(xp.add(l4 + j)), a4);
        a5 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r5 + bi) as usize) << 3)), _mm256_loadu_ps(xp.add(l5 + j)), a5);
        a6 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r6 + bi) as usize) << 3)), _mm256_loadu_ps(xp.add(l6 + j)), a6);
        a7 = _mm256_fmadd_ps(_mm256_load_ps(lut.add((*dp.add(r7 + bi) as usize) << 3)), _mm256_loadu_ps(xp.add(l7 + j)), a7);
        j += 5;
        bi += 1;
    }

    out[0] += hsum256_ps(a0);
    out[1] += hsum256_ps(a1);
    out[2] += hsum256_ps(a2);
    out[3] += hsum256_ps(a3);
    out[4] += hsum256_ps(a4);
    out[5] += hsum256_ps(a5);
    out[6] += hsum256_ps(a6);
    out[7] += hsum256_ps(a7);

    // Bounds-safe per-row scalar tail for remaining columns
    for k in 0..8 {
        let mut c = leads[k] + j;
        let mut bk = rs[k] + bi;
        while c < cols {
            let trits = &LUT5_I8[*dp.add(bk) as usize];
            let take = (cols - c).min(5);
            for t in 0..take {
                match trits[t] {
                    1 => out[k] += *xp.add(c + t),
                    -1 => out[k] -= *xp.add(c + t),
                    _ => {}
                }
            }
            c += take;
            bk += 1;
        }
    }
    out
}

/// D5 Track #42+: Zero-allocation 5-trit (1.60 bits/weight) AVX2/FMA GEMV into caller-provided output buffer.
/// Uses 8-row register-blocked L1-resident LUT decode (`packed5_row8_aligned_avx2` / `packed5_row8_unaligned_avx2`)
/// with 4-row/1-row SIMD and bounds-safe scalar tails for arbitrary non-multiple-of-5 / non-multiple-of-8 dims.
pub fn packed5_matvec_into(x: &[f32], packed: &PackedTernary5, out: &mut [f32]) {
    let rows = packed.rows;
    let cols = packed.cols;
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    if rows == 0 {
        return;
    }
    if cols == 0 {
        for v in out.iter_mut() {
            *v = 0.0;
        }
        return;
    }
    let scale = packed.scale;
    let data = &packed.data;
    let cols_aligned5 = (cols % 5) == 0;

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2_fma = false;

    let compute_block = |row_start: usize, y_block: &mut [f32]| {
        let mut local_o = 0usize;
        let len = y_block.len();
        if use_avx2_fma {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                while local_o + 8 <= len {
                    let o0 = row_start + local_o;
                    let bases = [
                        o0 * cols,
                        (o0 + 1) * cols,
                        (o0 + 2) * cols,
                        (o0 + 3) * cols,
                        (o0 + 4) * cols,
                        (o0 + 5) * cols,
                        (o0 + 6) * cols,
                        (o0 + 7) * cols,
                    ];
                    let dots = if cols_aligned5 {
                        packed5_row8_aligned_avx2(x, data, bases, cols)
                    } else {
                        packed5_row8_unaligned_avx2(x, data, bases, cols)
                    };
                    for k in 0..8 {
                        y_block[local_o + k] = dots[k] * scale;
                    }
                    local_o += 8;
                }
                while local_o + 4 <= len {
                    let o0 = row_start + local_o;
                    let bases = [
                        o0 * cols,
                        (o0 + 1) * cols,
                        (o0 + 2) * cols,
                        (o0 + 3) * cols,
                    ];
                    let dots = packed5_row4_dot_avx2(x, data, bases, cols);
                    for k in 0..4 {
                        y_block[local_o + k] = dots[k] * scale;
                    }
                    local_o += 4;
                }
                while local_o < len {
                    let o0 = row_start + local_o;
                    y_block[local_o] = packed5_row_dot_avx2(x, data, o0 * cols, cols) * scale;
                    local_o += 1;
                }
                return;
            }
        }
        for (k, dst) in y_block.iter_mut().enumerate() {
            let base = (row_start + k) * cols;
            *dst = packed5_row_dot_scalar(x, data, base, cols) * scale;
        }
    };

    if rows >= 128 && rows * cols >= 65536 {
        out.par_chunks_mut(64).enumerate().for_each(|(c_idx, y_block)| {
            compute_block(c_idx * 64, y_block);
        });
    } else {
        compute_block(0, out);
    }
}

/// Direct packed 5-trit (1.60 bits/weight) ternary matvec using AVX2/FMA L1-resident LUT decode.
pub fn packed5_matvec_avx2(x: &[f32], packed: &PackedTernary5) -> Vec<f32> {
    let mut y = vec![0.0f32; packed.rows];
    packed5_matvec_into(x, packed, &mut y);
    y
}


/// AVX2 vectorized backward pass for dX[t, i] += dyo * Q[o, i] (pure add/sub, 8 floats/cycle).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_ternary_avx2(dx_row: &mut [f32], q_row: &[i8], dyo: f32) {
    let len = dx_row.len();
    let vdy = _mm256_set1_ps(dyo);
    let one = _mm256_set1_epi32(1);
    let neg_one = _mm256_set1_epi32(-1);
    let dxp = dx_row.as_mut_ptr();
    let qp = q_row.as_ptr();
    let mut i = 0usize;

    while i + 8 <= len {
        let q32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(qp.add(i) as *const __m128i));
        let pos_mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(q32, one));
        let neg_mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(q32, neg_one));
        let cur = _mm256_loadu_ps(dxp.add(i));
        let updated = _mm256_sub_ps(
            _mm256_add_ps(cur, _mm256_and_ps(vdy, pos_mask)),
            _mm256_and_ps(vdy, neg_mask),
        );
        _mm256_storeu_ps(dxp.add(i), updated);
        i += 8;
    }
    while i < len {
        match *qp.add(i) {
            1 => *dxp.add(i) += dyo,
            -1 => *dxp.add(i) -= dyo,
            _ => {}
        }
        i += 1;
    }
}

/// Fast AVX2 + Rayon backward pass: dX[t, i] = scale * sum_o dY[t, o] * Q[o, i]
pub fn ternary_backward_dx(
    dy: &[f32],
    q: &[i8],
    scale: f32,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let mut dx = vec![0.0f32; seq_len * in_dim];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let run_token = |t: usize, dx_row: &mut [f32]| {
        let dy_row = &dy[t * out_dim..(t + 1) * out_dim];
        for o in 0..out_dim {
            let dyo = dy_row[o] * scale;
            if dyo == 0.0 {
                continue;
            }
            let q_row = &q[o * in_dim..(o + 1) * in_dim];
            if use_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe { axpy_ternary_avx2(dx_row, q_row, dyo); }
            } else {
                for i in 0..in_dim {
                    match q_row[i] {
                        1 => dx_row[i] += dyo,
                        -1 => dx_row[i] -= dyo,
                        _ => {}
                    }
                }
            }
        }
    };

    if seq_len >= 8 && out_dim >= 64 {
        dx.par_chunks_mut(in_dim).enumerate().for_each(|(t, dx_row)| {
            run_token(t, dx_row);
        });
    } else {
        for t in 0..seq_len {
            run_token(t, &mut dx[t * in_dim..(t + 1) * in_dim]);
        }
    }
    dx
}

/// AVX2 + FMA vectorized STE weight gradient accumulation: dw_row[i] += g * x_row[i]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fmadd_row_avx2(dw_row: &mut [f32], x_row: &[f32], g: f32) {
    let len = dw_row.len();
    let vg = _mm256_set1_ps(g);
    let dp = dw_row.as_mut_ptr();
    let xp = x_row.as_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        let vd = _mm256_loadu_ps(dp.add(i));
        let vx = _mm256_loadu_ps(xp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(vg, vx, vd));
        i += 8;
    }
    while i < len {
        *dp.add(i) += g * *xp.add(i);
        i += 1;
    }
}

/// Fast AVX2 + FMA + Rayon STE weight gradient: dW[o, i] += scale * sum_t dY[t, o] * X[t, i]
pub fn ste_accum_dw(
    dw: &mut [f32],
    dy: &[f32],
    x: &[f32],
    scale: f32,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) {
    #[cfg(target_arch = "x86_64")]
    let use_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_fma = false;

    let run_row = |o: usize, dw_row: &mut [f32]| {
        for t in 0..seq_len {
            let g = dy[t * out_dim + o] * scale;
            if g == 0.0 {
                continue;
            }
            let x_row = &x[t * in_dim..(t + 1) * in_dim];
            if use_fma {
                #[cfg(target_arch = "x86_64")]
                unsafe { fmadd_row_avx2(dw_row, x_row, g); }
            } else {
                for i in 0..in_dim {
                    dw_row[i] += g * x_row[i];
                }
            }
        }
    };

    if out_dim >= 64 && seq_len >= 4 {
        dw.par_chunks_mut(in_dim).enumerate().for_each(|(o, dw_row)| {
            run_row(o, dw_row);
        });
    } else {
        for o in 0..out_dim {
            run_row(o, &mut dw[o * in_dim..(o + 1) * in_dim]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn test_packed_ternary_roundtrip_and_avx2_parity() {
        let mut rng = Rng::from_seed(42);
        let seq_len = 9;
        let in_dim = 67;
        let out_dim = 53;
        let x: Vec<f32> = (0..seq_len * in_dim).map(|_| rng.next_normal()).collect();
        let w: Vec<f32> = (0..out_dim * in_dim).map(|_| rng.next_normal()).collect();
        let (q, scale) = quantize_ternary_absmean(&w);

        let packed = PackedTernary::pack(&q, out_dim, in_dim, scale);
        assert_eq!(packed.unpack(), q);
        assert!(packed.byte_size() < w.len() / 3 + 16);

        let y_ref = ternary_matmul_scalar_ref(&x, &q, scale, seq_len, in_dim, out_dim);
        let y_avx = ternary_matmul(&x, &q, scale, seq_len, in_dim, out_dim);

        for (a, b) in y_ref.iter().zip(y_avx.iter()) {
            assert!((a - b).abs() < 1e-4, "AVX2 mismatch: {} vs {}", a, b);
        }

        let y0_packed = packed_ternary_matvec(&x[0..in_dim], &packed);
        for o in 0..out_dim {
            assert!(
                (y_ref[o] - y0_packed[o]).abs() < 1e-4,
                "Packed matvec mismatch at {}: {} vs {}",
                o,
                y_ref[o],
                y0_packed[o]
            );
        }
    }

    #[test]
    fn test_simd_tail_and_unaligned_safety() {
        let mut rng = Rng::from_seed(1337);
        let cols_list = [1usize, 3, 7, 8, 12, 13, 64, 67];
        let rows_list = [1usize, 3, 5, 8, 9, 17, 65];
        let seq_lens = [1usize, 3, 9];

        for &cols in &cols_list {
            for &rows in &rows_list {
                for &seq_len in &seq_lens {
                    let x: Vec<f32> = (0..seq_len * cols).map(|_| rng.next_normal()).collect();
                    let w: Vec<f32> = (0..rows * cols).map(|_| rng.next_normal()).collect();
                    let dy: Vec<f32> = (0..seq_len * rows).map(|_| rng.next_normal()).collect();
                    let (q, scale) = quantize_ternary_absmean(&w);

                    // 1. ternary_matmul vs scalar reference
                    let y_ref = ternary_matmul_scalar_ref(&x, &q, scale, seq_len, cols, rows);
                    let y_got = ternary_matmul(&x, &q, scale, seq_len, cols, rows);
                    let max_y_diff = y_ref
                        .iter()
                        .zip(y_got.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_y_diff < 1e-4,
                        "ternary_matmul mismatch (seq={}, rows={}, cols={}): max_diff={}",
                        seq_len,
                        rows,
                        cols,
                        max_y_diff
                    );

                    // 2. packed_ternary_matvec vs scalar reference (covers (base & 3) == 0 and != 0)
                    let packed = PackedTernary::pack(&q, rows, cols, scale);
                    assert_eq!(packed.unpack(), q);
                    for t in 0..seq_len {
                        let x_row = &x[t * cols..(t + 1) * cols];
                        let y_packed = packed_ternary_matvec(x_row, &packed);
                        let mut y_packed_into = vec![999.0f32; rows];
                        packed_ternary_matvec_into(x_row, &packed, &mut y_packed_into);
                        assert_eq!(y_packed, y_packed_into);
                        let y_ref_row = &y_ref[t * rows..(t + 1) * rows];
                        let max_p_diff = y_ref_row
                            .iter()
                            .zip(y_packed.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_p_diff < 1e-4,
                            "packed_ternary_matvec mismatch (t={}, rows={}, cols={}): max_diff={}",
                            t,
                            rows,
                            cols,
                            max_p_diff
                        );
                    }

                    // 3. ternary_backward_dx vs scalar reference
                    let mut dx_ref = vec![0.0f32; seq_len * cols];
                    for t in 0..seq_len {
                        for o in 0..rows {
                            let dyo = dy[t * rows + o] * scale;
                            for i in 0..cols {
                                match q[o * cols + i] {
                                    1 => dx_ref[t * cols + i] += dyo,
                                    -1 => dx_ref[t * cols + i] -= dyo,
                                    _ => {}
                                }
                            }
                        }
                    }
                    let dx_got = ternary_backward_dx(&dy, &q, scale, seq_len, cols, rows);
                    let max_dx_diff = dx_ref
                        .iter()
                        .zip(dx_got.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_dx_diff < 1e-4,
                        "ternary_backward_dx mismatch (seq={}, rows={}, cols={}): max_diff={}",
                        seq_len,
                        rows,
                        cols,
                        max_dx_diff
                    );

                    // 4. ste_accum_dw vs scalar reference (with non-zero initial buffer)
                    let init_dw: Vec<f32> = (0..rows * cols).map(|_| rng.next_normal() * 0.1).collect();
                    let mut dw_ref = init_dw.clone();
                    for o in 0..rows {
                        for t in 0..seq_len {
                            let g = dy[t * rows + o] * scale;
                            for i in 0..cols {
                                dw_ref[o * cols + i] += g * x[t * cols + i];
                            }
                        }
                    }
                    let mut dw_got = init_dw;
                    ste_accum_dw(&mut dw_got, &dy, &x, scale, seq_len, cols, rows);
                    let max_dw_diff = dw_ref
                        .iter()
                        .zip(dw_got.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_dw_diff < 1e-4,
                        "ste_accum_dw mismatch (seq={}, rows={}, cols={}): max_diff={}",
                        seq_len,
                        rows,
                        cols,
                        max_dw_diff
                    );
                }
            }
        }
    }

    #[test]
    fn test_packed_ternary5_all_243_states_and_non_mult5() {
        // Exhaustive check of all 243 5-trit combinations
        let mut all_q = Vec::with_capacity(243 * 5);
        for code in 0..243u16 {
            let mut r = code;
            for _ in 0..5 {
                let d = r % 3;
                r /= 3;
                all_q.push(match d { 0 => -1i8, 1 => 0i8, _ => 1i8 });
            }
        }
        let p5 = PackedTernary5::pack(&all_q, 243, 5, 0.25);
        assert_eq!(p5.unpack(), all_q);
        // Non-multiple-of-5 lengths
        for len in [1usize, 2, 3, 4, 6, 13, 67] {
            let q: Vec<i8> = (0..len).map(|i| match i % 3 { 0 => -1, 1 => 0, _ => 1 }).collect();
            let p = PackedTernary5::pack(&q, 1, len, 0.5);
            assert_eq!(p.unpack(), q);
        }
    }

    #[test]
    fn test_packed5_matvec_avx2_exhaustive_dims_and_parity() {
        let mut rng = Rng::from_seed(20261208);
        let cols_list = [1usize, 3, 5, 7, 8, 12, 13, 25, 64, 67, 128];
        let rows_list = [1usize, 3, 5, 8, 9, 17, 65];
        let mut worst_fp_diff = 0.0f32;
        let mut worst_exact_diff = 0.0f32;

        for &cols in &cols_list {
            for &rows in &rows_list {
                let x: Vec<f32> = (0..cols).map(|_| rng.next_normal()).collect();
                let w: Vec<f32> = (0..rows * cols).map(|_| rng.next_normal()).collect();
                let (q, scale) = quantize_ternary_absmean(&w);

                let p5 = PackedTernary5::pack(&q, rows, cols, scale);
                assert_eq!(p5.unpack(), q);

                let y_ref = ternary_matmul_scalar_ref(&x, &q, scale, 1, cols, rows);
                let y_got = packed5_matvec_avx2(&x, &p5);
                let mut y_into = vec![-999.0f32; rows];
                packed5_matvec_into(&x, &p5, &mut y_into);
                assert_eq!(y_got, y_into);

                let max_diff = y_ref
                    .iter()
                    .zip(y_got.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                if max_diff > worst_fp_diff {
                    worst_fp_diff = max_diff;
                }
                assert!(
                    max_diff < 1e-5,
                    "packed5_matvec_avx2 FP mismatch (rows={}, cols={}): max_diff={:.2e}",
                    rows,
                    cols,
                    max_diff
                );

                // Exact dyadic inputs -> exact 0.00e0 bit-for-bit parity (zero rounding error)
                let x_exact: Vec<f32> = (0..cols)
                    .map(|i| (((i as i32 * 7) % 15) - 7) as f32 * 0.25)
                    .collect();
                let p5_exact = PackedTernary5::pack(&q, rows, cols, 0.5);
                let y_ref_ex = ternary_matmul_scalar_ref(&x_exact, &q, 0.5, 1, cols, rows);
                let y_got_ex = packed5_matvec_avx2(&x_exact, &p5_exact);
                let ex_diff = y_ref_ex
                    .iter()
                    .zip(y_got_ex.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                if ex_diff > worst_exact_diff {
                    worst_exact_diff = ex_diff;
                }
                assert_eq!(
                    ex_diff, 0.0,
                    "packed5_matvec_avx2 exact dyadic mismatch (rows={}, cols={}): diff={:.2e}",
                    rows, cols, ex_diff
                );
            }
        }

        // Also test Rayon parallel path (rows >= 128 && rows * cols >= 65536) for both aligned & unaligned cols
        for &(rows, cols) in &[(256usize, 260usize), (257usize, 259usize)] {
            let x: Vec<f32> = (0..cols).map(|_| rng.next_normal()).collect();
            let w: Vec<f32> = (0..rows * cols).map(|_| rng.next_normal()).collect();
            let (q, scale) = quantize_ternary_absmean(&w);
            let p5 = PackedTernary5::pack(&q, rows, cols, scale);
            let y_ref = ternary_matmul_scalar_ref(&x, &q, scale, 1, cols, rows);
            let y_got = packed5_matvec_avx2(&x, &p5);
            let max_diff = y_ref
                .iter()
                .zip(y_got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "packed5_matvec_avx2 Rayon mismatch (rows={}, cols={}): max_diff={:.2e}",
                rows,
                cols,
                max_diff
            );
        }

        println!(
            "packed5_matvec_avx2 exhaustive grid (77 shapes + Rayon): worst_fp_diff={:.2e}, exact_dyadic_diff={:.2e}",
            worst_fp_diff, worst_exact_diff
        );
    }
}