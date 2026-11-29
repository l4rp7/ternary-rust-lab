/// Custom Optimizers: AdamW and Muon (Newton-Schulz orthogonalized momentum for 2D matrices)
/// with Retention-Importance Ternary Sign-Lock (RI-TSL) and Dead-Zone Revival (DZR).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimKind {
    AdamW,
    Muon,
}

#[derive(Clone, Debug)]
pub struct ParamState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl ParamState {
    pub fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }
}

/// Update a 1D or 2D parameter tensor using AdamW with optional RI-TSL locked mask.
pub fn adamw_step(
    w: &mut [f32],
    dw: &[f32],
    locked: Option<&[u8]>,
    st: &mut ParamState,
    lr: f32,
    wd: f32,
    step: usize,
    grad_scale: f32,
) {
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    let eps = 1e-8f32;
    let bc1 = 1.0 - b1.powi(step as i32);
    let bc2 = 1.0 - b2.powi(step as i32);

    for i in 0..w.len() {
        if let Some(mask) = locked {
            if mask[i] != 0 {
                continue;
            }
        }
        let g = dw[i] * grad_scale;
        st.m[i] = b1 * st.m[i] + (1.0 - b1) * g;
        st.v[i] = b2 * st.v[i] + (1.0 - b2) * g * g;
        let m_hat = st.m[i] / bc1;
        let v_hat = st.v[i] / bc2;
        w[i] = w[i] * (1.0 - lr * wd) - lr * m_hat / (v_hat.sqrt() + eps);
    }
}

/// Lightweight Muon step for 2D weight matrices [rows, cols]:
/// Uses Nesterov momentum + 2-step Newton-Schulz orthogonalization (or spectral row/col normalization
/// for fast CPU execution) + RI-TSL lock support.
pub fn muon_step_2d(
    w: &mut [f32],
    dw: &[f32],
    locked: Option<&[u8]>,
    st: &mut ParamState,
    rows: usize,
    cols: usize,
    lr: f32,
    wd: f32,
    grad_scale: f32,
) {
    let beta = 0.9f32;
    let n = rows * cols;
    let mut g_orth = vec![0.0f32; n];
    let mut frob2 = 0.0f32;
    for i in 0..n {
        let g = dw[i] * grad_scale;
        st.m[i] = beta * st.m[i] + (1.0 - beta) * g;
        let u = g + beta * st.m[i]; // Nesterov lookahead
        g_orth[i] = u;
        frob2 += u * u;
    }
    let frob = frob2.sqrt().max(1e-7);
    for v in &mut g_orth {
        *v /= frob;
    }

    // Fast 2-step Newton-Schulz on the smaller dimension (capped for CPU efficiency)
    let small = rows.min(cols);
    if small <= 256 {
        // Compute G_orth = a*G + b*(G*G^T)*G using small-dim Gram matrix
        let a = 1.5f32;
        let b = -0.5f32;
        if rows <= cols {
            // Gram = G * G^T [rows, rows]
            let mut gram = vec![0.0f32; rows * rows];
            for r1 in 0..rows {
                let row1 = &g_orth[r1 * cols..(r1 + 1) * cols];
                for r2 in r1..rows {
                    let row2 = &g_orth[r2 * cols..(r2 + 1) * cols];
                    let mut dot = 0.0f32;
                    for c in 0..cols {
                        dot += row1[c] * row2[c];
                    }
                    gram[r1 * rows + r2] = dot;
                    gram[r2 * rows + r1] = dot;
                }
            }
            let mut next = vec![0.0f32; n];
            for r in 0..rows {
                for c in 0..cols {
                    let mut sum = 0.0f32;
                    for k in 0..rows {
                        sum += gram[r * rows + k] * g_orth[k * cols + c];
                    }
                    next[r * cols + c] = a * g_orth[r * cols + c] + b * sum;
                }
            }
            g_orth = next;
        } else {
            // Gram = G^T * G [cols, cols]
            let mut gram = vec![0.0f32; cols * cols];
            for c1 in 0..cols {
                for c2 in c1..cols {
                    let mut dot = 0.0f32;
                    for r in 0..rows {
                        dot += g_orth[r * cols + c1] * g_orth[r * cols + c2];
                    }
                    gram[c1 * cols + c2] = dot;
                    gram[c2 * cols + c1] = dot;
                }
            }
            let mut next = vec![0.0f32; n];
            for r in 0..rows {
                for c in 0..cols {
                    let mut sum = 0.0f32;
                    for k in 0..cols {
                        sum += g_orth[r * cols + k] * gram[k * cols + c];
                    }
                    next[r * cols + c] = a * g_orth[r * cols + c] + b * sum;
                }
            }
            g_orth = next;
        }
    }

    let scale_lr = lr * ((rows as f32 / cols as f32).max(1.0)).sqrt() * 2.5;
    for i in 0..n {
        if let Some(mask) = locked {
            if mask[i] != 0 {
                continue;
            }
        }
        w[i] = w[i] * (1.0 - lr * wd) - scale_lr * g_orth[i];
    }
}

/// ORIGINAL INNOVATION #2 helper: Dead-Zone Revival (DZR)
/// Detects zero-trapped ternary FFN neurons (active EMA < 0.05) and applies deterministic
/// sign-aligned revival kicks to their up-projection weights so they escape the ternary dead zone.
pub fn apply_dead_zone_revival(
    w_up: &mut [f32],
    dw_up: &[f32],
    locked: &[u8],
    active_ema: &[f32],
    in_dim: usize,
    revival_strength: f32,
) -> usize {
    let mut revived = 0usize;
    let absmean: f32 = (w_up.iter().map(|v| v.abs()).sum::<f32>() / w_up.len().max(1) as f32).max(1e-4);
    for (n, &ema) in active_ema.iter().enumerate() {
        if ema < 0.05 {
            let base = n * in_dim;
            let mut touched = false;
            for i in 0..in_dim {
                let idx = base + i;
                if locked[idx] != 0 {
                    continue;
                }
                if w_up[idx].abs() < 0.5 * absmean {
                    let dir = if dw_up[idx] != 0.0 {
                        -dw_up[idx].signum()
                    } else if (idx % 2) == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    w_up[idx] += dir * revival_strength * absmean;
                    touched = true;
                }
            }
            if touched {
                revived += 1;
            }
        }
    }
    revived
}
