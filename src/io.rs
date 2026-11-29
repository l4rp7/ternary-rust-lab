use crate::kernels::PackedTernary;
use crate::layers::BitLinear;
use crate::models::{ArchKind, TernaryModel};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};

const MAGIC: &[u8; 4] = b"T158";

fn write_u32<W: Write>(w: &mut W, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn write_f32_slice<W: Write>(w: &mut W, s: &[f32]) -> std::io::Result<()> {
    write_u32(w, s.len() as u32)?;
    for &v in s {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32_vec<R: Read>(r: &mut R) -> std::io::Result<Vec<f32>> {
    let len = read_u32(r)? as usize;
    let mut out = vec![0.0f32; len];
    let mut b = [0u8; 4];
    for v in &mut out {
        r.read_exact(&mut b)?;
        *v = f32::from_le_bytes(b);
    }
    Ok(out)
}

fn write_packed_bitlinear<W: Write>(w: &mut W, bl: &BitLinear) -> std::io::Result<()> {
    let p = bl.pack();
    write_u32(w, p.rows as u32)?;
    write_u32(w, p.cols as u32)?;
    w.write_all(&p.scale.to_le_bytes())?;
    write_u32(w, p.data.len() as u32)?;
    w.write_all(&p.data)?;
    Ok(())
}

fn read_packed_into_bitlinear<R: Read>(r: &mut R, bl: &mut BitLinear) -> std::io::Result<()> {
    let rows = read_u32(r)? as usize;
    let cols = read_u32(r)? as usize;
    let mut sb = [0u8; 4];
    r.read_exact(&mut sb)?;
    let scale = f32::from_le_bytes(sb);
    let dlen = read_u32(r)? as usize;
    let mut data = vec![0u8; dlen];
    r.read_exact(&mut data)?;
    let packed = PackedTernary {
        rows,
        cols,
        scale,
        data,
    };
    let q = packed.unpack();
    assert_eq!(q.len(), bl.w.len());
    let nz = q.iter().filter(|&&v| v != 0).count().max(1) as f32;
    let p_nz = nz / (q.len().max(1) as f32);
    let latent_mag = scale / p_nz;
    for (w_val, &qv) in bl.w.iter_mut().zip(q.iter()) {
        *w_val = (qv as f32) * latent_mag;
    }
    bl.surgical_q = Some(q);
    bl.surgical_scale = Some(scale);
    Ok(())
}

/// Save model in compact 2-bit packed 1.58-bit binary format (.t158)
pub fn save_packed_model(model: &TernaryModel, path: &str) -> std::io::Result<usize> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(MAGIC)?;
    let name_bytes = model.arch.name().as_bytes();
    write_u32(&mut w, name_bytes.len() as u32)?;
    w.write_all(name_bytes)?;

    write_f32_slice(&mut w, &model.emb)?;
    for b in &model.blocks {
        write_f32_slice(&mut w, &b.norm1.g)?;
        if let Some(ref attn) = b.attn {
            write_packed_bitlinear(&mut w, &attn.wq)?;
            write_packed_bitlinear(&mut w, &attn.wk)?;
            write_packed_bitlinear(&mut w, &attn.wv)?;
            write_packed_bitlinear(&mut w, &attn.wo)?;
        }
        if let Some(ref m2) = b.mamba2 {
            write_packed_bitlinear(&mut w, &m2.in_proj)?;
            write_f32_slice(&mut w, &m2.conv.w)?;
            write_f32_slice(&mut w, &m2.a_log)?;
            write_f32_slice(&mut w, &m2.dt_bias)?;
            write_f32_slice(&mut w, &m2.d_skip)?;
            write_f32_slice(&mut w, &m2.out_norm.g)?;
            write_packed_bitlinear(&mut w, &m2.out_proj)?;
        }
        if let Some(ref cv) = b.conv {
            write_f32_slice(&mut w, &cv.w)?;
        }
        if let Some(ref pn1) = b.post_norm1 { write_f32_slice(&mut w, &pn1.g)?; }
        write_f32_slice(&mut w, &b.norm2.g)?;
        if let Some(ref f) = b.ffn {
            write_packed_bitlinear(&mut w, &f.w_up)?;
            write_packed_bitlinear(&mut w, &f.w_down)?;
        }
        if let Some(ref sw) = b.swiglu {
            write_packed_bitlinear(&mut w, &sw.w_gate)?;
            write_packed_bitlinear(&mut w, &sw.w_up)?;
            write_packed_bitlinear(&mut w, &sw.w_down)?;
        }
        if let Some(ref pn2) = b.post_norm2 { write_f32_slice(&mut w, &pn2.g)?; }
        if let Some(ref m) = b.moe {
            write_f32_slice(&mut w, &m.router_w)?;
            for e in &m.experts {
                write_packed_bitlinear(&mut w, &e.w_up)?;
                write_packed_bitlinear(&mut w, &e.w_down)?;
            }
        }
    }
    for g in &model.talsg_gates {
        write_f32_slice(&mut w, &g.u)?;
        write_f32_slice(&mut w, &g.v)?;
        write_f32_slice(&mut w, &g.alpha)?;
    }
    for g in &model.mhc_gates {
        write_f32_slice(&mut w, &g.res_logit)?;
        write_f32_slice(&mut w, &g.pre_logit)?;
        write_f32_slice(&mut w, &g.post_logit)?;
    }
    if let Some(ref sn) = model.spec_norm {
        write_f32_slice(&mut w, &sn.g)?;
    }
    if let Some(ref sb) = model.spec_bank {
        write_packed_bitlinear(&mut w, &sb.w_up)?;
        write_packed_bitlinear(&mut w, &sb.w_down)?;
        write_f32_slice(&mut w, &model.spec_gate)?;
    }
    write_f32_slice(&mut w, &model.final_norm.g)?;
    write_packed_bitlinear(&mut w, &model.lm_head)?;
    w.flush()?;
    let meta = std::fs::metadata(path)?;
    Ok(meta.len() as usize)
}

/// Load packed 1.58-bit model from .t158 file with bit-exact ternary weight parity
pub fn load_packed_model(path: &str) -> std::io::Result<TernaryModel> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    assert_eq!(&magic, MAGIC, "Invalid .t158 file magic");
    let nlen = read_u32(&mut r)? as usize;
    let mut nbuf = vec![0u8; nlen];
    r.read_exact(&mut nbuf)?;
    let arch_name = String::from_utf8(nbuf).expect("Invalid UTF-8 arch name");
    let arch = ArchKind::from_name(&arch_name).expect("Unknown arch name");
    let mut model = TernaryModel::new(arch, 0);

    model.emb = read_f32_vec(&mut r)?;
    for b in &mut model.blocks {
        b.norm1.g = read_f32_vec(&mut r)?;
        if let Some(ref mut attn) = b.attn {
            read_packed_into_bitlinear(&mut r, &mut attn.wq)?;
            read_packed_into_bitlinear(&mut r, &mut attn.wk)?;
            read_packed_into_bitlinear(&mut r, &mut attn.wv)?;
            read_packed_into_bitlinear(&mut r, &mut attn.wo)?;
        }
        if let Some(ref mut m2) = b.mamba2 {
            read_packed_into_bitlinear(&mut r, &mut m2.in_proj)?;
            m2.conv.w = read_f32_vec(&mut r)?;
            m2.a_log = read_f32_vec(&mut r)?;
            m2.dt_bias = read_f32_vec(&mut r)?;
            m2.d_skip = read_f32_vec(&mut r)?;
            m2.out_norm.g = read_f32_vec(&mut r)?;
            read_packed_into_bitlinear(&mut r, &mut m2.out_proj)?;
        }
        if let Some(ref mut cv) = b.conv {
            cv.w = read_f32_vec(&mut r)?;
        }
        if let Some(ref mut pn1) = b.post_norm1 { pn1.g = read_f32_vec(&mut r)?; }
        b.norm2.g = read_f32_vec(&mut r)?;
        if let Some(ref mut f) = b.ffn {
            read_packed_into_bitlinear(&mut r, &mut f.w_up)?;
            read_packed_into_bitlinear(&mut r, &mut f.w_down)?;
        }
        if let Some(ref mut sw) = b.swiglu {
            read_packed_into_bitlinear(&mut r, &mut sw.w_gate)?;
            read_packed_into_bitlinear(&mut r, &mut sw.w_up)?;
            read_packed_into_bitlinear(&mut r, &mut sw.w_down)?;
        }
        if let Some(ref mut pn2) = b.post_norm2 { pn2.g = read_f32_vec(&mut r)?; }
        if let Some(ref mut m) = b.moe {
            m.router_w = read_f32_vec(&mut r)?;
            for e in &mut m.experts {
                read_packed_into_bitlinear(&mut r, &mut e.w_up)?;
                read_packed_into_bitlinear(&mut r, &mut e.w_down)?;
            }
        }
    }
    for g in &mut model.talsg_gates {
        g.u = read_f32_vec(&mut r)?;
        g.v = read_f32_vec(&mut r)?;
        g.alpha = read_f32_vec(&mut r)?;
    }
    for g in &mut model.mhc_gates {
        g.res_logit = read_f32_vec(&mut r)?;
        g.pre_logit = read_f32_vec(&mut r)?;
        g.post_logit = read_f32_vec(&mut r)?;
    }
    if let Some(ref mut sn) = model.spec_norm {
        sn.g = read_f32_vec(&mut r)?;
    }
    if let Some(ref mut sb) = model.spec_bank {
        read_packed_into_bitlinear(&mut r, &mut sb.w_up)?;
        read_packed_into_bitlinear(&mut r, &mut sb.w_down)?;
        model.spec_gate = read_f32_vec(&mut r)?;
    }
    model.final_norm.g = read_f32_vec(&mut r)?;
    read_packed_into_bitlinear(&mut r, &mut model.lm_head)?;
    Ok(model)
}


const MAGIC_FP32: &[u8; 4] = b"FP32";

/// Save full FP32 latent master weights (.fp32) so training -> surgery -> RSI never loses precision.
pub fn save_fp32_checkpoint(model: &TernaryModel, path: &str) -> std::io::Result<usize> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(MAGIC_FP32)?;
    let name_bytes = model.arch.name().as_bytes();
    write_u32(&mut w, name_bytes.len() as u32)?;
    w.write_all(name_bytes)?;

    write_f32_slice(&mut w, &model.emb)?;
    for b in &model.blocks {
        write_f32_slice(&mut w, &b.norm1.g)?;
        if let Some(ref attn) = b.attn {
            write_f32_slice(&mut w, &attn.wq.w)?;
            write_f32_slice(&mut w, &attn.wk.w)?;
            write_f32_slice(&mut w, &attn.wv.w)?;
            write_f32_slice(&mut w, &attn.wo.w)?;
        }
        if let Some(ref m2) = b.mamba2 {
            write_f32_slice(&mut w, &m2.in_proj.w)?;
            write_f32_slice(&mut w, &m2.conv.w)?;
            write_f32_slice(&mut w, &m2.a_log)?;
            write_f32_slice(&mut w, &m2.dt_bias)?;
            write_f32_slice(&mut w, &m2.d_skip)?;
            write_f32_slice(&mut w, &m2.out_norm.g)?;
            write_f32_slice(&mut w, &m2.out_proj.w)?;
        }
        if let Some(ref cv) = b.conv {
            write_f32_slice(&mut w, &cv.w)?;
        }
        if let Some(ref pn1) = b.post_norm1 { write_f32_slice(&mut w, &pn1.g)?; }
        write_f32_slice(&mut w, &b.norm2.g)?;
        if let Some(ref f) = b.ffn {
            write_f32_slice(&mut w, &f.w_up.w)?;
            write_f32_slice(&mut w, &f.w_down.w)?;
        }
        if let Some(ref sw) = b.swiglu {
            write_f32_slice(&mut w, &sw.w_gate.w)?;
            write_f32_slice(&mut w, &sw.w_up.w)?;
            write_f32_slice(&mut w, &sw.w_down.w)?;
        }
        if let Some(ref pn2) = b.post_norm2 { write_f32_slice(&mut w, &pn2.g)?; }
        if let Some(ref m) = b.moe {
            write_f32_slice(&mut w, &m.router_w)?;
            for e in &m.experts {
                write_f32_slice(&mut w, &e.w_up.w)?;
                write_f32_slice(&mut w, &e.w_down.w)?;
            }
        }
    }
    for g in &model.talsg_gates {
        write_f32_slice(&mut w, &g.u)?;
        write_f32_slice(&mut w, &g.v)?;
        write_f32_slice(&mut w, &g.alpha)?;
    }
    for g in &model.mhc_gates {
        write_f32_slice(&mut w, &g.res_logit)?;
        write_f32_slice(&mut w, &g.pre_logit)?;
        write_f32_slice(&mut w, &g.post_logit)?;
    }
    if let Some(ref sn) = model.spec_norm {
        write_f32_slice(&mut w, &sn.g)?;
    }
    if let Some(ref sb) = model.spec_bank {
        write_f32_slice(&mut w, &sb.w_up.w)?;
        write_f32_slice(&mut w, &sb.w_down.w)?;
        write_f32_slice(&mut w, &model.spec_gate)?;
    }
    write_f32_slice(&mut w, &model.final_norm.g)?;
    write_f32_slice(&mut w, &model.lm_head.w)?;
    w.flush()?;
    Ok(std::fs::metadata(path)?.len() as usize)
}

/// Load full FP32 latent master weights (.fp32) with bit-exact master weight preservation.
pub fn load_fp32_checkpoint(path: &str) -> std::io::Result<TernaryModel> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    assert_eq!(&magic, MAGIC_FP32, "Invalid .fp32 checkpoint magic");
    let nlen = read_u32(&mut r)? as usize;
    let mut nbuf = vec![0u8; nlen];
    r.read_exact(&mut nbuf)?;
    let arch_name = String::from_utf8(nbuf).expect("Invalid UTF-8 arch name");
    let arch = ArchKind::from_name(&arch_name).expect("Unknown arch name");
    let mut model = TernaryModel::new(arch, 0);

    model.emb = read_f32_vec(&mut r)?;
    for b in &mut model.blocks {
        b.norm1.g = read_f32_vec(&mut r)?;
        if let Some(ref mut attn) = b.attn {
            attn.wq.w = read_f32_vec(&mut r)?;
            attn.wk.w = read_f32_vec(&mut r)?;
            attn.wv.w = read_f32_vec(&mut r)?;
            attn.wo.w = read_f32_vec(&mut r)?;
        }
        if let Some(ref mut m2) = b.mamba2 {
            m2.in_proj.w = read_f32_vec(&mut r)?;
            m2.conv.w = read_f32_vec(&mut r)?;
            m2.a_log = read_f32_vec(&mut r)?;
            m2.dt_bias = read_f32_vec(&mut r)?;
            m2.d_skip = read_f32_vec(&mut r)?;
            m2.out_norm.g = read_f32_vec(&mut r)?;
            m2.out_proj.w = read_f32_vec(&mut r)?;
        }
        if let Some(ref mut cv) = b.conv {
            cv.w = read_f32_vec(&mut r)?;
        }
        if let Some(ref mut pn1) = b.post_norm1 { pn1.g = read_f32_vec(&mut r)?; }
        b.norm2.g = read_f32_vec(&mut r)?;
        if let Some(ref mut f) = b.ffn {
            f.w_up.w = read_f32_vec(&mut r)?;
            f.w_down.w = read_f32_vec(&mut r)?;
        }
        if let Some(ref mut sw) = b.swiglu {
            sw.w_gate.w = read_f32_vec(&mut r)?;
            sw.w_up.w = read_f32_vec(&mut r)?;
            sw.w_down.w = read_f32_vec(&mut r)?;
        }
        if let Some(ref mut pn2) = b.post_norm2 { pn2.g = read_f32_vec(&mut r)?; }
        if let Some(ref mut m) = b.moe {
            m.router_w = read_f32_vec(&mut r)?;
            for e in &mut m.experts {
                e.w_up.w = read_f32_vec(&mut r)?;
                e.w_down.w = read_f32_vec(&mut r)?;
            }
        }
    }
    for g in &mut model.talsg_gates {
        g.u = read_f32_vec(&mut r)?;
        g.v = read_f32_vec(&mut r)?;
        g.alpha = read_f32_vec(&mut r)?;
    }
    for g in &mut model.mhc_gates {
        g.res_logit = read_f32_vec(&mut r)?;
        g.pre_logit = read_f32_vec(&mut r)?;
        g.post_logit = read_f32_vec(&mut r)?;
    }
    if let Some(ref mut sn) = model.spec_norm {
        sn.g = read_f32_vec(&mut r)?;
    }
    if let Some(ref mut sb) = model.spec_bank {
        sb.w_up.w = read_f32_vec(&mut r)?;
        sb.w_down.w = read_f32_vec(&mut r)?;
        model.spec_gate = read_f32_vec(&mut r)?;
    }
    model.final_norm.g = read_f32_vec(&mut r)?;
    model.lm_head.w = read_f32_vec(&mut r)?;
    Ok(model)
}

pub fn load_any_model(path: &str) -> std::io::Result<TernaryModel> {
    if path.ends_with(".fp32") {
        load_fp32_checkpoint(path)
    } else {
        load_packed_model(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_packed_t158_save_load_bit_exact_parity() {
        let model = TernaryModel::new(ArchKind::TernaryDualPath, 77);
        let path = "/var/tmp/test_parity.t158";
        let bytes = save_packed_model(&model, path).expect("save failed");
        println!("Saved 2.44M 1.58-bit model in {} bytes ({:.2} KB)", bytes, bytes as f64 / 1024.0);
        let loaded = load_packed_model(path).expect("load failed");
        let _ = std::fs::remove_file(path);

        let toks = vec![1usize, 67, 65, 76, 67, 32, 50, 43, 51];
        let (l1, _) = model.forward(&toks);
        let (l2, _) = loaded.forward(&toks);
        let max_diff = l1
            .iter()
            .zip(l2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("Packed .t158 save/load max logit diff = {:.2e}", max_diff);
        assert!(max_diff < 1e-5, "Bit-exact parity failed: max_diff={}", max_diff);
    }

    #[test]
    fn test_fp32_checkpoint_exact_parity() {
        let model = TernaryModel::new(ArchKind::SparseMoEBitNet, 88);
        let path = "/var/tmp/test_parity.fp32";
        let _ = save_fp32_checkpoint(&model, path).expect("save fp32 failed");
        let loaded = load_fp32_checkpoint(path).expect("load fp32 failed");
        let _ = std::fs::remove_file(path);
        let toks = vec![1usize, 67, 65, 76, 67, 32, 50, 43, 51];
        let (l1, _) = model.forward(&toks);
        let (l2, _) = loaded.forward(&toks);
        let max_diff = l1.iter().zip(l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("FP32 master checkpoint save/load max logit diff = {:.2e}", max_diff);
        assert_eq!(max_diff, 0.0);
    }

    #[test]
    fn test_mamba2_t158_and_fp32_exact_parity() {
        let model = TernaryModel::new(ArchKind::TernaryMamba2, 123);
        let toks = vec![1usize, 67, 65, 76, 67, 32, 50, 43, 51];
        let (l_ref, _) = model.forward(&toks);

        let p_t158 = "/var/tmp/test_mamba2_parity.t158";
        let bytes_t158 = save_packed_model(&model, p_t158).expect("save mamba2 t158 failed");
        let m_t158 = load_packed_model(p_t158).expect("load mamba2 t158 failed");
        let _ = std::fs::remove_file(p_t158);
        let (l_t158, _) = m_t158.forward(&toks);
        let diff_t158 = l_ref.iter().zip(l_t158.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

        let p_fp32 = "/var/tmp/test_mamba2_parity.fp32";
        let _ = save_fp32_checkpoint(&model, p_fp32).expect("save mamba2 fp32 failed");
        let m_fp32 = load_fp32_checkpoint(p_fp32).expect("load mamba2 fp32 failed");
        let _ = std::fs::remove_file(p_fp32);
        let (l_fp32, _) = m_fp32.forward(&toks);
        let diff_fp32 = l_ref.iter().zip(l_fp32.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

        println!(
            "TernaryMamba2 parity: .t158 ({:.1} KB) max_diff={:.2e} | .fp32 max_diff={:.2e}",
            bytes_t158 as f64 / 1024.0, diff_t158, diff_fp32
        );
        assert_eq!(diff_t158, 0.0, "TernaryMamba2 .t158 parity diff={:.2e}", diff_t158);
        assert_eq!(diff_fp32, 0.0, "TernaryMamba2 .fp32 parity diff={:.2e}", diff_fp32);
    }

    #[test]
    fn test_apex_v4_t158_and_fp32_exact_parity() {
        let model = TernaryModel::new(ArchKind::TernaryApexV4, 42);
        let p_t158 = "/var/tmp/test_apex_v4.t158";
        let p_fp32 = "/var/tmp/test_apex_v4.fp32";
        let b1 = save_packed_model(&model, p_t158).expect("save t158");
        let _ = save_fp32_checkpoint(&model, p_fp32).expect("save fp32");
        let m1 = load_packed_model(p_t158).expect("load t158");
        let m2 = load_fp32_checkpoint(p_fp32).expect("load fp32");
        let _ = std::fs::remove_file(p_t158);
        let _ = std::fs::remove_file(p_fp32);
        let toks = vec![1usize, 67, 65, 76, 67, 32, 50, 43, 51];
        let (l0, _) = model.forward(&toks);
        let (l1, _) = m1.forward(&toks);
        let (l2, _) = m2.forward(&toks);
        let d1 = l0.iter().zip(l1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d2 = l0.iter().zip(l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("TernaryApexV4 parity: .t158 ({:.1} KB) max_diff={:.2e} | .fp32 max_diff={:.2e}", b1 as f64 / 1024.0, d1, d2);
        assert_eq!(d1, 0.0);
        assert_eq!(d2, 0.0);
    }

    #[test]
    fn test_apex_mhc_t158_and_fp32_exact_parity() {
        let model = TernaryModel::new(ArchKind::ApexMHC, 42);
        let p_t158 = "/var/tmp/test_apex_mhc.t158";
        let p_fp32 = "/var/tmp/test_apex_mhc.fp32";
        let b1 = save_packed_model(&model, p_t158).expect("save t158");
        let _ = save_fp32_checkpoint(&model, p_fp32).expect("save fp32");
        let m1 = load_packed_model(p_t158).expect("load t158");
        let m2 = load_fp32_checkpoint(p_fp32).expect("load fp32");
        let _ = std::fs::remove_file(p_t158);
        let _ = std::fs::remove_file(p_fp32);
        let toks = vec![1usize, 67, 65, 76, 67, 32, 50, 43, 51];
        let (l0, _) = model.forward(&toks);
        let (l1, _) = m1.forward(&toks);
        let (l2, _) = m2.forward(&toks);
        let d1 = l0.iter().zip(l1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d2 = l0.iter().zip(l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("ApexMHC parity: .t158 ({:.1} KB) max_diff={:.2e} | .fp32 max_diff={:.2e}", b1 as f64 / 1024.0, d1, d2);
        assert_eq!(d1, 0.0);
        assert_eq!(d2, 0.0);
    }

    #[test]
    fn test_apex_ssm3to1_t158_and_fp32_exact_parity() {
        let model = TernaryModel::new(ArchKind::ApexSSM3to1, 42);
        let p_t158 = "/var/tmp/test_apex_ssm3to1.t158";
        let p_fp32 = "/var/tmp/test_apex_ssm3to1.fp32";
        let b1 = save_packed_model(&model, p_t158).expect("save t158");
        let _ = save_fp32_checkpoint(&model, p_fp32).expect("save fp32");
        let m1 = load_packed_model(p_t158).expect("load t158");
        let m2 = load_fp32_checkpoint(p_fp32).expect("load fp32");
        let _ = std::fs::remove_file(p_t158);
        let _ = std::fs::remove_file(p_fp32);
        let toks = vec![1usize, 67, 65, 76, 67, 32, 50, 43, 51];
        let (l0, _) = model.forward(&toks);
        let (l1, _) = m1.forward(&toks);
        let (l2, _) = m2.forward(&toks);
        let d1 = l0.iter().zip(l1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d2 = l0.iter().zip(l2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("ApexSSM3to1 parity: .t158 ({:.1} KB) max_diff={:.2e} | .fp32 max_diff={:.2e}", b1 as f64 / 1024.0, d1, d2);
        assert_eq!(d1, 0.0);
        assert_eq!(d2, 0.0);
    }
}
