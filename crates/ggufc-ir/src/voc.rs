//! Voice IR: the speech decoder of a TTS model (Soprano's Vocos), compiled next to its
//! language model. Feature frames (the language model's final normalized hidden
//! states) in, PCM out:
//!
//!   rows    = frames upsampled `upscale` times in time (bilinear, align corners)
//!   x       = layer_norm(rows W_in^T + b_in)
//!   n_block times: x += gamma * (gelu_erf(layer_norm(dwconv(x) + b) W1^T + b1) W2^T + b2)
//!                  (dwconv: depthwise over time, `kernel` taps, zero padded, its input
//!                  and taps rounded to fp16 as ggml's im2col does)
//!   y       = layer_norm(x) W_out^T + b_out: n_fft/2+1 log magnitudes, then phases
//!   frame   = min(exp(mag), 100) * (cos phase, sin phase), inverse FFT, periodic Hann,
//!             overlap-add with hop `hop`, divided by the summed squared window
//!
//! The generated decoder streams: rows go through the blocks in chunks of `chunk`, each
//! block keeping the `kernel / 2` rows on each side that its convolution needs, so the
//! samples are the same as decoding the whole utterance at once.

use std::fmt::Write;

use ggufc_gguf::GgmlType;

use crate::detmath;
use crate::kernel::{Isa, Plane, PlaneSlot};
use crate::model::Weight;

#[derive(Debug, Clone, PartialEq)]
pub struct VocHp {
    /// Width of a feature frame (the language model's dim).
    pub n_in: u32,
    pub dim: u32,
    pub ff: u32,
    pub n_block: u32,
    /// Taps of the depthwise convolution (odd).
    pub kernel: u32,
    pub eps: f32,
    pub n_fft: u32,
    pub hop: u32,
    pub upscale: u32,
    pub rate: u32,
}

impl VocHp {
    /// Rows of context the convolution reads on each side.
    pub fn halo(&self) -> u32 {
        self.kernel / 2
    }
    /// Values per output row: n_fft/2+1 log magnitudes and as many phases.
    pub fn n_out(&self) -> u32 {
        self.n_fft + 2
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VocModel {
    pub hp: VocHp,
    /// Keys: input, input_b, norm, norm_b, out_norm, out_norm_b, out, out_b; per block
    /// (layer = block): gamma, dw, dw_b, bnorm, bnorm_b, pw1, pw1_b, pw2, pw2_b.
    pub weights: Vec<Weight>,
}

/// Expected (key, block, dims, type) of every decoder weight.
fn expected(hp: &VocHp) -> Vec<(&'static str, Option<u32>, Vec<u64>, GgmlType)> {
    let (n_in, d, ff, no) = (u64::from(hp.n_in), u64::from(hp.dim), u64::from(hp.ff), u64::from(hp.n_out()));
    let f = GgmlType::F32;
    let mut v = vec![
        ("input", None, vec![n_in, d], f),
        ("input_b", None, vec![d], f),
        ("norm", None, vec![d], f),
        ("norm_b", None, vec![d], f),
    ];
    for l in 0..hp.n_block {
        v.extend([
            ("gamma", Some(l), vec![d], f),
            ("dw", Some(l), vec![u64::from(hp.kernel), 1, d], GgmlType::F16),
            ("dw_b", Some(l), vec![d], f),
            ("bnorm", Some(l), vec![d], f),
            ("bnorm_b", Some(l), vec![d], f),
            ("pw1", Some(l), vec![d, ff], f),
            ("pw1_b", Some(l), vec![ff], f),
            ("pw2", Some(l), vec![ff, d], f),
            ("pw2_b", Some(l), vec![d], f),
        ]);
    }
    v.extend([("out_norm", None, vec![d], f), ("out_norm_b", None, vec![d], f), ("out", None, vec![d, no], f), ("out_b", None, vec![no], f)]);
    v
}

/// Shape pass: every weight present once with its expected shape and type, nothing
/// else, and hyperparameters the generated decoder supports.
pub fn check(m: VocModel, lm_dim: u32) -> Result<VocModel, String> {
    let hp = &m.hp;
    if hp.n_in != lm_dim {
        return Err(format!("voice decoder takes frames of {}, the language model's dim is {lm_dim}", hp.n_in));
    }
    if hp.kernel.is_multiple_of(2) {
        return Err(format!("voice decoder: convolution of {} taps, an odd count is needed", hp.kernel));
    }
    if !hp.n_fft.is_power_of_two() || hp.n_fft < 4 || hp.hop == 0 || hp.n_fft < 2 * hp.hop || !hp.n_fft.is_multiple_of(hp.hop) || !hp.hop.is_multiple_of(2) {
        return Err(format!("voice decoder: n_fft {} and hop {} not supported (power of two, hop an even divisor)", hp.n_fft, hp.hop));
    }
    if hp.upscale == 0 || hp.n_block == 0 || hp.dim == 0 || hp.ff == 0 {
        return Err("voice decoder: empty dimension".into());
    }
    let exp = expected(hp);
    for w in &m.weights {
        let Some((_, _, dims, ty)) = exp.iter().find(|(k, l, _, _)| *k == w.key && *l == w.layer) else {
            return Err(format!("voice decoder: unexpected weight {} (block {:?})", w.key, w.layer));
        };
        if &w.dims != dims || w.ty != *ty {
            return Err(format!("voice decoder: tensor '{}' is {} {:?}, expected {} {:?}", w.src, w.ty, w.dims, ty, dims));
        }
    }
    for (k, l, _, _) in &exp {
        if m.weights.iter().filter(|w| w.key == *k && w.layer == *l).count() != 1 {
            return Err(format!("voice decoder: weight {k} (block {l:?}) missing or repeated"));
        }
    }
    Ok(m)
}

#[derive(Debug, Clone, PartialEq)]
pub struct VocWeight {
    pub key: String,
    pub layer: Option<u32>,
    pub src: String,
    pub ty: GgmlType,
    pub dims: Vec<u64>,
    /// One plane: f32 values (Plane::F) or the fp16 taps as stored (Plane::B).
    pub plane: PlaneSlot,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VocIr {
    pub hp: VocHp,
    pub weights: Vec<VocWeight>,
    /// Rows per chunk (a multiple of `upscale`, at least two frames of rows).
    pub chunk: u32,
    /// Rows each stage buffer holds: chunk + (n_block + 1) * halo (see `rows_bound`).
    pub rows: u32,
    /// Width of the scratch rows: max(ff, n_out).
    pub scratch: u32,
    /// Kernel of the decoder's matmuls.
    pub matmul: &'static str,
    /// Samples m_voice_push and m_voice_end write at most.
    pub max_push: u32,
    pub max_end: u32,
    /// Periodic Hann window, then cos and sin of 2 pi i / n_fft (llama.cpp's tables:
    /// sinf of the angle rounded to f32).
    pub hann: Vec<f32>,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    /// Byte offsets of the three tables in weights.bin; set by `plan_weights`.
    pub table_offsets: Option<(u64, u64, u64)>,
}

/// Rows a stage buffer must hold: block l keeps `halo` rows before and `halo` rows
/// after its last output, and receives at most chunk + l * halo rows in the final
/// cascade (each block's final output is its pending rows plus its input).
pub fn rows_bound(hp: &VocHp, chunk: u32) -> u32 {
    chunk + (hp.n_block + 1) * hp.halo()
}

/// Lowering: kernel choice, chunk, buffer sizes and the FFT and window tables.
pub fn lower(m: VocModel, isa: Isa, chunk: u32) -> Result<VocIr, String> {
    let hp = m.hp;
    if chunk == 0 || !chunk.is_multiple_of(hp.upscale) || chunk < 2 * hp.upscale {
        return Err(format!("voice chunk {chunk} rows: a multiple of {} and at least {} is needed", hp.upscale, 2 * hp.upscale));
    }
    let matmul = match isa {
        Isa::Generic => "k_matmul_f32_generic",
        Isa::Neon => "k_matmul_f32_neon",
    };
    let weights = m
        .weights
        .into_iter()
        .map(|w| {
            let n: u64 = w.dims.iter().product();
            let plane = match w.ty {
                GgmlType::F32 => PlaneSlot { plane: Plane::F, bytes: n * 4, offset: None },
                GgmlType::F16 => PlaneSlot { plane: Plane::B, bytes: n * 2, offset: None },
                t => return Err(format!("voice decoder: tensor '{}' of type {t} has no layout", w.src)),
            };
            Ok(VocWeight { key: w.key, layer: w.layer, src: w.src, ty: w.ty, dims: w.dims, plane })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let n = hp.n_fft;
    let (mut hann, mut cos, mut sin) = (vec![], vec![], vec![]);
    for i in 0..n {
        // llama.cpp: theta = 2 pi i / n in double, sinf / cosf of it as a float
        let theta = (2.0 * std::f64::consts::PI * f64::from(i) / f64::from(n)) as f32;
        let (s, c) = detmath::sin_cos_f32(theta);
        sin.push(s);
        cos.push(c);
        hann.push((0.5 * (1.0 - f64::from(c))) as f32); // 0.5 * (1.0 - cosf(..)) in double
    }
    let rows = rows_bound(&hp, chunk);
    let scratch = hp.ff.max(hp.n_out());
    let max_push = chunk * hp.hop;
    // the final cascade's rows, then the tail of the overlap-add (n_fft - hop samples)
    let max_end = (chunk + hp.n_block * hp.halo()) * hp.hop + (hp.n_fft - hp.hop);
    Ok(VocIr { hp, weights, chunk, rows, scratch, matmul, max_push, max_end, hann, cos, sin, table_offsets: None })
}

impl VocIr {
    pub fn dump(&self) -> String {
        let h = &self.hp;
        let mut s = String::new();
        let _ = writeln!(
            s,
            "voice decoder n_in={} dim={} ff={} blocks={} kernel={} eps={:e} n_fft={} hop={} upscale={} rate={}",
            h.n_in, h.dim, h.ff, h.n_block, h.kernel, h.eps, h.n_fft, h.hop, h.upscale, h.rate
        );
        let _ = writeln!(s, "  chunk {} rows, stage buffers {} rows, scratch width {}, matmul {}", self.chunk, self.rows, self.scratch, self.matmul);
        let _ = writeln!(s, "  samples: push <= {}, end <= {}", self.max_push, self.max_end);
        for w in &self.weights {
            let _ = writeln!(s, "  {}{} {} {:?} {:?} {} bytes", w.key, w.layer.map(|l| format!("[{l}]")).unwrap_or_default(), w.ty, w.dims, w.plane.plane, w.plane.bytes);
        }
        s
    }

    /// Bytes of the decoder state struct m_voice (runtime/voice/voice.h), under the C
    /// layout rules: 5 + 3 * (n_block + 1) int32 counters, then f32 arrays. The
    /// generated code checks it at compile time.
    pub fn state_bytes(&self) -> u64 {
        let h = &self.hp;
        let ints = 5 + 3 * (u64::from(h.n_block) + 1);
        let floats = u64::from(h.n_in) * (1 + u64::from(self.chunk))
            + (u64::from(h.n_block) + 1) * u64::from(self.rows) * u64::from(h.dim)
            + u64::from(self.rows) * u64::from(h.dim)
            + u64::from(self.rows) * u64::from(self.scratch)
            + 4 * u64::from(h.n_fft)
            + 2 * u64::from(h.n_fft);
        ints * 4 + floats * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn hp() -> VocHp {
        VocHp { n_in: 8, dim: 12, ff: 20, n_block: 3, kernel: 3, eps: 1e-6, n_fft: 16, hop: 4, upscale: 4, rate: 32000 }
    }

    pub fn tiny() -> VocModel {
        let hp = hp();
        let weights = expected(&hp)
            .into_iter()
            .map(|(k, l, dims, ty)| Weight { key: k.into(), layer: l, src: format!("{k}{l:?}"), ty, dims })
            .collect();
        VocModel { hp, weights }
    }

    #[test]
    fn check_accepts_the_exact_set_only() {
        assert!(check(tiny(), 8).is_ok());
        assert!(check(tiny(), 16).unwrap_err().contains("frames of 8"));
        let mut m = tiny();
        m.weights.pop();
        assert!(check(m, 8).unwrap_err().contains("out_b"));
        let mut m = tiny();
        m.weights[5].dims = vec![3, 1, 13];
        assert!(check(m, 8).unwrap_err().contains("expected"));
        let mut m = tiny();
        m.hp.kernel = 4;
        assert!(check(m, 8).unwrap_err().contains("odd"));
    }

    #[test]
    fn tables_and_sizes() {
        let v = lower(check(tiny(), 8).unwrap(), Isa::Neon, 8).unwrap();
        assert_eq!(v.matmul, "k_matmul_f32_neon");
        assert_eq!(v.rows, 8 + 4);
        assert_eq!(v.scratch, 20);
        assert_eq!((v.max_push, v.max_end), (32, (8 + 3) * 4 + 12));
        assert_eq!((v.hann[0], v.hann[8], v.cos[4], v.sin[4]), (0.0, 1.0, (std::f32::consts::FRAC_PI_2).cos(), 1.0));
        assert_eq!(v.weights.iter().find(|w| w.key == "dw").unwrap().plane.plane, Plane::B);
        assert!(lower(check(tiny(), 8).unwrap(), Isa::Generic, 6).unwrap_err().contains("multiple of 4"));
        assert!(v.dump().contains("chunk 8 rows, stage buffers 12 rows"));
    }

    /// The cascade the runtime runs (runtime/voice/vocos.c), counting rows only: no
    /// stage buffer ever holds more than `rows_bound` rows, every row reaches the head
    /// once, and pushes and the end write at most max_push and max_end samples.
    #[test]
    fn streaming_cascade_fits_the_buffers() {
        for n_block in [1u32, 3, 8] {
            for kernel in [1u32, 3, 7] {
                for chunk in [8u32, 12, 32] {
                    let hp = VocHp { n_block, kernel, ..hp() };
                    let v = lower(VocModel { hp: hp.clone(), weights: vec![] }, Isa::Generic, chunk).unwrap();
                    let h = hp.halo() as i64;
                    for n_frames in 2..40i64 {
                        let nb = n_block as usize;
                        // per stage (blocks, then the head): first absolute row held, rows held
                        let (mut base, mut cnt, mut done) = (vec![0i64; nb + 1], vec![0i64; nb + 1], vec![0i64; nb]);
                        let (mut pend, mut head_rows, mut max_held) = (0i64, 0i64, 0i64);
                        let mut cascade = |pend: &mut i64, fin: bool, head_rows: &mut i64| -> i64 {
                            cnt[0] += *pend;
                            *pend = 0;
                            for l in 0..nb {
                                max_held = max_held.max(cnt[l]);
                                let total = base[l] + cnt[l];
                                let lim = if fin { total } else { total - h };
                                if lim > done[l] {
                                    cnt[l + 1] += lim - done[l];
                                    done[l] = lim;
                                    let keep = (done[l] - h).max(base[l]);
                                    cnt[l] -= keep - base[l];
                                    base[l] = keep;
                                }
                            }
                            max_held = max_held.max(cnt[nb]);
                            let out = cnt[nb];
                            base[nb] += out;
                            cnt[nb] = 0;
                            *head_rows += out;
                            out
                        };
                        let mut max_rows_push = 0;
                        for f in 0..n_frames {
                            pend += if f == 0 { 1 } else { i64::from(hp.upscale) };
                            if pend > i64::from(chunk) - i64::from(hp.upscale) {
                                max_rows_push = max_rows_push.max(cascade(&mut pend, false, &mut head_rows));
                            }
                        }
                        let end_rows = cascade(&mut pend, true, &mut head_rows);
                        let n_up = i64::from(hp.upscale) * (n_frames - 1) + 1;
                        assert_eq!(head_rows, n_up, "every row reaches the head once");
                        assert!(max_held <= i64::from(v.rows), "held {max_held} > {} (blocks {n_block} kernel {kernel} chunk {chunk})", v.rows);
                        assert!(max_rows_push * i64::from(hp.hop) <= i64::from(v.max_push));
                        assert!((end_rows + 1) * i64::from(hp.hop) <= i64::from(v.max_end));
                    }
                }
            }
        }
    }
}
