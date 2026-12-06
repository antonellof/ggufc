//! Hear IR: the audio encoder of a speech recognizer (Qwen3-ASR's, GGUF projector type
//! qwen3a), compiled next to its text decoder. 16 kHz PCM in, audio embeddings of the
//! decoder's width out (fed to m_eval_embd):
//!
//!   mel     = log10 mel spectrogram (reflect padding n_fft/2, periodic Hann window,
//!             |DFT|^2, Slaney filterbank), the last frame dropped, clamped to its
//!             maximum - 8, (x + 4) / 4
//!   windows of `window` frames, each encoded on its own:
//!     chunks of `chunk` frames (the last zero padded):
//!       3 x (conv2d 3x3 stride 2 padding 1 + bias, GELU-erf); token t of the chunk is
//!       the features c * f3 + f of time step t; x W_conv_out^T + pos[t]
//!     the outputs of the padding dropped
//!     n_layer times: x += attn(ln1(x)); x += W_down gelu_erf(W_up ln2(x) + b) + b
//!       (attention over the whole window, with biases)
//!     y = W_2 gelu_erf(W_1 post_ln(x) + b_1) + b_2
//!
//! This is llama.cpp's graph (tools/mtmd/models/qwen3a.cpp). Matmuls with Q8_0 weights
//! quantize their input rows to Q8_0, as ggml does; F16 weights are widened to f32.

use std::fmt::Write;

use ggufc_gguf::GgmlType;

use crate::detmath;
use crate::kernel::{Isa, Plane, PlaneSlot};
use crate::model::Weight;

#[derive(Debug, Clone, PartialEq)]
pub struct HearHp {
    pub n_mel: u32,
    /// Encoder width, feed forward width, layers, heads.
    pub dim: u32,
    pub ff: u32,
    pub n_layer: u32,
    pub n_head: u32,
    pub eps: f32,
    /// Width of the output embeddings (the text decoder's dim).
    pub n_out: u32,
    /// Channels of the convolutions.
    pub ch: u32,
    pub n_fft: u32,
    pub hop: u32,
    pub rate: u32,
    /// Mel frames per convolution chunk and per encoder window.
    pub chunk: u32,
    pub window: u32,
}

/// Output size of a 3-tap, stride 2, padding 1 convolution over n values.
fn half(n: u32) -> u32 {
    (n - 1) / 2 + 1
}

impl HearHp {
    /// Mel bins after the three convolutions.
    pub fn f3(&self) -> u32 {
        half(half(half(self.n_mel)))
    }
    /// Tokens per chunk (time steps after the three convolutions).
    pub fn t3(&self) -> u32 {
        half(half(half(self.chunk)))
    }
    /// Features per token: channels x mel bins after the convolutions.
    pub fn feat(&self) -> u32 {
        self.ch * self.f3()
    }
    pub fn n_bin(&self) -> u32 {
        self.n_fft / 2 + 1
    }
    /// Encoder rows of a window of n frames: whole chunks give t3 tokens each, the
    /// rest the outputs of its own frames (llama.cpp's qwen3a_tokens_for_frames).
    pub fn rows_for_frames(&self, n: u32) -> u32 {
        let r = n % self.chunk;
        (n / self.chunk) * self.t3() + if r > 0 { half(half(half(r))) } else { 0 }
    }
    /// Mel frames kept for n samples (at least one).
    pub fn frames_for_samples(&self, n: u32) -> u32 {
        (n / self.hop).max(1)
    }
    /// Output rows for n samples: whole windows, then the rest.
    pub fn rows_for_samples(&self, n: u32) -> u32 {
        let f = self.frames_for_samples(n);
        (f / self.window) * self.rows_for_frames(self.window) + self.rows_for_frames(f % self.window)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HearModel {
    pub hp: HearHp,
    /// Keys: pos, c1, c1_b, c2, c2_b, c3, c3_b, conv_out, post_ln, post_ln_b, mm1, mm1_b,
    /// mm2, mm2_b; per layer: ln1, ln1_b, q, q_b, k, k_b, v, v_b, o, o_b, ln2, ln2_b, up,
    /// up_b, down, down_b.
    pub weights: Vec<Weight>,
}

/// Weights whose type is a choice of the file (the linears of the transformer and the
/// projector); every other weight has one type.
const LINEARS: [&str; 8] = ["q", "k", "v", "o", "up", "down", "mm1", "mm2"];

/// Expected (key, layer, dims, type) of every encoder weight; linears listed as Q8_0.
fn expected(hp: &HearHp) -> Vec<(&'static str, Option<u32>, Vec<u64>, GgmlType)> {
    let (d, ff, ch, no) = (u64::from(hp.dim), u64::from(hp.ff), u64::from(hp.ch), u64::from(hp.n_out));
    let (f, h, q) = (GgmlType::F32, GgmlType::F16, GgmlType::Q8_0);
    let mut v = vec![
        ("pos", None, vec![d, u64::from(hp.t3())], f),
        ("c1", None, vec![3, 3, 1, ch], h),
        ("c1_b", None, vec![1, 1, ch], f),
        ("c2", None, vec![3, 3, ch, ch], h),
        ("c2_b", None, vec![1, 1, ch], f),
        ("c3", None, vec![3, 3, ch, ch], h),
        ("c3_b", None, vec![1, 1, ch], f),
        ("conv_out", None, vec![u64::from(hp.feat()), d], h),
    ];
    for l in 0..hp.n_layer {
        v.extend([
            ("ln1", Some(l), vec![d], f),
            ("ln1_b", Some(l), vec![d], f),
            ("q", Some(l), vec![d, d], q),
            ("q_b", Some(l), vec![d], f),
            ("k", Some(l), vec![d, d], q),
            ("k_b", Some(l), vec![d], f),
            ("v", Some(l), vec![d, d], q),
            ("v_b", Some(l), vec![d], f),
            ("o", Some(l), vec![d, d], q),
            ("o_b", Some(l), vec![d], f),
            ("ln2", Some(l), vec![d], f),
            ("ln2_b", Some(l), vec![d], f),
            ("up", Some(l), vec![d, ff], q),
            ("up_b", Some(l), vec![ff], f),
            ("down", Some(l), vec![ff, d], q),
            ("down_b", Some(l), vec![d], f),
        ]);
    }
    v.extend([
        ("post_ln", None, vec![d], f),
        ("post_ln_b", None, vec![d], f),
        ("mm1", None, vec![d, d], q),
        ("mm1_b", None, vec![d], f),
        ("mm2", None, vec![d, no], q),
        ("mm2_b", None, vec![no], f),
    ]);
    v
}

/// Shape pass: every weight present once with its expected shape and type, nothing
/// else, and hyperparameters the generated encoder supports. The position table may
/// have more rows than a chunk has tokens; only the first t3 are used (and packed).
pub fn check(mut m: HearModel, lm_dim: u32) -> Result<HearModel, String> {
    let hp = &m.hp;
    if hp.n_out != lm_dim {
        return Err(format!("audio encoder gives embeddings of {}, the text decoder's dim is {lm_dim}", hp.n_out));
    }
    if hp.n_head == 0 || !hp.dim.is_multiple_of(hp.n_head) {
        return Err(format!("audio encoder: width {} is not a multiple of {} heads", hp.dim, hp.n_head));
    }
    if !hp.dim.is_multiple_of(32) || !hp.ff.is_multiple_of(32) || hp.ff < hp.dim {
        return Err(format!("audio encoder: widths {} and {} must be multiples of 32 (Q8_0 rows), ff >= dim", hp.dim, hp.ff));
    }
    if hp.n_mel == 0 || hp.chunk == 0 || hp.ch == 0 || hp.n_layer == 0 || !hp.window.is_multiple_of(hp.chunk) || hp.window == 0 {
        return Err("audio encoder: empty dimension or a window that is not whole chunks".into());
    }
    if hp.n_fft < 2 || hp.hop == 0 || !hp.n_fft.is_multiple_of(2) {
        return Err(format!("audio encoder: n_fft {} and hop {} not supported", hp.n_fft, hp.hop));
    }
    let exp = expected(hp);
    for w in &mut m.weights {
        let Some((_, _, dims, ty)) = exp.iter().find(|(k, l, _, _)| *k == w.key && *l == w.layer) else {
            return Err(format!("audio encoder: unexpected weight {} (layer {:?})", w.key, w.layer));
        };
        let dims_ok = if w.key == "pos" { w.dims.len() == 2 && w.dims[0] == dims[0] && w.dims[1] >= dims[1] } else { &w.dims == dims };
        if !dims_ok {
            return Err(format!("audio encoder: tensor '{}' is {:?}, expected {:?}", w.src, w.dims, dims));
        }
        if w.ty != *ty {
            let what = if LINEARS.contains(&w.key.as_str()) { "Q8_0 linears are supported" } else { "expected" };
            return Err(format!("audio encoder: tensor '{}' is {}, {what} {}", w.src, w.ty, ty));
        }
        if w.key == "pos" {
            w.dims = dims.clone(); // the first t3 rows
        }
    }
    for (k, l, _, _) in &exp {
        if m.weights.iter().filter(|w| w.key == *k && w.layer == *l).count() != 1 {
            return Err(format!("audio encoder: weight {k} (layer {l:?}) missing or repeated"));
        }
    }
    Ok(m)
}

#[derive(Debug, Clone, PartialEq)]
pub struct HearWeight {
    pub key: String,
    pub layer: Option<u32>,
    pub src: String,
    pub ty: GgmlType,
    pub dims: Vec<u64>,
    /// F32: one F plane; F16: the values as stored (B); Q8_0: Q and D planes.
    pub planes: Vec<PlaneSlot>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HearIr {
    pub hp: HearHp,
    pub weights: Vec<HearWeight>,
    /// Longest input in samples, and the mel frames and output rows it gives.
    pub max_samples: u32,
    pub max_frames: u32,
    pub max_rows: u32,
    /// Encoder rows of a whole window.
    pub win_rows: u32,
    /// Kernels: fp16-weight matmul, Q8_0 matmul, Q8_0 quantizer, f32 dot.
    pub matmul_f16: &'static str,
    pub matmul_q8: &'static str,
    pub quantize: &'static str,
    pub dot: &'static str,
    /// Periodic Hann window, cos and sin of 2 pi i / n_fft (llama.cpp's tables), the
    /// mel filterbank [n_mel][n_bin].
    pub hann: Vec<f32>,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub mel_fb: Vec<f32>,
    /// Cores the encoder runs on (m_hear_encode_on); each has its own scratch rows.
    pub cores: u32,
    /// Byte offsets of the four tables in weights.bin; set by `plan_weights`.
    pub table_offsets: Option<[u64; 4]>,
}

/// Slaney mel filterbank, area normalized, as llama.cpp's fill_mel_filterbank_matrix:
/// in double (deterministic exp and log), rounded to f32.
fn mel_filterbank(hp: &HearHp) -> Vec<f32> {
    let log_step = detmath::ln64(6.4) / 27.0;
    let hz_to_mel = |f: f64| if f < 1000.0 { f * (3.0 / 200.0) } else { 15.0 + detmath::ln64(f / 1000.0) / log_step };
    let mel_to_hz = |m: f64| if m < 15.0 { m / (3.0 / 200.0) } else { 1000.0 * detmath::exp64((m - 15.0) * log_step) };
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(0.5 * f64::from(hp.rate)));
    let n = hp.n_mel as usize;
    let hz: Vec<f64> = (0..n + 2).map(|i| mel_to_hz(lo + (hi - lo) * (i as f64 / (n + 1) as f64))).collect();
    let step = f64::from(hp.rate) / f64::from(hp.n_fft);
    let mut out = Vec::with_capacity(n * hp.n_bin() as usize);
    for m in 0..n {
        let (l, c, r) = (hz[m], hz[m + 1], hz[m + 2]);
        let enorm = 2.0 / (r - l).max(1e-30);
        for k in 0..hp.n_bin() {
            let f = f64::from(k) * step;
            let w = if f >= l && f <= c {
                (f - l) / (c - l).max(1e-30)
            } else if f > c && f <= r {
                (r - f) / (r - c).max(1e-30)
            } else {
                0.0
            };
            out.push((w * enorm) as f32);
        }
    }
    out
}

/// Lowering: kernel choice, the length bound, planes and tables.
pub fn lower(m: HearModel, isa: Isa, max_samples: u32, cores: u32) -> Result<HearIr, String> {
    let hp = m.hp;
    if cores == 0 {
        return Err("audio encoder: no cores".into());
    }
    if max_samples < hp.hop {
        return Err(format!("audio encoder: at least {} samples of input are needed", hp.hop));
    }
    let (matmul_f16, matmul_q8, quantize, dot) = match isa {
        Isa::Generic => ("k_matmul_f16_generic", "k_matmul_q8_0_generic", "k_quantize_q8_0_generic", "k_dot_f32_generic"),
        Isa::Neon => ("k_matmul_f16_neon", "k_matmul_q8_0_auto", "k_quantize_q8_0_neon", "k_dot_f32_neon"),
    };
    let weights = m
        .weights
        .into_iter()
        .map(|w| {
            let n: u64 = w.dims.iter().product();
            let slot = |plane, bytes| PlaneSlot { plane, bytes, offset: None };
            let planes = match w.ty {
                GgmlType::F32 => vec![slot(Plane::F, n * 4)],
                GgmlType::F16 => vec![slot(Plane::B, n * 2)],
                GgmlType::Q8_0 => vec![slot(Plane::Q, n), slot(Plane::D, n / 32 * 2)],
                t => return Err(format!("audio encoder: tensor '{}' of type {t} has no layout", w.src)),
            };
            Ok(HearWeight { key: w.key, layer: w.layer, src: w.src, ty: w.ty, dims: w.dims, planes })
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
        hann.push((0.5 * (1.0 - f64::from(c))) as f32);
    }
    let mel_fb = mel_filterbank(&hp);
    Ok(HearIr {
        max_frames: hp.frames_for_samples(max_samples),
        max_rows: hp.rows_for_samples(max_samples),
        win_rows: hp.rows_for_frames(hp.window),
        hp,
        weights,
        max_samples,
        matmul_f16,
        matmul_q8,
        quantize,
        dot,
        hann,
        cos,
        sin,
        mel_fb,
        cores,
        table_offsets: None,
    })
}

impl HearIr {
    /// Sizes of the conv stages: (mel bins, time steps) after convolution 1, 2, 3.
    pub fn conv_dims(&self) -> [(u32, u32); 3] {
        let h = &self.hp;
        [(half(h.n_mel), half(h.chunk)), (half(half(h.n_mel)), half(half(h.chunk))), (h.f3(), h.t3())]
    }

    /// Floats of the im2col rows: one output row of a convolution at a time.
    pub fn col_floats(&self) -> u64 {
        let [(_, t1), (_, t2), (_, t3)] = self.conv_dims();
        let ch = u64::from(self.hp.ch);
        (u64::from(t1) * 9).max(u64::from(t2) * 9 * ch).max(u64::from(t3) * 9 * ch)
    }

    pub fn dump(&self) -> String {
        let h = &self.hp;
        let mut s = String::new();
        let _ = writeln!(
            s,
            "audio encoder n_mel={} dim={} ff={} layers={} heads={} eps={:e} out={} channels={} n_fft={} hop={} rate={} chunk={} window={}",
            h.n_mel, h.dim, h.ff, h.n_layer, h.n_head, h.eps, h.n_out, h.ch, h.n_fft, h.hop, h.rate, h.chunk, h.window
        );
        let _ = writeln!(
            s,
            "  input <= {} samples: {} frames, {} rows ({} per window); conv {:?}, {} features per token",
            self.max_samples,
            self.max_frames,
            self.max_rows,
            self.win_rows,
            self.conv_dims(),
            h.feat()
        );
        let _ = writeln!(s, "  kernels {} {} {} {}", self.matmul_f16, self.matmul_q8, self.quantize, self.dot);
        for w in &self.weights {
            let planes: Vec<String> = w.planes.iter().map(|p| format!("{:?} {}", p.plane, p.bytes)).collect();
            let _ = writeln!(s, "  {}{} {} {:?} {}", w.key, w.layer.map(|l| format!("[{l}]")).unwrap_or_default(), w.ty, w.dims, planes.join(", "));
        }
        s
    }

    /// Bytes of the encoder state struct m_hear (runtime/hear/hear.h) under the C layout
    /// rules: f32 arrays, then the int8 Q8_0 values, then their fp16 scales. The
    /// generated code checks it at compile time.
    pub fn state_bytes(&self) -> u64 {
        let h = &self.hp;
        let [(f1, t1), (f2, t2), (f3, t3)] = self.conv_dims();
        let (ch, d, ff, rows, nc) = (u64::from(h.ch), u64::from(h.dim), u64::from(h.ff), u64::from(self.win_rows), u64::from(self.cores));
        // per core: frame, power spectrum, maximum, im2col rows, attention scores
        let floats = u64::from(h.n_mel) * u64::from(self.max_frames)
            + nc * (u64::from(h.n_fft) + u64::from(h.n_bin()) + 1)
            + u64::from(h.n_mel) * u64::from(h.chunk)
            + (u64::from(f1) * u64::from(t1) + u64::from(f2) * u64::from(t2) + u64::from(f3) * u64::from(t3)) * ch
            + nc * self.col_floats()
            + u64::from(t3) * u64::from(h.feat())
            + 5 * rows * d
            + nc * rows
            + rows * ff;
        let bytes = floats * 4 + rows * ff + rows * ff / 32 * 2;
        bytes.div_ceil(4) * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hp() -> HearHp {
        HearHp { n_mel: 128, dim: 64, ff: 96, n_layer: 2, n_head: 4, eps: 1e-5, n_out: 32, ch: 8, n_fft: 400, hop: 160, rate: 16000, chunk: 100, window: 800 }
    }

    fn tiny() -> HearModel {
        let hp = hp();
        let weights = expected(&hp)
            .into_iter()
            .map(|(k, l, mut dims, ty)| {
                if k == "pos" {
                    dims[1] = 1500;
                }
                Weight { key: k.into(), layer: l, src: format!("{k}{l:?}"), ty, dims }
            })
            .collect();
        HearModel { hp, weights }
    }

    #[test]
    fn token_counts_match_llama_cpp() {
        let h = hp();
        assert_eq!((h.f3(), h.t3(), h.feat()), (16, 13, 128));
        // qwen3a_tokens_for_frames: 13 per whole chunk, then ((t+1)/2+1)/2+1)/2
        assert_eq!(h.rows_for_frames(100), 13);
        assert_eq!(h.rows_for_frames(268), 2 * 13 + 9);
        assert_eq!(h.rows_for_frames(800), 104);
        // the recordings of the parity set: 43008 samples -> 35 rows, 279035 -> 227
        assert_eq!(h.rows_for_samples(43008), 35);
        assert_eq!(h.rows_for_samples(279035), 227);
        assert_eq!(h.rows_for_samples(10), 1);
    }

    #[test]
    fn check_accepts_the_exact_set_only() {
        let m = check(tiny(), 32).unwrap();
        assert_eq!(m.weights.iter().find(|w| w.key == "pos").unwrap().dims, vec![64, 13], "only the rows a chunk uses");
        assert!(check(tiny(), 48).unwrap_err().contains("dim is 48"));
        let mut m = tiny();
        m.weights.pop();
        assert!(check(m, 32).unwrap_err().contains("mm2_b"));
        let mut m = tiny();
        m.weights.iter_mut().find(|w| w.key == "q").unwrap().ty = GgmlType::F16;
        assert!(check(m, 32).unwrap_err().contains("Q8_0 linears are supported"));
        let mut m = tiny();
        m.hp.window = 750;
        assert!(check(m, 32).unwrap_err().contains("whole chunks"));
    }

    #[test]
    fn tables_and_sizes() {
        let v = lower(check(tiny(), 32).unwrap(), Isa::Neon, 16000 * 30, 1).unwrap();
        assert_eq!((v.max_frames, v.max_rows, v.win_rows), (3000, 390, 104));
        assert_eq!((v.matmul_f16, v.matmul_q8), ("k_matmul_f16_neon", "k_matmul_q8_0_auto"));
        assert_eq!((v.hann[0], v.hann[200], v.cos[100], v.sin[100]), (0.0, 1.0, (std::f32::consts::FRAC_PI_2).cos(), 1.0));
        assert_eq!(v.mel_fb.len(), 128 * 201);
        // bin 0 (0 Hz) is the left edge of the first filter; every filter has weight
        assert_eq!(v.mel_fb[0], 0.0);
        assert!((0..128).all(|m| v.mel_fb[m * 201..(m + 1) * 201].iter().any(|&w| w > 0.0)));
        assert_eq!(v.col_floats(), 25 * 9 * 8);
        let q = v.weights.iter().find(|w| w.key == "q").unwrap();
        assert_eq!(q.planes.iter().map(|p| (p.plane, p.bytes)).collect::<Vec<_>>(), vec![(Plane::Q, 64 * 64), (Plane::D, 64 * 2 * 2)]);
        assert!(v.dump().contains("input <= 480000 samples: 3000 frames, 390 rows (104 per window)"));
        assert!(lower(check(tiny(), 32).unwrap(), Isa::Generic, 100, 1).unwrap_err().contains("at least 160"));
    }

    #[test]
    fn per_core_scratch() {
        // each extra core adds a frame, a power spectrum, a maximum, im2col rows and a
        // row of attention scores (m_hear_encode_on)
        let one = lower(check(tiny(), 32).unwrap(), Isa::Neon, 16000 * 30, 1).unwrap();
        let four = lower(check(tiny(), 32).unwrap(), Isa::Neon, 16000 * 30, 4).unwrap();
        assert_eq!(four.state_bytes() - one.state_bytes(), 3 * 4 * (400 + 201 + 1 + 25 * 9 * 8 + 104));
        assert!(lower(check(tiny(), 32).unwrap(), Isa::Neon, 16000, 0).unwrap_err().contains("no cores"));
    }
}
