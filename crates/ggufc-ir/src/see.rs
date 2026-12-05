//! See IR: the vision tower of a vision language model (Qwen3.5 / Qwen3-VL's, GGUF
//! projector type qwen3vl_merger), compiled for one fixed frame size next to its text
//! decoder. RGB8 frame in, image embeddings of the decoder's width out (fed to
//! m_eval_image):
//!
//!   pixels  = x / 127.5 - 1 (rescale 1/255, mean 0.5, std 0.5), cut into patch x patch
//!             patches, merge x merge neighbours contiguous (the processor's order)
//!   x       = W_patch p + b_patch + pos   (the two temporal patch weights folded: a
//!             still frame is the same image twice; pos: the learned grid resized
//!             bilinear, align corners, to the frame's grid)
//!   n_layer times: x += o(attn(rope(q), rope(k), v)) over every patch of the frame,
//!                  q k v from ln1(x); x += W_down gelu_tanh(W_up ln2(x) + b) + b
//!   y       = W_2 gelu_erf(W_1 [post_ln(x) of merge^2 patches] + b_1) + b_2
//!
//! This is the Hugging Face model (Qwen3_5VisionModel); llama.cpp's graph
//! (tools/mtmd/models/qwen3vl.cpp) computes the same with tanh GELU in the merger. The
//! frame size is fixed at convert time, so the folded patch weight, the resized
//! position table and the rotary angles are tables computed here in double and rounded
//! once.

use std::fmt::Write;

use ggufc_gguf::GgmlType;

use crate::detmath;
use crate::kernel::{Isa, Plane, PlaneSlot};
use crate::model::Weight;

#[derive(Debug, Clone, PartialEq)]
pub struct SeeHp {
    /// Width, feed forward width, layers, heads of the transformer.
    pub dim: u32,
    pub ff: u32,
    pub n_layer: u32,
    pub n_head: u32,
    pub eps: f32,
    /// Width of the output embeddings (the text decoder's dim).
    pub n_out: u32,
    pub patch: u32,
    pub merge: u32,
    /// Side of the learned position grid (it holds side^2 rows).
    pub pos_side: u32,
    /// Fixed frame size in pixels.
    pub width: u32,
    pub height: u32,
}

impl SeeHp {
    /// Patches across and down.
    pub fn px(&self) -> u32 {
        self.width / self.patch
    }
    pub fn py(&self) -> u32 {
        self.height / self.patch
    }
    pub fn n_patch(&self) -> u32 {
        self.px() * self.py()
    }
    /// Merged grid (the image tokens): across, down, count.
    pub fn nx(&self) -> u32 {
        self.px() / self.merge
    }
    pub fn ny(&self) -> u32 {
        self.py() / self.merge
    }
    pub fn n_tok(&self) -> u32 {
        self.nx() * self.ny()
    }
    /// Values of one patch: 3 channels x patch x patch.
    pub fn patch_len(&self) -> u32 {
        3 * self.patch * self.patch
    }
    pub fn head_dim(&self) -> u32 {
        self.dim / self.n_head
    }
    /// (row, column) of patch j in the processor's order: merge x merge groups row major
    /// over the merged grid, each group row major.
    pub fn patch_rc(&self, j: u32) -> (u32, u32) {
        let mm = self.merge * self.merge;
        let (t, w) = (j / mm, j % mm);
        let (ty, tx) = (t / self.nx(), t % self.nx());
        (ty * self.merge + w / self.merge, tx * self.merge + w % self.merge)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeeModel {
    pub hp: SeeHp,
    /// Keys: patch_b, post_ln, post_ln_b, mm0, mm0_b, mm2, mm2_b; per layer: ln1, ln1_b,
    /// qkv, qkv_b, o, o_b, ln2, ln2_b, up, up_b, down, down_b.
    pub weights: Vec<Weight>,
    /// The two temporal patch weights, f32 [dim][3][patch][patch] each (as stored).
    pub patch_w: [Vec<f32>; 2],
    /// The learned position grid, f32 [pos_side^2][dim] (as stored).
    pub pos: Vec<f32>,
}

/// Expected (key, layer, dims) of every weight in the GGUF order of dims.
fn expected(hp: &SeeHp) -> Vec<(&'static str, Option<u32>, Vec<u64>)> {
    let (d, ff, no) = (u64::from(hp.dim), u64::from(hp.ff), u64::from(hp.n_out));
    let d4 = d * u64::from(hp.merge * hp.merge);
    let mut v = vec![("patch_b", None, vec![d])];
    for l in 0..hp.n_layer {
        v.extend([
            ("ln1", Some(l), vec![d]),
            ("ln1_b", Some(l), vec![d]),
            ("qkv", Some(l), vec![d, 3 * d]),
            ("qkv_b", Some(l), vec![3 * d]),
            ("o", Some(l), vec![d, d]),
            ("o_b", Some(l), vec![d]),
            ("ln2", Some(l), vec![d]),
            ("ln2_b", Some(l), vec![d]),
            ("up", Some(l), vec![d, ff]),
            ("up_b", Some(l), vec![ff]),
            ("down", Some(l), vec![ff, d]),
            ("down_b", Some(l), vec![d]),
        ]);
    }
    v.extend([
        ("post_ln", None, vec![d]),
        ("post_ln_b", None, vec![d]),
        ("mm0", None, vec![d4, d4]),
        ("mm0_b", None, vec![d4]),
        ("mm2", None, vec![d4, no]),
        ("mm2_b", None, vec![no]),
    ]);
    v
}

/// The linear weights: F32, or all Q8_0 (llama.cpp's convert with --outtype q8_0 keeps
/// every other vision tensor in F32).
pub const LINEARS: [&str; 6] = ["qkv", "o", "up", "down", "mm0", "mm2"];

/// Shape pass: every weight present once, the linears all F32 or all Q8_0 and the rest
/// F32, the tables of the right size, a frame the patch grid divides.
pub fn check(m: SeeModel, lm_dim: u32) -> Result<SeeModel, String> {
    let hp = &m.hp;
    if hp.n_out != lm_dim {
        return Err(format!("vision tower gives embeddings of {}, the text decoder's dim is {lm_dim}", hp.n_out));
    }
    if hp.n_head == 0 || !hp.dim.is_multiple_of(hp.n_head) || !hp.head_dim().is_multiple_of(4) {
        return Err(format!("vision tower: width {} over {} heads is not supported", hp.dim, hp.n_head));
    }
    if hp.patch == 0 || hp.merge == 0 || hp.n_layer == 0 || hp.pos_side < 2 {
        return Err("vision tower: empty dimension".into());
    }
    let cell = hp.patch * hp.merge;
    if hp.width == 0 || hp.height == 0 || !hp.width.is_multiple_of(cell) || !hp.height.is_multiple_of(cell) {
        return Err(format!("frame {}x{} is not a multiple of {cell} (patch {} x merge {}) in both sides", hp.width, hp.height, hp.patch, hp.merge));
    }
    if hp.width > 4096 || hp.height > 4096 {
        return Err(format!("frame {}x{} is larger than 4096 pixels on a side", hp.width, hp.height));
    }
    let exp = expected(hp);
    for w in &m.weights {
        let Some((_, _, dims)) = exp.iter().find(|(k, l, _)| *k == w.key && *l == w.layer) else {
            return Err(format!("vision tower: unexpected weight {} (layer {:?})", w.key, w.layer));
        };
        if &w.dims != dims {
            return Err(format!("vision tower: tensor '{}' is {:?}, expected {:?}", w.src, w.dims, dims));
        }
        let linear = LINEARS.contains(&w.key.as_str());
        if !(w.ty == GgmlType::F32 || linear && w.ty == GgmlType::Q8_0) {
            return Err(format!("vision tower: tensor '{}' is {}, only F32 (and Q8_0 linears) are supported", w.src, w.ty));
        }
    }
    let lin: Vec<GgmlType> = m.weights.iter().filter(|w| LINEARS.contains(&w.key.as_str())).map(|w| w.ty).collect();
    if lin.iter().any(|t| *t != lin[0]) {
        return Err("vision tower: the linear weights mix F32 and Q8_0".into());
    }
    if lin[0] == GgmlType::Q8_0 && [hp.dim, hp.ff, hp.dim * hp.merge * hp.merge].iter().any(|n| !n.is_multiple_of(32)) {
        return Err("vision tower: Q8_0 linears need widths that are multiples of 32".into());
    }
    for (k, l, _) in &exp {
        if m.weights.iter().filter(|w| w.key == *k && w.layer == *l).count() != 1 {
            return Err(format!("vision tower: weight {k} (layer {l:?}) missing or repeated"));
        }
    }
    let pw = (hp.dim * hp.patch_len()) as usize;
    if m.patch_w.iter().any(|p| p.len() != pw) {
        return Err(format!("vision tower: patch weights must have {pw} values"));
    }
    if m.pos.len() != (hp.pos_side * hp.pos_side * hp.dim) as usize {
        return Err(format!("vision tower: position grid must be {0} x {0} x {1}", hp.pos_side, hp.dim));
    }
    Ok(m)
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeeWeight {
    pub key: String,
    pub layer: Option<u32>,
    pub src: String,
    pub ty: GgmlType,
    pub dims: Vec<u64>,
    /// F32: one F plane; Q8_0: Q and D planes.
    pub planes: Vec<PlaneSlot>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeeIr {
    pub hp: SeeHp,
    pub weights: Vec<SeeWeight>,
    /// Kernels: f32 matmul, f32 dot, Q8_0 matmul and activation quantizer.
    pub matmul: &'static str,
    pub dot: &'static str,
    pub matmul_q8: &'static str,
    pub quantize: &'static str,
    /// Attention kernel (the backbone's: one query against every patch, all heads).
    pub attn: &'static str,
    /// The linears are Q8_0 (their inputs are quantized to Q8_0, as ggml does).
    pub q8: bool,
    /// Cores that run the encoder (each has its own attention score row).
    pub cores: u32,
    /// Folded patch weight [dim][patch_len], position rows in patch order
    /// [n_patch][dim], rotary cos and sin [n_patch][head_dim / 2].
    pub patch_w: Vec<f32>,
    pub pos: Vec<f32>,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    /// Byte offsets of the four tables in weights.bin; set by `plan_weights`.
    pub table_offsets: Option<[u64; 4]>,
}

/// Bilinear resize with align corners of the side x side grid to rows x cols, read at
/// (r, c): the four neighbours and their weights in double (Hugging Face's
/// get_vision_interpolation_indices_and_weights).
fn bilinear(side: u32, n: u32, i: u32) -> (u32, u32, f64) {
    let s = if n > 1 { f64::from(i) * f64::from(side - 1) / f64::from(n - 1) } else { 0.0 };
    let lo = (s.floor() as u32).min(side - 1);
    let hi = (lo + 1).min(side - 1);
    (lo, hi, s - f64::from(lo))
}

/// Lowering: kernels, planes and the tables of the fixed frame size.
pub fn lower(m: SeeModel, isa: Isa, cores: u32) -> Result<SeeIr, String> {
    let hp = m.hp;
    if cores == 0 {
        return Err("vision tower: no cores".into());
    }
    let (matmul, dot, matmul_q8, quantize) = match isa {
        Isa::Generic => ("k_matmul_f32_generic", "k_dot_f32_generic", "k_matmul_q8_0_generic", "k_quantize_q8_0_generic"),
        Isa::Neon => ("k_matmul_f32_neon", "k_dot_f32_neon", "k_matmul_q8_0_auto", "k_quantize_q8_0_neon"),
    };
    let q8 = m.weights.iter().any(|w| w.ty == GgmlType::Q8_0);
    let attn = match isa {
        Isa::Neon if hp.head_dim() == 64 => "k_attn64_neon",
        Isa::Neon => "k_attn_neon",
        Isa::Generic => "k_attn_generic",
    };
    let weights = m
        .weights
        .into_iter()
        .map(|w| {
            let n: u64 = w.dims.iter().product();
            let slot = |plane, bytes| PlaneSlot { plane, bytes, offset: None };
            let planes = match w.ty {
                GgmlType::Q8_0 => vec![slot(Plane::Q, n), slot(Plane::D, n / 32 * 2)],
                _ => vec![slot(Plane::F, n * 4)],
            };
            SeeWeight { key: w.key, layer: w.layer, src: w.src, ty: w.ty, dims: w.dims, planes }
        })
        .collect();
    let patch_w: Vec<f32> = m.patch_w[0].iter().zip(&m.patch_w[1]).map(|(a, b)| (f64::from(*a) + f64::from(*b)) as f32).collect();
    let (d, side) = (hp.dim as usize, hp.pos_side);
    let mut pos = Vec::with_capacity(hp.n_patch() as usize * d);
    let half = hp.head_dim() / 2;
    let quarter = half / 2;
    let (mut cos, mut sin) = (vec![], vec![]);
    for j in 0..hp.n_patch() {
        let (r, c) = hp.patch_rc(j);
        let (r0, r1, fr) = bilinear(side, hp.py(), r);
        let (c0, c1, fc) = bilinear(side, hp.px(), c);
        let at = |y: u32, x: u32, e: usize| f64::from(m.pos[(y * side + x) as usize * d + e]);
        for e in 0..d {
            let v = at(r0, c0, e) * (1.0 - fr) * (1.0 - fc) + at(r0, c1, e) * (1.0 - fr) * fc + at(r1, c0, e) * fr * (1.0 - fc) + at(r1, c1, e) * fr * fc;
            pos.push(v as f32);
        }
        // rotary angles: the first quarter of the pairs from the row, the next from the
        // column, frequencies 10000^(-2i / half)
        for i in 0..half {
            let (p, k) = if i < quarter { (r, i) } else { (c, i - quarter) };
            let inv = detmath::exp64(-detmath::ln64(10000.0) * f64::from(2 * k) / f64::from(half));
            let (s, co) = detmath::sin_cos64(f64::from(p) * inv);
            cos.push(co as f32);
            sin.push(s as f32);
        }
    }
    Ok(SeeIr { hp, weights, matmul, dot, matmul_q8, quantize, attn, q8, cores, patch_w, pos, cos, sin, table_offsets: None })
}

impl SeeIr {
    /// Bytes of the encoder state struct m_see (runtime/see/see.h) under the C layout
    /// rules: f32 arrays, then (Q8_0 linears) the int8 activations and their fp16
    /// scales, sized for the widest input (S_NP rows of S_FF; the merger's S_NT rows of
    /// S_D4 are no more). The generated code checks it at compile time.
    pub fn state_bytes(&self) -> u64 {
        let h = &self.hp;
        let (np, d, ff, pl) = (u64::from(h.n_patch()), u64::from(h.dim), u64::from(h.ff), u64::from(h.patch_len()));
        let mm = u64::from(h.merge * h.merge);
        let wide = np * ff.max(d);
        let floats = np * pl + np * d * 2 + np * 3 * d + np * u64::from(self.cores) + np * ff + u64::from(h.n_tok()) * d * mm + u64::from(h.n_tok()) * u64::from(h.n_out);
        floats * 4 + if self.q8 { wide + wide / 32 * 2 } else { 0 }
    }

    /// Q8_0 activation buffer width: the widest linear input.
    pub fn q8_wide(&self) -> u64 {
        u64::from(self.hp.n_patch()) * u64::from(self.hp.ff.max(self.hp.dim))
    }

    pub fn dump(&self) -> String {
        let h = &self.hp;
        let mut s = String::new();
        let _ = writeln!(
            s,
            "vision tower dim={} ff={} layers={} heads={} eps={:e} out={} patch={} merge={} pos_grid={}x{}",
            h.dim, h.ff, h.n_layer, h.n_head, h.eps, h.n_out, h.patch, h.merge, h.pos_side, h.pos_side
        );
        let _ = writeln!(s, "  frame {}x{}: {}x{} patches, {}x{} = {} image tokens", h.width, h.height, h.px(), h.py(), h.nx(), h.ny(), h.n_tok());
        if self.q8 {
            let _ = writeln!(s, "  kernels {} {} {} {} {}, {} cores", self.matmul, self.dot, self.attn, self.matmul_q8, self.quantize, self.cores);
        } else {
            let _ = writeln!(s, "  kernels {} {} {}, {} cores", self.matmul, self.dot, self.attn, self.cores);
        }
        for w in &self.weights {
            let planes: Vec<String> = w.planes.iter().map(|p| format!("{:?} {}", p.plane, p.bytes)).collect();
            let _ = writeln!(s, "  {}{} {} {:?} {}", w.key, w.layer.map(|l| format!("[{l}]")).unwrap_or_default(), w.ty, w.dims, planes.join(", "));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hp() -> SeeHp {
        SeeHp { dim: 32, ff: 64, n_layer: 2, n_head: 4, eps: 1e-6, n_out: 48, patch: 4, merge: 2, pos_side: 3, width: 16, height: 8 }
    }

    fn tiny() -> SeeModel {
        let hp = hp();
        let weights = expected(&hp).into_iter().map(|(k, l, dims)| Weight { key: k.into(), layer: l, src: format!("{k}{l:?}"), ty: GgmlType::F32, dims }).collect();
        let pw = (hp.dim * hp.patch_len()) as usize;
        let pos = (0..9 * hp.dim).map(|i| (i / hp.dim) as f32).collect(); // row value = grid index
        SeeModel { hp, weights, patch_w: [vec![0.25; pw], vec![0.5; pw]], pos }
    }

    #[test]
    fn patch_order_groups_merged_neighbours() {
        let h = hp(); // 4 x 2 patches, merged grid 2 x 1
        assert_eq!((h.px(), h.py(), h.nx(), h.ny(), h.n_tok()), (4, 2, 2, 1, 2));
        let rc: Vec<(u32, u32)> = (0..8).map(|j| h.patch_rc(j)).collect();
        assert_eq!(rc, vec![(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]);
    }

    #[test]
    fn check_accepts_the_exact_set_only() {
        assert!(check(tiny(), 48).is_ok());
        assert!(check(tiny(), 64).unwrap_err().contains("dim is 64"));
        let mut m = tiny();
        m.hp.width = 12;
        assert!(check(m, 48).unwrap_err().contains("multiple of 8"));
        let mut m = tiny();
        m.weights.iter_mut().find(|w| w.key == "up").unwrap().ty = GgmlType::Q8_0;
        assert!(check(m, 48).unwrap_err().contains("mix F32 and Q8_0"));
        let mut m = tiny();
        m.weights.iter_mut().find(|w| w.key == "ln1").unwrap().ty = GgmlType::Q8_0;
        assert!(check(m, 48).unwrap_err().contains("only F32"));
        let mut m = tiny();
        for w in m.weights.iter_mut().filter(|w| LINEARS.contains(&w.key.as_str())) {
            w.ty = GgmlType::Q8_0;
        }
        let v = lower(check(m, 48).unwrap(), Isa::Neon, 2).unwrap();
        let up = v.weights.iter().find(|w| w.key == "up").unwrap();
        assert_eq!(up.planes.iter().map(|p| (p.plane, p.bytes)).collect::<Vec<_>>(), vec![(Plane::Q, 32 * 64), (Plane::D, 32 * 64 / 32 * 2)]);
        let f32_bytes = (8 * 48 + 8 * 32 * 2 + 8 * 96 + 8 * 2 + 8 * 64 + 2 * 32 * 4 + 2 * 48) * 4;
        assert_eq!(v.state_bytes(), f32_bytes + 8 * 64 + 8 * 64 / 32 * 2);
        let mut m = tiny();
        m.weights.pop();
        assert!(check(m, 48).unwrap_err().contains("mm2_b"));
    }

    #[test]
    fn tables_fold_resize_and_rotate() {
        let v = lower(check(tiny(), 48).unwrap(), Isa::Generic, 1).unwrap();
        assert!(v.patch_w.iter().all(|&x| x == 0.75));
        // patch (0, 0) is grid (0, 0) = row 0; patch (1, 3) (j = 7) is grid (2, 2) = row 8
        assert_eq!(v.pos[0], 0.0);
        assert_eq!(v.pos[7 * 32], 8.0);
        // patch (0, 1) (j = 1): column 1 of 4 -> grid column 2/3 between rows 0 and 1
        assert!((v.pos[32] - 2.0 / 3.0).abs() < 1e-7);
        // rotary: head_dim 8 -> 4 angles; patch (1, 3): rows give 1 * inv, columns 3 * inv
        let a = &v.cos[7 * 4..8 * 4];
        assert_eq!(a[0], 1.0f64.cos() as f32);
        assert_eq!(a[2], 3.0f64.cos() as f32);
        assert!((a[1] - (0.01f64).cos() as f32).abs() < 1e-7, "10000^(-2/4) = 0.01");
        assert_eq!(v.state_bytes(), (8 * 48 + 8 * 32 * 2 + 8 * 96 + 8 + 8 * 64 + 2 * 32 * 4 + 2 * 48) * 4);
        assert!(v.dump().contains("frame 16x8: 4x2 patches, 2x1 = 2 image tokens"));
    }
}
