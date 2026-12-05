//! Decide IR: the decision heads of a Vision-Jev model (heads GGUF, arch vjev_heads,
//! written by tools/vjev_heads.py), compiled next to its backbone and vision tower.
//! So far the noul head only:
//!
//!   p = sigmoid(logit / T),  logit = W_2 gelu_erf(W_1 layernorm(q) + b_1) + b_2
//!
//! with q the final normalized hidden state of the last prompt token (m_hidden) and T
//! the calibration temperature. The prompt (Vision-Jev's: system turn, image, the
//! question text, assistant header with an empty think block) is built at run time by
//! runtime/decide/decide.c.

use std::fmt::Write;

use crate::kernel::{Plane, PlaneSlot};
use crate::model::Weight;

#[derive(Debug, Clone, PartialEq)]
pub struct DecideModel {
    /// Input width (the backbone's dim) and hidden width of the noul head.
    pub dim: u32,
    pub width: u32,
    pub eps: f32,
    pub temperature: f64,
    pub system_prompt: String,
    /// Keys: ln, ln_b, fc1, fc1_b, fc2, fc2_b (all F32).
    pub weights: Vec<Weight>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecideWeight {
    pub key: String,
    pub src: String,
    pub dims: Vec<u64>,
    pub plane: PlaneSlot,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecideIr {
    pub dim: u32,
    pub width: u32,
    pub eps: f32,
    pub temperature: f64,
    pub system_prompt: String,
    pub weights: Vec<DecideWeight>,
    /// Bytes of the question text buffer (state + question + Vision-Jev's fixed parts).
    pub text_max: u32,
}

/// Longest rendered question text the runtime accepts, in bytes.
pub const TEXT_MAX: u32 = 4096;

fn expected(dim: u32, width: u32) -> [(&'static str, Vec<u64>); 6] {
    let (d, w) = (u64::from(dim), u64::from(width));
    [("ln", vec![d]), ("ln_b", vec![d]), ("fc1", vec![d, w]), ("fc1_b", vec![w]), ("fc2", vec![w, 1]), ("fc2_b", vec![1])]
}

/// Shape pass and lowering: the exact tensor set, F32, a positive finite temperature,
/// a system prompt without NUL, the backbone's width.
pub fn lower(m: DecideModel, lm_dim: u32) -> Result<DecideIr, String> {
    if m.dim != lm_dim {
        return Err(format!("decision heads read a hidden state of {}, the backbone's dim is {lm_dim}", m.dim));
    }
    if m.width == 0 || !(m.temperature.is_finite() && m.temperature > 0.0) || !(m.eps.is_finite() && m.eps > 0.0) {
        return Err(format!("decision heads: width {}, temperature {} or epsilon {} not supported", m.width, m.temperature, m.eps));
    }
    if m.system_prompt.contains('\0') || m.system_prompt.len() as u32 >= TEXT_MAX {
        return Err("decision heads: system prompt with a NUL byte or too long".into());
    }
    let exp = expected(m.dim, m.width);
    for w in &m.weights {
        let Some((_, dims)) = exp.iter().find(|(k, _)| *k == w.key) else {
            return Err(format!("decision heads: unexpected weight {}", w.key));
        };
        if &w.dims != dims || w.ty != ggufc_gguf::GgmlType::F32 || w.layer.is_some() {
            return Err(format!("decision heads: tensor '{}' is {} {:?}, expected F32 {dims:?}", w.src, w.ty, w.dims));
        }
    }
    for (k, _) in &exp {
        if m.weights.iter().filter(|w| w.key == *k).count() != 1 {
            return Err(format!("decision heads: weight {k} missing or repeated"));
        }
    }
    let weights = m
        .weights
        .into_iter()
        .map(|w| {
            let n: u64 = w.dims.iter().product();
            DecideWeight { key: w.key, src: w.src, dims: w.dims, plane: PlaneSlot { plane: Plane::F, bytes: n * 4, offset: None } }
        })
        .collect();
    Ok(DecideIr { dim: m.dim, width: m.width, eps: m.eps, temperature: m.temperature, system_prompt: m.system_prompt, weights, text_max: TEXT_MAX })
}

impl DecideIr {
    pub fn dump(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "decision heads: noul dim={} width={} eps={:e} temperature={:?}", self.dim, self.width, self.eps, self.temperature);
        let _ = writeln!(s, "  system prompt {:?}", self.system_prompt);
        for w in &self.weights {
            let _ = writeln!(s, "  {} F32 {:?} {}", w.key, w.dims, w.plane.bytes);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ggufc_gguf::GgmlType;

    fn tiny() -> DecideModel {
        let weights = expected(16, 8)
            .into_iter()
            .map(|(k, dims)| Weight { key: k.into(), layer: None, src: k.into(), ty: GgmlType::F32, dims })
            .collect();
        DecideModel { dim: 16, width: 8, eps: 1e-5, temperature: 1.1, system_prompt: "You decide.".into(), weights }
    }

    #[test]
    fn lower_accepts_the_exact_noul_head_only() {
        let d = lower(tiny(), 16).unwrap();
        assert_eq!(d.weights.iter().map(|w| w.plane.bytes).sum::<u64>(), (16 + 16 + 16 * 8 + 8 + 8 + 1) * 4);
        assert!(d.dump().contains("temperature=1.1"));
        assert!(lower(tiny(), 32).unwrap_err().contains("dim is 32"));
        let mut m = tiny();
        m.temperature = 0.0;
        assert!(lower(m, 16).is_err());
        let mut m = tiny();
        m.weights[2].ty = GgmlType::Q8_0;
        assert!(lower(m, 16).unwrap_err().contains("fc1"));
        let mut m = tiny();
        m.weights.pop();
        assert!(lower(m, 16).unwrap_err().contains("fc2_b"));
    }
}
