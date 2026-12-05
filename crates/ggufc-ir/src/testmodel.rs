//! A tiny llama style model for unit tests (2 layers, dim 64, GQA 4/2, vocab 100).

use ggufc_gguf::GgmlType;

use crate::model::{HParams, Model, Op, RopeKind, Value, ValueId, WRef, Weight};

pub fn tiny(tied: bool) -> Model {
    let hp = HParams {
        arch: "llama".into(),
        n_layer: 2,
        dim: 64,
        ff: 96,
        n_head: 4,
        n_kv_head: 2,
        head_dim: 16,
        vocab: 100,
        rope_dim: 16,
        rope_base: 10000.0,
        rope_kind: RopeKind::Norm,
        rope_freqs: None,
        ssm: None,
        mrope: None,
        norm_eps: 1e-5,
        train_ctx: 64,
        ctx: 32,
    };
    let mut weights = vec![
        Weight { key: "token_embd".into(), layer: None, src: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![64, 100] },
        Weight { key: "output_norm".into(), layer: None, src: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![64] },
        Weight {
            key: "output".into(),
            layer: None,
            src: if tied { "token_embd.weight".into() } else { "output.weight".into() },
            ty: GgmlType::F32,
            dims: vec![64, 100],
        },
    ];
    for l in 0..2 {
        for (key, dims) in [
            ("attn_norm", vec![64]),
            ("attn_q", vec![64, 64]),
            ("attn_k", vec![64, 32]),
            ("attn_v", vec![64, 32]),
            ("attn_output", vec![64, 64]),
            ("ffn_norm", vec![64]),
            ("ffn_gate", vec![64, 96]),
            ("ffn_up", vec![64, 96]),
            ("ffn_down", vec![96, 64]),
        ] {
            weights.push(Weight { key: key.into(), layer: Some(l), src: format!("blk.{l}.{key}.weight"), ty: GgmlType::F32, dims });
        }
    }
    let names = ["x", "attn_in", "q", "k", "v", "attn_out", "attn_proj", "ffn_in", "gate", "up", "ffn_out", "head_in", "logits"];
    let values = names.iter().map(|n| Value { name: (*n).into(), width: 0 }).collect();
    let id = |n: &str| ValueId(names.iter().position(|x| *x == n).unwrap() as u32);
    let g = |k: &str| WRef::Global(k.into());
    let l = |k: &str| WRef::Layer(k.into());
    Model {
        hp,
        weights,
        values,
        residual: id("x"),
        prologue: vec![Op::Embed { out: id("x"), table: g("token_embd") }],
        layer: vec![
            Op::RmsNorm { out: id("attn_in"), x: id("x"), w: l("attn_norm") },
            Op::Linear { out: id("q"), x: id("attn_in"), w: l("attn_q"), bias: None },
            Op::Linear { out: id("k"), x: id("attn_in"), w: l("attn_k"), bias: None },
            Op::Linear { out: id("v"), x: id("attn_in"), w: l("attn_v"), bias: None },
            Op::Rope { x: id("q"), heads: 4 },
            Op::Rope { x: id("k"), heads: 2 },
            Op::KvStore { k: id("k"), v: id("v") },
            Op::Attention { out: id("attn_out"), q: id("q") },
            Op::Linear { out: id("attn_proj"), x: id("attn_out"), w: l("attn_output"), bias: None },
            Op::Add { acc: id("x"), x: id("attn_proj") },
            Op::RmsNorm { out: id("ffn_in"), x: id("x"), w: l("ffn_norm") },
            Op::Linear { out: id("gate"), x: id("ffn_in"), w: l("ffn_gate"), bias: None },
            Op::Linear { out: id("up"), x: id("ffn_in"), w: l("ffn_up"), bias: None },
            Op::SwiGlu { gate: id("gate"), up: id("up") },
            Op::Linear { out: id("ffn_out"), x: id("gate"), w: l("ffn_down"), bias: None },
            Op::Add { acc: id("x"), x: id("ffn_out") },
        ],
        head: vec![
            Op::RmsNorm { out: id("head_in"), x: id("x"), w: g("output_norm") },
            Op::Linear { out: id("logits"), x: id("head_in"), w: g("output"), bias: None },
        ],
        logits: id("logits"),
        consts: None,
        kv: None,
    }
}
