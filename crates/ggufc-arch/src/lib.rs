//! Architecture templates: GGUF metadata and tensor names to Model IR.
//!
//! One template, `llama_decoder`, covers `llama` (SmolLM2, Llama), `qwen2`
//! (Qwen2.5: biases on q, k, v and NEOX RoPE) and `qwen3` (NEOX RoPE, no biases, an
//! RMS norm on each head of q and k before RoPE). Llama 3's `rope_freqs.weight` divides
//! the RoPE angle of each pair. The template declares the exact tensor
//! set it expects; a missing or extra tensor is an error.

use ggufc_gguf::{GgmlType, Gguf};
use ggufc_ir::{HParams, Model, Op, RopeKind, Value, ValueId, WRef, Weight};

pub const ARCHS: [&str; 5] = ["llama", "qwen2", "qwen3", "qwen3vl", "qwen35"];

struct Arch {
    rope: RopeKind,
    qkv_bias: bool,
    qk_norm: bool,
}

fn arch_info(name: &str) -> Result<Arch, String> {
    match name {
        "llama" => Ok(Arch { rope: RopeKind::Norm, qkv_bias: false, qk_norm: false }),
        "qwen2" => Ok(Arch { rope: RopeKind::Neox, qkv_bias: true, qk_norm: false }),
        // qwen3vl: the qwen3 decoder with interleaved M-RoPE; for text and audio tokens every
        // section gets the same position, which is NEOX RoPE (checked in `build`)
        "qwen3" | "qwen3vl" => Ok(Arch { rope: RopeKind::Neox, qkv_bias: false, qk_norm: true }),
        "qwen35" => Ok(Arch { rope: RopeKind::Neox, qkv_bias: false, qk_norm: true }),
        other => Err(format!("unsupported architecture '{other}' (supported: {})", ARCHS.join(", "))),
    }
}

const PER_LAYER: [&str; 9] = ["attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"];
const BIASES: [&str; 3] = ["attn_q", "attn_k", "attn_v"];

/// Reads hyperparameters and tensors and builds the Model IR for context `ctx`.
pub fn build(g: &Gguf, ctx: u32) -> Result<Model, String> {
    let name = g.architecture().map_err(|e| e.to_string())?.to_owned();
    let arch = arch_info(&name)?;
    if name == "qwen35" {
        return build_qwen35(g, ctx);
    }
    let key = |k: &str| format!("{name}.{k}");
    let u = |k: &str| g.get_u32(&key(k)).map_err(|e| e.to_string());
    let opt_u = |k: &str| -> Result<Option<u32>, String> { if g.get(&key(k)).is_some() { u(k).map(Some) } else { Ok(None) } };
    let f = |k: &str| g.get_f32(&key(k)).map_err(|e| e.to_string());

    let n_layer = u("block_count")?;
    let dim = u("embedding_length")?;
    let n_head = u("attention.head_count")?;
    if n_head == 0 || dim % n_head != 0 {
        return Err(format!("embedding_length {dim} is not a multiple of head_count {n_head}"));
    }
    // llama.cpp defaults: key_length = embedding_length / head_count, rope dims = key_length
    let head_dim = opt_u("attention.key_length")?.unwrap_or(dim / n_head);
    if let Some(vl) = opt_u("attention.value_length")?
        && vl != head_dim
    {
        return Err(format!("value_length {vl} != key_length {head_dim} is not supported"));
    }
    let tok_embd = g.tensor_info("token_embd.weight").ok_or("tensor 'token_embd.weight' is missing")?;
    let vocab = match opt_u("vocab_size")? {
        Some(v) => v,
        None => *tok_embd.dims.get(1).ok_or("token_embd.weight is not 2D")? as u32,
    };
    if let Some(&rows) = tok_embd.dims.get(1)
        && rows as u32 != vocab
    {
        return Err(format!("vocab_size {vocab} but token_embd.weight has {rows} rows"));
    }
    if name == "qwen3vl" {
        let deep = opt_u("n_deepstack_layers")?.unwrap_or(0);
        if deep != 0 {
            return Err(format!("qwen3vl with {deep} deepstack layers (a vision model) is not supported"));
        }
        let secs: Vec<u64> = g
            .get(&key("rope.dimension_sections"))
            .and_then(|v| v.as_array())
            .ok_or("qwen3vl.rope.dimension_sections is missing")?
            .iter()
            .map(|v| v.as_u64().ok_or("qwen3vl.rope.dimension_sections is not integers"))
            .collect::<Result<_, _>>()?;
        if secs.iter().sum::<u64>() != u64::from(head_dim / 2) {
            return Err(format!("qwen3vl M-RoPE sections {secs:?} do not cover head_dim/2 = {}", head_dim / 2));
        }
    }
    if g.get(&key("rope.scaling.type")).is_some_and(|v| v.as_str() != Some("none")) {
        return Err("RoPE scaling is not supported".into());
    }
    let hp = HParams {
        arch: name.clone(),
        n_layer,
        dim,
        ff: u("feed_forward_length")?,
        n_head,
        n_kv_head: opt_u("attention.head_count_kv")?.unwrap_or(n_head),
        head_dim,
        vocab,
        rope_dim: opt_u("rope.dimension_count")?.unwrap_or(head_dim),
        rope_base: if g.get(&key("rope.freq_base")).is_some() { f("rope.freq_base")? } else { 10000.0 },
        rope_kind: arch.rope,
        rope_freqs: match g.tensor_info("rope_freqs.weight") {
            None => None,
            Some(_) => {
                let t = g.tensor("rope_freqs.weight").map_err(|e| e.to_string())?;
                if t.info.dims.len() != 1 {
                    return Err(format!("rope_freqs.weight must be 1D, is {:?}", t.info.dims));
                }
                let v: Vec<f32> = t.f32_values().map_err(|e| e.to_string())?.collect();
                if v.iter().any(|x| !x.is_finite() || *x <= 0.0) {
                    return Err("rope_freqs.weight has a value that is not finite and positive".into());
                }
                Some(v)
            }
        },
        norm_eps: f("attention.layer_norm_rms_epsilon")?,
        train_ctx: u("context_length")?,
        ctx,
        ssm: None,
        mrope: None,
    };

    // exact tensor set
    let tied = g.tensor_info("output.weight").is_none();
    let mut expected: Vec<(String, Option<u32>, String)> = vec![
        ("token_embd".into(), None, "token_embd.weight".into()),
        ("output_norm".into(), None, "output_norm.weight".into()),
        ("output".into(), None, if tied { "token_embd.weight".into() } else { "output.weight".into() }),
    ];
    for l in 0..n_layer {
        for k in PER_LAYER {
            expected.push((k.into(), Some(l), format!("blk.{l}.{k}.weight")));
        }
        if arch.qkv_bias {
            for k in BIASES {
                expected.push((format!("{k}_bias"), Some(l), format!("blk.{l}.{k}.bias")));
            }
        }
        if arch.qk_norm {
            for k in ["attn_q_norm", "attn_k_norm"] {
                expected.push((k.into(), Some(l), format!("blk.{l}.{k}.weight")));
            }
        }
    }
    let mut missing = vec![];
    let mut weights = vec![];
    for (k, layer, src) in &expected {
        match g.tensor_info(src) {
            None => missing.push(src.clone()),
            Some(t) => {
                if !t.ty.supported() {
                    return Err(format!("tensor '{src}' has type {}, not supported (supported: F32, F16, Q8_0, Q4_0, Q5_0, Q4_K, Q5_K, Q6_K)", t.ty));
                }
                weights.push(Weight { key: k.clone(), layer: *layer, src: src.clone(), ty: t.ty, dims: t.dims.clone() });
            }
        }
    }
    // rope_freqs.weight (Llama 3) is read into the hyperparameters, not used as a weight
    let extra: Vec<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).filter(|n| *n != "rope_freqs.weight" && !expected.iter().any(|e| e.2 == *n)).collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(format!(
            "tensor set does not match the {name} template: missing {:?}, unexpected {:?}",
            &missing[..missing.len().min(5)],
            &extra[..extra.len().min(5)]
        ));
    }
    for w in &weights {
        if (w.key.ends_with("norm") || w.key.ends_with("_bias")) && w.ty != GgmlType::F32 {
            return Err(format!("tensor '{}' must be F32, is {}", w.src, w.ty));
        }
    }

    let names = ["x", "attn_in", "q", "k", "v", "attn_out", "attn_proj", "ffn_in", "gate", "up", "ffn_out", "head_in", "logits"];
    let values = names.iter().map(|n| Value { name: (*n).into(), width: 0 }).collect();
    let id = |n: &str| ValueId(names.iter().position(|x| *x == n).expect("value name") as u32);
    let gl = |k: &str| WRef::Global(k.into());
    let ly = |k: &str| WRef::Layer(k.into());
    let bias = |k: &str| arch.qkv_bias.then(|| ly(&format!("{k}_bias")));
    let n_kv_head = opt_u("attention.head_count_kv")?.unwrap_or(n_head);
    let mut layer = vec![
        Op::RmsNorm { out: id("attn_in"), x: id("x"), w: ly("attn_norm") },
        Op::Linear { out: id("q"), x: id("attn_in"), w: ly("attn_q"), bias: bias("attn_q") },
        Op::Linear { out: id("k"), x: id("attn_in"), w: ly("attn_k"), bias: bias("attn_k") },
        Op::Linear { out: id("v"), x: id("attn_in"), w: ly("attn_v"), bias: bias("attn_v") },
    ];
    if arch.qk_norm {
        layer.push(Op::HeadNorm { x: id("q"), heads: n_head, w: ly("attn_q_norm") });
        layer.push(Op::HeadNorm { x: id("k"), heads: n_kv_head, w: ly("attn_k_norm") });
    }
    layer.extend([
        Op::Rope { x: id("q"), heads: n_head },
        Op::Rope { x: id("k"), heads: n_kv_head },
        Op::KvStore { k: id("k"), v: id("v") },
        Op::Attention { out: id("attn_out"), q: id("q") },
        Op::Linear { out: id("attn_proj"), x: id("attn_out"), w: ly("attn_output"), bias: None },
        Op::Add { acc: id("x"), x: id("attn_proj") },
        Op::RmsNorm { out: id("ffn_in"), x: id("x"), w: ly("ffn_norm") },
        Op::Linear { out: id("gate"), x: id("ffn_in"), w: ly("ffn_gate"), bias: None },
        Op::Linear { out: id("up"), x: id("ffn_in"), w: ly("ffn_up"), bias: None },
        Op::SwiGlu { gate: id("gate"), up: id("up") },
        Op::Linear { out: id("ffn_out"), x: id("gate"), w: ly("ffn_down"), bias: None },
        Op::Add { acc: id("x"), x: id("ffn_out") },
    ]);
    Ok(Model {
        hp,
        weights,
        values,
        residual: id("x"),
        prologue: vec![Op::Embed { out: id("x"), table: gl("token_embd") }],
        layer,
        head: vec![
            Op::RmsNorm { out: id("head_in"), x: id("x"), w: gl("output_norm") },
            Op::Linear { out: id("logits"), x: id("head_in"), w: gl("output"), bias: None },
        ],
        logits: id("logits"),
        consts: None,
        kv: None,
    })
}

fn check_type(src: &str, ty: GgmlType) -> Result<(), String> {
    if !ty.supported() {
        return Err(format!("tensor '{src}' has type {ty}, not supported (supported: F32, F16, Q8_0, Q4_0, Q5_0, Q4_K, Q5_K, Q6_K)"));
    }
    Ok(())
}

/// Qwen3.5 (`qwen35`): a hybrid decoder. Layers whose bit is set in
/// `attention.recurrent_layers` (3 of every 4) are gated DeltaNet linear attention
/// (fused q/k/v + z projection, causal depthwise conv with SiLU, gated delta rule over a
/// recurrent state, RMS norm gated by SiLU(z), output projection); the others are gated
/// attention (one projection gives each head's query and gate, q/k head norms, partial
/// NEOX RoPE, output * sigmoid(gate)). Both are followed by the post attention norm and
/// a SwiGLU FFN. The `nextn_predict_layers` blocks after the trunk are a multi token
/// prediction draft head that llama.cpp does not run in the main pass: their tensors are
/// ignored. Text positions are equal in every M-RoPE section, which is NEOX RoPE.
fn build_qwen35(g: &Gguf, ctx: u32) -> Result<Model, String> {
    let key = |k: &str| format!("qwen35.{k}");
    let u = |k: &str| g.get_u32(&key(k)).map_err(|e| e.to_string());
    let opt_u = |k: &str| -> Result<Option<u32>, String> { if g.get(&key(k)).is_some() { u(k).map(Some) } else { Ok(None) } };
    let f = |k: &str| g.get_f32(&key(k)).map_err(|e| e.to_string());
    let blocks = u("block_count")?;
    let nextn = opt_u("nextn_predict_layers")?.unwrap_or(0);
    let n_layer = blocks.checked_sub(nextn).filter(|n| *n > 0).ok_or("qwen35: no trunk layers")?;
    if n_layer > 64 {
        return Err(format!("qwen35 with {n_layer} layers is not supported (up to 64)"));
    }
    let dim = u("embedding_length")?;
    let n_head = u("attention.head_count")?;
    let n_kv_head = u("attention.head_count_kv")?;
    let head_dim = u("attention.key_length")?;
    if u("attention.value_length")? != head_dim {
        return Err("qwen35: value_length != key_length is not supported".into());
    }
    let rope_dim = u("rope.dimension_count")?;
    let secs: Vec<u64> = g
        .get(&key("rope.dimension_sections"))
        .and_then(|v| v.as_array())
        .ok_or("qwen35.rope.dimension_sections is missing")?
        .iter()
        .map(|v| v.as_u64().ok_or("qwen35.rope.dimension_sections is not integers"))
        .collect::<Result<_, _>>()?;
    if secs.iter().sum::<u64>() != u64::from(rope_dim / 2) || secs.len() != 4 {
        return Err(format!("qwen35 M-RoPE sections {secs:?} are not 4 sections covering rope_dim/2 = {}", rope_dim / 2));
    }
    let mrope = [secs[0] as u32, secs[1] as u32, secs[2] as u32, secs[3] as u32];
    if g.get(&key("rope.scaling.type")).is_some_and(|v| v.as_str() != Some("none")) {
        return Err("RoPE scaling is not supported".into());
    }
    let recurrent: u64 = match g.get(&key("attention.recurrent_layers")).and_then(|v| v.as_array()) {
        Some(a) => {
            if a.len() < n_layer as usize {
                return Err("qwen35.attention.recurrent_layers is shorter than the trunk".into());
            }
            let mut m = 0u64;
            for (l, v) in a.iter().take(n_layer as usize).enumerate() {
                if v.as_bool().ok_or("qwen35.attention.recurrent_layers is not booleans")? {
                    m |= 1 << l;
                }
            }
            m
        }
        None => {
            let every = opt_u("full_attention_interval")?.unwrap_or(4);
            (0..n_layer).filter(|l| (l + 1) % every != 0).fold(0, |m, l| m | 1 << l)
        }
    };
    let all = (1u64 << n_layer) - 1;
    if recurrent == all || recurrent == 0 {
        return Err("qwen35: expected both DeltaNet and attention layers".into());
    }
    let ssm = ggufc_ir::SsmHp { conv: u("ssm.conv_kernel")?, state: u("ssm.state_size")?, k_heads: u("ssm.group_count")?, v_heads: u("ssm.time_step_rank")?, recurrent };
    if u("ssm.inner_size")? != ssm.inner() {
        return Err(format!("qwen35: ssm.inner_size {} != v heads x state {}", u("ssm.inner_size")?, ssm.inner()));
    }
    let tok_embd = g.tensor_info("token_embd.weight").ok_or("tensor 'token_embd.weight' is missing")?;
    let vocab = *tok_embd.dims.get(1).ok_or("token_embd.weight is not 2D")? as u32;
    let hp = HParams {
        arch: "qwen35".into(),
        n_layer,
        dim,
        ff: u("feed_forward_length")?,
        n_head,
        n_kv_head,
        head_dim,
        vocab,
        rope_dim,
        rope_base: f("rope.freq_base")?,
        rope_kind: RopeKind::Neox,
        rope_freqs: None,
        norm_eps: f("attention.layer_norm_rms_epsilon")?,
        train_ctx: u("context_length")?,
        ctx,
        ssm: Some(ssm),
        mrope: Some(mrope),
    };

    let tied = g.tensor_info("output.weight").is_none();
    let mut expected: Vec<(String, Option<u32>, String)> = vec![
        ("token_embd".into(), None, "token_embd.weight".into()),
        ("output_norm".into(), None, "output_norm.weight".into()),
        ("output".into(), None, if tied { "token_embd.weight".into() } else { "output.weight".into() }),
    ];
    const COMMON: [(&str, &str); 5] = [
        ("attn_norm", "attn_norm.weight"),
        ("post_norm", "post_attention_norm.weight"),
        ("ffn_gate", "ffn_gate.weight"),
        ("ffn_up", "ffn_up.weight"),
        ("ffn_down", "ffn_down.weight"),
    ];
    const DELTA: [(&str, &str); 7] = [
        ("attn_qkv_gate", "attn_qkv_gate.weight"),
        ("ssm_beta_alpha", "ssm_beta_alpha.weight"),
        ("ssm_conv1d", "ssm_conv1d.weight"),
        ("ssm_a", "ssm_a"),
        ("ssm_dt", "ssm_dt.bias"),
        ("ssm_norm", "ssm_norm.weight"),
        ("ssm_out", "ssm_out.weight"),
    ];
    const ATTN: [(&str, &str); 6] = [
        ("attn_q", "attn_q.weight"),
        ("attn_k", "attn_k.weight"),
        ("attn_v", "attn_v.weight"),
        ("attn_q_norm", "attn_q_norm.weight"),
        ("attn_k_norm", "attn_k_norm.weight"),
        ("attn_output", "attn_output.weight"),
    ];
    for l in 0..n_layer {
        let kind: &[(&str, &str)] = if recurrent >> l & 1 == 1 { &DELTA } else { &ATTN };
        for (k, t) in COMMON.iter().chain(kind) {
            expected.push(((*k).into(), Some(l), format!("blk.{l}.{t}")));
        }
    }
    let mut missing = vec![];
    let mut weights = vec![];
    for (k, layer, src) in &expected {
        match g.tensor_info(src) {
            None => missing.push(src.clone()),
            Some(t) => {
                check_type(src, t.ty)?;
                weights.push(Weight { key: k.clone(), layer: *layer, src: src.clone(), ty: t.ty, dims: t.dims.clone() });
            }
        }
    }
    // the multi token prediction blocks (blk.{n_layer}.. blk.{blocks - 1}) are not run
    let mtp = |n: &str| (n_layer..blocks).any(|l| n.starts_with(&format!("blk.{l}.")));
    let extra: Vec<&str> = g.tensors().iter().map(|t| t.name.as_str()).filter(|n| !mtp(n) && !expected.iter().any(|e| e.2 == *n)).collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(format!(
            "tensor set does not match the qwen35 template: missing {:?}, unexpected {:?}",
            &missing[..missing.len().min(5)],
            &extra[..extra.len().min(5)]
        ));
    }
    for w in &weights {
        let small = w.key.ends_with("norm") || matches!(w.key.as_str(), "ssm_a" | "ssm_dt" | "ssm_conv1d");
        if small && w.ty != GgmlType::F32 {
            return Err(format!("tensor '{}' must be F32, is {}", w.src, w.ty));
        }
    }

    let names = [
        "x", "attn_in", "qkvz", "qkv", "z", "ba", "beta", "alpha", "conv", "dn", "qg", "q", "gate", "k", "v", "attn_out", "attn_proj", "ffn_in",
        "ffn_gate", "up", "ffn_out", "head_in", "logits",
    ];
    let values = names.iter().map(|n| Value { name: (*n).into(), width: 0 }).collect();
    let id = |n: &str| ValueId(names.iter().position(|x| *x == n).expect("value name") as u32);
    let gl = |k: &str| WRef::Global(k.into());
    let ly = |k: &str| WRef::Layer(k.into());
    let (ch, inner, vh) = (ssm_ch(&hp), hp.ssm.as_ref().map_or(0, |s| s.inner()), hp.ssm.as_ref().map_or(0, |s| s.v_heads));
    let rec = |op: Op| Op::Guarded { mask: recurrent, op: Box::new(op) };
    let att = |op: Op| Op::Guarded { mask: all & !recurrent, op: Box::new(op) };
    let layer = vec![
        Op::RmsNorm { out: id("attn_in"), x: id("x"), w: ly("attn_norm") },
        rec(Op::Linear { out: id("qkvz"), x: id("attn_in"), w: ly("attn_qkv_gate"), bias: None }),
        rec(Op::Slice { out: id("qkv"), x: id("qkvz"), offset: 0, n: ch }),
        rec(Op::Slice { out: id("z"), x: id("qkvz"), offset: ch, n: inner }),
        rec(Op::Linear { out: id("ba"), x: id("attn_in"), w: ly("ssm_beta_alpha"), bias: None }),
        rec(Op::Slice { out: id("beta"), x: id("ba"), offset: 0, n: vh }),
        rec(Op::Slice { out: id("alpha"), x: id("ba"), offset: vh, n: vh }),
        rec(Op::SsmConv { out: id("conv"), x: id("qkv"), w: ly("ssm_conv1d") }),
        rec(Op::DeltaNet { out: id("dn"), qkv: id("conv"), z: id("z"), beta: id("beta"), alpha: id("alpha"), a: ly("ssm_a"), dt: ly("ssm_dt"), norm: ly("ssm_norm") }),
        rec(Op::Linear { out: id("attn_proj"), x: id("dn"), w: ly("ssm_out"), bias: None }),
        att(Op::Linear { out: id("qg"), x: id("attn_in"), w: ly("attn_q"), bias: None }),
        att(Op::SplitHeads { a: id("q"), b: id("gate"), x: id("qg"), heads: n_head, d: head_dim }),
        att(Op::Linear { out: id("k"), x: id("attn_in"), w: ly("attn_k"), bias: None }),
        att(Op::Linear { out: id("v"), x: id("attn_in"), w: ly("attn_v"), bias: None }),
        att(Op::HeadNorm { x: id("q"), heads: n_head, w: ly("attn_q_norm") }),
        att(Op::HeadNorm { x: id("k"), heads: n_kv_head, w: ly("attn_k_norm") }),
        att(Op::Rope { x: id("q"), heads: n_head }),
        att(Op::Rope { x: id("k"), heads: n_kv_head }),
        att(Op::KvStore { k: id("k"), v: id("v") }),
        att(Op::Attention { out: id("attn_out"), q: id("q") }),
        att(Op::SigmoidMul { x: id("attn_out"), gate: id("gate") }),
        att(Op::Linear { out: id("attn_proj"), x: id("attn_out"), w: ly("attn_output"), bias: None }),
        Op::Add { acc: id("x"), x: id("attn_proj") },
        Op::RmsNorm { out: id("ffn_in"), x: id("x"), w: ly("post_norm") },
        Op::Linear { out: id("ffn_gate"), x: id("ffn_in"), w: ly("ffn_gate"), bias: None },
        Op::Linear { out: id("up"), x: id("ffn_in"), w: ly("ffn_up"), bias: None },
        Op::SwiGlu { gate: id("ffn_gate"), up: id("up") },
        Op::Linear { out: id("ffn_out"), x: id("ffn_gate"), w: ly("ffn_down"), bias: None },
        Op::Add { acc: id("x"), x: id("ffn_out") },
    ];
    Ok(Model {
        hp,
        weights,
        values,
        residual: id("x"),
        prologue: vec![Op::Embed { out: id("x"), table: gl("token_embd") }],
        layer,
        head: vec![
            Op::RmsNorm { out: id("head_in"), x: id("x"), w: gl("output_norm") },
            Op::Linear { out: id("logits"), x: id("head_in"), w: gl("output"), bias: None },
        ],
        logits: id("logits"),
        consts: None,
        kv: None,
    })
}

fn ssm_ch(hp: &HParams) -> u32 {
    hp.ssm.as_ref().map_or(0, ggufc_ir::SsmHp::channels)
}

/// The speech decoder of a TTS model, from its `mmproj` GGUF (llama.cpp's `clip`
/// file with a generation audio part). Only Soprano's Vocos decoder
/// (`clip.gen.audio.projector_type = soprano`) is supported; its n_fft comes from the
/// head, and hop, upscale and sample rate are the SopranoDecoder defaults that
/// llama.cpp also fixes in code (they are not in the GGUF).
pub fn build_voice(g: &Gguf) -> Result<ggufc_ir::voc::VocModel, String> {
    let arch = g.architecture().map_err(|e| e.to_string())?;
    if arch != "clip" {
        return Err(format!("voice decoder: general.architecture is '{arch}', expected 'clip' (an mmproj file)"));
    }
    let pre = "clip.gen.audio.";
    let ty = g.get_str(&format!("{pre}projector_type")).map_err(|e| format!("voice decoder: {e}"))?;
    if ty != "soprano" {
        return Err(format!("voice decoder: projector type '{ty}' is not supported (supported: soprano)"));
    }
    let u = |k: &str| g.get_u32(&format!("{pre}{k}")).map_err(|e| e.to_string());
    let n_block = u("block_count")?;
    let head = g.tensor_info("a.gen.wav.output.weight").ok_or("voice decoder: tensor 'a.gen.wav.output.weight' is missing")?;
    let n_out = *head.dims.get(1).ok_or("voice decoder: output.weight is not 2D")?;
    let dw = g.tensor_info("a.gen.wav.up.blk.0.dwconv.weight").ok_or("voice decoder: tensor 'a.gen.wav.up.blk.0.dwconv.weight' is missing")?;
    let hp = ggufc_ir::voc::VocHp {
        n_in: u("projection_dim")?,
        dim: u("embedding_length")?,
        ff: u("feed_forward_length")?,
        n_block,
        kernel: dw.dims[0] as u32,
        eps: g.get_f32(&format!("{pre}attention.layer_norm_epsilon")).map_err(|e| e.to_string())?,
        n_fft: u32::try_from(n_out.checked_sub(2).ok_or("voice decoder: head too small")?).map_err(|_| "voice decoder: head too large")?,
        hop: 512,
        upscale: 4,
        rate: 32000,
    };
    let mut names: Vec<(&str, Option<u32>, String)> = vec![
        ("input", None, "a.gen.wav.input.weight".into()),
        ("input_b", None, "a.gen.wav.input.bias".into()),
        ("norm", None, "a.gen.wav.norm.weight".into()),
        ("norm_b", None, "a.gen.wav.norm.bias".into()),
        ("out_norm", None, "a.gen.wav.output_norm.weight".into()),
        ("out_norm_b", None, "a.gen.wav.output_norm.bias".into()),
        ("out", None, "a.gen.wav.output.weight".into()),
        ("out_b", None, "a.gen.wav.output.bias".into()),
    ];
    for l in 0..n_block {
        for (k, t) in [
            ("gamma", "gamma"),
            ("dw", "dwconv.weight"),
            ("dw_b", "dwconv.bias"),
            ("bnorm", "norm.weight"),
            ("bnorm_b", "norm.bias"),
            ("pw1", "pw1.weight"),
            ("pw1_b", "pw1.bias"),
            ("pw2", "pw2.weight"),
            ("pw2_b", "pw2.bias"),
        ] {
            names.push((k, Some(l), format!("a.gen.wav.up.blk.{l}.{t}")));
        }
    }
    for t in g.tensors() {
        if !names.iter().any(|(_, _, n)| *n == t.name) {
            return Err(format!("voice decoder: unknown tensor '{}'", t.name));
        }
    }
    let weights = names
        .into_iter()
        .map(|(k, l, src)| {
            let t = g.tensor_info(&src).ok_or_else(|| format!("voice decoder: tensor '{src}' is missing"))?;
            Ok(Weight { key: k.into(), layer: l, src, ty: t.ty, dims: t.dims.clone() })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(ggufc_ir::voc::VocModel { hp, weights })
}

/// What an mmproj GGUF holds: "voice" (a speech decoder, clip.gen.audio.*), "hear"
/// (an audio encoder, clip.audio.*) or "see" (a vision tower, clip.vision.*). Anything
/// else is an error.
pub fn mmproj_kind(g: &Gguf) -> Result<&'static str, String> {
    let arch = g.architecture().map_err(|e| e.to_string())?;
    if arch != "clip" {
        return Err(format!("mmproj: general.architecture is '{arch}', expected 'clip'"));
    }
    if g.get("clip.gen.audio.projector_type").is_some() {
        Ok("voice")
    } else if g.get("clip.audio.projector_type").is_some() {
        Ok("hear")
    } else if g.get("clip.has_vision_encoder").and_then(|v| v.as_bool()) == Some(true) {
        Ok("see")
    } else {
        Err("mmproj: not a speech decoder (clip.gen.audio.*), an audio encoder (clip.audio.*) or a vision tower (clip.vision.*)".into())
    }
}

/// Audio encoder of a speech recognizer from its mmproj GGUF (projector type qwen3a).
/// The front end constants are llama.cpp's for this projector (they are not in the file).
pub fn build_hear(g: &Gguf) -> Result<ggufc_ir::hear::HearModel, String> {
    let pre = "clip.audio.";
    let ty = g.get_str(&format!("{pre}projector_type")).map_err(|e| format!("audio encoder: {e}"))?;
    if ty != "qwen3a" {
        return Err(format!("audio encoder: projector type '{ty}' is not supported (supported: qwen3a)"));
    }
    let u = |k: &str| g.get_u32(&format!("{pre}{k}")).map_err(|e| format!("audio encoder: {e}"));
    let c1 = g.tensor_info("a.conv2d.1.weight").ok_or("audio encoder: tensor 'a.conv2d.1.weight' is missing")?;
    let hp = ggufc_ir::hear::HearHp {
        n_mel: u("num_mel_bins")?,
        dim: u("embedding_length")?,
        ff: u("feed_forward_length")?,
        n_layer: u("block_count")?,
        n_head: u("attention.head_count")?,
        eps: g.get_f32(&format!("{pre}attention.layer_norm_epsilon")).map_err(|e| e.to_string())?,
        n_out: u("projection_dim")?,
        ch: *c1.dims.get(3).ok_or("audio encoder: a.conv2d.1.weight is not 4D")? as u32,
        n_fft: 400,
        hop: 160,
        rate: 16000,
        chunk: 100,
        window: 800,
    };
    let mut names: Vec<(&str, Option<u32>, String)> = vec![
        ("pos", None, "a.position_embd.weight".into()),
        ("conv_out", None, "a.conv_out.weight".into()),
        ("post_ln", None, "a.post_ln.weight".into()),
        ("post_ln_b", None, "a.post_ln.bias".into()),
        ("mm1", None, "mm.a.mlp.1.weight".into()),
        ("mm1_b", None, "mm.a.mlp.1.bias".into()),
        ("mm2", None, "mm.a.mlp.2.weight".into()),
        ("mm2_b", None, "mm.a.mlp.2.bias".into()),
    ];
    for (i, k, kb) in [(1, "c1", "c1_b"), (2, "c2", "c2_b"), (3, "c3", "c3_b")] {
        names.push((k, None, format!("a.conv2d.{i}.weight")));
        names.push((kb, None, format!("a.conv2d.{i}.bias")));
    }
    for l in 0..hp.n_layer {
        for (k, t) in [
            ("ln1", "ln1.weight"),
            ("ln1_b", "ln1.bias"),
            ("q", "attn_q.weight"),
            ("q_b", "attn_q.bias"),
            ("k", "attn_k.weight"),
            ("k_b", "attn_k.bias"),
            ("v", "attn_v.weight"),
            ("v_b", "attn_v.bias"),
            ("o", "attn_out.weight"),
            ("o_b", "attn_out.bias"),
            ("ln2", "ln2.weight"),
            ("ln2_b", "ln2.bias"),
            ("up", "ffn_up.weight"),
            ("up_b", "ffn_up.bias"),
            ("down", "ffn_down.weight"),
            ("down_b", "ffn_down.bias"),
        ] {
            names.push((k, Some(l), format!("a.blk.{l}.{t}")));
        }
    }
    for t in g.tensors() {
        if !names.iter().any(|(_, _, n)| *n == t.name) {
            return Err(format!("audio encoder: unknown tensor '{}'", t.name));
        }
    }
    let weights = names
        .into_iter()
        .map(|(k, l, src)| {
            let t = g.tensor_info(&src).ok_or_else(|| format!("audio encoder: tensor '{src}' is missing"))?;
            Ok(Weight { key: k.into(), layer: l, src, ty: t.ty, dims: t.dims.clone() })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(ggufc_ir::hear::HearModel { hp, weights })
}

/// Vision tower of a vision language model from its mmproj GGUF (projector type
/// qwen3vl_merger, no deepstack), for a fixed frame of width x height pixels.
pub fn build_see(g: &Gguf, width: u32, height: u32) -> Result<ggufc_ir::see::SeeModel, String> {
    let pre = "clip.vision.";
    let ty = g.get_str("clip.projector_type").map_err(|e| format!("vision tower: {e}"))?;
    if ty != "qwen3vl_merger" {
        return Err(format!("vision tower: projector type '{ty}' is not supported (supported: qwen3vl_merger)"));
    }
    let u = |k: &str| g.get_u32(&format!("{pre}{k}")).map_err(|e| format!("vision tower: {e}"));
    let floats = |k: &str| -> Result<Vec<f64>, String> {
        g.get(&format!("{pre}{k}"))
            .and_then(|v| v.as_array())
            .ok_or(format!("vision tower: {pre}{k} is missing"))?
            .iter()
            .map(|v| match v {
                ggufc_gguf::Value::F32(x) => Ok(f64::from(*x)),
                _ => Err(format!("vision tower: {pre}{k} is not floats")),
            })
            .collect()
    };
    // the generated preprocessing is x / 127.5 - 1
    if floats("image_mean")? != [0.5; 3] || floats("image_std")? != [0.5; 3] {
        return Err("vision tower: only image_mean = image_std = 0.5 is supported".into());
    }
    if let Some(a) = g.get(&format!("{pre}is_deepstack_layers")).and_then(|v| v.as_array())
        && a.iter().any(|v| v.as_bool() != Some(false))
    {
        return Err("vision tower: deepstack layers are not supported".into());
    }
    if g.get("clip.use_gelu").and_then(|v| v.as_bool()) != Some(true) {
        return Err("vision tower: clip.use_gelu must be true (GELU feed forward)".into());
    }
    let pos = g.tensor("v.position_embd.weight").map_err(|e| format!("vision tower: {e}"))?;
    let rows = *pos.info.dims.get(1).ok_or("vision tower: v.position_embd.weight is not 2D")?;
    let side = (rows as f64).sqrt().round() as u64;
    if side * side != rows {
        return Err(format!("vision tower: {rows} position rows are not a square grid"));
    }
    let hp = ggufc_ir::see::SeeHp {
        dim: u("embedding_length")?,
        ff: u("feed_forward_length")?,
        n_layer: u("block_count")?,
        n_head: u("attention.head_count")?,
        eps: g.get_f32(&format!("{pre}attention.layer_norm_epsilon")).map_err(|e| e.to_string())?,
        n_out: u("projection_dim")?,
        patch: u("patch_size")?,
        merge: u("spatial_merge_size")?,
        pos_side: side as u32,
        width,
        height,
    };
    let f32s = |name: &str| -> Result<Vec<f32>, String> {
        let t = g.tensor(name).map_err(|e| format!("vision tower: {e}"))?;
        if t.info.ty != ggufc_gguf::GgmlType::F32 {
            return Err(format!("vision tower: tensor '{name}' is {}, only F32 is supported", t.info.ty));
        }
        Ok(t.f32_values().map_err(|e| e.to_string())?.collect())
    };
    let patch_dims = vec![u64::from(hp.patch), u64::from(hp.patch), 3, u64::from(hp.dim)];
    for n in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
        let t = g.tensor_info(n).ok_or_else(|| format!("vision tower: tensor '{n}' is missing"))?;
        if t.dims != patch_dims {
            return Err(format!("vision tower: tensor '{n}' is {:?}, expected {patch_dims:?}", t.dims));
        }
    }
    if pos.info.dims[0] != u64::from(hp.dim) {
        return Err(format!("vision tower: position rows of {} values, expected {}", pos.info.dims[0], hp.dim));
    }
    let mut names: Vec<(&str, Option<u32>, String)> = vec![
        ("patch_b", None, "v.patch_embd.bias".into()),
        ("post_ln", None, "v.post_ln.weight".into()),
        ("post_ln_b", None, "v.post_ln.bias".into()),
        ("mm0", None, "mm.0.weight".into()),
        ("mm0_b", None, "mm.0.bias".into()),
        ("mm2", None, "mm.2.weight".into()),
        ("mm2_b", None, "mm.2.bias".into()),
    ];
    for l in 0..hp.n_layer {
        for (k, t) in [
            ("ln1", "ln1.weight"),
            ("ln1_b", "ln1.bias"),
            ("qkv", "attn_qkv.weight"),
            ("qkv_b", "attn_qkv.bias"),
            ("o", "attn_out.weight"),
            ("o_b", "attn_out.bias"),
            ("ln2", "ln2.weight"),
            ("ln2_b", "ln2.bias"),
            ("up", "ffn_up.weight"),
            ("up_b", "ffn_up.bias"),
            ("down", "ffn_down.weight"),
            ("down_b", "ffn_down.bias"),
        ] {
            names.push((k, Some(l), format!("v.blk.{l}.{t}")));
        }
    }
    let tables = ["v.patch_embd.weight", "v.patch_embd.weight.1", "v.position_embd.weight"];
    for t in g.tensors() {
        if !names.iter().any(|(_, _, n)| *n == t.name) && !tables.contains(&t.name.as_str()) {
            return Err(format!("vision tower: unknown tensor '{}'", t.name));
        }
    }
    let weights = names
        .into_iter()
        .map(|(k, l, src)| {
            let t = g.tensor_info(&src).ok_or_else(|| format!("vision tower: tensor '{src}' is missing"))?;
            Ok(Weight { key: k.into(), layer: l, src, ty: t.ty, dims: t.dims.clone() })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(ggufc_ir::see::SeeModel {
        hp,
        weights,
        patch_w: [f32s("v.patch_embd.weight")?, f32s("v.patch_embd.weight.1")?],
        pos: f32s("v.position_embd.weight")?,
    })
}

/// Decision heads of a Vision-Jev model from the heads GGUF (arch vjev_heads, written by
/// tools/vjev_heads.py): the noul head, its temperature and the system prompt.
pub fn build_decide(g: &Gguf) -> Result<ggufc_ir::decide::DecideModel, String> {
    let arch = g.architecture().map_err(|e| e.to_string())?;
    if arch != "vjev_heads" {
        return Err(format!("decision heads: general.architecture is '{arch}', expected 'vjev_heads'"));
    }
    let temperature = match g.get("vjev_heads.noul.temperature") {
        Some(ggufc_gguf::Value::F64(t)) => *t,
        _ => return Err("decision heads: vjev_heads.noul.temperature (f64) is missing".into()),
    };
    let eps = g.get_f32("vjev_heads.noul.layer_norm_epsilon").map_err(|e| format!("decision heads: {e}"))?;
    let system_prompt = g.get_str("vjev_heads.system_prompt").map_err(|e| format!("decision heads: {e}"))?.to_owned();
    let names = [("ln", "noul.ln.weight"), ("ln_b", "noul.ln.bias"), ("fc1", "noul.fc1.weight"), ("fc1_b", "noul.fc1.bias"), ("fc2", "noul.fc2.weight"), ("fc2_b", "noul.fc2.bias")];
    for t in g.tensors() {
        if !names.iter().any(|(_, n)| *n == t.name) {
            return Err(format!("decision heads: unknown tensor '{}' (only the noul head is supported)", t.name));
        }
    }
    let weights = names
        .iter()
        .map(|(k, src)| {
            let t = g.tensor_info(src).ok_or_else(|| format!("decision heads: tensor '{src}' is missing"))?;
            Ok(Weight { key: (*k).into(), layer: None, src: (*src).into(), ty: t.ty, dims: t.dims.clone() })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let fc1 = &weights[2].dims;
    if fc1.len() != 2 {
        return Err("decision heads: noul.fc1.weight is not 2D".into());
    }
    Ok(ggufc_ir::decide::DecideModel { dim: fc1[0] as u32, width: fc1[1] as u32, eps, temperature, system_prompt, weights })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_jev_heads_build_and_lower() {
        let Some(g) = real("vjev-heads-0.8b.gguf") else { return eprintln!("skipped: heads not found") };
        let d = ggufc_ir::decide::lower(build_decide(&g).unwrap(), 1024).unwrap();
        assert_eq!((d.dim, d.width, d.temperature), (1024, 256, 1.096824979694626));
        assert!(d.system_prompt.starts_with("You are Vision-Jev."));
    }

    #[test]
    fn vision_jev_tower_builds_and_checks() {
        let Some(g) = real("mmproj-vjev-0.8b-f32.gguf") else { return eprintln!("skipped: model not found") };
        assert_eq!(mmproj_kind(&g).unwrap(), "see");
        let m = ggufc_ir::see::check(build_see(&g, 512, 512).unwrap(), 1024).unwrap();
        assert_eq!((m.hp.dim, m.hp.ff, m.hp.n_layer, m.hp.n_head, m.hp.patch, m.hp.merge, m.hp.pos_side), (768, 3072, 12, 12, 16, 2, 48));
        assert_eq!((m.hp.n_patch(), m.hp.n_tok()), (1024, 256));
        assert_eq!(m.weights.len(), 7 + 12 * 12);
        assert!(ggufc_ir::see::check(build_see(&g, 500, 512).unwrap(), 1024).is_err());
    }

    #[test]
    fn qwen3_asr_encoder_builds_and_checks() {
        let Some(g) = real("mmproj-Qwen3-ASR-0.6B-Q8_0.gguf") else { return eprintln!("skipped: model not found") };
        assert_eq!(mmproj_kind(&g).unwrap(), "hear");
        let m = ggufc_ir::hear::check(build_hear(&g).unwrap(), 1024).unwrap();
        assert_eq!((m.hp.dim, m.hp.ff, m.hp.n_layer, m.hp.n_head, m.hp.ch, m.hp.n_out), (896, 3584, 18, 14, 480, 1024));
        assert_eq!(m.weights.len(), 14 + 18 * 16);
        assert!(build_voice(&g).is_err());
    }

    fn real(name: &str) -> Option<Gguf> {
        let p = format!("{}/Dev/ggufc-ref/models/{name}", std::env::var("HOME").unwrap_or_default());
        std::path::Path::new(&p).exists().then(|| Gguf::open(&p).unwrap())
    }

    #[test]
    fn smollm2_builds_and_passes_run() {
        let Some(g) = real("smollm2-135m-instruct-q8_0.gguf") else { return eprintln!("skipped: model not found") };
        let m = ggufc_ir::passes::run_all(build(&g, 2048).unwrap()).unwrap();
        assert_eq!(m.hp.rope_kind, RopeKind::Norm);
        assert_eq!((m.hp.n_layer, m.hp.dim, m.hp.head_dim, m.hp.vocab), (30, 576, 64, 49152));
        // tied head: output merged into token_embd
        assert!(m.weights.iter().all(|w| w.key != "output"));
        assert_eq!(m.weights.len(), 2 + 30 * 9);
        assert_eq!(m.kv.as_ref().unwrap().bytes, 2 * 30 * 2048 * 192 * 4);
        assert!(build(&g, 9000).is_ok());
        assert!(ggufc_ir::passes::run_all(build(&g, 9000).unwrap()).unwrap_err().contains("training context"));
    }

    #[test]
    fn llama32_reads_rope_freqs() {
        let Some(g) = real("llama-3.2-1b-instruct-q8_0.gguf") else { return eprintln!("skipped: model not found") };
        let m = ggufc_ir::passes::run_all(build(&g, 512).unwrap()).unwrap();
        let f = m.hp.rope_freqs.as_ref().unwrap();
        assert_eq!(f.len(), 32);
        assert_eq!((f[0], f[31]), (1.0, 32.0)); // high frequencies kept, low ones scaled by factor 32
        assert_eq!((m.hp.n_layer, m.hp.dim, m.hp.n_kv_head, m.hp.vocab), (16, 2048, 8, 128256));
    }

    #[test]
    fn qwen3_norms_each_head_of_q_and_k() {
        let Some(g) = real("soprano-1.1-80m-f32.gguf") else { return eprintln!("skipped: model not found") };
        let m = ggufc_ir::passes::run_all(build(&g, 512).unwrap()).unwrap();
        assert_eq!(m.hp.rope_kind, RopeKind::Neox);
        assert_eq!((m.hp.n_layer, m.hp.dim, m.hp.n_head, m.hp.n_kv_head, m.hp.head_dim, m.hp.vocab), (17, 512, 4, 1, 128, 8192));
        let norms: Vec<String> = m.layer.iter().filter(|o| matches!(o, Op::HeadNorm { .. })).map(|o| m.op_text(o)).collect();
        assert_eq!(norms, ["headnorm q heads=4 attn_q_norm[l]", "headnorm k heads=1 attn_k_norm[l]"]);
        // the norms come before RoPE
        let pos = |f: &dyn Fn(&Op) -> bool| m.layer.iter().position(f).unwrap();
        assert!(pos(&|o| matches!(o, Op::HeadNorm { .. })) < pos(&|o| matches!(o, Op::Rope { .. })));
    }

    #[test]
    fn soprano_voice_decoder_builds() {
        let Some(g) = real("mmproj-soprano-1.1-80m-f32.gguf") else { return eprintln!("skipped: model not found") };
        let m = ggufc_ir::voc::check(build_voice(&g).unwrap(), 512).unwrap();
        let h = &m.hp;
        assert_eq!((h.n_in, h.dim, h.ff, h.n_block, h.kernel, h.n_fft, h.hop, h.upscale), (512, 768, 2304, 8, 3, 2048, 512, 4));
        assert_eq!(m.weights.len(), 8 + 9 * 8);
        let lm = real("soprano-1.1-80m-f32.gguf").unwrap();
        assert!(build_voice(&lm).unwrap_err().contains("expected 'clip'"));
    }

    #[test]
    fn qwen35_hybrid_layers_build_and_pass_run() {
        let Some(g) = real("vjev-0.8b-f32.gguf") else { return eprintln!("skipped: model not found") };
        let m = ggufc_ir::passes::run_all(build(&g, 1024).unwrap()).unwrap();
        let ss = m.hp.ssm.as_ref().unwrap();
        assert_eq!((m.hp.n_layer, m.hp.dim, m.hp.head_dim, m.hp.rope_dim, m.hp.n_kv_layers()), (24, 1024, 256, 64, 6));
        assert_eq!((ss.channels(), ss.inner(), ss.recurrent), (6144, 2048, 0x777777));
        // KV cache for the 6 attention layers only
        assert_eq!(m.kv.as_ref().unwrap().bytes, 2 * 6 * 1024 * 512 * 4);
        // every DeltaNet op is guarded to the recurrent layers
        assert!(m.layer.iter().all(|o| !matches!(o, Op::Guarded { mask, op } if matches!(**op, Op::DeltaNet { .. }) && *mask != 0x777777)));
        assert_eq!(m.value(m.layer.iter().find_map(|o| match o { Op::Guarded { op, .. } => match **op { Op::DeltaNet { out, .. } => Some(out), _ => None }, _ => None }).unwrap()).width, 2048);
    }

    #[test]
    fn unknown_architecture_is_an_error() {
        assert!(arch_info("mamba").err().unwrap().contains("unsupported architecture 'mamba'"));
    }
}
