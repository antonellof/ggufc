//! Architecture templates: GGUF metadata and tensor names to Model IR.
//!
//! One template, `llama_decoder`, covers `llama` (SmolLM2, Llama), `qwen2`
//! (Qwen2.5: biases on q, k, v and NEOX RoPE) and `qwen3` (NEOX RoPE, no biases, an
//! RMS norm on each head of q and k before RoPE). Llama 3's `rope_freqs.weight` divides
//! the RoPE angle of each pair. The template declares the exact tensor
//! set it expects; a missing or extra tensor is an error.

use ggufc_gguf::{GgmlType, Gguf};
use ggufc_ir::{HParams, Model, Op, RopeKind, Value, ValueId, WRef, Weight};

pub const ARCHS: [&str; 4] = ["llama", "qwen2", "qwen3", "qwen3vl"];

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
        other => Err(format!("unsupported architecture '{other}' (supported: {})", ARCHS.join(", "))),
    }
}

const PER_LAYER: [&str; 9] = ["attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"];
const BIASES: [&str; 3] = ["attn_q", "attn_k", "attn_v"];

/// Reads hyperparameters and tensors and builds the Model IR for context `ctx`.
pub fn build(g: &Gguf, ctx: u32) -> Result<Model, String> {
    let name = g.architecture().map_err(|e| e.to_string())?.to_owned();
    let arch = arch_info(&name)?;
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

/// What an mmproj GGUF holds: "voice" (a speech decoder, clip.gen.audio.*) or "hear"
/// (an audio encoder, clip.audio.*). Anything else is an error.
pub fn mmproj_kind(g: &Gguf) -> Result<&'static str, String> {
    let arch = g.architecture().map_err(|e| e.to_string())?;
    if arch != "clip" {
        return Err(format!("mmproj: general.architecture is '{arch}', expected 'clip'"));
    }
    if g.get("clip.gen.audio.projector_type").is_some() {
        Ok("voice")
    } else if g.get("clip.audio.projector_type").is_some() {
        Ok("hear")
    } else {
        Err("mmproj: neither a speech decoder (clip.gen.audio.*) nor an audio encoder (clip.audio.*)".into())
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn unknown_architecture_is_an_error() {
        assert!(arch_info("mamba").err().unwrap().contains("unsupported architecture 'mamba'"));
    }
}
