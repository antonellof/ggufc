//! Model IR passes. Each is a pure function `Model -> Result<Model>` with a test.
//! Order: infer_shapes, fold_constants, tie_weights, plan_kv_cache.

use crate::detmath;
use crate::model::{Consts, KvPlan, KvType, Model, Op, RopeKind, ValueId, WRef};

pub type PassResult = Result<Model, String>;

/// The passes in order, by name (for `--dump-ir <pass>`).
pub const PASSES: [&str; 4] = ["infer_shapes", "fold_constants", "tie_weights", "plan_kv_cache"];

pub fn run(name: &str, m: Model) -> PassResult {
    match name {
        "infer_shapes" => infer_shapes(m),
        "fold_constants" => fold_constants(m),
        "tie_weights" => tie_weights(m),
        "plan_kv_cache" => plan_kv_cache(m),
        _ => Err(format!("unknown pass '{name}'")),
    }
}

/// Layers of `mask` (all layers for a global weight: checked once).
fn layers_of(m: &Model, r: &WRef, mask: u64) -> Vec<u32> {
    match r {
        WRef::Global(_) => vec![0],
        WRef::Layer(_) => (0..m.hp.n_layer.max(1)).filter(|l| *l >= 64 || mask >> l & 1 == 1).collect(),
    }
}

/// Shape of a weight, the same in every layer of `mask`, present in each of them.
fn shape(m: &Model, r: &WRef, what: &str, mask: u64) -> Result<Vec<u64>, String> {
    let mut first: Option<&Vec<u64>> = None;
    for l in layers_of(m, r, mask) {
        let w = m.weight(r, l).ok_or_else(|| format!("{what}: weight '{}' layer {l} is missing", r.key()))?;
        match first {
            None => first = Some(&w.dims),
            Some(d) if *d != w.dims => return Err(format!("{what}: '{}' has shape {:?}, other layers {d:?}", w.src, w.dims)),
            _ => {}
        }
    }
    first.cloned().ok_or_else(|| format!("{what}: no layer runs it"))
}

fn matrix(m: &Model, r: &WRef, what: &str, mask: u64) -> Result<(u32, u32), String> {
    let d = shape(m, r, what, mask)?;
    if d.len() != 2 {
        return Err(format!("{what}: weight '{}' must be 2D, is {d:?}", r.key()));
    }
    Ok((d[0] as u32, d[1] as u32))
}

fn vector(m: &Model, r: &WRef, what: &str, mask: u64) -> Result<u32, String> {
    let d = shape(m, r, what, mask)?;
    if d.len() != 1 {
        return Err(format!("{what}: weight '{}' must be 1D, is {d:?}", r.key()));
    }
    Ok(d[0] as u32)
}

/// Sets the width of every value from the weights and checks every op's shapes against
/// the hyperparameters. Any mismatch is an error naming the op.
pub fn infer_shapes(mut m: Model) -> PassResult {
    let hp = m.hp.clone();
    if !hp.n_head.is_multiple_of(hp.n_kv_head) {
        return Err(format!("n_head {} is not a multiple of n_kv_head {}", hp.n_head, hp.n_kv_head));
    }
    if let Some(f) = &hp.rope_freqs
        && f.len() as u32 != hp.rope_dim / 2
    {
        return Err(format!("rope_freqs has {} values, expected rope_dim / 2 = {}", f.len(), hp.rope_dim / 2));
    }
    if hp.rope_dim > hp.head_dim || !hp.rope_dim.is_multiple_of(2) || (hp.rope_dim != hp.head_dim && hp.rope_kind != RopeKind::Neox) {
        return Err(format!("rotary embedding over {} of head_dim {} dims is not supported (partial: NEOX only)", hp.rope_dim, hp.head_dim));
    }
    if let Some(s) = hp.mrope
        && (hp.rope_kind != RopeKind::Neox || s.iter().sum::<u32>() != hp.rope_dim / 2 || hp.rope_freqs.is_some())
    {
        return Err(format!("M-RoPE sections {s:?} need NEOX RoPE without rope_freqs, summing to rope_dim / 2 = {}", hp.rope_dim / 2));
    }
    if let Some(ss) = &hp.ssm {
        if hp.n_layer > 64 {
            return Err(format!("a hybrid model of {} layers is not supported (up to 64)", hp.n_layer));
        }
        if ss.conv < 2 || ss.state == 0 || ss.state > 512 || ss.k_heads == 0 || ss.v_heads % ss.k_heads != 0 {
            return Err(format!("unsupported DeltaNet sizes {ss:?}"));
        }
    }
    if hp.ctx == 0 || hp.ctx > hp.train_ctx {
        return Err(format!("ctx {} must be in 1..={} (training context)", hp.ctx, hp.train_ctx));
    }
    let mut width: Vec<u32> = vec![0; m.values.len()];
    let ops: Vec<Op> = m.ops().cloned().collect();
    let get = |width: &Vec<u32>, id: ValueId, text: &str| -> Result<u32, String> {
        match width[id.0 as usize] {
            0 => Err(format!("{text}: input is used before it is written")),
            w => Ok(w),
        }
    };
    let all = if hp.n_layer >= 64 { u64::MAX } else { (1u64 << hp.n_layer) - 1 };
    for op in &ops {
        let text = m.op_text(op);
        let (op, mask) = match op {
            Op::Guarded { mask, op } => {
                if matches!(**op, Op::Guarded { .. }) {
                    return Err(format!("{text}: nested guard"));
                }
                if *mask == 0 || *mask & !all != 0 {
                    return Err(format!("{text}: mask selects no layer or layers past {}", hp.n_layer));
                }
                (&**op, *mask)
            }
            o => (o, all),
        };
        let set = |width: &mut Vec<u32>, id: ValueId, w: u32| -> Result<(), String> {
            let cur = &mut width[id.0 as usize];
            if *cur != 0 && *cur != w {
                return Err(format!("{text}: value written with width {w}, earlier {cur}"));
            }
            *cur = w;
            Ok(())
        };
        match op {
            Op::Embed { out, table } => {
                let (cols, rows) = matrix(&m, table, &text, mask)?;
                if rows != hp.vocab || cols != hp.dim {
                    return Err(format!("{text}: table is {cols}x{rows}, expected {}x{}", hp.dim, hp.vocab));
                }
                set(&mut width, *out, cols)?;
            }
            Op::RmsNorm { out, x, w } => {
                let n = vector(&m, w, &text, mask)?;
                let xw = get(&width, *x, &text)?;
                if n != xw {
                    return Err(format!("{text}: norm weight has {n} elements, input has {xw}"));
                }
                set(&mut width, *out, xw)?;
            }
            Op::Linear { out, x, w, bias } => {
                let (cols, rows) = matrix(&m, w, &text, mask)?;
                let xw = get(&width, *x, &text)?;
                if cols != xw {
                    return Err(format!("{text}: weight has {cols} columns, input has {xw}"));
                }
                if let Some(b) = bias {
                    let n = vector(&m, b, &text, mask)?;
                    if n != rows {
                        return Err(format!("{text}: bias has {n} elements, weight has {rows} rows"));
                    }
                }
                set(&mut width, *out, rows)?;
            }
            Op::Guarded { .. } => unreachable!("unwrapped above"),
            Op::Slice { out, x, offset, n } => {
                let xw = get(&width, *x, &text)?;
                if *n == 0 || offset + n > xw {
                    return Err(format!("{text}: slice past width {xw}"));
                }
                set(&mut width, *out, *n)?;
            }
            Op::SplitHeads { a, b, x, heads, d } => {
                let xw = get(&width, *x, &text)?;
                if heads * 2 * d != xw {
                    return Err(format!("{text}: {heads} heads of 2 x {d} do not cover width {xw}"));
                }
                set(&mut width, *a, heads * d)?;
                set(&mut width, *b, heads * d)?;
            }
            Op::SigmoidMul { x, gate } => {
                let (a, b) = (get(&width, *x, &text)?, get(&width, *gate, &text)?);
                if a != b {
                    return Err(format!("{text}: widths {a} and {b}"));
                }
            }
            Op::SsmConv { out, x, w } => {
                let ss = hp.ssm.as_ref().ok_or_else(|| format!("{text}: model has no DeltaNet sizes"))?;
                if mask & !ss.recurrent != 0 {
                    return Err(format!("{text}: runs in a layer that is not a DeltaNet layer"));
                }
                let (taps, ch) = matrix(&m, w, &text, mask)?;
                let xw = get(&width, *x, &text)?;
                if taps != ss.conv || ch != ss.channels() || xw != ch {
                    return Err(format!("{text}: conv weight {taps}x{ch}, input {xw}, expected {}x{}", ss.conv, ss.channels()));
                }
                set(&mut width, *out, ch)?;
            }
            Op::DeltaNet { out, qkv, z, beta, alpha, a, dt, norm } => {
                let ss = hp.ssm.as_ref().ok_or_else(|| format!("{text}: model has no DeltaNet sizes"))?;
                if mask & !ss.recurrent != 0 {
                    return Err(format!("{text}: runs in a layer that is not a DeltaNet layer"));
                }
                let want = [(*qkv, ss.channels()), (*z, ss.inner()), (*beta, ss.v_heads), (*alpha, ss.v_heads)];
                for (id, wd) in want {
                    let got = get(&width, id, &text)?;
                    if got != wd {
                        return Err(format!("{text}: input '{}' width {got}, expected {wd}", m.value(id).name));
                    }
                }
                for (r, n) in [(a, ss.v_heads), (dt, ss.v_heads), (norm, ss.state)] {
                    let got = vector(&m, r, &text, mask)?;
                    if got != n {
                        return Err(format!("{text}: '{}' has {got} elements, expected {n}", r.key()));
                    }
                }
                set(&mut width, *out, ss.inner())?;
            }
            Op::Rope { x, heads } => {
                let xw = get(&width, *x, &text)?;
                if heads * hp.head_dim != xw {
                    return Err(format!("{text}: {heads} heads of {} do not cover width {xw}", hp.head_dim));
                }
            }
            Op::HeadNorm { x, heads, w } => {
                let xw = get(&width, *x, &text)?;
                if heads * hp.head_dim != xw {
                    return Err(format!("{text}: {heads} heads of {} do not cover width {xw}", hp.head_dim));
                }
                let n = vector(&m, w, &text, mask)?;
                if n != hp.head_dim {
                    return Err(format!("{text}: head norm weight has {n} elements, head_dim is {}", hp.head_dim));
                }
            }
            Op::KvStore { k, v } => {
                for id in [k, v] {
                    let w = get(&width, *id, &text)?;
                    if w != hp.n_kv_head * hp.head_dim {
                        return Err(format!("{text}: width {w}, KV row is {}", hp.n_kv_head * hp.head_dim));
                    }
                }
            }
            Op::Attention { out, q } => {
                let qw = get(&width, *q, &text)?;
                if qw != hp.n_head * hp.head_dim {
                    return Err(format!("{text}: q width {qw}, expected {}", hp.n_head * hp.head_dim));
                }
                set(&mut width, *out, qw)?;
            }
            Op::SwiGlu { gate, up } => {
                let (g, u) = (get(&width, *gate, &text)?, get(&width, *up, &text)?);
                if g != u {
                    return Err(format!("{text}: gate width {g}, up width {u}"));
                }
            }
            Op::Add { acc, x } => {
                let (a, b) = (get(&width, *acc, &text)?, get(&width, *x, &text)?);
                if a != b {
                    return Err(format!("{text}: widths {a} and {b}"));
                }
            }
        }
    }
    if width[m.residual.0 as usize] != hp.dim {
        return Err(format!("residual width {} is not dim {}", width[m.residual.0 as usize], hp.dim));
    }
    if width[m.logits.0 as usize] != hp.vocab {
        return Err(format!("logits width {} is not vocab {}", width[m.logits.0 as usize], hp.vocab));
    }
    for (v, w) in m.values.iter_mut().zip(width) {
        if w == 0 {
            return Err(format!("value '{}' is never written", v.name));
        }
        v.width = w;
    }
    Ok(m)
}

/// Attention scale and the RoPE cos/sin tables for `ctx` positions, computed exactly as
/// ggml's rope cache (theta *= theta_scale in f32, angle theta / freq_factor[i] when the
/// model has rope_freqs) with deterministic sin/cos.
pub fn fold_constants(mut m: Model) -> PassResult {
    let hp = &m.hp;
    let half = (hp.rope_dim / 2) as usize;
    let theta_scale = detmath::powf(hp.rope_base, -2.0f32 / hp.rope_dim as f32);
    let mut rope_cos = Vec::with_capacity(hp.ctx as usize * half);
    let mut rope_sin = Vec::with_capacity(hp.ctx as usize * half);
    for p in 0..hp.ctx {
        let mut theta = p as f32;
        for i in 0..half {
            let ff = hp.rope_freqs.as_ref().map_or(1.0f32, |f| f[i]);
            let (s, c) = detmath::sin_cos_f32(theta / ff);
            rope_cos.push(c);
            rope_sin.push(s);
            theta *= theta_scale;
        }
    }
    m.consts = Some(Consts { attn_scale: 1.0f32 / (hp.head_dim as f32).sqrt(), rope_theta_scale: theta_scale, rope_cos, rope_sin });
    Ok(m)
}

/// Weights with the same GGUF source become one weight; references are rewritten to the
/// survivor. Covers the tied output head (output = token_embd).
pub fn tie_weights(mut m: Model) -> PassResult {
    let mut rename: Vec<(String, String)> = vec![];
    let mut keep: Vec<(&str, &str, Option<u32>)> = vec![]; // (key, src, layer)
    for w in &m.weights {
        if let Some(&(key, _, layer)) = keep.iter().find(|k| k.1 == w.src) {
            if w.layer.is_some() || layer.is_some() {
                return Err(format!("per layer weight '{}' shares its source with '{key}'", w.key));
            }
            rename.push((w.key.clone(), key.to_owned()));
        } else {
            keep.push((&w.key, &w.src, w.layer));
        }
    }
    if rename.is_empty() {
        return Ok(m);
    }
    m.weights.retain(|w| !rename.iter().any(|(from, _)| *from == w.key && w.layer.is_none()));
    let fix = |r: &mut WRef| {
        if let WRef::Global(k) = r
            && let Some((_, to)) = rename.iter().find(|(from, _)| from == k)
        {
            *k = to.clone();
        }
    };
    fn fix_op(op: &mut Op, fix: &dyn Fn(&mut WRef)) {
        match op {
            Op::Guarded { op, .. } => fix_op(op, fix),
            Op::SsmConv { w, .. } => fix(w),
            Op::DeltaNet { a, dt, norm, .. } => {
                fix(a);
                fix(dt);
                fix(norm);
            }
            Op::Embed { table, .. } => fix(table),
            Op::RmsNorm { w, .. } | Op::HeadNorm { w, .. } => fix(w),
            Op::Linear { w, bias, .. } => {
                fix(w);
                if let Some(b) = bias {
                    fix(b);
                }
            }
            _ => {}
        }
    }
    for op in m.prologue.iter_mut().chain(m.layer.iter_mut()).chain(m.head.iter_mut()) {
        fix_op(op, &fix);
    }
    Ok(m)
}

/// KV cache: f32, [kv layer][ctx][n_kv_head * head_dim] for k and v; attention layers only.
pub fn plan_kv_cache(mut m: Model) -> PassResult {
    let row = m.hp.n_kv_head * m.hp.head_dim;
    let layers = m.hp.n_kv_layers();
    let bytes = 2 * u64::from(layers) * u64::from(m.hp.ctx) * u64::from(row) * 4;
    m.kv = Some(KvPlan { ty: KvType::F32, row, layers, bytes });
    Ok(m)
}

/// All passes in order.
pub fn run_all(mut m: Model) -> PassResult {
    for p in PASSES {
        m = run(p, m)?;
    }
    Ok(m)
}

/// Used by tests in this crate and by templates' tests.
pub fn rope_pair(kind: RopeKind, i: u32, head_dim: u32) -> (u32, u32) {
    match kind {
        RopeKind::Norm => (2 * i, 2 * i + 1),
        RopeKind::Neox => (i, i + head_dim / 2),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testmodel::tiny;

    /// tiny() with ffn_up of layer 1 removed and its op guarded to layer 0.
    fn guarded_up(mask: u64) -> Model {
        let mut m = tiny(true);
        m.weights.retain(|w| !(w.key == "ffn_up" && w.layer == Some(1)));
        let at = m.layer.iter().position(|o| matches!(o, Op::Linear { w, .. } if w.key() == "ffn_up")).unwrap();
        let op = m.layer[at].clone();
        m.layer[at] = Op::Guarded { mask, op: Box::new(op) };
        m
    }

    #[test]
    fn guarded_ops_need_their_weights_only_in_their_layers() {
        let m = infer_shapes(guarded_up(0b01)).unwrap();
        assert!(m.op_text(m.layer.iter().find(|o| matches!(o, Op::Guarded { .. })).unwrap()).starts_with("[layers 0x1] up = linear"));
        assert!(infer_shapes(guarded_up(0b10)).unwrap_err().contains("layer 1 is missing"));
        assert!(infer_shapes(guarded_up(0b100)).unwrap_err().contains("past"));
        let mut nested = guarded_up(0b01);
        let at = nested.layer.iter().position(|o| matches!(o, Op::Guarded { .. })).unwrap();
        nested.layer[at] = Op::Guarded { mask: 1, op: Box::new(nested.layer[at].clone()) };
        assert!(infer_shapes(nested).unwrap_err().contains("nested guard"));
    }

    #[test]
    fn infer_shapes_sets_every_width() {
        let m = infer_shapes(tiny(true)).unwrap();
        let w = |n: &str| m.values.iter().find(|v| v.name == n).unwrap().width;
        assert_eq!(w("x"), 64);
        assert_eq!(w("q"), 64);
        assert_eq!(w("k"), 32);
        assert_eq!(w("gate"), 96);
        assert_eq!(w("logits"), 100);
    }

    #[test]
    fn infer_shapes_rejects_bad_shapes() {
        let mut m = tiny(true);
        m.weights.iter_mut().find(|w| w.key == "attn_k" && w.layer == Some(1)).unwrap().dims = vec![64, 16];
        assert!(infer_shapes(m).unwrap_err().contains("other layers"));

        let mut m = tiny(true);
        m.weights.iter_mut().find(|w| w.key == "ffn_up" && w.layer == Some(0)).unwrap().dims = vec![64, 80];
        m.weights.iter_mut().find(|w| w.key == "ffn_up" && w.layer == Some(1)).unwrap().dims = vec![64, 80];
        assert!(infer_shapes(m).unwrap_err().contains("swiglu"));

        let mut m = tiny(true);
        m.hp.ctx = 10_000;
        assert!(infer_shapes(m).unwrap_err().contains("training context"));
    }

    #[test]
    fn head_norm_shapes() {
        use crate::model::Weight;
        // q_norm of head_dim on 4 heads of q: accepted; a weight of the wrong size is not
        let with_norm = |n: u64| {
            let mut m = tiny(true);
            for l in 0..2 {
                m.weights.push(Weight { key: "attn_q_norm".into(), layer: Some(l), src: format!("blk.{l}.attn_q_norm.weight"), ty: ggufc_gguf::GgmlType::F32, dims: vec![n] });
            }
            let q = m.values.iter().position(|v| v.name == "q").unwrap();
            m.layer.insert(4, Op::HeadNorm { x: crate::model::ValueId(q as u32), heads: 4, w: WRef::Layer("attn_q_norm".into()) });
            m
        };
        let m = infer_shapes(with_norm(16)).unwrap();
        assert_eq!(m.op_text(&m.layer[4]), "headnorm q heads=4 attn_q_norm[l]");
        assert!(infer_shapes(with_norm(64)).unwrap_err().contains("head_dim is 16"));
    }

    #[test]
    fn fold_constants_matches_ggml_recurrence() {
        let m = fold_constants(infer_shapes(tiny(true)).unwrap()).unwrap();
        let c = m.consts.unwrap();
        let half = (m.hp.rope_dim / 2) as usize;
        assert_eq!(c.rope_cos.len(), m.hp.ctx as usize * half);
        assert_eq!(c.rope_cos[0], 1.0);
        assert_eq!(c.rope_sin[0], 0.0);
        // position 1, pair 0: theta = 1
        assert!((c.rope_cos[half] - 1f32.cos()).abs() <= f32::EPSILON);
        assert_eq!(c.attn_scale, 1.0 / 4.0); // head_dim 16

        // rope_freqs divide the angle of each pair (Llama 3)
        let mut m = tiny(true);
        let ff: Vec<f32> = (0..half).map(|i| 1.0 + i as f32).collect();
        m.hp.rope_freqs = Some(ff.clone());
        let f = fold_constants(infer_shapes(m).unwrap()).unwrap().consts.unwrap();
        let mut theta = 3.0f32;
        for _ in 0..2 {
            theta *= c.rope_theta_scale;
        }
        assert_eq!(f.rope_cos[3 * half + 2], detmath::sin_cos_f32(theta / ff[2]).1);
        assert_eq!(f.rope_cos[3 * half], c.rope_cos[3 * half]); // factor 1
        let mut m = tiny(true);
        m.hp.rope_freqs = Some(vec![1.0; half + 1]);
        assert!(infer_shapes(m).unwrap_err().contains("rope_freqs"));
    }

    #[test]
    fn tie_weights_merges_the_head() {
        let m = tie_weights(tiny(true)).unwrap();
        assert!(m.weights.iter().all(|w| w.key != "output"));
        assert!(matches!(&m.head[1], Op::Linear { w: WRef::Global(k), .. } if k == "token_embd"));
        let untied = tie_weights(tiny(false)).unwrap();
        assert!(untied.weights.iter().any(|w| w.key == "output"));
    }

    #[test]
    fn kv_plan_size() {
        let m = plan_kv_cache(tiny(true)).unwrap();
        // 2 (k, v) * 2 layers * 32 ctx * 32 row * 4 bytes
        assert_eq!(m.kv.unwrap().bytes, 2 * 2 * 32 * 32 * 4);
    }

    #[test]
    fn rope_pairs() {
        assert_eq!(rope_pair(RopeKind::Norm, 3, 64), (6, 7));
        assert_eq!(rope_pair(RopeKind::Neox, 3, 64), (3, 35));
    }

    #[test]
    fn dump_is_stable() {
        let m = run_all(tiny(true)).unwrap();
        let d = m.dump();
        assert!(d.contains("q = linear attn_in attn_q[l]"));
        assert!(d.contains("x += ffn_out"));
        assert!(d.contains("logits = linear head_in token_embd"));
        assert_eq!(d, run_all(tiny(true)).unwrap().dump());
    }
}
