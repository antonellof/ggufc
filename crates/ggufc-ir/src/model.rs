//! Model IR: one decoder, static shapes, a small op set.
//!
//! The layer body is written once and run for every layer; per layer weights are
//! referenced by key and resolved with the layer index. Values are per token f32
//! vectors (one row per token of the current chunk). Ops that update a value in place
//! say so; everything else writes a fresh value.

use std::fmt::{self, Write};

use ggufc_gguf::GgmlType;

/// Pairing of RoPE dimensions: GGML_ROPE_TYPE_NORM rotates (2i, 2i+1), NEOX rotates (i, i + d/2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeKind {
    Norm,
    Neox,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HParams {
    pub arch: String,
    pub n_layer: u32,
    pub dim: u32,
    pub ff: u32,
    pub n_head: u32,
    pub n_kv_head: u32,
    pub head_dim: u32,
    pub vocab: u32,
    pub rope_dim: u32,
    pub rope_base: f32,
    pub rope_kind: RopeKind,
    /// Per pair divisors of the RoPE angle (GGUF `rope_freqs.weight`, Llama 3), rope_dim / 2.
    pub rope_freqs: Option<Vec<f32>>,
    pub norm_eps: f32,
    pub train_ctx: u32,
    /// Context of the generated model (`--ctx`).
    pub ctx: u32,
    /// Gated DeltaNet linear attention (qwen35): the recurrent layers and their sizes.
    /// None: every layer is an attention layer.
    pub ssm: Option<SsmHp>,
    /// Interleaved M-RoPE sections (qwen35, llama.cpp IMROPE): rotary pair i takes its
    /// angle from the t, y or x position by i % 3 within 3 * section. Text rows have equal
    /// positions (plain NEOX); image rows (m_eval_image) do not. None: plain RoPE.
    pub mrope: Option<[u32; 4]>,
}

/// Sizes of the gated DeltaNet layers of a hybrid model (qwen35).
#[derive(Debug, Clone, PartialEq)]
pub struct SsmHp {
    /// Taps of the causal depthwise convolution (`ssm.conv_kernel`).
    pub conv: u32,
    /// Head size of q, k and v and side of each head's state matrix (`ssm.state_size`).
    pub state: u32,
    /// Heads of q and k (`ssm.group_count`) and of v (`ssm.time_step_rank`).
    pub k_heads: u32,
    pub v_heads: u32,
    /// Bit l set: layer l is a DeltaNet layer (no KV cache), else an attention layer.
    pub recurrent: u64,
}

impl SsmHp {
    /// Channels of the convolution: q, k and v.
    pub fn channels(&self) -> u32 {
        2 * self.k_heads * self.state + self.v_heads * self.state
    }
    pub fn inner(&self) -> u32 {
        self.v_heads * self.state
    }
    pub fn n_recurrent(&self) -> u32 {
        self.recurrent.count_ones()
    }
}

impl HParams {
    /// Layers with a KV cache (all but the DeltaNet layers).
    pub fn n_kv_layers(&self) -> u32 {
        self.n_layer - self.ssm.as_ref().map_or(0, SsmHp::n_recurrent)
    }
    /// KV slot of each layer (attention layers in order; DeltaNet layers get 0, unused).
    pub fn kv_slots(&self) -> Vec<u32> {
        let rec = self.ssm.as_ref().map_or(0, |s| s.recurrent);
        let mut n = 0;
        (0..self.n_layer)
            .map(|l| {
                if rec >> l & 1 == 1 {
                    0
                } else {
                    n += 1;
                    n - 1
                }
            })
            .collect()
    }
    /// Recurrent state slot of each layer (DeltaNet layers in order; others 0, unused).
    pub fn ssm_slots(&self) -> Vec<u32> {
        let rec = self.ssm.as_ref().map_or(0, |s| s.recurrent);
        let mut n = 0;
        (0..self.n_layer)
            .map(|l| {
                if rec >> l & 1 == 1 {
                    n += 1;
                    n - 1
                } else {
                    0
                }
            })
            .collect()
    }
}

/// One tensor of the GGUF used by the model. `key` + `layer` is unique.
#[derive(Debug, Clone, PartialEq)]
pub struct Weight {
    pub key: String,
    pub layer: Option<u32>,
    /// GGUF tensor name the data comes from. Two weights may share a source (tied head)
    /// until `tie_weights` merges them.
    pub src: String,
    pub ty: GgmlType,
    /// GGUF order: dims[0] is the row length (columns).
    pub dims: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u32);

#[derive(Debug, Clone, PartialEq)]
pub struct Value {
    pub name: String,
    /// f32 elements per token; 0 until `infer_shapes`.
    pub width: u32,
}

/// Weight reference: a global tensor, or a per layer tensor of the layer being run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WRef {
    Global(String),
    Layer(String),
}

impl WRef {
    pub fn key(&self) -> &str {
        match self {
            WRef::Global(k) | WRef::Layer(k) => k,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// out[t] = row tok[t] of the table.
    Embed { out: ValueId, table: WRef },
    RmsNorm { out: ValueId, x: ValueId, w: WRef },
    /// out = x W^T (+ bias).
    Linear { out: ValueId, x: ValueId, w: WRef, bias: Option<WRef> },
    /// In place rotary embedding of `heads` heads of `head_dim`.
    Rope { x: ValueId, heads: u32 },
    /// In place RMS norm of each of `heads` heads of `head_dim`, with one weight of
    /// `head_dim` shared by the heads (Qwen3's q_norm and k_norm).
    HeadNorm { x: ValueId, heads: u32, w: WRef },
    /// Append k and v of the chunk to the KV cache of the current layer.
    KvStore { k: ValueId, v: ValueId },
    /// Causal grouped query attention of q over the cache of the current layer.
    Attention { out: ValueId, q: ValueId },
    /// In place: gate = silu(gate) * up.
    SwiGlu { gate: ValueId, up: ValueId },
    /// In place: acc += x.
    Add { acc: ValueId, x: ValueId },
    /// `op` runs only in the layers whose bit is set (hybrid models: DeltaNet and
    /// attention layers in one body). Its per layer weights exist in those layers only.
    Guarded { mask: u64, op: Box<Op> },
    /// out = x[offset .. offset + n] of each row.
    Slice { out: ValueId, x: ValueId, offset: u32, n: u32 },
    /// x holds `heads` rows of [a (d) | b (d)]: a and b get their halves, `heads` x d each.
    SplitHeads { a: ValueId, b: ValueId, x: ValueId, heads: u32, d: u32 },
    /// In place: x *= sigmoid(gate).
    SigmoidMul { x: ValueId, gate: ValueId },
    /// Causal depthwise convolution of the first `channels` columns of x over the
    /// layer's carried inputs (conv - 1 rows) and the token, then SiLU; updates the state.
    SsmConv { out: ValueId, x: ValueId, w: WRef },
    /// Gated delta rule over the layer's recurrent state, then the gated RMS norm:
    /// qkv (after SsmConv), z, beta and alpha (per v head) in, inner width out.
    DeltaNet { out: ValueId, qkv: ValueId, z: ValueId, beta: ValueId, alpha: ValueId, a: WRef, dt: WRef, norm: WRef },
}

impl Op {
    /// Values read by the op (in place targets included).
    pub fn reads(&self) -> Vec<ValueId> {
        match *self {
            Op::Guarded { ref op, .. } => op.reads(),
            Op::Slice { x, .. } | Op::SplitHeads { x, .. } | Op::SsmConv { x, .. } => vec![x],
            Op::SigmoidMul { x, gate } => vec![x, gate],
            Op::DeltaNet { qkv, z, beta, alpha, .. } => vec![qkv, z, beta, alpha],
            Op::Embed { .. } => vec![],
            Op::RmsNorm { x, .. } | Op::Linear { x, .. } => vec![x],
            Op::Rope { x, .. } | Op::HeadNorm { x, .. } => vec![x],
            Op::KvStore { k, v } => vec![k, v],
            Op::Attention { q, .. } => vec![q],
            Op::SwiGlu { gate, up } => vec![gate, up],
            Op::Add { acc, x } => vec![acc, x],
        }
    }

    /// Values written by the op.
    pub fn writes(&self) -> Vec<ValueId> {
        match *self {
            Op::Guarded { ref op, .. } => op.writes(),
            Op::Slice { out, .. } | Op::SsmConv { out, .. } | Op::DeltaNet { out, .. } => vec![out],
            Op::SplitHeads { a, b, .. } => vec![a, b],
            Op::SigmoidMul { x, .. } => vec![x],
            Op::Embed { out, .. } | Op::RmsNorm { out, .. } | Op::Linear { out, .. } | Op::Attention { out, .. } => vec![out],
            Op::Rope { x, .. } | Op::HeadNorm { x, .. } => vec![x],
            Op::KvStore { .. } => vec![],
            Op::SwiGlu { gate, .. } => vec![gate],
            Op::Add { acc, .. } => vec![acc],
        }
    }

    pub fn weights(&self) -> Vec<&WRef> {
        match self {
            Op::Guarded { op, .. } => op.weights(),
            Op::SsmConv { w, .. } => vec![w],
            Op::DeltaNet { a, dt, norm, .. } => vec![a, dt, norm],
            Op::Embed { table, .. } => vec![table],
            Op::RmsNorm { w, .. } | Op::HeadNorm { w, .. } => vec![w],
            Op::Linear { w, bias, .. } => {
                let mut v = vec![w];
                v.extend(bias.iter());
                v
            }
            _ => vec![],
        }
    }
}

/// Constants folded at convert time (`fold_constants`).
#[derive(Debug, Clone, PartialEq)]
pub struct Consts {
    pub attn_scale: f32,
    pub rope_theta_scale: f32,
    /// [ctx][rope_dim / 2], cos and sin of the RoPE angles, ggml's float recurrence.
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvType {
    F32,
}

/// KV cache layout (`plan_kv_cache`): [kv layer][ctx][n_kv_head * head_dim] for k and
/// for v; only attention layers have one (`HParams::kv_slots`).
#[derive(Debug, Clone, PartialEq)]
pub struct KvPlan {
    pub ty: KvType,
    pub row: u32,
    pub layers: u32,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub hp: HParams,
    pub weights: Vec<Weight>,
    pub values: Vec<Value>,
    /// The residual stream: carried from layer to layer.
    pub residual: ValueId,
    pub prologue: Vec<Op>,
    pub layer: Vec<Op>,
    /// Runs on the last token only (or on every token in a logits dump build).
    pub head: Vec<Op>,
    /// Output of the head; written to the caller's buffer, not to the arena.
    pub logits: ValueId,
    pub consts: Option<Consts>,
    pub kv: Option<KvPlan>,
}

impl Model {
    pub fn value(&self, id: ValueId) -> &Value {
        &self.values[id.0 as usize]
    }

    pub fn weight(&self, r: &WRef, layer: u32) -> Option<&Weight> {
        match r {
            WRef::Global(k) => self.weights.iter().find(|w| w.key == *k && w.layer.is_none()),
            WRef::Layer(k) => self.weights.iter().find(|w| w.key == *k && w.layer == Some(layer)),
        }
    }

    /// Per layer weight of layer 0, used where all layers have the same shape.
    pub fn weight0(&self, r: &WRef) -> Option<&Weight> {
        self.weight(r, 0)
    }

    pub fn ops(&self) -> impl Iterator<Item = &Op> {
        self.prologue.iter().chain(self.layer.iter()).chain(self.head.iter())
    }

    /// Text form, used by `--dump-ir` and by tests.
    pub fn dump(&self) -> String {
        let mut s = String::new();
        let h = &self.hp;
        let _ = writeln!(s, "model {}", h.arch);
        let _ = writeln!(
            s,
            "  hparams n_layer={} dim={} ff={} n_head={} n_kv_head={} head_dim={} vocab={} ctx={} train_ctx={}",
            h.n_layer, h.dim, h.ff, h.n_head, h.n_kv_head, h.head_dim, h.vocab, h.ctx, h.train_ctx
        );
        let _ = writeln!(s, "  rope {:?} dim={} base={:?} norm_eps={:?}", h.rope_kind, h.rope_dim, h.rope_base, h.norm_eps);
        if let Some(f) = &h.rope_freqs {
            let _ = writeln!(s, "  rope_freqs n={} first={:?} last={:?}", f.len(), f.first().unwrap_or(&0.0), f.last().unwrap_or(&0.0));
        }
        if let Some(c) = &self.consts {
            let _ = writeln!(
                s,
                "  consts attn_scale={:?} rope_theta_scale={:?} rope_table={}x{} rope_cos[1][0..2]={:?}",
                c.attn_scale,
                c.rope_theta_scale,
                h.ctx,
                h.rope_dim / 2,
                c.rope_cos.get(h.rope_dim as usize / 2..h.rope_dim as usize / 2 + 2).unwrap_or(&[])
            );
        }
        if let Some(kv) = &self.kv {
            let _ = writeln!(s, "  kv {:?} row={} layers={} bytes={}", kv.ty, kv.row, kv.layers, kv.bytes);
        }
        if let Some(ss) = &h.ssm {
            let _ = writeln!(
                s,
                "  ssm conv={} state={} k_heads={} v_heads={} recurrent=0x{:x}",
                ss.conv, ss.state, ss.k_heads, ss.v_heads, ss.recurrent
            );
        }
        let mut seen = std::collections::BTreeSet::new();
        let _ = writeln!(s, "weights");
        for w in &self.weights {
            let key = (w.key.clone(), w.layer.is_some());
            if w.layer.is_some_and(|l| l > 0) || !seen.insert(key) {
                continue;
            }
            let n = self.weights.iter().filter(|x| x.key == w.key).count();
            let dims = w.dims.iter().map(u64::to_string).collect::<Vec<_>>().join("x");
            let src = if w.layer.is_some() { w.src.replacen(".0.", ".{l}.", 1) } else { w.src.clone() };
            let _ = writeln!(s, "  {:<14} {:<6} {:<12} {}{}", w.key, w.ty.name(), dims, src, if n > 1 { format!(" (x{n})") } else { String::new() });
        }
        let _ = writeln!(s, "values");
        for v in &self.values {
            let _ = writeln!(s, "  {:<10} width={}", v.name, v.width);
        }
        for (title, ops) in [("prologue", &self.prologue), ("layer", &self.layer), ("head", &self.head)] {
            let _ = writeln!(s, "{title}");
            for op in ops {
                let _ = writeln!(s, "  {}", self.op_text(op));
            }
        }
        s
    }

    pub fn op_text(&self, op: &Op) -> String {
        let v = |id: ValueId| self.value(id).name.clone();
        let w = |r: &WRef| match r {
            WRef::Global(k) => k.clone(),
            WRef::Layer(k) => format!("{k}[l]"),
        };
        match op {
            Op::Embed { out, table } => format!("{} = embed {}", v(*out), w(table)),
            Op::RmsNorm { out, x, w: wt } => format!("{} = rmsnorm {} {}", v(*out), v(*x), w(wt)),
            Op::Linear { out, x, w: wt, bias } => {
                format!("{} = linear {} {}{}", v(*out), v(*x), w(wt), bias.as_ref().map(|b| format!(" + {}", w(b))).unwrap_or_default())
            }
            Op::Rope { x, heads } => format!("rope {} heads={heads}", v(*x)),
            Op::HeadNorm { x, heads, w: wt } => format!("headnorm {} heads={heads} {}", v(*x), w(wt)),
            Op::KvStore { k, v: vv } => format!("kv_store {} {}", v(*k), v(*vv)),
            Op::Attention { out, q } => format!("{} = attention {}", v(*out), v(*q)),
            Op::SwiGlu { gate, up } => format!("swiglu {} {}", v(*gate), v(*up)),
            Op::Add { acc, x } => format!("{} += {}", v(*acc), v(*x)),
            Op::Guarded { mask, op } => format!("[layers 0x{mask:x}] {}", self.op_text(op)),
            Op::Slice { out, x, offset, n } => format!("{} = slice {} [{offset}..{}]", v(*out), v(*x), offset + n),
            Op::SplitHeads { a, b, x, heads, d } => format!("{}, {} = split_heads {} heads={heads} d={d}", v(*a), v(*b), v(*x)),
            Op::SigmoidMul { x, gate } => format!("{} *= sigmoid {}", v(*x), v(*gate)),
            Op::SsmConv { out, x, w: wt } => format!("{} = ssm_conv {} {}", v(*out), v(*x), w(wt)),
            Op::DeltaNet { out, qkv, z, beta, alpha, a, dt, norm } => format!(
                "{} = delta_net {} z={} beta={} alpha={} {} {} {}",
                v(*out), v(*qkv), v(*z), v(*beta), v(*alpha), w(a), w(dt), w(norm)
            ),
        }
    }
}

impl fmt::Display for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.dump())
    }
}
