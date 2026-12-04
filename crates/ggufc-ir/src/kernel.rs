//! Kernel IR: a flat list of kernel calls per section (prologue, layer body, head),
//! buffers in typed arenas, packed weights with byte offsets.
//!
//! `lower` picks a kernel for every op from the table in `kernel_for` (missing entry:
//! hard error naming the gap) and inserts the Q8_0 quantization of activations, shared
//! between consecutive linears that read the same value. `plan_memory` assigns arena
//! offsets by liveness; `plan_weights` assigns weight offsets. Everything the C emitter
//! prints is decided here.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use ggufc_gguf::GgmlType;

use crate::model::{Consts, HParams, KvPlan, Model, Op, RopeKind, ValueId, WRef};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Generic,
    /// aarch64 NEON + dotprod; i8mm is used when the compiler flags enable it.
    Neon,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LowerCfg {
    pub isa: Isa,
    /// Cores that share every matmul (static row ranges, `plan_cores`).
    pub cores: u32,
    /// Tokens per prefill chunk.
    pub ubatch: u32,
    /// Byte alignment of weight planes and arena buffers.
    pub align: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Elem {
    F32,
    I8,
    U16,
}

impl Elem {
    pub fn bytes(self) -> u64 {
        match self {
            Elem::F32 => 4,
            Elem::I8 => 1,
            Elem::U16 => 2,
        }
    }
    pub fn c_type(self) -> &'static str {
        match self {
            Elem::F32 => "float",
            Elem::I8 => "int8_t",
            Elem::U16 => "uint16_t",
        }
    }
    pub const ALL: [Elem; 3] = [Elem::F32, Elem::I8, Elem::U16];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BufId(pub u32);

#[derive(Debug, Clone, PartialEq)]
pub struct Buf {
    pub name: String,
    pub elem: Elem,
    pub rows: u32,
    pub width: u32,
    /// Element offset in the arena of `elem`; set by `plan_memory`.
    pub offset: Option<u64>,
}

impl Buf {
    pub fn elems(&self) -> u64 {
        u64::from(self.rows) * u64::from(self.width)
    }
}

/// Which row of an activation buffer a per token call uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Row {
    /// Row b of the chunk (inside the per token loop).
    Token,
    /// Row 0.
    First,
    /// Row r selected by the caller of the head.
    Sel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Plane {
    /// f32 values
    F,
    /// int8 quants of a Q8_0 matrix, [rows][cols]
    Q,
    /// fp16 scales of a Q8_0 matrix, [rows][cols / 32]
    D,
    /// GGUF blocks as stored, rows contiguous (Q5_0, Q4_K, Q6_K: exact mode)
    B,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Arg {
    Buf(BufId, Row),
    /// Base of a buffer, for kernels that take the whole chunk.
    BufAll(BufId),
    W { key: String, plane: Plane, layer: bool },
    Int(i64),
    Float(f32),
    /// Tokens in the chunk.
    Nb,
    /// tok[b]
    Tok,
    /// p0 + b + 1: positions visible to token b.
    NPos,
    RopeCos,
    RopeSin,
    KCacheLayer,
    VCacheLayer,
    KCacheRow,
    VCacheRow,
    Att,
    /// The caller's logits buffer.
    Logits,
    /// The caller's hidden state buffer (m_hidden).
    Hidden,
    /// Row b of the caller's input embeddings (m_eval_embd): embd + b * dim.
    Embd,
    /// Row b of the caller's output rows (m_embed_dump, test builds): out + b * dim.
    Out,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub kernel: &'static str,
    /// Run once per token of the chunk (b = 0 .. nb-1), else once.
    pub per_token: bool,
    pub args: Vec<Arg>,
    /// Shared by all cores, each on its own rows (`plan_cores`); otherwise core 0 runs it.
    pub split: Option<Split>,
    /// Runs only in the layers whose bit is set (a tensor whose type differs between
    /// layers lowers to one call per type); None: every layer.
    pub layers: Option<u64>,
}

/// Static row ranges of a matmul: core i computes rows cuts[i] .. cuts[i + 1]. Every
/// cut is a multiple of 4 rows (the SIMD kernels' row block), so the result is bit
/// identical to one call over all rows.
#[derive(Debug, Clone, PartialEq)]
pub struct Split {
    pub cuts: Vec<u32>,
    /// (argument index, elements per row): pointers advanced by the first row.
    pub shift: Vec<(usize, u64)>,
    /// Index of the row count argument (becomes the range length).
    pub rows_arg: usize,
}

/// Bytes of the C `m_sync` block in `m_ctx` of a multicore model.
pub const SYNC_BYTES: u64 = 56;

/// Activation formats of the quantized matmuls: Q8_0 (32 per block, fp16 scale) for Q8_0
/// and Q5_0 weights, Q8_K (256 per block, f32 scale, int16 sums of 16) for K-quants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ActFmt {
    Q8_0,
    Q8K,
}

pub fn act_fmt(ty: GgmlType) -> Option<ActFmt> {
    match ty {
        GgmlType::Q8_0 | GgmlType::Q5_0 => Some(ActFmt::Q8_0),
        GgmlType::Q4K | GgmlType::Q6K => Some(ActFmt::Q8K),
        _ => None,
    }
}

const QK_K: u64 = 256;

/// The barrier between dependent kernels of a multicore model.
pub const BARRIER: &str = "k_barrier";

#[derive(Debug, Clone, PartialEq)]
pub struct PlaneSlot {
    pub plane: Plane,
    pub bytes: u64,
    /// Byte offset in weights.bin; set by `plan_weights`.
    pub offset: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PackedWeight {
    pub key: String,
    pub layer: Option<u32>,
    pub src: String,
    pub ty: GgmlType,
    pub dims: Vec<u64>,
    pub planes: Vec<PlaneSlot>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct KernelIr {
    pub hp: HParams,
    pub consts: Consts,
    pub kv: KvPlan,
    pub cfg: LowerCfg,
    pub weights: Vec<PackedWeight>,
    pub bufs: Vec<Buf>,
    /// Elements per arena (F32, I8, U16); set by `plan_memory`.
    pub arena: BTreeMap<Elem, u64>,
    pub weights_bytes: Option<u64>,
    /// weights.bin is too large to link (`LINK_LIMIT`): the hosted build maps the file at
    /// run time instead (M_WEIGHTS_EXTERNAL); set by `plan_weights`.
    pub weights_external: bool,
    /// Byte offsets of the folded RoPE cos and sin tables in weights.bin (they are
    /// data like the weights, so they stay out of the code); set by `plan_weights`.
    pub rope_offsets: Option<(u64, u64)>,
    /// Tokenizer tables and chat pieces (`add_tokenizer`).
    pub tok: Option<crate::tok::TokIr>,
    /// Byte offsets of the tokenizer tables in weights.bin, by table name; set by `plan_weights`.
    pub tok_offsets: Vec<(&'static str, u64)>,
    /// Speech decoder (`add_voice`); its weights and tables go into weights.bin after the
    /// tokenizer's.
    pub voice: Option<crate::voc::VocIr>,
    /// Audio encoder of a speech recognizer (`add_hear`); its weights and tables go into
    /// weights.bin after the voice decoder's.
    pub hear: Option<crate::hear::HearIr>,
    pub prologue: Vec<Call>,
    pub layer: Vec<Call>,
    pub head: Vec<Call>,
    /// m_hidden: the head's calls before the logits matmul, on row r, with the final
    /// value written to the caller's buffer (Arg::Hidden). Reads only the residual
    /// stream (live across sections), so memory planning does not see it. Single core.
    pub hidden: Vec<Call>,
    /// Replaces the prologue when the caller passes input embeddings (m_eval_embd): a
    /// copy of each row into the residual stream.
    pub embd_in: Vec<Call>,
    /// The prologue with its output (the residual) redirected to the caller's rows:
    /// token embeddings for tests of m_eval_embd (m_embed_dump, LOGITS_DUMP builds).
    pub embed_out: Vec<Call>,
}

const QBLK: u64 = 32;
/// K_Q8_MAX_BLOCKS * 32 in runtime/kernels/neon.c (scale buffers on the stack).
pub const NEON_Q8_MAX_COLS: u64 = 8192;

/// Kernel table: (op, weight type, ISA) -> kernel. Anything not listed is a hard error.
pub fn kernel_for(op: &str, ty: Option<GgmlType>, isa: Isa, head_dim: u32) -> Result<&'static str, String> {
    use GgmlType as T;
    use Isa::*;
    let k = match (op, ty, isa) {
        ("embed", Some(T::F32), _) => "k_embed_f32",
        ("embed", Some(T::Q8_0), _) => "k_embed_q8_0",
        ("embed", Some(T::Q5_0), _) => "k_embed_q5_0",
        ("embed", Some(T::Q4K), _) => "k_embed_q4_K",
        ("embed", Some(T::Q6K), _) => "k_embed_q6_K",
        ("rmsnorm", _, _) => "k_rmsnorm_generic",
        ("headnorm", _, _) => "k_headnorm_generic",
        ("matmul", Some(T::F32), Generic) => "k_matmul_f32_generic",
        ("matmul", Some(T::F32), Neon) => "k_matmul_f32_neon",
        ("matmul", Some(T::Q8_0), Generic) => "k_matmul_q8_0_generic",
        ("matmul", Some(T::Q8_0), Neon) => "k_matmul_q8_0_auto",
        ("matmul", Some(T::Q5_0), Generic) => "k_matmul_q5_0_generic",
        ("matmul", Some(T::Q5_0), Neon) => "k_matmul_q5_0_neon",
        ("matmul", Some(T::Q4K), Generic) => "k_matmul_q4_K_generic",
        ("matmul", Some(T::Q4K), Neon) => "k_matmul_q4_K_neon",
        ("matmul", Some(T::Q6K), Generic) => "k_matmul_q6_K_generic",
        ("matmul", Some(T::Q6K), Neon) => "k_matmul_q6_K_neon",
        ("quantize_q8_K", _, _) => "k_quantize_q8_K_generic", /* ggml uses its reference on ARM too */
        ("quantize_q8_0", _, Generic) => "k_quantize_q8_0_generic",
        ("quantize_q8_0", _, Neon) => "k_quantize_q8_0_neon",
        ("add", _, Generic) => "k_add_generic",
        ("add", _, Neon) => "k_add_neon",
        ("swiglu", _, Generic) => "k_swiglu_generic",
        ("swiglu", _, Neon) => "k_swiglu_neon",
        ("rope_norm", _, _) => "k_rope_norm_generic",
        ("rope_neox", _, _) => "k_rope_neox_generic",
        ("copy", _, _) => "k_copy_f32",
        ("attention", _, Neon) if head_dim == 64 => "k_attn64_neon",
        ("attention", _, _) => "k_attn_generic",
        _ => {
            return Err(format!(
                "no kernel for op '{op}' with weight type {} on ISA {isa:?}",
                ty.map(|t| t.name()).unwrap_or("-")
            ));
        }
    };
    Ok(k)
}

fn planes_for(ty: GgmlType, dims: &[u64], src: &str) -> Result<Vec<PlaneSlot>, String> {
    let n: u64 = dims.iter().product();
    let slot = |plane, bytes| PlaneSlot { plane, bytes, offset: None };
    match ty {
        GgmlType::F32 => Ok(vec![slot(Plane::F, n * 4)]),
        GgmlType::Q8_0 => Ok(vec![slot(Plane::Q, n), slot(Plane::D, n / QBLK * 2)]),
        GgmlType::Q5_0 | GgmlType::Q4K | GgmlType::Q6K => Ok(vec![slot(Plane::B, n / ty.block_elems() * ty.block_bytes())]),
        other => Err(format!("tensor '{src}': weight type {other} has no packed layout yet")),
    }
}

struct Lowering<'a> {
    m: &'a Model,
    cfg: &'a LowerCfg,
    bufs: Vec<Buf>,
    val_buf: BTreeMap<ValueId, BufId>,
    /// (value, activation format) -> its current quantization: buffers (q, d, block sums
    /// for Q8_K) and the layers it is computed in (None: all)
    quant: BTreeMap<(ValueId, ActFmt), (Vec<BufId>, Option<u64>)>,
    att: BufId,
}

impl Lowering<'_> {
    fn add_buf(&mut self, name: String, elem: Elem, rows: u32, width: u32) -> BufId {
        self.bufs.push(Buf { name, elem, rows, width, offset: None });
        BufId(self.bufs.len() as u32 - 1)
    }

    fn weight_ty(&self, r: &WRef) -> Result<GgmlType, String> {
        self.m.weight0(r).map(|w| w.ty).ok_or_else(|| format!("weight '{}' missing", r.key()))
    }

    /// Distinct types of a weight in order of first use, each with the mask of the layers
    /// that have it (None when the weight is global or has one type in every layer).
    fn layer_types(&self, r: &WRef) -> Result<Vec<(GgmlType, Option<u64>)>, String> {
        let WRef::Layer(_) = r else { return Ok(vec![(self.weight_ty(r)?, None)]) };
        let n = self.m.hp.n_layer;
        let tys: Vec<GgmlType> = (0..n)
            .map(|l| self.m.weight(r, l).map(|w| w.ty).ok_or_else(|| format!("weight '{}' missing in layer {l}", r.key())))
            .collect::<Result<_, _>>()?;
        if tys.iter().all(|t| *t == tys[0]) {
            return Ok(vec![(tys[0], None)]);
        }
        if n > 64 {
            return Err(format!("weight '{}' changes type between layers in a model of {n} layers (supported: up to 64)", r.key()));
        }
        let mut out: Vec<(GgmlType, Option<u64>)> = vec![];
        for (l, ty) in tys.into_iter().enumerate() {
            match out.iter_mut().find(|(t, _)| *t == ty) {
                Some((_, Some(m))) => *m |= 1 << l,
                _ => out.push((ty, Some(1 << l))),
            }
        }
        Ok(out)
    }

    fn w(r: &WRef, plane: Plane) -> Arg {
        Arg::W { key: r.key().to_owned(), plane, layer: matches!(r, WRef::Layer(_)) }
    }

    /// Lowers one section. In the head, the residual is read at row Sel and the
    /// chunk size is 1.
    fn section(&mut self, ops: &[Op], head: bool) -> Result<Vec<Call>, String> {
        let isa = self.cfg.isa;
        let hp = &self.m.hp;
        let mut calls = vec![];
        let row = |s: &Self, v: ValueId| -> Arg {
            let b = s.val_buf[&v];
            if !head {
                Arg::Buf(b, Row::Token)
            } else if v == s.m.residual {
                Arg::Buf(b, Row::Sel)
            } else {
                Arg::Buf(b, Row::First)
            }
        };
        let nb = if head { Arg::Int(1) } else { Arg::Nb };
        for op in ops {
            // a value written by this op invalidates its quantization
            for v in op.writes() {
                self.quant.retain(|(x, _), _| *x != v);
            }
            match op {
                Op::Embed { out, table } => {
                    let ty = self.weight_ty(table)?;
                    let k = kernel_for("embed", Some(ty), isa, hp.head_dim)?;
                    let mut args = vec![row(self, *out)];
                    match ty {
                        GgmlType::F32 => args.push(Self::w(table, Plane::F)),
                        GgmlType::Q8_0 => args.extend([Self::w(table, Plane::Q), Self::w(table, Plane::D)]),
                        _ => args.push(Self::w(table, Plane::B)),
                    }
                    args.extend([Arg::Tok, Arg::Int(hp.dim.into())]);
                    calls.push(Call { split: None, layers: None, kernel: k, per_token: true, args });
                }
                Op::RmsNorm { out, x, w } => {
                    let n = self.m.value(*x).width;
                    calls.push(Call {
                        split: None, layers: None,
                        kernel: kernel_for("rmsnorm", None, isa, hp.head_dim)?,
                        per_token: !head,
                        args: vec![row(self, *out), row(self, *x), Self::w(w, Plane::F), Arg::Int(n.into()), Arg::Float(hp.norm_eps)],
                    });
                }
                Op::Linear { out, x, w, bias } => {
                    let wt = self.m.weight0(w).ok_or_else(|| format!("weight '{}' missing", w.key()))?;
                    let (cols, rows) = (wt.dims[0], wt.dims[1]);
                    let out_arg = if *out == self.m.logits { Arg::Logits } else { Arg::BufAll(self.val_buf[out]) };
                    let types = self.layer_types(w)?;
                    // activation quantizations this op needs, each over the union of its layers
                    for fmt in [ActFmt::Q8_0, ActFmt::Q8K] {
                        let masks: Vec<Option<u64>> = types.iter().filter(|(t, _)| act_fmt(*t) == Some(fmt)).map(|(_, m)| *m).collect();
                        if masks.is_empty() {
                            continue;
                        }
                        // union of the layers; None when it is every layer (masks exist only for <= 64 layers)
                        let all = if hp.n_layer >= 64 { u64::MAX } else { (1u64 << hp.n_layer) - 1 };
                        let need = masks.iter().try_fold(0u64, |a, m| m.map(|m| a | m)).filter(|m| *m != all);
                        if let Some((_, have)) = self.quant.get(&(*x, fmt))
                            && (have.is_none() || need.is_some_and(|n| n & !have.unwrap() == 0))
                        {
                            continue;
                        }
                        let name = self.m.value(*x).name.clone();
                        let r = if head { 1 } else { self.cfg.ubatch };
                        let qrow = if head { Row::First } else { Row::Token };
                        let (bufs, kernel, mut args) = match fmt {
                            ActFmt::Q8_0 => {
                                let q = self.add_buf(format!("{name}_q8"), Elem::I8, r, cols as u32);
                                let d = self.add_buf(format!("{name}_q8d"), Elem::U16, r, (cols / QBLK) as u32);
                                (vec![q, d], kernel_for("quantize_q8_0", None, isa, hp.head_dim)?, vec![Arg::Buf(q, qrow), Arg::Buf(d, qrow)])
                            }
                            ActFmt::Q8K => {
                                let q = self.add_buf(format!("{name}_q8k"), Elem::I8, r, cols as u32);
                                let d = self.add_buf(format!("{name}_q8kd"), Elem::F32, r, (cols / QK_K) as u32);
                                let bs = self.add_buf(format!("{name}_q8ks"), Elem::U16, r, (cols / 16) as u32);
                                (vec![q, d, bs], kernel_for("quantize_q8_K", None, isa, hp.head_dim)?, vec![Arg::Buf(q, qrow), Arg::Buf(d, qrow), Arg::Buf(bs, qrow)])
                            }
                        };
                        args.extend([row(self, *x), Arg::Int(cols as i64)]);
                        calls.push(Call { split: None, layers: need, kernel, per_token: !head, args });
                        self.quant.insert((*x, fmt), (bufs, need));
                    }
                    for (ty, mask) in &types {
                        let kernel = kernel_for("matmul", Some(*ty), isa, hp.head_dim)?;
                        let dims = [Arg::Int(rows as i64), Arg::Int(cols as i64), Arg::Int(rows as i64) /* output stride */];
                        let args: Vec<Arg> = match ty {
                            GgmlType::F32 => {
                                let x_arg = if head && *x == self.m.residual { row(self, *x) } else { Arg::BufAll(self.val_buf[x]) };
                                [out_arg.clone(), Self::w(w, Plane::F), x_arg, nb.clone()].into_iter().chain(dims).collect()
                            }
                            _ => {
                                if matches!(ty, GgmlType::Q8_0 | GgmlType::Q5_0) && isa == Isa::Neon && cols > NEON_Q8_MAX_COLS {
                                    return Err(format!(
                                        "{}: the NEON {ty} matmul supports rows up to {NEON_Q8_MAX_COLS} columns, this one has {cols}",
                                        self.m.op_text(op)
                                    ));
                                }
                                let fmt = act_fmt(*ty).ok_or_else(|| format!("{}: no linear kernel for {ty}", self.m.op_text(op)))?;
                                let xq: Vec<Arg> = self.quant[&(*x, fmt)].0.iter().map(|b| Arg::BufAll(*b)).collect();
                                let wargs = if *ty == GgmlType::Q8_0 { vec![Self::w(w, Plane::Q), Self::w(w, Plane::D)] } else { vec![Self::w(w, Plane::B)] };
                                // q6_K and q5_0 take no block sums
                                let xq = if matches!(ty, GgmlType::Q6K) { xq[..2].to_vec() } else { xq };
                                std::iter::once(out_arg.clone()).chain(wargs).chain(xq).chain([nb.clone()]).chain(dims).collect()
                            }
                        };
                        calls.push(Call { split: None, layers: *mask, kernel, per_token: false, args });
                    }
                    if let Some(b) = bias {
                        if *out == self.m.logits {
                            return Err("a bias on the output head is not supported".into());
                        }
                        calls.push(Call {
                            split: None, layers: None,
                            kernel: kernel_for("add", None, isa, hp.head_dim)?,
                            per_token: !head,
                            args: vec![row(self, *out), Self::w(b, Plane::F), Arg::Int(rows as i64)],
                        });
                    }
                }
                Op::HeadNorm { x, heads, w } => {
                    calls.push(Call {
                        split: None, layers: None,
                        kernel: kernel_for("headnorm", None, isa, hp.head_dim)?,
                        per_token: true,
                        args: vec![row(self, *x), Self::w(w, Plane::F), Arg::Int((*heads).into()), Arg::Int(hp.head_dim.into()), Arg::Float(hp.norm_eps)],
                    });
                }
                Op::Rope { x, heads } => {
                    let k = match hp.rope_kind {
                        RopeKind::Norm => "rope_norm",
                        RopeKind::Neox => "rope_neox",
                    };
                    calls.push(Call {
                        split: None, layers: None,
                        kernel: kernel_for(k, None, isa, hp.head_dim)?,
                        per_token: true,
                        args: vec![row(self, *x), Arg::RopeCos, Arg::RopeSin, Arg::Int((*heads).into()), Arg::Int(hp.head_dim.into())],
                    });
                }
                Op::KvStore { k, v } => {
                    let n = Arg::Int((hp.n_kv_head * hp.head_dim).into());
                    let copy = kernel_for("copy", None, isa, hp.head_dim)?;
                    calls.push(Call { split: None, layers: None, kernel: copy, per_token: true, args: vec![Arg::KCacheRow, row(self, *k), n.clone()] });
                    calls.push(Call { split: None, layers: None, kernel: copy, per_token: true, args: vec![Arg::VCacheRow, row(self, *v), n] });
                }
                Op::Attention { out, q } => {
                    let k = kernel_for("attention", None, isa, hp.head_dim)?;
                    let mut args = vec![row(self, *out), row(self, *q), Arg::KCacheLayer, Arg::VCacheLayer, Arg::Buf(self.att, Row::First), Arg::NPos];
                    args.extend([Arg::Int(hp.n_head.into()), Arg::Int(hp.n_kv_head.into())]);
                    if k == "k_attn_generic" {
                        args.push(Arg::Int(hp.head_dim.into()));
                    }
                    let scale = self.m.consts.as_ref().ok_or("lower: run fold_constants first")?.attn_scale;
                    args.extend([Arg::Int((hp.n_kv_head * hp.head_dim).into()), Arg::Float(scale)]);
                    calls.push(Call { split: None, layers: None, kernel: k, per_token: true, args });
                }
                Op::SwiGlu { gate, up } => {
                    let n = self.m.value(*gate).width;
                    calls.push(Call {
                        split: None, layers: None,
                        kernel: kernel_for("swiglu", None, isa, hp.head_dim)?,
                        per_token: !head,
                        args: vec![row(self, *gate), row(self, *up), Arg::Int(n.into())],
                    });
                }
                Op::Add { acc, x } => {
                    let n = self.m.value(*acc).width;
                    calls.push(Call {
                        split: None, layers: None,
                        kernel: kernel_for("add", None, isa, hp.head_dim)?,
                        per_token: !head,
                        args: vec![row(self, *acc), row(self, *x), Arg::Int(n.into())],
                    });
                }
            }
        }
        // quantizations do not survive the end of a section (the layer body loops)
        self.quant.clear();
        Ok(calls)
    }
}

/// Model IR (after all Model passes) -> Kernel IR, before memory and weight planning.
pub fn lower(m: &Model, cfg: &LowerCfg) -> Result<KernelIr, String> {
    let consts = m.consts.clone().ok_or("lower: run fold_constants first")?;
    let kv = m.kv.clone().ok_or("lower: run plan_kv_cache first")?;
    if cfg.ubatch == 0 || !cfg.align.is_power_of_two() || cfg.align < 4 {
        return Err(format!("lower: bad ubatch {} or align {}", cfg.ubatch, cfg.align));
    }
    for w in &m.weights {
        let blk = w.ty.block_elems();
        if w.ty != GgmlType::F32 && w.dims[0] % blk != 0 {
            return Err(format!("tensor '{}': row length {} is not a multiple of {blk} ({})", w.src, w.dims[0], w.ty));
        }
    }
    let mut lw = Lowering { m, cfg, bufs: vec![], val_buf: BTreeMap::new(), quant: BTreeMap::new(), att: BufId(0) };
    let head_written: BTreeSet<ValueId> = m.head.iter().flat_map(Op::writes).collect();
    for (i, v) in m.values.iter().enumerate() {
        let id = ValueId(i as u32);
        if id == m.logits {
            continue;
        }
        let rows = if head_written.contains(&id) && id != m.residual { 1 } else { cfg.ubatch };
        let b = lw.add_buf(v.name.clone(), Elem::F32, rows, v.width);
        lw.val_buf.insert(id, b);
    }
    lw.att = lw.add_buf("att".into(), Elem::F32, 1, m.hp.ctx);
    let prologue = lw.section(&m.prologue, false)?;
    let layer = lw.section(&m.layer, false)?;
    let head = lw.section(&m.head, true)?;
    let hidden = hidden_calls(&mut lw, m)?;
    let (embd_in, embed_out) = embd_calls(&lw, m, &prologue)?;

    let mut weights = vec![];
    for w in &m.weights {
        weights.push(PackedWeight {
            key: w.key.clone(),
            layer: w.layer,
            src: w.src.clone(),
            ty: w.ty,
            dims: w.dims.clone(),
            planes: planes_for(w.ty, &w.dims, &w.src)?,
        });
    }
    Ok(KernelIr {
        hp: m.hp.clone(),
        consts,
        kv,
        cfg: cfg.clone(),
        weights,
        bufs: lw.bufs,
        arena: BTreeMap::new(),
        weights_bytes: None,
        weights_external: false,
        rope_offsets: None,
        tok: None,
        tok_offsets: vec![],
        voice: None,
        hear: None,
        prologue,
        layer,
        head,
        hidden,
        embd_in,
        embed_out,
    })
}

/// The prologue turns token ids into the residual stream and writes nothing else (else
/// input embeddings could not replace it): `embd_in` copies the caller's rows there
/// instead, `embed_out` is the prologue writing to the caller's rows.
fn embd_calls(lw: &Lowering, m: &Model, prologue: &[Call]) -> Result<(Vec<Call>, Vec<Call>), String> {
    let resid = lw.val_buf[&m.residual];
    let mut out = prologue.to_vec();
    for c in &mut out {
        for a in &mut c.args {
            match a {
                Arg::Buf(b, Row::Token) if *b == resid => *a = Arg::Out,
                Arg::Buf(..) | Arg::BufAll(_) => return Err("lower: the prologue writes buffers besides the residual; input embeddings not supported".into()),
                _ => {}
            }
        }
        if !c.per_token {
            return Err("lower: the prologue has a call that is not per token; input embeddings not supported".into());
        }
    }
    let copy = Call { kernel: "k_copy_f32", per_token: true, args: vec![Arg::Buf(resid, Row::Token), Arg::Embd, Arg::Int(i64::from(m.hp.dim))], split: None, layers: None };
    Ok((vec![copy], out))
}

/// The head's ops before the one that writes the logits, lowered like the head, with
/// the value the logits matmul reads redirected to Arg::Hidden.
fn hidden_calls(lw: &mut Lowering, m: &Model) -> Result<Vec<Call>, String> {
    let at = m.head.iter().position(|o| o.writes().contains(&m.logits)).ok_or("lower: no head op writes the logits")?;
    let Op::Linear { x: hv, .. } = &m.head[at] else { return Err("lower: the logits come from an op other than a linear".into()) };
    if !m.head[..at].iter().any(|o| o.writes().contains(hv)) {
        return Err("lower: the head writes no hidden state before the logits".into());
    }
    let hb = lw.val_buf[hv];
    let mut calls = lw.section(&m.head[..at], true)?;
    for c in &mut calls {
        for a in &mut c.args {
            match a {
                Arg::Buf(b, Row::First) if *b == hb => *a = Arg::Hidden,
                Arg::Buf(b, _) | Arg::BufAll(b) if *b != lw.val_buf[&m.residual] => {
                    return Err(format!("lower: the hidden state needs buffer '{}' besides the residual; not supported", lw.bufs[b.0 as usize].name));
                }
                _ => {}
            }
        }
    }
    Ok(calls)
}

fn bufs_of(c: &Call) -> impl Iterator<Item = BufId> + '_ {
    c.args.iter().filter_map(|a| match a {
        Arg::Buf(b, _) | Arg::BufAll(b) => Some(*b),
        _ => None,
    })
}

/// Arena offsets by liveness over the schedule prologue, layer body, head. A buffer is
/// live from its first to its last use; buffers live at the same call never overlap
/// (so a kernel's output never aliases its inputs). The residual stream and every buffer
/// used in more than one section stay live across sections. Greedy, largest first.
pub fn plan_memory(mut k: KernelIr) -> Result<KernelIr, String> {
    let n = k.bufs.len();
    let mut first = vec![usize::MAX; n];
    let mut last = vec![0usize; n];
    let sections = [&k.prologue, &k.layer, &k.head];
    let mut t = 0usize;
    let mut sect_of: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for (s, calls) in sections.iter().enumerate() {
        for c in calls.iter() {
            for b in bufs_of(c) {
                let i = b.0 as usize;
                first[i] = first[i].min(t);
                last[i] = last[i].max(t);
                sect_of[i].insert(s);
            }
            t += 1;
        }
    }
    let end = t;
    for i in 0..n {
        if sect_of[i].len() > 1 {
            // carried across sections (residual): live for the whole schedule
            first[i] = 0;
            last[i] = end;
        }
    }
    let align_elems = |e: Elem| (u64::from(k.cfg.align) / e.bytes()).max(1);
    let mut order: Vec<usize> = (0..n).filter(|&i| first[i] != usize::MAX).collect();
    order.sort_by(|&a, &b| {
        let ba = k.bufs[a].elems() * k.bufs[a].elem.bytes();
        let bb = k.bufs[b].elems() * k.bufs[b].elem.bytes();
        bb.cmp(&ba).then(a.cmp(&b))
    });
    let mut placed: Vec<usize> = vec![];
    for &i in &order {
        let e = k.bufs[i].elem;
        let size = k.bufs[i].elems();
        let al = align_elems(e);
        let mut busy: Vec<(u64, u64)> = placed
            .iter()
            .filter(|&&j| k.bufs[j].elem == e && first[j] <= last[i] && first[i] <= last[j])
            .map(|&j| {
                let o = k.bufs[j].offset.unwrap();
                (o, o + k.bufs[j].elems())
            })
            .collect();
        busy.sort();
        let mut off = 0u64;
        for (s, en) in busy {
            if off + size <= s {
                break;
            }
            off = off.max(en.div_ceil(al) * al);
        }
        k.bufs[i].offset = Some(off);
        placed.push(i);
    }
    k.arena.clear();
    for e in Elem::ALL {
        let top = k.bufs.iter().filter(|b| b.elem == e && b.offset.is_some()).map(|b| b.offset.unwrap() + b.elems()).max().unwrap_or(0);
        k.arena.insert(e, top);
    }
    Ok(k)
}

/// Arena memory: (arena, first element, end element).
type Mem = (Elem, u64, u64);

/// Memory a call argument touches: (arena, element range), or None for memory outside
/// the arena (weights, caches, the caller's logits, scalars).
fn arg_mem(k: &KernelIr, a: &Arg) -> Option<(Elem, u64, u64)> {
    let b = match a {
        Arg::Buf(b, _) | Arg::BufAll(b) => &k.bufs[b.0 as usize],
        _ => return None,
    };
    let off = b.offset?;
    Some((b.elem, off, off + u64::from(b.rows) * u64::from(b.width)))
}

fn overlaps(a: &[(Elem, u64, u64)], b: &[(Elem, u64, u64)]) -> bool {
    a.iter().any(|x| b.iter().any(|y| x.0 == y.0 && x.1 < y.2 && y.1 < x.2))
}

/// Argument layout of a matmul kernel: (index of rows, index of cols, per weight plane
/// argument from index 1 on: its elements per row as a function of cols).
type RowSize = fn(u64) -> u64;
fn matmul_layout(kernel: &str) -> Result<(usize, usize, &'static [RowSize]), String> {
    const F32: &[RowSize] = &[|c| c];
    const Q8_0: &[RowSize] = &[|c| c, |c| c / 32];
    const Q5_0: &[RowSize] = &[|c| c / 32 * 22];
    const Q4_K: &[RowSize] = &[|c| c / 256 * 144];
    const Q6_K: &[RowSize] = &[|c| c / 256 * 210];
    let p = kernel.strip_prefix("k_matmul_").ok_or_else(|| format!("plan_cores: {kernel} is not a matmul"))?;
    Ok(match p.rsplit_once('_').map(|(t, _)| t).unwrap_or(p) {
        "f32" => (4, 5, F32),   // out, w, x, nb, rows, cols, ostride
        "q8_0" => (6, 7, Q8_0), // out, wq, wd, xq, xd, nb, rows, cols, ostride
        "q5_0" => (5, 6, Q5_0), // out, wb, xq, xd, nb, rows, cols, ostride
        "q4_K" => (6, 7, Q4_K), // out, wb, xq, xd, xs, nb, rows, cols, ostride
        "q6_K" => (5, 6, Q6_K), // out, wb, xq, xd, nb, rows, cols, ostride
        _ => return Err(format!("plan_cores: no argument layout for {kernel}")),
    })
}

/// Row cuts of `rows` over `cores`, multiples of 4 (the last is `rows`).
pub fn row_cuts(rows: u32, cores: u32) -> Vec<u32> {
    let mut cuts: Vec<u32> = (0..cores).map(|i| ((u64::from(rows) * u64::from(i) / u64::from(cores)) as u32) & !3).collect();
    cuts.push(rows);
    cuts
}

/// Multicore plan: every matmul is shared by all cores on static row ranges, every other
/// kernel runs on core 0, and barriers separate what depends on what. A barrier goes
/// between serial and shared work (both ways), and inside a run of shared matmuls
/// whenever a call touches arena memory that an earlier call of the run writes, or
/// writes memory that it reads (the memory planner reuses space, so overlap is checked
/// on offsets, not names). A list that ends in shared work ends with a barrier. With one
/// core the IR is unchanged.
pub fn plan_cores(mut k: KernelIr) -> Result<KernelIr, String> {
    let cores = k.cfg.cores;
    if cores <= 1 {
        return Ok(k);
    }
    if k.bufs.iter().any(|b| b.offset.is_none()) {
        return Err("plan_cores: run plan_memory first".into());
    }
    let barrier = || Call { kernel: BARRIER, per_token: false, args: vec![], split: None, layers: None };
    let plan = |k: &KernelIr, calls: &[Call]| -> Result<Vec<Call>, String> {
        let mut out = Vec::with_capacity(calls.len() * 2);
        let mut in_shared = false;
        let (mut reads, mut writes): (Vec<Mem>, Vec<Mem>) = (vec![], vec![]);
        for c in calls {
            let shared = c.kernel.starts_with("k_matmul_");
            let mut c = c.clone();
            if shared {
                let (rows_arg, cols_arg, wplanes) = matmul_layout(c.kernel)?;
                let int = |i: usize| match c.args.get(i) {
                    Some(Arg::Int(v)) if *v > 0 => Ok(*v as u64),
                    _ => Err(format!("plan_cores: {} has no row/column count at argument {i}", c.kernel)),
                };
                let (rows, cols) = (int(rows_arg)?, int(cols_arg)?);
                // the output moves by one element per row, each weight plane by its row size
                let shift: Vec<(usize, u64)> = std::iter::once((0, 1)).chain(wplanes.iter().enumerate().map(|(i, f)| (1 + i, f(cols)))).collect();
                let r: Vec<_> = c.args.iter().enumerate().filter(|(i, _)| *i != 0).filter_map(|(_, a)| arg_mem(k, a)).collect();
                let w: Vec<_> = arg_mem(k, &c.args[0]).into_iter().collect();
                if !in_shared || overlaps(&r, &writes) || overlaps(&w, &writes) || overlaps(&w, &reads) {
                    out.push(barrier());
                    reads.clear();
                    writes.clear();
                }
                reads.extend(r);
                writes.extend(w);
                c.split = Some(Split { cuts: row_cuts(rows as u32, cores), shift, rows_arg });
                in_shared = true;
            } else if in_shared {
                out.push(barrier());
                reads.clear();
                writes.clear();
                in_shared = false;
            }
            out.push(c);
        }
        if in_shared {
            out.push(barrier());
        }
        Ok(out)
    };
    k.prologue = plan(&k, &k.prologue)?;
    k.layer = plan(&k, &k.layer)?;
    k.head = plan(&k, &k.head)?;
    Ok(k)
}

/// Byte offsets of every weight plane in weights.bin, in Kernel IR order, each aligned.
pub fn plan_weights(mut k: KernelIr) -> Result<KernelIr, String> {
    let al = u64::from(k.cfg.align);
    let mut off = 0u64;
    for w in &mut k.weights {
        for p in &mut w.planes {
            off = off.div_ceil(al) * al;
            p.offset = Some(off);
            off += p.bytes;
        }
    }
    let table = k.consts.rope_cos.len() as u64 * 4;
    let cos = off.div_ceil(al) * al;
    let sin = (cos + table).div_ceil(al) * al;
    k.rope_offsets = Some((cos, sin));
    off = sin + table;
    k.tok_offsets.clear();
    if let Some(t) = &k.tok {
        for (name, data) in t.blobs() {
            off = off.div_ceil(al) * al;
            k.tok_offsets.push((name, off));
            off += data.len() as u64;
        }
    }
    if let Some(v) = &mut k.voice {
        for w in &mut v.weights {
            off = off.div_ceil(al) * al;
            w.plane.offset = Some(off);
            off += w.plane.bytes;
        }
        let table = u64::from(v.hp.n_fft) * 4;
        let hann = off.div_ceil(al) * al;
        let cos = (hann + table).div_ceil(al) * al;
        let sin = (cos + table).div_ceil(al) * al;
        v.table_offsets = Some((hann, cos, sin));
        off = sin + table;
    }
    if let Some(h) = &mut k.hear {
        for w in &mut h.weights {
            for p in &mut w.planes {
                off = off.div_ceil(al) * al;
                p.offset = Some(off);
                off += p.bytes;
            }
        }
        let mut t = [0u64; 4];
        for (i, len) in [h.hann.len(), h.cos.len(), h.sin.len(), h.mel_fb.len()].into_iter().enumerate() {
            off = off.div_ceil(al) * al;
            t[i] = off;
            off += len as u64 * 4;
        }
        h.table_offsets = Some(t);
    }
    let total = off.div_ceil(al) * al;
    k.weights_bytes = Some(total);
    k.weights_external = total >= LINK_LIMIT;
    Ok(k)
}

/// Largest weights.bin that `.incbin` links: assemblers keep a section's size in 32 bits
/// (Apple's silently wraps it: a 4.95 GB file became 0.66 GB of data).
pub const LINK_LIMIT: u64 = 1 << 32;

/// Attaches the audio encoder (built by `hear::lower`); its embeddings must have the
/// model's width.
pub fn add_hear(mut k: KernelIr, h: crate::hear::HearIr) -> Result<KernelIr, String> {
    if h.hp.n_out != k.hp.dim {
        return Err(format!("audio encoder gives embeddings of {}, the model's dim is {}", h.hp.n_out, k.hp.dim));
    }
    if k.voice.is_some() {
        return Err("a model with a speech decoder cannot also have an audio encoder".into());
    }
    k.hear = Some(h);
    Ok(k)
}

/// Attaches the speech decoder (built by `voc::lower`); it must take frames of the
/// model's width.
pub fn add_voice(mut k: KernelIr, v: crate::voc::VocIr) -> Result<KernelIr, String> {
    if v.hp.n_in != k.hp.dim {
        return Err(format!("voice decoder takes frames of {}, the model's dim is {}", v.hp.n_in, k.hp.dim));
    }
    k.voice = Some(v);
    Ok(k)
}

/// Attaches the tokenizer (built by `tok::build`); its tables go into weights.bin.
pub fn add_tokenizer(mut k: KernelIr, tok: crate::tok::TokIr) -> Result<KernelIr, String> {
    if tok.vocab != k.hp.vocab {
        return Err(format!("tokenizer has {} tokens, the model's vocabulary is {}", tok.vocab, k.hp.vocab));
    }
    k.tok = Some(tok);
    Ok(k)
}

impl KernelIr {
    /// Bytes of the static arenas (activations), excluding the KV cache.
    pub fn arena_bytes(&self) -> u64 {
        self.arena.iter().map(|(e, n)| e.bytes() * n).sum()
    }

    /// Length of the arena array of one element type in `m_ctx` (C has no empty arrays).
    pub fn arena_len(&self, e: Elem) -> u64 {
        self.arena.get(&e).copied().unwrap_or(0).max(1)
    }

    /// sizeof(m_ctx) under the C layout rules: int32 pos and hrow, the K and V caches (f32), the
    /// f32, i8 and u16 arenas, in that order. The generated code checks it at compile time.
    pub fn ctx_bytes(&self) -> u64 {
        // multicore: m_sync first (8 uint32_t / int32_t, three pointers; LP64 targets)
        let sync: &[(u64, u64)] = if self.cfg.cores > 1 { &[(8, SYNC_BYTES)] } else { &[] };
        let fields = [(4, 4), (4, 4), (4, self.kv.bytes / 2), (4, self.kv.bytes / 2), (4, 4 * self.arena_len(Elem::F32)), (1, self.arena_len(Elem::I8)), (2, 2 * self.arena_len(Elem::U16))];
        let mut off = 0u64;
        let mut max_al = 1;
        for &(al, size) in sync.iter().chain(&fields) {
            off = off.div_ceil(al) * al + size;
            max_al = max_al.max(al);
        }
        off.div_ceil(max_al) * max_al
    }

    pub fn kernels_used(&self) -> BTreeSet<&'static str> {
        self.prologue.iter().chain(&self.layer).chain(&self.head).chain(&self.hidden).chain(&self.embd_in).chain(&self.embed_out).map(|c| c.kernel).collect()
    }

    pub fn dump(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "kernel_ir isa={:?} cores={} ubatch={} align={}", self.cfg.isa, self.cfg.cores, self.cfg.ubatch, self.cfg.align);
        let _ = writeln!(s, "buffers");
        for (i, b) in self.bufs.iter().enumerate() {
            let off = b.offset.map(|o| o.to_string()).unwrap_or_else(|| "-".into());
            let _ = writeln!(s, "  b{i:<3} {:<14} {:?} {}x{} @{off}", b.name, b.elem, b.rows, b.width);
        }
        for (e, n) in &self.arena {
            let _ = writeln!(s, "  arena {e:?} {n} elements ({} bytes)", n * e.bytes());
        }
        let _ = writeln!(s, "  kv {} bytes", self.kv.bytes);
        let _ = writeln!(s, "weights");
        for w in self.weights.iter().filter(|w| w.layer.is_none_or(|l| l == 0)) {
            let planes: Vec<String> = w
                .planes
                .iter()
                .map(|p| format!("{:?}:{}@{}", p.plane, p.bytes, p.offset.map(|o| o.to_string()).unwrap_or_else(|| "-".into())))
                .collect();
            let _ = writeln!(s, "  {:<12} {:?} {:<5} {}", w.key, w.layer, w.ty.name(), planes.join(" "));
        }
        if let Some((c, sn)) = self.rope_offsets {
            let _ = writeln!(s, "  rope_cos F32:{}@{c} rope_sin F32:{}@{sn}", self.consts.rope_cos.len() * 4, self.consts.rope_sin.len() * 4);
        }
        if let Some(b) = self.weights_bytes {
            let _ = writeln!(s, "  total {b} bytes{}", if self.weights_external { ", mapped at run time (over the link limit)" } else { "" });
        }
        for (title, calls) in [("prologue", &self.prologue), ("layer", &self.layer), ("head", &self.head), ("hidden", &self.hidden), ("embd_in", &self.embd_in), ("embed_out", &self.embed_out)] {
            let _ = writeln!(s, "{title}");
            for c in calls {
                let args: Vec<String> = c.args.iter().map(|a| self.arg_text(a)).collect();
                let cuts = c.split.as_ref().map(|sp| format!("  rows per core {:?}", sp.cuts)).unwrap_or_default();
                let guard = c.layers.map(|m| format!("  layers 0x{m:x}")).unwrap_or_default();
                let _ = writeln!(s, "  {}{}({}){cuts}{guard}", if c.per_token { "[b] " } else { "" }, c.kernel, args.join(", "));
            }
        }
        s
    }

    fn arg_text(&self, a: &Arg) -> String {
        match a {
            Arg::Buf(b, r) => format!("{}[{}]", self.bufs[b.0 as usize].name, match r { Row::Token => "b", Row::First => "0", Row::Sel => "r" }),
            Arg::BufAll(b) => self.bufs[b.0 as usize].name.clone(),
            Arg::W { key, plane, layer } => format!("{key}.{plane:?}{}", if *layer { "[l]" } else { "" }),
            Arg::Int(i) => i.to_string(),
            Arg::Float(f) => format!("{f:?}"),
            other => format!("{other:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::run_all;
    use crate::testmodel::tiny;

    fn q8(mut m: Model) -> Model {
        for w in &mut m.weights {
            if w.dims.len() == 2 {
                w.ty = GgmlType::Q8_0;
            }
        }
        m
    }

    fn cfg(isa: Isa) -> LowerCfg {
        LowerCfg { isa, cores: 1, ubatch: 4, align: 64 }
    }

    fn full(m: Model, isa: Isa) -> KernelIr {
        plan_weights(plan_memory(lower(&run_all(m).unwrap(), &cfg(isa)).unwrap()).unwrap()).unwrap()
    }

    #[test]
    fn q8_linears_share_one_quantization_per_input() {
        let k = full(q8(tiny(true)), Isa::Neon);
        let quants = k.layer.iter().filter(|c| c.kernel == "k_quantize_q8_0_neon").count();
        // attn_in (q, k, v), attn_out, ffn_in (gate, up), gate (down)
        assert_eq!(quants, 4);
        assert_eq!(k.layer.iter().filter(|c| c.kernel == "k_matmul_q8_0_auto").count(), 7);
        assert!(k.kernels_used().contains("k_embed_q8_0"));
    }

    #[test]
    fn f32_model_uses_f32_kernels_and_no_quant_buffers() {
        let k = full(tiny(true), Isa::Generic);
        assert!(k.layer.iter().all(|c| !c.kernel.contains("q8")));
        assert_eq!(k.arena[&Elem::I8], 0);
        assert!(k.kernels_used().contains("k_matmul_f32_generic"));
    }

    #[test]
    fn neon_q8_column_limit_is_an_error() {
        let mut m = q8(tiny(true));
        m.hp.ff = 8224; // ffn_down then has 8224 columns, one block over the limit
        for w in &mut m.weights {
            match w.key.as_str() {
                "ffn_gate" | "ffn_up" => w.dims = vec![64, 8224],
                "ffn_down" => w.dims = vec![8224, 64],
                _ => {}
            }
        }
        let m = run_all(m).unwrap();
        let e = lower(&m, &cfg(Isa::Neon)).unwrap_err();
        assert!(e.contains("8192") && e.contains("8224"), "{e}");
        assert!(lower(&m, &cfg(Isa::Generic)).is_ok());
    }

    #[test]
    fn missing_kernel_is_an_error() {
        let mut m = tiny(true);
        m.weights.iter_mut().find(|w| w.key == "attn_q" && w.layer == Some(1)).unwrap().ty = GgmlType::Q4_0;
        let e = lower(&run_all(m).unwrap(), &cfg(Isa::Neon)).unwrap_err();
        assert!(e.contains("Q4_0"), "{e}");
        // K-quant rows must be whole 256 blocks (tiny's rows are 64 long)
        let mut m = tiny(true);
        m.weights.iter_mut().find(|w| w.key == "attn_q" && w.layer == Some(0)).unwrap().ty = GgmlType::Q6K;
        let e = lower(&run_all(m).unwrap(), &cfg(Isa::Neon)).unwrap_err();
        assert!(e.contains("multiple of 256"), "{e}");
    }

    #[test]
    fn mixed_types_lower_to_guarded_calls() {
        for isa in [Isa::Generic, Isa::Neon] {
            let mut m = q8(tiny(true));
            m.weights.iter_mut().find(|w| w.key == "attn_v" && w.layer == Some(1)).unwrap().ty = GgmlType::Q5_0;
            let k = lower(&run_all(m).unwrap(), &cfg(isa)).unwrap();
            let mm: Vec<&Call> = k.layer.iter().filter(|c| c.kernel.starts_with("k_matmul_") && matches!(&c.args[1], Arg::W { key, .. } if key == "attn_v")).collect();
            assert_eq!(mm.len(), 2);
            assert!(mm[0].kernel.contains("q8_0") && mm[0].layers == Some(0b01));
            assert!(mm[1].kernel.contains("q5_0") && mm[1].layers == Some(0b10));
            assert!(matches!(mm[1].args[1], Arg::W { plane: Plane::B, .. }));
            // both read the one Q8_0 quantization of their input, computed in every layer
            assert_eq!(mm[0].args[3], mm[1].args[2]);
            let quants: Vec<&Call> = k.layer.iter().filter(|c| c.kernel.starts_with("k_quantize_")).collect();
            assert!(quants.iter().all(|c| c.layers.is_none()));
            // every other call runs in every layer, and the dump shows the guard
            assert_eq!(k.layer.iter().filter(|c| c.layers.is_some()).count(), 2);
            assert!(k.dump().contains("layers 0x2"), "{}", k.dump());
            // a planned model passes through the remaining passes
            let mut c = cfg(isa);
            c.cores = 4;
            let m2 = {
                let mut m = q8(tiny(true));
                m.weights.iter_mut().find(|w| w.key == "attn_v" && w.layer == Some(1)).unwrap().ty = GgmlType::Q5_0;
                m
            };
            plan_cores(plan_weights(plan_memory(lower(&run_all(m2).unwrap(), &c).unwrap()).unwrap()).unwrap()).unwrap();
        }
    }

    #[test]
    fn buffers_live_at_the_same_call_never_overlap() {
        for isa in [Isa::Generic, Isa::Neon] {
            for m in [tiny(true), q8(tiny(false))] {
                let k = full(m, isa);
                for calls in [&k.prologue, &k.layer, &k.head] {
                    for c in calls.iter() {
                        let bs: Vec<BufId> = bufs_of(c).collect();
                        for (i, a) in bs.iter().enumerate() {
                            for b in &bs[i + 1..] {
                                let (x, y) = (&k.bufs[a.0 as usize], &k.bufs[b.0 as usize]);
                                if a == b || x.elem != y.elem {
                                    continue;
                                }
                                let (xo, yo) = (x.offset.unwrap(), y.offset.unwrap());
                                assert!(xo + x.elems() <= yo || yo + y.elems() <= xo, "{} overlaps {} in {}", x.name, y.name, c.kernel);
                            }
                        }
                    }
                }
                // the residual is never overlapped by anything
                let x = k.bufs.iter().find(|b| b.name == "x").unwrap();
                for b in k.bufs.iter().filter(|b| b.name != "x" && b.elem == Elem::F32) {
                    let (xo, bo) = (x.offset.unwrap(), b.offset.unwrap());
                    assert!(xo + x.elems() <= bo || bo + b.elems() <= xo, "{} overlaps the residual", b.name);
                }
            }
        }
    }

    #[test]
    fn planner_reuses_memory() {
        let k = full(tiny(true), Isa::Generic);
        let sum: u64 = k.bufs.iter().filter(|b| b.elem == Elem::F32).map(Buf::elems).sum();
        assert!(k.arena[&Elem::F32] < sum, "{} vs {}", k.arena[&Elem::F32], sum);
    }

    #[test]
    fn weight_planes_are_aligned_and_disjoint() {
        let k = full(q8(tiny(false)), Isa::Neon);
        let mut spans: Vec<(u64, u64)> = k.weights.iter().flat_map(|w| w.planes.iter().map(|p| (p.offset.unwrap(), p.offset.unwrap() + p.bytes))).collect();
        spans.sort();
        for w in spans.windows(2) {
            assert!(w[0].1 <= w[1].0);
        }
        assert!(spans.iter().all(|s| s.0 % 64 == 0));
        let (c, sn) = k.rope_offsets.unwrap();
        let tb = k.consts.rope_cos.len() as u64 * 4;
        assert!(c >= spans.last().unwrap().1 && c % 64 == 0 && sn % 64 == 0 && sn >= c + tb);
        assert!(k.weights_bytes.unwrap() >= sn + tb);
        assert!(!k.weights_external);
    }

    #[test]
    fn weights_at_the_link_limit_are_mapped_at_run_time() {
        let mut k = full(q8(tiny(false)), Isa::Generic);
        assert!(!k.weights_external);
        let total = k.weights_bytes.unwrap();
        // grow one plane so weights.bin lands exactly on the limit, then one byte under
        k.weights[0].planes[0].bytes += LINK_LIMIT - total;
        let at = plan_weights(k.clone()).unwrap();
        assert!(at.weights_bytes.unwrap() >= LINK_LIMIT && at.weights_external);
        assert!(at.dump().contains("mapped at run time"));
        k.weights[0].planes[0].bytes -= 64 * 2;
        let under = plan_weights(k).unwrap();
        assert!(under.weights_bytes.unwrap() < LINK_LIMIT && !under.weights_external);
    }

    #[test]
    fn ctx_bytes_follows_the_c_layout() {
        let k = full(q8(tiny(true)), Isa::Generic);
        let raw = 4 + k.kv.bytes + 4 * k.arena_len(Elem::F32) + k.arena_len(Elem::I8) + 2 * k.arena_len(Elem::U16);
        assert!(k.ctx_bytes() >= raw && k.ctx_bytes() < raw + 8, "{} vs {raw}", k.ctx_bytes());
        assert_eq!(k.ctx_bytes() % 4, 0);
        let mut k4 = k.clone();
        k4.cfg.cores = 4;
        assert!(k4.ctx_bytes() >= raw + SYNC_BYTES && k4.ctx_bytes() < raw + SYNC_BYTES + 8);
        assert_eq!(k4.ctx_bytes() % 8, 0);
    }

    #[test]
    fn row_cuts_are_multiples_of_four() {
        assert_eq!(row_cuts(576, 4), vec![0, 144, 288, 432, 576]);
        assert_eq!(row_cuts(100, 3), vec![0, 32, 64, 100]);
        assert_eq!(row_cuts(6, 4), vec![0, 0, 0, 4, 6]);
        assert_eq!(row_cuts(49152, 1), vec![0, 49152]);
    }

    #[test]
    fn plan_cores_one_core_is_identity() {
        let k = plan_memory(lower(&run_all(q8(tiny(true))).unwrap(), &cfg(Isa::Neon)).unwrap()).unwrap();
        assert_eq!(plan_cores(k.clone()).unwrap(), k);
    }

    #[test]
    fn plan_cores_splits_matmuls_and_fences_dependencies() {
        for isa in [Isa::Generic, Isa::Neon] {
            for m in [q8(tiny(true)), tiny(false)] {
                let mut c = cfg(isa);
                c.cores = 4;
                let k = plan_cores(plan_memory(lower(&run_all(m).unwrap(), &c).unwrap()).unwrap()).unwrap();
                for list in [&k.prologue, &k.layer, &k.head] {
                    let mut in_shared = false;
                    let mut group: Vec<&Call> = vec![];
                    for c in list.iter() {
                        if c.kernel == BARRIER {
                            in_shared = false;
                            group.clear();
                            continue;
                        }
                        if c.kernel.starts_with("k_matmul_") {
                            let s = c.split.as_ref().expect("matmul split");
                            assert_eq!(s.cuts.len(), 5);
                            assert!(s.cuts.windows(2).all(|w| w[0] <= w[1]) && s.cuts[..4].iter().all(|x| x % 4 == 0));
                            // no call of a run touches memory another call of the run writes
                            let w = arg_mem(&k, &c.args[0]);
                            for g in &group {
                                let gw = arg_mem(&k, &g.args[0]);
                                let gr: Vec<_> = g.args[1..].iter().filter_map(|a| arg_mem(&k, a)).collect();
                                let r: Vec<_> = c.args[1..].iter().filter_map(|a| arg_mem(&k, a)).collect();
                                assert!(!overlaps(&w.into_iter().collect::<Vec<_>>(), &gr), "write after read in a run");
                                assert!(!overlaps(&r, &gw.into_iter().collect::<Vec<_>>()), "read after write in a run");
                            }
                            assert!(in_shared || group.is_empty());
                            in_shared = true;
                            group.push(c);
                        } else {
                            assert!(!in_shared, "serial {} right after shared work without a barrier", c.kernel);
                            assert!(c.split.is_none());
                        }
                    }
                    assert!(!in_shared, "list ends in shared work without a barrier");
                }
                assert_eq!(k.head.last().unwrap().kernel, BARRIER);
            }
        }
    }

    #[test]
    fn hidden_is_the_head_before_the_logits() {
        // q8 head: the logits matmul quantizes head_in, the hidden list must not
        let k = full(q8(tiny(true)), Isa::Neon);
        assert_eq!(k.hidden.len(), 1);
        assert_eq!(k.hidden[0].kernel, "k_rmsnorm_generic");
        assert_eq!(k.hidden[0].args[0], Arg::Hidden);
        let d = k.dump();
        assert!(d.contains("hidden\n  k_rmsnorm_generic(Hidden, x[r], output_norm.F, 64, "), "{d}");
        assert!(k.kernels_used().contains("k_rmsnorm_generic"));
    }

    #[test]
    fn input_embeddings_replace_the_prologue() {
        let k = full(q8(tiny(true)), Isa::Neon);
        // embd_in: one copy of row b of the caller's embeddings into the residual
        assert_eq!(k.embd_in.len(), 1);
        let c = &k.embd_in[0];
        assert_eq!((c.kernel, c.per_token, &c.args[1..]), ("k_copy_f32", true, &[Arg::Embd, Arg::Int(64)][..]));
        assert_eq!(k.prologue[0].args[0], c.args[0], "the copy writes where the prologue writes");
        // embed_out: the prologue writing to the caller's rows
        assert_eq!(k.embed_out.len(), k.prologue.len());
        assert_eq!(k.embed_out[0].args[0], Arg::Out);
        assert_eq!(k.embed_out[0].args[1..], k.prologue[0].args[1..]);
        let d = k.dump();
        assert!(d.contains("embd_in\n  [b] k_copy_f32(x[b], Embd, 64)"), "{d}");
    }

    #[test]
    fn dump_names_kernels() {
        let d = full(q8(tiny(true)), Isa::Neon).dump();
        assert!(d.contains("[b] k_quantize_q8_0_neon(attn_in_q8[b], attn_in_q8d[b], attn_in[b], 64)"), "{d}");
        assert!(d.contains("k_matmul_q8_0_auto(Logits, token_embd.Q, token_embd.D, head_in_q8, head_in_q8d, 1, 100, 64, 100)"), "{d}");
    }
}
