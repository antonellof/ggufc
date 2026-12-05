//! GGUF v3 reader.
//!
//! Parses the header, the key/value metadata and the tensor directory, checks every
//! offset and size against the file, and gives zero copy views of tensor data from a
//! memory map. Anything unexpected is an error with a message that names the key or
//! the tensor; nothing is guessed.

#![deny(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::path::Path;

mod types;
pub use types::GgmlType;

/// Default tensor data alignment when `general.alignment` is absent (GGUF spec).
pub const DEFAULT_ALIGNMENT: u64 = 32;
const MAGIC: &[u8; 4] = b"GGUF";
const MAX_DIMS: u32 = 4;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// Structural problem at a byte offset of the file.
    Format { offset: u64, msg: String },
    /// A metadata key is missing or has the wrong type.
    Key { key: String, msg: String },
    /// A tensor is missing, out of bounds or of an unsupported type.
    Tensor { name: String, msg: String },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "gguf: {e}"),
            Error::Format { offset, msg } => write!(f, "gguf: at byte {offset}: {msg}"),
            Error::Key { key, msg } => write!(f, "gguf: metadata key '{key}': {msg}"),
            Error::Tensor { name, msg } => write!(f, "gguf: tensor '{name}': {msg}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// One metadata value. Arrays keep their element type even when empty.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array { elem_type: u32, items: Vec<Value> },
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::U8(_) => "u8",
            Value::I8(_) => "i8",
            Value::U16(_) => "u16",
            Value::I16(_) => "i16",
            Value::U32(_) => "u32",
            Value::I32(_) => "i32",
            Value::F32(_) => "f32",
            Value::Bool(_) => "bool",
            Value::Str(_) => "string",
            Value::Array { .. } => "array",
            Value::U64(_) => "u64",
            Value::I64(_) => "i64",
            Value::F64(_) => "f64",
        }
    }

    /// Any integer type that fits in u64 without loss.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v.into()),
            Value::U16(v) => Some(v.into()),
            Value::U32(v) => Some(v.into()),
            Value::U64(v) => Some(v),
            Value::I8(v) => u64::try_from(v).ok(),
            Value::I16(v) => u64::try_from(v).ok(),
            Value::I32(v) => u64::try_from(v).ok(),
            Value::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Value::I8(v) => Some(v.into()),
            Value::I16(v) => Some(v.into()),
            Value::I32(v) => Some(v.into()),
            Value::I64(v) => Some(v),
            Value::U8(v) => Some(v.into()),
            Value::U16(v) => Some(v.into()),
            Value::U32(v) => Some(v.into()),
            Value::U64(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    /// f32 only (f64 is not narrowed silently).
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Value::F32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array { items, .. } => Some(items),
            _ => None,
        }
    }
}

/// One entry of the tensor directory. `offset` is relative to the start of tensor data.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: dims[0] is the fastest varying (row length).
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub offset: u64,
    pub n_elements: u64,
    pub n_bytes: u64,
}

/// Zero copy view of one tensor's bytes.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub info: &'a TensorInfo,
    pub data: &'a [u8],
}

impl<'a> TensorView<'a> {
    /// The raw blocks of a quantized tensor (or single elements for F32/F16), in file order.
    pub fn blocks(&self) -> std::slice::ChunksExact<'a, u8> {
        self.data.chunks_exact(self.info.ty.block_bytes() as usize)
    }

    /// Values of an F32 tensor, decoded from little endian.
    pub fn f32_values(&self) -> Result<impl Iterator<Item = f32> + 'a> {
        if self.info.ty != GgmlType::F32 {
            return Err(Error::Tensor { name: self.info.name.clone(), msg: format!("is {}, not F32", self.info.ty) });
        }
        Ok(self.data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)))
    }
}

/// Tokenizer data as stored in the GGUF (`tokenizer.*` keys).
#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub model: String,
    pub pre: Option<String>,
    pub tokens: Vec<String>,
    pub token_types: Option<Vec<i32>>,
    pub scores: Option<Vec<f32>>,
    pub merges: Vec<String>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub unk_id: Option<u32>,
    pub pad_id: Option<u32>,
    pub add_bos: Option<bool>,
    pub add_eos: Option<bool>,
    pub chat_template: Option<String>,
}

enum Storage {
    Map(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl Storage {
    fn bytes(&self) -> &[u8] {
        match self {
            Storage::Map(m) => m,
            Storage::Owned(v) => v,
        }
    }
}

/// A parsed GGUF file.
pub struct Gguf {
    storage: Storage,
    pub version: u32,
    metadata: Vec<(String, Value)>,
    key_index: HashMap<String, usize>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
    pub alignment: u64,
    /// Absolute file offset of the tensor data section.
    pub data_offset: u64,
}

impl fmt::Debug for Gguf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gguf")
            .field("version", &self.version)
            .field("n_kv", &self.metadata.len())
            .field("n_tensors", &self.tensors.len())
            .field("alignment", &self.alignment)
            .field("data_offset", &self.data_offset)
            .finish()
    }
}

impl Gguf {
    /// Memory maps and parses a GGUF file.
    pub fn open(path: impl AsRef<Path>) -> Result<Gguf> {
        let file = File::open(path.as_ref())?;
        // SAFETY: the map is read only and lives as long as `Gguf`. The file must not be
        // modified while it is open; the converter only reads its inputs.
        #[allow(unsafe_code)]
        let map = unsafe { memmap2::Mmap::map(&file)? };
        Self::parse_storage(Storage::Map(map))
    }

    /// Parses a GGUF image held in memory (used by tests and small tools).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Gguf> {
        Self::parse_storage(Storage::Owned(bytes))
    }

    fn parse_storage(storage: Storage) -> Result<Gguf> {
        let (version, metadata, tensors, data_offset, alignment) = {
            let b = storage.bytes();
            let mut r = Reader { b, pos: 0 };
            let magic = r.take(4)?;
            if magic != MAGIC {
                return Err(r.err_at(0, format!("bad magic {magic:02x?}, expected \"GGUF\"")));
            }
            let version = r.u32()?;
            if version != 3 {
                return Err(r.err_at(4, format!("GGUF version {version} is not supported (only 3)")));
            }
            let n_tensors = r.u64()?;
            let n_kv = r.u64()?;
            let mut metadata = Vec::new();
            for _ in 0..n_kv {
                let key = r.string()?;
                let ty = r.u32()?;
                let v = r.value(ty, &key, 0)?;
                metadata.push((key, v));
            }
            let mut key_index = HashMap::new();
            for (i, (k, _)) in metadata.iter().enumerate() {
                if key_index.insert(k.clone(), i).is_some() {
                    return Err(Error::Key { key: k.clone(), msg: "appears twice".into() });
                }
            }
            let alignment = match metadata.iter().find(|(k, _)| k == "general.alignment") {
                None => DEFAULT_ALIGNMENT,
                Some((k, v)) => match v {
                    Value::U32(a) if *a > 0 && a.is_power_of_two() => u64::from(*a),
                    _ => return Err(Error::Key { key: k.clone(), msg: format!("must be a power of two u32, got {v:?}") }),
                },
            };
            let mut tensors = Vec::new();
            for _ in 0..n_tensors {
                let at = r.pos as u64;
                let name = r.string()?;
                let n_dims = r.u32()?;
                if n_dims == 0 || n_dims > MAX_DIMS {
                    return Err(r.err_at(at, format!("tensor '{name}' has {n_dims} dims (1 to {MAX_DIMS} allowed)")));
                }
                let mut dims = Vec::new();
                for _ in 0..n_dims {
                    dims.push(r.u64()?);
                }
                let ty_id = r.u32()?;
                let offset = r.u64()?;
                let ty = GgmlType::from_id(ty_id)
                    .ok_or_else(|| Error::Tensor { name: name.clone(), msg: format!("unknown ggml type id {ty_id}") })?;
                let n_elements = dims
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| Error::Tensor { name: name.clone(), msg: format!("shape {dims:?} overflows") })?;
                if dims[0] % ty.block_elems() != 0 {
                    return Err(Error::Tensor {
                        name,
                        msg: format!("row length {} is not a multiple of the {} block size {}", dims[0], ty, ty.block_elems()),
                    });
                }
                let n_bytes = n_elements / ty.block_elems() * ty.block_bytes();
                tensors.push(TensorInfo { name, dims, ty, offset, n_elements, n_bytes });
            }
            let data_offset = (r.pos as u64).div_ceil(alignment) * alignment;
            let file_len = b.len() as u64;
            if data_offset > file_len {
                return Err(r.err_at(r.pos as u64, format!("tensor data would start at {data_offset}, past the end of the file ({file_len})")));
            }
            let data_len = file_len - data_offset;
            for t in &tensors {
                if t.offset % alignment != 0 {
                    return Err(Error::Tensor { name: t.name.clone(), msg: format!("offset {} is not aligned to {alignment}", t.offset) });
                }
                if t.offset.checked_add(t.n_bytes).is_none_or(|end| end > data_len) {
                    return Err(Error::Tensor {
                        name: t.name.clone(),
                        msg: format!("bytes {}..{} are outside the data section ({data_len} bytes)", t.offset, t.offset.saturating_add(t.n_bytes)),
                    });
                }
            }
            (version, metadata, tensors, data_offset, alignment)
        };
        let key_index = metadata.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect();
        let mut tensor_index = HashMap::new();
        for (i, t) in tensors.iter().enumerate() {
            if tensor_index.insert(t.name.clone(), i).is_some() {
                return Err(Error::Tensor { name: t.name.clone(), msg: "appears twice".into() });
            }
        }
        let mut sorted: Vec<&TensorInfo> = tensors.iter().collect();
        sorted.sort_by_key(|t| t.offset);
        for w in sorted.windows(2) {
            if w[0].offset + w[0].n_bytes > w[1].offset {
                return Err(Error::Tensor { name: w[1].name.clone(), msg: format!("overlaps tensor '{}'", w[0].name) });
            }
        }
        Ok(Gguf { storage, version, metadata, key_index, tensors, tensor_index, alignment, data_offset })
    }

    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.key_index.get(key).map(|&i| &self.metadata[i].1)
    }

    fn require(&self, key: &str) -> Result<&Value> {
        self.get(key).ok_or_else(|| Error::Key { key: key.into(), msg: "missing".into() })
    }

    fn wrong(key: &str, want: &str, v: &Value) -> Error {
        Error::Key { key: key.into(), msg: format!("expected {want}, found {}", v.type_name()) }
    }

    pub fn get_str(&self, key: &str) -> Result<&str> {
        let v = self.require(key)?;
        v.as_str().ok_or_else(|| Self::wrong(key, "string", v))
    }

    pub fn get_u64(&self, key: &str) -> Result<u64> {
        let v = self.require(key)?;
        v.as_u64().ok_or_else(|| Self::wrong(key, "unsigned integer", v))
    }

    pub fn get_u32(&self, key: &str) -> Result<u32> {
        let n = self.get_u64(key)?;
        u32::try_from(n).map_err(|_| Error::Key { key: key.into(), msg: format!("{n} does not fit in u32") })
    }

    pub fn get_f32(&self, key: &str) -> Result<f32> {
        let v = self.require(key)?;
        v.as_f32().ok_or_else(|| Self::wrong(key, "f32", v))
    }

    pub fn get_bool(&self, key: &str) -> Result<bool> {
        match self.require(key)? {
            Value::Bool(b) => Ok(*b),
            v => Err(Self::wrong(key, "bool", v)),
        }
    }

    /// `general.architecture`.
    pub fn architecture(&self) -> Result<&str> {
        self.get_str("general.architecture")
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Zero copy view of a tensor. Errors if the name is unknown.
    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let info = self.tensor_info(name).ok_or_else(|| Error::Tensor { name: name.into(), msg: "not in the file".into() })?;
        let start = (self.data_offset + info.offset) as usize;
        let data = &self.storage.bytes()[start..start + info.n_bytes as usize];
        Ok(TensorView { info, data })
    }

    /// Total bytes of tensor data.
    pub fn tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.n_bytes).sum()
    }

    /// Tokenizer from the `tokenizer.*` keys. `tokenizer.ggml.model` and `tokenizer.ggml.tokens` are required.
    pub fn tokenizer(&self) -> Result<Tokenizer> {
        let strings = |key: &str| -> Result<Option<Vec<String>>> {
            let Some(v) = self.get(key) else { return Ok(None) };
            let items = v.as_array().ok_or_else(|| Self::wrong(key, "array of strings", v))?;
            items
                .iter()
                .map(|x| x.as_str().map(str::to_owned).ok_or_else(|| Self::wrong(key, "array of strings", x)))
                .collect::<Result<Vec<_>>>()
                .map(Some)
        };
        let opt_u32 = |key: &str| -> Result<Option<u32>> { if self.get(key).is_some() { self.get_u32(key).map(Some) } else { Ok(None) } };
        let opt_bool = |key: &str| -> Result<Option<bool>> { if self.get(key).is_some() { self.get_bool(key).map(Some) } else { Ok(None) } };
        let token_types = match self.get("tokenizer.ggml.token_type") {
            None => None,
            Some(v) => {
                let key = "tokenizer.ggml.token_type";
                let items = v.as_array().ok_or_else(|| Self::wrong(key, "array of i32", v))?;
                Some(items.iter().map(|x| match x { Value::I32(n) => Ok(*n), _ => Err(Self::wrong(key, "array of i32", x)) }).collect::<Result<Vec<_>>>()?)
            }
        };
        let scores = match self.get("tokenizer.ggml.scores") {
            None => None,
            Some(v) => {
                let key = "tokenizer.ggml.scores";
                let items = v.as_array().ok_or_else(|| Self::wrong(key, "array of f32", v))?;
                Some(items.iter().map(|x| x.as_f32().ok_or_else(|| Self::wrong(key, "array of f32", x))).collect::<Result<Vec<_>>>()?)
            }
        };
        let tokens = strings("tokenizer.ggml.tokens")?
            .ok_or_else(|| Error::Key { key: "tokenizer.ggml.tokens".into(), msg: "missing".into() })?;
        let n = tokens.len();
        for (key, len) in [("tokenizer.ggml.token_type", token_types.as_ref().map(Vec::len)), ("tokenizer.ggml.scores", scores.as_ref().map(Vec::len))] {
            if let Some(len) = len
                && len != n
            {
                return Err(Error::Key { key: key.into(), msg: format!("has {len} entries, tokenizer.ggml.tokens has {n}") });
            }
        }
        let tok = Tokenizer {
            model: self.get_str("tokenizer.ggml.model")?.to_owned(),
            pre: self.get("tokenizer.ggml.pre").map(|_| self.get_str("tokenizer.ggml.pre").map(str::to_owned)).transpose()?,
            tokens,
            token_types,
            scores,
            merges: strings("tokenizer.ggml.merges")?.unwrap_or_default(),
            bos_id: opt_u32("tokenizer.ggml.bos_token_id")?,
            eos_id: opt_u32("tokenizer.ggml.eos_token_id")?,
            unk_id: opt_u32("tokenizer.ggml.unknown_token_id")?,
            pad_id: opt_u32("tokenizer.ggml.padding_token_id")?,
            add_bos: opt_bool("tokenizer.ggml.add_bos_token")?,
            add_eos: opt_bool("tokenizer.ggml.add_eos_token")?,
            chat_template: self.get("tokenizer.chat_template").map(|_| self.get_str("tokenizer.chat_template").map(str::to_owned)).transpose()?,
        };
        for (key, id) in [
            ("tokenizer.ggml.bos_token_id", tok.bos_id),
            ("tokenizer.ggml.eos_token_id", tok.eos_id),
            ("tokenizer.ggml.unknown_token_id", tok.unk_id),
            ("tokenizer.ggml.padding_token_id", tok.pad_id),
        ] {
            if let Some(id) = id
                && id as usize >= n
            {
                return Err(Error::Key { key: key.into(), msg: format!("token id {id} is outside the vocabulary of {n}") });
            }
        }
        Ok(tok)
    }
}

/// Bounds checked little endian reader over the file bytes.
struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

/// Arrays nested deeper than this are rejected (GGUF files use depth 1).
const MAX_ARRAY_DEPTH: u32 = 4;

impl<'a> Reader<'a> {
    fn err_at(&self, offset: u64, msg: String) -> Error {
        Error::Format { offset, msg }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        match self.pos.checked_add(n) {
            Some(end) if end <= self.b.len() => {
                let s = &self.b[self.pos..end];
                self.pos = end;
                Ok(s)
            }
            _ => Err(self.err_at(self.pos as u64, format!("need {n} bytes, file ends at {}", self.b.len()))),
        }
    }

    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        let s = self.take(N)?;
        let mut a = [0u8; N];
        a.copy_from_slice(s);
        Ok(a)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }

    fn len(&mut self, what: &str) -> Result<usize> {
        let at = self.pos as u64;
        let n = self.u64()?;
        // Every element takes at least one byte, so a count above the remaining bytes is corrupt.
        if n > (self.b.len() - self.pos) as u64 {
            return Err(self.err_at(at, format!("{what} length {n} exceeds the remaining file")));
        }
        Ok(n as usize)
    }

    fn string(&mut self) -> Result<String> {
        let at = self.pos as u64;
        let n = self.len("string")?;
        let s = self.take(n)?;
        String::from_utf8(s.to_vec()).map_err(|e| self.err_at(at, format!("string is not UTF-8: {e}")))
    }

    fn value(&mut self, ty: u32, key: &str, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.arr::<1>()?[0]),
            1 => Value::I8(i8::from_le_bytes(self.arr()?)),
            2 => Value::U16(u16::from_le_bytes(self.arr()?)),
            3 => Value::I16(i16::from_le_bytes(self.arr()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.arr()?)),
            6 => Value::F32(f32::from_le_bytes(self.arr()?)),
            7 => match self.arr::<1>()?[0] {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                b => return Err(Error::Key { key: key.into(), msg: format!("bool byte {b} is not 0 or 1") }),
            },
            8 => Value::Str(self.string()?),
            9 => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(Error::Key { key: key.into(), msg: "arrays nested too deep".into() });
                }
                let elem_type = self.u32()?;
                let n = self.len("array")?;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.value(elem_type, key, depth + 1)?);
                }
                Value::Array { elem_type, items }
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.arr()?)),
            12 => Value::F64(f64::from_le_bytes(self.arr()?)),
            t => return Err(Error::Key { key: key.into(), msg: format!("unknown value type {t}") }),
        })
    }
}
