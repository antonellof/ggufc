//! Reader tests on hand built GGUF images, plus one test on a real model file when present
//! (set GGUFC_TEST_GGUF, default ~/Dev/ggufc-ref/models/smollm2-135m-instruct-q8_0.gguf).

use ggufc_gguf::{Error, GgmlType, Gguf, Value};

/// Minimal GGUF v3 writer for tests.
struct W {
    kv: Vec<u8>,
    n_kv: u64,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    alignment: u64,
    version: u32,
}

fn s(out: &mut Vec<u8>, x: &str) {
    out.extend((x.len() as u64).to_le_bytes());
    out.extend(x.as_bytes());
}

impl W {
    fn new() -> W {
        W { kv: vec![], n_kv: 0, tensors: vec![], alignment: 32, version: 3 }
    }
    fn raw(&mut self, key: &str, ty: u32, payload: &[u8]) -> &mut Self {
        s(&mut self.kv, key);
        self.kv.extend(ty.to_le_bytes());
        self.kv.extend(payload);
        self.n_kv += 1;
        self
    }
    fn str(&mut self, key: &str, v: &str) -> &mut Self {
        let mut p = vec![];
        s(&mut p, v);
        self.raw(key, 8, &p)
    }
    fn u32(&mut self, key: &str, v: u32) -> &mut Self {
        self.raw(key, 4, &v.to_le_bytes())
    }
    fn f32(&mut self, key: &str, v: f32) -> &mut Self {
        self.raw(key, 6, &v.to_le_bytes())
    }
    fn str_array(&mut self, key: &str, v: &[&str]) -> &mut Self {
        let mut p = 8u32.to_le_bytes().to_vec();
        p.extend((v.len() as u64).to_le_bytes());
        for x in v {
            s(&mut p, x);
        }
        self.raw(key, 9, &p)
    }
    fn tensor(&mut self, name: &str, dims: &[u64], ty: u32, data: Vec<u8>) -> &mut Self {
        self.tensors.push((name.into(), dims.to_vec(), ty, data));
        self
    }
    fn build(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(self.version.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend(self.n_kv.to_le_bytes());
        out.extend(&self.kv);
        let mut off = 0u64;
        let mut offs = vec![];
        for (name, dims, ty, data) in &self.tensors {
            s(&mut out, name);
            out.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend(d.to_le_bytes());
            }
            out.extend(ty.to_le_bytes());
            out.extend(off.to_le_bytes());
            offs.push(off);
            off = (off + data.len() as u64).div_ceil(self.alignment) * self.alignment;
        }
        while !(out.len() as u64).is_multiple_of(self.alignment) {
            out.push(0);
        }
        let base = out.len() as u64;
        for ((_, _, _, data), o) in self.tensors.iter().zip(offs) {
            out.resize((base + o) as usize, 0);
            out.extend(data);
        }
        out
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn sample() -> W {
    let mut w = W::new();
    w.str("general.architecture", "llama")
        .u32("llama.block_count", 2)
        .f32("llama.rope.freq_base", 100000.0)
        .str("tokenizer.ggml.model", "gpt2")
        .str_array("tokenizer.ggml.tokens", &["a", "b", "ab"])
        .str_array("tokenizer.ggml.merges", &["a b"])
        .u32("tokenizer.ggml.eos_token_id", 2)
        .str("tokenizer.chat_template", "{{ x }}")
        .tensor("w.f32", &[3, 2], 0, f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .tensor("w.q8", &[32, 1], 8, (0..34).collect());
    w
}

#[test]
fn parses_metadata_tensors_and_tokenizer() {
    let g = Gguf::from_bytes(sample().build()).unwrap();
    assert_eq!(g.version, 3);
    assert_eq!(g.architecture().unwrap(), "llama");
    assert_eq!(g.get_u32("llama.block_count").unwrap(), 2);
    assert_eq!(g.get_f32("llama.rope.freq_base").unwrap(), 100000.0);
    assert_eq!(g.alignment, 32);
    assert_eq!(g.data_offset % 32, 0);
    assert_eq!(g.tensors().len(), 2);

    let t = g.tensor("w.f32").unwrap();
    assert_eq!(t.info.dims, vec![3, 2]);
    assert_eq!(t.info.n_elements, 6);
    assert_eq!(t.f32_values().unwrap().collect::<Vec<_>>(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    let q = g.tensor("w.q8").unwrap();
    assert_eq!(q.info.ty, GgmlType::Q8_0);
    assert_eq!(q.info.n_bytes, 34);
    assert_eq!(q.blocks().count(), 1);
    assert_eq!(q.data[33], 33);
    assert!(q.f32_values().is_err());

    let tok = g.tokenizer().unwrap();
    assert_eq!(tok.model, "gpt2");
    assert_eq!(tok.tokens, vec!["a", "b", "ab"]);
    assert_eq!(tok.merges, vec!["a b"]);
    assert_eq!(tok.eos_id, Some(2));
    assert_eq!(tok.bos_id, None);
    assert_eq!(tok.chat_template.as_deref(), Some("{{ x }}"));
    assert_eq!(g.tensor_bytes(), 24 + 34);
}

#[test]
fn custom_alignment_is_honoured() {
    let mut w = sample();
    w.alignment = 64;
    w.u32("general.alignment", 64);
    let g = Gguf::from_bytes(w.build()).unwrap();
    assert_eq!(g.alignment, 64);
    assert_eq!(g.data_offset % 64, 0);
    assert_eq!(g.tensor("w.q8").unwrap().info.offset, 64);
}

fn err(bytes: Vec<u8>) -> String {
    Gguf::from_bytes(bytes).unwrap_err().to_string()
}

#[test]
fn rejects_bad_files_with_a_clear_message() {
    let mut b = sample().build();
    b[0] = b'X';
    assert!(err(b).contains("bad magic"));

    let mut w = sample();
    w.version = 2;
    assert!(err(w.build()).contains("version 2"));

    let b = sample().build();
    assert!(err(b[..b.len() - 1].to_vec()).contains("outside the data section"));
    assert!(err(b[..40].to_vec()).contains("at byte"));

    let mut w = W::new();
    w.tensor("t", &[4], 99, vec![0; 16]);
    assert!(err(w.build()).contains("unknown ggml type id 99"));

    let mut w = W::new();
    w.tensor("t", &[16], 8, vec![0; 34]);
    assert!(err(w.build()).contains("not a multiple of the Q8_0 block size 32"));

    let mut w = W::new();
    w.u32("general.alignment", 3);
    assert!(err(w.build()).contains("power of two"));

    let mut w = W::new();
    w.u32("k", 1).u32("k", 2);
    assert!(err(w.build()).contains("'k': appears twice"));

    let mut w = W::new();
    w.tensor("t", &[1], 0, vec![0; 4]).tensor("t", &[1], 0, vec![0; 4]);
    assert!(err(w.build()).contains("'t': appears twice"));
}

#[test]
fn huge_length_does_not_allocate() {
    let mut w = W::new();
    w.raw("k", 9, &[8, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f]);
    assert!(err(w.build()).contains("exceeds the remaining file"));
}

#[test]
fn typed_getters_report_key_and_type() {
    let g = Gguf::from_bytes(sample().build()).unwrap();
    let e = g.get_u32("general.architecture").unwrap_err();
    assert!(matches!(e, Error::Key { .. }));
    assert!(e.to_string().contains("'general.architecture': expected unsigned integer, found string"));
    assert!(g.get_str("missing.key").unwrap_err().to_string().contains("missing"));
    assert!(g.tensor("nope").unwrap_err().to_string().contains("'nope': not in the file"));
    assert_eq!(g.get("llama.block_count"), Some(&Value::U32(2)));
}

#[test]
fn eos_outside_vocab_is_an_error() {
    let mut w = W::new();
    w.str("tokenizer.ggml.model", "gpt2").str_array("tokenizer.ggml.tokens", &["a"]).u32("tokenizer.ggml.eos_token_id", 5);
    let g = Gguf::from_bytes(w.build()).unwrap();
    assert!(g.tokenizer().unwrap_err().to_string().contains("outside the vocabulary of 1"));
}

#[test]
fn real_model_file() {
    let path = std::env::var("GGUFC_TEST_GGUF").unwrap_or_else(|_| {
        format!("{}/Dev/ggufc-ref/models/smollm2-135m-instruct-q8_0.gguf", std::env::var("HOME").unwrap_or_default())
    });
    if !std::path::Path::new(&path).exists() {
        eprintln!("skipped: {path} not found");
        return;
    }
    let g = Gguf::open(&path).unwrap();
    assert_eq!(g.architecture().unwrap(), "llama");
    let n_layer = g.get_u32("llama.block_count").unwrap();
    assert_eq!(n_layer, 30);
    assert_eq!(g.get_u32("llama.embedding_length").unwrap(), 576);
    // token_embd + output_norm + 9 per layer (tied output head)
    assert_eq!(g.tensors().len() as u32, 2 + 9 * n_layer);
    let tok = g.tokenizer().unwrap();
    assert_eq!(tok.tokens.len(), 49152);
    assert!(tok.chat_template.is_some());
    let emb = g.tensor("token_embd.weight").unwrap();
    assert_eq!(emb.info.dims, vec![576, 49152]);
    // the data section plus the directory accounts for the whole file
    let file_len = std::fs::metadata(&path).unwrap().len();
    assert!(g.data_offset + g.tensor_bytes() <= file_len);
}
