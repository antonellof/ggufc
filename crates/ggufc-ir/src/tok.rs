//! Tokenizer IR: the GGUF tokenizer turned into the tables the generated C tokenizer
//! (runtime/tokenizer/bpe.c) reads, plus the rendered chat template.
//!
//! Supported: byte level BPE (`tokenizer.ggml.model = gpt2`) with the `smollm`,
//! `qwen2` or `llama-bpe` pre-tokenizer and ChatML or Llama 3 chat templates, and the
//! `soprano` pre-tokenizer (BPE over raw UTF-8 characters, no chat template). Anything
//! else is a hard error.
//!
//! Tables (little endian, placed in weights.bin by `plan_weights`):
//!   tok_offsets u32[vocab + 1]  byte offsets of each token's bytes in tok_bytes
//!   tok_bytes   u8[]            raw bytes of every token (byte level decoding undone)
//!   tok_kind    u8[vocab]       0 normal, 1 control, 2 user defined, 3 other (unused, unknown)
//!   tok_byte    u32[256]        token of each single byte, 0xFFFFFFFF if none (dropped);
//!                               soprano: token of each ASCII character (index < 128)
//!   tok_merges  u32[slots][4]   open addressing hash: (left, right, rank, result);
//!                               empty slot has left = 0xFFFFFFFF
//!   tok_special u32[n]          the tokens cut out of text before BPE, longest text
//!                               first: user defined tokens, and control tokens whose
//!                               text occurs in a chat piece (only chat pieces are
//!                               tokenized with control tokens)

use std::collections::HashMap;
use std::fmt::Write;

use ggufc_gguf::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTok {
    /// llama.cpp LLAMA_VOCAB_PRE_TYPE_SMOLLM: split off every \p{N}, then the GPT-2 regex.
    Smollm,
    /// llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN2.
    Qwen2,
    /// llama.cpp LLAMA_VOCAB_PRE_TYPE_LLAMA3 (`llama-bpe`): the Qwen2 rule with numbers in
    /// runs of up to three, and ignore_merges (a piece that is a token is not merged).
    Llama3,
    /// llama.cpp LLAMA_VOCAB_PRE_TYPE_SOPRANO: whitespace runs become one space, text is
    /// lower cased (unicode_tolower), every \p{N} alone, then runs of \s, of
    /// [\p{L}\p{N}_] and of anything else; BPE over raw UTF-8 characters (no byte
    /// level mapping), a final symbol that is not a token becomes the unknown token.
    Soprano,
    /// llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35: the Qwen2 rule with letter runs of
    /// [\p{L}\p{M}] (combining marks join words).
    Qwen35,
}

impl PreTok {
    pub fn c_id(self) -> i64 {
        match self {
            PreTok::Smollm => 1,
            PreTok::Qwen2 => 2,
            PreTok::Llama3 => 3,
            PreTok::Soprano => 4,
            PreTok::Qwen35 => 5,
        }
    }
}

/// Chat pieces, rendered from the template. `default_system` is the whole system turn
/// the template inserts when the conversation has none (empty if it inserts nothing).
#[derive(Debug, Clone, PartialEq)]
pub struct Chat {
    pub system: String,
    pub user: String,
    pub assistant: String,
    pub end: String,
    pub default_system: String,
    /// Token that ends an assistant turn.
    pub eot: u32,
    /// The template trims the content of every message (Llama 3).
    pub trim: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TokIr {
    pub pre: PreTok,
    pub vocab: u32,
    pub eos: u32,
    /// Unknown token (soprano only, else 0).
    pub unk: u32,
    /// Text to speech prompt markers ([TEXT], [START]) of a soprano vocabulary: the
    /// prompt is EOS ([STOP]), TEXT, the text, START.
    pub tts: Option<[u32; 2]>,
    /// Audio input markers (<|audio_start|>, <|audio_end|>) of a speech recognizer's
    /// vocabulary: the audio embeddings go between them.
    pub audio: Option<[u32; 2]>,
    /// Image input markers (<|vision_start|>, <|vision_end|>) of a vision language
    /// model's vocabulary: the image rows go between them.
    pub vision: Option<[u32; 2]>,
    pub chat: Chat,
    pub offsets: Vec<u32>,
    pub bytes: Vec<u8>,
    pub kind: Vec<u8>,
    pub byte_token: Vec<u32>,
    /// slots * 4 u32
    pub merges: Vec<u32>,
    pub n_merges: u32,
    pub special: Vec<u32>,
    /// ignore_merges lookup (Llama3 only, else empty): open addressing hash of token ids
    /// keyed by vocab_hash of the bytes the pre-tokenizer piece must have; empty = u32::MAX.
    pub vocab_hash: Vec<u32>,
}

pub const KIND_NORMAL: u8 = 0;
pub const KIND_CONTROL: u8 = 1;
pub const KIND_USER: u8 = 2;
pub const KIND_OTHER: u8 = 3;

/// The hash of runtime/tokenizer/bpe.c, bit for bit.
pub fn merge_hash(left: u32, right: u32) -> u32 {
    left.wrapping_mul(2_654_435_761).wrapping_add(right.wrapping_mul(2_246_822_519))
}

/// FNV-1a over the bytes, the hash of the ignore_merges lookup in runtime/tokenizer/bpe.c.
pub fn vocab_hash(b: &[u8]) -> u32 {
    b.iter().fold(2_166_136_261u32, |h, &x| (h ^ u32::from(x)).wrapping_mul(16_777_619))
}

/// GPT-2 byte level BPE: the printable stand-in of every byte.
fn byte_to_char() -> Vec<char> {
    let mut bs: Vec<u32> = (u32::from(b'!')..=u32::from(b'~')).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = vec!['\0'; 256];
    for (b, c) in bs.iter().zip(cs) {
        out[*b as usize] = char::from_u32(c).expect("valid");
    }
    out
}

/// The text of the first `{{- "PREFIX...\n" }}`-style literal starting with `prefix`
/// (jinja string escapes \n, \" and \\ undone), up to the closing quote.
fn literal_after(t: &str, open: &str, prefix: &str) -> Option<String> {
    let at = t.find(&format!("{open}{prefix}"))? + open.len();
    let q = open.chars().last()?;
    let mut out = String::new();
    let mut it = t[at..].chars();
    while let Some(c) = it.next() {
        match c {
            '\\' => match it.next()? {
                'n' => out.push('\n'),
                c2 @ ('"' | '\'' | '\\') => out.push(c2),
                _ => return None,
            },
            c if c == q => return Some(out),
            c => out.push(c),
        }
    }
    None
}

/// Llama 3 (3.1, 3.2) template: BOS, a system turn that always carries the knowledge
/// cutoff and date lines, header turns, content trimmed. The date is the template's
/// fallback literal (strftime_now would make the output depend on the build day).
fn llama3_chat(t: &str, ids: &HashMap<&str, u32>) -> Result<Chat, String> {
    let need = |s: &str| if t.contains(s) { Ok(()) } else { Err(format!("chat template: Llama 3 template without {s:?}")) };
    need("{{- bos_token }}")?;
    need("'<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'+ message['content'] | trim + '<|eot_id|>'")?;
    need("{%- set system_message = messages[0]['content']|trim %}")?;
    need("{{- \"<|start_header_id|>system<|end_header_id|>\\n\\n\" }}")?;
    let cutoff = literal_after(t, "{{- \"", "Cutting Knowledge Date: ").ok_or("chat template: no knowledge cutoff line")?;
    need("{{- \"Today Date: \" + date_string + \"\\n\\n\" }}")?;
    let date = literal_after(t, "{%- set date_string = \"", "").ok_or("chat template: no date_string fallback literal")?;
    let bos = ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"];
    for b in bos {
        if !ids.contains_key(b) {
            return Err(format!("chat template: {b} is not a token"));
        }
    }
    let system = format!("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{cutoff}Today Date: {date}\n\n");
    Ok(Chat {
        default_system: format!("{system}<|eot_id|>"),
        system,
        user: "<|start_header_id|>user<|end_header_id|>\n\n".into(),
        assistant: "<|start_header_id|>assistant<|end_header_id|>\n\n".into(),
        end: "<|eot_id|>".into(),
        eot: ids["<|eot_id|>"],
        trim: true,
    })
}

fn chat_from_template(t: &str, ids: &HashMap<&str, u32>) -> Result<Chat, String> {
    if t.contains("<|start_header_id|>") && t.contains("<|eot_id|>") {
        return llama3_chat(t, ids);
    }
    let has = |s: &str| t.contains(s);
    // Qwen3.5: content rendered by a macro and trimmed; the generation prompt opens an
    // empty think block unless enable_thinking is true (the decision models' layout)
    let qwen35 = has("{%- set content = render_content(message.content, true)|trim %}")
        && has("{{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}")
        && has("{{- '<|im_start|>assistant\\n' }}")
        && has("{%- if enable_thinking is defined and enable_thinking is true %}")
        && has("{{- '<think>\\n\\n</think>\\n\\n' }}");
    let chatml = has("<|im_start|>")
        && has("<|im_end|>")
        && (has("'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'")
            || has("'<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n'")
            // Qwen3-ASR: the turn in two statements
            || (has("{{- '<|im_start|>' + message.role + '\\n' -}}") && has("{{- message.content + '<|im_end|>\\n' -}}"))
            || qwen35);
    if !chatml {
        return Err("chat template: only ChatML templates are supported (no '<|im_start|>' + role + content + '<|im_end|>' pattern found)".into());
    }
    let eot = *ids.get("<|im_end|>").ok_or("chat template: <|im_end|> is not a token")?;
    if !ids.contains_key("<|im_start|>") {
        return Err("chat template: <|im_start|> is not a token".into());
    }
    // default system turn: the first literal "<|im_start|>system" NL text "<|im_end|>"
    // whose text is a plain literal (no quotes, no expressions)
    let mut default_system = String::new();
    let head = "<|im_start|>system";
    let mut from = 0;
    while let Some(p) = t[from..].find(head) {
        let at = from + p + head.len();
        from = at;
        let rest = &t[at..];
        let body = if let Some(r) = rest.strip_prefix('\n') {
            r
        } else if let Some(r) = rest.strip_prefix("\\n") {
            r
        } else {
            continue;
        };
        let Some(end) = body.find("<|im_end|>") else { continue };
        let text = &body[..end];
        if text.is_empty() || text.contains(['\'', '"', '{', '}', '+']) || text.contains("\\n") {
            continue;
        }
        default_system = format!("<|im_start|>system\n{text}<|im_end|>\n");
        break;
    }
    Ok(Chat {
        system: "<|im_start|>system\n".into(),
        user: "<|im_start|>user\n".into(),
        assistant: if qwen35 { "<|im_start|>assistant\n<think>\n\n</think>\n\n".into() } else { "<|im_start|>assistant\n".into() },
        end: "<|im_end|>\n".into(),
        default_system,
        eot,
        trim: qwen35,
    })
}

pub fn build(t: &Tokenizer) -> Result<TokIr, String> {
    if t.model != "gpt2" {
        return Err(format!("tokenizer model '{}' is not supported (supported: gpt2 byte level BPE)", t.model));
    }
    let pre = match t.pre.as_deref() {
        Some("smollm") => PreTok::Smollm,
        Some("qwen2") => PreTok::Qwen2,
        Some("llama-bpe") => PreTok::Llama3,
        Some("soprano") => PreTok::Soprano,
        Some("qwen35") => PreTok::Qwen35,
        other => return Err(format!("pre-tokenizer {other:?} is not supported (supported: smollm, qwen2, llama-bpe, soprano, qwen35)")),
    };
    if t.add_eos == Some(true) {
        return Err("tokenizers that add EOS are not supported".into());
    }
    let n = t.tokens.len();
    let vocab = u32::try_from(n).map_err(|_| "vocabulary too large")?;
    let types = t.token_types.clone().unwrap_or_else(|| vec![1; n]);
    let eos = t.eos_id.ok_or("tokenizer has no EOS token")?;
    if eos >= vocab {
        return Err(format!("EOS id {eos} out of range"));
    }

    let raw = pre == PreTok::Soprano; // token text is raw UTF-8, no byte level mapping
    let unk = match (raw, t.unk_id) {
        (false, _) => 0,
        (true, Some(u)) if u < vocab => u,
        (true, _) => return Err("soprano tokenizer without a valid unknown token".into()),
    };
    let tts = if raw {
        let find = |name: &str| {
            t.tokens.iter().position(|s| s == name).map(|i| i as u32).ok_or_else(|| format!("soprano tokenizer without the {name} token"))
        };
        Some([find("[TEXT]")?, find("[START]")?])
    } else {
        None
    };
    let b2c = byte_to_char();
    let c2b: HashMap<char, u8> = b2c.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
    let mut ids: HashMap<&str, u32> = HashMap::with_capacity(n);
    let mut offsets = Vec::with_capacity(n + 1);
    let mut bytes = Vec::new();
    let mut kind = Vec::with_capacity(n);
    for (i, (s, ty)) in t.tokens.iter().zip(&types).enumerate() {
        if ids.insert(s.as_str(), i as u32).is_some() {
            return Err(format!("token text {s:?} appears twice"));
        }
        offsets.push(u32::try_from(bytes.len()).map_err(|_| "token bytes over 4 GiB")?);
        let k = match ty {
            1 | 6 => KIND_NORMAL,
            3 => KIND_CONTROL,
            4 => KIND_USER,
            _ => KIND_OTHER,
        };
        kind.push(k);
        // normal tokens: undo the byte level mapping; a token with a character outside
        // the mapping can never come out of BPE, keep its text for detokenizing
        let decoded: Option<Vec<u8>> = if k == KIND_NORMAL && !raw { s.chars().map(|c| c2b.get(&c).copied()).collect() } else { None };
        bytes.extend(decoded.unwrap_or_else(|| s.as_bytes().to_vec()));
    }
    offsets.push(u32::try_from(bytes.len()).map_err(|_| "token bytes over 4 GiB")?);

    // A byte without a token stays a symbol that no merge touches (merge parts are
    // tokens, checked below); llama.cpp then looks up each UTF-8 byte of its stand-in
    // character as a one byte token, finds none, and drops it. Check that it finds none.
    let mut byte_token = Vec::with_capacity(256);
    if raw {
        // a symbol is one character; the C side looks up ASCII ones in this table and
        // takes every other one for a symbol without a token
        byte_token = vec![u32::MAX; 256];
        for (i, s) in t.tokens.iter().enumerate() {
            let mut cs = s.chars();
            if let (Some(c), None) = (cs.next(), cs.next()) {
                if !c.is_ascii() {
                    return Err(format!("token {i} {s:?} is one non ASCII character; not supported"));
                }
                byte_token[c as usize] = i as u32;
            }
        }
    }
    for c in b2c.iter().filter(|_| !raw) {
        let s = c.to_string();
        match ids.get(s.as_str()) {
            Some(id) => byte_token.push(*id),
            None => {
                if s.bytes().any(|x| t.tokens.iter().any(|tk| tk.as_bytes() == [x])) {
                    return Err(format!("byte stand-in {c:?} has no token but one of its UTF-8 bytes does; not supported"));
                }
                byte_token.push(u32::MAX);
            }
        }
    }

    // merges: rank = position in the list, first occurrence wins (llama.cpp)
    let mut pairs: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(t.merges.len());
    let mut seen: HashMap<(u32, u32), ()> = HashMap::with_capacity(t.merges.len());
    for (rank, m) in t.merges.iter().enumerate() {
        let sp = m.char_indices().skip(1).find(|&(_, c)| c == ' ').map(|(i, _)| i).ok_or_else(|| format!("merge {rank} {m:?} has no space"))?;
        let (l, r) = (&m[..sp], &m[sp + 1..]);
        let get = |s: &str| ids.get(s).copied().ok_or_else(|| format!("merge {rank} {m:?}: {s:?} is not a token"));
        let (li, ri) = (get(l)?, get(r)?);
        let res = get(&format!("{l}{r}"))?;
        if seen.insert((li, ri), ()).is_none() {
            pairs.push((li, ri, rank as u32, res));
        }
    }
    let slots = (pairs.len() * 5 / 4 + 1).next_power_of_two().max(16);
    let mask = (slots - 1) as u32;
    let mut merges = vec![0u32; slots * 4];
    for s in 0..slots {
        merges[s * 4] = u32::MAX;
    }
    for &(l, r, rank, res) in &pairs {
        let mut h = merge_hash(l, r) & mask;
        while merges[h as usize * 4] != u32::MAX {
            h = (h + 1) & mask;
        }
        merges[h as usize * 4..h as usize * 4 + 4].copy_from_slice(&[l, r, rank, res]);
    }

    let chat = match (t.chat_template.as_deref(), raw) {
        (Some(template), _) => chat_from_template(template, &ids)?,
        // a speech model: no conversation, every chat piece is empty
        (None, true) => Chat { system: String::new(), user: String::new(), assistant: String::new(), end: String::new(), default_system: String::new(), eot: eos, trim: false },
        (None, false) => return Err("tokenizer has no chat template".into()),
    };

    let len = |i: u32| offsets[i as usize + 1] - offsets[i as usize];
    let text = |i: u32| &bytes[offsets[i as usize] as usize..offsets[i as usize + 1] as usize];
    let pieces = [&chat.system, &chat.user, &chat.assistant, &chat.end, &chat.default_system];
    let in_chat = |i: u32| pieces.iter().any(|p| !text(i).is_empty() && p.as_bytes().windows(text(i).len()).any(|w| w == text(i)));
    let mut special: Vec<u32> = (0..vocab).filter(|&i| kind[i as usize] == KIND_USER || (kind[i as usize] == KIND_CONTROL && in_chat(i))).collect();
    special.sort_by(|&a, &b| len(b).cmp(&len(a)).then(a.cmp(&b)));
    if special.iter().any(|&i| len(i) == 0) {
        return Err("a special token has empty text".into());
    }
    // add_bos: llama.cpp puts BOS before the text; m_tokenize never adds it, so it is
    // only supported when the chat pieces that open every conversation start with it
    if t.add_bos == Some(true) {
        let bos = t.bos_id.ok_or("add_bos is set but there is no BOS token")?;
        let text = t.tokens.get(bos as usize).ok_or("BOS id out of range")?;
        if !chat.system.starts_with(text.as_str()) || !chat.default_system.starts_with(text.as_str()) {
            return Err("add_bos is set but the chat template does not open with BOS: not supported".into());
        }
    }

    // ignore_merges: llama.cpp emits a piece as one token when its byte level text is a
    // token's text; key = the bytes that text stands for (no key if it has characters
    // outside the byte mapping: no piece can produce it)
    let mut vtab = vec![];
    if pre == PreTok::Llama3 {
        let slots = (n * 2).next_power_of_two();
        let mask = (slots - 1) as u32;
        vtab = vec![u32::MAX; slots];
        for (i, s) in t.tokens.iter().enumerate() {
            let Some(key) = s.chars().map(|c| c2b.get(&c).copied()).collect::<Option<Vec<u8>>>() else { continue };
            // the C lookup compares the piece with the token's stored bytes
            if key.is_empty() || key[..] != bytes[offsets[i] as usize..offsets[i + 1] as usize] {
                return Err(format!("token {i} {s:?}: byte level text does not match its bytes; ignore_merges not supported"));
            }
            let mut h = vocab_hash(&key) & mask;
            while vtab[h as usize] != u32::MAX {
                h = (h + 1) & mask;
            }
            vtab[h as usize] = i as u32;
        }
    }

    let audio = match (ids.get("<|audio_start|>"), ids.get("<|audio_end|>")) {
        (Some(&a), Some(&b)) => Some([a, b]),
        _ => None,
    };
    let vision = match (ids.get("<|vision_start|>"), ids.get("<|vision_end|>")) {
        (Some(&a), Some(&b)) => Some([a, b]),
        _ => None,
    };
    Ok(TokIr { pre, vocab, eos, unk, tts, audio, vision, chat, offsets, bytes, kind, byte_token, merges, n_merges: pairs.len() as u32, special, vocab_hash: vtab })
}

fn le(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl TokIr {
    /// (name, bytes) of every table, in weights.bin order.
    pub fn blobs(&self) -> Vec<(&'static str, Vec<u8>)> {
        vec![
            ("tok_offsets", le(&self.offsets)),
            ("tok_merges", le(&self.merges)),
            ("tok_byte", le(&self.byte_token)),
            ("tok_special", le(&self.special)),
            ("tok_kind", self.kind.clone()),
            ("tok_bytes", self.bytes.clone()),
            ("tok_vocab", le(&self.vocab_hash)),
        ]
    }

    /// Constants for model.h.
    pub fn defines(&self) -> Vec<(&'static str, i64)> {
        vec![
            ("M_TOK_PRE", self.pre.c_id()),
            ("M_TOK_EOS", self.eos.into()),
            ("M_TOK_EOT", self.chat.eot.into()),
            ("M_TOK_UNK", self.unk.into()),
            ("M_TOK_MERGE_MASK", (self.merges.len() / 4 - 1) as i64),
            ("M_TOK_N_SPECIAL", self.special.len() as i64),
            ("M_TOK_VOCAB_MASK", self.vocab_hash.len().max(1) as i64 - 1),
        ]
    }

    pub fn dump(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "tokenizer gpt2 pre={:?} vocab={} eos={} eot={}", self.pre, self.vocab, self.eos, self.chat.eot);
        let _ = writeln!(s, "  merges {} in {} slots, special {}, token bytes {}", self.n_merges, self.merges.len() / 4, self.special.len(), self.bytes.len());
        for (name, v) in [("system", &self.chat.system), ("user", &self.chat.user), ("assistant", &self.chat.assistant), ("end", &self.chat.end), ("default_system", &self.chat.default_system)] {
            let _ = writeln!(s, "  chat {name:<15} {v:?}");
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Tokenizer {
        let b2c = byte_to_char();
        let mut tokens: Vec<String> = b2c.iter().map(|c| c.to_string()).collect();
        tokens[4] = "<unused>".into(); // byte 0x04 has no token
        tokens.extend(["he", "ll", "hell", "hello", "<|im_start|>", "<|im_end|>", "<tool>"].map(String::from));
        let mut types = vec![1; tokens.len()];
        let n = types.len();
        types[n - 3] = 3;
        types[n - 2] = 3;
        types[n - 1] = 4;
        Tokenizer {
            model: "gpt2".into(),
            pre: Some("qwen2".into()),
            tokens,
            token_types: Some(types),
            scores: None,
            merges: ["h e", "l l", "he ll", "hell o", "h e"].map(String::from).to_vec(),
            bos_id: None,
            eos_id: Some(n as u32 - 2),
            unk_id: None,
            pad_id: None,
            add_bos: Some(false),
            add_eos: None,
            chat_template: Some(
                "{%- for message in messages %}{{- '<|im_start|>system\\nYou are tiny.<|im_end|>\\n' }}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}{%- endfor %}".into(),
            ),
        }
    }

    fn lookup(t: &TokIr, l: u32, r: u32) -> Option<(u32, u32)> {
        let mask = (t.merges.len() / 4 - 1) as u32;
        let mut h = merge_hash(l, r) & mask;
        loop {
            let s = &t.merges[h as usize * 4..h as usize * 4 + 4];
            if s[0] == u32::MAX {
                return None;
            }
            if s[0] == l && s[1] == r {
                return Some((s[2], s[3]));
            }
            h = (h + 1) & mask;
        }
    }

    #[test]
    fn builds_tables_and_chat() {
        let t = build(&tiny()).unwrap();
        let byte = |c: u8| t.byte_token[c as usize];
        assert_eq!(lookup(&t, byte(b'h'), byte(b'e')), Some((0, 256)));
        assert_eq!(lookup(&t, 256, 257), Some((2, 258)));
        assert_eq!(lookup(&t, byte(b'e'), byte(b'h')), None);
        assert_eq!(t.n_merges, 4, "duplicate merge kept once");
        assert_eq!(t.byte_token[4], u32::MAX, "byte without a token");
        // special: longest first, control and user defined
        assert_eq!(t.special, vec![260, 261, 262]);
        assert_eq!(t.chat.default_system, "<|im_start|>system\nYou are tiny.<|im_end|>\n");
        assert_eq!(t.chat.eot, 261);
        // bytes of a normal token are raw bytes: 'Ġ' is the space byte
        let sp = t.byte_token[b' ' as usize] as usize;
        assert_eq!(&t.bytes[t.offsets[sp] as usize..t.offsets[sp + 1] as usize], b" ");
    }

    #[test]
    fn chatml_in_two_statements() {
        let ids: HashMap<&str, u32> = [("<|im_start|>", 1), ("<|im_end|>", 2)].into_iter().collect();
        let t = "{%- for message in messages -%}\n{{- '<|im_start|>' + message.role + '\\n' -}}\n{{- message.content + '<|im_end|>\\n' -}}\n{%- endfor -%}";
        let c = chat_from_template(t, &ids).unwrap();
        assert_eq!((c.user.as_str(), c.end.as_str(), c.eot), ("<|im_start|>user\n", "<|im_end|>\n", 2));
        assert!(chat_from_template("{{- message.content + '<|im_end|>\\n' -}}", &ids).is_err());
    }

    #[test]
    fn soprano_is_raw_text_without_chat() {
        let mut tokens: Vec<String> = ["[UNK]", "[TEXT]", "[START]", "[STOP]", " ", "a", "b", "é"].map(String::from).to_vec();
        tokens.push("ab".into());
        let mut types = vec![3, 3, 3, 3, 1, 1, 1, 1, 1];
        let t = Tokenizer {
            model: "gpt2".into(),
            pre: Some("soprano".into()),
            tokens: tokens.clone(),
            token_types: Some(types.clone()),
            scores: None,
            merges: vec!["a b".into()],
            bos_id: Some(3),
            eos_id: Some(3),
            unk_id: Some(0),
            pad_id: Some(3),
            add_bos: None,
            add_eos: None,
            chat_template: None,
        };
        // one non ASCII character token: the C side has no table for it
        assert!(build(&t).unwrap_err().contains("non ASCII"));
        let mut t = t;
        t.tokens[7] = "cd".into();
        let x = build(&t).unwrap();
        assert_eq!((x.unk, x.tts), (0, Some([1, 2])));
        assert_eq!((x.byte_token[b'a' as usize], x.byte_token[b' ' as usize], x.byte_token[b'c' as usize]), (5, 4, u32::MAX));
        assert_eq!(lookup(&x, 5, 6), Some((0, 8)));
        // raw text, not byte level: ' ' is stored as itself
        assert_eq!(&x.bytes[x.offsets[4] as usize..x.offsets[5] as usize], b" ");
        // no chat template: empty pieces, nothing to cut out, EOT is EOS
        assert!(x.special.is_empty() && x.chat.user.is_empty() && x.chat.eot == 3);
        types[1] = 4; // a user defined token is still cut out
        t.token_types = Some(types);
        assert_eq!(build(&t).unwrap().special, vec![1]);
        t.unk_id = None;
        assert!(build(&t).unwrap_err().contains("unknown token"));
    }

    #[test]
    fn unsupported_inputs_are_errors() {
        let mut x = tiny();
        x.pre = Some("llama3".into());
        assert!(build(&x).unwrap_err().contains("llama3"));
        let mut x = tiny();
        x.chat_template = Some("{{ messages }}".into());
        assert!(build(&x).unwrap_err().contains("ChatML"));
        let mut x = tiny();
        x.merges.push("zz q".into());
        assert!(build(&x).unwrap_err().contains("is not a token"));
    }
}
