//! `ggufc` command line: inspect, convert, build, verify.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::process::ExitCode;

use ggufc_gguf::{Gguf, Value};
use ggufc_ir::kernel::{self, LowerCfg};

mod sdcard;
mod target;
use target::Target;

const USAGE: &str = "usage:
  ggufc inspect <model.gguf> [--all-keys | --tensors-tsv]
  ggufc convert <model.gguf> --target <profile.toml> --ctx <n> -o <dir> [--cores <n>] [--dump-ir <pass>]
                [--mmproj <decoder.gguf> [--voice-chunk <rows>]] [--mmproj <encoder.gguf> [--hear-max-s <s>]]
                [--voice <tts.gguf> --mmproj <decoder.gguf> [--voice-ctx <n>]]
                [--hear <asr.gguf> --hear-mmproj <encoder.gguf> [--hear-ctx <n>] [--hear-max-s <s>] [--hear-cores <n>]]
                [--mmproj <vision.gguf> [--image-size <w>x<h>] [--decide <heads.gguf>]]
      --mmproj adds the speech decoder of a TTS model (Soprano's mmproj GGUF):
      m_voice_* turns the model's hidden states into PCM; --voice-chunk <rows>
      (default 32, a multiple of 4) trades first-audio latency for speed
      or the audio encoder of a speech recognizer (Qwen3-ASR's mmproj GGUF): m_hear_encode
      turns 16 kHz PCM into embeddings for m_eval_embd; --hear-max-s <s> (default 30)
      bounds the input
      or the vision tower of a vision language model (Qwen3.5's mmproj GGUF): m_see_encode
      turns one RGB8 frame of --image-size (default 512x512) into rows for m_eval_image;
      --decide adds Vision-Jev's decision heads (a GGUF from tools/vjev_heads.py):
      m_decide_frame, then m_decide_noul per yes/no question about the frame
      --voice adds a TTS model next to the chat model (in <dir>/voice, names tts_*):
      the demo speaks with /say and /voice
      --hear adds a speech recognizer next to the chat model (in <dir>/hear, names
      asr_*; --hear-ctx default 512, --hear-max-s default 15): the demo and the image
      take a spoken question with /listen (with --voice too: a voice agent)
      --cores overrides the profile's cores (matmuls split over n cores)
  ggufc build   <dir> [--dump] [--freestanding]
  ggufc verify  <dir> --tag f32|q8_0|q4_k_m [--ref <refdir>] [--json <file>] [--freestanding]
      builds the logits dump binary and compares it with the llama.cpp reference
      logits in <refdir>/<tag> (default tests/parity/out; python: $GGUFC_PYTHON,
      default python3)
  ggufc image   <dir>
      builds build/image/model.img, the model as an arm64 kernel (needs a target
      profile with platform = \"image\"), and prints its section sizes
  ggufc sdcard  -o <card.img> [--label <name>] <file | name=file>...
      a disk image (MBR + one FAT32 partition) holding the files in its root
      directory, for an SD card or USB stick: e.g. model.img and boot.scr for U-Boot,
      or the Raspberry Pi firmware, config.txt and model.img. name=file stores the
      file under another name. Write it with dd or any SD card writer
  ggufc bench   <dir> --against <model.gguf> [--threads <n>] [--runs <n>] [--json <resultsdir>]
                [--prompt <file>]
      the compiled model against llama.cpp on the same GGUF, prompt and threads (the
      build's core count; --threads, if given, must match it):
      decode and prefill tok/s, time to first token from process start, peak RSS,
      code and weights size; median of the runs (default 3), raw JSON written to
      <resultsdir> (default bench/results). llama.cpp: $LLAMA_DIR/build-cpu

passes for --dump-ir: template, infer_shapes, fold_constants, tie_weights,
plan_kv_cache, lower, plan_memory, plan_cores, tokenizer, plan_weights (prints the IR after
it and stops)
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let res = match args.first().map(String::as_str) {
        Some("inspect") => inspect(&args[1..]),
        Some("convert") => convert(&args[1..]).map(|_| ()),
        Some("build") => build(&args[1..]),
        Some("verify") => verify(&args[1..]),
        Some("bench") => bench(&args[1..]),
        Some("image") => image(&args[1..]),
        Some("sdcard") => sdcard_cmd(&args[1..]),
        Some("-h" | "--help") | None => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Some(cmd) => Err(format!("unknown command '{cmd}'\n{USAGE}")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ggufc: {e}");
            ExitCode::FAILURE
        }
    }
}

fn short(v: &Value) -> String {
    match v {
        Value::Str(s) if s.len() > 60 => format!("{:?}... ({} bytes)", &s[..s.floor_char_boundary(60)], s.len()),
        Value::Str(s) => format!("{s:?}"),
        Value::Array { items, .. } => {
            let first: Vec<String> = items.iter().take(3).map(short).collect();
            format!("[{}{}] ({} items)", first.join(", "), if items.len() > 3 { ", ..." } else { "" }, items.len())
        }
        Value::F32(x) => format!("{x}"),
        Value::F64(x) => format!("{x}"),
        Value::Bool(b) => format!("{b}"),
        v => v.as_i64().map(|n| n.to_string()).or(v.as_u64().map(|n| n.to_string())).unwrap_or_default(),
    }
}

fn mib(n: u64) -> String {
    format!("{:.2} MiB", n as f64 / (1u64 << 20) as f64)
}

fn inspect(args: &[String]) -> Result<(), String> {
    let mut path = None;
    let mut all_keys = false;
    let mut tsv = false;
    for a in args {
        match a.as_str() {
            "--all-keys" => all_keys = true,
            "--tensors-tsv" => tsv = true,
            s if s.starts_with('-') => return Err(format!("unknown option '{s}'\n{USAGE}")),
            s if path.is_none() => path = Some(s),
            s => return Err(format!("unexpected argument '{s}'\n{USAGE}")),
        }
    }
    let path = path.ok_or_else(|| format!("missing <model.gguf>\n{USAGE}"))?;
    let g = Gguf::open(path).map_err(|e| e.to_string())?;
    let file_len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if tsv {
        // name, type, dims, absolute file offset, bytes: for diffing against other readers
        for t in g.tensors() {
            let dims = t.dims.iter().map(u64::to_string).collect::<Vec<_>>().join(" x ");
            println!("{}\t{}\t{}\t{}\t{}", t.name, t.ty.name(), dims, g.data_offset + t.offset, t.n_bytes);
        }
        return Ok(());
    }
    let arch = g.architecture().map_err(|e| e.to_string())?;

    println!("file          {path}");
    println!("gguf          v{}, {} keys, {} tensors, alignment {}, data at byte {}", g.version, g.metadata().len(), g.tensors().len(), g.alignment, g.data_offset);
    println!("size          {} ({} bytes), tensor data {}", mib(file_len), file_len, mib(g.tensor_bytes()));
    println!("architecture  {arch}");
    if let Ok(name) = g.get_str("general.name") {
        println!("name          {name}");
    }

    println!("\nhyperparameters ({arch}.*)");
    let prefix = format!("{arch}.");
    for (k, v) in g.metadata() {
        if k.starts_with(&prefix) {
            println!("  {:<44} {}", k, short(v));
        }
    }

    match g.tokenizer() {
        Ok(t) => {
            println!("\ntokenizer");
            println!("  model {}, pre {}, vocab {}, merges {}", t.model, t.pre.as_deref().unwrap_or("-"), t.tokens.len(), t.merges.len());
            let id = |x: Option<u32>| x.map(|i| format!("{i} {:?}", t.tokens[i as usize])).unwrap_or_else(|| "-".into());
            println!("  bos {}, eos {}, unk {}, pad {}", id(t.bos_id), id(t.eos_id), id(t.unk_id), id(t.pad_id));
            println!("  add_bos {:?}, add_eos {:?}", t.add_bos, t.add_eos);
            println!("  chat template {}", t.chat_template.map(|c| format!("{} bytes", c.len())).unwrap_or_else(|| "none".into()));
        }
        Err(e) => println!("\ntokenizer     {e}"),
    }

    if all_keys {
        println!("\nall keys");
        for (k, v) in g.metadata() {
            println!("  {:<44} {:<7} {}", k, v.type_name(), short(v));
        }
    }

    let total = g.tensor_bytes().max(1);
    println!("\ntensors");
    println!("  {:<36} {:<6} {:>20} {:>14} {:>7}", "name", "type", "shape", "bytes", "share");
    for t in g.tensors() {
        let shape = t.dims.iter().map(u64::to_string).collect::<Vec<_>>().join(" x ");
        println!("  {:<36} {:<6} {:>20} {:>14} {:>6.2}%", t.name, t.ty.name(), shape, t.n_bytes, 100.0 * t.n_bytes as f64 / total as f64);
    }
    let mut by_type: BTreeMap<_, (usize, u64)> = BTreeMap::new();
    for t in g.tensors() {
        let e = by_type.entry(t.ty).or_default();
        e.0 += 1;
        e.1 += t.n_bytes;
    }
    println!("\nby type");
    for (ty, (n, bytes)) in &by_type {
        println!(
            "  {:<6} {:>4} tensors {:>14} bytes {:>6.2}%{}",
            ty.name(),
            n,
            bytes,
            100.0 * *bytes as f64 / total as f64,
            if ty.supported() { "" } else { "  (not supported by convert)" }
        );
    }
    Ok(())
}

/// Splits `args` into positionals and `--flag value` options; `bools` take no value.
fn opts(args: &[String], with_value: &[&str], bools: &[&str]) -> Result<(Vec<String>, BTreeMap<String, String>), String> {
    let (mut pos, mut o) = (vec![], BTreeMap::new());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if with_value.contains(&a.as_str()) {
            let v = it.next().ok_or(format!("{a} needs a value"))?;
            if o.insert(a.clone(), v.clone()).is_some() {
                return Err(format!("{a} given twice"));
            }
        } else if bools.contains(&a.as_str()) {
            o.insert(a.clone(), String::new());
        } else if a.starts_with('-') {
            return Err(format!("unknown option {a}\n{USAGE}"));
        } else {
            pos.push(a.clone());
        }
    }
    Ok((pos, o))
}

/// Converts one model; returns the bytes it needs in RAM next to another model (weights,
/// context, decoder state and the say.c statics), for a chat + voice image.
fn convert(args: &[String]) -> Result<u64, String> {
    let (pos, o) = opts(args, &["--target", "--ctx", "-o", "--dump-ir", "--cores", "--mmproj", "--voice-chunk", "--voice", "--voice-ctx", "--prefix", "--hear-max-s", "--hear", "--hear-mmproj", "--hear-ctx", "--hear-cores", "--image-size", "--decide"], &[])?;
    let [gguf_path] = pos.as_slice() else { return Err(format!("convert takes one GGUF file\n{USAGE}")) };
    let tpath = o.get("--target").ok_or("convert needs --target")?;
    let ctx: u32 = o.get("--ctx").ok_or("convert needs --ctx")?.parse().map_err(|_| "--ctx must be a positive integer")?;
    let dump = o.get("--dump-ir").map(String::as_str);
    let out_dir = match (o.get("-o"), dump) {
        (Some(d), _) => Some(std::path::PathBuf::from(d)),
        (None, Some(_)) => None,
        (None, None) => return Err("convert needs -o <dir>".into()),
    };
    let tgt = Target::parse(&std::fs::read_to_string(tpath).map_err(|e| format!("{tpath}: {e}"))?).map_err(|e| format!("{tpath}: {e}"))?;
    let mut tgt = tgt;
    if let Some(n) = o.get("--cores") {
        tgt.cores = n.parse().ok().filter(|n| (1..=64).contains(n)).ok_or(format!("--cores {n}: must be in 1..64"))?;
        if let Some(i) = tgt.image.as_ref().filter(|i| !i.cpus.is_empty() && tgt.cores as usize > i.cpus.len()) {
            return Err(format!("--cores {n}: the profile's cpus lists {} CPUs", i.cpus.len()));
        }
    }
    let g = Gguf::open(gguf_path).map_err(|e| e.to_string())?;

    let mut m = ggufc_arch::build(&g, ctx)?;
    if dump == Some("template") {
        print!("{}", m.dump());
        return Ok(0);
    }
    for name in ggufc_ir::passes::PASSES {
        m = ggufc_ir::passes::run(name, m).map_err(|e| format!("{name}: {e}"))?;
        if dump == Some(name) {
            print!("{}", m.dump());
            return Ok(0);
        }
    }
    let cfg = LowerCfg { isa: tgt.isa, cores: tgt.cores, ubatch: tgt.ubatch, align: tgt.align };
    let mut k = kernel::lower(&m, &cfg)?;
    if dump == Some("lower") {
        print!("{}", k.dump());
        return Ok(0);
    }
    k = kernel::plan_memory(k).map_err(|e| format!("plan_memory: {e}"))?;
    if dump == Some("plan_memory") {
        print!("{}", k.dump());
        return Ok(0);
    }
    k = kernel::plan_cores(k).map_err(|e| format!("plan_cores: {e}"))?;
    if dump == Some("plan_cores") {
        print!("{}", k.dump());
        return Ok(0);
    }
    let tok = ggufc_ir::tok::build(&g.tokenizer().map_err(|e| e.to_string())?).map_err(|e| format!("tokenizer: {e}"))?;
    if dump == Some("tokenizer") {
        print!("{}", tok.dump());
        return Ok(0);
    }
    k = kernel::add_tokenizer(k, tok)?;
    // chat + voice: the TTS model and its decoder go to <out>/voice, with tts_ names
    let voice_sub = o.get("--voice");
    if voice_sub.is_some() && !o.contains_key("--mmproj") {
        return Err("--voice needs --mmproj (the TTS model's speech decoder)".into());
    }
    // voice agent: the speech recognizer and its encoder go to <out>/hear, with asr_ names
    let hear_sub = o.get("--hear");
    if hear_sub.is_some() != o.contains_key("--hear-mmproj") {
        return Err("--hear and --hear-mmproj go together (the speech recognizer and its audio encoder)".into());
    }
    let voice_g = match o.get("--mmproj").filter(|_| voice_sub.is_none()) {
        Some(p) => Some(Gguf::open(p).map_err(|e| format!("{p}: {e}"))?),
        None => None,
    };
    let kind = voice_g.as_ref().map(ggufc_arch::mmproj_kind).transpose()?;
    let hear_g = kind == Some("hear");
    if o.contains_key("--image-size") && kind != Some("see") {
        return Err("--image-size needs --mmproj with a vision tower".into());
    }
    if let (Some(sg), Some("see")) = (&voice_g, kind) {
        let size = o.get("--image-size").map_or("512x512", String::as_str);
        let (w, h) = size
            .split_once('x')
            .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)))
            .ok_or_else(|| format!("--image-size {size}: expected <width>x<height>"))?;
        let sm = ggufc_ir::see::check(ggufc_arch::build_see(sg, w, h)?, k.hp.dim)?;
        let v = ggufc_ir::see::lower(sm, tgt.isa, k.cfg.cores)?;
        if dump == Some("see") {
            print!("{}", v.dump());
            return Ok(0);
        }
        k = kernel::add_see(k, v)?;
    } else if let (Some(hg), true) = (&voice_g, hear_g) {
        let hm = ggufc_ir::hear::check(ggufc_arch::build_hear(hg)?, k.hp.dim)?;
        let secs: u32 = match o.get("--hear-max-s").filter(|_| hear_sub.is_none()) {
            Some(c) => c.parse().map_err(|_| format!("--hear-max-s {c}: not a number"))?,
            None => HEAR_MAX_S,
        };
        let rate = hm.hp.rate;
        let h = ggufc_ir::hear::lower(hm, tgt.isa, secs.checked_mul(rate).ok_or("--hear-max-s: too long")?, k.cfg.cores)?;
        if dump == Some("hear") {
            print!("{}", h.dump());
            return Ok(0);
        }
        k = kernel::add_hear(k, h)?;
    } else if let Some(vg) = &voice_g {
        let vm = ggufc_ir::voc::check(ggufc_arch::build_voice(vg)?, k.hp.dim)?;
        let chunk = match o.get("--voice-chunk") {
            Some(c) => c.parse().map_err(|_| format!("--voice-chunk {c}: not a number"))?,
            None => VOICE_CHUNK,
        };
        let v = ggufc_ir::voc::lower(vm, tgt.isa, chunk)?;
        if dump == Some("voice") {
            print!("{}", v.dump());
            return Ok(0);
        }
        k = kernel::add_voice(k, v)?;
    }
    let heads_g = match o.get("--decide") {
        Some(p) => Some(Gguf::open(p).map_err(|e| format!("{p}: {e}"))?),
        None => None,
    };
    if let Some(hg) = &heads_g {
        let d = ggufc_ir::decide::lower(ggufc_arch::build_decide(hg)?, k.hp.dim)?;
        if dump == Some("decide") {
            print!("{}", d.dump());
            return Ok(0);
        }
        k = kernel::add_decide(k, d)?;
    }
    k = kernel::plan_weights(k).map_err(|e| format!("plan_weights: {e}"))?;
    if dump == Some("plan_weights") {
        print!("{}", k.dump());
        return Ok(0);
    }
    if let Some(d) = dump {
        return Err(format!("unknown pass '{d}' for --dump-ir"));
    }
    let out_dir = out_dir.expect("checked above");

    let mut voice_need = 0u64;
    if let (Some(v), dir) = (voice_sub, &out_dir) {
        let mut a = vec![v.clone(), "--target".into(), tpath.clone(), "--cores".into(), "1".into(), "--prefix".into(), "tts".into()];
        a.extend(["--ctx".into(), o.get("--voice-ctx").cloned().unwrap_or_else(|| "512".into())]);
        a.extend(["--mmproj".into(), o["--mmproj"].clone(), "-o".into(), dir.join("voice").to_string_lossy().into_owned()]);
        if let Some(c) = o.get("--voice-chunk") {
            a.extend(["--voice-chunk".into(), c.clone()]);
        }
        voice_need = convert(&a)?;
    }
    if let (Some(h), dir) = (hear_sub, &out_dir) {
        let hc = o.get("--hear-cores").cloned().unwrap_or_else(|| "1".into());
        if hc.parse::<u32>().map_or(true, |n| n == 0) {
            return Err(format!("--hear-cores {hc}: not a core count"));
        }
        if tgt.image.is_some() && hc != "1" {
            return Err(format!("--hear-cores {hc}: a multicore recognizer is for hosted targets only (target {} builds an image)", tgt.name));
        }
        let mut a = vec![h.clone(), "--target".into(), tpath.clone(), "--cores".into(), hc, "--prefix".into(), "asr".into()];
        a.extend(["--ctx".into(), o.get("--hear-ctx").cloned().unwrap_or_else(|| "512".into())]);
        a.extend(["--hear-max-s".into(), o.get("--hear-max-s").cloned().unwrap_or_else(|| HEAR_SUB_MAX_S.to_string())]);
        a.extend(["--mmproj".into(), o["--hear-mmproj"].clone(), "-o".into(), dir.join("hear").to_string_lossy().into_owned()]);
        voice_need += convert(&a)?;
    }
    if tgt.image.is_some() && k.weights_external {
        return Err(format!(
            "target {}: weights.bin is {} bytes, over the {} byte link limit; kernel images need smaller weights (quantize the model)",
            tgt.name,
            k.weights_bytes.unwrap_or(0),
            ggufc_ir::kernel::LINK_LIMIT
        ));
    }
    if let (Some(img), Some(ram)) = (&tgt.image, tgt.ram_bytes) {
        // load offset + weights + model context + a stack per core; code and tables come on top
        let need = (img.load_addr - img.ram_base) + k.weights_bytes.unwrap_or(0) + k.ctx_bytes() + voice_bytes(&k) + voice_need + img.stack_bytes * (u64::from(tgt.cores) + u64::from(!img.cpus.is_empty()));
        if need > ram {
            return Err(format!("target {}: the image needs at least {need} bytes of RAM, ram_bytes is {ram}", tgt.name));
        }
    }
    // boot.cmd's initrd address: above the linked image (+ 32 MiB for code, tables and
    // alignment), 2 MiB aligned; the weights must fit in RAM there too
    if let (Some(img), Some(ram)) = (tgt.image.as_mut(), tgt.ram_bytes) {
        const MIB2: u64 = 2 << 20;
        let end = img.load_addr + k.weights_bytes.unwrap_or(0) + k.ctx_bytes() + voice_bytes(&k) + voice_need + img.stack_bytes * (u64::from(tgt.cores) + u64::from(!img.cpus.is_empty())) + (32 << 20);
        img.initrd_addr = end.div_ceil(MIB2) * MIB2;
        // chat + voice: the voice's weights are always linked in, so no initrd variant
        if voice_sub.is_none() && hear_sub.is_none() && img.initrd_addr + k.weights_bytes.unwrap_or(0) > img.ram_base + ram {
            return Err(format!("target {}: no room for the weights as initrd above the image in ram_bytes {ram}", tgt.name));
        }
    }
    // weights first: their CRC-32 goes into the generated code
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let wpath = out_dir.join("weights.bin");
    let mut w = std::io::BufWriter::new(std::fs::File::create(&wpath).map_err(|e| format!("{}: {e}", wpath.display()))?);
    let (n, crc) = ggufc_pack::pack(&g, voice_g.as_ref(), heads_g.as_ref(), &k, &mut w)?;
    std::io::Write::flush(&mut w).map_err(|e| e.to_string())?;

    let source = std::path::Path::new(gguf_path).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let info = ggufc_emit_c::EmitInfo {
        source,
        target: tgt.name.clone(),
        converter: concat!("ggufc ", env!("CARGO_PKG_VERSION")).to_owned(),
        cc: tgt.cc.clone(),
        cflags: tgt.cflags.clone(),
        image: tgt.image.clone(),
        weights_crc32: crc,
        prefix: o.get("--prefix").cloned(),
        voice_sub: voice_sub.is_some(),
        hear_sub: hear_sub.is_some(),
    };
    let files = ggufc_emit_c::emit(&k, &info)?;
    for f in &files {
        let p = out_dir.join(f.name);
        std::fs::write(&p, &f.text).map_err(|e| format!("{}: {e}", p.display()))?;
        if f.name == "boot.cmd" {
            let scr = ggufc_pack::uboot_script("ggufc", f.text.as_bytes())?;
            let p = out_dir.join("boot.scr");
            std::fs::write(&p, scr).map_err(|e| format!("{}: {e}", p.display()))?;
        }
    }
    let ram = k.ctx_bytes() + voice_bytes(&k);
    println!("{} -> {} ({}, ctx {ctx}, {} layers, {} core{})", gguf_path, out_dir.display(), tgt.name, k.hp.n_layer, tgt.cores, if tgt.cores == 1 { "" } else { "s" });
    println!("  RAM     {} bytes ({}), sizeof(m_ctx): KV cache {} + activations {}", ram, mib(ram), mib(k.kv.bytes), mib(k.arena_bytes()));
    if let Some(v) = &k.voice {
        println!("  voice   sizeof(m_voice) {} ({} Hz, chunk {} rows: first audio after {} frames)", mib(v.state_bytes()), v.hp.rate, v.chunk, v.chunk / v.hp.upscale);
    }
    if let Some(h) = &k.hear {
        println!("  hear    sizeof(m_hear) {} ({} Hz, up to {} samples: {} rows for m_eval_embd)", mib(h.state_bytes()), h.hp.rate, h.max_samples, h.max_rows);
    }
    if let Some(v) = &k.see {
        println!("  see     sizeof(m_see) {} ({}x{} frame: {} patches, {}x{} image tokens for m_eval_image)", mib(v.state_bytes()), v.hp.width, v.hp.height, v.hp.n_patch(), v.hp.nx(), v.hp.ny());
    }
    println!("  weights {} bytes ({}) in .rodata, crc32 {crc:08x}", n, mib(n));
    println!("  kernels {}", k.kernels_used().into_iter().collect::<Vec<_>>().join(" "));
    // the driver's statics next to the context: say.c's ids, logits and hidden state;
    // listen.c's ids, logits and the audio embedding rows
    let rows = k.hear.as_ref().map_or(0, |h| u64::from(h.max_rows) * u64::from(k.hp.dim));
    Ok(k.weights_bytes.unwrap_or(0) + k.ctx_bytes() + voice_bytes(&k) + 4 * (u64::from(ctx) + u64::from(k.hp.vocab) + u64::from(k.hp.dim) + rows))
}

/// Rows of the speech decoder's streaming chunk: 8 frames (32 rows) between audio
/// outputs, weights read once per chunk.
const VOICE_CHUNK: u32 = 32;

/// Longest input of a speech recognizer, in seconds, unless --hear-max-s says otherwise.
const HEAR_MAX_S: u32 = 30;
/// Default input bound of the recognizer of a voice agent (--hear): spoken questions.
const HEAR_SUB_MAX_S: u32 = 15;

/// Bytes of the speech decoder state (m_voice) or the audio encoder state (m_hear), 0
/// without one.
fn voice_bytes(k: &ggufc_ir::kernel::KernelIr) -> u64 {
    k.voice.as_ref().map_or(0, ggufc_ir::voc::VocIr::state_bytes)
        + k.hear.as_ref().map_or(0, ggufc_ir::hear::HearIr::state_bytes)
        + k.see.as_ref().map_or(0, ggufc_ir::see::SeeIr::state_bytes)
}

fn build(args: &[String]) -> Result<(), String> {
    let (pos, o) = opts(args, &[], &["--dump", "--freestanding"])?;
    let [dir] = pos.as_slice() else { return Err(format!("build takes one directory\n{USAGE}")) };
    let goal = if o.contains_key("--dump") { "dump" } else { "all" };
    let fs = if o.contains_key("--freestanding") { "FREESTANDING=1" } else { "FREESTANDING=0" };
    let st = std::process::Command::new("make")
        .args(["-C", dir, goal, fs])
        .status()
        .map_err(|e| format!("make: {e}"))?;
    if !st.success() {
        return Err(format!("make failed in {dir}"));
    }
    Ok(())
}

fn image(args: &[String]) -> Result<(), String> {
    let (pos, _) = opts(args, &[], &[])?;
    let [dir] = pos.as_slice() else { return Err(format!("image takes one directory\n{USAGE}")) };
    if !std::path::Path::new(dir).join("platform.c").exists() {
        return Err(format!("{dir} was not converted for an image target (platform = \"image\" in the profile)"));
    }
    let st = std::process::Command::new("make").args(["-C", dir, "image"]).status().map_err(|e| format!("make: {e}"))?;
    if !st.success() {
        return Err(format!("make image failed in {dir}"));
    }
    println!("{dir}/build/image/model.img");
    Ok(())
}

fn sdcard_cmd(args: &[String]) -> Result<(), String> {
    let (pos, o) = opts(args, &["-o", "--label"], &[])?;
    let out = o.get("-o").ok_or(format!("sdcard needs -o <card.img>\n{USAGE}"))?;
    let files: Vec<sdcard::Entry> = pos
        .iter()
        .map(|a| match a.split_once('=') {
            Some((name, path)) => sdcard::Entry { name: name.to_owned(), path: path.into() },
            None => {
                let p = std::path::PathBuf::from(a);
                let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                sdcard::Entry { name, path: p }
            }
        })
        .collect();
    let size = sdcard::write(std::path::Path::new(out), &files, o.get("--label").map_or("GGUFC", String::as_str))?;
    println!("{out}: {size} bytes, FAT32, {} files", files.len());
    Ok(())
}

fn bench(args: &[String]) -> Result<(), String> {
    let (pos, o) = opts(args, &["--against", "--threads", "--runs", "--json", "--prompt"], &[])?;
    let [dir] = pos.as_slice() else { return Err(format!("bench takes one directory\n{USAGE}")) };
    let gguf = o.get("--against").ok_or("bench needs --against <model.gguf>")?;
    // the core count is fixed at convert time (M_CORES); llama.cpp gets the same threads
    let header = std::fs::read_to_string(std::path::Path::new(dir).join("model.h")).map_err(|e| format!("{dir}/model.h: {e}"))?;
    let cores = header.lines().find_map(|l| l.strip_prefix("#define M_CORES ")).unwrap_or("1").trim().to_owned();
    if let Some(t) = o.get("--threads")
        && *t != cores
    {
        return Err(format!("--threads {t}: {dir} was converted for {cores} core(s); convert with --cores {t} or bench with --threads {cores}"));
    }
    let runs = o.get("--runs").map_or(Ok(3), |r| r.parse::<u32>().map_err(|_| format!("--runs {r}: not a number")))?;
    if runs == 0 {
        return Err("--runs must be at least 1".into());
    }
    build(std::slice::from_ref(dir))?;
    let d = std::path::Path::new(dir);
    let abs = |p: &std::path::Path| std::fs::canonicalize(p).map_err(|e| format!("{}: {e}", p.display()));
    let (bin, weights, lib) = (abs(&d.join("build/model"))?, abs(&d.join("weights.bin"))?, abs(&d.join("build/model.o"))?);
    let banner = std::fs::read_to_string(d.join("model.c")).map_err(|e| format!("{dir}/model.c: {e}"))?;
    let makefile = std::fs::read_to_string(d.join("Makefile")).map_err(|e| format!("{dir}/Makefile: {e}"))?;
    let cflags = makefile.lines().find(|l| l.starts_with("CFLAGS")).unwrap_or("");
    let info = format!("{} {}", banner.lines().next().unwrap_or("").trim_start_matches("/* ").trim_end_matches(" */"), cflags);
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/run.sh");
    let mut cmd = std::process::Command::new("bash");
    cmd.arg(script).arg(gguf).arg(&bin).arg(&weights).arg(runs.to_string());
    cmd.env("THREADS", &cores).env("ENGINE_NAME", "ggufc").env("ENGINE_INFO", info.replace('"', "'")).env("ENGINE_LIB", &lib);
    if let Some(r) = o.get("--json") {
        std::fs::create_dir_all(r).map_err(|e| format!("{r}: {e}"))?;
        cmd.env("RESULTS", abs(std::path::Path::new(r))?);
    }
    if let Some(p) = o.get("--prompt") {
        cmd.env("PROMPT", abs(std::path::Path::new(p))?);
    }
    let st = cmd.status().map_err(|e| format!("bash: {e}"))?;
    if !st.success() {
        return Err(format!("bench failed for {dir}"));
    }
    Ok(())
}

fn verify(args: &[String]) -> Result<(), String> {
    let (pos, o) = opts(args, &["--tag", "--ref", "--json"], &["--freestanding"])?;
    let [dir] = pos.as_slice() else { return Err(format!("verify takes one directory\n{USAGE}")) };
    let tag = o.get("--tag").ok_or("verify needs --tag f32|q8_0|q4_k_m")?;
    let fs = o.contains_key("--freestanding");
    let mut bargs = vec![dir.clone(), "--dump".into()];
    if fs {
        bargs.push("--freestanding".into());
    }
    build(&bargs)?;
    let bin = std::fs::canonicalize(std::path::Path::new(dir).join(if fs { "build/fs/model_dump" } else { "build/model_dump" })).map_err(|e| format!("{dir}: {e}"))?;
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/parity/compare.py");
    let py = std::env::var("GGUFC_PYTHON").unwrap_or_else(|_| "python3".into());
    let mut cmd = std::process::Command::new(&py);
    cmd.arg(script).args(["--tag", tag, "--model"]).arg(&bin);
    for flag in ["--ref", "--json"] {
        if let Some(v) = o.get(flag) {
            cmd.args([flag, v]);
        }
    }
    let st = cmd.status().map_err(|e| format!("{py}: {e}"))?;
    if !st.success() {
        return Err(format!("verify failed for {dir} ({tag})"));
    }
    Ok(())
}
