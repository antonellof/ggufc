//! C99 emitter. Prints a planned Kernel IR as a self-contained C project. It makes no
//! decisions: kernels, buffers, offsets and constants all come from the Kernel IR.
//!
//! Files: model.h, model.c (generated eval_chunk/head_row + the fixed API), the kernel
//! files of the ISA, weights.S, main.c (demo and logits dump driver), Makefile.
//! weights.bin is written by ggufc-pack.

use std::fmt::Write;

use ggufc_ir::kernel::{Arg, BARRIER, Call, Elem, Isa, KernelIr, Plane, Row, SplitKind};

const KERNELS_GENERIC: &str = include_str!("../../../runtime/kernels/generic.c");
const KERNELS_NEON: &str = include_str!("../../../runtime/kernels/neon.c");
const KERNELS_SYNC: &str = include_str!("../../../runtime/kernels/sync.c");
const API_C: &str = include_str!("../../../runtime/lib/api.c");
const MAIN_C: &str = include_str!("../../../runtime/lib/main.c");
const WEIGHTS_S: &str = include_str!("../../../runtime/lib/weights.S");
const RT_C: &str = include_str!("../../../runtime/platform/rt.c");
const RT_H: &str = include_str!("../../../runtime/platform/rt.h");
const BB_H: &str = include_str!("../../../runtime/platform/bb.h");
const TOKENIZER_C: &str = include_str!("../../../runtime/tokenizer/bpe.c");
const UNICODE_FLAGS_H: &str = include_str!("../../../runtime/tokenizer/unicode_flags.h");
const VOICE_H: &str = include_str!("../../../runtime/voice/voice.h");
const VOCOS_C: &str = include_str!("../../../runtime/voice/vocos.c");
const HEAR_H: &str = include_str!("../../../runtime/hear/hear.h");
const HEAR_C: &str = include_str!("../../../runtime/hear/hear.c");
const SEE_H: &str = include_str!("../../../runtime/see/see.h");
const SEE_C: &str = include_str!("../../../runtime/see/see.c");
const DECIDE_C: &str = include_str!("../../../runtime/decide/decide.c");
const TICK_C: &str = include_str!("../../../runtime/decide/tick.c");
const DRIVE_C: &str = include_str!("../../../runtime/decide/drive.c");

type SeeWeightRef = ggufc_ir::see::SeeWeight;
const SAY_C: &str = include_str!("../../../runtime/lib/say.c");
const LISTEN_C: &str = include_str!("../../../runtime/lib/listen.c");
const TALK_C: &str = include_str!("../../../runtime/lib/talk.c");
const TALK_CORE_H: &str = include_str!("../../../runtime/lib/talk_core.h");

/// C string literal; bytes outside printable ASCII as three digit octal escapes.
fn c_string(s: &str) -> String {
    let mut o = String::from("\"");
    for b in s.bytes() {
        match b {
            b'"' => o.push_str("\\\""),
            b'\\' => o.push_str("\\\\"),
            b'\n' => o.push_str("\\n"),
            b'?' => o.push_str("\\?"), /* no trigraphs */
            0x20..=0x7e => o.push(b as char),
            _ => o.push_str(&format!("\\{b:03o}")),
        }
    }
    o.push('"');
    o
}

/// Provenance and build settings printed into the files.
#[derive(Debug, Clone)]
pub struct EmitInfo {
    pub source: String,
    pub target: String,
    pub converter: String,
    pub cc: String,
    pub cflags: Vec<String>,
    /// Also emit the arm64 kernel image build (platform "image").
    pub image: Option<ImageInfo>,
    /// CRC-32 of weights.bin (checked by an image that gets its weights from the loader).
    pub weights_crc32: u32,
    /// Symbol prefix replacing `m` in the external names (the TTS project of a chat +
    /// voice build: `tts`), so two generated projects link into one program.
    pub prefix: Option<String>,
    /// The project has a TTS project in `voice/` to link in (chat + voice).
    pub voice_sub: bool,
    /// The project has a speech recognizer in `hear/` to link in (voice agent).
    pub hear_sub: bool,
}

/// The generated projects linked into this one: (folder, driver, define).
fn subs(info: &EmitInfo) -> Vec<(&'static str, &'static str, &'static str)> {
    let mut v = Vec::new();
    if info.voice_sub {
        v.push(("voice", "say", "M_SAY_SUB"));
    }
    if info.hear_sub {
        v.push(("hear", "listen", "M_LISTEN_SUB"));
    }
    v
}

/// Makefile pieces for the linked projects of `subs` in build folder `b` ($(B) or
/// $(I)): the driver headers, the compiler flags, the objects, and the rules that
/// build them with each project's own Makefile.
fn sub_make(subs: &[(&str, &str, &str)], b: &str, image: bool) -> (String, String, String, String) {
    let (mut h, mut f, mut o, mut r) = (String::new(), String::new(), String::new(), String::new());
    for (dir, drv, def) in subs {
        let objs = format!("{dir}/{b}/model.o {dir}/{b}/{drv}.o {dir}/{b}/weights.o");
        let _ = write!(h, " {dir}/{drv}.h");
        let _ = write!(f, " -D{def} -I{dir}");
        let _ = write!(o, " {objs}");
        let (target, fs) = if image { (format!("{dir}-image-objs"), String::new()) } else { (format!("{dir}-objs"), " FREESTANDING=$(FREESTANDING)".to_owned()) };
        let _ = write!(r, "\n# the {dir}/ model, built by its own Makefile\n{objs}: {target}\n{target}:\n\t$(MAKE) -C {dir}{fs} {b}/model.o {b}/{drv}.o {b}/weights.o\n.PHONY: {target}\n");
    }
    (h, f, o, r)
}

/// External symbols of a generated project (renamed by `EmitInfo::prefix`).
const EXTERNAL: [&str; 28] = [
    "m_init", "m_eval", "m_eval_embd", "m_embed_dump", "m_hidden", "m_sample", "m_tokenize", "m_detokenize", "m_chat_prefix", "m_voice_init", "m_voice_push",
    "m_voice_end", "m_hear_encode", "m_see_encode", "m_eval_image", "m_decide_frame", "m_decide_noul", "m_tick_post", "m_tick_step", "m_tick_read", "m_worker", "m_weights", "m_weights_end", "m_weights_base", "m_logits_hook", "m_hidden_hook", "m_see_pix_hook", "m_decide_ids_hook",
];

/// The image platform of a target profile: where the board's loader puts the image and
/// which console it talks to.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageInfo {
    pub triple: String,
    pub uart_base: u64,
    /// None: PL011. Some(shift): 16550 with registers 1 << shift bytes apart.
    pub ns16550_shift: Option<u32>,
    pub ram_base: u64,
    pub load_addr: u64,
    pub stack_bytes: u64,
    /// Where boot.cmd loads weights.bin for the image-initrd build (above everything the
    /// linked image occupies; computed by the converter).
    pub initrd_addr: u64,
    /// MPIDRs of the CPUs that compute, the main one first (empty: the boot CPU, then
    /// the device tree's other CPUs). The image moves off a boot CPU not listed.
    pub cpus: Vec<u64>,
}

/// U-Boot script: boot model.img from the partition the script is on, in place of Linux.
fn boot_cmd(i: &ImageInfo, banner: &str) -> String {
    format!(
        r#"# {b}
# U-Boot boot script (the converter also writes it as boot.scr, the script image distro
# boot looks for). Put boot.scr and build/image/model.img on a partition U-Boot scans.
# With weights.bin next to them, use build/image-initrd/model.img instead: the weights
# are loaded as the initrd and checked (size, CRC-32) by the image.
# Bootargs: set ggufc_args in the U-Boot environment, e.g.
#   setenv ggufc_args "max_tokens=128 prompt=Why is the sky blue?"
# The device tree is U-Boot's own (memory, cpus, psci, chosen are what the image reads).
if test -z "${{ggufc_args}}"; then setenv ggufc_args "max_tokens=256"; fi
setenv bootargs "${{ggufc_args}}"
load ${{devtype}} ${{devnum}}:${{distro_bootpart}} 0x{load:x} model.img
if test -e ${{devtype}} ${{devnum}}:${{distro_bootpart}} weights.bin; then
    load ${{devtype}} ${{devnum}}:${{distro_bootpart}} 0x{initrd:x} weights.bin
    setenv initrd_high 0xffffffffffffffff
    booti 0x{load:x} 0x{initrd:x}:${{filesize}} ${{fdtcontroladdr}}
else
    booti 0x{load:x} - ${{fdtcontroladdr}}
fi
echo "ggufc: booti returned"
"#,
        b = banner.trim().trim_start_matches("/* ").trim_end_matches(" */"),
        load = i.load_addr,
        initrd = i.initrd_addr,
    )
}

const IMAGE_PLATFORM_C: &str = include_str!("../../../runtime/platform/image/platform.c");
const IMAGE_BOOT_S: &str = include_str!("../../../runtime/platform/image/boot_aarch64.S");
const IMAGE_LD: &str = include_str!("../../../runtime/platform/image/image.ld");

/// Makefile section of the image platform.
fn image_make(i: &ImageInfo, cores: u32, own: &[&str], subs: &[(&str, &str, &str)]) -> String {
    let (vh, vflags, vobj, mut say_rules) = sub_make(subs, "$(I)", true);
    for d in own {
        let _ = write!(say_rules, "\n$(I)/{d}.o: {d}.c {d}.h $(SRC)\n\t@mkdir -p $(I)\n\t$(IMAGE_CC) $(STRICT) $(CFLAGS) $(IMAGE_FLAGS) -DM_FREESTANDING -fno-math-errno -fno-stack-protector -fno-stack-check -c {d}.c -o $@\n");
    }
    format!(
        r#"
# ---- the model as an arm64 kernel image (platform image) ----
#   make image               build/image/model.img: arm64 Linux Image format, for
#                            QEMU -kernel and U-Boot booti; bootargs in platform.c
#   make image-initrd        build/image-initrd/model.img without the weights: pass
#                            weights.bin as the initrd
# Needs clang (any build: the same compiler as the hosted build gives bit identical
# results), ld.lld and llvm-objcopy; override LD_LLD, OBJCOPY, SIZE for their paths.
IMAGE_CC ?= $(CC) --target={triple}
LD_LLD ?= ld.lld
OBJCOPY ?= llvm-objcopy
SIZE ?= llvm-size
IMAGE_FLAGS = -fno-asynchronous-unwind-tables -mno-outline-atomics
# measurement: make image I=build/image-4k IMAGE_DEFS=-DM_PAGE_4K maps RAM in 4 KiB pages
IMAGE_DEFS ?=
I = build/image

image: $(I)/model.img

$(I)/model.o: $(SRC)
	@mkdir -p $(I)
	$(IMAGE_CC) $(STRICT) $(CFLAGS) $(IMAGE_FLAGS) -DM_FREESTANDING -fno-math-errno -fno-stack-protector -fno-stack-check -c model.c -o $@

$(I)/rt.o: rt.c rt.h
	@mkdir -p $(I)
	$(IMAGE_CC) $(STRICT) $(CFLAGS) $(IMAGE_FLAGS) -ffreestanding -fno-stack-protector -fno-stack-check -c rt.c -o $@

$(I)/platform.o: platform.c bb.h $(SRC){vh}
	@mkdir -p $(I)
	$(IMAGE_CC) $(STRICT) $(CFLAGS) $(IMAGE_FLAGS) -ffreestanding -mstrict-align -fno-stack-protector $(IMAGE_DEFS) {uart}{vflags} -c platform.c -o $@

$(I)/boot.o: boot_aarch64.S
	@mkdir -p $(I)
	$(IMAGE_CC) -DM_TEXT_OFFSET=0x{toff:x} -c boot_aarch64.S -o $@

$(I)/weights.o: weights.S weights.bin
	@mkdir -p $(I)
	$(IMAGE_CC) -DWEIGHTS_BIN='"weights.bin"' -c weights.S -o $@

$(I)/model.elf: image.ld $(I)/boot.o $(I)/platform.o $(I)/model.o $(I)/rt.o $(I)/weights.o{vobj}
	$(LD_LLD) -T image.ld --defsym=M_LOAD_ADDR=0x{load:x} --defsym=M_STACK_BYTES=0x{stack:x} --defsym=M_CORES={cores} --defsym=M_MAIN_STACK={mainstack} -nostdlib --gc-sections --no-undefined -o $@ $(I)/boot.o $(I)/platform.o $(I)/model.o $(I)/rt.o $(I)/weights.o{vobj}
{say_rules}
$(I)/model.img: $(I)/model.elf
	$(OBJCOPY) -O binary $< $@
	$(SIZE) -A $<

# image-initrd: the same without the weights inside (tens of KB); the boot loader
# passes weights.bin as the initrd and the image checks its size and CRC-32 first.
J = build/image-initrd
EXT = -DM_WEIGHTS_EXTERNAL

image-initrd: $(J)/model.img

$(J)/model.o: $(SRC)
	@mkdir -p $(J)
	$(IMAGE_CC) $(STRICT) $(CFLAGS) $(IMAGE_FLAGS) $(EXT) -DM_FREESTANDING -fno-math-errno -fno-stack-protector -fno-stack-check -c model.c -o $@

$(J)/platform.o: platform.c bb.h $(SRC)
	@mkdir -p $(J)
	$(IMAGE_CC) $(STRICT) $(CFLAGS) $(IMAGE_FLAGS) $(EXT) -ffreestanding -mstrict-align -fno-stack-protector {uart} -c platform.c -o $@

$(J)/model.elf: image.ld $(I)/boot.o $(J)/platform.o $(J)/model.o $(I)/rt.o
	$(LD_LLD) -T image.ld --defsym=M_LOAD_ADDR=0x{load:x} --defsym=M_STACK_BYTES=0x{stack:x} --defsym=M_CORES={cores} --defsym=M_MAIN_STACK={mainstack} -nostdlib --gc-sections --no-undefined -o $@ $(I)/boot.o $(J)/platform.o $(J)/model.o $(I)/rt.o

$(J)/model.img: $(J)/model.elf
	$(OBJCOPY) -O binary $< $@
	$(SIZE) -A $<

.PHONY: image image-initrd
"#,
        triple = i.triple,
        uart = match i.ns16550_shift {
            None => format!("-DM_UART_BASE=0x{:x}ul", i.uart_base),
            Some(s) => format!("-DM_UART_BASE=0x{:x}ul -DM_UART_NS16550 -DM_UART_SHIFT={s}", i.uart_base),
        } + &if i.cpus.is_empty() {
            String::new()
        } else {
            format!(" -DM_CPU_LIST={}", i.cpus.iter().map(|c| format!("0x{c:x}")).collect::<Vec<_>>().join(","))
        },
        mainstack = u32::from(!i.cpus.is_empty()),
        toff = i.load_addr - i.ram_base,
        load = i.load_addr,
        stack = i.stack_bytes,
    )
}

pub struct File {
    pub name: &'static str,
    pub text: String,
}

/// Shortest decimal that round trips, as a C float literal.
fn cf(f: f32) -> String {
    assert!(f.is_finite(), "non finite constant {f}");
    let s = format!("{f:?}");
    format!("{s}f")
}

fn plane_suffix(p: Plane) -> &'static str {
    match p {
        Plane::F => "F",
        Plane::Q => "Q",
        Plane::D => "D",
        Plane::B => "B",
    }
}

fn wname(key: &str, p: Plane) -> String {
    format!("W_{}_{}", key.to_uppercase(), plane_suffix(p))
}

fn arena_field(e: Elem) -> &'static str {
    match e {
        Elem::F32 => "a_f32",
        Elem::I8 => "a_i8",
        Elem::U16 => "a_u16",
    }
}

fn arg(k: &KernelIr, a: &Arg) -> String {
    match a {
        Arg::Buf(b, row) => {
            let buf = &k.bufs[b.0 as usize];
            let base = format!("c->{} + {}", arena_field(buf.elem), buf.offset.expect("planned"));
            match row {
                Row::Token => format!("{base} + b * {}", buf.width),
                Row::First => base,
                Row::Sel => format!("{base} + r * {}", buf.width),
            }
        }
        Arg::BufAll(b) => {
            let buf = &k.bufs[b.0 as usize];
            format!("c->{} + {}", arena_field(buf.elem), buf.offset.expect("planned"))
        }
        Arg::W { key, plane, layer } => {
            let mac = match plane {
                Plane::F => "WF",
                Plane::Q => "WQ",
                Plane::D => "WD",
                Plane::B => "WB",
            };
            format!("{mac}({}{})", wname(key, *plane), if *layer { "[l]" } else { "" })
        }
        Arg::Int(i) => i.to_string(),
        Arg::Float(f) => cf(*f),
        Arg::Nb => "nb".into(),
        Arg::Tok => "tok[b]".into(),
        Arg::NPos => "p0 + b + 1".into(),
        Arg::RopeCos => "WF(M_ROPE_COS) + (p0 + b) * M_ROPE_HALF".into(),
        Arg::RopeSin => "WF(M_ROPE_SIN) + (p0 + b) * M_ROPE_HALF".into(),
        Arg::RopeCosAll => "WF(M_ROPE_COS)".into(),
        Arg::RopeSinAll => "WF(M_ROPE_SIN)".into(),
        Arg::RopePos => "c->rp[b]".into(),
        Arg::KCacheLayer => "&c->k_cache[M_KV_SLOT(l)][0][0]".into(),
        Arg::VCacheLayer => "&c->v_cache[M_KV_SLOT(l)][0][0]".into(),
        Arg::KCacheRow => "c->k_cache[M_KV_SLOT(l)][p0 + b]".into(),
        Arg::VCacheRow => "c->v_cache[M_KV_SLOT(l)][p0 + b]".into(),
        Arg::SsmConvState => "&c->ssm_conv[m_ssm_slot[l]][0][0]".into(),
        Arg::SsmState => "&c->ssm_state[m_ssm_slot[l]][0][0][0]".into(),
        Arg::Att => "c->a_f32".into(),
        Arg::Logits => "logits".into(),
        Arg::Hidden => "hidden".into(),
        Arg::Embd => "embd + (long)b * M_DIM".into(),
        Arg::Out => "out + (long)b * M_DIM".into(),
    }
}

fn call(k: &KernelIr, c: &Call, indent: &str) -> String {
    let args: Vec<String> = c.args.iter().map(|a| arg(k, a)).collect();
    let body = format!("{}({});", c.kernel, args.join(", "));
    let body = if c.per_token { format!("for (int b = 0; b < nb; b++) {body}") } else { body };
    format!("{indent}{}{body}\n", guard(c))
}

/// `if (...) ` for a call that runs only in some layers, else empty.
fn guard(c: &Call) -> String {
    match c.layers {
        Some(m) => format!("if ((0x{m:x}ULL >> l) & 1) "),
        None => String::new(),
    }
}

/// Distinct row cut vectors of the split calls, in first use order (the m_cuts table).
fn cut_table(k: &KernelIr) -> Vec<Vec<u32>> {
    let mut t: Vec<Vec<u32>> = vec![];
    for c in k.prologue.iter().chain(&k.layer).chain(&k.head) {
        if let Some(sp) = &c.split
            && sp.kind != SplitKind::Tokens
            && !t.contains(&sp.cuts)
        {
            t.push(sp.cuts.clone());
        }
    }
    t
}

/// A call list of a multicore model: runs of serial calls under `if (core == 0)`,
/// barriers, and split calls on the core's rows m_cuts[i][core] .. m_cuts[i][core + 1].
fn calls_mc(k: &KernelIr, list: &[Call], cuts: &[Vec<u32>], indent: &str) -> String {
    let mut s = String::new();
    let mut serial = false;
    for c in list {
        let is_serial = c.kernel != BARRIER && c.split.is_none();
        if serial && !is_serial {
            let _ = writeln!(s, "{indent}}}");
        }
        if is_serial && !serial {
            let _ = writeln!(s, "{indent}if (core == 0) {{");
        }
        serial = is_serial;
        if is_serial {
            s += &call(k, c, &format!("{indent}    "));
        } else if c.kernel == BARRIER {
            let _ = writeln!(s, "{indent}{BARRIER}(&c->sync);");
        } else if c.split.as_ref().is_some_and(|sp| sp.kind == SplitKind::Tokens) {
            let args: Vec<String> = c.args.iter().map(|a| arg(k, a)).collect();
            let _ = writeln!(
                s,
                "{indent}{}{{ const int b0 = nb * core / M_CORES, b1 = nb * (core + 1) / M_CORES; for (int b = b0; b < b1; b++) {}({}); }}",
                guard(c),
                c.kernel,
                args.join(", ")
            );
        } else if let Some(SplitKind::Range { lo, hi }) = c.split.as_ref().map(|sp| sp.kind) {
            let sp = c.split.as_ref().expect("split");
            let i = cuts.iter().position(|x| *x == sp.cuts).expect("cut table");
            let args: Vec<String> = c.args.iter().enumerate().map(|(j, a)| if j == lo { "r0".into() } else if j == hi { "r1".into() } else { arg(k, a) }).collect();
            let body = format!("{}({});", c.kernel, args.join(", "));
            let body = if c.per_token { format!("for (int b = 0; b < nb; b++) {body}") } else { body };
            let _ = writeln!(s, "{indent}{}{{ const int r0 = m_cuts[{i}][core], r1 = m_cuts[{i}][core + 1]; {body} }}", guard(c));
        } else {
            let sp = c.split.as_ref().expect("split");
            let i = cuts.iter().position(|x| *x == sp.cuts).expect("cut table");
            let args: Vec<String> = c
                .args
                .iter()
                .enumerate()
                .map(|(j, a)| {
                    if j == sp.rows_arg {
                        return "r1 - r0".into();
                    }
                    let base = arg(k, a);
                    match sp.shift.iter().find(|(n, _)| *n == j) {
                        Some((_, 1)) => format!("{base} + r0"),
                        Some((_, e)) => format!("{base} + (long)r0 * {e}"),
                        None => base,
                    }
                })
                .collect();
            let _ = writeln!(
                s,
                "{indent}{}{{ const int r0 = m_cuts[{i}][core], r1 = m_cuts[{i}][core + 1]; {}({}); }}",
                guard(c),
                c.kernel,
                args.join(", ")
            );
        }
    }
    if serial {
        let _ = writeln!(s, "{indent}}}");
    }
    s
}

pub fn emit(k: &KernelIr, info: &EmitInfo) -> Result<Vec<File>, String> {
    let hp = &k.hp;
    let wbytes = k.weights_bytes.ok_or("emit: run plan_weights first")?;
    if k.arena.is_empty() {
        return Err("emit: run plan_memory first".into());
    }
    let banner = format!(
        "/* Generated by {} from {} for target {}. Do not edit. */\n",
        info.converter, info.source, info.target
    );
    let arena = |e: Elem| k.arena_len(e);
    let mc = k.cfg.cores > 1;

    // ---- model.h ----
    let mut h = banner.clone();
    h += "#ifndef MODEL_H\n#define MODEL_H\n\n#include <stdint.h>\n\n";
    if let Some(pre) = &info.prefix {
        h += "/* external names of this model, so it links next to another generated model */\n";
        for n in EXTERNAL {
            let _ = writeln!(h, "#define {n} {pre}_{}", &n[2..]);
        }
        h += "\n";
    }
    for (name, v) in [
        ("M_N_LAYER", hp.n_layer),
        ("M_DIM", hp.dim),
        ("M_FF", hp.ff),
        ("M_N_HEAD", hp.n_head),
        ("M_N_KV_HEAD", hp.n_kv_head),
        ("M_HEAD_DIM", hp.head_dim),
        ("M_KV_ROW", k.kv.row),
        ("M_KV_LAYERS", k.kv.layers),
        ("M_VOCAB", hp.vocab),
        ("M_CTX", hp.ctx),
        ("M_UBATCH", k.cfg.ubatch),
        ("M_CORES", k.cfg.cores),
        ("M_ROPE_HALF", hp.rope_dim / 2),
    ] {
        let _ = writeln!(h, "#define {name} {v}");
    }
    if hp.mrope.is_some() {
        h += "#define M_MROPE 1 /* interleaved M-RoPE positions (m_eval_image) */\n";
    }
    if let Some(d) = &k.decide {
        let _ = writeln!(h, "#define M_DECIDE 1 /* decision heads: m_decide_frame, m_decide_noul */\n#define D_W {}\n#define M_DEC_TEXT {}", d.width, d.text_max);
    }
    if let Some(ss) = &hp.ssm {
        h += "/* gated DeltaNet layers (hybrid model): their carried convolution inputs and\n * recurrent states live in m_ctx */\n";
        for (name, v) in [("M_SSM_LAYERS", ss.n_recurrent()), ("M_SSM_CONV", ss.conv), ("M_SSM_CH", ss.channels()), ("M_SSM_HV", ss.v_heads), ("M_SSM_S", ss.state)] {
            let _ = writeln!(h, "#define {name} {v}");
        }
    }
    let _ = writeln!(h, "#define M_ARENA_F32 {}", arena(Elem::F32));
    let _ = writeln!(h, "#define M_ARENA_I8 {}", arena(Elem::I8));
    let _ = writeln!(h, "#define M_ARENA_U16 {}", arena(Elem::U16));
    let _ = writeln!(h, "#define M_WEIGHTS_BYTES {wbytes}UL");
    let _ = writeln!(h, "#define M_WEIGHTS_CRC32 0x{:08x}u /* CRC-32 (zlib) of weights.bin */\n", info.weights_crc32);
    // the GGUF's file name, for a demo to show (quotes, backslashes and control bytes as _)
    let src: String = info.source.chars().map(|c| if c == '"' || c == '\\' || c.is_control() { '_' } else { c }).collect();
    let _ = writeln!(h, "#define M_SOURCE \"{src}\" /* the GGUF this model was compiled from */\n");
    let tok = k.tok.as_ref().ok_or("emit: run add_tokenizer first")?;
    h += "/* Tokenizer: end of sequence, end of an assistant turn (generation stops at either). */\n";
    let _ = writeln!(h, "#define M_TOK_EOS {}\n#define M_TOK_EOT {}", tok.eos, tok.chat.eot);
    if let Some([text, start]) = tok.tts {
        let _ = writeln!(h, "#define M_TOK_TTS_TEXT {text}  /* text to speech prompt: EOS, TEXT, text, START */\n#define M_TOK_TTS_START {start}");
    }
    if let Some([a, b]) = tok.vision {
        let _ = writeln!(h, "#define M_TOK_VISION_START {a} /* image input: START, the image rows, END */\n#define M_TOK_VISION_END {b}");
    }
    if let Some([a, b]) = tok.audio {
        let _ = writeln!(h, "#define M_TOK_AUDIO_START {a} /* audio input: START, the audio embeddings, END */\n#define M_TOK_AUDIO_END {b}");
    }
    h += "/* Chat pieces for m_chat_prefix: role headers, end of turn, and the system turn the\n * template adds when a conversation has none (empty if it adds none). */\n";
    h += "#define M_ROLE_SYSTEM 0\n#define M_ROLE_USER 1\n#define M_ROLE_ASSISTANT 2\n#define M_ROLE_END 3\n#define M_ROLE_DEFAULT_SYSTEM 4\n";
    h += "/* 1: the template trims message content (leading and trailing whitespace); a caller\n * of m_tokenize for a message trims it first. The system pieces open with BOS when\n * the model adds one. */\n";
    let _ = writeln!(h, "#define M_CHAT_TRIM {}\n", i64::from(tok.chat.trim));
    if mc {
        h += "/* Multicore state (M_CORES > 1): the barrier and the job core 0 hands to the\n * workers. Zero before the workers start (a static m_ctx is). */\n";
        h += "typedef struct m_sync {\n    uint32_t count, gen; /* barrier */\n    uint32_t job, kind;  /* job counter and kind */\n    int32_t nb, row, p0;\n    uint32_t ready;      /* workers started (platform start up check) */\n    const int32_t *tok;\n    const float *embd;\n    float *logits;\n} m_sync;\n\n";
    }
    h += "/* Every buffer of the model. Statically sized; the caller owns one instance\n * (normally a static variable). No other memory is used. */\nstruct m_ctx {\n";
    if mc {
        h += "    m_sync sync;  /* multicore: barrier and job state, must start zeroed */\n";
    }
    h += "    int32_t pos; /* tokens in the KV cache */\n    int32_t hrow; /* row of the last position in the last chunk (m_hidden) */\n";
    if hp.mrope.is_some() {
        h += "    int32_t rpos; /* M-RoPE: position of the next text token */\n    int32_t rp[M_UBATCH][3]; /* (t, y, x) positions of the rows of the chunk */\n";
    }
    h += "    float k_cache[M_KV_LAYERS][M_CTX][M_KV_ROW];\n    float v_cache[M_KV_LAYERS][M_CTX][M_KV_ROW];\n";
    if hp.ssm.is_some() {
        h += "    float ssm_conv[M_SSM_LAYERS][M_SSM_CONV - 1][M_SSM_CH]; /* last inputs of each DeltaNet conv */\n";
        h += "    float ssm_state[M_SSM_LAYERS][M_SSM_HV][M_SSM_S][M_SSM_S]; /* delta rule state per v head */\n";
    }
    if k.hear.is_some() && mc {
        h += "    struct m_hear *hjob; /* m_hear_encode_on: the audio encoder job (multicore) */\n    const float *hpcm;\n    float *hembd;\n    int32_t hn, hrows;\n";
    }
    if k.decide.is_some() {
        if mc {
            h += "    struct m_see *dsee;  /* decision heads: the vision tower job (multicore) */\n    const uint8_t *drgb;\n";
        }
        h += "    int32_t dpos, drpos, dvalid; /* decision heads: the state after the frame */\n";
        h += "    float dconv[M_SSM_LAYERS][M_SSM_CONV - 1][M_SSM_CH];\n    float dstate[M_SSM_LAYERS][M_SSM_HV][M_SSM_S][M_SSM_S];\n";
        h += "    int32_t dspos, dsrpos, dsys; /* the state after the system turn (same every frame) */\n";
        h += "    float dsconv[M_SSM_LAYERS][M_SSM_CONV - 1][M_SSM_CH];\n    float dsstate[M_SSM_LAYERS][M_SSM_HV][M_SSM_S][M_SSM_S];\n";
        h += "    int32_t dids[M_CTX]; /* prompt ids */\n    float dq[M_DIM];     /* head input */\n    float dh[D_W];       /* head hidden row */\n    char dtext[M_DEC_TEXT]; /* question text */\n";
    }
    h += "    float a_f32[M_ARENA_F32];    /* activations, offsets planned at convert time */\n";
    h += "    int8_t a_i8[M_ARENA_I8];     /* activations quantized to Q8_0 */\n";
    h += "    uint16_t a_u16[M_ARENA_U16]; /* their fp16 scales */\n";
    h += "#ifdef LOGITS_DUMP\n    float logits[M_VOCAB];\n    float hidden[M_DIM];\n#endif\n};\ntypedef struct m_ctx m_ctx;\n\n";
    h += r#"typedef struct m_sample_cfg {
    float temperature; /* <= 0: greedy */
    int top_k;         /* 1..M_SAMPLE_MAX_K, used when temperature > 0 */
    float top_p;       /* (0, 1], applied after top_k */
} m_sample_cfg;
#define M_SAMPLE_MAX_K 64

#define M_RAM_BYTES ((unsigned long)sizeof(m_ctx))

#define M_ERR_CTX_FULL (-1)
#define M_ERR_ARG (-2)
#define M_ERR_UNSUPPORTED (-3)

void m_init(m_ctx *c); /* empties the KV cache (pos = 0); stale entries are never read */
int m_tokenize(const char *text, int32_t *out, int max);
int m_detokenize(int32_t tok, char *out, int max);
int m_eval(m_ctx *c, const int32_t *tok, int n, float *logits); /* logits: M_VOCAB floats, last token */
int32_t m_sample(const float *logits, const m_sample_cfg *cfg, uint32_t *rng);
int m_chat_prefix(int role, int32_t *out, int max);
int m_hidden(m_ctx *c, float *out); /* M_DIM floats: final normalized hidden state of the last position */
int m_eval_embd(m_ctx *c, const float *embd, int n, float *logits); /* as m_eval, with n rows of M_DIM floats as input embeddings */
#ifdef M_MROPE
/* nx * ny rows of M_DIM floats (a merged image grid, row major) at the M-RoPE positions
 * of an image: t = p, y = p + row, x = p + col (p the next text position); text then
 * continues at p + max(nx, ny). Uses nx * ny KV entries. */
int m_eval_image(m_ctx *c, const float *embd, int nx, int ny, float *logits);
#endif
#if M_CORES > 1
/* Run by the platform on each of cores 1 .. M_CORES - 1 (a thread or a started CPU)
 * after the context is zeroed; never returns. m_eval runs on core 0 and shares every
 * matmul with the workers. */
void m_worker(m_ctx *c, int core);
#endif

#ifdef LOGITS_DUMP
/* Defined by the application. Called once per evaluated position. */
void m_logits_hook(int32_t pos, const float *logits);
void m_hidden_hook(int32_t pos, const float *hidden); /* M_DIM floats */
void m_embed_dump(const int32_t *tok, int nb, float *out); /* token embeddings, nb rows of M_DIM */
#endif

"#;
    if let Some(v) = &k.voice {
        let vh = &v.hp;
        h += "\n/* Speech decoder: frames of M_DIM in, f32 PCM out (see m_voice_push) */\n#define M_VOICE 1\n";
        for (name, val) in [
            ("M_VOICE_RATE", vh.rate),
            ("M_VOICE_CHUNK", v.chunk),
            ("M_VOICE_MAX_PUSH", v.max_push),
            ("M_VOICE_MAX_END", v.max_end),
            ("V_IN", vh.n_in),
            ("V_D", vh.dim),
            ("V_FF", vh.ff),
            ("V_NBLK", vh.n_block),
            ("V_K", vh.kernel),
            ("V_H", vh.halo()),
            ("V_NFFT", vh.n_fft),
            ("V_HOP", vh.hop),
            ("V_UP", vh.upscale),
            ("V_NOUT", vh.n_out()),
            ("V_CHUNK", v.chunk),
            ("V_ROWS", v.rows),
            ("V_SCR", v.scratch),
        ] {
            let _ = writeln!(h, "#define {name} {val}");
        }
        let _ = writeln!(h, "#define V_EPS {:e}f", vh.eps);
        h += VOICE_H;
    }
    if let Some(v) = &k.see {
        let vh = &v.hp;
        h += "\n/* Vision tower: one RGB8 frame of M_SEE_W x M_SEE_H pixels in, M_SEE_TOKENS rows of\n * M_DIM for m_eval_image (M_SEE_NX x M_SEE_NY) out (see m_see_encode) */\n#define M_SEE 1\n";
        let mm = vh.merge * vh.merge;
        for (name, val) in [
            ("M_SEE_W", vh.width),
            ("M_SEE_H", vh.height),
            ("M_SEE_NX", vh.nx()),
            ("M_SEE_NY", vh.ny()),
            ("M_SEE_TOKENS", vh.n_tok()),
            ("S_W", vh.width),
            ("S_P", vh.patch),
            ("S_MERGE", vh.merge),
            ("S_NX", vh.nx()),
            ("S_NP", vh.n_patch()),
            ("S_NT", vh.n_tok()),
            ("S_PL", vh.patch_len()),
            ("S_D", vh.dim),
            ("S_D4", vh.dim * mm),
            ("S_FF", vh.ff),
            ("S_NL", vh.n_layer),
            ("S_NH", vh.n_head),
            ("S_HD", vh.head_dim()),
            ("S_OUT", vh.n_out),
        ] {
            let _ = writeln!(h, "#define {name} {val}");
        }
        let _ = writeln!(h, "#define S_EPS {:e}f\n#define S_CORES {}", vh.eps, v.cores);
        if v.q8 {
            let _ = writeln!(h, "#define S_Q8 1 /* Q8_0 linears */\n#define S_XQ {}", v.q8_wide());
        }
        h += SEE_H;
        if k.decide.is_some() {
            h += "\n/* One frame, then yes/no questions about it (Vision-Jev's noul head): calibrated\n * P(yes) in *p. state may be NULL. */\nint m_decide_frame(m_ctx *c, m_see *s, const uint8_t *rgb);\nint m_decide_noul(m_ctx *c, const char *state, const char *question, float *p);\n#ifdef M_DECIDE_IDS_HOOK\nvoid m_decide_ids_hook(const int32_t *ids, int n); /* defined by a test */\n#endif\n";
            h += "\n/* Two-tick runtime: one decision in flight on the model's cores, posted and\n * read by a fixed rate reflex loop on another core. Zero initialize, set nq, q[], state[]\n * (entries may be NULL). */\n#define M_TICK_Q 8\ntypedef struct m_tick {\n    uint32_t posted, done;   /* frames posted (reflex side), decisions done (decider) */\n    const uint8_t *rgb;      /* the posted frame */\n    uint32_t frame_tick;     /* its tick, the caller's clock */\n    int nq;                  /* questions per frame, 1 .. M_TICK_Q */\n    const char *q[M_TICK_Q], *state[M_TICK_Q];\n    float p[2][M_TICK_Q];    /* answers, double buffered by done & 1 */\n    uint32_t p_tick[2];\n    int err[2];\n} m_tick;\nint m_tick_post(m_tick *t, const uint8_t *rgb, uint32_t tick); /* 1 posted, 0 busy */\nint m_tick_step(m_ctx *c, m_see *s, m_tick *t);            /* 1 decided, 0 nothing posted */\nuint32_t m_tick_read(const m_tick *t, float *p, uint32_t *tick, int *err); /* decisions done */\n";
        }
    }
    if let Some(a) = &k.hear {
        let ah = &a.hp;
        let [(f1, t1), (f2, t2), (f3, t3)] = a.conv_dims();
        h += "\n/* Audio encoder: 16 kHz f32 PCM in, rows of M_DIM for m_eval_embd out (see m_hear_encode) */\n#define M_HEAR 1\n";
        for (name, val) in [
            ("M_HEAR_RATE", u64::from(ah.rate)),
            ("M_HEAR_MAX_SAMPLES", u64::from(a.max_samples)),
            ("M_HEAR_MAX_ROWS", u64::from(a.max_rows)),
            ("H_MAX_SAMPLES", u64::from(a.max_samples)),
            ("H_MAX_FRAMES", u64::from(a.max_frames)),
            ("H_MEL", u64::from(ah.n_mel)),
            ("H_NFFT", u64::from(ah.n_fft)),
            ("H_NBIN", u64::from(ah.n_bin())),
            ("H_HOP", u64::from(ah.hop)),
            ("H_CHUNK", u64::from(ah.chunk)),
            ("H_WIN", u64::from(ah.window)),
            ("H_CH", u64::from(ah.ch)),
            ("H_F1", u64::from(f1)),
            ("H_T1", u64::from(t1)),
            ("H_F2", u64::from(f2)),
            ("H_T2", u64::from(t2)),
            ("H_F3", u64::from(f3)),
            ("H_T3", u64::from(t3)),
            ("H_FEAT", u64::from(ah.feat())),
            ("H_COL", a.col_floats()),
            ("H_D", u64::from(ah.dim)),
            ("H_FF", u64::from(ah.ff)),
            ("H_NL", u64::from(ah.n_layer)),
            ("H_NH", u64::from(ah.n_head)),
            ("H_HD", u64::from(ah.dim / ah.n_head)),
            ("H_OUT", u64::from(ah.n_out)),
            ("H_WROWS", u64::from(a.win_rows)),
            ("H_CORES", u64::from(a.cores)),
        ] {
            let _ = writeln!(h, "#define {name} {val}");
        }
        let _ = writeln!(h, "#define H_EPS {:e}f", ah.eps);
        h += HEAR_H;
    }
    h += "\n#endif\n";

    // ---- model.c ----
    let mut c = banner.clone();
    c += "#include \"model.h\"\n\n#include <stdint.h>\n\n#include \"kernels_generic.c\"\n";
    if k.cfg.isa == Isa::Neon {
        c += "#include \"kernels_neon.c\"\n";
    }
    if mc || k.decide.is_some() {
        c += "#include \"kernels_sync.c\"\n";
    }
    c += "\n/* weights.bin: linked in (weights.S), or M_WEIGHTS_EXTERNAL: placed by the platform\n * (a loaded initrd), which sets m_weights_base after checking size and CRC-32 */\n";
    c += "#ifdef M_WEIGHTS_EXTERNAL\nextern const unsigned char *m_weights_base;\n#define M_WBASE m_weights_base\n#else\nextern const unsigned char m_weights[];\n#define M_WBASE m_weights\n#endif\n";
    c += "#define WF(off) ((const float *)(const void *)(M_WBASE + (off)))\n";
    c += "#define WQ(off) ((const int8_t *)(const void *)(M_WBASE + (off)))\n";
    c += "#define WD(off) ((const uint16_t *)(const void *)(M_WBASE + (off)))\n";
    c += "#define WB(off) ((const uint8_t *)(M_WBASE + (off)))\n\n";
    c += "/* byte offsets of the weight planes in weights.bin */\n";
    let mut done = std::collections::BTreeSet::new();
    for w in &k.weights {
        for p in &w.planes {
            let name = wname(&w.key, p.plane);
            if w.layer.is_none() {
                let _ = writeln!(c, "#define {name} {}UL", p.offset.expect("planned"));
            } else if done.insert(name.clone()) {
                let offs: Vec<String> = (0..hp.n_layer)
                    .map(|l| {
                        k.weights
                            .iter()
                            .find(|x| x.key == w.key && x.layer == Some(l))
                            .ok_or_else(|| format!("emit: {} missing in layer {l}", w.key))
                            .and_then(|x| match x.planes.iter().find(|q| q.plane == p.plane) {
                                Some(q) => q.offset.map(|o| format!("{o}UL")).ok_or_else(|| format!("emit: {} not planned", w.key)),
                                None => Ok("0UL".into()), // another type in this layer: its calls are guarded off here
                            })
                            .or_else(|e| if hp.ssm.is_some() && !k.weights.iter().any(|x| x.key == w.key && x.layer == Some(l)) { Ok("0UL".into()) } else { Err(e) }) // a hybrid layer of the other kind: guarded off
                    })
                    .collect::<Result<_, _>>()?;
                let _ = writeln!(c, "static const unsigned long {name}[M_N_LAYER] = {{{}}};", offs.join(", "));
            }
        }
    }
    if hp.ssm.is_some() {
        let join = |v: Vec<u32>| v.iter().map(u32::to_string).collect::<Vec<_>>().join(", ");
        c += "\n/* hybrid model: KV slot of each attention layer, state slot of each DeltaNet layer */\n";
        let _ = writeln!(c, "static const int m_kv_slot[M_N_LAYER] = {{{}}};\n#define M_KV_SLOT(l) m_kv_slot[l]", join(hp.kv_slots()));
        let _ = writeln!(c, "static const int m_ssm_slot[M_N_LAYER] = {{{}}};", join(hp.ssm_slots()));
    } else {
        c += "#define M_KV_SLOT(l) (l)\n";
    }
    let (rc, rs) = k.rope_offsets.ok_or("emit: run plan_weights first")?;
    c += "\n/* RoPE angles folded at convert time, f32 [M_CTX][M_ROPE_HALF] in weights.bin */\n";
    let _ = writeln!(c, "#define M_ROPE_COS {rc}UL\n#define M_ROPE_SIN {rs}UL");
    let _ = writeln!(
        c,
        "\n/* the RAM the converter printed is sizeof(m_ctx): fails to compile otherwise (the\n * LOGITS_DUMP test build adds a logits buffer) */\n#ifndef LOGITS_DUMP\ntypedef char m_ram_is_exact[sizeof(m_ctx) == {}UL ? 1 : -1];\n#endif",
        k.ctx_bytes()
    );
    c += "\n/* Tokenizer tables in weights.bin and constants */\n";
    for (name, off) in &k.tok_offsets {
        let _ = writeln!(c, "#define M_{}_OFF {off}UL", name.to_uppercase());
    }
    for (name, v) in tok.defines() {
        if name == "M_TOK_EOS" || name == "M_TOK_EOT" {
            continue;
        }
        let _ = writeln!(c, "#define {name} {v}{}", if name == "M_TOK_MERGE_MASK" { "u" } else { "" });
    }
    let pieces = [&tok.chat.system, &tok.chat.user, &tok.chat.assistant, &tok.chat.end, &tok.chat.default_system];
    let _ = writeln!(c, "static const char *const m_chat_piece[5] = {{\n    {}\n}};", pieces.iter().map(|p| c_string(p)).collect::<Vec<_>>().join(",\n    "));
    c += "\n#include \"unicode_flags.h\"\n#include \"tokenizer.c\"\n";
    c += "\n/* Evaluate nb <= M_UBATCH tokens at positions c->pos .. c->pos + nb - 1. */\n";
    if mc {
        let cuts = cut_table(k);
        c += "\n/* Ranges of each split call per core: core i computes m_cuts[t][i] .. m_cuts[t][i + 1]\n * (matmul rows in multiples of 4, heads or channels: bit identical to one core) */\n";
        let _ = writeln!(c, "static const int m_cuts[{}][M_CORES + 1] = {{", cuts.len().max(1));
        for v in &cuts {
            let _ = writeln!(c, "    {{{}}},", v.iter().map(u32::to_string).collect::<Vec<_>>().join(", "));
        }
        c += "};\n";
        c += "\n/* Evaluate nb <= M_UBATCH tokens at positions p0 .. p0 + nb - 1, run by every core;\n * core 0 runs the serial kernels and advances c->pos. */\n";
        c += "static void eval_chunk(m_ctx *c, const int32_t *tok, const float *embd, int nb, int p0, int core) {\n    if (embd) {\n";
        c += &calls_mc(k, &k.embd_in, &cuts, "        ");
        c += "    } else {\n";
        c += &calls_mc(k, &k.prologue, &cuts, "        ");
        c += "    }\n";
        c += "    for (int l = 0; l < M_N_LAYER; l++) {\n";
        c += &calls_mc(k, &k.layer, &cuts, "        ");
        c += "    }\n    if (core == 0) c->pos = p0 + nb;\n}\n\n";
        c += "/* Output head for row r of the last chunk: final norm and logits; every core. */\n";
        c += "static void head_row(m_ctx *c, int r, float *logits, int core) {\n";
        c += &calls_mc(k, &k.head, &cuts, "    ");
        c += "}\n\n";
    } else {
        c += "static void eval_chunk(m_ctx *c, const int32_t *tok, const float *embd, int nb) {\n    const int p0 = c->pos;\n    if (embd) {\n";
        for cl in &k.embd_in {
            c += &call(k, cl, "        ");
        }
        c += "    } else {\n";
        for cl in &k.prologue {
            c += &call(k, cl, "        ");
        }
        c += "    }\n";
        c += "    for (int l = 0; l < M_N_LAYER; l++) {\n";
        for cl in &k.layer {
            c += &call(k, cl, "        ");
        }
        c += "    }\n    c->pos = p0 + nb;\n}\n\n";
        c += "/* Output head for row r of the last chunk: final norm and logits. */\n";
        c += "static void head_row(m_ctx *c, int r, float *logits) {\n";
        for cl in &k.head {
            c += &call(k, cl, "    ");
        }
        c += "}\n\n";
    }
    c += "/* Final normalized hidden state of row r of the last chunk (m_hidden); core 0 alone. */\n";
    c += "static void hidden_row(m_ctx *c, int r, float *hidden) {\n";
    for cl in &k.hidden {
        c += &call(k, cl, "    ");
    }
    c += "}\n\n";
    c += "#ifdef LOGITS_DUMP\n/* Token embeddings as the prologue makes them (tests of m_eval_embd). */\nvoid m_embed_dump(const int32_t *tok, int nb, float *out) {\n";
    for cl in &k.embed_out {
        c += &call(k, cl, "    ");
    }
    c += "}\n#endif\n\n";
    c += API_C;
    if let Some(v) = &k.voice {
        c += "\n/* ---- speech decoder ---- */\n/* byte offsets of its weights and tables in weights.bin */\n";
        let _ = writeln!(c, "#define V_MATMUL {}", v.matmul);
        let mut done = std::collections::BTreeSet::new();
        for w in &v.weights {
            let name = format!("V_W_{}", w.key.to_uppercase());
            match w.layer {
                None => {
                    let _ = writeln!(c, "#define {name} {}UL", w.plane.offset.ok_or("emit: voice weights not planned")?);
                }
                Some(_) if done.insert(name.clone()) => {
                    let offs: Vec<String> = (0..v.hp.n_block)
                        .map(|l| {
                            v.weights.iter().find(|x| x.key == w.key && x.layer == Some(l)).and_then(|x| x.plane.offset).map(|o| format!("{o}UL")).ok_or_else(|| format!("emit: voice {} missing in block {l}", w.key))
                        })
                        .collect::<Result<_, _>>()?;
                    let _ = writeln!(c, "static const unsigned long {name}[V_NBLK] = {{{}}};", offs.join(", "));
                }
                Some(_) => {}
            }
        }
        let (hn, co, si) = v.table_offsets.ok_or("emit: voice tables not planned")?;
        let _ = writeln!(c, "#define V_HANN {hn}UL\n#define V_COS {co}UL\n#define V_SIN {si}UL");
        let _ = writeln!(c, "typedef char m_voice_ram_is_exact[sizeof(m_voice) == {}UL ? 1 : -1];\n", v.state_bytes());
        c += VOCOS_C;
    }
    if let Some(a) = &k.hear {
        c += "\n/* ---- audio encoder ---- */\n/* byte offsets of its weights and tables in weights.bin */\n";
        let _ = writeln!(c, "#define H_MATMUL_F16 {}\n#define H_MATMUL_Q8 {}\n#define H_QUANT {}\n#define H_DOT {}", a.matmul_f16, a.matmul_q8, a.quantize, a.dot);
        let mut done = std::collections::BTreeSet::new();
        for w in &a.weights {
            for (i, p) in w.planes.iter().enumerate() {
                let suffix = match (w.planes.len(), i) {
                    (1, _) => "",
                    (_, 0) => "_Q",
                    _ => "_D",
                };
                let name = format!("H_W_{}{suffix}", w.key.to_uppercase());
                match w.layer {
                    None => {
                        let _ = writeln!(c, "#define {name} {}UL", p.offset.ok_or("emit: audio encoder weights not planned")?);
                    }
                    Some(_) if done.insert(name.clone()) => {
                        let offs: Vec<String> = (0..a.hp.n_layer)
                            .map(|l| {
                                a.weights
                                    .iter()
                                    .find(|x| x.key == w.key && x.layer == Some(l))
                                    .and_then(|x| x.planes[i].offset)
                                    .map(|o| format!("{o}UL"))
                                    .ok_or_else(|| format!("emit: audio encoder {} missing in layer {l}", w.key))
                            })
                            .collect::<Result<_, _>>()?;
                        let _ = writeln!(c, "static const unsigned long {name}[H_NL] = {{{}}};", offs.join(", "));
                    }
                    Some(_) => {}
                }
            }
        }
        let [hn, co, si, fb] = a.table_offsets.ok_or("emit: audio encoder tables not planned")?;
        let _ = writeln!(c, "#define H_HANN {hn}UL\n#define H_COS {co}UL\n#define H_SIN {si}UL\n#define H_MELFB {fb}UL");
        let _ = writeln!(c, "typedef char m_hear_ram_is_exact[sizeof(m_hear) == {}UL ? 1 : -1];\n", a.state_bytes());
        c += HEAR_C;
    }

    if let Some(v) = &k.see {
        c += "\n/* ---- vision tower ---- */\n/* byte offsets of its weights and tables in weights.bin */\n";
        let _ = writeln!(c, "#define S_MATMUL {}\n#define S_DOT {}", v.matmul, v.dot);
        // one query (all heads) against every patch: keys and values strided in qkv
        let hd = if v.attn == "k_attn64_neon" { String::new() } else { "S_HD, ".into() };
        let _ = writeln!(c, "#define S_ATTN(o, q, k, v, att) {}(o, q, k, v, att, S_NP, S_NH, S_NH, {hd}3 * S_D, {:?}f, 0, 0, S_NH)", v.attn, 1.0f32 / (v.hp.head_dim() as f32).sqrt());
        if v.q8 {
            let _ = writeln!(c, "#define S_MATMUL_Q8 {}\n#define S_QUANT {}", v.matmul_q8, v.quantize);
        }
        // every plane: S_W_<KEY> (F or Q plane), S_W_<KEY>_D (the Q8_0 scales)
        let mut done = std::collections::BTreeSet::new();
        for w in &v.weights {
            for (pi, _) in w.planes.iter().enumerate() {
                let name = format!("S_W_{}{}", w.key.to_uppercase(), if pi == 1 { "_D" } else { "" });
                let off = |x: &SeeWeightRef| x.planes.get(pi).and_then(|p| p.offset);
                match w.layer {
                    None => {
                        let _ = writeln!(c, "#define {name} {}UL", off(w).ok_or("emit: vision tower weights not planned")?);
                    }
                    Some(_) if done.insert(name.clone()) => {
                        let offs: Vec<String> = (0..v.hp.n_layer)
                            .map(|l| {
                                v.weights
                                    .iter()
                                    .find(|x| x.key == w.key && x.layer == Some(l))
                                    .and_then(off)
                                    .map(|o| format!("{o}UL"))
                                    .ok_or_else(|| format!("emit: vision tower {} missing in layer {l}", w.key))
                            })
                            .collect::<Result<_, _>>()?;
                        let _ = writeln!(c, "static const unsigned long {name}[S_NL] = {{{}}};", offs.join(", "));
                    }
                    Some(_) => {}
                }
            }
        }
        let [pw, po, co, si] = v.table_offsets.ok_or("emit: vision tower tables not planned")?;
        let _ = writeln!(c, "#define S_PATCH {pw}UL\n#define S_POS {po}UL\n#define S_COS {co}UL\n#define S_SIN {si}UL");
        let _ = writeln!(c, "typedef char m_see_ram_is_exact[sizeof(m_see) == {}UL ? 1 : -1];\n", v.state_bytes());
        c += SEE_C;
    }
    if let Some(d) = &k.decide {
        c += "\n/* ---- decision heads ---- */\n";
        for w in &d.weights {
            let _ = writeln!(c, "#define D_W_{} {}UL", w.key.to_uppercase(), w.plane.offset.ok_or("emit: decision heads not planned")?);
        }
        let _ = writeln!(c, "#define D_EPS {:e}f\n#define D_TEMP {:?}\nstatic const char d_system[] = {};", d.eps, d.temperature, c_string(&d.system_prompt));
        c += DECIDE_C;
        c += TICK_C;
    }

    let own_say = k.voice.is_some() && tok.tts.is_some();
    // the projects' own drivers (say.c: TTS; listen.c: speech recognizer); say.o is
    // linked into the demo, listen.o only into a program that holds the recognizer
    // next to another model
    let own: Vec<&str> = [("say", own_say), ("listen", k.hear.is_some())].into_iter().filter(|x| x.1).map(|x| x.0).collect();
    let sub = subs(info);
    let (sub_h, sub_f, sub_o, sub_r) = sub_make(&sub, "$(B)", false);
    // a voice agent's demo has the realtime voice chat (talk.c, threads)
    let talk = info.voice_sub && info.hear_sub;
    // ---- Makefile ----
    let mk = format!(
        r#"# Generated by {conv} from {src} for target {tgt}. Do not edit.
#   make                     demo binary build/model
#   make dump                logits dump binary build/model_dump (for ggufc verify)
#   make FREESTANDING=1 ...  the model library without libc and libm (rt.c instead);
#                            the demo driver still uses the host C library
#   make check-freestanding  links the library (model, rt, weights) on its own and
#                            fails if any symbol is left undefined
ifeq ($(origin CC),default)
CC = {cc}
endif
CFLAGS ?= {cflags}
STRICT = -std=c99 -Wall -Wextra -Wpedantic -Werror -Wvla
SRC = model.c model.h kernels_generic.c{neon}{sync}{drive} rt.h tokenizer.c unicode_flags.h
FREESTANDING ?= 0

# {wnote}
WEXT = {wext}
WOBJ = {wobj}

ifeq ($(FREESTANDING),1)
B = build/fs
# No libc or libm headers or functions (rt.c provides the few used); the link check
# below proves it. Not -ffreestanding: with clang it costs about 30 percent of decode
# speed and changes no symbol the library needs. rt.c itself is built freestanding.
LIBFLAGS = -DM_FREESTANDING -fno-math-errno -fno-stack-protector -fno-stack-check
RT = $(B)/rt.o
else
B = build
LIBFLAGS =
RT =
endif

all: $(B)/model
dump: $(B)/model_dump

$(B)/weights.o: weights.S weights.bin
	@mkdir -p $(B)
	$(CC) -DWEIGHTS_BIN='"weights.bin"' -c weights.S -o $@

$(B)/rt.o: rt.c rt.h
	@mkdir -p $(B)
	$(CC) $(STRICT) $(CFLAGS) -ffreestanding -fno-stack-protector -fno-stack-check -c rt.c -o $@

$(B)/model.o: $(SRC)
	@mkdir -p $(B)
	$(CC) $(STRICT) $(CFLAGS) $(LIBFLAGS) $(WEXT) -c model.c -o $@

$(B)/main.o: main.c $(SRC){sayh}
	@mkdir -p $(B)
	$(CC) $(STRICT) $(CFLAGS) $(WEXT){sayflags} -c main.c -o $@

$(B)/model: $(B)/model.o $(B)/main.o $(WOBJ) $(RT){sayobj}
	$(CC) -o $@ $^ {libs}
{sayrules}
$(B)/model_dump.o: $(SRC)
	@mkdir -p $(B)
	$(CC) $(STRICT) $(CFLAGS) $(LIBFLAGS) $(WEXT) -DLOGITS_DUMP -c model.c -o $@

$(B)/main_dump.o: main.c model.h
	@mkdir -p $(B)
	$(CC) $(STRICT) $(CFLAGS) $(WEXT) -DLOGITS_DUMP -c main.c -o $@

$(B)/model_dump: $(B)/model_dump.o $(B)/main_dump.o $(WOBJ) $(RT)
	$(CC) -o $@ $^ {libs}

check-freestanding:
	$(MAKE) FREESTANDING=1 build/fs/model.o build/fs/rt.o{wfs}
	ld -r build/fs/model.o build/fs/rt.o{wfs} -o build/fs/libmodel.o
	@u=$$(nm -u build/fs/libmodel.o{wfilter}); if [ -n "$$u" ]; then echo "undefined symbols:"; echo "$$u"; exit 1; fi
	@echo "freestanding: build/fs/libmodel.o has no undefined symbols"

clean:
	rm -rf build

.PHONY: all dump check-freestanding clean
{image}"#,
        conv = info.converter,
        src = info.source,
        tgt = info.target,
        cc = info.cc,
        cflags = info.cflags.join(" "),
        neon = if k.cfg.isa == Isa::Neon { " kernels_neon.c" } else { "" },
        sync = if mc || k.decide.is_some() { " kernels_sync.c" } else { "" },
        drive = if k.decide.is_some() { " drive.c" } else if talk { " talk.c talk_core.h" } else { "" },
        libs = if mc || k.decide.is_some() || talk || info.hear_sub { "-lm -lpthread" } else { "-lm" },
        sayh = if own_say { " say.h".to_owned() } else { sub_h },
        sayflags = sub_f,
        sayobj = if own_say { " $(B)/say.o".to_owned() } else { sub_o },
        sayrules = own.iter().map(|d| format!("\n$(B)/{d}.o: {d}.c {d}.h $(SRC)\n\t@mkdir -p $(B)\n\t$(CC) $(STRICT) $(CFLAGS) $(LIBFLAGS) $(WEXT) -c {d}.c -o $@\n")).collect::<String>() + &sub_r,
        // a decision build's reflex loop runs on one more CPU than the model's (stack)
        image = info.image.as_ref().map(|i| image_make(i, k.cfg.cores + u32::from(k.decide.is_some()), &own, &sub)).unwrap_or_default(),
        wnote = if k.weights_external {
            "weights.bin is over the link limit: the programs map it at run time (next to build/, or $GGUFC_WEIGHTS)"
        } else {
            "weights.bin is linked into the programs (weights.S)"
        },
        wext = if k.weights_external { "-DM_WEIGHTS_EXTERNAL" } else { "" },
        wobj = if k.weights_external { "" } else { "$(B)/weights.o" },
        wfs = if k.weights_external { "" } else { " build/fs/weights.o" },
        wfilter = if k.weights_external { " | grep -v m_weights_base" } else { "" },
    );

    let mut files = vec![
        File { name: "model.h", text: h },
        File { name: "model.c", text: c },
        File { name: "kernels_generic.c", text: KERNELS_GENERIC.to_owned() },
        File { name: "main.c", text: MAIN_C.to_owned() },
        File { name: "weights.S", text: info.prefix.as_ref().map_or_else(|| WEIGHTS_S.to_owned(), |p| WEIGHTS_S.replace("m_weights", &format!("{p}_weights"))) },
        File { name: "Makefile", text: mk },
        File { name: "rt.c", text: RT_C.to_owned() },
        File { name: "rt.h", text: RT_H.to_owned() },
        File { name: "tokenizer.c", text: TOKENIZER_C.to_owned() },
        File { name: "unicode_flags.h", text: UNICODE_FLAGS_H.to_owned() },
    ];
    if k.cfg.isa == Isa::Neon {
        files.push(File { name: "kernels_neon.c", text: KERNELS_NEON.to_owned() });
    }
    if mc || k.decide.is_some() {
        files.push(File { name: "kernels_sync.c", text: KERNELS_SYNC.to_owned() });
    }
    if k.decide.is_some() {
        files.push(File { name: "drive.c", text: DRIVE_C.to_owned() });
    }
    if talk {
        files.push(File { name: "talk.c", text: TALK_C.to_owned() });
        files.push(File { name: "talk_core.h", text: TALK_CORE_H.to_owned() });
    }
    if let (true, Some(v)) = (own_say, &k.voice) {
        let max = v.max_push.max(v.max_end);
        let sh = format!(
            "{banner}#ifndef SAY_H\n#define SAY_H\n\n/* Text to speech with {src} (say.c): usable next to another model, needs no\n * model.h. PCM is 32-bit float, mono, SAY_RATE Hz. */\n#include <stdint.h>\n\n#define SAY_RATE {rate}\n#define SAY_MAX_PCM {max} /* the most samples one say_step writes */\n\nint say_begin(const char *text); /* 0, or < 0 if the text does not fit */\nint say_step(float *pcm, int max, int *done); /* samples written; *done = 1 once the utterance is complete */\nint say_ids(const int32_t **ids); /* the generated ids so far */\n\n#endif\n",
            src = info.source,
            rate = v.hp.rate,
        );
        files.push(File { name: "say.h", text: sh });
        files.push(File { name: "say.c", text: SAY_C.to_owned() });
    }
    if let Some(h) = &k.hear {
        let lh = format!(
            "{banner}#ifndef LISTEN_H\n#define LISTEN_H\n\n/* Speech to text with {src} (listen.c): usable next to another model, needs no\n * model.h. PCM is 32-bit float, mono, LISTEN_RATE Hz. */\n#include <stdint.h>\n\n#define LISTEN_RATE {rate}\n#define LISTEN_MAX_SAMPLES {max} /* the most samples listen_text takes */\n#define LISTEN_CORES {cores} /* cores 1 .. LISTEN_CORES - 1 run listen_worker on threads of the program */\n\nint listen_text(const float *pcm, int n, char *text, int max); /* the transcript's length, or < 0 */\nint listen_ids(const int32_t **ids); /* the ids the last listen_text generated */\nvoid listen_worker(int core); /* the recognizer's worker loop for core (never returns) */\n\n#endif\n",
            src = info.source,
            rate = h.hp.rate,
            max = h.max_samples,
            cores = k.cfg.cores,
        );
        files.push(File { name: "listen.h", text: lh });
        files.push(File { name: "listen.c", text: LISTEN_C.to_owned() });
    }
    if let Some(img) = &info.image {
        files.push(File { name: "platform.c", text: IMAGE_PLATFORM_C.to_owned() });
        files.push(File { name: "bb.h", text: BB_H.to_owned() });
        files.push(File { name: "boot_aarch64.S", text: IMAGE_BOOT_S.to_owned() });
        files.push(File { name: "image.ld", text: IMAGE_LD.to_owned() });
        files.push(File { name: "boot.cmd", text: boot_cmd(img, &banner) });
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_literals_round_trip() {
        for f in [1.0f32, 0.125, 1e-5, -0.5403023, 100000.0, 3.4028235e38, 1.1754944e-38] {
            let s = cf(f);
            assert!(s.ends_with('f'));
            assert_eq!(s.trim_end_matches('f').parse::<f32>().unwrap(), f);
            assert!(s.contains('.') || s.contains('e'), "{s} is not a float literal");
        }
    }

    #[test]
    fn image_make_uses_the_profile_addresses() {
        let i = ImageInfo { triple: "aarch64-none-elf".into(), uart_base: 0x0900_0000, ns16550_shift: None, ram_base: 0x4000_0000, load_addr: 0x4020_0000, stack_bytes: 1 << 20, initrd_addr: 0x5000_0000, cpus: vec![] };
        let b = boot_cmd(&i, "/* Generated by test. Do not edit. */\n");
        assert!(b.contains("load ${devtype} ${devnum}:${distro_bootpart} 0x40200000 model.img"), "{b}");
        assert!(b.contains("booti 0x40200000 0x50000000:${filesize} ${fdtcontroladdr}"), "{b}");
        assert!(b.starts_with("# Generated by test. Do not edit.\n"), "{b}");
        let m = image_make(&i, 4, &[], &[]);
        let n = image_make(&ImageInfo { ns16550_shift: Some(2), uart_base: 0xfeb5_0000, ..i.clone() }, 1, &[], &[]);
        assert!(n.contains("-DM_UART_BASE=0xfeb50000ul -DM_UART_NS16550 -DM_UART_SHIFT=2"), "{n}");
        let c = image_make(&ImageInfo { cpus: vec![0x400, 0x500], ..i.clone() }, 2, &[], &[]);
        let v = image_make(&i, 4, &[], &[("voice", "say", "M_SAY_SUB")]);
        assert!(v.contains("-DM_SAY_SUB -Ivoice") && v.contains("voice/$(I)/say.o") && !m.contains("M_SAY_SUB"), "{v}");
        // voice agent: the TTS and the recognizer both linked in, each built by its own Makefile
        let a = image_make(&i, 4, &[], &[("voice", "say", "M_SAY_SUB"), ("hear", "listen", "M_LISTEN_SUB")]);
        for want in ["-DM_SAY_SUB -Ivoice -DM_LISTEN_SUB -Ihear", "voice/$(I)/say.o", "hear/$(I)/listen.o hear/$(I)/weights.o", "$(MAKE) -C hear $(I)/model.o $(I)/listen.o $(I)/weights.o", "platform.c bb.h $(SRC) voice/say.h hear/listen.h"] {
            assert!(a.contains(want), "missing {want}: {a}");
        }
        // a recognizer project builds its listen.o for the program that links it
        let l = image_make(&i, 1, &["listen"], &[]);
        assert!(l.contains("$(I)/listen.o: listen.c listen.h $(SRC)") && !l.contains("weights.o $(I)/listen.o"), "{l}");
        assert!(c.contains("-DM_CPU_LIST=0x400,0x500") && c.contains("--defsym=M_MAIN_STACK=1"), "{c}");
        assert!(n.contains("--defsym=M_MAIN_STACK=0") && !n.contains("M_CPU_LIST"), "{n}");
        for want in ["--target=aarch64-none-elf", "-DM_TEXT_OFFSET=0x200000", "--defsym=M_LOAD_ADDR=0x40200000", "--defsym=M_STACK_BYTES=0x100000", "--defsym=M_CORES=4", "-DM_UART_BASE=0x9000000ul", "image-initrd:", "-DM_WEIGHTS_EXTERNAL"] {
            assert!(m.contains(want), "missing {want}");
        }
    }

    #[test]
    fn c_strings_escape_everything_but_printable_ascii() {
        assert_eq!(c_string("a\"b\\c\n?"), r#""a\"b\\c\n\?""#);
        assert_eq!(c_string("é"), r#""\303\251""#);
        assert_eq!(c_string("<|im_start|>system\n"), r#""<|im_start|>system\n""#);
    }
}
