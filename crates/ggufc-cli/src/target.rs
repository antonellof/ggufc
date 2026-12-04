//! Target profiles: a small, strict subset of TOML. Lines are `key = value` where value
//! is a "string", an integer (decimal or 0x hex, `_` separators allowed) or an array of
//! strings on one line; `#` starts a comment. Unknown keys, duplicate keys and anything
//! else are errors (no new dependency for this).
//!
//! `platform = "image"` (default "hosted") builds the model as an arm64 kernel image too
//! and needs `triple`, `console`, `ram_base`, `load_addr` and `ram_bytes`. It may list
//! the CPUs that compute, by MPIDR: `cpus = ["0x400", "0x500"]` (the first one runs the
//! main loop; when the boot CPU is not listed, the image moves there and parks the boot
//! CPU). Without `cpus`: the boot CPU, then the device tree's other CPUs in order.

use std::collections::BTreeMap;

use ggufc_ir::kernel::Isa;

#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    pub name: String,
    pub isa: Isa,
    pub cc: String,
    pub cflags: Vec<String>,
    pub ubatch: u32,
    /// Cores sharing each matmul (1: single core).
    pub cores: u32,
    pub align: u32,
    pub image: Option<ggufc_emit_c::ImageInfo>,
    /// RAM of the board (image platform): the converter refuses a model that cannot fit.
    pub ram_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
enum V {
    S(String),
    I(i64),
    A(Vec<String>),
}

fn string(s: &str, line: usize) -> Result<String, String> {
    let inner = s.strip_prefix('"').and_then(|s| s.strip_suffix('"')).ok_or(format!("line {line}: expected a \"string\", got {s}"))?;
    if inner.contains('"') || inner.contains('\\') {
        return Err(format!("line {line}: quotes and escapes in strings are not supported"));
    }
    Ok(inner.to_owned())
}

fn parse(text: &str) -> Result<BTreeMap<String, V>, String> {
    let mut m = BTreeMap::new();
    for (i, raw) in text.lines().enumerate() {
        let line = i + 1;
        // comment: the first '#' outside a string
        let mut in_str = false;
        let cut = raw.char_indices().find(|&(_, c)| {
            if c == '"' {
                in_str = !in_str;
            }
            c == '#' && !in_str
        });
        let l = cut.map_or(raw, |(p, _)| &raw[..p]).trim();
        if l.is_empty() {
            continue;
        }
        let (k, v) = l.split_once('=').ok_or(format!("line {line}: expected key = value"))?;
        let (k, v) = (k.trim(), v.trim());
        if k.is_empty() || !k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(format!("line {line}: bad key '{k}'"));
        }
        let val = if let Some(body) = v.strip_prefix('[') {
            let body = body.strip_suffix(']').ok_or(format!("line {line}: arrays must close on the same line"))?.trim();
            let items = if body.is_empty() { vec![] } else { body.split(',').map(|s| string(s.trim(), line)).collect::<Result<_, _>>()? };
            V::A(items)
        } else if v.starts_with('"') {
            V::S(string(v, line)?)
        } else {
            let digits = v.replace('_', "");
            let n = match digits.strip_prefix("0x") {
                Some(h) => i64::from_str_radix(h, 16),
                None => digits.parse(),
            };
            V::I(n.map_err(|_| format!("line {line}: bad value '{v}'"))?)
        };
        if m.insert(k.to_owned(), val).is_some() {
            return Err(format!("line {line}: duplicate key '{k}'"));
        }
    }
    Ok(m)
}

impl Target {
    pub fn parse(text: &str) -> Result<Target, String> {
        let mut m = parse(text)?;
        let mut take = |k: &str| m.remove(k).ok_or(format!("missing key '{k}'"));
        let s = |v: V, k: &str| match v {
            V::S(s) => Ok(s),
            _ => Err(format!("'{k}' must be a string")),
        };
        let a = |v: V, k: &str| match v {
            V::A(a) => Ok(a),
            _ => Err(format!("'{k}' must be an array of strings")),
        };
        let u = |v: V, k: &str| match v {
            V::I(i) if (1..=1 << 20).contains(&i) => Ok(i as u32),
            _ => Err(format!("'{k}' must be an integer in 1..2^20")),
        };
        let name = s(take("name")?, "name")?;
        let isa_list = a(take("isa")?, "isa")?;
        let cc = s(take("cc")?, "cc")?;
        let cflags = a(take("cflags")?, "cflags")?;
        let ubatch = u(take("ubatch")?, "ubatch")?;
        let align = u(take("align")?, "align")?;
        let addr = |v: V, k: &str| match v {
            V::I(i) if i >= 0 => Ok(i as u64),
            _ => Err(format!("'{k}' must be a non negative integer")),
        };
        let cores_key = m.remove("cores");
        let cores = match cores_key {
            None => 1,
            Some(V::I(i)) if (1..=64).contains(&i) => i as u32,
            Some(_) => return Err("'cores' must be an integer in 1..64".into()),
        };
        let platform = m.remove("platform").map(|v| s(v, "platform")).transpose()?.unwrap_or_else(|| "hosted".into());
        let (image, ram_bytes) = match platform.as_str() {
            "hosted" => (None, None),
            "image" => {
                let mut take = |k: &str| m.remove(k).ok_or(format!("platform \"image\" needs key '{k}'"));
                let triple = s(take("triple")?, "triple")?;
                if triple != "aarch64-none-elf" {
                    return Err(format!("triple '{triple}': the image platform supports aarch64-none-elf"));
                }
                let console = s(take("console")?, "console")?;
                // pl011@0x<addr>, or ns16550@0x<addr>[,shift=0|2] (default shift 2: 32 bit registers)
                let bad = || format!("console '{console}': supported are pl011@0x<address> and ns16550@0x<address>[,shift=0|2]");
                let hex = |h: &str| u64::from_str_radix(h, 16).map_err(|_| bad());
                let (uart_base, ns16550_shift) = if let Some(h) = console.strip_prefix("pl011@0x") {
                    (hex(h)?, None)
                } else if let Some(r) = console.strip_prefix("ns16550@0x") {
                    let (h, shift) = match r.split_once(",shift=") {
                        Some((h, "0")) => (h, 0),
                        Some((h, "2")) => (h, 2),
                        Some(_) => return Err(bad()),
                        None => (r, 2),
                    };
                    (hex(h)?, Some(shift))
                } else {
                    return Err(bad());
                };
                let ram_base = addr(take("ram_base")?, "ram_base")?;
                let load_addr = addr(take("load_addr")?, "load_addr")?;
                let ram = addr(take("ram_bytes")?, "ram_bytes")?;
                const MIB2: u64 = 2 << 20;
                if !ram_base.is_multiple_of(MIB2) || !load_addr.is_multiple_of(MIB2) || load_addr < ram_base || load_addr >= ram_base + ram {
                    return Err("ram_base and load_addr must be 2 MiB aligned, with load_addr inside [ram_base, ram_base + ram_bytes)".into());
                }
                let cpus = match m.remove("cpus") {
                    None => vec![],
                    Some(v) => {
                        let list = a(v, "cpus")?;
                        let mut out = vec![];
                        for c in &list {
                            let n = match c.strip_prefix("0x") {
                                Some(h) => u64::from_str_radix(h, 16),
                                None => c.parse(),
                            }
                            .map_err(|_| format!("cpus: '{c}' is not an MPIDR (decimal or 0x hex)"))?;
                            if n & !0x00ff_00ff_ffff != 0 || out.contains(&n) {
                                return Err(format!("cpus: '{c}' is not a valid MPIDR affinity, or is listed twice"));
                            }
                            out.push(n);
                        }
                        if out.is_empty() || out.len() > 64 {
                            return Err("cpus: list 1 to 64 MPIDRs".into());
                        }
                        out
                    }
                };
                (Some(ggufc_emit_c::ImageInfo { triple, uart_base, ns16550_shift, ram_base, load_addr, stack_bytes: 1 << 20, initrd_addr: 0, cpus }), Some(ram))
            }
            other => return Err(format!("platform '{other}' is not supported (hosted, image)")),
        };
        if let Some(k) = m.keys().next() {
            return Err(format!("unknown key '{k}'"));
        }
        let isa = match isa_list.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
            [] => Isa::Generic,
            ["neon", "dotprod"] => Isa::Neon,
            other => return Err(format!("unsupported isa {other:?} (supported: [] and [\"neon\", \"dotprod\"])")),
        };
        // with a cpu list and no `cores`, compute on all listed cpus
        let cores = match (&image, cores_key) {
            (Some(i), None) if !i.cpus.is_empty() => i.cpus.len() as u32,
            _ => cores,
        };
        if let Some(i) = image.as_ref().filter(|i| !i.cpus.is_empty() && cores as usize > i.cpus.len()) {
            return Err(format!("cores = {cores} but cpus lists {} CPUs", i.cpus.len()));
        }
        Ok(Target { name, isa, cc, cflags, ubatch, cores, align, image, ram_bytes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_shipped_profiles() {
        for f in ["host-generic", "host-neon", "aarch64-neon-dotprod", "qemu-virt", "rk3588"] {
            let p = format!("{}/../../targets/{f}.toml", env!("CARGO_MANIFEST_DIR"));
            let t = Target::parse(&std::fs::read_to_string(&p).unwrap()).unwrap();
            assert_eq!(t.name, f);
        }
    }

    #[test]
    fn rejects_unknown_and_malformed() {
        let ok = "name = \"x\"\nisa = []\ncc = \"cc\"\ncflags = [\"-O2\"]\nubatch = 8\nalign = 64\n";
        assert_eq!(Target::parse(&ok.replace("cc = \"cc\"", "cc = \"c#c\" # comment")).unwrap().cc, "c#c");
        assert!(Target::parse(ok).is_ok());
        assert!(Target::parse(&format!("{ok}foo = 1\n")).unwrap_err().contains("unknown key 'foo'"));
        assert!(Target::parse(&format!("{ok}name = \"y\"\n")).unwrap_err().contains("duplicate"));
        assert!(Target::parse(&ok.replace("isa = []", "isa = [\"rvv\"]")).unwrap_err().contains("unsupported isa"));
        assert!(Target::parse(&ok.replace("ubatch = 8", "ubatch = 0")).is_err());
        assert_eq!(Target::parse(ok).unwrap().cores, 1);
        assert_eq!(Target::parse(&format!("{ok}cores = 4\n")).unwrap().cores, 4);
        assert!(Target::parse(&format!("{ok}cores = 0\n")).is_err());
        assert!(Target::parse(&format!("{ok}cores = 65\n")).is_err());
        let img = format!("{ok}platform = \"image\"\ntriple = \"aarch64-none-elf\"\nconsole = \"pl011@0x09000000\"\nram_base = 0x4000_0000\nload_addr = 0x40200000\nram_bytes = 1_073_741_824\n");
        let t = Target::parse(&img).unwrap();
        let i = t.image.unwrap();
        assert_eq!((i.uart_base, i.ram_base, i.load_addr, t.ram_bytes), (0x0900_0000, 0x4000_0000, 0x4020_0000, Some(1 << 30)));
        assert!(Target::parse(&img.replace("load_addr = 0x40200000", "load_addr = 0x40201000")).unwrap_err().contains("2 MiB"));
        let ns = Target::parse(&img.replace("pl011", "ns16550")).unwrap().image.unwrap();
        assert_eq!(ns.ns16550_shift, Some(2));
        assert_eq!(Target::parse(&img.replace("pl011@0x09000000", "ns16550@0x09000000,shift=0")).unwrap().image.unwrap().ns16550_shift, Some(0));
        assert!(Target::parse(&img.replace("pl011@0x09000000", "ns16550@0x09000000,shift=1")).unwrap_err().contains("console"));
        assert!(Target::parse(&img.replace("pl011", "uart9")).unwrap_err().contains("console"));
        let big = Target::parse(&format!("{img}cpus = [\"0x400\", \"0x500\", \"0x600\", \"0x700\"]\n")).unwrap();
        assert_eq!((big.cores, big.image.unwrap().cpus), (4, vec![0x400, 0x500, 0x600, 0x700]));
        assert_eq!(Target::parse(&format!("{img}cores = 2\ncpus = [\"4\", \"5\", \"6\"]\n")).unwrap().cores, 2);
        assert!(Target::parse(&format!("{img}cores = 4\ncpus = [\"4\", \"5\"]\n")).unwrap_err().contains("lists 2"));
        assert!(Target::parse(&format!("{img}cpus = [\"4\", \"4\"]\n")).unwrap_err().contains("twice"));
        assert!(Target::parse(&format!("{img}cpus = [\"x\"]\n")).unwrap_err().contains("MPIDR"));
        assert!(Target::parse(&format!("{ok}console = \"pl011@0x0\"\n")).unwrap_err().contains("unknown key 'console'"));
        assert!(Target::parse(&img.replace("ram_bytes = 1_073_741_824\n", "")).unwrap_err().contains("ram_bytes"));
    }
}
