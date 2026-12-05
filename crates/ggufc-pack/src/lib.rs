//! Weight packer. Writes weights.bin exactly as `plan_weights` laid it out:
//!   F32 plane  the tensor's f32 values, row major [rows][cols]
//!   Q8_0       "exact" pack: the GGUF's int8 quants as one plane [rows][cols] and its
//!              fp16 scales as another [rows][cols / 32]; same numbers, new layout.
//!   Q5_0, Q4_K, Q6_K  the GGUF blocks unchanged, one plane (rows are contiguous).
//!   RoPE       the folded cos and sin tables, f32 [ctx][rope_dim / 2], after the weights.
//!   Voice      the speech decoder's tensors from its own GGUF (f32 as is, the fp16
//!              convolution taps as stored), then its Hann, cos and sin tables (f32).
//! Values are little endian (all supported targets are). Padding bytes are zero. Same inputs give the same bytes.

use std::io::Write;

use ggufc_gguf::{GgmlType, Gguf};
use ggufc_ir::kernel::{KernelIr, Plane};

/// CRC-32 (IEEE 802.3, reflected, as zlib and the ARMv8 CRC32 instructions compute it).
pub fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    let mut c = !crc;
    for &b in data {
        c = TABLE[((c ^ u32::from(b)) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// A U-Boot script image (boot.scr): a legacy uImage of type script, uncompressed, that
/// U-Boot's `source` command and distro boot run, as `mkimage -A arm64 -O linux -T script
/// -C none -n <name> -d <cmd>` writes it, with a zero time stamp so the output is
/// deterministic. Header (64 bytes, big endian): magic, header CRC, time, data size, load
/// and entry address, data CRC, OS, arch, type, compression, 32 byte name. Data: the
/// script length, a 0 terminator, the script.
pub fn uboot_script(name: &str, script: &[u8]) -> Result<Vec<u8>, String> {
    if name.len() > 31 {
        return Err(format!("boot script name '{name}' is longer than 31 bytes"));
    }
    let len = u32::try_from(script.len()).map_err(|_| "boot script too large")?;
    let mut data = Vec::with_capacity(script.len() + 8);
    data.extend(len.to_be_bytes());
    data.extend(0u32.to_be_bytes());
    data.extend(script);
    let mut h = [0u8; 64];
    h[0..4].copy_from_slice(&0x2705_1956u32.to_be_bytes());
    h[12..16].copy_from_slice(&(data.len() as u32).to_be_bytes());
    h[24..28].copy_from_slice(&crc32_update(0, &data).to_be_bytes());
    h[28] = 5; // IH_OS_LINUX
    h[29] = 22; // IH_ARCH_ARM64
    h[30] = 6; // IH_TYPE_SCRIPT
    h[31] = 0; // IH_COMP_NONE
    h[32..32 + name.len()].copy_from_slice(name.as_bytes());
    let hcrc = crc32_update(0, &h);
    h[4..8].copy_from_slice(&hcrc.to_be_bytes());
    let mut out = h.to_vec();
    out.extend(data);
    Ok(out)
}

/// Passes bytes through to `inner` and keeps their CRC-32.
struct CrcWriter<'a, W: Write> {
    inner: &'a mut W,
    crc: u32,
}

impl<W: Write> Write for CrcWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.crc = crc32_update(self.crc, &buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Writes the packed weights to `out`; returns the number of bytes written and their
/// CRC-32 (compiled into the model, so an image that loads its weights separately can
/// check them before use).
/// `voice`: the mmproj GGUF (speech decoder, audio encoder or vision tower); `heads`:
/// the decision heads GGUF.
pub fn pack(g: &Gguf, voice: Option<&Gguf>, heads: Option<&Gguf>, k: &KernelIr, out: &mut impl Write) -> Result<(u64, u32), String> {
    let mut cw = CrcWriter { inner: out, crc: 0 };
    let n = pack_to(g, voice, heads, k, &mut cw)?;
    Ok((n, cw.crc))
}

fn pack_to(g: &Gguf, voice: Option<&Gguf>, heads: Option<&Gguf>, k: &KernelIr, out: &mut impl Write) -> Result<u64, String> {
    let total = k.weights_bytes.ok_or("pack: run plan_weights first")?;
    let mut pos = 0u64;
    let pad = |out: &mut dyn Write, pos: &mut u64, to: u64| -> Result<(), String> {
        if to < *pos {
            return Err(format!("pack: offsets go backwards ({to} < {pos})"));
        }
        out.write_all(&vec![0u8; (to - *pos) as usize]).map_err(|e| e.to_string())?;
        *pos = to;
        Ok(())
    };
    for w in &k.weights {
        let t = g.tensor(&w.src).map_err(|e| e.to_string())?;
        if t.info.ty != w.ty || t.info.dims != w.dims {
            return Err(format!("pack: tensor '{}' changed since lowering", w.src));
        }
        for p in &w.planes {
            let off = p.offset.ok_or("pack: plane without offset")?;
            pad(out, &mut pos, off)?;
            let bytes: Vec<u8> = match (w.ty, p.plane) {
                (GgmlType::F32, Plane::F) => t.data.to_vec(),
                (GgmlType::Q8_0, Plane::Q) => t.blocks().flat_map(|b| b[2..34].iter().copied()).collect(),
                (GgmlType::Q8_0, Plane::D) => t.blocks().flat_map(|b| b[0..2].iter().copied()).collect(),
                (GgmlType::Q5_0 | GgmlType::Q4K | GgmlType::Q6K, Plane::B) => t.data.to_vec(),
                (ty, plane) => return Err(format!("pack: no layout for {ty} plane {plane:?}")),
            };
            if bytes.len() as u64 != p.bytes {
                return Err(format!("pack: '{}' plane {:?} is {} bytes, planned {}", w.src, p.plane, bytes.len(), p.bytes));
            }
            out.write_all(&bytes).map_err(|e| e.to_string())?;
            pos += p.bytes;
        }
    }
    let (cos, sin) = k.rope_offsets.ok_or("pack: run plan_weights first")?;
    for (off, t) in [(cos, &k.consts.rope_cos), (sin, &k.consts.rope_sin)] {
        pad(out, &mut pos, off)?;
        let bytes: Vec<u8> = t.iter().flat_map(|f| f.to_le_bytes()).collect();
        out.write_all(&bytes).map_err(|e| e.to_string())?;
        pos += bytes.len() as u64;
    }
    if let Some(t) = &k.tok {
        for ((name, data), (pname, off)) in t.blobs().into_iter().zip(&k.tok_offsets) {
            if name != *pname {
                return Err(format!("pack: tokenizer table {name} was planned as {pname}"));
            }
            pad(out, &mut pos, *off)?;
            out.write_all(&data).map_err(|e| e.to_string())?;
            pos += data.len() as u64;
        }
    }
    if let Some(v) = &k.voice {
        let vg = voice.ok_or("pack: the model has a voice decoder but no voice GGUF was given")?;
        for w in &v.weights {
            let t = vg.tensor(&w.src).map_err(|e| e.to_string())?;
            if t.info.ty != w.ty || t.info.dims != w.dims || t.data.len() as u64 != w.plane.bytes {
                return Err(format!("pack: voice tensor '{}' changed since lowering", w.src));
            }
            pad(out, &mut pos, w.plane.offset.ok_or("pack: voice plane without offset")?)?;
            out.write_all(t.data).map_err(|e| e.to_string())?;
            pos += w.plane.bytes;
        }
        let (h, c, s) = v.table_offsets.ok_or("pack: run plan_weights first")?;
        for (off, t) in [(h, &v.hann), (c, &v.cos), (s, &v.sin)] {
            pad(out, &mut pos, off)?;
            let bytes: Vec<u8> = t.iter().flat_map(|f| f.to_le_bytes()).collect();
            out.write_all(&bytes).map_err(|e| e.to_string())?;
            pos += bytes.len() as u64;
        }
    }
    if let Some(h) = &k.hear {
        let hg = voice.ok_or("pack: the model has an audio encoder but no mmproj GGUF was given")?;
        for w in &h.weights {
            let t = hg.tensor(&w.src).map_err(|e| e.to_string())?;
            let n: u64 = w.dims.iter().product();
            // the position table: only the rows the encoder uses (its first rows)
            let same = if w.key == "pos" { t.info.dims[0] == w.dims[0] && t.info.dims[1] >= w.dims[1] } else { t.info.dims == w.dims };
            if t.info.ty != w.ty || !same {
                return Err(format!("pack: audio encoder tensor '{}' changed since lowering", w.src));
            }
            for p in &w.planes {
                pad(out, &mut pos, p.offset.ok_or("pack: audio encoder plane without offset")?)?;
                let bytes: Vec<u8> = match (w.ty, p.plane) {
                    (GgmlType::F32, Plane::F) => t.data[..(n * 4) as usize].to_vec(),
                    (GgmlType::F16, Plane::B) => t.data.to_vec(),
                    (GgmlType::Q8_0, Plane::Q) => t.blocks().flat_map(|b| b[2..34].iter().copied()).collect(),
                    (GgmlType::Q8_0, Plane::D) => t.blocks().flat_map(|b| b[0..2].iter().copied()).collect(),
                    (ty, plane) => return Err(format!("pack: no audio encoder layout for {ty} plane {plane:?}")),
                };
                if bytes.len() as u64 != p.bytes {
                    return Err(format!("pack: '{}' plane {:?} is {} bytes, planned {}", w.src, p.plane, bytes.len(), p.bytes));
                }
                out.write_all(&bytes).map_err(|e| e.to_string())?;
                pos += p.bytes;
            }
        }
        let offs = h.table_offsets.ok_or("pack: run plan_weights first")?;
        for (off, t) in offs.into_iter().zip([&h.hann, &h.cos, &h.sin, &h.mel_fb]) {
            pad(out, &mut pos, off)?;
            let bytes: Vec<u8> = t.iter().flat_map(|f| f.to_le_bytes()).collect();
            out.write_all(&bytes).map_err(|e| e.to_string())?;
            pos += bytes.len() as u64;
        }
    }
    if let Some(v) = &k.see {
        let vg = voice.ok_or("pack: the model has a vision tower but no mmproj GGUF was given")?;
        for w in &v.weights {
            let t = vg.tensor(&w.src).map_err(|e| e.to_string())?;
            if t.info.ty != w.ty || t.info.dims != w.dims {
                return Err(format!("pack: vision tower tensor '{}' changed since lowering", w.src));
            }
            for p in &w.planes {
                pad(out, &mut pos, p.offset.ok_or("pack: vision tower weight without offset")?)?;
                let bytes: Vec<u8> = match (w.ty, p.plane) {
                    (GgmlType::F32, Plane::F) => t.data.to_vec(),
                    (GgmlType::Q8_0, Plane::Q) => t.blocks().flat_map(|b| b[2..34].iter().copied()).collect(),
                    (GgmlType::Q8_0, Plane::D) => t.blocks().flat_map(|b| b[0..2].iter().copied()).collect(),
                    (ty, plane) => return Err(format!("pack: no vision tower layout for {ty} plane {plane:?}")),
                };
                if bytes.len() as u64 != p.bytes {
                    return Err(format!("pack: '{}' plane {:?} is {} bytes, planned {}", w.src, p.plane, bytes.len(), p.bytes));
                }
                out.write_all(&bytes).map_err(|e| e.to_string())?;
                pos += p.bytes;
            }
        }
        let offs = v.table_offsets.ok_or("pack: run plan_weights first")?;
        for (off, t) in offs.into_iter().zip([&v.patch_w, &v.pos, &v.cos, &v.sin]) {
            pad(out, &mut pos, off)?;
            let bytes: Vec<u8> = t.iter().flat_map(|f| f.to_le_bytes()).collect();
            out.write_all(&bytes).map_err(|e| e.to_string())?;
            pos += bytes.len() as u64;
        }
    }
    if let Some(d) = &k.decide {
        let hg = heads.ok_or("pack: the model has decision heads but no heads GGUF was given")?;
        for w in &d.weights {
            let t = hg.tensor(&w.src).map_err(|e| e.to_string())?;
            if t.info.ty != GgmlType::F32 || t.info.dims != w.dims || t.data.len() as u64 != w.plane.bytes {
                return Err(format!("pack: decision head tensor '{}' changed since lowering", w.src));
            }
            pad(out, &mut pos, w.plane.offset.ok_or("pack: decision head weight without offset")?)?;
            out.write_all(t.data).map_err(|e| e.to_string())?;
            pos += w.plane.bytes;
        }
    }
    pad(out, &mut pos, total)?;
    Ok(pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_the_standard_check_value() {
        assert_eq!(crc32_update(0, b"123456789"), 0xcbf4_3926);
        let (a, b) = b"123456789".split_at(4);
        assert_eq!(crc32_update(crc32_update(0, a), b), 0xcbf4_3926, "chains");
        assert_eq!(crc32_update(0, b""), 0);
    }

    #[test]
    fn uboot_script_header() {
        let s = uboot_script("ggufc", b"echo hi\n").unwrap();
        assert_eq!(s.len(), 64 + 8 + 8);
        assert_eq!(&s[0..4], &[0x27, 0x05, 0x19, 0x56]);
        assert_eq!(u32::from_be_bytes(s[12..16].try_into().unwrap()), 16);
        assert_eq!(u32::from_be_bytes(s[24..28].try_into().unwrap()), crc32_update(0, &s[64..]));
        let mut h = s[..64].to_vec();
        let hcrc = u32::from_be_bytes(h[4..8].try_into().unwrap());
        h[4..8].fill(0);
        assert_eq!(hcrc, crc32_update(0, &h));
        assert_eq!((s[28], s[29], s[30], s[31]), (5, 22, 6, 0));
        assert_eq!(&s[64..72], &[0, 0, 0, 8, 0, 0, 0, 0]);
        assert_eq!(&s[72..], b"echo hi\n");
        assert!(uboot_script(&"x".repeat(32), b"").is_err());
    }
}
