//! Boot media without host tools: a disk image with an MBR and one FAT32 partition
//! holding the given files in its root directory, with long file names. The Raspberry Pi
//! firmware and U-Boot's distro boot read it; `dd` or any SD card writer puts it on a
//! card. Deterministic: the same files give the same bytes (fixed volume id and dates).
//!
//! Layout: partition at 1 MiB (LBA 2048), type 0x0C (FAT32, LBA). 4 KiB clusters, 32
//! reserved sectors (boot sector, FSInfo, backups at 6 and 7), two FATs, the root
//! directory in cluster 2, then each file in consecutive clusters. At least 65525
//! clusters, so readers take it for FAT32 and not FAT16.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const SECTOR: u64 = 512;
const PART_LBA: u64 = 2048;
const SPC: u64 = 8; // sectors per cluster
const CLUSTER: u64 = SECTOR * SPC;
const RESERVED: u64 = 32;
const MIN_CLUSTERS: u64 = 65_536 + 1024;
const EOC: u32 = 0x0FFF_FFFF;
const VOLUME_ID: u32 = 0x4747_5546; // "GGUF"

/// One file of the image: its name on the card and where to read it.
pub struct Entry {
    pub name: String,
    pub path: PathBuf,
}

struct Placed {
    name: String,
    path: PathBuf,
    size: u64,
    first: u32,
}

fn le16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

fn le32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// 8.3 name of the i-th file: the name itself when it is a valid upper case 8.3 name,
/// else a basis name with a numeric tail (`BCM271~1.DTB`).
fn short_name(name: &str, i: usize) -> [u8; 11] {
    let (base, ext) = match name.rfind('.') {
        Some(p) if p > 0 => (&name[..p], &name[p + 1..]),
        _ => (name, ""),
    };
    let clean = |s: &str| -> String { s.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').map(|c| c.to_ascii_uppercase()).collect() };
    let (b, e) = (clean(base), clean(ext));
    let exact = b.len() <= 8 && e.len() <= 3 && !b.is_empty() && b.len() == base.len() && e.len() == ext.len();
    let mut out = [b' '; 11];
    let stem = if exact {
        b
    } else {
        let tail = format!("~{}", i + 1);
        let keep = 8 - tail.len();
        format!("{}{tail}", &b[..b.len().min(keep)])
    };
    out[..stem.len()].copy_from_slice(stem.as_bytes());
    let e = &e[..e.len().min(3)];
    out[8..8 + e.len()].copy_from_slice(e.as_bytes());
    out
}

fn lfn_checksum(short: &[u8; 11]) -> u8 {
    short.iter().fold(0u8, |s, &c| (s >> 1 | s << 7).wrapping_add(c))
}

/// Directory entries of one file: long name entries (last first) then the 8.3 entry.
fn dir_entries(name: &str, short: &[u8; 11], first: u32, size: u64) -> Vec<[u8; 32]> {
    let units: Vec<u16> = name.encode_utf16().collect();
    let n = units.len().div_ceil(13);
    let sum = lfn_checksum(short);
    let mut out = Vec::with_capacity(n + 1);
    for k in (0..n).rev() {
        let mut e = [0u8; 32];
        e[0] = (k as u8 + 1) | if k == n - 1 { 0x40 } else { 0 };
        e[11] = 0x0F;
        e[13] = sum;
        let slot = |j: usize| -> u16 {
            let i = k * 13 + j;
            match i.cmp(&units.len()) {
                std::cmp::Ordering::Less => units[i],
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 0xFFFF,
            }
        };
        let offs = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
        for (j, &o) in offs.iter().enumerate() {
            le16(&mut e, o, slot(j));
        }
        out.push(e);
    }
    let mut e = [0u8; 32];
    e[..11].copy_from_slice(short);
    e[11] = 0x20; // archive
    le16(&mut e, 20, (first >> 16) as u16);
    le16(&mut e, 26, first as u16);
    le32(&mut e, 28, size as u32);
    out.push(e);
    out
}

/// Writes the image to `out` and returns its size in bytes.
pub fn write(out: &Path, files: &[Entry], label: &str) -> Result<u64, String> {
    if files.is_empty() {
        return Err("sdcard: no files".into());
    }
    let mut placed = vec![];
    let mut next: u32 = 3; // cluster 2 is the root directory
    for (i, f) in files.iter().enumerate() {
        if f.name.is_empty() || f.name.len() > 255 || f.name.contains(['/', '\\']) {
            return Err(format!("sdcard: bad file name {:?}", f.name));
        }
        if files[..i].iter().any(|g| g.name.eq_ignore_ascii_case(&f.name)) {
            return Err(format!("sdcard: {} given twice", f.name));
        }
        let size = std::fs::metadata(&f.path).map_err(|e| format!("{}: {e}", f.path.display()))?.len();
        if size >= 1 << 32 {
            return Err(format!("{}: {size} bytes, over FAT32's 4 GiB file limit", f.path.display()));
        }
        let first = if size == 0 { 0 } else { next };
        next += size.div_ceil(CLUSTER) as u32;
        placed.push(Placed { name: f.name.clone(), path: f.path.clone(), size, first });
    }
    // root directory: one cluster (128 entries), volume label included
    let mut dir: Vec<[u8; 32]> = vec![];
    let mut lab = [b' '; 11];
    let l: Vec<u8> = label.bytes().filter(u8::is_ascii_graphic).map(|c| c.to_ascii_uppercase()).take(11).collect();
    lab[..l.len()].copy_from_slice(&l);
    let mut v = [0u8; 32];
    v[..11].copy_from_slice(&lab);
    v[11] = 0x08;
    dir.push(v);
    for (i, p) in placed.iter().enumerate() {
        dir.extend(dir_entries(&p.name, &short_name(&p.name, i), p.first, p.size));
    }
    if dir.len() as u64 * 32 > CLUSTER {
        return Err("sdcard: too many files for one root directory cluster".into());
    }

    let used = u64::from(next) - 2;
    let clusters = (used + 1024).max(MIN_CLUSTERS);
    let fat_sectors = ((clusters + 2) * 4).div_ceil(SECTOR);
    let part_sectors = RESERVED + 2 * fat_sectors + clusters * SPC;
    let total = (PART_LBA + part_sectors) * SECTOR;
    let part = PART_LBA * SECTOR;
    let data = part + (RESERVED + 2 * fat_sectors) * SECTOR;
    let cluster_at = |c: u32| data + (u64::from(c) - 2) * CLUSTER;

    let mut f = File::create(out).map_err(|e| format!("{}: {e}", out.display()))?;
    f.set_len(total).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut put = |at: u64, b: &[u8]| -> Result<(), String> {
        f.seek(SeekFrom::Start(at)).and_then(|_| f.write_all(b)).map_err(|e| format!("{}: {e}", out.display()))
    };

    // MBR
    let mut mbr = [0u8; 512];
    le32(&mut mbr, 440, VOLUME_ID);
    mbr[446] = 0x80;
    mbr[447..450].copy_from_slice(&[0xFE, 0xFF, 0xFF]);
    mbr[450] = 0x0C;
    mbr[451..454].copy_from_slice(&[0xFE, 0xFF, 0xFF]);
    le32(&mut mbr, 454, PART_LBA as u32);
    le32(&mut mbr, 458, part_sectors as u32);
    mbr[510] = 0x55;
    mbr[511] = 0xAA;
    put(0, &mbr)?;

    // boot sector and FSInfo, with their backups at sectors 6 and 7
    let mut bs = [0u8; 512];
    bs[..3].copy_from_slice(&[0xEB, 0x58, 0x90]);
    bs[3..11].copy_from_slice(b"MSWIN4.1");
    le16(&mut bs, 11, SECTOR as u16);
    bs[13] = SPC as u8;
    le16(&mut bs, 14, RESERVED as u16);
    bs[16] = 2;
    bs[21] = 0xF8;
    le16(&mut bs, 24, 63);
    le16(&mut bs, 26, 255);
    le32(&mut bs, 28, PART_LBA as u32);
    le32(&mut bs, 32, part_sectors as u32);
    le32(&mut bs, 36, fat_sectors as u32);
    le32(&mut bs, 44, 2);
    le16(&mut bs, 48, 1);
    le16(&mut bs, 50, 6);
    bs[64] = 0x80;
    bs[66] = 0x29;
    le32(&mut bs, 67, VOLUME_ID);
    bs[71..82].copy_from_slice(&lab);
    bs[82..90].copy_from_slice(b"FAT32   ");
    bs[510] = 0x55;
    bs[511] = 0xAA;
    let mut fsi = [0u8; 512];
    le32(&mut fsi, 0, 0x4161_5252);
    le32(&mut fsi, 484, 0x6141_7272);
    le32(&mut fsi, 488, (clusters - used) as u32);
    le32(&mut fsi, 492, next);
    le32(&mut fsi, 508, 0xAA55_0000);
    for base in [0u64, 6] {
        put(part + base * SECTOR, &bs)?;
        put(part + (base + 1) * SECTOR, &fsi)?;
    }

    // FAT: media and EOC markers, the root directory, then each file's chain
    let mut fat = vec![0u8; ((u64::from(next)) * 4) as usize];
    le32(&mut fat, 0, 0x0FFF_FFF8);
    le32(&mut fat, 4, EOC);
    le32(&mut fat, 8, EOC);
    for p in &placed {
        if p.size == 0 {
            continue;
        }
        let n = p.size.div_ceil(CLUSTER) as u32;
        for c in p.first..p.first + n {
            le32(&mut fat, c as usize * 4, if c + 1 == p.first + n { EOC } else { c + 1 });
        }
    }
    for k in 0..2 {
        put(part + (RESERVED + k * fat_sectors) * SECTOR, &fat)?;
    }

    let flat: Vec<u8> = dir.iter().flatten().copied().collect();
    put(cluster_at(2), &flat)?;
    for p in &placed {
        if p.size == 0 {
            continue;
        }
        let mut src = File::open(&p.path).map_err(|e| format!("{}: {e}", p.path.display()))?;
        let mut buf = vec![0u8; 1 << 20];
        let mut at = cluster_at(p.first);
        loop {
            let k = src.read(&mut buf).map_err(|e| format!("{}: {e}", p.path.display()))?;
            if k == 0 {
                break;
            }
            put(at, &buf[..k])?;
            at += k as u64;
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u16at(b: &[u8], at: usize) -> u16 {
        u16::from_le_bytes([b[at], b[at + 1]])
    }

    fn u32at(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    /// Reads the image back the way a FAT32 reader does: MBR, boot sector, root
    /// directory with long names, FAT chains. Returns (name, contents).
    fn read_back(img: &[u8]) -> Vec<(String, Vec<u8>)> {
        assert_eq!(&img[510..512], &[0x55, 0xAA]);
        assert_eq!(img[450], 0x0C);
        let part = u32at(img, 454) as usize * 512;
        let bs = &img[part..part + 512];
        assert_eq!(&bs[82..90], b"FAT32   ");
        let spc = bs[13] as usize;
        let reserved = u16at(bs, 14) as usize;
        let fat_sectors = u32at(bs, 36) as usize;
        let total = u32at(bs, 32) as usize;
        let clusters = (total - reserved - 2 * fat_sectors) / spc;
        assert!(clusters >= 65525, "FAT32 needs at least 65525 clusters");
        let fat = &img[part + reserved * 512..];
        let data = part + (reserved + 2 * fat_sectors) * 512;
        let cl = spc * 512;
        let root = u32at(bs, 44) as usize;
        let dir = &img[data + (root - 2) * cl..data + (root - 1) * cl];
        let mut out = vec![];
        let mut long: Vec<u16> = vec![];
        for e in dir.chunks(32) {
            if e[0] == 0 {
                break;
            }
            if e[11] == 0x0F {
                let offs = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
                let part: Vec<u16> = offs.iter().map(|&o| u16at(e, o)).take_while(|&u| u != 0 && u != 0xFFFF).collect();
                long.splice(0..0, part);
                continue;
            }
            if e[11] & 0x08 != 0 {
                continue;
            }
            let name = String::from_utf16(&long).unwrap();
            long.clear();
            let size = u32at(e, 28) as usize;
            let mut c = ((u16at(e, 20) as u32) << 16 | u16at(e, 26) as u32) as usize;
            let mut body = vec![];
            while body.len() < size {
                body.extend_from_slice(&img[data + (c - 2) * cl..data + (c - 1) * cl]);
                c = (u32at(fat, c * 4) & 0x0FFF_FFFF) as usize;
            }
            assert!(size == 0 || c >= 0x0FFF_FFF8, "chain ends with EOC");
            body.truncate(size);
            out.push((name, body));
        }
        out
    }

    #[test]
    fn files_and_long_names_read_back() {
        let dir = std::env::temp_dir().join(format!("ggufc-sdcard-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mk = |n: &str, len: usize| -> Entry {
            let p = dir.join(n);
            std::fs::write(&p, (0..len).map(|i| (i * 7 + n.len()) as u8).collect::<Vec<u8>>()).unwrap();
            Entry { name: n.into(), path: p }
        };
        let files = vec![mk("config.txt", 70), mk("bcm2711-rpi-4-b.dtb", 50_000), mk("model.img", 3 * 4096 + 1), mk("EMPTY", 0), mk("A Very Long Name With Spaces.bin", 4096)];
        let img_path = dir.join("card.img");
        let size = write(&img_path, &files, "ggufc").unwrap();
        let img = std::fs::read(&img_path).unwrap();
        assert_eq!(img.len() as u64, size);
        let back = read_back(&img);
        assert_eq!(back.len(), files.len());
        for (f, (name, body)) in files.iter().zip(&back) {
            assert_eq!(&f.name, name);
            assert_eq!(&std::fs::read(&f.path).unwrap(), body, "{name}");
        }
        // deterministic
        let again = dir.join("again.img");
        write(&again, &files, "ggufc").unwrap();
        assert!(std::fs::read(&again).unwrap() == img);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn short_names() {
        assert_eq!(&short_name("CONFIG.TXT", 0), b"CONFIG  TXT");
        assert_eq!(&short_name("config.txt", 0), b"CONFIG  TXT"); // lower case kept in the long name
        assert_eq!(&short_name("bcm2711-rpi-4-b.dtb", 2), b"BCM271~3DTB");
    }
}
