//! Deterministic math for constants folded at convert time.
//!
//! The host libm differs between systems in the last bit, which would make generated
//! tables depend on the machine that ran the converter (hard rule: byte identical
//! output). These functions use only IEEE f64 add, mul, div, which are exact and the
//! same everywhere, then round once to f32.

const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000); // high 32 bits of ln 2
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76); // ln 2 - LN2_HI

/// exp(x) for |x| < 700, about 1 ulp of f64.
pub fn exp64(x: f64) -> f64 {
    assert!(x.abs() < 700.0, "exp64 argument out of range: {x}");
    let k = (x / (LN2_HI + LN2_LO)).round();
    let r = (x - k * LN2_HI) - k * LN2_LO; // |r| <= ln2/2
    // Taylor series, 20 terms is far below f64 epsilon for |r| < 0.35
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..=20 {
        term = term * r / n as f64;
        sum += term;
    }
    sum * pow2(k as i32)
}

fn pow2(k: i32) -> f64 {
    assert!((-1022..=1023).contains(&k));
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// ln(x) for finite x > 0.
pub fn ln64(x: f64) -> f64 {
    assert!(x > 0.0 && x.is_finite(), "ln64 argument out of range: {x}");
    // x = m * 2^e with m in [sqrt(1/2), sqrt(2))
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    assert!(((bits >> 52) & 0x7ff) != 0, "subnormal input");
    if m > std::f64::consts::SQRT_2 {
        m /= 2.0;
        e += 1;
    }
    // ln m = 2 atanh(s), s = (m - 1) / (m + 1), |s| < 0.172
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut term = s;
    let mut sum = 0.0;
    for n in 0..30 {
        sum += term / (2 * n + 1) as f64;
        term *= s2;
    }
    2.0 * sum + e as f64 * LN2_HI + e as f64 * LN2_LO
}

/// powf(base, y) as f32, base > 0.
pub fn powf(base: f32, y: f32) -> f32 {
    exp64(y as f64 * ln64(base as f64)) as f32
}

// pi/2 split in three parts (fdlibm): the first two have 33 bits each, so k * part is
// exact for |k| < 2^20.
const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
const PIO2_2: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
const PIO2_3: f64 = f64::from_bits(0x3ba3_198a_2e00_0000);
const TWO_OVER_PI: f64 = f64::from_bits(0x3fe4_5f30_6dc9_c883);

/// (sin x, cos x) rounded to f32, for |x| < 2^19.
pub fn sin_cos_f32(x: f32) -> (f32, f32) {
    let (s, c) = sin_cos64(x as f64);
    (s as f32, c as f32)
}

/// (sin x, cos x) in f64 (a few ulp), for |x| < 2^19.
pub fn sin_cos64(x: f64) -> (f64, f64) {
    assert!(x.abs() < (1u64 << 19) as f64, "sin_cos argument out of range: {x}");
    let k = (x * TWO_OVER_PI).round();
    let r = ((x - k * PIO2_1) - k * PIO2_2) - k * PIO2_3; // |r| <= pi/4 + tiny
    let r2 = r * r;
    // sin r = r - r^3/3! + ..., cos r = 1 - r^2/2! + ...
    let (mut s, mut ts) = (r, r);
    let (mut c, mut tc) = (1.0, 1.0);
    for n in 1..=12 {
        ts = -ts * r2 / ((2 * n) * (2 * n + 1)) as f64;
        tc = -tc * r2 / ((2 * n - 1) * (2 * n)) as f64;
        s += ts;
        c += tc;
    }
    match (k as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(a: f32, b: f32) -> u32 {
        (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs() as u32
    }

    #[test]
    fn exp_ln_pow_match_host_libm() {
        for &x in &[-5.0, -1.0, -1e-9, 0.0, 0.5, 1.0, 3.3, 20.0] {
            let (a, b) = (exp64(x), x.exp());
            assert!(((a - b) / b).abs() < 4e-16, "exp({x}) {a} vs {b}");
        }
        for &x in &[1e-5, 0.3, 1.0, 2.0, 10.0, 1e5, 1e6, 123456.789] {
            let (a, b) = (ln64(x), x.ln());
            assert!((a - b).abs() <= 4e-16 * b.abs().max(1.0), "ln({x}) {a} vs {b}");
        }
        // the RoPE theta scale for a few common bases and head sizes
        for &base in &[10000.0f32, 100000.0, 500000.0, 1000000.0] {
            for &d in &[64.0f32, 128.0] {
                let y = -2.0f32 / d;
                assert!(ulps(powf(base, y), base.powf(y)) <= 1, "powf({base}, {y})");
            }
        }
    }

    #[test]
    fn sin_cos_are_correctly_rounded_on_rope_angles() {
        // every angle of a ctx 4096, head dim 64, base 1e5 rope table. Reference: the
        // host's f64 sin/cos rounded once to f32 (correct rounding except in rare
        // double rounding cases). The host's f32 sinf/cosf is only checked to 1 ulp:
        // libms differ there, which is why the tables are not taken from the host.
        let ts = powf(100000.0, -2.0 / 64.0);
        let (mut n, mut off_f64, mut off_f32) = (0u32, 0u32, 0u32);
        for p in 0..4096 {
            let mut theta = p as f32;
            for _ in 0..32 {
                let (s, c) = sin_cos_f32(theta);
                let t = theta as f64;
                let (rs, rc) = (t.sin() as f32, t.cos() as f32);
                assert!(ulps(s, theta.sin()) <= 1 && ulps(c, theta.cos()) <= 1, "theta {theta}");
                off_f64 += u32::from(s != rs) + u32::from(c != rc);
                off_f32 += u32::from(s != theta.sin()) + u32::from(c != theta.cos());
                n += 2;
                theta *= ts;
            }
        }
        eprintln!("{n} values: {off_f64} differ from host f64 rounded, {off_f32} from host f32 libm");
        assert!(off_f64 * 100_000 < n, "{off_f64} of {n} differ from the host f64 reference");
    }
}
