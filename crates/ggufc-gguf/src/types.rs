//! ggml tensor types with their block geometry.
//!
//! Only types whose block layout is certain are listed; any other id is an error at
//! parse time. `supported()` is the subset the converter can lower to kernels.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    I8,
    I16,
    I32,
    I64,
    F64,
    BF16,
}

impl GgmlType {
    /// (id, type, elements per block, bytes per block), from ggml's type traits.
    const TABLE: [(u32, GgmlType, u64, u64); 20] = [
        (0, GgmlType::F32, 1, 4),
        (1, GgmlType::F16, 1, 2),
        (2, GgmlType::Q4_0, 32, 18),
        (3, GgmlType::Q4_1, 32, 20),
        (6, GgmlType::Q5_0, 32, 22),
        (7, GgmlType::Q5_1, 32, 24),
        (8, GgmlType::Q8_0, 32, 34),
        (9, GgmlType::Q8_1, 32, 36),
        (10, GgmlType::Q2K, 256, 84),
        (11, GgmlType::Q3K, 256, 110),
        (12, GgmlType::Q4K, 256, 144),
        (13, GgmlType::Q5K, 256, 176),
        (14, GgmlType::Q6K, 256, 210),
        (15, GgmlType::Q8K, 256, 292),
        (24, GgmlType::I8, 1, 1),
        (25, GgmlType::I16, 1, 2),
        (26, GgmlType::I32, 1, 4),
        (27, GgmlType::I64, 1, 8),
        (28, GgmlType::F64, 1, 8),
        (30, GgmlType::BF16, 1, 2),
    ];

    pub fn from_id(id: u32) -> Option<GgmlType> {
        Self::TABLE.iter().find(|e| e.0 == id).map(|e| e.1)
    }

    fn entry(self) -> &'static (u32, GgmlType, u64, u64) {
        Self::TABLE.iter().find(|e| e.1 == self).expect("every variant is in TABLE")
    }

    pub fn id(self) -> u32 {
        self.entry().0
    }

    pub fn block_elems(self) -> u64 {
        self.entry().2
    }

    pub fn block_bytes(self) -> u64 {
        self.entry().3
    }

    /// Types the converter lowers (ARCHITECTURE 4.1). Others are a hard error at convert time.
    pub fn supported(self) -> bool {
        matches!(self, GgmlType::F32 | GgmlType::F16 | GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
    }

    pub fn name(self) -> &'static str {
        match self {
            GgmlType::F32 => "F32",
            GgmlType::F16 => "F16",
            GgmlType::Q4_0 => "Q4_0",
            GgmlType::Q4_1 => "Q4_1",
            GgmlType::Q5_0 => "Q5_0",
            GgmlType::Q5_1 => "Q5_1",
            GgmlType::Q8_0 => "Q8_0",
            GgmlType::Q8_1 => "Q8_1",
            GgmlType::Q2K => "Q2_K",
            GgmlType::Q3K => "Q3_K",
            GgmlType::Q4K => "Q4_K",
            GgmlType::Q5K => "Q5_K",
            GgmlType::Q6K => "Q6_K",
            GgmlType::Q8K => "Q8_K",
            GgmlType::I8 => "I8",
            GgmlType::I16 => "I16",
            GgmlType::I32 => "I32",
            GgmlType::I64 => "I64",
            GgmlType::F64 => "F64",
            GgmlType::BF16 => "BF16",
        }
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip_and_are_unique() {
        for (id, ty, _, _) in GgmlType::TABLE {
            assert_eq!(GgmlType::from_id(id), Some(ty));
            assert_eq!(ty.id(), id);
        }
        assert_eq!(GgmlType::from_id(4), None); // removed Q4_2
        assert_eq!(GgmlType::from_id(999), None);
    }

    #[test]
    fn k_quant_block_sizes_match_their_layout() {
        // Q4_K: d, dmin (2 x f16) + 12 scale bytes + 128 nibble bytes.
        assert_eq!(GgmlType::Q4K.block_bytes(), 4 + 12 + 128);
        // Q6_K: 128 low nibbles + 64 high bits + 16 scales + d.
        assert_eq!(GgmlType::Q6K.block_bytes(), 128 + 64 + 16 + 2);
        // Q8_0: f16 scale + 32 int8.
        assert_eq!(GgmlType::Q8_0.block_bytes(), 2 + 32);
    }
}
