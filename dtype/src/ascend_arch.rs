//! Ascend NPU architecture targets.
//!
//! Only the Ascend 910B is supported initially. The SoC is a property of an
//! opened device and is deliberately absent from [`super::DeviceSpec`].

use core::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AscendArch {
    Ascend910B,
}

impl AscendArch {
    /// Parse a CANN SoC label (case-insensitive).
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "910b" | "ascend910b" | "ascend910b1" | "ascend910b2" | "ascend910b3" | "ascend910b4" => {
                Some(Self::Ascend910B)
            }
            _ => None,
        }
    }
}

impl fmt::Display for AscendArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ascend910B => f.write_str("Ascend910B"),
        }
    }
}

#[cfg(test)]
#[path = "test/unit/ascend_arch.rs"]
mod tests;
