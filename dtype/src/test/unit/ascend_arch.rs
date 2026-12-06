use test_case::test_case;

use super::*;

#[test_case("910b")]
#[test_case("910B")]
#[test_case("Ascend910B")]
#[test_case("ASCEND910B")]
#[test_case("ascend910b1")]
#[test_case("ASCEND910B2")]
#[test_case("Ascend910B3")]
#[test_case("aScEnD910b4")]
fn parse_accepts_only_the_910b_soc(label: &str) {
    let arch = AscendArch::parse(label).expect("supported 910B label");
    assert_eq!(arch, AscendArch::Ascend910B);
    assert_eq!(arch.to_string(), "Ascend910B");
    assert_eq!(AscendArch::parse(&arch.to_string()), Some(arch));
}

#[test_case(""; "empty")]
#[test_case("Ascend910"; "different SoC")]
#[test_case("Ascend910C"; "newer SoC")]
#[test_case("Ascend910B5"; "unknown 910B product")]
#[test_case("910B1"; "product label requires the Ascend prefix")]
#[test_case("Ascend310B"; "different family")]
#[test_case("dav-2201"; "compiler arch is not a SoC label")]
#[test_case("NPU"; "generic alias")]
fn parse_rejects_unknown_socs_and_aliases(label: &str) {
    assert_eq!(AscendArch::parse(label), None);
}
