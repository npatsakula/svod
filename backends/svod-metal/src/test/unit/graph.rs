use svod_dtype::MetalFamily;
use test_case::test_case;

use crate::graph::needs_icb_fix;

#[test_case(MetalFamily::Apple(9), false; "m3 and later")]
#[test_case(MetalFamily::Apple(12), false; "future generation")]
#[test_case(MetalFamily::Apple(8), true; "m2")]
#[test_case(MetalFamily::Apple(7), true; "m1")]
#[test_case(MetalFamily::Mac2, true; "intel or amd")]
#[test_case(MetalFamily::Unknown, true; "unknown family")]
fn icb_fix_is_applied_before_apple9(family: MetalFamily, expected: bool) {
    assert_eq!(needs_icb_fix(family), expected);
}
