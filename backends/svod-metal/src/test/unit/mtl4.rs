use test_case::test_case;

use crate::mtl4::ticks_to_ns;

#[test_case(24, 24_000_000, 1_000; "24 MHz timebase, one microsecond")]
#[test_case(0, 24_000_000, 0; "zero")]
#[test_case(123_456_789, 1_000_000_000, 123_456_789; "nanosecond timebase is identity")]
#[test_case(1 << 40, 24_000_000, 45_812_984_490_666; "large tick counts do not overflow the intermediate")]
fn ticks_convert_exactly(ticks: u64, frequency: u64, expected: u64) {
    assert_eq!(ticks_to_ns(ticks, frequency), expected);
}
