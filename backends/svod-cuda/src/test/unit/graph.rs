use test_case::test_case;

use crate::graph::alias_signature;

#[test_case(&[], &[]; "empty")]
#[test_case(&[1, 2, 3], &[0, 1, 2]; "distinct")]
#[test_case(&[1, 1, 2, 1], &[0, 0, 2, 0]; "aliases point at the first")]
#[test_case(&[5, 6, 5, 6], &[0, 1, 0, 1]; "interleaved")]
fn alias_signature_names_the_first_equal_slot(buffers: &[u64], expected: &[usize]) {
    assert_eq!(alias_signature(buffers), expected);
}

/// Distinct-but-renumbered bindings share a signature; a re-aliased one does not.
#[test]
fn alias_signature_ignores_addresses_but_not_aliasing() {
    assert_eq!(alias_signature(&[10, 20, 10]), alias_signature(&[7, 9, 7]));
    assert_ne!(alias_signature(&[10, 20, 10]), alias_signature(&[7, 7, 9]));
}
