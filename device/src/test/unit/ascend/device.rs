use std::cell::Cell;

use test_case::test_case;

use crate::ascend::device::{AscendDevice, STAGING_BYTES};
use crate::{Error, Result};

#[test_case(0, &[]; "empty")]
#[test_case(1, &[(0, 1)]; "one byte")]
#[test_case(STAGING_BYTES, &[(0, STAGING_BYTES)]; "exact staging buffer")]
#[test_case(STAGING_BYTES + 1, &[(0, STAGING_BYTES), (STAGING_BYTES, 1)]; "one byte over")]
#[test_case(2 * STAGING_BYTES + 17, &[(0, STAGING_BYTES), (STAGING_BYTES, STAGING_BYTES), (2 * STAGING_BYTES, 17)]; "multiple chunks")]
fn staging_chunks_cover_the_buffer_without_reuse_within_a_chunk(len: usize, expected: &[(usize, usize)]) {
    let mut actual = Vec::new();
    AscendDevice::for_each_chunk(len, |done, chunk| {
        actual.push((done, chunk));
        Ok(())
    })
    .unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn staging_chunk_failure_stops_before_the_next_reuse() {
    let mut calls = 0;
    let error = AscendDevice::for_each_chunk(2 * STAGING_BYTES, |_, _| {
        calls += 1;
        Err(Error::AscendRuntime { call: "aclrtSynchronizeStream", code: 7 })
    })
    .expect_err("first synchronization fails");
    assert_eq!(calls, 1);
    assert!(matches!(error, Error::AscendRuntime { code: 7, .. }));
}

fn reclaim_after(sync: Result<()>, released: &Cell<bool>) -> Result<()> {
    AscendDevice::reclaim(sync, || {
        released.set(true);
        Ok(())
    })
}

#[test]
fn successful_synchronization_reclaims_exactly_once() {
    let released = Cell::new(false);
    reclaim_after(Ok(()), &released).unwrap();
    assert!(released.get());
}

#[test]
fn failed_synchronization_never_reclaims() {
    let released = Cell::new(false);
    let error = reclaim_after(Err(Error::AscendRuntime { call: "aclrtSynchronizeStream", code: 9 }), &released)
        .expect_err("failed wait");
    assert!(matches!(error, Error::AscendRuntime { code: 9, .. }));
    assert!(!released.get(), "the allocation must be quarantined");
}
