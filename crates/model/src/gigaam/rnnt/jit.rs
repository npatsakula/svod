//! `jit_wrapper!`-generated K-step block JIT for RN-T device-resident decode
//! (`super::block::forward_block`): all loop state device-local; the host
//! reads three tapes + one flag per block. One plan per head.

use svod_macros::jit_wrapper;

use super::block::RnntBlock;
use super::head::RnntHead;

jit_wrapper! {
    RnntBlockJit<const W: usize>(RnntBlock) {
        inputs { enc: Tensor, valid: Tensor }
        // The five carried states recycle in the JIT's own input buffers:
        // `execute()` stores each block's final value where the next block's
        // step 0 reads it, so no host copy and no device->device recycle.
        state { time: Tensor, prev: Tensor, symbols: Tensor, h: Tensor, c: Tensor }
        outputs { tape, emit, frame, active_any }

        build(enc, valid, time, prev, symbols, h, c) {
            // WIND decode window. Byte-identical output for any W>=1 (a pure
            // perf knob, optimum is GPU-dependent); `DECODE_WINDOW` is the
            // validated default this backend instantiates in production.
            let out: crate::gigaam::Result<_> =
                crate::gigaam::rnnt::block::forward_block::<W>(model, enc, time, prev, symbols, valid, h, c);
            out
        }
    }
}

jit_wrapper! {
    RnntEncProjJit(RnntHead) {
        batch_var b: (1, 1),
        vars {
            t: (1, 1),
        }
        enc: Tensor,

        build(enc, t) {
            // [B, T, E] -> [B, T, J] joint encoder projection, once per batch.
            let out: crate::gigaam::Result<_> = (|| {
                let enc = enc.narrow(1, 0usize, t.as_sint())?;
                model.joint.project_encoder(&enc)
            })();
            out
        }
    }
}
