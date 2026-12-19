//! CTC heads for GigaAM.
//!
//! Submodules:
//! - [`head`] — `CTCHead` (a pointwise projection + log-softmax).
//! - [`jit`] — `GigaAmCtcJit` (the encoder and both heads fused into one plan;
//!   the RNN-T path instead runs the encoder alone, `GigaAmEncoderJit`, and its
//!   heads' projections and decodes in their own plans).
//!
//! The model wrapper itself lives in [`crate::gigaam::model`].

mod head;
mod jit;

pub use head::*;
pub use jit::*;
