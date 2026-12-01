//! RNN-T (transducer) heads for GigaAM: one per head name (`e2e`, `raw`),
//! each a multi-layer LSTM predictor + two-Linear-sum + ReLU + Linear +
//! log-softmax joint. LSTM gate order is PyTorch's `[i, f, g, o]`, so
//! checkpoints load without remapping.

pub(crate) mod block;
pub(crate) mod block_backend;
pub(crate) mod head;
pub(crate) mod jit;
pub(crate) mod joint;
pub(crate) mod predictor;

pub(crate) use block_backend::RnntBlockBackend;
pub(crate) use head::RnntHead;
