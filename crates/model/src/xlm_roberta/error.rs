use snafu::Snafu;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Snafu)]
#[snafu(visibility(pub(crate)))]
pub enum Error {
    #[snafu(display("{source}"), context(false))]
    Tensor {
        #[snafu(source(from(svod_tensor::error::Error, Box::new)))]
        source: Box<svod_tensor::error::Error>,
    },
    #[snafu(display("{source}"), context(false))]
    Ops {
        #[snafu(source(from(svod_tk::ops::Error, Box::new)))]
        source: Box<svod_tk::ops::Error>,
    },
    #[snafu(display("{source}"), context(false))]
    Jit {
        #[snafu(source(from(svod_tensor::jit::JitError, Box::new)))]
        source: Box<svod_tensor::jit::JitError>,
    },
    #[snafu(display("state-dict op failed"), context(false))]
    State {
        #[snafu(source(from(crate::state::Error, Box::new)))]
        source: Box<crate::state::Error>,
    },
    #[snafu(display("pickle load failed"))]
    Pickle {
        #[snafu(source(from(crate::wespeaker::pickle::Error, Box::new)))]
        source: Box<crate::wespeaker::pickle::Error>,
    },
    #[snafu(display("HF Hub op failed"), context(false))]
    Hub { source: hf_hub::HFError },
    #[snafu(display("reading config.json failed: {message}"))]
    Config { message: String },
    #[snafu(display("model has no {head} head"))]
    MissingHead { head: &'static str },
    #[snafu(display("loading tokenizer failed: {source}"))]
    Tokenizer { source: svod_arch::pipelines::text::HfTokenizerError },
    #[snafu(display("building encoder head failed: {source}"))]
    Head { source: crate::encoder_head::HeadError },
    #[snafu(display("reading the embedding pooling failed: {source}"), context(false))]
    Pooling { source: crate::encoder_head::PoolingError },
    #[snafu(display("sequence length {seq_len} is shorter than minimum {min}"))]
    SequenceTooShort { seq_len: usize, min: usize },
}
