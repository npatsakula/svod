use snafu::Snafu;

#[derive(Debug, Snafu)]
#[snafu(visibility(pub))]
pub enum Error {
    #[snafu(display("{source}"), context(false))]
    Tensor {
        #[snafu(source(from(svod_tensor::error::Error, Box::new)))]
        source: Box<svod_tensor::error::Error>,
    },
    #[snafu(display("{source}"), context(false))]
    State {
        #[snafu(source(from(crate::state::Error, Box::new)))]
        source: Box<crate::state::Error>,
    },
    #[snafu(display("{source}"), context(false))]
    Qwen3 { source: crate::qwen3::Error },
    #[snafu(display("{source}"), context(false))]
    Ops { source: svod_tk::ops::Error },
    #[snafu(display("{source}"), context(false))]
    Device { source: svod_device::Error },
    #[snafu(display("{source}"), context(false))]
    Jit {
        #[snafu(source(from(crate::jit::JitError, Box::new)))]
        source: Box<crate::jit::JitError>,
    },
    #[snafu(display("hub error for {context}: {source}"))]
    Hub { source: hf_hub::HFError, context: String },
    #[snafu(display("invalid Qwen3-TTS config: {message}"))]
    Config { message: String },
    #[snafu(display("unknown speaker `{speaker}`; the model offers {known}"))]
    Speaker { speaker: String, known: String },
    #[snafu(display("unknown language `{language}`; the model offers {known}"))]
    Language { language: String, known: String },
    #[snafu(display("tokenizer error: {msg}"))]
    Tokenizer { msg: String },
    #[snafu(display("{message}"))]
    Decode { message: String },
}

pub type Result<T> = std::result::Result<T, Error>;
