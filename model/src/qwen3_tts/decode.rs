//! Decoding frames through reusable, fixed-capacity chunk graphs.
//!
//! [`super::Qwen3Tts::decode`] runs the decoder eagerly, compiling kernels for
//! every chunk length it meets; a caller decoding more than once keeps a
//! [`Decoder`], which prepares at most one graph per bucket.

use snafu::ensure;
use svod_tensor::jit::InputSpec;

use super::decoder::{SpeechDecoder, chunks};
use super::error::{DecodeSnafu, Result};
use super::jit::{DECODER_CHUNK, DecoderChunkJit, prepare_once};

/// Increasing capacities in frames, including a chunk's left context.
const BUCKETS: [usize; 4] = [32, 64, 96, DECODER_CHUNK];

pub(super) fn validate_frames(frames: &[[i64; 16]], codebook_size: usize) -> Result<()> {
    ensure!(!frames.is_empty(), DecodeSnafu { message: "no frames to decode".to_string() });
    validate_ids(frames.as_flattened(), codebook_size)
}

pub(super) fn validate_ids(ids: &[i64], codebook_size: usize) -> Result<()> {
    if let Some(id) = ids.iter().find(|&&id| id < 0 || id as u64 >= codebook_size as u64) {
        return DecodeSnafu { message: format!("codec id {id} outside 0..{codebook_size}") }.fail();
    }
    Ok(())
}

/// The reference's chunking, with each chunk run through the smallest
/// prepared graph that can hold it and its left context.
pub struct Decoder {
    decoder: SpeechDecoder,
    graphs: [Option<DecoderChunkJit>; BUCKETS.len()],
}

impl Decoder {
    /// Each graph (32, 64, 96 or [`DECODER_CHUNK`] frames) is prepared on
    /// first use; the tuner keeps its kernel configurations across runs.
    pub fn new(decoder: &SpeechDecoder) -> Result<Self> {
        ensure!(
            decoder.config.num_quantizers == 16,
            DecodeSnafu {
                message: format!("a decoder of {} codebooks; frames carry 16", decoder.config.num_quantizers)
            }
        );
        Ok(Self { decoder: decoder.clone(), graphs: [const { None }; BUCKETS.len()] })
    }

    #[cfg(test)]
    pub(crate) fn prepared_capacities(&self) -> Vec<usize> {
        BUCKETS.into_iter().zip(&self.graphs).filter_map(|(n, jit)| jit.as_ref().map(|_| n)).collect()
    }

    /// The waveform of `frames`, each its 16 codes: samples in
    /// `[-1, 1]`, decoded as the reference's `decode` does — `CHUNK_SIZE`
    /// frames per chunk with `LEFT_CONTEXT` before them.
    pub fn decode(&mut self, frames: &[[i64; 16]]) -> Result<Vec<f32>> {
        let config = &self.decoder.config;
        validate_frames(frames, config.codebook_size)?;
        let upsample = config.total_upsample();
        let mut wav = Vec::with_capacity(frames.len() * upsample);
        for chunk in chunks(frames.len()) {
            let source = &frames[chunk.start - chunk.context..chunk.end];
            let (capacity, slot) = BUCKETS
                .into_iter()
                .zip(&mut self.graphs)
                .find(|&(cap, _)| source.len() <= cap)
                .expect("DECODER_CHUNK holds a full chunk and its context");
            let jit = prepare_once(slot, || {
                DecoderChunkJit::prepare(self.decoder.clone(), InputSpec::i64(&[1, config.num_quantizers, capacity]))
            })?;

            // Codebook-major, right-padded to the bucket's stride.
            let mut codes = jit.codes_host_write::<i64>()?;
            codes.fill(0);
            for (k, row) in codes.as_mut_slice().chunks_exact_mut(capacity).enumerate() {
                for (slot, frame) in row.iter_mut().zip(source) {
                    *slot = frame[k];
                }
            }
            drop(codes);
            jit.execute()?;
            let samples = jit.wav_to_vec::<f32>()?;
            wav.extend_from_slice(&samples[chunk.context * upsample..source.len() * upsample]);
        }
        Ok(wav)
    }
}
