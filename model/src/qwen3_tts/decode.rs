//! Decoding frames through one prepared chunk graph.
//!
//! [`Qwen3Tts::decode`] runs the decoder eagerly, which compiles kernels for
//! every chunk length it meets; a caller decoding more than once keeps a
//! [`Decoder`], whose single graph serves every chunk of every utterance.

use snafu::ensure;
use svod_tensor::jit::InputSpec;

use super::decoder::{SpeechDecoder, chunks};
use super::error::{DecodeSnafu, Result};
use super::jit::{DECODER_CHUNK, DecoderChunkJit};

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

/// The speech decoder behind one prepared [`DecoderChunkJit`]: the reference's
/// chunking, every chunk through the same graph.
pub struct Decoder {
    jit: DecoderChunkJit,
    upsample: usize,
    codebook_size: usize,
}

impl Decoder {
    /// Prepares the chunk graph of `decoder`. The first decode compiles its
    /// kernels; the tuner keeps their configurations across runs.
    pub fn new(decoder: &SpeechDecoder) -> Result<Self> {
        ensure!(
            decoder.config.num_quantizers == 16,
            DecodeSnafu {
                message: format!("a decoder of {} codebooks; frames carry 16", decoder.config.num_quantizers)
            }
        );
        Ok(Self {
            jit: DecoderChunkJit::prepare(
                decoder.clone(),
                InputSpec::i64(&[1, decoder.config.num_quantizers, DECODER_CHUNK]),
            )?,
            upsample: decoder.config.total_upsample(),
            codebook_size: decoder.config.codebook_size,
        })
    }

    /// The waveform of `frames`, each its 16 codes: samples in
    /// `[-1, 1]`, decoded as the reference's `decode` does — `CHUNK_SIZE`
    /// frames per chunk with `LEFT_CONTEXT` before them.
    pub fn decode(&mut self, frames: &[[i64; 16]]) -> Result<Vec<f32>> {
        validate_frames(frames, self.codebook_size)?;
        let upsample = self.upsample;
        let mut wav = Vec::with_capacity(frames.len() * upsample);
        for chunk in chunks(frames.len()) {
            // The chunk's codes, codebook-major over the chunk shape; a chunk
            // shorter than the shape leaves zeros after it, which the valid
            // samples never read.
            let n = chunk.end - chunk.start + chunk.context;
            let source = &frames[chunk.start - chunk.context..chunk.end];
            let mut codes = self.jit.codes_host_write::<i64>()?;
            codes.fill(0);
            let (rows, _) = codes.as_mut_slice().as_chunks_mut::<DECODER_CHUNK>();
            for (k, row) in rows.iter_mut().enumerate() {
                for (slot, frame) in row.iter_mut().zip(source) {
                    *slot = frame[k];
                }
            }
            drop(codes);
            self.jit.execute()?;
            let samples = self.jit.wav_to_vec::<f32>()?;
            wav.extend_from_slice(&samples[chunk.context * upsample..n * upsample]);
        }
        Ok(wav)
    }
}
