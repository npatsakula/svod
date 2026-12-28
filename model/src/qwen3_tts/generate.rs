//! Generation: the prompts through the prefill graphs, then frames — the
//! code predictor's 15 steps over every row, the talker's step over every row
//! — until codebook 0 ends a row with EOS or the frame budget runs out. The
//! reference's logits processors and its sampling run on the host, over the
//! logits each forward reads back.
//!
//! A row's frame is its step's input: codebook 0 is what the previous talker
//! forward sampled, the other 15 what the code predictor sampled after it. A
//! sampled EOS is never a frame — the forward that scored it is the row's
//! last; the rows that ended keep stepping on their last frame, out of the
//! results, as the reference's do on pad.

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use snafu::{OptionExt, ensure};
use svod_dtype::DType;
use svod_tensor::jit::InputSpec;

use super::config::GenerationConfig;
use super::error::{ConfigSnafu, DecodeSnafu, Result};
use super::jit::{
    BODY_CAP, CODE_PREDICTOR_CAPACITY, CodePredictorPrefillJit, CodePredictorStepJit, LEAD_CAP, TalkerPrefillJit,
    TalkerPrefillLangJit, TalkerStepJit,
};
use super::talker::Talker;

/// An utterance's prompt, tokenized: the lead — the instruct prompt's ids
/// over the assistant prompt's first three tokens —, the text, and the codec
/// ids of the speaker and, for a language other than `Auto`, of the language.
pub struct Utterance {
    pub lead: Vec<i32>,
    pub body: Vec<i32>,
    pub speaker: i32,
    pub language: Option<i32>,
}

impl Utterance {
    /// A named language adds a fourth codec token to the prefill.
    pub fn prompt_len(&self) -> usize {
        self.lead.len() + self.body.len() + 7 + usize::from(self.language.is_some())
    }
}

impl GenerationConfig {
    /// Minimum cache positions per row. The prefill samples the first code;
    /// only the remaining `max_new_tokens - 1` forwards append to the cache.
    pub fn required_capacity(&self, utterances: &[Utterance]) -> Result<usize> {
        self.validate()?;
        ensure!(!utterances.is_empty(), DecodeSnafu { message: "a generator needs at least one row".to_string() });
        let mut longest = 0;
        for u in utterances {
            ensure!(
                (3..=LEAD_CAP).contains(&u.lead.len()) && (1..=BODY_CAP).contains(&u.body.len()),
                DecodeSnafu {
                    message: format!(
                        "prompt of lead {} and text {} tokens outside 3..={LEAD_CAP} and 1..={BODY_CAP}",
                        u.lead.len(),
                        u.body.len()
                    )
                }
            );
            longest = longest.max(u.prompt_len());
        }
        longest
            .checked_add(self.max_new_tokens - 1)
            .context(DecodeSnafu { message: "prompt and generation budget overflow the cache size".to_string() })
    }

    fn sampling(&self, sub: bool) -> (bool, f32, usize, f32) {
        if sub {
            (self.subtalker_dosample, self.subtalker_temperature, self.subtalker_top_k, self.subtalker_top_p)
        } else {
            (self.do_sample, self.temperature, self.top_k, self.top_p)
        }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.max_new_tokens >= 2 && self.min_new_tokens <= self.max_new_tokens,
            ConfigSnafu { message: "max_new_tokens must be at least 2 and at least min_new_tokens".to_string() }
        );
        ensure!(
            self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0,
            ConfigSnafu { message: "repetition_penalty must be finite and positive".to_string() }
        );
        for (sub, prefix) in [(false, ""), (true, "subtalker_")] {
            let (sample, temperature, _, top_p) = self.sampling(sub);
            if sample {
                ensure!(
                    temperature.is_finite() && temperature > 0.0,
                    ConfigSnafu { message: format!("{prefix}temperature must be finite and positive") }
                );
                ensure!(
                    (0.0..=1.0).contains(&top_p),
                    ConfigSnafu { message: format!("{prefix}top_p must be in [0, 1]") }
                );
            }
        }
        Ok(())
    }
}

/// What a generation produced: `frames[r]` is utterance `r`'s, each frame
/// its 16 codebooks with codebook 0 first, cut before the EOS that ended it.
pub struct Generated {
    pub frames: Vec<Vec<[i64; 16]>>,
    pub ended_by_eos: Vec<bool>,
    /// The talker steps run, over every row alike.
    pub steps: usize,
}

/// One row while it generates.
#[derive(Default)]
struct Row {
    /// Codebook 0 sampled so far, in order: the repetition penalty's view.
    history: Vec<u32>,
    /// The logits codebook 0 was last drawn from, before the processors, for
    /// a test to judge a divergence by their margins.
    #[cfg(test)]
    logits: Vec<f32>,
    frames: Vec<[i64; 16]>,
    done: bool,
}

impl Row {
    fn accept(&mut self, code: u32, eos: u32) {
        self.done = code == eos;
        if !self.done {
            self.history.push(code);
        }
    }

    fn code0(&self) -> u32 {
        // A row that ended at prefill still steps alongside the live rows.
        self.history.last().copied().unwrap_or(0)
    }
}

/// Generates frames for a fixed batch of utterances through prepared graphs.
pub struct Generator {
    talker: Talker,
    generation: GenerationConfig,
    batch: usize,
    /// Positions each row's talker cache holds: the prompt and the frame
    /// budget, rounded up to [`CACHE_TILE`]. The step reads a row's cache over
    /// its live keys alone, so the capacity costs nothing per frame.
    cache_capacity: usize,
    /// Cache elements per position: the talker stack's and the code
    /// predictor's `layers·Hkv·Dh`.
    per_position: usize,
    code_per_position: usize,
    bytes: usize,
    eos: u32,
    vocab: usize,
    code_vocab: usize,
    /// Scratch of the penalty: which codes a step already penalized.
    seen: Vec<bool>,
    /// Every step's logits per row, before the processors, for a test to
    /// judge a divergence by its margins.
    #[cfg(test)]
    trace: Vec<Vec<Vec<f32>>>,
    /// The time [`Self::generate`] spent in each phase of its frames, for a
    /// test's profile: the code predictor, the talker step's inputs and
    /// execution, its cache appends, its logits read, the frame's codebook 0
    /// and cache lengths written into the graphs.
    #[cfg(test)]
    timing: [std::time::Duration; 5],
    /// Prepared on first use of their variant.
    prefill: Option<TalkerPrefillJit>,
    prefill_lang: Option<TalkerPrefillLangJit>,
    step: TalkerStepJit,
    code_prefill: CodePredictorPrefillJit,
    code_step: CodePredictorStepJit,
}

/// The prompt capacity a cache is sized for: the lead and body caps and the
/// prompt's fixed tokens. A cache holds it and the frame budget.
pub const PROMPT_CAP: usize = LEAD_CAP + BODY_CAP + 8;

/// The cache capacity is rounded up to a multiple of this many positions, so
/// that runs with different prompts and budgets share the step graph's shapes
/// and its kernels' tunings.
const CACHE_TILE: usize = 1024;

/// `body`, its time added to the generator's phase `i` under test — a test
/// profiles the frame's phases through [`Generator::timing`] — and `body`
/// alone otherwise.
macro_rules! phase {
    ($self:ident, $i:literal, $body:expr) => {{
        #[cfg(test)]
        let clock = std::time::Instant::now();
        let out = $body;
        #[cfg(test)]
        ($self.timing[$i] += clock.elapsed());
        out
    }};
}

impl Generator {
    /// Prepares the step graphs for `batch` rows over a talker cache of
    /// `cache_capacity` positions each (see [`GenerationConfig::required_capacity`]),
    /// rounded up within the talker's context to a multiple of
    /// [`CACHE_TILE`] so that runs with different prompts share the attention
    /// kernels' shapes and their tunings. The prefill graphs compile on first
    /// use of their variant.
    pub fn new(talker: &Talker, generation: GenerationConfig, batch: usize, cache_capacity: usize) -> Result<Self> {
        generation.validate()?;
        let c = &talker.config;
        let cp = &c.code_predictor_config;
        ensure!(
            c.num_code_groups == 16
                && cp.num_code_groups == 16
                && c.vocab_size > 1024
                && c.codec_eos_token_id < c.vocab_size,
            ConfigSnafu {
                message: "generation requires 16 codebooks and a valid talker vocabulary and EOS".to_string()
            }
        );
        ensure!(batch >= 1, DecodeSnafu { message: "a generator needs at least one row".to_string() });
        let limit = c.max_position_embeddings.min(PROMPT_CAP.saturating_add(generation.max_new_tokens));
        ensure!(
            (1..=limit).contains(&cache_capacity),
            DecodeSnafu { message: format!("cache capacity {cache_capacity} outside 1..={limit}") }
        );
        let cache_capacity = cache_capacity
            .checked_next_multiple_of(CACHE_TILE)
            .unwrap_or(c.max_position_embeddings)
            .min(c.max_position_embeddings);
        let dtype = talker.dtype();
        let cache = |cap: usize, per: usize, head_dim: usize| {
            InputSpec::new(&[batch, cap, per, head_dim], dtype.clone()).device_local()
        };
        let (per_position, code_per_position) =
            (c.num_hidden_layers * c.num_key_value_heads, cp.num_hidden_layers * cp.num_key_value_heads);
        let step =
            Self::prepare_step(talker, batch, cache_capacity, per_position * c.head_dim, c.head_dim, dtype.clone())?;
        let code_prefill = CodePredictorPrefillJit::prepare(
            talker.clone(),
            InputSpec::new(&[batch, 1, c.hidden_size], dtype.clone()).device_local(),
            InputSpec::i32(&[batch, 1]),
        )?;
        let code_step = CodePredictorStepJit::prepare(
            talker.clone(),
            InputSpec::i32(&[batch, 1]),
            InputSpec::i32(&[batch]),
            cache(CODE_PREDICTOR_CAPACITY, code_per_position, cp.head_dim),
            cache(CODE_PREDICTOR_CAPACITY, code_per_position, cp.head_dim),
        )?;
        Ok(Self {
            talker: talker.clone(),
            generation,
            batch,
            cache_capacity,
            per_position: per_position * c.head_dim,
            code_per_position: code_per_position * cp.head_dim,
            bytes: dtype.bytes(),
            eos: c.codec_eos_token_id as u32,
            vocab: c.vocab_size,
            seen: vec![false; c.vocab_size],
            #[cfg(test)]
            trace: Vec::new(),
            #[cfg(test)]
            timing: [std::time::Duration::ZERO; 5],
            code_vocab: cp.vocab_size,
            prefill: None,
            prefill_lang: None,
            step,
            code_prefill,
            code_step,
        })
    }

    /// Row 0's prompt through its prefill graph alone — the last token's
    /// logits —, for a test against the eager prefill.
    #[cfg(test)]
    pub(crate) fn debug_prefill(&mut self, utterance: &Utterance) -> Result<Vec<f32>> {
        self.prefill(0, utterance)
    }

    /// Prepares the step graph over caches of `capacity` positions instead,
    /// for a profile of the step at that capacity.
    #[cfg(test)]
    pub(crate) fn start_capacity(&mut self, capacity: usize) -> Result<()> {
        let c = &self.talker.config;
        self.step =
            Self::prepare_step(&self.talker, self.batch, capacity, self.per_position, c.head_dim, self.talker.dtype())?;
        self.cache_capacity = capacity;
        Ok(())
    }

    /// The logits every step drew codebook 0 from, per row, before the
    /// processors: the prefill's, then each talker step's.
    #[cfg(test)]
    pub(crate) fn trace(&self) -> &[Vec<Vec<f32>>] {
        &self.trace
    }

    /// The phases' times of the frames generated so far: the code predictor,
    /// the talker step's inputs and execution, its cache appends, its logits
    /// read, its codebook 0 and cache lengths written.
    #[cfg(test)]
    pub(crate) fn timing(&self) -> [std::time::Duration; 5] {
        self.timing
    }

    /// Every utterance's frames: `utterances[r]` is row `r`'s prompt, and
    /// `seed` seeds row 0's sampler, deriving the other rows'.
    pub fn generate(&mut self, utterances: &[Utterance], seed: u64) -> Result<Generated> {
        ensure!(
            utterances.len() == self.batch,
            DecodeSnafu { message: format!("{} utterances for a generator of {} rows", utterances.len(), self.batch) }
        );
        // Even finished rows append until the whole batch stops. A write past
        // one row's end would land in the next row of the same allocation.
        let required = self.generation.required_capacity(utterances)?;
        ensure!(
            required <= self.cache_capacity,
            DecodeSnafu {
                message: format!(
                    "prompt and generation require {required} positions per row, cache holds {}",
                    self.cache_capacity
                )
            }
        );
        let mut rows: Vec<Row> = utterances.iter().map(|_| Row::default()).collect();
        let mut samplers: Vec<Sampler> =
            (0..self.batch).map(|r| Sampler::new(crate::whisper::decode::derived_sampling_seed(seed, r))).collect();
        let mut lens: Vec<i32> = Vec::with_capacity(self.batch);

        // The prompt of each row, prefilled alone into its cache row.
        for (r, u) in utterances.iter().enumerate() {
            let mut logits = self.prefill(r, u)?;
            lens.push(u.prompt_len() as i32);
            #[cfg(test)]
            {
                rows[r].logits = logits.clone();
            }
            process(&mut logits, &[], &self.generation, self.vocab, self.eos, &mut self.seen);
            rows[r].accept(self.draw(&mut samplers[r], &logits, false)?, self.eos);
        }
        let mut steps = 0;
        #[cfg(test)]
        {
            self.trace.clear();
            self.trace.push(rows.iter().map(|row| row.logits.clone()).collect());
        }
        // The first frame of every row: its codebook 0 and hidden state.
        phase!(self, 4, self.write_code0(&rows)?);
        phase!(self, 4, Self::set_key_lens(&mut self.step.key_lens_host_write::<i32>()?, &lens)?);
        while rows.iter().any(|row| !row.done) && steps + 1 < self.generation.max_new_tokens {
            let frames = phase!(self, 0, self.code_predictor(&rows, &mut samplers)?);
            for (row, frame) in rows.iter_mut().zip(&frames) {
                if !row.done {
                    row.frames.push(*frame);
                }
            }
            phase!(self, 1, self.write_codes(&frames)?);
            phase!(self, 1, self.step.execute()?);
            phase!(self, 2, self.append_cache(&lens)?);
            let mut logits = phase!(self, 3, self.step.logits_to_vec::<f32>()?);
            #[cfg(test)]
            self.trace.push(logits.chunks(self.vocab).map(<[f32]>::to_vec).collect());
            for (r, row) in rows.iter_mut().enumerate() {
                if !row.done {
                    let l = &mut logits[r * self.vocab..(r + 1) * self.vocab];
                    process(l, &row.history, &self.generation, self.vocab, self.eos, &mut self.seen);
                    row.accept(self.draw(&mut samplers[r], l, false)?, self.eos);
                }
                lens[r] += 1;
            }
            steps += 1;
            phase!(self, 4, self.write_code0(&rows)?);
            phase!(self, 4, Self::set_key_lens(&mut self.step.key_lens_host_write::<i32>()?, &lens)?);
        }
        Ok(Generated {
            ended_by_eos: rows.iter().map(|row| row.done).collect(),
            frames: rows.into_iter().map(|row| row.frames).collect(),
            steps,
        })
    }

    /// The step graph over caches of `capacity` positions, `per_position`
    /// elements each: `layers·Hkv·Dh`, the stack's heads of width `head_dim`.
    fn prepare_step(
        talker: &Talker,
        batch: usize,
        capacity: usize,
        per_position: usize,
        head_dim: usize,
        dtype: DType,
    ) -> Result<TalkerStepJit> {
        let heads = per_position / head_dim;
        let cache = InputSpec::new(&[batch, capacity, heads, head_dim], dtype.clone()).device_local();
        Ok(TalkerStepJit::prepare(
            talker.clone(),
            InputSpec::i32(&[batch, 1]),
            InputSpec::i32(&[batch, talker.config.num_code_groups - 1]),
            InputSpec::i32(&[batch]),
            cache.clone(),
            cache,
        )?)
    }

    /// Row `r`'s prompt through its prefill graph: the prompt's K/V into the
    /// row's talker cache, its last hidden state into the code predictor's
    /// prefill. → the last token's logits.
    fn prefill(&mut self, r: usize, u: &Utterance) -> Result<Vec<f32>> {
        let len = u.prompt_len();
        let (logits, past_hidden, k, v) = match u.language {
            Some(language) => {
                if self.prefill_lang.is_none() {
                    self.prefill_lang = Some(TalkerPrefillLangJit::prepare(
                        self.talker.clone(),
                        InputSpec::i32(&[1, LEAD_CAP]),
                        InputSpec::i32(&[1, BODY_CAP]),
                        InputSpec::i32(&[1, 1]),
                        InputSpec::i32(&[1, 1]),
                    )?);
                }
                let jit = self.prefill_lang.as_mut().expect("prepared");
                write_prefix(jit.lead_ids_host_write::<i32>()?, &u.lead)?;
                write_prefix(jit.body_ids_host_write::<i32>()?, &u.body)?;
                jit.speaker_host_write::<i32>()?.copy_from(&[u.speaker])?;
                jit.language_host_write::<i32>()?.copy_from(&[language])?;
                jit.execute_bound(u.lead.len() as i64, u.body.len() as i64)?;
                (jit.logits_to_vec::<f32>()?, jit.past_hidden(), jit.k(), jit.v())
            }
            None => {
                if self.prefill.is_none() {
                    self.prefill = Some(TalkerPrefillJit::prepare(
                        self.talker.clone(),
                        InputSpec::i32(&[1, LEAD_CAP]),
                        InputSpec::i32(&[1, BODY_CAP]),
                        InputSpec::i32(&[1, 1]),
                    )?);
                }
                let jit = self.prefill.as_mut().expect("prepared");
                write_prefix(jit.lead_ids_host_write::<i32>()?, &u.lead)?;
                write_prefix(jit.body_ids_host_write::<i32>()?, &u.body)?;
                jit.speaker_host_write::<i32>()?.copy_from(&[u.speaker])?;
                jit.execute_bound(u.lead.len() as i64, u.body.len() as i64)?;
                (jit.logits_to_vec::<f32>()?, jit.past_hidden(), jit.k(), jit.v())
            }
        };
        let per = self.per_position * self.bytes;
        let row = r * self.cache_capacity * per;
        self.step.k_cache_mut().copy_region_from(row, k, 0, len * per)?;
        self.step.v_cache_mut().copy_region_from(row, v, 0, len * per)?;
        let hidden = self.talker.config.hidden_size * self.bytes;
        self.code_prefill.past_hidden_mut().copy_region_from(r * hidden, past_hidden, 0, hidden)?;
        Ok(logits)
    }

    /// The frame after every row's codebook 0: the code predictor's prefill
    /// over the rows' hidden states, then its 14 steps, each drawing the next
    /// codebook of every row. → the frames, codebook 0 first.
    fn code_predictor(&mut self, rows: &[Row], samplers: &mut [Sampler]) -> Result<Vec<[i64; 16]>> {
        let batch = rows.len();
        let vocab = self.code_vocab;
        let per = self.code_per_position * self.bytes;
        self.code_prefill.execute()?;
        let logits = self.code_prefill.logits_to_vec::<f32>()?;
        let mut codes: Vec<[i64; 16]> = rows.iter().map(|row| frame_of(row.code0())).collect();
        let mut next: Vec<i32> = Vec::with_capacity(batch);
        for (r, frame) in codes.iter_mut().enumerate() {
            let drawn = self.draw(&mut samplers[r], &logits[r * vocab..(r + 1) * vocab], true)?;
            frame[1] = drawn as i64;
            next.push(drawn as i32);
        }
        // The frame's caches open every row's: the prefill's two positions
        // land at the start of each row's, one row at a time — the step cache
        // interleaves the rows by position, the prefill's output by row.
        for r in 0..batch {
            self.code_step.k_cache_mut().copy_region_from(
                r * CODE_PREDICTOR_CAPACITY * per,
                self.code_prefill.k(),
                r * 2 * per,
                2 * per,
            )?;
            self.code_step.v_cache_mut().copy_region_from(
                r * CODE_PREDICTOR_CAPACITY * per,
                self.code_prefill.v(),
                r * 2 * per,
                2 * per,
            )?;
        }
        // The 14 steps `j = 1..=14` fill codebooks 2..=15. Step `j` takes
        // position `j + 1`: it reads the `j + 1` cached positions before it and
        // leaves its own at that slot.
        for j in 1..self.talker.config.num_code_groups - 1 {
            self.code_step.code_host_write::<i32>()?.copy_from(&next)?;
            Self::set_key_lens(&mut self.code_step.key_lens_host_write::<i32>()?, &vec![(j + 1) as i32; batch])?;
            self.code_step.execute()?;
            let logits = self.code_step.logits_to_vec::<f32>()?;
            for r in 0..batch {
                let drawn = self.draw(&mut samplers[r], &logits[r * vocab..(r + 1) * vocab], true)?;
                codes[r][j + 1] = drawn as i64;
                next[r] = drawn as i32;
                let dst = (r * CODE_PREDICTOR_CAPACITY + j + 1) * per;
                self.code_step.copy_output_to_k_cache(1, dst, r * per, per)?;
                self.code_step.copy_output_to_v_cache(2, dst, r * per, per)?;
            }
        }
        Ok(codes)
    }

    /// The rows' codebook 0 into the talker step and the code predictor's
    /// prefill.
    fn write_code0(&mut self, rows: &[Row]) -> Result<()> {
        let code0: Vec<i32> = rows.iter().map(|row| row.code0() as i32).collect();
        self.step.code0_host_write::<i32>()?.copy_from(&code0)?;
        Ok(self.code_prefill.code0_host_write::<i32>()?.copy_from(&code0)?)
    }

    fn write_codes(&mut self, frames: &[[i64; 16]]) -> Result<()> {
        let mut guard = self.step.codes_host_write::<i32>()?;
        let width = guard.len() / frames.len();
        for (r, frame) in frames.iter().enumerate() {
            let rest: Vec<i32> = frame[1..].iter().map(|&c| c as i32).collect();
            guard.copy_at(r * width, &rest)?;
        }
        Ok(())
    }

    /// The step's keys and values into every row's cache at its length — the
    /// position they were read at —, and the step's hidden states into the
    /// code predictor's prefill for the next frames.
    fn append_cache(&mut self, lens: &[i32]) -> Result<()> {
        let per = self.per_position * self.bytes;
        for (r, &len) in lens.iter().enumerate() {
            let dst = (r * self.cache_capacity + len as usize) * per;
            self.step.copy_output_to_k_cache(2, dst, r * per, per)?;
            self.step.copy_output_to_v_cache(3, dst, r * per, per)?;
        }
        Ok(self.code_prefill.past_hidden_mut().copy_from(self.step.past_hidden())?)
    }

    fn set_key_lens(guard: &mut svod_device::HostWrite<'_, i32>, lens: &[i32]) -> Result<()> {
        Ok(guard.copy_from(lens)?)
    }

    /// The reference's warpers over `logits` and a draw: the argmax when
    /// sampling is off; else temperature, top-k and top-p, and a draw from the
    /// softmax. `sub` selects the sub-talker's.
    fn draw(&self, sampler: &mut Sampler, logits: &[f32], sub: bool) -> Result<u32> {
        let (do_sample, temperature, top_k, top_p) = self.generation.sampling(sub);
        if !do_sample {
            return Ok(argmax(logits));
        }
        sampler.draw(logits, temperature, top_k, top_p)
    }
}

fn frame_of(code0: u32) -> [i64; 16] {
    let mut frame = [0i64; 16];
    frame[0] = code0 as i64;
    frame
}

fn write_prefix(mut guard: svod_device::HostWrite<'_, i32>, ids: &[i32]) -> Result<()> {
    Ok(guard.copy_at(0, ids)?)
}

/// The reference's logits processors over the talker's `logits`: the
/// repetition penalty on each distinct code drawn so far (once per code, as
/// its gather/scatter applies it), the suppressed ids, EOS withheld while
/// fewer than `min_new_tokens` codes were drawn. `seen` is scratch of the
/// vocabulary's length.
pub(crate) fn process(
    logits: &mut [f32],
    history: &[u32],
    g: &GenerationConfig,
    vocab: usize,
    eos: u32,
    seen: &mut [bool],
) {
    let penalty = g.repetition_penalty;
    if penalty != 1.0 {
        seen[..vocab].fill(false);
        for &code in history {
            if std::mem::replace(&mut seen[code as usize], true) {
                continue;
            }
            let logit = &mut logits[code as usize];
            *logit = if *logit > 0.0 { *logit / penalty } else { *logit * penalty };
        }
    }
    // EOS sits in the suppressed range but is suppressed by the length rule
    // alone.
    let eos_logit = logits[eos as usize];
    for logit in &mut logits[vocab - 1024..] {
        *logit = f32::NEG_INFINITY;
    }
    logits[eos as usize] = if history.len() < g.min_new_tokens { f32::NEG_INFINITY } else { eos_logit };
}

struct Sampler {
    rng: StdRng,
    weights: Vec<(u32, f32)>,
}

impl Sampler {
    fn new(seed: u64) -> Self {
        Self { rng: StdRng::seed_from_u64(seed), weights: Vec::new() }
    }

    fn draw(&mut self, logits: &[f32], temperature: f32, top_k: usize, top_p: f32) -> Result<u32> {
        let total = sampling_weights(&mut self.weights, logits, temperature, top_k, top_p)?;
        let mut pick = self.rng.random::<f32>() * total;
        for &(id, weight) in &self.weights {
            pick -= weight;
            if pick <= 0.0 {
                return Ok(id);
            }
        }
        Ok(self.weights.last().expect("a nonempty distribution").0)
    }
}

/// Unnormalized softmax weights and their sum. Transformers masks scores
/// strictly below the kth score (ties are common in bf16); k=0 disables it.
pub(crate) fn sampling_weights(
    weights: &mut Vec<(u32, f32)>,
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
) -> Result<f32> {
    weights.clear();
    weights.extend(logits.iter().enumerate().filter(|&(_, &l)| l != f32::NEG_INFINITY).map(|(i, &l)| (i as u32, l)));
    let by_score = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if (1..weights.len()).contains(&top_k) {
        let cutoff = weights.select_nth_unstable_by(top_k - 1, by_score).1.1;
        weights.retain(|&(_, score)| score >= cutoff);
    }
    weights.sort_unstable_by(by_score);
    let max = weights.first().with_context(|| DecodeSnafu { message: "no logits to sample" })?.1;
    let mut total = 0.0;
    for (_, weight) in weights.iter_mut() {
        *weight = ((*weight - max) / temperature).exp();
        total += *weight;
    }
    ensure!(total.is_finite(), DecodeSnafu { message: "non-finite sampling weights".to_string() });
    if top_p < 1.0 {
        let target = total * top_p;
        total = 0.0;
        for (i, &(_, weight)) in weights.iter().enumerate() {
            total += weight;
            if total >= target {
                weights.truncate(i + 1);
                break;
            }
        }
    }
    Ok(total)
}

/// The first index of the greatest finite logit.
fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = i;
        }
    }
    best as u32
}
