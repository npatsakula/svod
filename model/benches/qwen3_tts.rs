//! Wall time per generation step, including host and device synchronization.
//! SVOD_DEVICE=CUDA SVOD_QWEN3_TTS_REPO=/path/to/snapshot cargo bench -p svod-model --bench qwen3_tts

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use svod_model::qwen3_tts::{GenerationConfig, Generator, Qwen3Tts, Request};
use tracing::{Id, Metadata};
use tracing_subscriber::{Layer, Registry, layer::Context, prelude::*};

#[derive(Clone, Default)]
struct Phases(Arc<Mutex<BTreeMap<&'static str, Duration>>>);

impl Layer<Registry> for Phases {
    fn enabled(&self, metadata: &Metadata<'_>, _: Context<'_, Registry>) -> bool {
        metadata.target() == "svod_model::qwen3_tts::generate" && metadata.is_span()
    }

    fn on_enter(&self, id: &Id, ctx: Context<'_, Registry>) {
        ctx.span(id).unwrap().extensions_mut().insert(Instant::now());
    }

    fn on_exit(&self, id: &Id, ctx: Context<'_, Registry>) {
        let span = ctx.span(id).unwrap();
        let elapsed = span.extensions_mut().remove::<Instant>().unwrap().elapsed();
        *self.0.lock().unwrap().entry(span.name()).or_default() += elapsed;
    }
}

fn main() -> svod_model::qwen3_tts::Result<()> {
    let Some(dir) = std::env::var_os("SVOD_QWEN3_TTS_REPO") else {
        eprintln!("qwen3_tts benchmark skipped: set SVOD_QWEN3_TTS_REPO to a local checkpoint");
        return Ok(());
    };
    let model = Qwen3Tts::from_dir(dir.as_ref(), Qwen3Tts::default_dtype())?;
    let texts = [
        Request::new(
            "我叫通义千问，是阿里云的开源大模型。很高兴认识你，今天天气不错，我们一起去公园散步吧。",
            "Serena",
        ),
        Request::new("晚安，好梦。", "Ryan"),
        Request::new("Hello there, how are you today?", "Ryan"),
    ];
    let rows = texts.iter().map(|r| model.utterance(r)).collect::<Result<Vec<_>, _>>()?;
    // Hold the work constant even if a different kernel changes the first EOS.
    const STEPS: usize = 32;
    let generation = GenerationConfig {
        do_sample: false,
        subtalker_dosample: false,
        min_new_tokens: STEPS,
        max_new_tokens: STEPS + 1, // The initial draw does not append a frame.
        ..model.generation
    };
    for batch in [1, 3] {
        let rows = &rows[..batch];
        // The rounded cache sizes for short and published (8192-token) budgets.
        for capacity in [1024, 9216] {
            let mut generator = Generator::new(&model.talker, generation, batch, capacity)?;
            generator.generate(rows, 0)?;

            // Install a fresh collector only for the measured run.
            let phases = Phases::default();
            let subscriber = Registry::default().with(phases.clone());
            let _guard = tracing::subscriber::set_default(subscriber);
            let start = Instant::now();
            let generated = generator.generate(rows, 0)?;
            let elapsed = start.elapsed();
            assert_eq!(generated.steps, STEPS);
            let ms = |d: Duration| d.as_secs_f64() * 1e3 / generated.steps as f64;
            println!(
                "batch {batch}, cache {capacity}, {} steps: {:.2} ms/step including prefill",
                generated.steps,
                ms(elapsed)
            );
            let times = phases.0.lock().unwrap();
            assert!(!times.is_empty(), "no generation spans recorded");
            for (name, &duration) in times.iter() {
                println!("  {name}: {:.2} ms/step", ms(duration));
            }
        }
    }
    Ok(())
}
