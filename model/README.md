# svod-model

High-level inference for pretrained deep learning models on top of
`svod-tensor`. Each model is a pure-Rust port of an upstream checkpoint,
fetched from HuggingFace Hub at runtime and executed through JIT-compiled
plans.

## Common infrastructure

| Module | Role |
|---|---|
| `jit` | `jit_wrapper!`-generated wrappers, `InputSpec`, `JitError`. Build-once / run-many execution. See [JIT Graphs](../website/docs/architecture/jit-graphs.md). |
| `audio` | Log-mel spectrogram (torchaudio, Whisper and NeMo front-ends) with incremental host framing for streams (`FrameCursor`), `Splitter` trait for long-form chunking (`FireRedVadSplitter`, `SileroVadSplitter`, `FixedLengthSplitter`). |
| `state` | Safetensors loading (single-file and sharded), dtype casting, and the origin scopes that name a module's weights. The `StateDict` / `Module` contract itself lives in `svod_tensor::nn`. |
| `blocks` | Shared `conv2d`, `batchnorm2d`, `BasicBlock`, `Bottleneck`, `ResidualStage` reused by every ResNet-shaped backbone. timm/torchvision key convention. |
| `wavlm` | WavLM speech-representation backbone (Conv1d feature extractor + gated rel-pos Transformer, per-layer pruning) consumed by `diarizen`. |
| `encoder_head` | The text encoder heads' eagerly prepared symbolic `(b, l)` plan (`HeadPlans`) and its warm-up, input packing, `HeadError`, the embedders' `Pooling` (read from a checkpoint's sentence-transformers config), and the `HeadOptions` (capacity, dtype, device) and `HubOptions` their loaders take. |
| `xlm_roberta` | XLM-RoBERTa text encoder backbone (absolute position embeddings, post-norm Transformer) consumed by `bgem3`, plus embedding, sequence-classification (cross-encoder reranking) and token-classification heads. |
| `qwen3` | Qwen3 decoder-only LLM backbone (causal attention, GQA, per-head Q/K RMSNorm, RoPE, SwiGLU) consumed by embedding models. |
| `sentencepiece` | Minimal SentencePiece `.model` protobuf loader (vocab piece extraction). |

## Models

| Name | Domain | Module | Upstream | HuggingFace |
|---|---|---|---|---|
| GigaAM v4 (Zapformer; CTC or RN-T, `e2e` + `raw` heads) | Speech | `gigaam` | [salute-developers/GigaAM](https://github.com/salute-developers/GigaAM) | [`ai-sage/GigaAM-v4`](https://huggingface.co/ai-sage/GigaAM-v4) (`rnnt`, `ctc`) |
| GigaAM Multilingual v2 (RN-T, 21 languages) | Speech | `gigaam` | [salute-developers/GigaAM](https://github.com/salute-developers/GigaAM) | [`ai-sage/GigaAM-Multilingual-v2`](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) |
| FireRedVAD (batch + streaming) | Voice activity | `firered_vad` | [FireRedTeam/FireRedVAD](https://github.com/FireRedTeam/FireRedVAD) | [`vpermilp/firered_vad`](https://huggingface.co/vpermilp/firered_vad) |
| Silero VAD 16k | Voice activity | `silero_vad` | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | [`vpermilp/silero-vad`](https://huggingface.co/vpermilp/silero-vad) |
| GTCRN (offline / streaming) | Speech enhancement | `gtcrn` | [Xiaobin-Rong/gtcrn](https://github.com/Xiaobin-Rong/gtcrn) | [`vpermilp/gtcrn`](https://huggingface.co/vpermilp/gtcrn) |
| DiariZen segmentation (WavLM + Conformer) | Speaker diarization | `diarizen` | [BUT-FIT/DiariZen](https://github.com/BUTSpeechFIT/DiariZen) | [`BUT-FIT/diarizen-wavlm-large-s80-md-v2`](https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md-v2) |
| Nemotron-3-Diarization (offline + streaming Sortformer, 8 speakers) | Speaker diarization | `nemotron_diar` | [NVIDIA NeMo](https://github.com/NVIDIA-NeMo/Speech) | [`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization) |
| ModernBERT (base / large) | Text embeddings, sequence classification, token classification, fill-mask (MLM, model layer only) | `modernbert` | [Answer.AI ModernBERT](https://github.com/AnswerDotAI/ModernBERT) | [`answerdotai/ModernBERT-base`](https://huggingface.co/answerdotai/ModernBERT-base) |
| BGE-M3 (dense / sparse / ColBERT) | Text embeddings, retrieval | `bgem3`, `xlm_roberta` (dense) | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) (XLM-RoBERTa-large) | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) |
| BGE-reranker-v2-m3 | Cross-encoder reranking | `xlm_roberta` | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) |
| SaT (Segment any Text) | Sentence segmentation (token classification) | `xlm_roberta` | [segment-any-text/wtpsplit](https://github.com/segment-any-text/wtpsplit) (XLM-RoBERTa-base) | [`segment-any-text/sat-3l-sm`](https://huggingface.co/segment-any-text/sat-3l-sm) |
| Qwen3-Embedding-0.6B | Text embeddings, retrieval | `qwen3` | [Qwen team](https://huggingface.co/Qwen) (Qwen3 LLM) | [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) |
| Qwen3-Reranker-0.6B | Cross-encoder reranking | `qwen3` | [Qwen team](https://huggingface.co/Qwen) (Qwen3 LLM) | [`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) |
| ResNet (18 / 34 / 50 / 101 / 152) | Vision | `resnet` | [He et al. 2015](https://arxiv.org/abs/1512.03385) | [`timm/resnet*.a1_in1k`](https://huggingface.co/timm) |
| WeSpeaker ResNet34 | Speaker embedding | `wespeaker` | [wenet-e2e/wespeaker](https://github.com/wenet-e2e/wespeaker) | [`pyannote/wespeaker-voxceleb-resnet34-LM`](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) |
| YOLO v26 (detect / cls / seg / obb / pose / depth / semseg) | Vision | `yolo` | [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26) | [`ultralytics/yolo26n`](https://huggingface.co/ultralytics/yolo26n) |
| Whisper (tiny / base / small / medium / large-v3 / turbo) | Speech recognition | `whisper` | [OpenAI Whisper](https://github.com/openai/whisper) | [`openai/whisper-tiny`](https://huggingface.co/openai/whisper-tiny) |
| Qwen3-TTS 12 Hz 1.7B (CustomVoice) | Text-to-speech | `qwen3_tts` | [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) | [`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) |

## Examples

```bash
cargo run -p svod-model --release --example gigaam_infer -- audio.wav [--revision rnnt|ctc] [--language ru] [--timestamps] [--profile]
SVOD_ORIGIN=1 cargo run -p svod-model --release --example gigaam_infer -- audio.wav --profile --origin-depth 3 --profile-json profile.json  # per-layer profile
cargo run -p svod-model --release --example vad_bench -- audio.wav            # Silero vs FireRedVAD timing
cargo run -p svod-model --release --example vad_stream -- audio.wav           # streaming VAD events (simulated mic)
cargo run -p svod-model --release --example resnet_classify -- --hub --image dog.bin --side 224
cargo run -p svod-model --release --example wespeaker_parity -- --hub --data reference.npz
cargo run -p svod-model --release --example yolo_detect -- --hub
cargo run -p svod-model --release --example yolo_detect -- --hub --scale small --image photo.bin --side 640
cargo run -p svod-model --release --example whisper_infer -- audio.wav [--size tiny|base|small] [--profile]
cargo run -p svod-model --release --example whisper_infer -- audio.wav --language auto --timestamps
cargo run -p svod-model --release --example gtcrn_enhance -- --hub --in noisy.wav --out enhanced.wav
cargo run -p svod-model --release --example nemotron_diarize -- audio.wav [--stream low|very-low|ultra-low]  # RTTM to stdout
cargo run -p svod-model --release --example qwen3_embed -- --texts texts.txt
cargo run -p svod-model --release --example modernbert_embed_infer -- "hello world"            # embeddings (--window/--stride for long docs)
cargo run -p svod-model --release --example modernbert_embed_batch_infer -- "one" "two"        # batched embeddings (multi-text throughput)
cargo run -p svod-model --release --example modernbert_classify_infer -- "This movie was great!" # sentence classification
cargo run -p svod-model --release --example modernbert_token_infer -- "Barack Obama was born in Hawaii" # token classification / NER
cargo run -p svod-model --release --example modernbert_token_chunks_infer -- < long_doc.txt # long-doc NER via the chunk seam (group_spans_document)
cargo run -p svod-model --release --example xlm_roberta_rerank_infer -- "what is panda?" "hi" "The giant panda is a bear species endemic to China." # reranking (MaxP over pair windows)
cargo run -p svod-model --release --example qwen3_tts -- "今天天气不错。" --speaker Serena --out tts   # 24 kHz speech: tts.0.{f32,wav,codes.json}
SVOD_DEVICE=CUDA SVOD_QWEN3_TTS_REPO=/path/to/snapshot cargo bench -p svod-model --bench qwen3_tts  # generation phases after warm-up
```
