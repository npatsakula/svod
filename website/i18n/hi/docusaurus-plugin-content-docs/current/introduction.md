---
sidebar_label: परिचय
---

<div align="center">

# Svod

**Rust में लिखा गया डीप लर्निंग कंपाइलर और इन्फ़रेंस इंजन।**

[![CI](https://github.com/npatsakula/svod/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/npatsakula/svod/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-svod.vpermilp.online-blue)](https://svod.vpermilp.online/docs/introduction)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/npatsakula/svod/tree/main/LICENSE)

[दस्तावेज़](https://svod.vpermilp.online/docs/introduction) ·
[मॉडल](https://github.com/npatsakula/svod/tree/main/#models-and-pipelines) ·
[आर्किटेक्चर](https://svod.vpermilp.online/docs/architecture/pipeline) ·
[व्याख्यान](https://github.com/npatsakula/svod/tree/main/#talks-and-writing) ·
[रोडमैप](https://github.com/npatsakula/svod/tree/main/#roadmap)

</div>

Svod लेज़ी टेंसर ग्राफ़ को CPU, AMD, NVIDIA और Apple GPU के लिए फ़्यूज़्ड कर्नेल में
कंपाइल करता है—और स्टैटिक सबग्राफ़ को Apple Neural Engine पर ऑफ़लोड करता है—और बीच में
कोई वेंडर ML रनटाइम नहीं होता: न PyTorch, न ROCm/HIP, न CUDA toolkit। यह
[Tinygrad](https://github.com/tinygrad/tinygrad) के डिज़ाइन पर चलता है: एक छोटा,
सत्यापन-योग्य IR (UOps), पैटर्न-आधारित रीराइट, और टेंसर से मशीन कोड तक एक सीधी
पाइपलाइन।

Svod के साथ स्पीच, टेक्स्ट और विज़न मॉडल आते हैं, जिन्हें उनके PyTorch संदर्भों के
विरुद्ध जाँचा गया है; बाकी सब के लिए एक ONNX इम्पोर्टर है।

## Svod क्यों

- **शुरू से अंत तक एक ही प्रतिनिधित्व।** PyTorch एक मॉडल को सात या उससे अधिक IR से
  गुज़ारता है, और हर सीमा एक पुल है जिसे वेंडर को बनाना पड़ता है और डिबगिंग संदर्भ में एक
  दरार है। Svod में एक ही UOp ग्राफ़ बनता है, ऑप्टिमाइज़ होता है, शेड्यूल होता है और
  रेंडर होता है। हर हार्डवेयर बैकएंड अपने अलग प्लगेबल क्रेट में रहता है—या तो एक कर्नेल
  बैकएंड (रेंडरर, कंपाइलर, प्रोग्राम लोडर, एलोकेटर) या एक ग्राफ़-ऑफ़लोड बैकएंड (ग्राफ़
  प्लानर, ग्राफ़ कंपाइलर, कंपाइल्ड ग्राफ़, एलोकेटर)।
- **प्रोडक्शन Rust।** GIL के इर्द-गिर्द Python ग्लू की जगह स्टैटिक टाइप और नेटिव
  कॉन्करेंसी। डिप्लॉयमेंट एक बाइनरी है, बिना LibTorch या ONNX Runtime बाइंडिंग और बिना
  वेंडर SDK के।
- **जाना-पहचाना API।** टेंसर API PyTorch को नामित आर्ग्युमेंट तक प्रतिबिंबित करता है,
  इसलिए मॉडल पोर्ट संदर्भ की तरह पढ़ा जाता है और पोर्टिंग अधिकतर यांत्रिक होती है।
- **जहाँ ज़रूरी है वहाँ गति।** जब कंपाइलर पर्याप्त न हो, `tk` टाइल लैंग्वेज उसी IR में
  हाथ से लिखे कर्नेल देती है। वे प्रोफ़ाइलर और ऑरिजिन ट्रैकर को दिखते रहते हैं, अपारदर्शी
  बाइनरी की तरह अलग-थलग नहीं रहते।

प्रेरणा और डिज़ाइन
[Developing Svod](https://blog.vpermilp.online/en/blog/svod-intro/) में बताए गए हैं।

## मॉडल और पाइपलाइन

| क्षेत्र | मॉडल |
|---|---|
| स्पीच रिकग्निशन | Whisper, GigaAM v4 (CTC या RN-T, एक `e2e` और एक `raw` हेड), GigaAM Multilingual v2 |
| वॉइस एक्टिविटी | FireRedVAD, Silero VAD |
| स्पीच एन्हांसमेंट | GTCRN |
| स्पीकर विश्लेषण | Nemotron-3-Diarization, DiariZen, WeSpeaker |
| टेक्स्ट एम्बेडिंग और रीरैंकिंग | BGE-M3, BGE-reranker-v2-m3, Qwen3-Embedding, Qwen3-Reranker, ModernBERT |
| टेक्स्ट क्लासिफ़िकेशन | ModernBERT और XLM-RoBERTa, दोनों पूरे टेक्स्ट और अलग-अलग टोकन के लिए |
| वाक्य विभाजन | SaT |
| विज़न | YOLO26, ResNet |
| बाकी सब | [ONNX इम्पोर्टर](https://github.com/npatsakula/svod/tree/main/crates/onnx/) ([ऑपरेटर कवरेज](https://github.com/npatsakula/svod/tree/main/crates/onnx/PARITY.md)) |

वेट सीधे Hugging Face Hub से आते हैं, और आउटपुट संदर्भ कार्यान्वयनों के विरुद्ध जाँचे
जाते हैं। [`crates/model/`](https://github.com/npatsakula/svod/tree/main/crates/model/) में वेरिएंट, अपस्ट्रीम लिंक और चलाने योग्य
उदाहरण सूचीबद्ध हैं; [`arch`](https://github.com/npatsakula/svod/tree/main/crates/arch/) में CTC और RNN-T डिकोडर, लंबे ऑडियो की पाइपलाइन और टेक्स्ट पाइपलाइन हैं। टेक्स्ट पाइपलाइन लंबे टेक्स्ट को विंडो में बाँटती है, विंडो को बैच में एनकोडर से गुज़ारती है और विंडो के परिणामों को जोड़ती है, ताकि एम्बेडिंग, स्कोर या लेबलिंग पूरे टेक्स्ट के लिए मिले।

## इंजन

### ग्राफ़ कैप्चर: एक बार कंपाइल, कई बार रीप्ले

मॉडल को एक बार ट्रेस करके एक्ज़ीक्यूशन प्लान बनाया जाता है, और उसके बाद हर कॉल सिर्फ़
उसे रीप्ले करती है। सिम्बॉलिक डायमेंशन (बैच, सीक्वेंस लंबाई) हर कॉल पर बिना पुनः
कंपाइल किए बाइंड होते हैं। रिकरेंट स्टेट कॉल्स के बीच डिवाइस पर ही रहती है, और एक
मेमोरी प्लानर TLSF एरीना के ज़रिए मध्यवर्ती बफ़र पुनः उपयोग करता है। स्टैटिक चेन एक
हार्डवेयर ग्राफ़ के रूप में रीप्ले होती हैं: NVIDIA पर **CUDA Graphs**, AMD पर
प्रति-रीप्ले एक डोरबेल वाला AQL/PM4 ग्राफ़ (HCQGraph की तरह), और Metal पर indirect
command buffers। देखें [JIT ग्राफ़](https://svod.vpermilp.online/docs/architecture/jit-graphs)।

```rust
jit_wrapper! {
    GigaAmEncoderJit(GigaAm) {
        inputs {
            mel: Tensor,     // [B, n_mels, T]
            lengths: Tensor, // [B] valid mel-frame counts, i32
        }
        batch_var b: (1, model.config.max_batch_size),
        vars {
            t_q: (1, (model.config.max_mel_frames / model.time_quantum()).max(1)),
        }

        outputs { frames },

        build(mel, lengths, t_q) {
            // The encoder's frames [B, T, E] in f32, as the heads read them.
            let mel = shrink_mel_to_quanta(model, mel, &t_q)?;
            Ok::<_, super::error::Error>(model.encode(&mel, lengths)?.try_transpose(1, 2)?)
        }
    }
}
// let mut jit = GigaAmEncoderJit::prepare(model, ..)?;  // trace, schedule and compile once
// jit.execute_bound(batch, t_q)?;                       // replay on every chunk
```

### Z3 से जाँचे गए रीराइट

ग्राफ़ ट्रांसफ़ॉर्मेशन `patterns!` DSL में घोषणात्मक नियमों के रूप में लिखे जाते हैं।
मुख्य symbolic सरलीकरण नियम **Z3** समतुल्यता प्रमाणों से पक्के किए गए हैं, और property
tests यादृच्छिक व्यंजकों पर Z3 को oracle की तरह इस्तेमाल करते हैं: सॉल्वर सिद्ध करता है कि
सरलीकृत व्यंजक मूल के बराबर है, या एक प्रति-उदाहरण लौटाता है। ये जाँचें CI में चलती हैं
(`--features z3`), रनटाइम पर नहीं।
देखें [पैटर्न सिस्टम](https://svod.vpermilp.online/docs/architecture/optimizations/pattern-system)।

### प्लेटफ़ॉर्म-विशिष्ट कोड जनरेशन

- **Tensor cores** आर्किटेक्चर के अनुसार चुने जाते हैं: NVIDIA sm_75/80/89, AMD RDNA3,
  RDNA4 और CDNA3/4, साथ ही Apple Metal। fp8 sm_89 और CDNA3 पर उपलब्ध है।
- **टाइल कर्नेल (`tk`)**: GEMM, flash attention, attention prologue, norms
  और implicit-GEMM convolution, linear layouts पर structured टाइल प्रोग्राम के रूप में
  एक बार लिखे गए, CUDA sm_80+ पर `mma.sync`/`wgmma` में और AMD RDNA3/3.5/4 और CDNA3 पर
  WMMA/MFMA में लोअर होते हैं, टेस्ट के लिए होस्ट पर इंटरप्रेट होते हैं, और पहले उपयोग पर
  हर shape और डिवाइस के लिए ट्यून होकर डिस्क पर स्टोर हो जाते हैं। sm_86, sm_90, sm_120,
  gfx1151, gfx1201 और gfx942 पर मापे गए। मॉडल इन्हें एक op layer के ज़रिए बुलाते हैं जो
  हमेशा एक टेंसर लौटाती है और जहाँ कोई कर्नेल लागू न हो वहाँ ग्राफ़ बनाती है। देखें
  [टाइल कर्नेल](https://svod.vpermilp.online/docs/tile-kernels/overview)।
- **कर्नेल खोज**: हाथ से लिखे ह्यूरिस्टिक, या ऑप्टिमाइज़ेशन स्पेस पर BEAM खोज, जिसका
  कैश डिस्क पर स्थायी रहता है। देखें
  [कर्नेल खोज](https://svod.vpermilp.online/docs/architecture/optimizations/kernel-search)।
- **CPU**: प्रोसेस के भीतर कंपाइल होने वाला वेक्टराइज़्ड LLVM IR, x86_64, aarch64,
  riscv64, loongarch64 और ppc64le के लिए अपना ELF लोडर, और मल्टी-थ्रेडेड कर्नेल।

### ज़ीरो-कॉपी डेटा पथ

ONNX इनिशियलाइज़र और `Tensor::from_path` टेंसर डिस्क से लेज़ी तरीके से मेमोरी-मैप होते हैं। डिवाइस बफ़र
सब-व्यू समर्थित करते हैं। होस्ट कोड रियलाइज़्ड टेंसरों को उधार लिए गए
`ndarray` व्यू (`array_view`) से पढ़ता है और host write guard (`with_host_write`) से लिखता है,
जो सीधे बफ़र में लिखता है, इसलिए कैप्चर किए गए प्लान को डेटा देने में कोई staging कॉपी नहीं लगती।

### कर्नेल फ़्यूज़न और एट्रिब्यूशन

RANGEIFY शेड्यूलर एलिमेंटवाइज़, रिडक्शन और मूवमेंट ऑप्स को यथासंभव कम कर्नेलों में
फ़्यूज़ करता है। हर कर्नेल दर्ज रखता है कि वह कहाँ से आया (मॉड्यूल पथ, ONNX नोड या
सोर्स लाइन), इसलिए प्रोफ़ाइलर डिवाइस समय, roofline GFLOP/s और GB/s, ऑक्यूपेंसी और
हार्डवेयर काउंटर (AMD SQ, NVIDIA CUPTI) को वापस मॉडल कोड से जोड़ सकता है। देखें
[कर्नेल ऑरिजिन](https://svod.vpermilp.online/docs/architecture/kernel-origins)।

## बैकएंड

| डिवाइस | सिलेक्टर | क्रेट | कंपाइलेशन | रनटाइम |
|---|---|---|---|---|
| CPU | `CPU` (डिफ़ॉल्ट) | [`svod-cpu`](https://github.com/npatsakula/svod/tree/main/backends/svod-cpu/) | रनटाइम पर लोड होने वाली `libLLVM` से LLVM IR, न मिलने पर `clang`; Clang C बैकएंड | अपना ELF JIT लोडर, मल्टी-थ्रेडेड |
| AMD GPU | `AMD:N` | [`svod-amd`](https://github.com/npatsakula/svod/tree/main/backends/svod-amd/) | `clang --target=amdgcn-amd-amdhsa` | सीधी KFD क्यू (AQL/PM4), बिना HIP या ROCm रनटाइम |
| NVIDIA GPU | `CUDA:N` | [`svod-cuda`](https://github.com/npatsakula/svod/tree/main/backends/svod-cuda/) | `clang` NVPTX → PTX → `ptxas` या ड्राइवर JIT | रनटाइम पर लोड `libcuda.so.1`, बिना CUDA toolkit |
| Apple GPU | `METAL:N` | [`svod-metal`](https://github.com/npatsakula/svod/tree/main/backends/svod-metal/) | MSL → metallib | रनटाइम पर लोड Metal फ़्रेमवर्क |
| Apple Neural Engine | `ANE:0` | [`svod-ane`](https://github.com/npatsakula/svod/tree/main/backends/svod-ane/) | Espresso `e5rt` के ज़रिए CoreML MIL `ios18` + `BLOBFILE` weights | `IOSurface` स्टोरेज, `e5rt` स्ट्रीम बैचिंग, साथी CPU फ़ॉलबैक |

प्रत्येक बैकएंड [`backends/`](https://github.com/npatsakula/svod/tree/main/backends/)
के अंतर्गत एक स्वतंत्र प्लगेबल क्रेट है जो `register()` के ज़रिए अपना `DeviceClass`,
डिवाइस फ़ैक्टरी, और (जहाँ लागू हो) BEAM कोडजेन फ़ैक्टरी या pre-rangeify `GraphPlanner`
पंजीकृत करता है। हार्डवेयर फ़ैक्टरी केवल तभी पंजीकृत होती हैं जब रनटाइम पहचान
(`has_devices()`) एक्सेलेरेटर का पता लगाती है। डिवाइस चुनने के लिए `SVOD_DEVICE` सेट
करें या `Tensor::to(device)` कॉल करें।

CPU कोड x86_64, aarch64, riscv64 और ppc64le पर, Linux और macOS पर टेस्ट होता है। GPU
और NPU: AMD RDNA 3.5, RDNA 4 और CDNA 3, NVIDIA sm_80 व उससे नए, और Apple Silicon M3 व
उससे नए (Metal और ANE)।

## व्याख्यान और लेख

[Developing Svod](https://blog.vpermilp.online/en/blog/svod-intro/), एक ब्लॉग पोस्ट
(अगस्त 2026) कि Svod क्यों है, उसका आर्किटेक्चर और रोडमैप।

| आयोजन | व्याख्यान | भाषा |
|---|---|---|
| [Data Fest 2026](https://ods.ai/events/df2026-31-may-online) (ऑनलाइन, 31 मई 2026) | Svod पर सबसे तेज़ Sber GigaAM इन्फ़रेंस लिखना | रूसी |
| [RustCon 2025](https://rustcon.ru/morok-minimalistichnyy-deep-learning-freymvork-na-rust) (मॉस्को, नवंबर 2025) | Morok: Rust में एक मिनिमलिस्ट डीप लर्निंग फ़्रेमवर्क | रूसी |
| [Stereo Data Ёлка 2025](https://ods.ai/events/data-elka-2025-vk-offline-spb) (सेंट पीटर्सबर्ग, जनवरी 2026) | Rust में ML | रूसी |

Morok Svod का पुराना नाम था।

## वर्कस्पेस

| क्रेट | भूमिका |
|---|---|
| [`dtype`](https://github.com/npatsakula/svod/tree/main/crates/dtype/) | स्केलर, वेक्टर, पॉइंटर और इमेज टाइप (bf16 और fp8 सहित), ओपन `DeviceId`/`DeviceSpec` |
| [`ir`](https://github.com/npatsakula/svod/tree/main/crates/ir/) | हैश-कॉन्सिंग, सिम्बॉलिक पूर्णांक, `OpaqueGraph` और ऑरिजिन वाला UOp ग्राफ़ IR |
| [`macros`](https://github.com/npatsakula/svod/tree/main/crates/macros/) | `patterns!` रीराइट DSL और `jit_wrapper!` |
| [`schedule`](https://github.com/npatsakula/svod/tree/main/crates/schedule/) | RANGEIFY, pre-rangeify ग्राफ़-प्लानर हुक, रीराइट पास, ह्यूरिस्टिक और BEAM, Z3 सत्यापन |
| [`codegen`](https://github.com/npatsakula/svod/tree/main/crates/codegen/) | ओपन `LlvmTargetHooks` और `CDialectHooks` एक्सटेंशन पॉइंट्स के साथ सामान्य LLVM IR और C रेंडरर |
| [`device`](https://github.com/npatsakula/svod/tree/main/crates/device/) | बफ़र, क्षमता-आधारित `Storage`/`Allocator`, `DeviceClass` रजिस्ट्री, संयोज्य `Device` और ग्राफ़-ऑफ़लोड ट्रेट्स |
| [`runtime`](https://github.com/npatsakula/svod/tree/main/crates/runtime/) | ओपन `DEVICE_FACTORIES` रजिस्ट्री, ऑब्जेक्ट कैश, `ExecutionPlan` (कर्नेल, कॉपीज़, `CompiledGraph`) और प्रोफ़ाइलर |
| [`backends/svod-{cpu,metal,cuda,amd,ane}`](https://github.com/npatsakula/svod/tree/main/backends/) | प्लगेबल बैकएंड क्रेट्स: CPU, Metal, CUDA, AMD (KFD/AQL/PM4) और Apple Neural Engine (MIL/`e5rt`) |
| [`tensor`](https://github.com/npatsakula/svod/tree/main/crates/tensor/) | लेज़ी टेंसर API, `nn` मॉड्यूल और मेमोरी प्लानर (`--no-default-features` बैकएंड-मुक्त है) |
| [`tk`](https://github.com/npatsakula/svod/tree/main/crates/tk/) | op layer के पीछे की टाइल लैंग्वेज, कर्नेल लाइब्रेरी, प्लानर और ट्यूनर |
| [`onnx`](https://github.com/npatsakula/svod/tree/main/crates/onnx/) | ONNX इम्पोर्टर और पुनः प्रयोज्य अनुरूपता रनर |
| [`arch`](https://github.com/npatsakula/svod/tree/main/crates/arch/) | होस्ट-साइड डिकोडर, VAD सेगमेंटेशन, ऑडियो और टेक्स्ट पाइपलाइन |
| [`model`](https://github.com/npatsakula/svod/tree/main/crates/model/) | प्रीट्रेन्ड मॉडल और Hugging Face Hub लोडर |
| [`conformance`](https://github.com/npatsakula/svod/tree/main/crates/conformance/) | क्षमता-संचालित बैकएंड और ONNX अनुरूपता सूट (`svod-conformance`) |
| [`examples`](https://github.com/npatsakula/svod/tree/main/examples/) | फ़ीचर-गेटेड बैकएंड्स के साथ चलाने योग्य मॉडल और बेंचमार्क बाइनरी (`svod-examples`) |

## लाइब्रेरी का उपयोग

मॉडल पाइपलाइनों में जुड़ते हैं। यहाँ GigaAM से लंबी रूसी स्पीच रिकग्निशन है, जिसे
FireRedVAD सेगमेंट करता है:

```rust
let model = GigaAm::from_hub_with_revision("ai-sage/GigaAM-v4", "rnnt")?;   // "ctc" for the CTC revision
let bounds = model.encoder_bounds();
let splitter = FireRedVadSplitter::from_hub(&bounds)?;
let mut asr = Asr::assemble(splitter, |max_chunk| GigaAmTranscriber::new(model, opts, max_chunk))?;
let result = asr.transcribe(&waveform, RunOptions::default())?;
// result.text() is the `e2e` head; result.alternatives() holds the `raw` one.
```

किसी भी ONNX मॉडल को एक बार कंपाइल करके रीप्ले किया जा सकता है। ग्राफ़ आपके इनपुट टेंसर पर
ट्रेस होता है, इसलिए उसमें लिखा गया नया डेटा हर रीप्ले में दिखता है:

```rust
let proto = ModelProto::decode(std::fs::read("model.onnx")?.as_slice())?;
let input = Tensor::from_ndarray(&first_batch); // [1, 3, 224, 224] f32

let OnnxModel { outputs, .. } = OnnxImporter::new().import_model_with_inputs(
    proto,
    HashMap::from([("input".to_string(), input.clone())]),
    &[("batch", 1)],
)?;

let plan = Tensor::prepare_batch(outputs.values())?; // compile once
plan.execute()?;

for batch in batches {
    input.with_host_write::<f32, _>(|w| w.copy_from(&batch))?;
    plan.execute()?; // replay: no tracing, no compilation, no allocation
}
```

## बिल्ड {#building}

Nix flake हर कंपाइलर और लाइब्रेरी को पिन करता है, और CI वही flake उपयोग करता है:

```bash
nix develop      # development shell
nix flake check  # the CI suite: clippy, nextest (with Z3 and proptest), fmt
```

Nix के बिना आपको निम्नलिखित चाहिए:

| निर्भरता | संस्करण | आवश्यक | उद्देश्य |
|---|---|---|---|
| Rust | 1.88+ | हाँ | Edition 2024 |
| LLVM | ≥ 16 | हाँ | CPU कोड जनरेशन; `libLLVM` रनटाइम पर लोड होती है |
| Clang | — | हाँ | GPU कर्नेल कंपाइलेशन, C बैकएंड, `libLLVM` न होने पर फ़ॉलबैक |
| protobuf, pkgconf, zlib, libffi, libxml2 | — | हाँ | ONNX प्रोटो और LLVM टूलचेन |
| Z3 | ≥ 4.15 | नहीं | रीराइट सत्यापन (`--features z3`) |
| NVIDIA ड्राइवर | CUDA ≥ 12.0 (R525) | नहीं | CUDA बैकएंड |
| amdgpu कर्नेल ड्राइवर (KFD) | — | नहीं | AMD बैकएंड |

```bash
cargo test --workspace
cargo test --workspace --features z3,proptest
```

`SVOD_THREADS` कर्नेल कंपाइल करने और CPU कर्नेल चलाने के लिए उपयोग होने वाला एकल
थ्रेड बजट सेट करता है।

## रोडमैप

- **AOT कंपाइलेशन:** ऑप्टिमाइज़्ड ग्राफ़ और कंपाइल किए गए कर्नेल को सीरियलाइज़ करना,
  ताकि मॉडल तुरंत शुरू हो और वहाँ भी चले जहाँ कोई कंपाइलर उपलब्ध नहीं (जैसे WASM)।
- **डेटा विश्लेषण प्रिमिटिव:** हर बैकएंड पर k-means, kNN, PCA, SVD, (H)DBSCAN, UMAP और
  t-SNE के लिए FlashAttention-शैली के GPU कर्नेल।
- **जनरेट किए गए कोड का औपचारिक सत्यापन:** एनोटेटेड C आउटपुट जो आउट-ऑफ़-बाउंड्स
  एक्सेस और लॉसी कास्ट की अनुपस्थिति सिद्ध करता है।
- **और हार्डवेयर:** सर्वर (MI300–MI450, H100–B200), कंज़्यूमर (Ryzen AI, Apple M3–M5,
  RTX 30–50) और एम्बेडेड (Snapdragon X, RK3588) लक्ष्य एक ही टेंसर API के पीछे, साथ ही
  AMD सॉफ़्टवेयर स्टैक पर निर्भरता-रहित एक यूज़रस्पेस AMD ड्राइवर।

## लाइसेंस

[MIT](https://github.com/npatsakula/svod/tree/main/LICENSE)
