---
sidebar_label: Apple Neural Engine (ANE)
---

# Apple Neural Engine बैकएंड

Svod Apple Silicon macOS (`aarch64`) पर Apple Neural Engine (`ANE:0`) पर स्टैटिक
न्यूरल सबग्राफ़ चलाता है। CPU और GPU बैकएंड्स के विपरीत, `svod-ane` एक शुद्ध
**ग्राफ़-ऑफ़लोड बैकएंड** है जिसमें कोई SIMT कर्नेल कंपाइलर नहीं है: एक pre-rangeify
`GraphPlanner` अधिकतम स्टैटिक-शेप सबग्राफ़ को `Op::OpaqueGraph` में क्लेम करता है,
उन्हें पैक्ड fp16 weights के साथ CoreML MIL (`program(1.3)` / `ios18`) में लोअर करता
है, और Apple के निजी `Espresso.framework` (`e5rt`) व `IOSurface.framework` के ज़रिए
कंपाइल तथा निष्पादित करता है।

बिल्ड के समय कुछ भी Apple फ़्रेमवर्क्स के विरुद्ध लिंक नहीं होता। `CoreFoundation`,
`IOKit`, `IOSurface`, और `Espresso` रनटाइम पर `libloading` से `dlopen` किए जाते हैं,
इसलिए `backends/svod-ane` Linux और macOS दोनों पर कंपाइल होता है तथा अपने MIL और
प्लानर यूनिट टेस्ट्स चलाता है। अनक्लेम्ड ऑपरेशन (असमर्थित ऑप्स, सिम्बॉलिक शेप्स,
इंटीजर/f64 ऑप्स, या FLOP फ़्लोर से नीचे के ऑप्स) प्लानर द्वारा ज्यों के त्यों छोड़ दिए
जाते हैं और Svod के कोर शेड्यूलर द्वारा स्पष्ट `Op::Copy` सीमाओं के साथ स्वतः साथी
`CPU` डिवाइस पर रूट कर दिए जाते हैं।

कोड `backends/svod-ane/src/` में रहता है: `lib.rs` (पंजीकरण और कॉन्फ़िग), `ffi.rs`
(रनटाइम-बाउंड `CoreFoundation` / `IOKit` / `IOSurface` / `e5rt` FFI), `storage.rs`
(`AneSurfaceStorage`, `AneAllocator`, `AneMetrics`), `planner.rs`
(`AneGraphPlanner`), `mil.rs` (MIL `ios18` एमिटर, BlobFile v2 वेट पैकर, NEON
`f32 <-> f16` कनवर्टर), और `compiler.rs` (`AneGraphCompiler`, `AneCompiledGraph`,
`AneReplayState`, `AneStreamExecutor`)।

---

## स्थिति

`ANE:0` को Apple Silicon macOS (`aarch64`) पर परखा जाता है, जहाँ `svod-conformance`
सूट, ANE हार्डवेयर इंटीग्रेशन टेस्ट्स, और ONNX अनुरूपता सूट `hw-tests` /
`onnx-conformance` के ज़रिए चलते हैं। सारा MIL कंप्यूट Neural Engine पर नेटिव fp16 में
चलता है; `Float32` और `Bool` टेंसर बफ़र ग्राफ़ सीमाओं पर स्टेजिंग रूपांतरण के माध्यम से
समर्थित हैं। केवल डिवाइस इंडेक्स `0` उजागर है (`ANE:0`)।

---

## रनटाइम पहचान और पंजीकरण

`svod_ane::has_devices()` प्रति प्रोसेस एक बार (`OnceLock`) उपलब्धता की जाँच करता है:

1. `cfg!(all(target_os = "macos", target_arch = "aarch64"))` की जाँच करता है।
2. एक लाइव ANE हार्डवेयर सेवा (`H1xANELoadBalancer`, `H11ANEIn`,
   `AppleH11ANEInterface`, या `AppleH13ANEInterface`) के लिए IOKit
   (`IOServiceMatching` / `IOServiceGetMatchingService`) क्वेरी करता है।
3. `CoreFoundation.framework`, `IOSurface.framework`, और `Espresso.framework` को
   डायनामिकली लोड करता है और सभी आवश्यक `IOSurface*` व `e5rt_*` सिम्बल्स बाइंड करता
   है।

`svod_ane::register()` (या `register_with_config` / `register_with_metrics`) बैकएंड
को Svod की पब्लिक प्लगइन रजिस्ट्रियों से जोड़ता है:

- `svod_device::register_device_class` `"ANE"` को `has_kernel_backend: false`,
  `use_buffer_pool: true`, समर्थित स्टोरेज dtypes `{Float16, Float32, Bool}`, और
  पसंदीदा कंप्यूट dtype `Float16` के साथ पंजीकृत करता है। `0` के अलावा किसी डिवाइस इंडेक्स
  का अनुरोध करने या बिना ANE वाले होस्ट पर खोलने पर `Error::DeviceUnavailable` लौटता है।
- `DEVICE_FACTORIES.register_graph_planner("ANE", ...)` `AneGraphPlanner` को पंजीकृत
  करता है ताकि शेड्यूल कैशिंग और pre-rangeify प्लानिंग हार्डवेयर स्टेट खोले बिना इसे खोज
  सकें।
- `DEVICE_FACTORIES.register_factory("ANE", ...)`
  `Device::without_kernel(spec, allocator).with_graph_planner(...).with_graph_compiler(...)`
  बनाता है।

डिवाइस चुनने के लिए `SVOD_DEVICE=ANE:0` या `DeviceSpec::indexed("ANE", 0)`
(`svod_ane::ane_device(0)`) का उपयोग करें।

---

## केवल-हैंडल स्टोरेज

`AneSurfaceStorage` एक स्वामित्व वाले `IOSurfaceRef` (`IoSurfaceHandle`, जो `Drop` में
`CFRelease` के ज़रिए मुक्त होता है) को लपेटता है, जिसे 1-D बाइट-एड्रेस्ड `IOSurface` के
रूप में आवंटित किया जाता है।

| गुण | `ANE:0` पर व्यवहार |
|---|---|
| `supports_views()` | `false` — `Buffer::view` `Error::Unsupported { op: "view" }` लौटाता है |
| `device_address()` | `Err(Error::Unsupported { op: "device_address" })` — कोई फ़्लैट VA नहीं |
| `host_mapped()` | `None` — `_copyin` / `_copyout` एक आंतरिक `RwLock` के नीचे `IOSurfaceLock` / `IOSurfaceUnlock` से लॉक होते हैं |
| फ़ॉरेन कॉपीज़ | `CPU` और `METAL` के लिए `supports_foreign_copy_from` / `supports_foreign_copy_to` `true` लौटाते हैं; `try_copy_from_foreign` और `try_copy_to_foreign` बिना किसी स्टेजिंग `Vec` के एक ही कॉपी में लॉक किए गए `IOSurface` और पीयर स्टोरेज के `HostMapped` पॉइंटर के बीच सीधे कॉपी करते हैं |
| पूल और मेमोरी प्लानर | `BufferPool` सटीक `(spec, size, shape, dtype)` मिलाता है; मेमोरी प्लानर `PlannerMode::Arena` के अंतर्गत `!supports_views()` बफ़रों को छोड़ देता है और `PlannerMode::Remap` के अंतर्गत सटीक-आकार, सटीक-शेप पूर्ण-बफ़र पुनरुपयोग की अनुमति देता है |

---

## ग्राफ़ प्लानिंग और MIL `ios18` लोअरिंग

### Pre-rangeify विभाजन

`AneGraphPlanner` `rangeify_with_map` में **`resolve_calls()` से पहले** चलता है, इसलिए
हाई-लेवल सिमैंटिक `"svod.*"` `Op::Function` नोड्स लो-लेवल लूप्स या हाई-रैंक im2col
ग्राफ़ में विस्तारित होने की बजाय अक्षुण्ण रहते हैं। यह `ANE:0` पर स्टैटिक-शेप फ़्लोट
सबग्राफ़ को `Op::Call(Op::OpaqueGraph)` नोड्स में विभाजित करता है और निम्नलिखित लागू
करता है:

- **हार्डवेयर सीमाएँ**: गैर-खाली स्टैटिक शेप्स, रैंक ≤ 5 (मैच किए गए strided slice के
  क्षणिक आंतरिक नोड्स को छोड़कर), प्रति-आयाम विस्तार ≤ 65536, और कनवल्शन कर्नेल ≤ 32 /
  स्ट्राइड ≤ 16 (विज़न CNN, FireRedVAD `K=20`, और Conformer `K=31` को कवर करते हुए,
  जबकि `K=512, stride=160` जैसे DSP-स्केल STFT कनवल्शन को अस्वीकार करते हुए)।
- **रनटाइम इनपुट-पोर्ट बजट**: प्रति सबग्राफ़ अधिकतम **64** नॉन-बेक्ड रनटाइम इनपुट पोर्ट
  (`ANE_MAX_SUBGRAPH_INPUTS`), जो बॉटम-अप प्रोपेगेट होता है ताकि बेक्ड weights अनावश्यक
  विभाजन न कराएँ जबकि गहरे नेटवर्क ANE की हार्डवेयर सरफ़ेस सीमा के भीतर रहें।
- **डायमंड सीमा मटेरियलाइज़ेशन**: दो या अधिक अलग-अलग डाउनस्ट्रीम सबग्राफ़ क्षेत्रों को
  फ़ीड करने वाले कंप्यूट नोड्स एक बार मटेरियलाइज़ होते हैं ताकि क्रॉस-सबग्राफ़ पुनर्गणना
  से बचा जा सके।
- **वैकल्पिक प्लानर नियंत्रण** (`AnePlannerConfig`): `min_flops` लागत फ़्लोर (डिफ़ॉल्ट
  `0`), `bake_weights` (डिफ़ॉल्ट `true`), `max_subgraph_ops` सॉफ्ट सबग्राफ़ सीमा
  (`0` = असीमित), और फ़ॉलबैक पथों की टेस्टिंग के लिए `decline`।

### नेटिव MIL लोअरिंग

`mil.rs` `ios18` को लक्षित करते हुए CoreML MIL `program(1.3)` उत्सर्जित करता है।
हाई-लेवल ऑप्स दो स्पूफ़-प्रूफ़ तंत्रों के ज़रिए सीधे नेटिव MIL ऑप्स में लोअर होते हैं
(कभी भी अविश्वसनीय `CallInfo::name` स्ट्रिंग्स से मैच नहीं किया जाता):

- **सील्ड `svod-ops` मार्कर** (`TypeId` के ज़रिए `CallInfo::semantic_as::<T>()`)
  उन लेआउट-हैवी `Op::Function`s के लिए जिनका प्रिमिटिव फ़ॉलबैक DAG शेप, पैडिंग,
  स्ट्राइड या मास्किंग के अनुसार बदलता है (`LinearOp`, `ConvOp`, `SdpaOp`)।
- **संरचनात्मक `UOpMatcher` टेम्पलेट्स** (`svod_ir::TemplateBuilder` पर बना
  `patterns.rs`) सीधे कच्चे प्रिमिटिव UOp ग्राफ़ पर बीजगणितीय ऑप्स के लिए — जो
  `svod-tensor` आउटपुट और विघटित ONNX सबग्राफ़ दोनों को स्वतः मैच करते हैं।

| मैच किया गया ऑप | तंत्र | MIL लोअरिंग |
|---|---|---|
| `svod_ops::LinearOp` | सील्ड `SemanticOp` | एक्टिवेशन को 2D `[rows, d_in]` में फ़्लैटन करता है और जब वेट/बायस स्थिरांकों में फ़ोल्ड हो जाते हैं तो नेटिव `linear` उत्सर्जित करता है; रनटाइम weights के लिए `matmul(transpose_y = true)` (+ `add`) पर फ़ॉलबैक करता है |
| `svod_ops::ConvOp` | सील्ड `SemanticOp` | कंपाइल-टाइम स्थिर वेट (`BLOBFILE`) के साथ नेटिव `conv`; `K > 15` वाले 1D कनवल्शन को 2D-H (`[N, C, L, 1]` / `[C_out, C_in/g, K, 1]`) में लिफ़्ट करता है क्योंकि ANE क्षैतिज `kW <= 15` तक सीमित है; असममित या बड़ी (`pad >= K` या `pad > 15`) पैडिंग को स्पष्ट `fill(0.0)` + `concat` के बाद `pad_type = "valid"` conv के ज़रिए मटेरियलाइज़ करता है |
| `svod_ops::SdpaOp` | सील्ड `SemanticOp` | नॉन-कॉज़ल होने, Q/K/V में `[B, H]` मेल खाने, और कोई स्थिर मास्क न होने पर 3D `[B*H, Q, D]` नेटिव `scaled_dot_product_attention` उत्सर्जित करता है; कॉज़ल, स्थिर-मास्क्ड, GQA हेड-रिपीटेड, या बैच-ब्रॉडकास्ट अटेंशन के लिए 3D-फ़्लैटन्ड `[B*H, ...]` विघटित `matmul(Q, K^T) * scale + mask -> softmax -> matmul(probs, V)` उत्सर्जित करता है (जिससे स्थिर `BLOBFILE` `attn_mask` को चुपचाप छोड़ देने और 4D `B > 1, H > 1` बैच्ड matmul सीमा जैसी `ANECompiler` की खामियों से बचा जा सके) |
| LayerNorm, RMSNorm | `UOpMatcher` | नेटिव `layer_norm` (वैकल्पिक `gamma`/`beta` सहित) / fp16-सुरक्षित स्केल्ड RMSNorm (`u = x / max(|x|)` ताकि `x^2` और `eps = 1e-6` पर fp16 फ़्लश-टू-ज़ीरो से बचा जा सके) |
| Softmax | `UOpMatcher` | नेटिव `softmax` |
| SiLU, GELU (tanh व सटीक), Sigmoid, Tanh | `UOpMatcher` | नेटिव MIL एक्टिवेशन (`gelu` मैच किए गए UOp सूत्र से `TANH_APPROXIMATION` या `EXACT` चुनता है) |

मानक प्रिमिटिव ऑप्स (`add`, `sub`, `mul`, `real_div`, `maximum`, `pow`, तुलनाएँ,
`select`, `relu`, यूनरी मैथ, `reduce_sum`/`reduce_max`, `reshape`, `transpose`,
`slice_by_index`, `pad`, `concat`, `log_softmax` विघटन, अनरोल्ड डेप्थवाइज़ टैप-कन्व
सम्स, और `Reshape(Shrink(Reshape))` स्ट्राइडेड स्लाइस) भी क्लेम किए गए सबग्राफ़ के भीतर
लोअर होते हैं। एलिमेंटवाइज़ ऑप्स पर स्पष्ट `Op::Expand` रैपर हटा दिए जाते हैं ताकि MIL
`tile` बफ़र मटेरियलाइज़ करने की बजाय नेटिव ब्रॉडकास्टिंग का उपयोग करे।

### वेट बेकिंग और `BLOBFILE` फ़ोल्डिंग

बाहरी बफ़रों को बेक्ड `weight_slots` के रूप में वर्गीकृत किया जाता है जब या तो:

1. बफ़र को `Tensor::mark_immutable()` / `Buffer::mark_immutable()`
   (`GraphPlanContext::is_immutable_buffer`) के ज़रिए स्पष्ट रूप से अपरिवर्तनीय सील किया
   गया हो, या
2. बफ़र किसी सील्ड `LinearOp` / `ConvOp`, `UOpMatcher`-मैच्ड LayerNorm / RMSNorm,
   या अनरोल्ड टैप-कन्व के संरचनात्मक वेट/बायस स्लॉट में हो और सबग्राफ़ में कहीं
   और डायनामिक एक्टिवेशन के रूप में उपयोग न हो रहा हो।

बेक्ड weights पर व्यू चेन्स (`Reshape`, `Permute`, `Shrink`, `Expand`, `Flip`, `Cast`)
कंपाइल के समय `@model_path/weights/weight.bin` (`BLOBFILE`) में 64-बाइट-संरेखित fp16
BlobFile v2 चंक्स में फ़ोल्ड हो जाती हैं, प्रति फ़ोल्ड किए गए टेंसर अधिकतम **128 MiB**
सीमा (`MAX_FOLDED_WEIGHT_BYTES`) तक।

---

## `e5rt` कंपाइलेशन, एक्ज़ीक्यूशन और कैशिंग

### कंपाइलेशन और ऑन-डिस्क कैश

`AneGraphCompiler` `e5rt_e5_compiler_options_set_compute_device_types_mask` को `0x4`
(केवल-ANE) पर सेट करके Espresso `e5rt` के ज़रिए MIL सबग्राफ़ कंपाइल करता है और जब
`e5rt_e5_compiler_options_set_enable_reshape_with_minimal_allocations` एक्सपोर्टेड हो,
तो न्यूनतम-एलोकेशन रीशेप ऑप्टिमाइज़ेशन सक्षम करता है।

आर्टिफ़ैक्ट्स और कंपाइल किए गए E5 बंडल्स प्रोसेस के भीतर और डिस्क पर दोनों जगह कैश होते
हैं, जिनकी key MIL टेक्स्ट और पैक्ड `weight.bin` का 64-अक्षरों वाला SHA-256 हेक्स
डाइजेस्ट होती है:

```text
<cache_root>/<64-char sha256>/
├── .compile.lock               # क्रॉस-प्रोसेस फ़ाइल लॉक
├── bundle_path.txt             # कंपाइल किए गए E5 बंडल का कैश्ड पथ
├── e5_cache/                   # e5rt कंपाइलर बंडल कैश डायरेक्टरी
└── model.mlmodelc/
    ├── model.mil
    └── weights/weight.bin
```

`<cache_root>` पहले `AneCompilerConfig::cache_dir`, अन्यथा `$SVOD_ANE_CACHE_DIR`,
अन्यथा `~/.cache/svod/ane` पर रिज़ॉल्व होता है। एक ही डाइजेस्ट के समवर्ती कंपाइल
प्रोसेस के भीतर (प्रति-डाइजेस्ट सिंगल-फ़्लाइट) और प्रोसेसों के बीच (`.compile.lock`)
सीरियलाइज़ होते हैं, और फ़ाइलें टेम्प-फ़ाइल रीनेम के ज़रिए एटॉमिकली लिखी जाती हैं। वॉर्म
स्टार्ट पर, `bundle_path.txt` सीधे `e5rt_program_library_create` के ज़रिए लोड होता है,
जिससे MIL फ़्रंटएंड कंपाइलर बाईपास हो जाता है; यदि कैश्ड बंडल लोड होने में विफल रहता है,
तो `bundle_path.txt` हटा दिया जाता है और सबग्राफ़ दोबारा कंपाइल किया जाता है।

### एक्ज़ीक्यूशन, स्टेजिंग और स्ट्रीम बैचिंग

- **प्रति-प्लान रीप्ले स्टेट**: `AneCompiledGraph::new_replay_state` एक `AneReplayState`
  बनाता है जो अपने `E5ComputeOp`, `E5IoPort`s, और `SharedE5Stream` रखता है।
  `ExecutionPlan::replicate()` प्रति रेप्लिका एक नया रीप्ले स्टेट बनाता है ताकि समवर्ती
  रेप्लिका कभी म्यूटेबल `e5rt` स्ट्रीम स्टेट साझा न करें।
- **ज़ीरो-कॉपी बनाम स्टेजिंग पोर्ट्स**: एक कॉम्पैक्ट `Float16` बफ़र जिसका बाइट आकार
  `e5rt` के रिपोर्ट किए गए `E5PortLayout` से मेल खाता है, सीधे ज़ीरो-कॉपी `E5IoPort` से
  बाइंड होता है। `Float32`, `Bool`, या 64-बाइट-रो-स्ट्राइडेड पोर्ट्स एक समर्पित स्टेजिंग
  `IOSurface` उपयोग करते हैं; Apple Silicon macOS पर `f32 <-> f16` स्टेजिंग एक तेज़
  रो-वाइज़ स्ट्राइडेड पैकर के साथ इनलाइन AArch64 NEON (`fcvtn`/`fcvtn2` और
  `fcvtl`/`fcvtl2`) उपयोग करती है।
- **स्ट्रीम बैचिंग (`AneStreamExecutor`)**: किसी प्लान में लगातार `AneCompiledGraph`
  ऑप्स एक ही कैश्ड `e5rt_execution_stream` (`SharedE5Stream`) में एनकोड होते हैं। जब
  कोई मध्यवर्ती बफ़र बैच के बाहर नहीं देखा जाता और प्रोड्यूसर व कंज्यूमर पोर्ट्स संगत
  `IOSurface` लेआउट साझा करते हैं, तो डाउनस्ट्रीम इनपुट पोर्ट सीधे प्रोड्यूसर के ऑन-चिप
  स्टेजिंग `IOSurface` से बाइंड हो जाता है, जिससे CPU `f16 <-> f32` राउंड-ट्रिप्स बचते
  हैं।
- **QoS और प्रीवायरिंग**: जब `Espresso.framework` द्वारा एक्सपोर्टेड हों, तो नई स्ट्रीम्स
  स्वतः `e5rt_execution_stream_set_quality_of_service` के ज़रिए
  `QOS_CLASS_USER_INTERACTIVE` (`0x21`) सेट करती हैं और एनकोडिंग के बाद
  `e5rt_execution_stream_prewire_in_use_allocations` कॉल करती हैं।

---

## Environment variables

| Variable | Default | प्रभाव |
|---|---|---|
| `SVOD_DEVICE` | `CPU` | Apple Neural Engine को लक्षित करने के लिए `ANE:0` सेट करें |
| `SVOD_ANE_CACHE_DIR` | `~/.cache/svod/ane` | ऑन-डिस्क MIL आर्टिफ़ैक्ट और कंपाइल किए गए E5 बंडल कैश को रीलोकेट करता है |
| `SVOD_MEMORY_PLANNER` | `arena` | `remap` non-viewable `IOSurface` इंटरमीडिएट्स के लिए सटीक-आकार, सटीक-शेप पूर्ण-बफ़र पुनरुपयोग सक्षम करता है |

---

## Tests और उदाहरण

```bash
# होस्ट-साइड MIL लोअरिंग, वेट पैकिंग, और प्लानर यूनिट टेस्ट्स (Linux और macOS)
cargo test -p svod-ane --lib

# हार्डवेयर इंटीग्रेशन टेस्ट्स और svod-conformance सूट (Apple Silicon macOS)
cargo test -p svod-ane --features hw-tests

# ANE:0 पर ONNX अनुरूपता सूट (Apple Silicon macOS)
cargo test -p svod-ane --features onnx-conformance --test onnx_conformance

# स्वतः पता लगाने वाला वर्कस्पेस हार्डवेयर रनर (अनुपस्थित होने पर विफल करने के लिए --require ane जोड़ें)
scripts/test-hw.sh
scripts/test-hw.sh --require ane --onnx

# ANE:0 पर एंड-टू-एंड मॉडल इन्फ़रेंस
SVOD_DEVICE=ANE:0 cargo run -p svod-examples --release --bin gigaam_infer -- audio.wav
```
