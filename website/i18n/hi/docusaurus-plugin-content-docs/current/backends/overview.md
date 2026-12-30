---
sidebar_label: अवलोकन
---

# बैकएंड

Svod एक प्लगेबल बैकएंड आर्किटेक्चर के ज़रिए कोर कंपाइलेशन और एक्ज़ीक्यूशन को हार्डवेयर
ड्राइवरों से अलग रखता है। साथ आने वाले सभी पाँच बैकएंड `backends/` के अंतर्गत स्वतंत्र
क्रेट्स में रहते हैं:

| डिवाइस | क्रेट | हार्डवेयर | एक्ज़ीक्यूशन मॉडल | कंपाइल पथ | ग्राफ़ रीप्ले / बैचिंग | स्थिति |
|---|---|---|---|---|---|---|
| [`CPU`](./cpu.md) | `svod-cpu` | x86_64, aarch64, riscv64, loongarch64, ppc64le | कर्नेल (`KernelBackend`) | इन-प्रोसेस `libLLVM` से LLVM IR (अन्यथा `clang -x ir`) या `clang -c` से C; [इन-मेमोरी ELF लोडर](./jit-loader.md) | कोई नहीं (synchronous calls) | प्रोडक्शन |
| [`AMD:N`](./amd/overview.md) | `svod-amd` | CDNA3, RDNA3, RDNA3.5, RDNA4 (Linux, KFD) | कर्नेल (`KernelBackend`) | AMDGPU LLVM IR (`LlvmTargetHooks`) → `clang --target=amdgcn-amd-amdhsa` → ELF कोड ऑब्जेक्ट | AQL कमांड स्ट्रीम (PM4 ऑप्ट-इन) | प्रोडक्शन |
| [`CUDA:N`](./cuda/overview.md) | `svod-cuda` | NVIDIA, ड्राइवर CUDA 12.0+ | कर्नेल (`KernelBackend`) | NVPTX LLVM IR (`LlvmTargetHooks`) → `clang` → PTX → `ptxas` या ड्राइवर JIT | CUDA graphs | प्रोडक्शन |
| [`METAL:N`](./metal.md) | `svod-metal` | Apple GPU | कर्नेल (`KernelBackend`) | MSL (`CDialectHooks`) → इन-प्रोसेस `MTLCodeGenService` → metallib | indirect command buffers | Apple9 / macOS 26 पर सत्यापित |
| [`ANE:0`](./ane.md) | `svod-ane` | Apple Neural Engine (Apple Silicon macOS) | ग्राफ़ ऑफ़लोड (`GraphPlanner` + `GraphCompiler`, साथी CPU फ़ॉलबैक) | CoreML MIL `ios18` + `BLOBFILE` weights → Espresso `e5rt` (`mask = 0x4`) | `e5rt_execution_stream` बैचिंग (`GraphStreamExecutor`) | Apple Silicon macOS पर सत्यापित |

कोर क्रेट्स (`svod-dtype`, `svod-ir`, `svod-schedule`, `svod-codegen`,
`svod-device`, `svod-runtime`) में कोई वेंडर बैकएंड कोड नहीं है।
`svod-tensor --no-default-features` को कंपाइल करना पूरी तरह बैकएंड-मुक्त है (इसका डिफ़ॉल्ट
`cpu` फ़ीचर `svod-cpu` को लिंक करता है)। हर SIMT बैकएंड के कंपाइल किए गए कर्नेल ऑब्जेक्ट्स
एक ही ऑन-डिस्क ऑब्जेक्ट कैश साझा करते हैं, जिसकी key सोर्स और `CompilerIdentity` होती है
([CPU पेज](./cpu.md)); `svod-ane` कंपाइल किए गए E5 बंडलों को अपनी content-addressed
डायरेक्टरी में कैश करता है।

---

## ओपन `DeviceId` / `DeviceSpec` और डिवाइस चुनना

डिवाइस पहचान (`crates/dtype/src/device_id.rs`) एक बंद enum की बजाय एक ओपन, interned `DeviceId`
(जिसका उपनाम `DeviceSpec` है) है, इसलिए out-of-tree बैकएंड `svod-dtype` को संपादित किए
बिना नए डिवाइस परिवार जोड़ सकते हैं:

- बिल्ट-इन सुविधा कंस्ट्रक्टर: `DeviceSpec::cpu()`, `DeviceSpec::metal(0)`,
  `DeviceSpec::cuda(0)`, `DeviceSpec::amd(0)`, `DeviceSpec::disk(path)`,
  `DeviceSpec::webgpu()`।
- किसी भी बैकएंड के लिए सामान्य कंस्ट्रक्टर: `DeviceSpec::indexed("ANE", 0)`,
  `DeviceSpec::singleton("ASCEND")`, `DeviceSpec::named("MYNPU", "Core/A")`।

`SVOD_DEVICE` प्रोसेस का डिफ़ॉल्ट डिवाइस चुनता है, जिसे `svod-device` में पंजीकृत
`DeviceClass`es के विरुद्ध case-insensitive रूप से `NAME[:N]` के तौर पर पार्स किया जाता है:

| वर्तनी | कैनोनिकल `DeviceSpec` |
|---|---|
| `CPU`, `CPU:0` | `DeviceSpec::cpu()` |
| `AMD[:N]`, `HIP[:N]` | `DeviceSpec::amd(N)` |
| `CUDA[:N]`, `GPU[:N]` | `DeviceSpec::cuda(N)` |
| `METAL[:N]` | `DeviceSpec::metal(N)` |
| `ANE[:0]` | `DeviceSpec::indexed("ANE", 0)` |
| `DISK:<path>` | `DeviceSpec::disk(path)` (रीड-ओनली mmap; कर्नेल नहीं चला सकता) |

अकेला `NAME` डिफ़ॉल्ट रूप से इंडेक्स `0` लेता है। पूरी प्राथमिकता क्रम यह है:
`with_default_device` स्कोप, फिर thread-local `set_default_device`, फिर `SVOD_DEVICE`
(प्रति प्रोसेस एक बार पढ़ा जाता है; अज्ञात या ग़लत मान चुपचाप फ़ॉलबैक करने की बजाय स्पष्ट रूप
से विफल होते हैं), फिर `platform_default()` (डिफ़ॉल्ट रूप से **`CPU`**, जिसे पहले रीड से
पहले `set_platform_default` से बदला जा सकता है)। हार्डवेयर आर्किटेक्चर (जैसे `sm_89`,
`gfx1201`, `Apple9`) खोले गए डिवाइस का गुण है, कभी `DeviceSpec` का हिस्सा नहीं होता।

---

## पंजीकरण और रनटाइम हार्डवेयर पहचान

हर बैकएंड क्रेट हर होस्ट पर कंपाइल होता है (`svod-metal`, `svod-cuda`, और `svod-ane`
रनटाइम पर `libloading` के ज़रिए सिस्टम लाइब्रेरियाँ बाइंड करते हैं; `svod-amd` की KFD
बाइंडिंग्स `cfg(unix)` हैं)। हर क्रेट एक idempotent `register()` प्रवेश बिंदु देता है
(जिसे एप्लिकेशन, टेस्ट या `svod_examples::init()` कॉल करते हैं):

1. `svod_device::register_device_class` के ज़रिए अपना [`DeviceClass`](https://github.com/npatsakula/svod/blob/main/crates/device/src/registry.rs)
   पंजीकृत करता है (कैनोनिकल नाम, उपनाम, `max_buffers`, एलोकेटर फ़ैक्टरी,
   `use_buffer_pool`, `has_kernel_backend`, और स्टोरेज/कंप्यूट dtype हुक्स)।
2. अपने side-effect-free, memoized `has_devices()` प्रोब को कॉल करता है; यदि हार्डवेयर
   मौजूद है, तो `DEVICE_FACTORIES.register_factory` के साथ एक `DeviceFactory` पंजीकृत
   करता है।
3. SIMT बैकएंड्स के लिए एक device-disabled `CodegenFactory` (और स्पॉन की गई BEAM
   वर्कर प्रोसेसों के लिए `unsafe fn register_worker_init_symbol`) पंजीकृत करता है, या
   ग्राफ़-ऑफ़लोड बैकएंड्स के लिए `DEVICE_FACTORIES.register_graph_planner` के ज़रिए एक
   pre-rangeify `GraphPlanner` पंजीकृत करता है।

`svod-device` केवल होस्ट-न्यूट्रल `CPU` और `DISK` क्लासेस (तथा `WEBGPU` प्लेसहोल्डर)
शामिल करता है। अनुपलब्ध या अपंजीकृत डिवाइस खोलना `UnsupportedDevice` या
`DeviceUnavailable` के साथ विफल होता है।

---

## क्षमता-आधारित `Storage` और `Allocator`

हर एलोकेटर एक क्षमता-आधारित `Box<dyn Storage>` (`crates/device/src/allocator.rs`) लौटाता है
जो वैकल्पिक हार्डवेयर क्षमताएँ उजागर करता है:

| क्षमता | मेथड | भूमिका |
|---|---|---|
| रैखिक पता | `Storage::device_address(offset) -> Result<u64>` | `&[u64]` कर्नेल ABI में पास किया जाने वाला फ़्लैट डिवाइस/होस्ट वर्चुअल पता। केवल-हैंडल स्टोरेज (जैसे ANE `IOSurface`) `Err(Error::Unsupported { op: "device_address" })` लौटाता है |
| सब-बफ़र व्यू | `Storage::supports_views() -> bool` | क्या `Buffer::view` और TLSF एरीना पैकिंग वैध हैं (नॉन-ऑफ़सेटेबल हैंडल्स के लिए `false`) |
| होस्ट मैपिंग | `Storage::host_mapped() -> Option<&dyn HostMapped>` | CPU, mmap, Metal shared, CUDA managed/pinned, और BAR-mapped बफ़रों के लिए ज़ीरो-कॉपी होस्ट रीड/राइट (`host_read_ptr`, `host_write_ptr`, `finish_host_write`) |
| पूल लाइफ़साइकल | `fence_reuse`, `try_zero_in_place`, `record_completion` | टियरडाउन `Drop` में होता है; `BufferPool` `SVOD_POOL_BUDGET_MB` (डिफ़ॉल्ट 1 GiB) के अंतर्गत मुक्त किए गए स्टोरेज को रीसाइकल करता है, और `!supports_views()` होने पर सटीक `(spec, size, shape, dtype)` मिलाता है |
| बाहरी रैपिंग | `Buffer::from_storage` | बाहर से आवंटित स्टोरेज (`IOSurface`, DMA-BUF, आदि) की ज़ीरो-कॉपी रैपिंग |
| अपरिवर्तनीयता | `Buffer::mark_immutable` / `Tensor::mark_immutable` | एकतरफ़ा सील जो होस्ट राइट्स को अस्वीकार करती है और `GraphPlanner`s को स्थिर weights का संकेत देती है |
| पीयर/यूनिफ़ाइड कॉपी | `Allocator::supports_foreign_copy_{from,to}`, `try_copy_{from,to}_foreign` | बिना स्टेजिंग `Vec` के सिंगल-कॉपी क्रॉस-एलोकेटर ट्रांसफ़र (जैसे `IOSurface <-> CPU/Metal`) |

---

## संयोज्य `Device` आर्किटेक्चर

एक `Device` (`crates/device/src/device.rs`) एक `Allocator` को वैकल्पिक कर्नेल-स्तर और/या
ग्राफ़-स्तर एक्ज़ीक्यूशन क्षमताओं के साथ जोड़ता है:

```rust
pub struct Device {
    pub device: DeviceSpec,
    pub allocator: Arc<dyn Allocator>,
    pub kernel: Option<KernelBackend>,
    pub graph_planner: Option<Arc<dyn GraphPlanner>>,
    pub graph_compiler: Option<Arc<dyn GraphCompiler>>,
}
```

यह एक ही इंटरफ़ेस के पीछे तीन एक्सेलेरेटर आकारों का समर्थन करता है:

- **SIMT / वेक्टर डिवाइस** (`CPU`, `AMD`, `CUDA`, `METAL`): `kernel: Some(KernelBackend)`।
- **हाइब्रिड डिवाइस**: `kernel: Some(KernelBackend)` साथ में `graph_planner` / `graph_compiler`।
- **केवल-ग्राफ़ NPU** (`ANE`): `kernel: None` (`Device::without_kernel`) साथ में `graph_planner` और `graph_compiler`। जब `DeviceClass::has_kernel_backend == false` हो, तो Svod का कोर शेड्यूलर किसी भी अनक्लेम्ड ऑप को स्पष्ट `Op::Copy` सीमाओं के साथ स्वतः `companion_device` पर रूट कर देता है।

### कर्नेल एक्ज़ीक्यूशन (`KernelBackend`)

| घटक | भूमिका |
|---|---|
| `Renderer` | कर्नेल UOp AST को `ProgramSpec` (सोर्स, एंट्री, ABI, लॉन्च साइज़) में लोअर करता है और `supported_ops`, `decompositor`, `extra_matcher`, `target_arch`, और `optimizer_spec() -> Option<OptimizerSpec>` रिपोर्ट करता है |
| `Compiler` | `ProgramSpec` → `CompiledSpec` बाइट्स कंपाइल करता है; `cache_key` (`CompilerIdentity`) ऑब्जेक्ट कैश की key है |
| `RuntimeFactory` | इसकी सिमैंटिक स्टेज पहचान सत्यापित करने के बाद `CompiledSpec` को `Box<dyn Program>` में लोड करता है |
| `Program` | `&[u64]` बफ़र पतों और `&[i64]` स्केलर vars के साथ कर्नेल चलाता है (`execute`, `execute_timed`, `owns_storage`, `new_exec_context`, `resource_usage`) |
| `PlanContext` | एसिंक क्यूज़, कंप्लीशन टोकन, टाइमस्टैम्प, PMC/SQTT प्रोफ़ाइलिंग, और नेटिव लिंक्ड रीप्ले के लिए प्रति-प्लान स्टेट |
| `GraphFactory` / `Graph` | स्टैटिक कर्नेल चेन का वैकल्पिक कैप्चर/रीप्ले (CUDA Graphs, AMD AQL/PM4, Metal ICBs) |

### ग्राफ़ ऑफ़लोड (`crates/device/src/graph_offload.rs`)

| ट्रेट | चरण | भूमिका |
|---|---|---|
| `GraphPlanner` | Pre-rangeify (`resolve_calls()` से पहले) | संरचनात्मक ग्राफ़ की जाँच करता है (जिसमें सिमैंटिक `"svod.*"` `Op::Function`s अक्षुण्ण रहते हैं) और योग्य सबग्राफ़ को ट्रांज़ैक्शनली `Op::Call(Op::OpaqueGraph)` में क्लेम करता है |
| `GraphCompiler` / `GraphCompileSession` | प्लान तैयारी | प्रत्येक `Op::OpaqueGraph` को ठोस बफ़रों (`input_slots`, `weight_slots`, `output_slots`) के साथ `Arc<dyn CompiledGraph>` में कंपाइल करता है; सेशन `finish()` मल्टी-ग्राफ़ वेट पैकिंग का समर्थन करता है |
| `CompiledGraph` / `GraphReplayState` | एक्ज़ीक्यूशन | टाइप्ड `&[&Buffer]` हैंडल्स के विरुद्ध चलता है (कभी रॉ `&[u64]` नहीं), जिसमें प्रति-रेप्लिका म्यूटेबल रीप्ले स्टेट `ExecutionPlan::replicate()` में फिर से बनाई जाती है |
| `GraphStreamExecutor` | एक्ज़ीक्यूशन | वैकल्पिक प्रति-प्लान बैचर जो एक ही डिवाइस के लगातार `CompiledGraph` रनों को एक हार्डवेयर स्ट्रीम पर सबमिट करता है |

### ओपन एक्सटेंशन हुक्स

बैकएंड कोर क्रेट्स में बदलाव किए बिना साझा कंपाइलर इन्फ़्रास्ट्रक्चर से जुड़ते हैं:

- **`OptimizerSpec` और `OptimizerProfile`** (`crates/device/src/device.rs`): प्योर-डेटा
  टारगेट स्पेसिफ़िकेशन (वेव साइज़, वेक्टर एक्सेस चौड़ाई, टेंसर-कोर शेप्स,
  लोकल/शेयर्ड सीमाएँ, टाइल नीति, BEAM पैरेलल कंपाइल फ़्लैग) जो
  `Renderer::optimizer_spec()` से लौटता है।
- **`CDialectHooks`** (`crates/codegen/src/c/dialect.rs`): `CRenderer::with_hooks` के
  ज़रिए `CRenderer` को विशेषीकृत करता है (`svod-metal` इसे MSL के लिए उपयोग करता है)।
- **`LlvmTargetHooks`** (`crates/codegen/src/llvm/common/target.rs`):
  `LlvmTextRenderer::with_hooks` के ज़रिए `LlvmTextRenderer` को विशेषीकृत करता है
  (`svod-amd` और `svod-cuda` द्वारा उपयोग किया जाता है)।
- **`CodegenFactory` और `unsafe fn register_worker_init_symbol`**
  (`crates/runtime/src/device_registry.rs`): स्पॉन की गई BEAM वर्कर प्रोसेसों को `main()` से
  पहले `dlsym` के ज़रिए बैकएंड पंजीकृत करने और हार्डवेयर कॉन्टेक्स्ट खोले बिना कैंडिडेट्स
  कंपाइल करने देता है।

---

## अनुरूपता और हार्डवेयर टेस्टिंग

`svod-conformance` (`crates/conformance/`) एक क्षमता-संचालित टेस्ट हार्नेस (`libtest-mimic`)
प्रदान करता है जिसे हर इन-ट्री और आउट-ऑफ़-ट्री बैकएंड साझा करता है। बैकएंड
`ConformanceTarget` लागू करता है जो `BackendCapabilities` (समर्थित `DTypeSet`,
`FeatureFlags`, संख्यात्मक सहनशीलताएँ, और स्पष्ट `unsupported_cases`) लौटाता है और
`harness = false` इंटीग्रेशन टेस्ट्स उजागर करता है:

- `svod_conformance::run(target)` — टेंसर, रिडक्शन, मूवमेंट, फ़्यूज़न, प्रोफ़ाइलिंग,
  रेप्लिकेशन, और बैकएंड-कॉन्ट्रैक्ट केस (हार्डवेयर क्रेट्स पर `--features hw-tests`)।
- `svod_conformance::run_onnx(target)` — पूर्ण ONNX `light/` और `node/` अनुरूपता
  (`--features onnx-conformance`, `svod-conformance/onnx` और `svod_onnx::conformance`
  द्वारा समर्थित)।

```bash
# इस होस्ट पर उपलब्ध सभी बैकएंड्स का स्वतः पता लगाएँ और टेस्ट करें
scripts/test-hw.sh
scripts/test-hw.sh --list
scripts/test-hw.sh --onnx --require metal --require ane

# किसी एक बैकएंड को सीधे चलाएँ
cargo test -p svod-cpu --lib --test conformance
cargo test -p svod-metal --features hw-tests --lib --test conformance --test metal_hardware
cargo test -p svod-ane --features onnx-conformance --test onnx_conformance
```

---

## नया बैकएंड जोड़ना

`svod-dtype`, `svod-ir`, `svod-device`, और `svod-runtime` (तथा SIMT बैकएंड्स के लिए
`svod-codegen`) पर निर्भर एक स्वतंत्र क्रेट बनाएँ।

### SIMT / कर्नेल बैकएंड

1. **स्टोरेज और एलोकेटर**: `Storage` (`device_address` और वैकल्पिक `HostMapped` के
   साथ) व `Allocator` लागू करें; `svod_device::register_device_class` के ज़रिए एक
   `DeviceClass` (`has_kernel_backend: true`) पंजीकृत करें।
2. **रेंडरर**: `CDialectHooks` या `LlvmTargetHooks` (या एक कस्टम
   `svod_device::device::Renderer`) लागू करें और वेव साइज़, सीमाएँ व टेंसर कोर बताने वाला
   `OptimizerSpec` लौटाएँ।
3. **कंपाइलर और लोडर**: `Compiler` (`CompilerIdentity` कैश key और `ObjectCache` के
   साथ) तथा `Box<dyn Program>` लौटाने वाली `RuntimeFactory` (वैकल्पिक रूप से
   `PlanContext` और `GraphFactory`) लागू करें।
4. **पंजीकरण**: `has_devices()` और `register()` उजागर करें, जो डिवाइस फ़ैक्टरी
   (`has_devices()` पर गेटेड), `CodegenFactory`, और BEAM के लिए
   `register_worker_init_symbol` पंजीकृत करे।
5. **अनुरूपता**: `tests/conformance.rs` और `tests/onnx_conformance.rs` को
   `svod-conformance` से जोड़ें।

### ग्राफ़-ऑफ़लोड बैकएंड (NPU / एक्सेलेरेटर)

1. **स्टोरेज और एलोकेटर**: `Storage` (केवल-हैंडल मेमोरी के लिए
   `supports_views() -> false` सेट करते हुए) व `Allocator` (वैकल्पिक डायरेक्ट फ़ॉरेन
   कॉपीज़ के साथ) लागू करें; यदि अनक्लेम्ड ऑप्स को साथी CPU पर फ़ॉलबैक करना है तो
   `has_kernel_backend: false` के साथ `DeviceClass` पंजीकृत करें।
2. **प्लानर**: `GraphPlanContext::new_output_buffer` और `wrap_output` का उपयोग करके
   स्टैटिक सबग्राफ़ (और किसी भी समर्थित `"svod.*"` सिमैंटिक `Op::Function`s) को
   `Op::Call(Op::OpaqueGraph)` में क्लेम करने के लिए `GraphPlanner` लागू करें।
3. **कंपाइलर और रनटाइम**: `GraphCompiler`, `GraphCompileSession`, `CompiledGraph`
   (प्रति-रेप्लिका `GraphReplayState` के साथ), और स्ट्रीम बैचिंग के लिए वैकल्पिक रूप से
   `GraphStreamExecutor` लागू करें।
4. **पंजीकरण**: `has_devices()` और `register()` उजागर करें, जो `DeviceClass`,
   `DEVICE_FACTORIES.register_graph_planner`, और `Device::without_kernel(...)` फ़ैक्टरी
   (या हाइब्रिड एक्सेलेरेटर के लिए `Device::new(...)`) पंजीकृत करे।
5. **अनुरूपता**: `ConformanceTarget` (उपयुक्त `FeatureFlags::COMPANION_FALLBACK` /
   `BAKED_WEIGHTS` के साथ) लागू करें और `svod-conformance` + ONNX अनुरूपता चलाएँ।
