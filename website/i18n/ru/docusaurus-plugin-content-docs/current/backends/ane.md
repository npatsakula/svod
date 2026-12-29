---
sidebar_label: Apple Neural Engine (ANE)
---

# Бэкенд Apple Neural Engine

Svod выполняет статические нейросетевые подграфы на Apple Neural Engine (`ANE:0`)
на macOS с Apple Silicon (`aarch64`). В отличие от CPU- и GPU-бэкендов, `svod-ane` —
это чистый **бэкенд выгрузки графов (graph-offload backend)** без компилятора
SIMT-ядер: планировщик `GraphPlanner`, работающий до этапа rangeify, забирает
максимальные подграфы со статическими формами в узлы `Op::OpaqueGraph`, понижает
их в CoreML MIL (`program(1.3)` / `ios18`) с упакованными весами fp16, а затем
компилирует и выполняет через приватные фреймворки Apple `Espresso.framework`
(`e5rt`) и `IOSurface.framework`.

На этапе сборки ни с какими фреймворками Apple ничего не линкуется.
`CoreFoundation`, `IOKit`, `IOSurface` и `Espresso` загружаются через `dlopen` во
время выполнения с помощью `libloading`, поэтому `backends/svod-ane` компилируется
и запускает свои модульные тесты MIL и планировщика как на Linux, так и на macOS.
Незанятые операции (неподдерживаемые операторы, символьные формы, целочисленные
или f64-операции, либо операции ниже порога FLOP) остаются в графе нетронутыми и
автоматически направляются базовым планировщиком Svod на вспомогательное
устройство `CPU` через явные границы `Op::Copy`.

Код находится в `backends/svod-ane/src/`: `lib.rs` (регистрация и конфигурация),
`ffi.rs` (загружаемый в рантайме FFI для `CoreFoundation` / `IOKit` / `IOSurface` /
`e5rt`), `storage.rs` (`AneSurfaceStorage`, `AneAllocator`, `AneMetrics`),
`planner.rs` (`AneGraphPlanner`), `mil.rs` (генератор MIL `ios18`, упаковщик весов
BlobFile v2, NEON-конвертеры `f32 <-> f16`) и `compiler.rs` (`AneGraphCompiler`,
`AneCompiledGraph`, `AneReplayState`, `AneStreamExecutor`).

---

## Статус

`ANE:0` проверяется на macOS с Apple Silicon (`aarch64`), где через
`hw-tests` / `onnx-conformance` выполняются набор `svod-conformance`, аппаратные
интеграционные тесты ANE и набор соответствия ONNX. Все вычисления MIL выполняются
на Neural Engine в нативном fp16; тензорные буферы `Float32` и `Bool`
поддерживаются на границах графа через промежуточное преобразование (staging).
Экспортируется только устройство с индексом `0` (`ANE:0`).

---

## Обнаружение во время выполнения и регистрация

`svod_ane::has_devices()` проверяет доступность один раз на процесс (`OnceLock`):

1. Проверяет `cfg!(all(target_os = "macos", target_arch = "aarch64"))`.
2. Запрашивает через IOKit (`IOServiceMatching` / `IOServiceGetMatchingService`)
   активный аппаратный сервис ANE (`H1xANELoadBalancer`, `H11ANEIn`,
   `AppleH11ANEInterface` или `AppleH13ANEInterface`).
3. Динамически загружает `CoreFoundation.framework`, `IOSurface.framework` и
   `Espresso.framework` и привязывает все необходимые символы `IOSurface*` и
   `e5rt_*`.

`svod_ane::register()` (или `register_with_config` / `register_with_metrics`)
подключает бэкенд через публичные реестры плагинов Svod:

- `svod_device::register_device_class` регистрирует `"ANE"` с параметрами
  `has_kernel_backend: false`, `use_buffer_pool: true`, поддерживаемыми типами
  хранения `{Float16, Float32, Bool}` и предпочтительным типом вычислений
  `Float16`. Запрос индекса устройства, отличного от `0`, или открытие на хосте
  без ANE возвращает `Error::DeviceUnavailable`.
- `DEVICE_FACTORIES.register_graph_planner("ANE", ...)` регистрирует
  `AneGraphPlanner`, чтобы кэширование расписаний и планирование до rangeify
  могли найти его без открытия аппаратного состояния.
- `DEVICE_FACTORIES.register_factory("ANE", ...)` конструирует
  `Device::without_kernel(spec, allocator).with_graph_planner(...).with_graph_compiler(...)`.

Выбрать устройство можно через `SVOD_DEVICE=ANE:0` или
`DeviceSpec::indexed("ANE", 0)` (`svod_ane::ane_device(0)`).

---

## Хранилище только по дескриптору (handle-only)

`AneSurfaceStorage` оборачивает владеемый `IOSurfaceRef` (`IoSurfaceHandle`,
освобождаемый через `CFRelease` в `Drop`), выделяемый как одномерная
байтово-адресуемая `IOSurface`.

| Свойство | Поведение на `ANE:0` |
|---|---|
| `supports_views()` | `false` — `Buffer::view` возвращает `Error::Unsupported { op: "view" }` |
| `device_address()` | `Err(Error::Unsupported { op: "device_address" })` — плоского виртуального адреса нет |
| `host_mapped()` | `None` — `_copyin` / `_copyout` блокируют поверхность через `IOSurfaceLock` / `IOSurfaceUnlock` под внутренним `RwLock` |
| Копирование между аллокаторами | `supports_foreign_copy_from` / `supports_foreign_copy_to` возвращают `true` для `CPU` и `METAL`; `try_copy_from_foreign` и `try_copy_to_foreign` копируют напрямую между заблокированной `IOSurface` и указателем `HostMapped` смежного хранилища за одно копирование без промежуточного `Vec` |
| Пул и планировщик памяти | `BufferPool` ищет точное совпадение `(spec, size, shape, dtype)`; планировщик памяти пропускает буферы с `!supports_views()` в режиме `PlannerMode::Arena` и допускает переиспользование целого буфера точного размера и формы в режиме `PlannerMode::Remap` |

---

## Планирование графа и понижение в MIL `ios18`

### Разбиение до этапа rangeify

`AneGraphPlanner` запускается в `rangeify_with_map` **до `resolve_calls()`**,
поэтому высокоуровневые семантические узлы `Op::Function` с именами `"svod.*"`
ещё не развёрнуты в низкоуровневые циклы или высокоразмерные im2col-графы.
Планировщик выделяет статические подграфы с плавающей точкой на `ANE:0` в узлы
`Op::Call(Op::OpaqueGraph)` и соблюдает следующие ограничения:

- **Аппаратные границы**: непустые статические формы, ранг ≤ 5 (не считая
  промежуточных внутренних узлов распознанного шагового среза), размер каждой
  оси ≤ 65536, ядро свёртки ≤ 32 / шаг ≤ 16 (покрывает визуальные CNN,
  FireRedVAD с `K=20` и Conformer с `K=31`, но отклоняет DSP-свёртки масштаба
  STFT вроде `K=512, stride=160`).
- **Бюджет входных портов времени выполнения**: не более **64** не запечённых
  входных портов на подграф (`ANE_MAX_SUBGRAPH_INPUTS`); счётчик распространяется
  снизу вверх, чтобы запечённые веса не вызывали лишних разбиений, а глубокие
  сети укладывались в аппаратный лимит поверхностей ANE.
- **Материализация ромбовидных границ**: вычислительные узлы, питающие два или
  более различных нижестоящих региона подграфов, материализуются один раз, чтобы
  избежать повторного вычисления между подграфами.
- **Опциональные настройки планировщика** (`AnePlannerConfig`): порог стоимости
  `min_flops` (по умолчанию `0`), `bake_weights` (по умолчанию `true`), мягкий
  лимит операций на подграф `max_subgraph_ops` (`0` = без ограничений) и
  `decline` для тестирования путей отката.

### Нативное понижение в MIL

`mil.rs` генерирует CoreML MIL `program(1.3)` с целью `ios18`. Высокоуровневые
операции понижаются напрямую в нативные операции MIL через два защищённых от
подмены механизма (без сопоставления по недоверенным строкам `CallInfo::name`):

- **Запечатанные маркеры `svod-ops`** (`CallInfo::semantic_as::<T>()` по `TypeId`)
  для структурно сложных `Op::Function`, примитивный граф отката которых зависит
  от формы, паддинга, шага или маски (`LinearOp`, `ConvOp`, `SdpaOp`).
- **Структурные шаблоны `UOpMatcher`** (`patterns.rs` на базе
  `svod_ir::TemplateBuilder`) для алгебраических операций напрямую по сырому
  примитивному UOp-графу — автоматически распознают как графы `svod-tensor`, так
  и разложенные подграфы ONNX.

| Распознанная операция | Механизм | Понижение в MIL |
|---|---|---|
| `svod_ops::LinearOp` | Запечатанный `SemanticOp` | Вытягивает активации в 2D `[rows, d_in]` и выдаёт нативный `linear`, если веса/смещение сворачиваются в константы; для весов времени выполнения откатывается на `matmul(transpose_y = true)` (+ `add`) |
| `svod_ops::ConvOp` | Запечатанный `SemanticOp` | Нативный `conv` с константными на этапе компиляции весами (`BLOBFILE`); поднимает 1D-свёртки с `K > 15` до 2D-H (`[N, C, L, 1]` / `[C_out, C_in/g, K, 1]`), так как ANE ограничивает горизонтальное ядро `kW <= 15`; материализует асимметричный или большой (`pad >= K` или `pad > 15`) паддинг через явные `fill(0.0)` + `concat`, за которыми следует `conv` с `pad_type = "valid"` |
| `svod_ops::SdpaOp` | Запечатанный `SemanticOp` | Выдаёт 3D `[B*H, Q, D]` нативный `scaled_dot_product_attention`, если внимание не каузальное, `[B, H]` совпадает у Q/K/V и нет константной маски; для каузального внимания, внимания с константной маской, повторением голов GQA или броадкастом по батчу выдаёт разложенный 3D-уплощённый `[B*H, ...]` `matmul(Q, K^T) * scale + mask -> softmax -> matmul(probs, V)` (обходя молчаливый сброс константной `BLOBFILE`-маски `attn_mask` в `ANECompiler` и его ограничение на 4D батчевый matmul при `B > 1, H > 1`) |
| LayerNorm, RMSNorm | `UOpMatcher` | Нативный `layer_norm` (с опциональными `gamma`/`beta`) / безопасный для fp16 масштабированный RMSNorm (`u = x / max(|x|)` для предотвращения сброса в ноль `x^2` и `eps = 1e-6` в fp16) |
| Softmax | `UOpMatcher` | Нативный `softmax` |
| SiLU, GELU (tanh и точный), Sigmoid, Tanh | `UOpMatcher` | Нативные активации MIL (`gelu` выбирает `TANH_APPROXIMATION` или `EXACT` по распознанной формуле UOp) |

Стандартные примитивные операции (`add`, `sub`, `mul`, `real_div`, `maximum`,
`pow`, сравнения, `select`, `relu`, унарная математика,
`reduce_sum`/`reduce_max`, `reshape`, `transpose`, `slice_by_index`, `pad`,
`concat`, разложения `log_softmax`, развёрнутые суммы depthwise tap-свёрток и
шаговые срезы `Reshape(Shrink(Reshape))`) также понижаются внутри захваченных
подграфов. Явные обёртки `Op::Expand` снимаются на поэлементных операциях, чтобы
MIL использовал нативный broadcasting вместо материализации буферов `tile`.

### Запекание весов и свёртка `BLOBFILE`

Внешние буферы классифицируются как запекаемые `weight_slots`, если выполняется
одно из условий:

1. буфер был явно запечатан как неизменяемый через `Tensor::mark_immutable()` /
   `Buffer::mark_immutable()` (`GraphPlanContext::is_immutable_buffer`), или
2. буфер занимает структурный слот весов/смещения в запечатанном `LinearOp` /
   `ConvOp`, распознанном через `UOpMatcher` LayerNorm / RMSNorm или
   развёрнутой tap-свёртке и при этом не потребляется как динамическая активация
   где-либо ещё в подграфе.

Цепочки представлений над запекаемыми весами (`Reshape`, `Permute`, `Shrink`,
`Expand`, `Flip`, `Cast`) сворачиваются на этапе компиляции в выровненные по
64 байтам фрагменты fp16 BlobFile v2 в `@model_path/weights/weight.bin`
(`BLOBFILE`) с ограничением до **128 МиБ** на один свёрнутый тензор
(`MAX_FOLDED_WEIGHT_BYTES`).

---

## Компиляция, выполнение и кэширование `e5rt`

### Компиляция и дисковый кэш

`AneGraphCompiler` компилирует подграфы MIL через Espresso `e5rt` с маской
`e5rt_e5_compiler_options_set_compute_device_types_mask`, равной `0x4` (только
ANE), и включает оптимизацию reshape с минимальными аллокациями, если экспортирован
символ `e5rt_e5_compiler_options_set_enable_reshape_with_minimal_allocations`.

Артефакты и скомпилированные бандлы E5 кэшируются как в памяти процесса, так и
на диске по 64-символьному шестнадцатеричному SHA-256-дайджесту текста MIL и
упакованного `weight.bin`:

```text
<cache_root>/<64-char sha256>/
├── .compile.lock               # cross-process file lock
├── bundle_path.txt             # cached path to compiled E5 bundle
├── e5_cache/                   # e5rt compiler bundle cache directory
└── model.mlmodelc/
    ├── model.mil
    └── weights/weight.bin
```

`<cache_root>` берётся из `AneCompilerConfig::cache_dir`, иначе из
`$SVOD_ANE_CACHE_DIR`, иначе из `~/.cache/svod/ane`. Конкурентная компиляция
одного и того же дайджеста сериализуется внутри процесса (single-flight по
дайджесту) и между процессами (`.compile.lock`), а файлы записываются атомарно
через переименование временного файла. При тёплом старте `bundle_path.txt`
загружается напрямую через `e5rt_program_library_create`, минуя фронтенд-компилятор
MIL; если загрузить кэшированный бандл не удаётся, `bundle_path.txt` удаляется и
подграф перекомпилируется.

### Выполнение, staging и пакетирование потоков

- **Состояние воспроизведения на план**: `AneCompiledGraph::new_replay_state`
  создаёт `AneReplayState` с собственными `E5ComputeOp`, `E5IoPort` и
  `SharedE5Stream`. `ExecutionPlan::replicate()` создаёт свежее состояние
  воспроизведения для каждой реплики, так что параллельные реплики никогда не
  делят изменяемое состояние потока `e5rt`.
- **Zero-copy против staging-портов**: компактный буфер `Float16`, чей размер в
  байтах совпадает с `E5PortLayout` от `e5rt`, привязывается к `E5IoPort`
  напрямую без копирования. Порты `Float32`, `Bool` или с выравниванием строк по
  64 байтам используют выделенную промежуточную `IOSurface`; конвертация
  `f32 <-> f16` на macOS Apple Silicon выполняется через встроенный AArch64 NEON
  (`fcvtn`/`fcvtn2` и `fcvtl`/`fcvtl2`) с быстрым построчным упаковщиком со
  страйдами.
- **Пакетирование потоков (`AneStreamExecutor`)**: идущие подряд операции
  `AneCompiledGraph` в плане кодируются в единый кэшированный
  `e5rt_execution_stream` (`SharedE5Stream`). Когда промежуточный буфер не
  наблюдается вне пакета, а порты производителя и потребителя имеют совместимую
  раскладку `IOSurface`, входной порт потребителя привязывается напрямую к
  on-chip staging-поверхности `IOSurface` производителя, исключая круговые
  преобразования `f16 <-> f32` на CPU.
- **QoS и предварительная привязка памяти**: если соответствующие символы
  экспортированы в `Espresso.framework`, новые потоки автоматически устанавливают
  `QOS_CLASS_USER_INTERACTIVE` (`0x21`) через
  `e5rt_execution_stream_set_quality_of_service` и вызывают
  `e5rt_execution_stream_prewire_in_use_allocations` после кодирования.

---

## Переменные окружения

| Переменная | По умолчанию | Действие |
|---|---|---|
| `SVOD_DEVICE` | `CPU` | Задайте `ANE:0`, чтобы выбрать Apple Neural Engine |
| `SVOD_ANE_CACHE_DIR` | `~/.cache/svod/ane` | Переносит дисковый кэш артефактов MIL и скомпилированных бандлов E5 |
| `SVOD_MEMORY_PLANNER` | `arena` | `remap` включает переиспользование целых буферов точного размера и формы для промежуточных `IOSurface` без поддержки views |

---

## Тесты и примеры

```bash
# Host-side MIL lowering, weight packing, and planner unit tests (Linux and macOS)
cargo test -p svod-ane --lib

# Hardware integration tests and svod-conformance suite (Apple Silicon macOS)
cargo test -p svod-ane --features hw-tests

# ONNX conformance suite on ANE:0 (Apple Silicon macOS)
cargo test -p svod-ane --features onnx-conformance --test onnx_conformance

# Auto-detecting workspace hardware runner (add --require ane to fail if absent)
scripts/test-hw.sh
scripts/test-hw.sh --require ane --onnx

# End-to-end model inference on ANE:0
SVOD_DEVICE=ANE:0 cargo run -p svod-examples --release --bin gigaam_infer -- audio.wav
```
