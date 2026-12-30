---
sidebar_label: Обзор
---

# Бэкенды

Svod отделяет базовую компиляцию и выполнение от аппаратных драйверов с помощью
подключаемой (pluggable) архитектуры бэкендов. Все пять поставляемых бэкендов
живут в независимых крейтах в `backends/`:

| Устройство | Крейт | Железо | Модель выполнения | Путь компиляции | Воспроизведение графа / пакетирование | Статус |
|---|---|---|---|---|---|---|
| [`CPU`](./cpu.md) | `svod-cpu` | x86_64, aarch64, riscv64, loongarch64, ppc64le | Ядра (`KernelBackend`) | LLVM IR через `libLLVM` в процессе (иначе `clang -x ir`) или C через `clang -c`; [ELF-загрузчик в памяти](./jit-loader.md) | нет (синхронные вызовы) | в эксплуатации |
| [`AMD:N`](./amd/overview.md) | `svod-amd` | CDNA3, RDNA3, RDNA3.5, RDNA4 (Linux, KFD) | Ядра (`KernelBackend`) | AMDGPU LLVM IR (`LlvmTargetHooks`) → `clang --target=amdgcn-amd-amdhsa` → ELF code object | командный поток AQL (PM4 по запросу) | в эксплуатации |
| [`CUDA:N`](./cuda/overview.md) | `svod-cuda` | NVIDIA, драйвер CUDA 12.0+ | Ядра (`KernelBackend`) | NVPTX LLVM IR (`LlvmTargetHooks`) → `clang` → PTX → `ptxas` или JIT драйвера | CUDA-графы | в эксплуатации |
| [`METAL:N`](./metal.md) | `svod-metal` | GPU Apple | Ядра (`KernelBackend`) | MSL (`CDialectHooks`) → `MTLCodeGenService` в процессе → metallib | indirect command buffers | проверен на Apple9 / macOS 26 |
| [`ANE:0`](./ane.md) | `svod-ane` | Apple Neural Engine (macOS Apple Silicon) | Выгрузка графа (`GraphPlanner` + `GraphCompiler`, откат на вспомогательный CPU) | CoreML MIL `ios18` + веса `BLOBFILE` → Espresso `e5rt` (`mask = 0x4`) | пакетирование `e5rt_execution_stream` (`GraphStreamExecutor`) | проверен на macOS Apple Silicon |

Базовые крейты (`svod-dtype`, `svod-ir`, `svod-schedule`, `svod-codegen`,
`svod-device`, `svod-runtime`) не содержат вендорского кода бэкендов. Сборка
`svod-tensor --no-default-features` полностью свободна от бэкендов (фича `cpu`
по умолчанию подключает `svod-cpu`). Скомпилированные объекты ядер всех
SIMT-бэкендов используют один общий дисковый кэш с ключом из исходника и
`CompilerIdentity` ([страница CPU](./cpu.md)); `svod-ane` кэширует
скомпилированные бандлы E5 в собственном каталоге с контентной адресацией.

---

## Открытый `DeviceId` / `DeviceSpec` и выбор устройства

Идентификатор устройства (`crates/dtype/src/device_id.rs`) — это открытый интернируемый
`DeviceId` (с псевдонимом `DeviceSpec`), а не закрытое перечисление, поэтому
внешние бэкенды вводят новые семейства устройств без редактирования `svod-dtype`:

- Встроенные удобные конструкторы: `DeviceSpec::cpu()`, `DeviceSpec::metal(0)`,
  `DeviceSpec::cuda(0)`, `DeviceSpec::amd(0)`, `DeviceSpec::disk(path)`,
  `DeviceSpec::webgpu()`.
- Универсальные конструкторы для любого бэкенда: `DeviceSpec::indexed("ANE", 0)`,
  `DeviceSpec::singleton("ASCEND")`, `DeviceSpec::named("MYNPU", "Core/A")`.

`SVOD_DEVICE` выбирает устройство по умолчанию для процесса и разбирается без
учёта регистра как `NAME[:N]` по зарегистрированным `DeviceClass` в
`svod-device`:

| Написание | Канонический `DeviceSpec` |
|---|---|
| `CPU`, `CPU:0` | `DeviceSpec::cpu()` |
| `AMD[:N]`, `HIP[:N]` | `DeviceSpec::amd(N)` |
| `CUDA[:N]`, `GPU[:N]` | `DeviceSpec::cuda(N)` |
| `METAL[:N]` | `DeviceSpec::metal(N)` |
| `ANE[:0]` | `DeviceSpec::indexed("ANE", 0)` |
| `DISK:<path>` | `DeviceSpec::disk(path)` (read-only mmap; не умеет запускать ядра) |

`NAME` без индекса соответствует `0`. Полный порядок приоритета: область
`with_default_device`, затем thread-local `set_default_device`, затем
`SVOD_DEVICE` (читается один раз за процесс; неизвестные или некорректные
значения приводят к явной ошибке вместо молчаливого отката), затем
`platform_default()` (по умолчанию **`CPU`**, можно переопределить до первого
чтения через `set_platform_default`). Аппаратная архитектура (например, `sm_89`,
`gfx1201`, `Apple9`) — это свойство открытого устройства и никогда не входит в
`DeviceSpec`.

---

## Регистрация и обнаружение железа во время выполнения

Каждый крейт бэкенда компилируется на любом хосте (`svod-metal`, `svod-cuda` и
`svod-ane` привязывают системные библиотеки во время выполнения через
`libloading`; привязки KFD в `svod-amd` помечены `cfg(unix)`). Каждый крейт
предоставляет идемпотентную точку входа `register()` (вызываемую приложениями,
тестами или `svod_examples::init()`):

1. Регистрирует свой [`DeviceClass`](https://github.com/npatsakula/svod/blob/main/crates/device/src/registry.rs)
   через `svod_device::register_device_class` (каноническое имя, псевдонимы,
   `max_buffers`, фабрика аллокатора, `use_buffer_pool`, `has_kernel_backend` и
   хуки типов хранения/вычислений).
2. Вызывает мемоизированную пробу `has_devices()` без побочных эффектов; если
   оборудование присутствует, регистрирует `DeviceFactory` через
   `DEVICE_FACTORIES.register_factory`.
3. Для SIMT-бэкендов регистрирует `CodegenFactory`, работающую без открытия
   устройства (и `unsafe fn register_worker_init_symbol` для порождаемых
   воркеров BEAM), а для бэкендов выгрузки графов — планировщик `GraphPlanner`
   до rangeify через `DEVICE_FACTORIES.register_graph_planner`.

`svod-device` поставляет только хост-нейтральные классы `CPU` и `DISK` (плюс
заглушку `WEBGPU`). Попытка открыть недоступное или незарегистрированное
устройство завершается ошибкой `UnsupportedDevice` или `DeviceUnavailable`.

---

## `Storage` и `Allocator` на основе возможностей

Каждый аллокатор возвращает `Box<dyn Storage>` на основе возможностей
(`crates/device/src/allocator.rs`), предоставляющий опциональные аппаратные функции:

| Возможность | Метод | Роль |
|---|---|---|
| Линейный адрес | `Storage::device_address(offset) -> Result<u64>` | Плоский виртуальный адрес устройства или хоста, передаваемый в ABI ядер `&[u64]`. Хранилище только по дескриптору (например, `IOSurface` в ANE) возвращает `Err(Error::Unsupported { op: "device_address" })` |
| Под-представления буфера | `Storage::supports_views() -> bool` | Допустимы ли `Buffer::view` и упаковка в TLSF-арену (`false` для дескрипторов без смещения) |
| Отображение на хост | `Storage::host_mapped() -> Option<&dyn HostMapped>` | Чтение и запись на хосте без копирования (`host_read_ptr`, `host_write_ptr`, `finish_host_write`) для CPU, mmap, Metal shared, CUDA managed/pinned и буферов с BAR-отображением |
| Жизненный цикл пула | `fence_reuse`, `try_zero_in_place`, `record_completion` | Освобождение живёт в `Drop`; `BufferPool` переиспользует освобождённые хранилища в рамках `SVOD_POOL_BUDGET_MB` (по умолчанию 1 ГиБ), требуя точного совпадения `(spec, size, shape, dtype)` при `!supports_views()` |
| Обёртка внешнего хранилища | `Buffer::from_storage` | Обёртывание без копирования внешне выделенного хранилища (`IOSurface`, DMA-BUF и т. д.) |
| Неизменяемость | `Buffer::mark_immutable` / `Tensor::mark_immutable` | Односторонняя блокировка, запрещающая запись с хоста и сигнализирующая `GraphPlanner` о константных весах |
| Прямое / унифицированное копирование | `Allocator::supports_foreign_copy_{from,to}`, `try_copy_{from,to}_foreign` | Передача между аллокаторами за одно копирование (например, `IOSurface <-> CPU/Metal`) без промежуточного `Vec` |

---

## Компонуемая архитектура `Device`

`Device` (`crates/device/src/device.rs`) объединяет `Allocator` с опциональными
возможностями выполнения на уровне ядер и/или графов:

```rust
pub struct Device {
    pub device: DeviceSpec,
    pub allocator: Arc<dyn Allocator>,
    pub kernel: Option<KernelBackend>,
    pub graph_planner: Option<Arc<dyn GraphPlanner>>,
    pub graph_compiler: Option<Arc<dyn GraphCompiler>>,
}
```

За одним интерфейсом поддерживаются три вида ускорителей:

- **SIMT- и векторные устройства** (`CPU`, `AMD`, `CUDA`, `METAL`): `kernel: Some(KernelBackend)`.
- **Гибридные устройства**: `kernel: Some(KernelBackend)` плюс `graph_planner` / `graph_compiler`.
- **Графовые NPU** (`ANE`): `kernel: None` (`Device::without_kernel`) плюс `graph_planner` и `graph_compiler`. Когда `DeviceClass::has_kernel_backend == false`, базовый планировщик Svod автоматически маршрутизирует незанятые операции на `companion_device` с явными границами `Op::Copy`.

### Выполнение ядер (`KernelBackend`)

| Компонент | Роль |
|---|---|
| `Renderer` | Понижает AST ядра UOp в `ProgramSpec` (исходник, точка входа, ABI, размеры запуска) и предоставляет `supported_ops`, `decompositor`, `extra_matcher`, `target_arch` и `optimizer_spec() -> Option<OptimizerSpec>` |
| `Compiler` | Компилирует `ProgramSpec` → байты `CompiledSpec`; `cache_key` (`CompilerIdentity`) ключует кэш объектов |
| `RuntimeFactory` | Загружает `CompiledSpec` в `Box<dyn Program>` после проверки его семантической идентичности стадии |
| `Program` | Выполняет ядро с адресами буферов `&[u64]` и скалярными переменными `&[i64]` (`execute`, `execute_timed`, `owns_storage`, `new_exec_context`, `resource_usage`) |
| `PlanContext` | Состояние плана для асинхронных очередей, токенов завершения, временных меток, профилирования PMC/SQTT и нативного связанного воспроизведения |
| `GraphFactory` / `Graph` | Опциональный захват и воспроизведение статических цепочек ядер (CUDA Graphs, AMD AQL/PM4, Metal ICB) |

### Выгрузка графов (`crates/device/src/graph_offload.rs`)

| Трейт | Этап | Роль |
|---|---|---|
| `GraphPlanner` | До rangeify (до `resolve_calls()`) | Анализирует структурный граф (с нетронутыми семантическими `Op::Function` вида `"svod.*"`) и транзакционно забирает подходящие подграфы в `Op::Call(Op::OpaqueGraph)` |
| `GraphCompiler` / `GraphCompileSession` | Подготовка плана | Компилирует каждый `Op::OpaqueGraph` с конкретными буферами (`input_slots`, `weight_slots`, `output_slots`) в `Arc<dyn CompiledGraph>`; метод сессии `finish()` поддерживает упаковку весов для нескольких графов |
| `CompiledGraph` / `GraphReplayState` | Выполнение | Работает с типизированными дескрипторами `&[&Buffer]` (никогда не сырые `&[u64]`) и пересоздаваемым для каждой реплики изменяемым состоянием воспроизведения в `ExecutionPlan::replicate()` |
| `GraphStreamExecutor` | Выполнение | Опциональный пакетировщик на план, отправляющий смежные запуски `CompiledGraph` на одном устройстве в единый аппаратный поток |

### Открытые точки расширения

Бэкенды подключаются к общей инфраструктуре компилятора без изменений в базовых
крейтах:

- **`OptimizerSpec` и `OptimizerProfile`** (`crates/device/src/device.rs`): чистая
  спецификация данных таргета (размер волны, ширина векторного доступа, формы
  тензорных ядер, лимиты local/shared, политика тайлинга, флаг параллельной
  компиляции BEAM), возвращаемая из `Renderer::optimizer_spec()`.
- **`CDialectHooks`** (`crates/codegen/src/c/dialect.rs`): специализирует `CRenderer`
  через `CRenderer::with_hooks` (используется в `svod-metal` для MSL).
- **`LlvmTargetHooks`** (`crates/codegen/src/llvm/common/target.rs`): специализирует
  `LlvmTextRenderer` через `LlvmTextRenderer::with_hooks` (используется в
  `svod-amd` и `svod-cuda`).
- **`CodegenFactory` и `unsafe fn register_worker_init_symbol`**
  (`crates/runtime/src/device_registry.rs`): позволяют порождённым воркерам BEAM
  регистрировать бэкенд через `dlsym` до `main()` и компилировать кандидатов без
  открытия аппаратных контекстов.

---

## Тестирование соответствия и аппаратные тесты

`svod-conformance` (`crates/conformance/`) предоставляет общий тест-раннер, управляемый
возможностями бэкенда (`libtest-mimic`), для всех встроенных и внешних бэкендов.
Бэкенд реализует `ConformanceTarget`, возвращающий `BackendCapabilities`
(поддерживаемый `DTypeSet`, `FeatureFlags`, численные допуски и явный список
`unsupported_cases`), и экспортирует интеграционные тесты с `harness = false`:

- `svod_conformance::run(target)` — тесты тензоров, редукций, перемещений,
  слияния, профилирования, репликации и контрактов бэкенда (`--features hw-tests`
  в аппаратных крейтах).
- `svod_conformance::run_onnx(target)` — полное соответствие ONNX `light/` и
  `node/` (`--features onnx-conformance` на базе `svod-conformance/onnx` и
  `svod_onnx::conformance`).

```bash
# Auto-detect and test all available backends on this host
scripts/test-hw.sh
scripts/test-hw.sh --list
scripts/test-hw.sh --onnx --require metal --require ane

# Run one backend directly
cargo test -p svod-cpu --lib --test conformance
cargo test -p svod-metal --features hw-tests --lib --test conformance --test metal_hardware
cargo test -p svod-ane --features onnx-conformance --test onnx_conformance
```

---

## Добавление бэкенда

Создайте отдельный крейт, зависящий от `svod-dtype`, `svod-ir`, `svod-device` и
`svod-runtime` (плюс `svod-codegen` для SIMT-бэкендов).

### SIMT- / ядерный бэкенд

1. **Хранилище и аллокатор**: реализуйте `Storage` (с `device_address` и при
   возможности `HostMapped`) и `Allocator`; зарегистрируйте `DeviceClass`
   (`has_kernel_backend: true`) через `svod_device::register_device_class`.
2. **Рендерер**: реализуйте `CDialectHooks` или `LlvmTargetHooks` (или свой
   `svod_device::device::Renderer`) и верните `OptimizerSpec`, описывающий размер
   волны, лимиты и тензорные ядра.
3. **Компилятор и загрузчик**: реализуйте `Compiler` (с ключом кэша
   `CompilerIdentity` и `ObjectCache`) и `RuntimeFactory`, возвращающую
   `Box<dyn Program>` (опционально `PlanContext` и `GraphFactory`).
4. **Регистрация**: предоставьте `has_devices()` и `register()`, регистрирующие
   фабрику устройства (под проверкой `has_devices()`), `CodegenFactory` и
   `register_worker_init_symbol` для BEAM.
5. **Соответствие**: подключите `tests/conformance.rs` и `tests/onnx_conformance.rs`
   к `svod-conformance`.

### Бэкенд выгрузки графов (NPU / ускоритель)

1. **Хранилище и аллокатор**: реализуйте `Storage` (указав
   `supports_views() -> false` для handle-only памяти) и `Allocator` (с
   опциональным прямым копированием между аллокаторами); зарегистрируйте
   `DeviceClass` с `has_kernel_backend: false`, если незанятые операции должны
   откатываться на вспомогательный CPU.
2. **Планировщик**: реализуйте `GraphPlanner`, который забирает статические
   подграфы (и поддерживаемые семантические `Op::Function` вида `"svod.*"`) в
   `Op::Call(Op::OpaqueGraph)` с помощью `GraphPlanContext::new_output_buffer` и
   `wrap_output`.
3. **Компилятор и рантайм**: реализуйте `GraphCompiler`, `GraphCompileSession`,
   `CompiledGraph` (с `GraphReplayState` на реплику) и опционально
   `GraphStreamExecutor` для пакетирования потоков.
4. **Регистрация**: предоставьте `has_devices()` и `register()`, регистрирующие
   `DeviceClass`, `DEVICE_FACTORIES.register_graph_planner` и фабрику
   `Device::without_kernel(...)` (или `Device::new(...)` для гибридного
   ускорителя).
5. **Соответствие**: реализуйте `ConformanceTarget` (с флагами
   `FeatureFlags::COMPANION_FALLBACK` / `BAKED_WEIGHTS` по необходимости) и
   запустите `svod-conformance` + соответствие ONNX.
