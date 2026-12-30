---
sidebar_label: Привязки KFD
---

# Привязки KFD

Бэкенд общается с ядром через небольшой фиксированный набор вызовов
`ioctl` на `/dev/kfd`. Эта страница описывает, как эти вызовы привязываются к
Rust, какие из них бэкенд реально использует, как обнаруживаются GPU-узлы и как
устроен поток выделения, превращающий `ioctl` в замапленный GPU-буфер. О том,
*почему* бэкенд работает напрямую через KFD, а не на базе HIP, см.
[Обзор](./overview.md).

---

## Как генерируются привязки

ABI KFD — это C-заголовок `kfd_ioctl.h`, дословно вендоренный из ядра в
`backends/svod-amd/include/kfd_ioctl.h` (исходный файл AMD, вместе с историей
версий его ABI; источник и лицензия каждого вендоренного заголовка перечислены в
`backends/svod-amd/include/README.md`). Rust-привязки генерируются из него во
время сборки через `bindgen`:

- `backends/svod-amd/build.rs` запускает `bindgen` на каждом хосте, без
  заглушки-пустышки. Он **герметичен**: ему не нужны системные заголовки ядра.
  Два заголовка, которые `kfd_ioctl.h` транзитивно подтягивает
  (`<linux/ioctl.h>` ради макросов `_IOC`/`_IO*`, `<linux/types.h>` ради
  псевдонимов `__uNN`/`__sNN`), плюс заглушка `<drm/drm.h>` (рудиментарная —
  тело использует только поля `__u32 drm_fd`), сами вендорены под
  `backends/svod-amd/include/`, и `build.rs` передаёт `-I<crate>/include`, так
  что bindgen резолвит их вместо `/usr/include`. (bindgen'у нужен `libclang`,
  который на macOS поставляется с Xcode CLT.)

  Он разрешает по allow-листу ровно те KFD-типы и константы, которые нужны
  бэкенду:

  ```text
  allowlist_type:  kfd_ioctl_.*_args, kfd_process_device_apertures,
                   kfd_event_data, kfd_hsa_signal_event_data,
                   kfd_hsa_memory_exception_data, kfd_hsa_hw_exception_data,
                   kfd_memory_exception_failure, kfd_mmio_remap, __u\d+, __s\d+
  allowlist_var:   KFD_IOC_.*, KFD_MAX_QUEUE_PERCENTAGE,
                   KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK, AMDKFD_IOC_.*
  ```

  (Коды запросов `AMDKFD_IOC_*` внесены в allow-лист, но никогда не
  материализуются: bindgen не может const-fold-ить раскрытия их макросов
  `_IOWR(...)`, и именно поэтому номера ioctl вычисляются на стороне Rust — см.
  примечание ниже.)

  с `.derive_default(true).layout_tests(false).generate_comments(false)`.
  Результат записывается в `$OUT_DIR/kfd_sys.rs`.

- `backends/svod-amd/src/sys/kfd.rs` — это однострочник, который `include!`-ит
  сгенерированный файл.

- **Второй проход bindgen** покрывает сторону AQL/HSA:
  `backends/svod-amd/include/amd_hsa_wrapper.h` подтягивает вендоренные
  ROCm-заголовки `hsa/` и выдаёт `$OUT_DIR/hsa_sys.rs`
  (`hsa_kernel_dispatch_packet_t`, `hsa_queue_t`, `amd_queue_t`, `amd_signal_t`
  и компания, перечисления — в виде констант), который `include!`-ит
  `backends/svod-amd/src/sys/hsa.rs`. Здесь `layout_tests` намеренно оставлены
  **включёнными**: 256-байтный `amd_queue_t` и 64-байтный AQL-пакет критичны по
  раскладке, так что структура неверного размера обязана ронять сборку.

- Небольшой **третий проход** привязывает UAPI `drm_amdgpu_ctx` из
  `backends/svod-amd/include/drm/amdgpu_drm.h` в `$OUT_DIR/amdgpu_drm_sys.rs`
  (`backends/svod-amd/src/sys/drm.rs`); он используется только для фиксации
  стабильного состояния питания во время трассировки потоков SQTT.

Компиляция привязок на каждом хосте — это и есть то, что делает AMD-бэкенд
[провайдером исполнения, определяемым во время выполнения](./overview.md), а не
фичей времени компиляции: каждый `cargo check` на Unix проверяет типы в лежащих
над ними местах вызова KFD (модули, обращённые к ядру, находятся под
`cfg(unix)`; парсер топологии, хуки кодогенерации и сборщики пакетов
компилируются везде), а хост без GPU просто никогда не регистрирует фабрику
времени выполнения.

:::note[Почему ioctl-макросы написаны вручную]
`bindgen` выдаёт *структуры* аргументов, но не макросы номеров ioctl `_IOWR`.
Они объявлены вручную в `backends/svod-amd/src/sys/ioctl.rs` через
`nix::ioctl_readwrite!`, с кодом типа `KFD_IOCTL_BASE = b'K'`. Каждый ioctl
объявлен как `readwrite`, даже там, где заголовок указывает `_IOR`/`_IOW` — KFD
трактует структуру аргументов как in/out, а ядро допускает оба направления.
:::

---

## Какие ioctl использует бэкенд

Тройки `(group, opcode, args)` берутся прямо из `kfd_ioctl.h`. Вот те, у
которых есть действующие места вызова:

| Обёртка | Op | Используется для |
|---|---|---|
| `kfd_get_version` | `0x01` | Чтение версии ABI KFD (гейтит `RUNTIME_ENABLE`) |
| `kfd_create_queue` | `0x02` | `setup_ring` — создать compute/SDMA-очередь |
| `kfd_destroy_queue` | `0x03` | `teardown_ring` |
| `kfd_update_queue` | `0x07` | Отвязать и заново привязать AQL-очередь, чтобы прошивка CP перечитала её дескриптор scratch в `amd_queue_t` |
| `kfd_create_event` | `0x08` | События queue-signal, memory-fault и hw-exception; привязка event-страницы |
| `kfd_destroy_event` | `0x09` | Снести все три события при `Drop` |
| `kfd_wait_events` | `0x0C` | `wait_events` — блокировка на событиях завершения / сбоя |
| `kfd_acquire_vm` | `0x15` | Зарегистрировать DRM render fd как VM этого процесса для GPU |
| `kfd_alloc_memory_of_gpu` | `0x16` | `alloc_raw` — выделить VRAM/GTT; также MMIO-remap-страница |
| `kfd_free_memory_of_gpu` | `0x17` | `free_raw` |
| `kfd_map_memory_to_gpu` | `0x18` | Привязать выделение в таблицу страниц GPU |
| `kfd_unmap_memory_from_gpu` | `0x19` | `free_raw` |
| `kfd_runtime_enable` | `0x25` | Включить рантайм KFD битом включения, один раз на процесс (только KFD ABI ≥ 1.14) |

Ещё пять (`set_memory_policy`, `get_clock_counters`, `get_process_apertures`,
`set_event`, `reset_event`) объявлены для полноты, но сейчас не вызываются.

### Последовательность инициализации устройства

`KfdIface::open` (`backends/svod-amd/src/iface.rs`) выдаёт их по порядку, зеркаля
`ops_amd.py` из tinygrad:

```mermaid
flowchart TD
  A["open /dev/kfd (process-shared, one fd)"] --> B["open /dev/dri/renderD(minor) (per node — the DRM render fd)"]
  B --> C["GET_VERSION: capture ABI version"]
  C --> D["ACQUIRE_VM(drm_fd): register this fd as the process VM for the GPU"]
  D --> E["RUNTIME_ENABLE(ENABLE_MASK): once per process, only if ABI is at least 1.14"]
  E --> F["event page: alloc + bind once per process, map per device"]
  F --> G["CREATE_EVENT x 3: queue-signal, memory-fault, hw-exception"]
  G --> H["HDP flush: ALLOC(MMIO_REMAP) + mmap from /dev/kfd, else a VRAM readback word"]
```

Цепочка строго упорядочена: `ACQUIRE_VM` обязан предшествовать любому выделению,
а event-страница должна быть привязана до первого `CREATE_QUEUE`.
`RUNTIME_ENABLE` тоже должен идти до первой очереди процесса, после которой KFD
его отвергает, поэтому рантайм для процесса включает первое открытое устройство,
а следующее находит его уже включённым.

С DRM render fd связана любопытная деталь: **DRM-ioctl нет вообще**. `drm_fd`
используется лишь двумя способами — передаётся *по номеру* в `ACQUIRE_VM` и
служит `mmap`-fd для видимых хосту маппингов. Doorbell, напротив, `mmap`-ится
из KFD-fd — как и MMIO-remap-страница KFD: хост пишет в её регистр
`HDP_MEM_FLUSH_CNTL` и читает его обратно, чтобы сбросить HDP. Если KFD такую
страницу не даёт (страницы хоста больше 4 КиБ или KFD отклоняет выделение, как
на SR-IOV VF), устройство вместо неё держит видимое хосту слово в VRAM и
сбрасывает HDP записью в него с обратным чтением.

---

## Топология: поиск GPU

GPU-узлы перечисляются из sysfs, а не через ioctl.
`backends/svod-amd/src/topology.rs` читает
`/sys/devices/virtual/kfd/kfd/topology/nodes/<N>/properties` — по одной паре
`key value` на строку — плюс соседний `<N>/gpu_id` (с откатом на встроенное
свойство `gpu_id`), и возвращает `Vec<AmdNode>`, отсортированный по id узла,
пропуская CPU-узлы (`gpu_id == 0`). Паники здесь невозможны: хост без этого
дерева sysfs даёт пустой вектор.

Это же перечисление определяет доступность всего бэкенда во время выполнения.
`svod_amd::has_devices()` (`topology::has_devices()`) — «любой узел, чей
`gfx_target_version` разрешается в поддерживаемую `AmdArch`» — это проверка без
побочных эффектов, которую вызывает `svod_amd::register()`, чтобы решить,
регистрировать ли фабрику устройств времени выполнения `"AMD"` вообще
([модель провайдера](./overview.md)). Нет поддерживаемого узла ⇒ нет фабрики
времени выполнения `"AMD"`; а открытие отсутствующего узла возвращает аккуратный
`Err(DeviceUnavailable)`.

Каждый `AmdNode` несёт поля, нужные остальной части бэкенда: `node_id`,
`gpu_id`, `drm_render_minor`, `gfx_target_version` (например, `110000` →
gfx1100, см. [таблицу поддерживаемых GPU](./overview.md)), `simd_count`,
`array_count`, `simd_arrays_per_engine`, `simd_per_cu`, `max_waves_per_simd`,
`lds_size_in_kb`, `wave_front_size`, `num_xcc`, `num_cp_queues` и
`max_slots_scratch_cu` — на их основе вычисляется размер scratch и принимается
решение PM4 против AQL. Размер волны, который использует бэкенд, берётся из
архитектуры, а не из `wave_front_size`.

:::tip[Тестирование без железа]
Корень sysfs переопределяется через **`SVOD_KFD_TOPOLOGY`**, так что парсер
покрыт unit-тестами против сфабрикованной директории узлов без присутствующего
GPU.
:::

---

## Поток выделения

Каждый буфер проходит один и тот же четырёхшаговый путь, реализованный один раз
в `KfdIface::alloc_raw`:

```text
1. reserve_va(size)                     mmap(PROT_NONE, …) — зарезервировать host VA
2. ALLOC_MEMORY_OF_GPU(va, size, flags) → возвращает handle + mmap_offset
3. если видимо хосту:                   mmap(va, …, MAP_FIXED, drm_fd, offset)
4. MAP_MEMORY_TO_GPU(handle)            привязать в таблицу страниц GPU
```

Сначала размер округляется вверх до 4 КиБ. Хостовый VA резервируется анонимным
`PROT_NONE`-маппингом, чтобы видимый хосту `mmap` на шаге 3 мог лечь ровно по
этому адресу (`MAP_FIXED`). Запрошенное заполнение нулями выполняется после
маппинга и требует видимости хосту. Освобождение идёт в обратном порядке: `UNMAP_MEMORY_FROM_GPU` → `munmap` →
`FREE_MEMORY_OF_GPU`.

### Разновидности выделения

`alloc_raw` принимает `AllocKind`, который выбирает набор KFD-флагов —
единственное место, где эти флаги составляются:

| `AllocKind` | Флаги | Используется для |
|---|---|---|
| `DeviceVram { executable }` | `VRAM \| WRITABLE \| NO_SUBSTITUTE` (+ `EXECUTABLE` для кода, + `PUBLIC`, когда видимо хосту) | Данные тензоров, code object, scratch; на частях с несколькими XCC — арены kernarg и управляющие буферы графов / связанных планов; слово для HDP-readback, где KFD не даёт remap-страницы |
| `UncachedGtt` | `GTT \| WRITABLE \| EXECUTABLE \| NO_SUBSTITUTE \| PUBLIC \| COHERENT \| UNCACHED` | Командные кольца, GART-страницы, слоты сигналов, промежуточный буфер SDMA; на остальных — арены kernarg и управляющие буферы |

Разновидность GTT `UNCACHED | COHERENT` важна: командное кольцо и слоты
сигналов должны быть немедленно видимы и для CPU, и для GPU, иначе хост будет
вечно крутиться в ожидании значения завершения, застрявшего в L2 GPU. KFD
отклоняет `CREATE_QUEUE` на обычном VRAM-кольце с ошибкой `EINVAL`.
Мимо `alloc_raw` идут два выделения: event-страница процесса
(`alloc_event_page` в `device.rs`), которая составляет те же флаги
некэшируемого GTT сырыми ioctl, и MMIO-remap-страница устройства
(`MmioRemapPage::map` в `iface.rs`). Ни одно из них не попадает в
[реестр VA](./debugging.md).

### `cpu_access` следует за очередью копирования

Аллокатор (`backends/svod-amd/src/allocator.rs`) создаёт выделения `AmdStorage`
(реализующие `Storage` и `HostMapped`) и вычисляет
`cpu_access = options.cpu_access || !self.dev.has_sdma_queue()`. Когда
установлена SDMA-очередь копирования (по умолчанию на любом чипе — см.
[Обзор](./overview.md)), промежуточный буфер может быть VRAM **только для
устройства**, а копии идут через DMA: `_copyin`/`_copyout` копируются через
промежуточный буфер очереди копирования, а `_transfer` — это DMA
устройство→устройство, когда хотя бы одна сторона доступна только устройству.
Когда очереди копирования нет, `has_sdma_queue()` равно `false`, поэтому каждый
буфер принудительно делается видимым хосту, а копии откатываются к обычному
хостовому `memmove` после ограниченного по области `wait_storage`. Обобщённый
`BufferPool` (`crates/device/src/allocator.rs`) складывает освобождённые
пользовательские буферы `AmdStorage` в пул по `(size, BufferSpec)`; внутренние
выделения драйвера (`AmdAllocation` — code object'ы, арены kernarg, командные
буферы графов / связанных планов, буферы EOP / CWSR-сохранения контекста,
кольца, GART-страницы, слова ошибок очередей, слоты сигналов и scratch) никогда
не попадают в `BufferPool`, а идут прямо к шву через `alloc_submission_tagged`,
`alloc_uncached_tagged`, `alloc_host_visible_tagged` или `alloc_scratch`.

:::note[Состояние, разделяемое процессом]
`/dev/kfd` открывается один раз на процесс и разделяется всеми устройствами
(события адресуются по id относительно этого fd). KFD **event-страница**
размером 0x8000 байт точно так же выделяется и привязывается один раз на
процесс; последующие устройства только `MAP_MEMORY_TO_GPU`-ят её в свой
собственный `gpu_id`. И то, и другое повторяет per-process модель tinygrad.
:::

---

## Почему это важно

Вся обращённая к ядру поверхность — это **горстка вендоренных заголовков,
тринадцать ioctl и парсер sysfs**. Именно поэтому бэкенд может
обойтись без userspace-стека ROCm: ядерный ABI мал и стабилен, так что
привязать его напрямую — это меньше кода, чем интегрировать HIP, — и при этом
[шов бэкенда](./overview.md) остаётся свободным, чтобы заменить KFD на
userspace [драйвер AM](./am-driver.md), не трогая ничего над ним.
