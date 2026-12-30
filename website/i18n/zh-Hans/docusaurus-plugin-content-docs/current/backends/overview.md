---
sidebar_label: 概览
---

# 后端

Svod 通过可插拔后端架构将核心编译与执行和硬件驱动解耦。全部五个内置后端都作为独立 crate 位于 `backends/` 下：

| 设备 | Crate | 硬件 | 执行模型 | 编译路径 | Graph 重放 / 批处理 | 状态 |
|---|---|---|---|---|---|---|
| [`CPU`](./cpu.md) | `svod-cpu` | x86_64、aarch64、riscv64、loongarch64、ppc64le | 内核（`KernelBackend`） | 经进程内 `libLLVM`（否则 `clang -x ir`）编译 LLVM IR，或经 `clang -c` 编译 C；[内存内 ELF 加载器](./jit-loader.md) | 无（同步调用） | 生产可用 |
| [`AMD:N`](./amd/overview.md) | `svod-amd` | CDNA3、RDNA3、RDNA3.5、RDNA4（Linux，KFD） | 内核（`KernelBackend`） | AMDGPU LLVM IR（`LlvmTargetHooks`）→ `clang --target=amdgcn-amd-amdhsa` → ELF 代码对象 | AQL 命令流（PM4 需显式启用） | 生产可用 |
| [`CUDA:N`](./cuda/overview.md) | `svod-cuda` | NVIDIA，驱动 CUDA 12.0+ | 内核（`KernelBackend`） | NVPTX LLVM IR（`LlvmTargetHooks`）→ `clang` → PTX → `ptxas` 或驱动 JIT | CUDA graphs | 生产可用 |
| [`METAL:N`](./metal.md) | `svod-metal` | Apple GPU | 内核（`KernelBackend`） | MSL（`CDialectHooks`）→ 进程内 `MTLCodeGenService` → metallib | 间接命令缓冲区 | 已在 Apple9 / macOS 26 上验证 |
| [`ANE:0`](./ane.md) | `svod-ane` | Apple Neural Engine（Apple Silicon macOS） | 图卸载（`GraphPlanner` + `GraphCompiler`，伴随 CPU 回退） | CoreML MIL `ios18` + `BLOBFILE` 权重 → Espresso `e5rt`（`mask = 0x4`） | `e5rt_execution_stream` 批处理（`GraphStreamExecutor`） | 已在 Apple Silicon macOS 上验证 |

核心 crate（`svod-dtype`、`svod-ir`、`svod-schedule`、`svod-codegen`、`svod-device`、`svod-runtime`）不包含任何厂商后端代码。使用 `svod-tensor --no-default-features` 编译时完全不依赖任何后端（其默认的 `cpu` feature 会链接 `svod-cpu`）。所有 SIMT 后端编译出的内核目标文件共享同一个磁盘目标缓存，其键由源码和 `CompilerIdentity` 组成（[CPU 页面](./cpu.md)）；`svod-ane` 则在各自的内容寻址目录下缓存编译后的 E5 bundle。

---

## 开放的 `DeviceId` / `DeviceSpec` 与选择设备

设备标识（`crates/dtype/src/device_id.rs`）是一个开放的驻留类型 `DeviceId`（别名为 `DeviceSpec`），而非封闭枚举，因此树外后端无需修改 `svod-dtype` 即可引入新的设备家族：

- 内置便捷构造函数：`DeviceSpec::cpu()`、`DeviceSpec::metal(0)`、`DeviceSpec::cuda(0)`、`DeviceSpec::amd(0)`、`DeviceSpec::disk(path)`、`DeviceSpec::webgpu()`。
- 面向任意后端的通用构造函数：`DeviceSpec::indexed("ANE", 0)`、`DeviceSpec::singleton("ASCEND")`、`DeviceSpec::named("MYNPU", "Core/A")`。

`SVOD_DEVICE` 选择进程默认设备，按 `NAME[:N]` 不区分大小写地对照 `svod-device` 中已注册的 `DeviceClass` 解析：

| 写法 | 规范 `DeviceSpec` |
|---|---|
| `CPU`、`CPU:0` | `DeviceSpec::cpu()` |
| `AMD[:N]`、`HIP[:N]` | `DeviceSpec::amd(N)` |
| `CUDA[:N]`、`GPU[:N]` | `DeviceSpec::cuda(N)` |
| `METAL[:N]` | `DeviceSpec::metal(N)` |
| `ANE[:0]` | `DeviceSpec::indexed("ANE", 0)` |
| `DISK:<path>` | `DeviceSpec::disk(path)`（只读 mmap；不能运行内核） |

只写 `NAME` 默认为索引 `0`。完整优先级依次为：`with_default_device` 作用域、线程局部 `set_default_device`、`SVOD_DEVICE`（每进程读取一次；未知或格式错误的值会显式报错，而不是静默回退），最后是 `platform_default()`（默认为 **`CPU`**，可在首次读取前通过 `set_platform_default` 覆盖）。硬件架构（如 `sm_89`、`gfx1201`、`Apple9`）是已打开设备的属性，绝不是 `DeviceSpec` 的一部分。

---

## 注册与运行时硬件检测

每个后端 crate 都能在任意宿主上编译（`svod-metal`、`svod-cuda` 和 `svod-ane` 在运行时通过 `libloading` 绑定系统库；`svod-amd` 的 KFD 绑定采用 `cfg(unix)`）。每个 crate 都暴露一个幂等的 `register()` 入口（由应用程序、测试或 `svod_examples::init()` 调用）：

1. 通过 `svod_device::register_device_class` 注册其 [`DeviceClass`](https://github.com/npatsakula/svod/blob/main/crates/device/src/registry.rs)（规范名称、别名、`max_buffers`、分配器工厂、`use_buffer_pool`、`has_kernel_backend` 以及存储/计算数据类型钩子）。
2. 调用其无副作用且带记忆化的 `has_devices()` 探测；如果存在对应硬件，则通过 `DEVICE_FACTORIES.register_factory` 注册 `DeviceFactory`。
3. 对 SIMT 后端注册不打开设备的 `CodegenFactory`（以及供派生的 BEAM 工作进程使用的 `unsafe fn register_worker_init_symbol`）；对图卸载后端则通过 `DEVICE_FACTORIES.register_graph_planner` 注册 rangeify 前的 `GraphPlanner`。

`svod-device` 只内置与宿主无关的 `CPU` 和 `DISK` 设备类（以及 `WEBGPU` 占位符）。打开不可用或未注册的设备会以 `UnsupportedDevice` 或 `DeviceUnavailable` 失败。

---

## 基于能力的 `Storage` 与 `Allocator`

每个分配器都返回基于能力的 `Box<dyn Storage>`（`crates/device/src/allocator.rs`），暴露可选的硬件能力：

| 能力 | 方法 | 作用 |
|---|---|---|
| 线性地址 | `Storage::device_address(offset) -> Result<u64>` | 传入 `&[u64]` 内核 ABI 的平坦设备/宿主虚拟地址。纯句柄存储（例如 ANE `IOSurface`）返回 `Err(Error::Unsupported { op: "device_address" })` |
| 子缓冲区视图 | `Storage::supports_views() -> bool` | 指示 `Buffer::view` 和 TLSF arena 打包是否合法（不可偏移的句柄返回 `false`） |
| 宿主映射 | `Storage::host_mapped() -> Option<&dyn HostMapped>` | 面向 CPU、mmap、Metal shared、CUDA managed/pinned 和 BAR 映射缓冲区的零拷贝宿主读/写（`host_read_ptr`、`host_write_ptr`、`finish_host_write`） |
| 缓冲池生命周期 | `fence_reuse`、`try_zero_in_place`、`record_completion` | 资源释放在 `Drop` 中完成；`BufferPool` 在 `SVOD_POOL_BUDGET_MB`（默认 1 GiB）预算内回收已释放存储，当 `!supports_views()` 时精确匹配 `(spec, size, shape, dtype)` |
| 外部封装 | `Buffer::from_storage` | 零拷贝封装外部分配的存储（`IOSurface`、DMA-BUF 等） |
| 不可变性 | `Buffer::mark_immutable` / `Tensor::mark_immutable` | 单向封印，拒绝宿主写入并向 `GraphPlanner` 标明常量权重 |
| 对端/统一内存拷贝 | `Allocator::supports_foreign_copy_{from,to}`、`try_copy_{from,to}_foreign` | 跨分配器单次拷贝传输（例如 `IOSurface <-> CPU/Metal`），无需中转 `Vec` |

---

## 可组合的 `Device` 架构

`Device`（`crates/device/src/device.rs`）将一个 `Allocator` 与可选的内核级和/或图级执行能力组合在一起：

```rust
pub struct Device {
    pub device: DeviceSpec,
    pub allocator: Arc<dyn Allocator>,
    pub kernel: Option<KernelBackend>,
    pub graph_planner: Option<Arc<dyn GraphPlanner>>,
    pub graph_compiler: Option<Arc<dyn GraphCompiler>>,
}
```

这一接口统一支持三种加速器形态：

- **SIMT / 向量设备**（`CPU`、`AMD`、`CUDA`、`METAL`）：`kernel: Some(KernelBackend)`。
- **混合设备**：`kernel: Some(KernelBackend)` 加 `graph_planner` / `graph_compiler`。
- **纯图 NPU**（`ANE`）：`kernel: None`（`Device::without_kernel`）加 `graph_planner` 和 `graph_compiler`。当 `DeviceClass::has_kernel_backend == false` 时，Svod 的核心调度器会自动通过显式的 `Op::Copy` 边界将所有未被认领的操作路由到 `companion_device`。

### 内核执行（`KernelBackend`）

| 组件 | 作用 |
|---|---|
| `Renderer` | 将内核 UOp AST 降级为 `ProgramSpec`（源码、入口、ABI、启动尺寸），并报告 `supported_ops`、`decompositor`、`extra_matcher`、`target_arch` 以及 `optimizer_spec() -> Option<OptimizerSpec>` |
| `Compiler` | 将 `ProgramSpec` 编译为 `CompiledSpec` 字节；`cache_key`（`CompilerIdentity`）作为目标缓存的键 |
| `RuntimeFactory` | 校验语义阶段身份后，将 `CompiledSpec` 加载为 `Box<dyn Program>` |
| `Program` | 使用 `&[u64]` 缓冲区地址与 `&[i64]` 标量参数执行内核（`execute`、`execute_timed`、`owns_storage`、`new_exec_context`、`resource_usage`） |
| `PlanContext` | 每计划状态，用于异步队列、完成令牌、时间戳、PMC/SQTT 性能分析以及原生链接重放 |
| `GraphFactory` / `Graph` | 可选的静态内核链捕获/重放（CUDA Graphs、AMD AQL/PM4、Metal ICB） |

### 图卸载（`crates/device/src/graph_offload.rs`）

| Trait | 阶段 | 作用 |
|---|---|---|
| `GraphPlanner` | rangeify 前（`resolve_calls()` 之前） | 检查结构图（此时语义 `"svod.*"` `Op::Function` 仍完整），并事务性地将符合条件的子图认领为 `Op::Call(Op::OpaqueGraph)` |
| `GraphCompiler` / `GraphCompileSession` | 计划准备期 | 结合具体缓冲区（`input_slots`、`weight_slots`、`output_slots`）将每个 `Op::OpaqueGraph` 编译为 `Arc<dyn CompiledGraph>`；会话的 `finish()` 支持多图权重打包 |
| `CompiledGraph` / `GraphReplayState` | 执行期 | 针对带类型的 `&[&Buffer]` 句柄执行（绝不使用原始 `&[u64]`），并在 `ExecutionPlan::replicate()` 中为每个副本重新铸造可变重放状态 |
| `GraphStreamExecutor` | 执行期 | 可选的每计划批处理器，在单一硬件流上提交连续的同设备 `CompiledGraph` 运行 |

### 开放扩展钩子

后端无需修改核心 crate 即可接入共享编译器基础设施：

- **`OptimizerSpec` 与 `OptimizerProfile`**（`crates/device/src/device.rs`）：由 `Renderer::optimizer_spec()` 返回的纯数据目标规格（wave 大小、向量访问宽度、tensor core 形状、local/shared 限制、tile 策略、BEAM 并行编译标志）。
- **`CDialectHooks`**（`crates/codegen/src/c/dialect.rs`）：通过 `CRenderer::with_hooks` 特化 `CRenderer`（被 `svod-metal` 用于 MSL）。
- **`LlvmTargetHooks`**（`crates/codegen/src/llvm/common/target.rs`）：通过 `LlvmTextRenderer::with_hooks` 特化 `LlvmTextRenderer`（被 `svod-amd` 和 `svod-cuda` 使用）。
- **`CodegenFactory` 与 `unsafe fn register_worker_init_symbol`**（`crates/runtime/src/device_registry.rs`）：使派生的 BEAM 工作进程能够在 `main()` 之前通过 `dlsym` 注册后端，并在不打开硬件上下文的情况下编译候选内核。

---

## 一致性与硬件测试

`svod-conformance`（`crates/conformance/`）提供了一套由能力驱动的测试框架（`libtest-mimic`），供所有树内与树外后端共享。后端实现 `ConformanceTarget`，返回 `BackendCapabilities`（支持的 `DTypeSet`、`FeatureFlags`、数值容差以及显式的 `unsupported_cases`），并暴露 `harness = false` 集成测试：

- `svod_conformance::run(target)` — 张量、归约、移动、融合、性能分析、副本复制以及后端契约用例（在硬件 crate 上通过 `--features hw-tests` 启用）。
- `svod_conformance::run_onnx(target)` — 完整的 ONNX `light/` 和 `node/` 一致性测试（`--features onnx-conformance`，由 `svod-conformance/onnx` 和 `svod_onnx::conformance` 支撑）。

```bash
# 自动检测并测试当前宿主上所有可用后端
scripts/test-hw.sh
scripts/test-hw.sh --list
scripts/test-hw.sh --onnx --require metal --require ane

# 直接运行单个后端
cargo test -p svod-cpu --lib --test conformance
cargo test -p svod-metal --features hw-tests --lib --test conformance --test metal_hardware
cargo test -p svod-ane --features onnx-conformance --test onnx_conformance
```

---

## 添加后端

创建一个独立 crate，依赖 `svod-dtype`、`svod-ir`、`svod-device` 和 `svod-runtime`（SIMT 后端还需依赖 `svod-codegen`）。

### SIMT / 内核后端

1. **存储与分配器**：实现 `Storage`（带 `device_address` 以及可选的 `HostMapped`）和 `Allocator`；通过 `svod_device::register_device_class` 注册 `DeviceClass`（`has_kernel_backend: true`）。
2. **渲染器**：实现 `CDialectHooks` 或 `LlvmTargetHooks`（或自定义的 `svod_device::device::Renderer`），并返回描述 wave 大小、硬件限制和 tensor core 的 `OptimizerSpec`。
3. **编译器与加载器**：实现 `Compiler`（带 `CompilerIdentity` 缓存键与 `ObjectCache`）和返回 `Box<dyn Program>` 的 `RuntimeFactory`（可选实现 `PlanContext` 和 `GraphFactory`）。
4. **注册**：暴露 `has_devices()` 和 `register()`，注册设备工厂（以 `has_devices()` 为门控）、`CodegenFactory` 以及供 BEAM 使用的 `register_worker_init_symbol`。
5. **一致性测试**：将 `tests/conformance.rs` 和 `tests/onnx_conformance.rs` 接入 `svod-conformance`。

### 图卸载后端（NPU / 加速器）

1. **存储与分配器**：实现 `Storage`（纯句柄内存将 `supports_views() -> false`）和 `Allocator`（可选支持直接跨分配器拷贝）；如果未被认领的操作需要回退到伴随 CPU，则注册 `has_kernel_backend: false` 的 `DeviceClass`。
2. **规划器**：实现 `GraphPlanner`，使用 `GraphPlanContext::new_output_buffer` 和 `wrap_output` 将静态子图（以及任何受支持的 `"svod.*"` 语义 `Op::Function`）认领为 `Op::Call(Op::OpaqueGraph)`。
3. **编译器与运行时**：实现 `GraphCompiler`、`GraphCompileSession`、`CompiledGraph`（带每副本的 `GraphReplayState`），以及可选的用于流批处理的 `GraphStreamExecutor`。
4. **注册**：暴露 `has_devices()` 和 `register()`，注册 `DeviceClass`、`DEVICE_FACTORIES.register_graph_planner` 以及 `Device::without_kernel(...)` 工厂（混合加速器则使用 `Device::new(...)`）。
5. **一致性测试**：实现 `ConformanceTarget`（按需设置 `FeatureFlags::COMPANION_FALLBACK` / `BAKED_WEIGHTS`）并运行 `svod-conformance` 与 ONNX 一致性测试。
