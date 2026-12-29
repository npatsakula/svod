---
sidebar_label: Apple Neural Engine (ANE)
---

# Apple Neural Engine 后端

Svod 在 Apple Silicon macOS（`aarch64`）上通过 Apple Neural Engine（`ANE:0`）运行静态神经网络子图。与 CPU 和 GPU 后端不同，`svod-ane` 是一个纯粹的**图卸载后端**（graph-offload backend），不包含 SIMT 内核编译器：在 rangeify 之前运行的 `GraphPlanner` 会将最大的静态形状子图认领为 `Op::OpaqueGraph`，将其降级为带有打包 fp16 权重的 CoreML MIL（`program(1.3)` / `ios18`），并通过 Apple 私有的 `Espresso.framework`（`e5rt`）和 `IOSurface.framework` 进行编译与执行。

构建时不链接任何 Apple 框架。`CoreFoundation`、`IOKit`、`IOSurface` 和 `Espresso` 都在运行时通过 `libloading` 执行 `dlopen` 加载，因此 `backends/svod-ane` 在 Linux 和 macOS 上均可编译并运行其 MIL 与规划器单元测试。未被认领的操作（不支持的操作、符号形状、整数/f64 操作，或低于 FLOP 下限的操作）会由规划器保留原样，并由 Svod 的核心调度器通过显式的 `Op::Copy` 边界自动路由到伴随的 `CPU` 设备执行。

代码位于 `backends/svod-ane/src/`：`lib.rs`（注册与配置）、`ffi.rs`（运行时绑定的 `CoreFoundation` / `IOKit` / `IOSurface` / `e5rt` FFI）、`storage.rs`（`AneSurfaceStorage`、`AneAllocator`、`AneMetrics`）、`planner.rs`（`AneGraphPlanner`）、`mil.rs`（MIL `ios18` 发射器、BlobFile v2 权重打包器、NEON `f32 <-> f16` 转换器）以及 `compiler.rs`（`AneGraphCompiler`、`AneCompiledGraph`、`AneReplayState`、`AneStreamExecutor`）。

---

## 状态

`ANE:0` 已在 Apple Silicon macOS（`aarch64`）上经过实际运行验证，`svod-conformance` 测试套件、ANE 硬件集成测试以及 ONNX 一致性测试套件均通过 `hw-tests` / `onnx-conformance` 运行。所有 MIL 计算都在 Neural Engine 上以原生 fp16 执行；图边界处通过暂存转换支持 `Float32` 和 `Bool` 张量缓冲区。目前仅暴露设备索引 `0`（`ANE:0`）。

---

## 运行时检测与注册

`svod_ane::has_devices()` 在每个进程中仅探测一次可用性（`OnceLock`）：

1. 检查 `cfg!(all(target_os = "macos", target_arch = "aarch64"))`。
2. 查询 IOKit（`IOServiceMatching` / `IOServiceGetMatchingService`）以确认存在活跃的 ANE 硬件服务（`H1xANELoadBalancer`、`H11ANEIn`、`AppleH11ANEInterface` 或 `AppleH13ANEInterface`）。
3. 动态加载 `CoreFoundation.framework`、`IOSurface.framework` 和 `Espresso.framework`，并绑定所有必需的 `IOSurface*` 和 `e5rt_*` 符号。

`svod_ane::register()`（或 `register_with_config` / `register_with_metrics`）通过 Svod 的公开插件注册表接入该后端：

- `svod_device::register_device_class` 注册 `"ANE"`，配置为 `has_kernel_backend: false`、`use_buffer_pool: true`，支持的存储数据类型为 `{Float16, Float32, Bool}`，首选计算数据类型为 `Float16`。请求 `0` 以外的设备索引或在没有 ANE 的宿主上打开会返回 `Error::DeviceUnavailable`。
- `DEVICE_FACTORIES.register_graph_planner("ANE", ...)` 注册 `AneGraphPlanner`，使调度缓存和 pre-rangeify 规划无需打开硬件状态即可发现它。
- `DEVICE_FACTORIES.register_factory("ANE", ...)` 构造 `Device::without_kernel(spec, allocator).with_graph_planner(...).with_graph_compiler(...)`。

通过 `SVOD_DEVICE=ANE:0` 或 `DeviceSpec::indexed("ANE", 0)`（`svod_ane::ane_device(0)`）选择该设备。

---

## 纯句柄存储

`AneSurfaceStorage` 封装了一个拥有所有权的 `IOSurfaceRef`（`IoSurfaceHandle`，在 `Drop` 中通过 `CFRelease` 释放），按一维字节寻址的 `IOSurface` 进行分配。

| 属性 | `ANE:0` 上的行为 |
|---|---|
| `supports_views()` | `false` — `Buffer::view` 返回 `Error::Unsupported { op: "view" }` |
| `device_address()` | `Err(Error::Unsupported { op: "device_address" })` — 无平坦虚拟地址（VA） |
| `host_mapped()` | `None` — `_copyin` / `_copyout` 在内部 `RwLock` 保护下通过 `IOSurfaceLock` / `IOSurfaceUnlock` 加锁访问 |
| 跨分配器拷贝 | 对 `CPU` 和 `METAL`，`supports_foreign_copy_from` / `supports_foreign_copy_to` 返回 `true`；`try_copy_from_foreign` 和 `try_copy_to_foreign` 直接在已加锁的 `IOSurface` 与对端存储的 `HostMapped` 指针之间单次拷贝，无需中转 `Vec` |
| 缓冲池与内存规划器 | `BufferPool` 精确匹配 `(spec, size, shape, dtype)`；内存规划器在 `PlannerMode::Arena` 下跳过 `!supports_views()` 缓冲区，在 `PlannerMode::Remap` 下允许精确尺寸、精确形状的整块缓冲区复用 |

---

## 图规划与 MIL `ios18` 降级

### rangeify 前分区

`AneGraphPlanner` 在 `rangeify_with_map` 中于 **`resolve_calls()` 之前**运行，因此高层语义的 `"svod.*"` `Op::Function` 节点仍然完整，而未被展开为底层循环或高维 im2col 图。它将 `ANE:0` 上的静态形状浮点子图划分为 `Op::Call(Op::OpaqueGraph)` 节点，并强制执行以下约束：

- **硬件边界**：非空静态形状、秩 ≤ 5（不包括已匹配步长切片的瞬态内部节点）、单维长度 ≤ 65536，以及卷积核 ≤ 32 / 步幅 ≤ 16（覆盖视觉 CNN、FireRedVAD `K=20` 和 Conformer `K=31`，同时拒绝 DSP 规模的 STFT 卷积，例如 `K=512, stride=160`）。
- **运行时输入端口预算**：每个子图最多 **64** 个非烘焙运行时输入端口（`ANE_MAX_SUBGRAPH_INPUTS`），自底向上传播，从而保证烘焙权重不会触发多余切分，同时深层网络保持在 ANE 硬件 surface 上限之内。
- **菱形边界物化**：为两个或更多不同下游子图区域提供输入的计算节点只物化一次，避免跨子图重复计算。
- **可选规划器控制**（`AnePlannerConfig`）：`min_flops` 计算量下限（默认 `0`）、`bake_weights`（默认 `true`）、`max_subgraph_ops` 软子图算子上限（`0` 表示无限制），以及用于测试回退路径的 `decline`。

### 原生 MIL 降级

`mil.rs` 发射面向 `ios18` 的 CoreML MIL `program(1.3)`。高层算子通过两种防伪造机制直接降级为原生 MIL 算子（绝不匹配不可信的 `CallInfo::name` 字符串）：

- **封闭 `svod-ops` 标记**（经由 `TypeId` 的 `CallInfo::semantic_as::<T>()`），用于回退原语 DAG 随形状、填充、步幅或掩码变化的布局密集型 `Op::Function`（`LinearOp`、`ConvOp`、`SdpaOp`）。
- **结构化 `UOpMatcher` 模板**（基于 `svod_ir::TemplateBuilder` 的 `patterns.rs`），直接在原始原语 UOp 图上匹配代数算子，同时自动覆盖 `svod-tensor` 输出与展开后的 ONNX 子图。

| 匹配的算子 | 机制 | MIL 降级 |
|---|---|---|
| `svod_ops::LinearOp` | 封闭 `SemanticOp` | 将激活展平为 2D `[rows, d_in]`，当权重/偏置折叠为常量时发射原生 `linear`；对于运行时权重回退到 `matmul(transpose_y = true)`（+ `add`） |
| `svod_ops::ConvOp` | 封闭 `SemanticOp` | 带编译期常量权重（`BLOBFILE`）的原生 `conv`；由于 ANE 限制水平方向 `kW <= 15`，将 `K > 15` 的 1D 卷积提升为 2D-H（`[N, C, L, 1]` / `[C_out, C_in/g, K, 1]`）；对非对称或大填充（`pad >= K` 或 `pad > 15`）先以显式 `fill(0.0)` + `concat` 物化，再执行 `pad_type = "valid"` 卷积 |
| `svod_ops::SdpaOp` | 封闭 `SemanticOp` | 在非因果、Q/K/V 具有相同 `[B, H]` 且无常量掩码时，发射 3D `[B*H, Q, D]` 原生 `scaled_dot_product_attention`；对于因果、常量掩码、GQA 头重复或批维度广播的注意力，发射展平为 3D `[B*H, ...]` 的分解形式 `matmul(Q, K^T) * scale + mask -> softmax -> matmul(probs, V)`（以规避 `ANECompiler` 静默丢弃常量 `BLOBFILE` `attn_mask` 的问题及其 4D `B > 1, H > 1` 批量矩阵乘限制） |
| LayerNorm、RMSNorm | `UOpMatcher` | 原生 `layer_norm`（含可选 `gamma`/`beta`） / fp16 安全的缩放 RMSNorm（通过 `u = x / max(|x|)` 避免 `x^2` 在 fp16 下下溢归零，并配合 `eps = 1e-6`） |
| Softmax | `UOpMatcher` | 原生 `softmax` |
| SiLU、GELU（tanh 与精确）、Sigmoid、Tanh | `UOpMatcher` | 原生 MIL 激活函数（`gelu` 根据匹配的 UOp 公式自动选择 `TANH_APPROXIMATION` 或 `EXACT`） |

标准原语算子（`add`、`sub`、`mul`、`real_div`、`maximum`、`pow`、比较、`select`、`relu`、一元数学、`reduce_sum`/`reduce_max`、`reshape`、`transpose`、`slice_by_index`、`pad`、`concat`、`log_softmax` 分解、展开的逐深度 tap-conv 求和，以及 `Reshape(Shrink(Reshape))` 步长切片）也会在被认领的子图内部降级。逐元素算子上的显式 `Op::Expand` 包装会被剥离，使 MIL 使用原生广播而不物化 `tile` 缓冲区。

### 权重烘焙与 `BLOBFILE` 折叠

满足以下任一条件时，外部缓冲区会被归类为烘焙的 `weight_slots`：

1. 该缓冲区已通过 `Tensor::mark_immutable()` / `Buffer::mark_immutable()` 显式封印为不可变（`GraphPlanContext::is_immutable_buffer`）；或
2. 该缓冲区占据封闭 `LinearOp` / `ConvOp`、经 `UOpMatcher` 匹配的 LayerNorm / RMSNorm 或展开 tap-conv 的结构性权重/偏置槽位，且未在子图其他位置作为动态激活使用。

烘焙权重上的视图链（`Reshape`、`Permute`、`Shrink`、`Expand`、`Flip`、`Cast`）会在编译期折叠为 64 字节对齐的 fp16 BlobFile v2 数据块，写入 `@model_path/weights/weight.bin`（`BLOBFILE`），单个折叠张量上限为 **128 MiB**（`MAX_FOLDED_WEIGHT_BYTES`）。

---

## `e5rt` 编译、执行与缓存

### 编译与磁盘缓存

`AneGraphCompiler` 通过 Espresso `e5rt` 编译 MIL 子图，将 `e5rt_e5_compiler_options_set_compute_device_types_mask` 设为 `0x4`（仅 ANE），并在导出 `e5rt_e5_compiler_options_set_enable_reshape_with_minimal_allocations` 时启用最小分配 reshape 优化。

产物和编译好的 E5 bundle 同时在进程内与磁盘上缓存，键为 MIL 文本与打包 `weight.bin` 的 64 字符 SHA-256 十六进制摘要：

```text
<cache_root>/<64-char sha256>/
├── .compile.lock               # 跨进程文件锁
├── bundle_path.txt             # 编译后 E5 bundle 的缓存路径
├── e5_cache/                   # e5rt 编译器 bundle 缓存目录
└── model.mlmodelc/
    ├── model.mil
    └── weights/weight.bin
```

`<cache_root>` 依次解析为 `AneCompilerConfig::cache_dir`、`$SVOD_ANE_CACHE_DIR`，否则为 `~/.cache/svod/ane`。同一摘要的并发编译在进程内（按摘要 single-flight）和跨进程（`.compile.lock`）都会串行化，文件则通过临时文件重命名原子写入。热启动时会直接通过 `e5rt_program_library_create` 加载 `bundle_path.txt`，跳过 MIL 前端编译器；若缓存的 bundle 加载失败，则删除 `bundle_path.txt` 并重新编译该子图。

### 执行、暂存与流批处理

- **每计划重放状态**：`AneCompiledGraph::new_replay_state` 会铸造一个持有独立 `E5ComputeOp`、`E5IoPort` 和 `SharedE5Stream` 的 `AneReplayState`。`ExecutionPlan::replicate()` 为每个副本铸造全新的重放状态，确保并发副本绝不共享可变的 `e5rt` 流状态。
- **零拷贝与暂存端口**：字节大小与 `e5rt` 报告的 `E5PortLayout` 匹配的紧凑 `Float16` 缓冲区会直接零拷贝绑定到 `E5IoPort`。`Float32`、`Bool` 或按 64 字节行跨距对齐的端口使用专用的暂存 `IOSurface`；Apple Silicon macOS 上的 `f32 <-> f16` 暂存使用内联 AArch64 NEON（`fcvtn`/`fcvtn2` 与 `fcvtl`/`fcvtl2`）以及快速的逐行跨距打包器。
- **流批处理（`AneStreamExecutor`）**：计划中连续的 `AneCompiledGraph` 操作会被编码进同一个缓存的 `e5rt_execution_stream`（`SharedE5Stream`）。当中间缓冲区在批次之外不可见，且生产者与消费者端口具有兼容的 `IOSurface` 布局时，下游输入端口直接绑定到生产者的片上暂存 `IOSurface`，避免 CPU 侧的 `f16 <-> f32` 往返转换。
- **QoS 与预绑定**：当 `Espresso.framework` 导出对应符号时，新建的流会自动通过 `e5rt_execution_stream_set_quality_of_service` 设置 `QOS_CLASS_USER_INTERACTIVE`（`0x21`），并在编码完成后调用 `e5rt_execution_stream_prewire_in_use_allocations`。

---

## 环境变量

| 变量 | 默认值 | 作用 |
|---|---|---|
| `SVOD_DEVICE` | `CPU` | 设为 `ANE:0` 以面向 Apple Neural Engine |
| `SVOD_ANE_CACHE_DIR` | `~/.cache/svod/ane` | 重定位磁盘上的 MIL 产物与已编译 E5 bundle 缓存目录 |
| `SVOD_MEMORY_PLANNER` | `arena` | 设为 `remap` 可对不支持视图的 `IOSurface` 中间缓冲区启用精确尺寸、精确形状的整块缓冲区复用 |

---

## 测试与示例

```bash
# 宿主侧 MIL 降级、权重打包与规划器单元测试（Linux 与 macOS）
cargo test -p svod-ane --lib

# 硬件集成测试与 svod-conformance 一致性套件（Apple Silicon macOS）
cargo test -p svod-ane --features hw-tests

# ANE:0 上的 ONNX 一致性测试套件（Apple Silicon macOS）
cargo test -p svod-ane --features onnx-conformance --test onnx_conformance

# 自动检测硬件的工作区测试脚本（加上 --require ane 可在缺失时失败）
scripts/test-hw.sh
scripts/test-hw.sh --require ane --onnx

# ANE:0 上的端到端模型推理
SVOD_DEVICE=ANE:0 cargo run -p svod-examples --release --bin gigaam_infer -- audio.wav
```
