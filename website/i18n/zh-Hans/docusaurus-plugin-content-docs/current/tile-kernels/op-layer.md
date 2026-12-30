---
sidebar_label: 算子层
---

# 算子层 {#op-layer}

`svod_tk::ops` 是模型调用的接口。每个算子都返回惰性 `Tensor`。当设备、数据类型和形状适合某个内核时，由 tk 内核计算；否则算子自行构建等价的计算图。模型从不检查内核是否适用，也从不填充到 tile 大小。

```rust
pub fn linear(x: &Tensor, w: &Tensor, opts: Linear) -> Result<Tensor>;
pub fn conv2d(x: &Tensor, w: &Tensor, opts: Conv) -> Result<Tensor>;
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, opts: Attn) -> Result<Tensor>;
pub fn attention_packed(qkv: &Tensor, heads: usize, kv_heads: usize, opts: Attn) -> Result<Tensor>;
pub fn heads(qkv: &Tensor, opts: Qkv) -> Result<(Tensor, Tensor, Tensor)>;
pub fn layer_norm(x: &Tensor, w: &Tensor, b: Option<&Tensor>, eps: f64) -> Result<Tensor>;
pub fn add_layer_norm(x: &Tensor, residual: &Tensor, w: &Tensor, b: Option<&Tensor>, eps: f64)
    -> Result<(Tensor, Tensor)>;
pub fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor>;
pub fn add_rms_norm(x: &Tensor, residual: &Tensor, w: &Tensor, eps: f64) -> Result<(Tensor, Tensor)>;
pub fn nearest(x: &Tensor, c: &Tensor, opts: Nearest) -> Result<(Tensor, Tensor)>;
pub fn k_nearest(x: &Tensor, c: &Tensor, k: impl Into<SInt>, opts: Nearest) -> Result<(Tensor, Tensor)>;
pub fn k_nearest_reranked(x: &Tensor, c: &Tensor, k: impl Into<SInt>, opts: Nearest, rerank: Rerank)
    -> Result<(Tensor, Tensor)>;
pub fn supported(device: &DeviceSpec) -> bool;
pub fn chosen() -> Option<Chosen>;
```

| 算子 | 形状 | 选项 |
|---|---|---|
| `attention` | `q [B, T, H, D]`, `k`/`v [B, Tk, H_kv, D]` → `[B, T, H, D]` | `Attn { causal, keys, window, chunk, seg_start, cache, splits, scale, bias }` |
| `attention_packed` | `qkv [B, T, (H + 2·H_kv)·D]` → `[B, T, H, D]` | 不带缓存的 `Attn`；`heads`、`kv_heads` |
| `linear` | `x [lead..., K]`, `w [N, K]` → `[lead..., N]` | `Linear { bias, act, gated, residual, scale, rope }`；门控的 `w` 为 `[2N, K]` |
| `conv2d` | `x [B, H, W, Cin]`, `w [Cout, kh, kw, Cin / groups]` → `[B, Ho, Wo, Cout]` | `Conv { stride, pad, dilation, groups, bias, act, residual, scale, out_dtype }`；1×1 卷积即 `linear` |
| `heads` | `qkv [B, T, (H + 2·H_kv)·D]` → `q`, `k`, `v` | `Qkv { heads, kv_heads, head_dim, q_norm, k_norm, eps, rope }` |
| `layer_norm`, `rms_norm` | `x [..., D]`, `w`/`b [D]` | `add_*` 接收与 `x` 同形的 `residual`，返回 `(x + residual, norm)` |
| `nearest`、`k_nearest`、`k_nearest_reranked` | `x [N, D]`、`c [M, D]` → f32 分数和 i32 索引，`[N]`（`nearest`）或 `[N, k]` | `Nearest { metric, row_floor, col_floor, groups }`；重排序搜索另有 `Rerank { margin, x8, c8, search }` |

`Linear::scale` 在加上残差之前乘以激活后的值：`scale·act(x·wᵀ + bias) + residual`，因此 Conformer 的半步 `x + 0.5·ffn(x)` 只需一个 GEMM。

`Linear::rope` 是 `Rotary { cos, sin, heads, head_dim, norm }`（`norm` 为 `[heads·head_dim]` 权重和 `eps`：每个被旋转的头在旋转前做 RMS 归一化，要求 tile 只有一个 warp 列（`GemmCfg::carries`：其 warp 持有整行）；表也可以是按 token 的 `[B, T, 1, head_dim/2]`，仅限静态 batch）：对 `x [B, T, K]`，输出的前 `heads` 个宽 `head_dim` 列的头在加偏置之后用 `[1, T, 1, head_dim/2]` 的 `(cos, sin)` 表旋转，头的两半按 `apply_rotary_emb` 的方式配对。与激活、残差或缩放同时使用时，整个 linear 在计算图上运行。否则，当表与 `x` 的 dtype 相同且一个 tile 的每个 warp 持有完整的头时，GEMM 在存储时完成旋转；不满足时运行普通 GEMM，由计算图旋转其输出。之后 `attention_packed` 原地读取这种投影的查询、键和值，而 `heads` 会把它们拷贝出来。

`Attn::keys` 可以是 `KeyMask::None`、`KeyMask::Lens(&lens)`（`[B]` 有效键数）或 `KeyMask::Bool(&mask)`（`[B, Tk]`，被关注处为 true）。`Attn::cache` 接收 `Cache { head_start, kv_heads, row_map, appended, app_lens }`，而 `appended` 要求 `KeyMask::Lens`。`Attn::chunk` 是分块注意力（`Chunk { size, left, right }`）。`Attn::scale` 默认为 `1/√D`。`Attn::bias`（`[B, H, T, Tk]` 或 `[1, H, T, Tk]`，与数据流同一 dtype）在掩码之前加到缩放后的分数上，例如 WavLM 的相对位置偏置。`Qkv::rope` 是 `[1, T, 1, D/2]`（按位置）或 `[B, T, 1, D/2]`（按 token）的 `(cos, sin)`。掩码的说明见[注意力内核](./kernel-library#flash-attention)。

## 内核还是计算图 {#kernel-or-graph}

决策是 `ops::shape` 中的纯函数 `fn(planner, dtypes, extents, …) -> Plan<Cfg>`，因此可以在没有 GPU 的主机上测试（`test/unit/ops_plan.rs`）。`Plan::Kernel(configs)` 持有排序后的配置；[调优器](./tuning)测量其中最先能编译且不溢出的配置（若每个都溢出，则测量最先能编译的那些：溢出从不会让算子退回计算图）。`Plan::Graph(Fallback)` 说明为什么运行计算图，规划器日志会写出该原因（`RUST_LOG=svod_tk::plan=debug`）。

| `Fallback` | 何时出现 |
|---|---|
| `Target` | 张量不在默认设备上，设备没有 tk 内核（`config::has_kernels`：sm_80 以下的 CUDA、Metal、CPU），或其目标未报告 SM 数量 |
| `Dtype` | 任一操作数为 f32，或操作数没有共享同一种带矩阵核心的 16 位类型（`nearest` 和 `k_nearest` 也接受 i8 行，每行缩放系数为 1）。`conv2d`：输出类型既不是输入类型也不是 f32，或残差不是该类型 |
| `Symbolic` | 除绑定的首维之外还有符号维度（对 `linear` 而言，符号化的 `N` 也算） |
| `Shape` | `linear`：`N` 不是 8 的倍数或没有行。`conv2d`：`groups > 1`、`Cin` 不是 16 的倍数、`Cout` 不是 8 的倍数或输出为空。`attention`：没有适合 `D` 的配置（在 sm_86 上，32、48、64、128 和 256 能规划，40 不能）或存在空维度。`heads`：`D` 不是 16..=256 范围内的 2 的幂。归一化：`D` 不是 256..=2048 范围内 256 的倍数 |
| `Config` | 没有合适的 tile 配置。对 `linear` 而言，`K` 不是 16 的倍数 |

当追加行比所有配置的键块都宽时，`attention` 也会走计算图。

`ops::chosen()` 以值的形式返回本线程最后一个算子的决策：`Chosen::Kernel { op, family, cfg }` ——内核名（`family`）与其所选配置的 Debug 文本（`cfg`，其中也标明 nearest 选择的路径：得分矩阵、队列、拆分），或 `Chosen::Graph { op, why }`。`k_nearest_reranked` 的记录是关于其搜索的：获胜行的 dtype 及其配置。

:::note[为什么 f32 保留计算图]
内核接受 16 位操作数（最近邻搜索还接受 8 位整数）。把 f32 模型向下转换会用大约三位十进制精度换取速度，因此算子层把这个选择留给模型的数据类型。`k_nearest_reranked` 是保留 f32 数值的例外：它以 8 位或 f16 搜索各行（`Quantized`，携带其 `QuantScheme::Row` 缩放方案；`Rerank`），为每行保留最小的 `k + margin` 个（默认 16），再按原样给出的行以 f32 重新评分。`Rerank::search` 指明搜索所用的行（`Search::Int8`、`Search::Half(f16)`，或 `Search::Auto` 取两者中更快的——谁胜出记录在该算子的 `chosen()` 里）。被搜索排在 `k + margin` 之后的近邻会被遗漏。
:::

## 批次变量 {#batch-variables}

当操作数的第 0 维绑定到运行时变量时，它可以是符号维度。该变量可以是 JIT 的 `batch_var`，也可以是带最小值和最大值的 `DefineVar`/有界 `Param`。此时内核在网格 z 维上按实际数量启动，缓冲区按最大值分配。输出按容量分配，并在形状中保留符号维度（`Tensor::empty_dynamic_spec`）。因此下一个内核直接绑定已实现的缓冲区本身，不会为了缩小它而产生拷贝。其他任何符号维度都是 `Fallback::Symbolic`。

## 错误 {#errors}

`Err` 只用于计算图算子同样会拒绝的情况，外加内核构建失败：

| `ops::Error` | 含义 |
|---|---|
| `Shape { op, operand, got, expected }` | 某个操作数的形状不适合该算子 |
| `Dtype { op, operand, got, want }` | `w`（或 `k`、`v`、归一化权重、rope 表）的数据类型与输入不同 |
| `Heads { op, heads, kv_heads }` | `heads` 不是 `kv_heads` 的倍数 |
| `NoScores { op }` | 最近邻搜索请求了 `k = 0` |
| `Unbound { op, got }` | `k` 既不是计数也不是绑定的变量 |
| `Graph { op, source }` | 构建计算图回退失败 |
| `Launch { op, source }` | 降级或绑定内核失败 |

## 在模型中 {#in-a-model}

Nemotron-3-Diarization 的自注意力，摘自 `crates/model/src/nemotron_diar/model.rs`：一次堆叠的 QKV 投影、带 RoPE 的融合前处理、在键长度约束下的注意力，以及在尾处理中加上残差的输出投影。

```rust
fn forward(&self, x: &Tensor, rope: &(Tensor, Tensor), key_lens: &Tensor, residual: &Tensor) -> Result<Tensor> {
    let (b, s, d) = (x.dim(0)?, x.dim(1)?, x.dim_const(2)?);
    let qkv = ops::linear(x, &self.qkv_weight, ops::Linear::default())?;
    let (cos, sin) = rope;
    let split = Qkv {
        heads: self.num_heads,
        kv_heads: self.num_heads,
        head_dim: d / self.num_heads,
        q_norm: None,
        k_norm: None,
        eps: 0.0,
        rope: Some((cos, sin)),
    };
    let (q, k, v) = ops::heads(&qkv, split)?;
    let opts = Attn { keys: KeyMask::Lens(key_lens), ..Attn::default() };
    let out = ops::attention(&q, &k, &v, opts)?;
    project(&self.o_proj, &out.try_reshape([b, s, SInt::Const(d)])?, Act::None, Some(residual))
}
```

`project` 是带有该层偏置、激活函数和可选残差的 `ops::linear`。同一文件中的 LayerNorm 通过 `ops::layer_norm` 运行。
