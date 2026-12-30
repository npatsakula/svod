---
sidebar_label: Слой операций
---

# Слой операций {#op-layer}

`svod_tk::ops` — то, что вызывают модели. Каждая операция возвращает ленивый `Tensor`. Когда
устройство, типы данных и формы подходят ядру, результат вычисляет ядро tk. Иначе операция
сама строит эквивалентный граф. Модель никогда не проверяет, применимо ли ядро, и никогда не
дополняет данные до размера тайла.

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

| Операция | Формы | Опции |
|---|---|---|
| `attention` | `q [B, T, H, D]`, `k`/`v [B, Tk, H_kv, D]` → `[B, T, H, D]` | `Attn { causal, keys, window, chunk, seg_start, cache, splits, scale, bias }` |
| `attention_packed` | `qkv [B, T, (H + 2·H_kv)·D]` → `[B, T, H, D]` | `Attn` без кэша; `heads`, `kv_heads` |
| `linear` | `x [lead..., K]`, `w [N, K]` → `[lead..., N]` | `Linear { bias, act, gated, residual, scale, rope }`; gated `w` имеет форму `[2N, K]` |
| `conv2d` | `x [B, H, W, Cin]`, `w [Cout, kh, kw, Cin / groups]` → `[B, Ho, Wo, Cout]` | `Conv { stride, pad, dilation, groups, bias, act, residual, scale, out_dtype }`; свёртка 1×1 — это `linear` |
| `heads` | `qkv [B, T, (H + 2·H_kv)·D]` → `q`, `k`, `v` | `Qkv { heads, kv_heads, head_dim, q_norm, k_norm, eps, rope }` |
| `layer_norm`, `rms_norm` | `x [..., D]`, `w`/`b [D]` | `add_*` принимают `residual` той же формы, что `x`, и возвращают `(x + residual, norm)` |
| `nearest`, `k_nearest`, `k_nearest_reranked` | `x [N, D]`, `c [M, D]` → оценки f32 и индексы i32, `[N]` (`nearest`) или `[N, k]` | `Nearest { metric, row_floor, col_floor, groups }`; переранжируемому поиску также `Rerank { margin, x8, c8, search }` |

`Linear::scale` умножает значение после активации до прибавления residual:
`scale·act(x·wᵀ + bias) + residual`, так что полушаг Conformer `x + 0.5·ffn(x)` — это один GEMM.

`Linear::rope` — это `Rotary { cos, sin, heads, head_dim, norm }` (`norm`, вес `[heads·head_dim]` и `eps`, RMS-нормирует каждую поворачиваемую голову перед поворотом, на тайле с одним столбцом варпов (`GemmCfg::carries`: его варпы держат целые строки); таблицы могут быть и `[B, T, 1, head_dim/2]`, по токену, при статическом батче): первые `heads` голов выхода по
`head_dim` столбцов поворачиваются после смещения таблицами `(cos, sin)` формы
`[1, T, 1, head_dim/2]`, две половины головы спариваются так же, как в `apply_rotary_emb`, для
`x [B, T, K]`. Рядом с активацией, residual или масштабом весь linear выполняется на графе. Иначе
GEMM поворачивает их при записи, когда таблицы имеют тип `x` и тайл держит целые головы на варп,
а если нет, работает обычный GEMM и выход поворачивает граф. Затем `attention_packed` читает
запросы, ключи и значения такой проекции на месте, тогда как `heads` скопировал бы их.

`Attn::keys` — это `KeyMask::None`, `KeyMask::Lens(&lens)` (`[B]` — число валидных ключей) или
`KeyMask::Bool(&mask)` (`[B, Tk]`, true там, где ключ учитывается). `Attn::cache` принимает
`Cache { head_start, kv_heads, row_map, appended, app_lens }`, причём `appended` требует
`KeyMask::Lens`. `Attn::chunk` — блочное внимание (`Chunk { size, left, right }`).
`Attn::scale` по умолчанию равен `1/√D`. `Attn::bias` (`[B, H, T, Tk]` или `[1, H, T, Tk]` в
типе потока) прибавляется к масштабированным оценкам до масок, как относительное позиционное
смещение WavLM. `Qkv::rope` — это `(cos, sin)` формы `[1, T, 1, D/2]` (по позиции) или
`[B, T, 1, D/2]` (по токену). Маски описаны вместе с
[ядром внимания](./kernel-library#flash-attention).

## Ядро или граф {#kernel-or-graph}

Решение — чистая функция в `ops::shape`, `fn(planner, dtypes, extents, …) -> Plan<Cfg>`, поэтому
оно тестируется на хосте без GPU (`test/unit/ops_plan.rs`). `Plan::Kernel(configs)` содержит
ранжированные конфигурации; [тюнер](./tuning) замеряет первые, которые компилируются без
вытеснения регистров (или, если вытесняют все, первые, которые компилируются: вытеснение никогда
не отправляет операцию в граф). `Plan::Graph(Fallback)` говорит, почему работает граф, и журнал
планировщика это называет (`RUST_LOG=svod_tk::plan=debug`).

| `Fallback` | Когда |
|---|---|
| `Target` | Тензор не на устройстве по умолчанию, у устройства нет ядер tk (`config::has_kernels`: CUDA ниже sm_80, Metal, CPU) или его цель не сообщает число SM |
| `Dtype` | Какой-либо операнд в f32, или операнды не имеют общего 16-битного типа с матричным ядром (`nearest` и `k_nearest` принимают также строки i8, каждая с масштабом 1). `conv2d`: тип выхода, отличный от типа входа и от f32, или residual не в этом типе |
| `Symbolic` | Символьна размерность, отличная от связанной ведущей (для `linear` — также символьное `N`) |
| `Shape` | `linear`: `N` не кратно 8 или нет строк. `conv2d`: `groups > 1`, `Cin` не кратно 16, `Cout` не кратно 8 или пустой выход. `attention`: ни одна конфигурация не подходит для `D` (на sm_86 планируются 32, 48, 64, 128 и 256, а 40 — нет) или пустая размерность. `heads`: `D` не степень двойки в 16..=256. Нормализации: `D` не кратно 256 в 256..=2048 |
| `Config` | Ни одна тайловая конфигурация не подходит. Для `linear` — `K` не кратно 16 |

`attention` также уходит на граф, когда добавленных строк больше, чем вмещает блок ключей любой
конфигурации.

`ops::chosen()` возвращает решение последней операции этого потока как значение рядом с
вернёнными тензорами: `Chosen::Kernel { op, family, cfg }` — имя ядра (`family`) и Debug-текст
выбранной конфигурации (`cfg`, он называет и путь nearest-выбора: матрица счётов, очередь,
деления) — либо `Chosen::Graph { op, why }`. Запись `k_nearest_reranked` — о её поиске: dtype
победивших строк рядом с его конфигурацией.

:::note[Почему f32 остаётся на графе]
Ядра принимают 16-битные операнды (а для поиска ближайших соседей — 8-битные целые). Приведение
модели в f32 вниз обменяло бы около трёх десятичных знаков точности на скорость, поэтому слой
операций оставляет этот выбор за типом данных модели. Исключение, сохраняющее числа f32, —
`k_nearest_reranked`: он ищет по строкам в 8 битах или f16 (`Quantized` со своей шкалой
`QuantScheme::Row`, `Rerank`), оставляет для каждой строки `k + margin` наименьших (по умолчанию
16) и заново оценивает их в f32 по строкам в исходном виде. `Rerank::search` называет строки
(`Search::Int8`, `Search::Half(f16)` или `Search::Auto`, более быстрая из двух — которая победила,
показывает запись операции в `chosen()`). Сосед, которого поиск ставит дальше `k + margin`,
теряется.
:::

## Переменные батча {#batch-variables}

Размерность 0 операнда может быть символьной, если она связана с переменной времени
выполнения. Такая переменная — либо `batch_var` из JIT, либо `DefineVar`/ограниченный `Param` с
минимумом и максимумом. Тогда ядро запускается на живое количество по оси z сетки, а его буферы
рассчитаны на максимум. Выходы выделяются на полную ёмкость с сохранением символьной размерности
в форме (`Tensor::empty_dynamic_spec`). Поэтому следующее ядро привязывает сам реализованный
буфер, и копия для его сжатия не делается. Любая другая символьная размерность — это
`Fallback::Symbolic`.

## Ошибки {#errors}

`Err` зарезервирован для того, что отверг бы и графовый вариант операции, плюс неудачная сборка
ядра:

| `ops::Error` | Значение |
|---|---|
| `Shape { op, operand, got, expected }` | Форма операнда не подходит операции |
| `Dtype { op, operand, got, want }` | `w` (или `k`, `v`, веса нормализации, таблицы rope) по типу отличается от входа |
| `Heads { op, heads, kv_heads }` | `heads` не кратно `kv_heads` |
| `NoScores { op }` | Поиск ближайших запрошен с `k = 0` |
| `Unbound { op, got }` | `k` — не число и не связанная переменная |
| `Graph { op, source }` | Не удалось построить графовый запасной вариант |
| `Launch { op, source }` | Не удалось понизить или привязать ядро |

## В модели {#in-a-model}

Self-attention из Nemotron-3-Diarization, `crates/model/src/nemotron_diar/model.rs`: одна общая
проекция QKV, слитый пролог с RoPE, внимание с длинами ключей и выходная проекция с residual в
эпилоге.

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

`project` — это `ops::linear` со смещением слоя, функцией активации и необязательным residual.
Тот же файл пропускает свои LayerNorm через `ops::layer_norm`.
