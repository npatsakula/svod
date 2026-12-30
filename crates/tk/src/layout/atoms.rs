//! Vendor fragment layouts.

use super::Dim::{Col, Lane, Reg, Row};
use super::Layout;

/// Lane bits 0..4 walking the 16 rows.
const LANE_ROWS16: [[u32; 2]; 4] = [[1, 0], [2, 0], [4, 0], [8, 0]];

/// NVIDIA `mma.sync.m16n8k16` 16×16 register tile (tk `rt_base`, `LaneMap::MmaSync`),
/// `g = L>>2, t = L&3`: `row = g + 8·((j/2)%2), col = 2t + j%2 + 8·(j/4)`. Registers
/// `0..4` / `4..8` are the two [`mma_sync_c`] n-halves; the whole tile is the PTX A
/// fragment `a0..a7`; read transposed it holds the two [`mma_sync_b`] fragments
/// `{0,1,4,5}` / `{2,3,6,7}`.
pub fn mma_sync_16x16() -> Layout {
    mma_sync_c().product(&Layout::identity(Reg, 2, Col))
}

/// PTX `mma.m16n8k16` A fragment (16×16, M×K): the [`mma_sync_16x16`] tile itself.
pub fn mma_sync_a() -> Layout {
    mma_sync_16x16()
}

/// PTX `mma.m16n8k16` B fragment (16×8, K×N): `k = 2t + b%2 + 8·(b/2), n = g`.
pub fn mma_sync_b() -> Layout {
    Layout::from_bases(
        [(Row, 16), (Col, 8)],
        &[(Reg, &[[1, 0], [8, 0]]), (Lane, &[[2, 0], [4, 0], [0, 1], [0, 2], [0, 4]])],
    )
}

/// A 16-bit fragment read as bytes: each element two 8-bit ones side by side
/// along `dim`, the low bit a register's. An 8-bit operand whose lanes hold
/// the bytes of the 16-bit one's registers is the 16-bit layout so, twice as
/// deep (NVIDIA's `m16n8k32` s8 and CDNA's `16x16x32` i8 fragments).
pub fn bytes(l: &Layout, dim: super::Dim) -> Layout {
    Layout::identity(Reg, 2, dim).product(l)
}

/// PTX `mma.m16n8k32` s8 A fragment (16×32, M×K): [`mma_sync_a`] in bytes,
/// `row = g + 8·((j/4)%2), col = 4t + j%4 + 16·(j/8)`.
pub fn mma_sync_a8() -> Layout {
    bytes(&mma_sync_a(), Col)
}

/// PTX `mma.m16n8k32` s8 B fragment (32×8, K×N): [`mma_sync_b`] in bytes,
/// `k = 4t + b%4 + 16·(b/4), n = g`.
pub fn mma_sync_b8() -> Layout {
    bytes(&mma_sync_b(), Row)
}

/// PTX `mma.m16n8k16` C/D fragment (16×8, M×N): `row = g + 8·(c/2), col = 2t + c%2`.
pub fn mma_sync_c() -> Layout {
    Layout::from_bases(
        [(Row, 16), (Col, 8)],
        &[(Reg, &[[0, 1], [8, 0]]), (Lane, &[[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]])],
    )
}

/// The accumulator of a warpgroup `wgmma.mma_async.m64nNk16` as one warp of the
/// four holds it: its 16 rows of the 64, the columns in [`mma_sync_c`] blocks of
/// eight by register quads: `row = g + 8·((j/2)%2), col = 2t + j%2 + 8·(j/4)`.
pub fn wgmma_c(n: u32) -> Layout {
    mma_sync_c().product(&Layout::identity(Reg, n / 8, Col))
}

/// The A operand of a warpgroup product held in registers, as one warp holds
/// it: its 16 rows of the 64 as the [`mma_sync_a`] fragment.
pub fn wgmma_a() -> Layout {
    mma_sync_a()
}

/// The registers one `ldmatrix.sync.aligned.m8n8.x4[.trans].b16` fills: each lane gets
/// a pair `(L/4, 2(L%4) + e)` of every 8×8 matrix (transposed under `.trans`), and
/// register pair `p` is matrix `p` of the lanes' addressing order (TL, BL, TR, BR)
/// — plain, or with the middle two swapped under `.trans` (ThunderKittens `ldsm4t`).
/// Plain equals [`mma_sync_16x16`], `.trans` its transpose.
pub fn ldmatrix_x4(trans: bool) -> Layout {
    let m8 = Layout::from_bases(
        [(Row, 8), (Col, 8)],
        &[(Reg, &[[0, 1]]), (Lane, &[[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]])],
    );
    let words: &[[u32; 2]] = if trans { &[[0, 1], [1, 0]] } else { &[[1, 0], [0, 1]] };
    let m8 = if trans { m8.transpose() } else { m8 };
    m8.product(&Layout::from_bases([(Row, 2), (Col, 2)], &[(Reg, words)]))
}

/// The bytes one plain `ldmatrix.x4` fills over a 16×32 tile of 8-bit
/// elements: [`ldmatrix_x4`]`(false)` in bytes, each lane's 32-bit register
/// four consecutive bytes of a row (the hardware moves 16-bit pairs; the
/// transposing form has no 8-bit counterpart before sm_100).
pub fn ldmatrix_x4_bytes() -> Layout {
    bytes(&ldmatrix_x4(false), Col)
}

/// The `ldmatrix.x4` addressing: lane `L` supplies the 16-byte row `L % 16` at column
/// `8·(L/16)`, so lanes `8m..8m+8` address matrix `m` = TL, BL, TR, BR.
#[cfg(test)]
pub(crate) fn ldmatrix_x4_rows() -> Layout {
    Layout::from_bases([(Row, 16), (Col, 16)], &[(Lane, &[[1, 0], [2, 0], [4, 0], [8, 0], [0, 8]])])
}

/// The registers one wave32 `global_load_tr_b128` fills: each group of eight
/// lanes reads eight 16-byte rows and receives them transposed, lane `k` of the
/// group taking element `k` of every row (`ldmatrix.trans` per group). With the
/// four 8×8 blocks of a 16×16 tile addressed in [`global_tr_rows`] order, lane
/// `L` holds column `L % 16` at rows `8·(L/16) + j`: the RDNA4 WMMA B fragment,
/// [`strided`]`(8, 32)` read transposed.
pub fn global_tr_b128() -> Layout {
    strided(8, 32).transpose()
}

/// Its addressing: lane `L` supplies the 16-byte row `L % 8 + 8·(L/16)` at
/// column `8·((L/8) % 2)`, so lane groups `0..8`, `8..16`, `16..24`, `24..32`
/// read the TL, TR, BL, BR blocks.
pub fn global_tr_rows() -> Layout {
    Layout::from_bases([(Row, 16), (Col, 16)], &[(Lane, &[[1, 0], [2, 0], [4, 0], [0, 8], [8, 0]])])
}

/// tk `LaneMap::Strided { stride }` on a 16×16 tile over `lanes` lanes: `row = L % 16,
/// col = (L / 16)·stride + j`, `j < stride` (`j < 16` at `stride = 0`, where every
/// lane-group holds the same K run and the high lane bits are free).
pub fn strided(stride: u32, lanes: u32) -> Layout {
    let regs = if stride == 0 { 16 } else { stride };
    assert!(stride == 0 || lanes / 16 * stride == 16, "strided({stride}, {lanes}) does not cover 16x16");
    let reg: Vec<[u32; 2]> = (0..regs.trailing_zeros()).map(|i| [0, 1 << i]).collect();
    let lane: Vec<[u32; 2]> =
        LANE_ROWS16.into_iter().chain((0..(lanes / 16).trailing_zeros()).map(|i| [0, stride << i])).collect();
    Layout::from_bases([(Row, 16), (Col, 16)], &[(Reg, &reg), (Lane, &lane)])
}

/// CDNA `v_mfma_f32_16x16x16_bf16` A operand (M×K): `row = L % 16, k = 4·(L/16) + j`.
/// B (K×N) and the C/D accumulator (M×N: `row = 4·(L/16) + j, col = L % 16`) are its
/// [`Layout::transpose`].
pub fn mfma_16x16x16() -> Layout {
    strided(4, 64)
}

/// CDNA `v_mfma_i32_16x16x32_i8` A operand (16×32, M×K): [`mfma_16x16x16`]
/// in bytes, `row = L % 16, k = 8·(L/16) + j`; B is its transpose, the
/// accumulator [`mfma_16x16x16`]'s.
pub fn mfma_16x16x32_i8() -> Layout {
    bytes(&mfma_16x16x16(), Col)
}

/// CDNA `v_mfma_f32_32x32x8_bf16` A operand (32×8, M×K): `row = L % 32, k = 4·(L/32) + j`;
/// B (K×N) is its transpose.
pub fn mfma_32x32x8_a() -> Layout {
    Layout::from_bases(
        [(Row, 32), (Col, 8)],
        &[(Reg, &[[0, 1], [0, 2]]), (Lane, &[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4]])],
    )
}

/// CDNA `v_mfma_f32_32x32x8_bf16` C/D accumulator (32×32): 16 f32 per lane in four
/// groups of four rows, `row = 8·(j/4) + 4·(L/32) + j%4, col = L % 32` (CK
/// `xdlops_gemm.hpp`: rows unmerge as `groups × input blocks × group size`).
pub fn mfma_32x32x8_c() -> Layout {
    Layout::from_bases(
        [(Row, 32), (Col, 32)],
        &[(Reg, &[[1, 0], [2, 0], [8, 0], [16, 0]]), (Lane, &[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [4, 0]])],
    )
}

/// RDNA3 WMMA f32 accumulator (`LaneMap::Interleaved`): `row = 2j + L/16, col = L % 16`.
pub fn wmma_gfx11_acc() -> Layout {
    Layout::from_bases(
        [(Row, 16), (Col, 16)],
        &[(Reg, &[[2, 0], [4, 0], [8, 0]]), (Lane, &[[0, 1], [0, 2], [0, 4], [0, 8], [1, 0]])],
    )
}

/// RDNA3 WMMA input: the replicated `strided(0, 32)`, lanes `L` and `L + 16` identical.
pub fn wmma_gfx11_input() -> Layout {
    strided(0, 32)
}

/// RDNA4 WMMA operand: `strided(8, 32)`; the accumulator is its transpose.
pub fn wmma_gfx12() -> Layout {
    strided(8, 32)
}

/// Apple `simdgroup_matrix<T, 8, 8>` (`LaneMap::SimdgroupMatrix`):
/// `row = 4·((L/16)%2) + (L/2)%4, col = 4·((L/8)%2) + 2·(L%2) + j`. B operand and
/// accumulator; the A operand is its transpose.
pub fn simdgroup_8x8() -> Layout {
    Layout::from_bases([(Row, 8), (Col, 8)], &[(Reg, &[[0, 1]]), (Lane, &[[0, 2], [1, 0], [2, 0], [0, 4], [4, 0]])])
}

/// Single-lane (`wave = 1`) row-major register tile of `rows × cols` elements:
/// `reg = r · cols + c` with zero lane bits. Used by CPU SIMD/matrix atoms.
pub fn row_major_regs(rows: u32, cols: u32) -> Layout {
    debug_assert!(rows.is_power_of_two() && cols.is_power_of_two());
    let bases: Vec<[u32; 2]> = (0..cols.trailing_zeros())
        .map(|i| [0, 1 << i])
        .chain((0..rows.trailing_zeros()).map(|i| [1 << i, 0]))
        .collect();
    Layout::from_bases([(Row, rows), (Col, cols)], &[(Reg, &bases)])
}

/// Single-lane (`wave = 1`) column-major register tile of `rows × cols` elements:
/// `reg = c · rows + r` with zero lane bits (its transpose is `row_major_regs(cols, rows)`).
pub fn col_major_regs(rows: u32, cols: u32) -> Layout {
    row_major_regs(cols, rows).transpose()
}
