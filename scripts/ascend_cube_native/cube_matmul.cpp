// Native Ascend C Cube reference for Milestone 3: f32 C[M, N] = A[M, K] * B[K, N].
//
// A[M, K] is row-major with row pitch `lda`, B[K, N] row-major with row pitch
// `ldb`, C[M, N] row-major. M and N are multiples of 16; `k` is any positive
// size that is a multiple of CUBE_TILE_K. K tails are not handled here: the
// host pads K with zero columns/rows and passes the padded size.
//
// One AIC-only kernel, one output tile per block iteration, single-buffered
// and synchronous: GM -> L1 -> L0A/L0B -> Mmad -> L0C -> Fixpipe -> GM.
//
// NOT YET COMPILED OR RUN: no CANN installation or Ascend hardware was
// available when this was written. The pipeline structure and the API usage
// follow the vendor Mmad/Fixpipe examples; the f32 fractal parameters are
// assumptions must be confirmed on the 910B3.

#include "kernel_operator.h"

#ifndef CUBE_TILE_M
#define CUBE_TILE_M 16
#endif
#ifndef CUBE_TILE_N
#define CUBE_TILE_N 16
#endif
#ifndef CUBE_TILE_K
#define CUBE_TILE_K 8
#endif
// MmadParams.k passed as CUBE_TILE_K / CUBE_MMAD_K_DIV.
#ifndef CUBE_MMAD_K_DIV
#define CUBE_MMAD_K_DIV 1
#endif
// 16x8 B blocks moved by one transposing LoadData repeat.
#ifndef CUBE_B_BLOCKS_PER_REPEAT
#define CUBE_B_BLOCKS_PER_REPEAT 1
#endif
// LoadData srcStride unit: 0 = 512-byte fractals, 1 = 1024-byte blocks.
#ifndef CUBE_LD_STRIDE_UNIT_BLOCKS
#define CUBE_LD_STRIDE_UNIT_BLOCKS 0
#endif

namespace {

constexpr uint16_t kFractalMn = 16;  // Cube M/N fractal edge
constexpr uint16_t kFractalK = 8;    // 32 B / sizeof(float): f32 K fractal edge
constexpr int32_t kTileM = CUBE_TILE_M;
constexpr int32_t kTileN = CUBE_TILE_N;
constexpr int32_t kTileK = CUBE_TILE_K;
constexpr uint32_t kLdStrideUnitBytes = CUBE_LD_STRIDE_UNIT_BLOCKS ? 1024 : 512;

static_assert(kTileM % kFractalMn == 0 && kTileN % kFractalMn == 0, "M/N tiles are fractal aligned");
static_assert((kTileK / kFractalK) % CUBE_B_BLOCKS_PER_REPEAT == 0, "K tile covers whole B load repeats");
static_assert(kTileM * kTileN * sizeof(float) <= 128u * 1024u, "L0C is 128 KiB per AIC");
static_assert(kTileM * kTileK * sizeof(float) <= 64u * 1024u, "L0A is 64 KiB per AIC");
static_assert(kTileK * kFractalMn * sizeof(float) <= 64u * 1024u, "L0B is 64 KiB per AIC");

// Distance in LoadData stride units between the starts of two successive repeats.
constexpr uint32_t LdStride(uint32_t elements)
{
    return elements * sizeof(float) / kLdStrideUnitBytes;
}

constexpr uint32_t Min(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

constexpr uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

class CubeMatmul {
public:
    __aicore__ inline CubeMatmul(uint32_t m, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldb)
        : m_(m), n_(n), k_(k), lda_(lda), ldb_(ldb)
    {
    }

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c)
    {
        aGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(a));
        bGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(b));
        cGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(c));
        pipe_.InitBuffer(queueA1_, 1, kTileM * kTileK * sizeof(float));
        pipe_.InitBuffer(queueA2_, 1, kTileM * kTileK * sizeof(float));
        pipe_.InitBuffer(queueB1_, 1, kTileK * kTileN * sizeof(float));
        // One 16-column block of B at a time: [CUBE_TILE_K, 16].
        pipe_.InitBuffer(queueB2_, 1, kTileK * kFractalMn * sizeof(float));
        pipe_.InitBuffer(queueCO1_, 1, kTileM * kTileN * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const uint32_t tilesN = CeilDiv(n_, kTileN);
        const uint32_t tiles = CeilDiv(m_, kTileM) * tilesN;
        const uint32_t tile = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (tile < tiles) {
            ComputeTile((tile / tilesN) * kTileM, (tile % tilesN) * kTileN);
        }
    }

private:
    // `rows` row segments of `cols` floats from GM with row pitch `rowStride`,
    // packed contiguously: the inner block of an NZ layout.
    __aicore__ inline void CopyStrip(const AscendC::LocalTensor<float> &dst, const AscendC::GlobalTensor<float> &src,
        uint16_t rows, uint16_t cols, uint32_t rowStride)
    {
        AscendC::DataCopyParams params;
        params.blockCount = rows;
        params.blockLen = cols / kFractalK;
        params.srcStride = rowStride / kFractalK - cols / kFractalK;
        params.dstStride = 0;
        AscendC::DataCopy(dst, src, params);
    }

    __aicore__ inline void CopyIn(uint32_t m0, uint32_t n0, uint32_t k0, uint16_t mm, uint16_t nn)
    {
        AscendC::LocalTensor<float> a1 = queueA1_.AllocTensor<float>();
        AscendC::LocalTensor<float> b1 = queueB1_.AllocTensor<float>();

        // A tile [mm, CUBE_TILE_K] -> L1 NZ [CUBE_TILE_K/8, mm, 8].
        for (uint32_t kb = 0; kb < static_cast<uint32_t>(kTileK) / kFractalK; ++kb) {
            CopyStrip(a1[kb * mm * kFractalK], aGM_[m0 * lda_ + k0 + kb * kFractalK], mm, kFractalK, lda_);
        }
        // B tile [CUBE_TILE_K, nn] -> L1 blocks of 8 rows x 16 columns.
        for (uint32_t nb = 0; nb < nn / kFractalMn; ++nb) {
            for (uint32_t kb = 0; kb < static_cast<uint32_t>(kTileK) / kFractalK; ++kb) {
                CopyStrip(b1[nb * kTileK * kFractalMn + kb * kFractalMn * kFractalK],
                    bGM_[(k0 + kb * kFractalK) * ldb_ + n0 + nb * kFractalMn], kFractalK, kFractalMn, ldb_);
            }
        }

        queueA1_.EnQue(a1);
        queueB1_.EnQue(b1);
    }

    // L1 NZ -> L0A, one 16x8 fractal per repeat; the K fractals of one M
    // fractal are `mm` rows apart.
    __aicore__ inline void SplitA(uint16_t mm)
    {
        AscendC::LocalTensor<float> a1 = queueA1_.DeQue<float>();
        AscendC::LocalTensor<float> a2 = queueA2_.AllocTensor<float>();

        AscendC::LoadData2DParams loadA;
        loadA.repeatTimes = static_cast<uint16_t>(kTileK / kFractalK);
        loadA.srcStride = LdStride(mm * kFractalK);
        loadA.ifTranspose = false;
        for (uint32_t mb = 0; mb < mm / kFractalMn; ++mb) {
            AscendC::LoadData(a2[mb * kTileK * kFractalMn], a1[mb * kFractalMn * kFractalK], loadA);
        }

        queueA1_.FreeTensor(a1);
        queueA2_.EnQue(a2);
    }

    // 16-column block `nb` of B from L1 to L0B, transposed into 8x16 fractals.
    __aicore__ inline void SplitB(const AscendC::LocalTensor<float> &b1, uint32_t nb)
    {
        AscendC::LocalTensor<float> b2 = queueB2_.AllocTensor<float>();

        AscendC::LoadData2DParams loadB;
        loadB.repeatTimes = static_cast<uint16_t>((kTileK / kFractalK) / CUBE_B_BLOCKS_PER_REPEAT);
        loadB.srcStride = LdStride(CUBE_B_BLOCKS_PER_REPEAT * kFractalMn * kFractalK);
        loadB.ifTranspose = true;
        AscendC::LoadData(b2, b1[nb * kTileK * kFractalMn], loadB);

        queueB2_.EnQue(b2);
    }

    __aicore__ inline void ComputeTile(uint32_t m0, uint32_t n0)
    {
        const uint16_t mm = static_cast<uint16_t>(Min(kTileM, m_ - m0));
        const uint16_t nn = static_cast<uint16_t>(Min(kTileN, n_ - n0));
        AscendC::LocalTensor<float> c1 = queueCO1_.AllocTensor<float>();

        // The first Mmad of a tile zeroes L0C; every later one accumulates into it.
        bool first = true;
        for (uint32_t k0 = 0; k0 < k_; k0 += kTileK) {
            CopyIn(m0, n0, k0, mm, nn);
            SplitA(mm);
            AscendC::LocalTensor<float> a2 = queueA2_.DeQue<float>();
            AscendC::LocalTensor<float> b1 = queueB1_.DeQue<float>();
            for (uint32_t nb = 0; nb < nn / kFractalMn; ++nb) {
                SplitB(b1, nb);
                AscendC::LocalTensor<float> b2 = queueB2_.DeQue<float>();
                AscendC::MmadParams mmad;
                mmad.m = mm;
                mmad.n = kFractalMn;
                mmad.k = static_cast<uint16_t>(kTileK / CUBE_MMAD_K_DIV);
                mmad.cmatrixInitVal = first;
                AscendC::Mmad(c1[nb * mm * kFractalMn], a2, b2, mmad);
                queueB2_.FreeTensor(b2);
            }
            queueB1_.FreeTensor(b1);
            queueA2_.FreeTensor(a2);
            first = false;
        }

        queueCO1_.EnQue(c1);
        CopyOut(m0, n0, mm, nn);
    }

    __aicore__ inline void CopyOut(uint32_t m0, uint32_t n0, uint16_t mm, uint16_t nn)
    {
        AscendC::LocalTensor<float> c1 = queueCO1_.DeQue<float>();

        AscendC::FixpipeParamsV220 fixpipe;
        fixpipe.nSize = nn;
        fixpipe.mSize = mm;
        fixpipe.srcStride = mm;
        fixpipe.dstStride = n_;
        fixpipe.quantPre = AscendC::QuantMode_t::NoQuant;
        fixpipe.deqScalar = 0;
        fixpipe.reluEn = false;
        fixpipe.unitFlag = 0;
        fixpipe.ndNum = 1;
        fixpipe.srcNdStride = 0;
        fixpipe.dstNdStride = 0;
        AscendC::Fixpipe(cGM_[m0 * n_ + n0], c1, fixpipe);

        queueCO1_.FreeTensor(c1);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::A1, 1> queueA1_;
    AscendC::TQue<AscendC::QuePosition::A2, 1> queueA2_;
    AscendC::TQue<AscendC::QuePosition::B1, 1> queueB1_;
    AscendC::TQue<AscendC::QuePosition::B2, 1> queueB2_;
    AscendC::TQue<AscendC::QuePosition::CO1, 1> queueCO1_;
    AscendC::GlobalTensor<float> aGM_;
    AscendC::GlobalTensor<float> bGM_;
    AscendC::GlobalTensor<float> cGM_;
    uint32_t m_;
    uint32_t n_;
    uint32_t k_;
    uint32_t lda_;
    uint32_t ldb_;
};

}  // namespace

extern "C" __global__ __aicore__ void svod_cube_matmul(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t m, uint32_t n,
    uint32_t k, uint32_t lda, uint32_t ldb)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    CubeMatmul op(m, n, k, lda, ldb);
    op.Init(a, b, c);
    op.Process();
}
