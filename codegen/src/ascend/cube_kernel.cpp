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
#ifndef CUBE_MMAD_K_DIV
#define CUBE_MMAD_K_DIV 1
#endif
#ifndef CUBE_B_BLOCKS_PER_REPEAT
#define CUBE_B_BLOCKS_PER_REPEAT 1
#endif
#ifndef CUBE_LD_STRIDE_UNIT_BLOCKS
#define CUBE_LD_STRIDE_UNIT_BLOCKS 0
#endif
#ifndef CUBE_ALIGNED_NK
#define CUBE_ALIGNED_NK 0
#endif
#ifndef CUBE_INPUT_KIND
#define CUBE_INPUT_KIND 0
#endif
#ifndef CUBE_GENERAL_ADDRESSING
#define CUBE_GENERAL_ADDRESSING 0
#endif
#ifndef CUBE_BATCH_RANK
#define CUBE_BATCH_RANK 0
#endif
#ifndef CUBE_BATCH_EXTENTS
#define CUBE_BATCH_EXTENTS {1}
#endif
#ifndef CUBE_A_BATCH_STRIDES
#define CUBE_A_BATCH_STRIDES {0}
#endif
#ifndef CUBE_B_BATCH_STRIDES
#define CUBE_B_BATCH_STRIDES {0}
#endif
#ifndef CUBE_C_BATCH_STRIDES
#define CUBE_C_BATCH_STRIDES {0}
#endif

namespace {

constexpr uint16_t kFractalMn = 16;
constexpr uint16_t kFractalK = CUBE_INPUT_KIND == 0 ? 8 : 16;
constexpr int32_t kTileM = CUBE_TILE_M;
constexpr int32_t kTileN = CUBE_TILE_N;
constexpr int32_t kTileK = CUBE_TILE_K;
constexpr uint32_t kLdStrideUnitBytes = CUBE_LD_STRIDE_UNIT_BLOCKS ? 1024 : 512;
#if CUBE_GENERAL_ADDRESSING
constexpr uint32_t kBatchRank = CUBE_BATCH_RANK;
constexpr uint32_t kBatchExtents[kBatchRank == 0 ? 1 : kBatchRank] = CUBE_BATCH_EXTENTS;
constexpr uint64_t kABatchStrides[kBatchRank == 0 ? 1 : kBatchRank] = CUBE_A_BATCH_STRIDES;
constexpr uint64_t kBBatchStrides[kBatchRank == 0 ? 1 : kBatchRank] = CUBE_B_BATCH_STRIDES;
constexpr uint64_t kCBatchStrides[kBatchRank == 0 ? 1 : kBatchRank] = CUBE_C_BATCH_STRIDES;
#endif

static_assert(CUBE_INPUT_KIND >= 0 && CUBE_INPUT_KIND <= 2, "Cube input kind is f32, f16, or bf16");
static_assert(kTileM > 0 && kTileN > 0 && kTileK > 0, "Cube tiles are nonempty");
static_assert(kTileM % kFractalMn == 0 && kTileN % kFractalMn == 0, "M/N tiles are fractal aligned");
static_assert(kTileK % kFractalK == 0, "K tile covers whole input fractals");
static_assert((kTileK / kFractalK) % CUBE_B_BLOCKS_PER_REPEAT == 0, "K tile covers whole B load repeats");
static_assert((kTileM + kTileN) * kTileK * (CUBE_INPUT_KIND == 0 ? 4u : 2u) <= 512u * 1024u - 128u,
    "L1 input tiles fit");
static_assert(kTileM * kTileN * sizeof(float) <= 128u * 1024u, "L0C is 128 KiB per AIC");
static_assert(kTileM * kTileK * (CUBE_INPUT_KIND == 0 ? 4u : 2u) <= 64u * 1024u, "L0A is 64 KiB per AIC");
static_assert(kTileK * kFractalMn * (CUBE_INPUT_KIND == 0 ? 4u : 2u) <= 64u * 1024u, "L0B is 64 KiB per AIC");
static_assert(kTileM * kTileK * (CUBE_INPUT_KIND == 0 ? 4u : 2u) % 512u == 0 &&
        kTileN * kTileK * (CUBE_INPUT_KIND == 0 ? 4u : 2u) % 512u == 0,
    "L1 tail initialization covers whole 512-byte blocks");

__aicore__ inline uint32_t LdStride(uint32_t elements)
{
    return elements * (CUBE_INPUT_KIND == 0 ? sizeof(float) : sizeof(uint16_t)) / kLdStrideUnitBytes;
}

__aicore__ inline uint32_t Min(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

__aicore__ inline uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

template <typename InputT, typename OutputT>
class CubeMatmul {
public:
    __aicore__ inline CubeMatmul(uint32_t m, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldb)
        : m_(m), n_(n), k_(k), lda_(lda), ldb_(ldb)
    {
    }

#if CUBE_GENERAL_ADDRESSING
    __aicore__ inline CubeMatmul(uint32_t m, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldb,
        uint32_t ldc, uint32_t mOrigin, uint32_t nOrigin, uint32_t batches)
        : m_(m), n_(n), k_(k), lda_(lda), ldb_(ldb), ldc_(ldc),
          mOrigin_(mOrigin), nOrigin_(nOrigin), batches_(batches)
    {
    }
#endif

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c)
    {
        if constexpr (CUBE_INPUT_KIND == 0) {
            AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE);
        }
        AscendC::SetMMRowMajor();
        aGM_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT *>(a));
        bGM_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT *>(b));
        cGM_.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT *>(c));
        pipe_.InitBuffer(queueA1_, 1, kTileM * kTileK * sizeof(InputT));
        pipe_.InitBuffer(queueA2_, 1, kTileM * kTileK * sizeof(InputT));
        pipe_.InitBuffer(queueB1_, 1, kTileK * kTileN * sizeof(InputT));
        pipe_.InitBuffer(queueB2_, 1, kTileK * kFractalMn * sizeof(InputT));
        pipe_.InitBuffer(queueCO1_, 1, kTileM * kTileN * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const uint32_t tilesN = CeilDiv(n_, kTileN);
#if CUBE_GENERAL_ADDRESSING
        const uint32_t tilesPerBatch = CeilDiv(m_, kTileM) * tilesN;
        const uint32_t block = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (block < batches_ * tilesPerBatch) {
            const uint32_t batch = block / tilesPerBatch;
            const uint32_t tile = block % tilesPerBatch;
            uint64_t aBase = 0;
            uint64_t bBase = 0;
            uint64_t cBase = 0;
            if constexpr (kBatchRank == 1) {
                aBase = batch * kABatchStrides[0];
                bBase = batch * kBBatchStrides[0];
                cBase = batch * kCBatchStrides[0];
            } else {
                uint32_t remaining = batch;
                for (int32_t axis = static_cast<int32_t>(kBatchRank) - 1; axis >= 0; --axis) {
                    const uint32_t coordinate = remaining % kBatchExtents[axis];
                    remaining /= kBatchExtents[axis];
                    aBase += coordinate * kABatchStrides[axis];
                    bBase += coordinate * kBBatchStrides[axis];
                    cBase += coordinate * kCBatchStrides[axis];
                }
            }
            aBase_ = aBase;
            bBase_ = bBase;
            cBase_ = cBase;
            ComputeTile((tile / tilesN) * kTileM, (tile % tilesN) * kTileN);
        }
#else
        const uint32_t tiles = CeilDiv(m_, kTileM) * tilesN;
        const uint32_t tile = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (tile < tiles) {
            ComputeTile((tile / tilesN) * kTileM, (tile % tilesN) * kTileN);
        }
#endif
    }

private:
    __aicore__ inline void ZeroL1(const AscendC::LocalTensor<InputT> &dst, uint32_t elements)
    {
        AscendC::InitConstValue(dst,
            {1, static_cast<uint16_t>(elements * sizeof(InputT) / 512u), 0, InputT(0.0f)});
    }

    __aicore__ inline void CopyIn(uint32_t m0, uint32_t n0, uint32_t k0, uint16_t mm, uint16_t nn)
    {
        AscendC::LocalTensor<InputT> a1 = queueA1_.AllocTensor<InputT>();
        AscendC::LocalTensor<InputT> b1 = queueB1_.AllocTensor<InputT>();
        const uint32_t k1 = Min(kTileK, k_ - k0);

        const bool zeroA = !CUBE_ALIGNED_NK && k1 != kTileK || CUBE_INPUT_KIND != 0 && mm != kTileM;
        const bool zeroB = !CUBE_ALIGNED_NK && (k1 != kTileK || nn != kTileN);
        if (zeroA) {
            ZeroL1(a1, kTileM * kTileK);
        }
        if (zeroB) {
            ZeroL1(b1, kTileN * kTileK);
        }
        if (zeroA || zeroB) {
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
#if CUBE_GENERAL_ADDRESSING
        AscendC::DataCopy(a1, aGM_[aBase_ + static_cast<uint64_t>(mOrigin_ + m0) * lda_ + k0],
            AscendC::Nd2NzParams{1, mm, static_cast<uint16_t>(k1), 0, static_cast<uint16_t>(lda_),
                static_cast<uint16_t>(mm), 1, 0});
        AscendC::DataCopy(b1, bGM_[bBase_ + static_cast<uint64_t>(k0) * ldb_ + nOrigin_ + n0],
            AscendC::Nd2NzParams{1, static_cast<uint16_t>(k1), nn, 0, static_cast<uint16_t>(ldb_),
                static_cast<uint16_t>(kTileK), 1, 0});
#else
        AscendC::DataCopy(a1, aGM_[m0 * lda_ + k0],
            AscendC::Nd2NzParams{1, mm, static_cast<uint16_t>(k1), 0, static_cast<uint16_t>(lda_),
                static_cast<uint16_t>(mm), 1, 0});
        AscendC::DataCopy(b1, bGM_[k0 * ldb_ + n0],
            AscendC::Nd2NzParams{1, static_cast<uint16_t>(k1), nn, 0, static_cast<uint16_t>(ldb_),
                static_cast<uint16_t>(kTileK), 1, 0});
#endif

        queueA1_.EnQue(a1);
        queueB1_.EnQue(b1);
    }

    __aicore__ inline void SplitA(uint16_t mm)
    {
        AscendC::LocalTensor<InputT> a1 = queueA1_.DeQue<InputT>();
        AscendC::LocalTensor<InputT> a2 = queueA2_.AllocTensor<InputT>();

        AscendC::LoadData3DParamsV2<InputT> loadA;
        loadA.l1H = 1;
        loadA.l1W = mm;
        loadA.channelSize = kTileK;
        loadA.kExtension = kTileK;
        loadA.mExtension = CUBE_INPUT_KIND == 0 ? mm : CeilDiv(mm, kFractalMn) * kFractalMn;
        loadA.strideW = 1;
        loadA.strideH = 1;
        loadA.filterW = 1;
        loadA.filterH = 1;
        loadA.dilationFilterW = 1;
        loadA.dilationFilterH = 1;
        loadA.filterSizeW = false;
        loadA.filterSizeH = false;
        loadA.enTranspose = false;
        loadA.fMatrixCtrl = false;
        AscendC::LoadData(a2, a1, loadA);

        queueA1_.FreeTensor(a1);
        queueA2_.EnQue(a2);
    }

    __aicore__ inline void SplitB(const AscendC::LocalTensor<InputT> &b1, uint32_t nb)
    {
        AscendC::LocalTensor<InputT> b2 = queueB2_.AllocTensor<InputT>();

        AscendC::LoadData3DParamsV2<InputT> loadB;
        loadB.l1H = 1;
        loadB.l1W = kTileK;
        loadB.channelSize = kFractalMn;
        loadB.kExtension = kFractalMn;
        loadB.mExtension = kTileK;
        loadB.strideW = 1;
        loadB.strideH = 1;
        loadB.filterW = 1;
        loadB.filterH = 1;
        loadB.dilationFilterW = 1;
        loadB.dilationFilterH = 1;
        loadB.filterSizeW = false;
        loadB.filterSizeH = false;
        loadB.enTranspose = true;
        loadB.fMatrixCtrl = false;
        AscendC::LoadData(b2, b1[nb * kTileK * kFractalMn], loadB);

        queueB2_.EnQue(b2);
    }

    __aicore__ inline void ComputeTile(uint32_t m0, uint32_t n0)
    {
        const uint16_t mm = static_cast<uint16_t>(Min(kTileM, m_ - m0));
        const uint16_t nn = static_cast<uint16_t>(Min(kTileN, n_ - n0));
        AscendC::LocalTensor<float> c1 = queueCO1_.AllocTensor<float>();

        bool first = true;
        for (uint32_t k0 = 0; k0 < k_; k0 += kTileK) {
            CopyIn(m0, n0, k0, mm, nn);
            AscendC::PipeBarrier<PIPE_ALL>();
            SplitA(mm);
            AscendC::LocalTensor<InputT> a2 = queueA2_.DeQue<InputT>();
            AscendC::LocalTensor<InputT> b1 = queueB1_.DeQue<InputT>();
            for (uint32_t nb = 0; nb < CeilDiv(nn, kFractalMn); ++nb) {
                SplitB(b1, nb);
                AscendC::LocalTensor<InputT> b2 = queueB2_.DeQue<InputT>();
                AscendC::MmadParams mmad{mm, kFractalMn, static_cast<uint16_t>(kTileK / CUBE_MMAD_K_DIV),
                    0, false, first};
                AscendC::Mmad(c1[nb * kTileM * kFractalMn], a2, b2, mmad);
                AscendC::PipeBarrier<PIPE_M>();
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
        fixpipe.srcStride = kTileM;
#if CUBE_GENERAL_ADDRESSING
        fixpipe.dstStride = ldc_;
#else
        fixpipe.dstStride = n_;
#endif
        if constexpr (CUBE_INPUT_KIND == 1) {
            fixpipe.quantPre = QuantMode_t::F322F16;
        } else if constexpr (CUBE_INPUT_KIND == 2) {
            fixpipe.quantPre = QuantMode_t::F322BF16;
        } else {
            fixpipe.quantPre = QuantMode_t::NoQuant;
        }
        fixpipe.deqScalar = 0;
        fixpipe.reluEn = false;
        fixpipe.unitFlag = 0;
        fixpipe.ndNum = 1;
        fixpipe.srcNdStride = 0;
        fixpipe.dstNdStride = 0;
#if CUBE_GENERAL_ADDRESSING
        AscendC::Fixpipe(cGM_[cBase_ + static_cast<uint64_t>(mOrigin_ + m0) * ldc_ + nOrigin_ + n0], c1, fixpipe);
#else
        AscendC::Fixpipe(cGM_[m0 * n_ + n0], c1, fixpipe);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();

        queueCO1_.FreeTensor(c1);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::A1, 1> queueA1_;
    AscendC::TQue<AscendC::QuePosition::A2, 1> queueA2_;
    AscendC::TQue<AscendC::QuePosition::B1, 1> queueB1_;
    AscendC::TQue<AscendC::QuePosition::B2, 1> queueB2_;
    AscendC::TQue<AscendC::QuePosition::CO1, 1> queueCO1_;
    AscendC::GlobalTensor<InputT> aGM_;
    AscendC::GlobalTensor<InputT> bGM_;
    AscendC::GlobalTensor<OutputT> cGM_;
    uint32_t m_;
    uint32_t n_;
    uint32_t k_;
    uint32_t lda_;
    uint32_t ldb_;
#if CUBE_GENERAL_ADDRESSING
    uint32_t ldc_;
    uint32_t mOrigin_;
    uint32_t nOrigin_;
    uint32_t batches_;
    uint64_t aBase_ = 0;
    uint64_t bBase_ = 0;
    uint64_t cBase_ = 0;
#endif
};

}  // namespace
