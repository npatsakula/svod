#include "../../codegen/src/ascend/cube_kernel.cpp"

extern "C" __global__ __cube__ void svod_cube_matmul(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint64_t m, uint64_t n,
    uint64_t k, uint64_t lda, uint64_t ldb)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    AscendC::InitSocState();
    CubeMatmul op(m, n, k, lda, ldb);
    op.Init(a, b, c);
    op.Process();
}
