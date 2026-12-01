/* MMult_gpu_cublas.cu —— GPU 最优实现（实验十必选：调用 cuBLAS）
 *
 * 思路：不手写内核，直接调用 NVIDIA 的 cuBLAS 做 dgemm。
 * cuBLAS 是工业级实现：内部已做过共享内存分块、寄存器分块、双缓冲、
 * 指令级并行与 tensor/FP64 流水调度，是"这块卡上双精度 GEMM 的上限"。
 *
 * 这就是"优秀且简单"的答案：三行调用，直接拿到 GPU 的极限性能。
 *
 * 列主序陷阱（关键）：cuBLAS 按列主序存储，而本框架按行主序。
 *   行主序 C[M×N] = A[M×K] · B[K×N]
 *   ⇔ 列主序 Cᵀ[N×M] = Bᵀ[N×K] · Aᵀ[K×M]
 * 因此调用时把 B 放在第一个操作数、A 放在第二个，M/N 互换：
 *   cublasDgemm(N, M, K, dB, ldb, dA, lda, dC, ldc)
 * 其中 dB 的内存布局恰好就是列主序的 Bᵀ[N×K]（前导维 ldb=N），
 *      dA 的内存布局恰好就是列主序的 Aᵀ[K×M]（前导维 lda=K），
 *      dC 的内存布局恰好就是列主序的 Cᵀ[N×M]（前导维 ldc=N）。
 */
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <stdio.h>  /* fprintf / stderr */

#include "common.h"

#define CUDA_CHECK(x)                                                          \
    do {                                                                       \
        cudaError_t e_ = (x);                                                   \
        if (e_ != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(e_));                                   \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(x)                                                        \
    do {                                                                       \
        cublasStatus_t s_ = (x);                                                \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                     \
            fprintf(stderr, "cuBLAS error %s:%d: code %d\n", __FILE__,         \
                    __LINE__, (int)s_);                                         \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

void MY_MMult(int M, int N, int K,
              const double *A, int lda,
              const double *B, int ldb,
              double *C, int ldc)
{
    /* cuBLAS 句柄创建开销较大，静态缓存只建一次 */
    static cublasHandle_t handle = NULL;
    if (handle == NULL) {
        CUBLAS_CHECK(cublasCreate(&handle));
    }

    const size_t a_n = (size_t)M * lda;
    const size_t b_n = (size_t)K * ldb;
    const size_t c_n = (size_t)M * ldc;

    double *dA = NULL, *dB = NULL, *dC = NULL;
    CUDA_CHECK(cudaMalloc((void **)&dA, a_n * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&dB, b_n * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&dC, c_n * sizeof(double)));

    /* 先把 C 拷到显存：cuBLAS 的 beta=1.0 表示"累加到 C 上"，
     * 与框架 C += A·B 的语义一致（框架每次计时前已把 C 清零） */
    CUDA_CHECK(cudaMemcpy(dA, A, a_n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B, b_n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dC, C, c_n * sizeof(double), cudaMemcpyHostToDevice));

    const double alpha = 1.0;
    const double beta  = 1.0;
    /* 参数顺序：m=N, n=M, k=K；操作数顺序 B 再 A（见文件头注释） */
    CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K,
                             &alpha,
                             dB, ldb,
                             dA, lda,
                             &beta,
                             dC, ldc));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(C, dC, c_n * sizeof(double), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
}
