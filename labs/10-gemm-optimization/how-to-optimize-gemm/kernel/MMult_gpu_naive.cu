/* MMult_gpu_naive.cu —— GPU 基线实现（实验十必选：矩阵乘法的 GPU 实现）
 *
 * 思路：一个线程算一个输出元素，双重循环沿 k 累加。
 * 这是最"朴素"的 CUDA 写法，不做共享内存分块、不做寄存器复用，
 * 目的是给报告提供一个"不优化的 GPU 实现有多差"的对照点。
 *
 * 接口与 CPU 版本完全一致（MY_MMult），由 support/test_gemm.c 统一驱动。
 * 每次调用包含 主机->设备 与 设备->主机 两次拷贝，即"端到端"时间。
 */
#include <cuda_runtime.h>

#include <stdio.h>  /* fprintf / stderr */

#include "common.h"

#define BS 16 /* 每个线程块 16x16 个线程 */

/* 出错即打印并退出：CUDA 的 API 都返回错误码，必须检查否则静默出错 */
#define CUDA_CHECK(x)                                                          \
    do {                                                                       \
        cudaError_t e_ = (x);                                                   \
        if (e_ != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(e_));                                   \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

/* 计算内核：每个线程负责 C 的一个元素
 * 线程块二维排布（16x16），blockIdx.x 对应列方向、blockIdx.y 对应行方向 */
__global__ void naive_kernel(int M, int N, int K,
                             const double *A, int lda,
                             const double *B, int ldb,
                             double *C, int ldc)
{
    const int row = blockIdx.y * BS + threadIdx.y;
    const int col = blockIdx.x * BS + threadIdx.x;
    if (row >= M || col >= N)
        return; /* 越界线程直接退出 */

    double acc = 0.0;
    for (int k = 0; k < K; k++)
        acc += A[row * lda + k] * B[k * ldb + col]; /* 逐个乘加，无复用 */
    C[row * ldc + col] = acc;
}

void MY_MMult(int M, int N, int K,
              const double *A, int lda,
              const double *B, int ldb,
              double *C, int ldc)
{
    /* 按行长度计算元素个数（lda=K, ldb=ldc=N，但保持通用写法） */
    const size_t a_n = (size_t)M * lda;
    const size_t b_n = (size_t)K * ldb;
    const size_t c_n = (size_t)M * ldc;

    double *dA = NULL, *dB = NULL, *dC = NULL;
    CUDA_CHECK(cudaMalloc((void **)&dA, a_n * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&dB, b_n * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&dC, c_n * sizeof(double)));

    /* 主机 -> 设备 */
    CUDA_CHECK(cudaMemcpy(dA, A, a_n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B, b_n * sizeof(double), cudaMemcpyHostToDevice));

    const dim3 block(BS, BS);
    const dim3 grid((N + BS - 1) / BS, (M + BS - 1) / BS);
    naive_kernel<<<grid, block>>>(M, N, K, dA, lda, dB, ldb, dC, ldc);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize()); /* 核函数异步执行，必须同步才算计时结束 */

    /* 设备 -> 主机 */
    CUDA_CHECK(cudaMemcpy(C, dC, c_n * sizeof(double), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
}
