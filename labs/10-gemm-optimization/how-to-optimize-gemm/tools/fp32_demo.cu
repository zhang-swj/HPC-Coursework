/* fp32_demo.cu —— 单精度 GEMM 演示（实验十必选：补充对比）
 *
 * 为什么单独写这个程序：
 *   本框架的驱动是 double（FP64）。而桌面级 GeForce 卡的 FP64 算力被砍到
 *   FP32 的 1/64（Ada 架构 AD107 只有 48 个 FP64 单元），所以 FP64 的
 *   GPU 成绩反映不出这张卡"真实有多强"。这里用 FP32 再测一遍，
 *   才能回答"GPU 到底快多少"。
 *
 * 三种实现同台竞技（同一矩阵规模、同一份数据）：
 *   1. CPU OpenBLAS  —— cblas_sgemm，多线程
 *   2. GPU naive     —— 一个线程一个元素，最朴素写法
 *   3. GPU cuBLAS    —— NVIDIA 工业级 sgemm
 *
 * 计时方式与框架不同：这里数据常驻显存，只对内核计时（排除 PCIe 拷贝），
 * 衡量的是"纯算力"，与框架里的"端到端"成绩互补。
 *
 * 编译见 build/Makefile 的 fp32 目标；用法： ./fp32_demo 1024 2048 4096 8192
 */
#include <cblas.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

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

#define BS     16   /* 线程块边长 */
#define REPS   3    /* 计时重复次数，取最优 */
#define WARMUP 1    /* 预热次数 */

/* ---- 朴素内核：一个线程算一个输出元素 ---- */
__global__ void naive_f32(int M, int N, int K,
                          const float *A, const float *B, float *C)
{
    const int r = blockIdx.y * BS + threadIdx.y;
    const int c = blockIdx.x * BS + threadIdx.x;
    if (r >= M || c >= N)
        return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += A[r * K + k] * B[k * N + c];
    C[r * N + c] = acc;
}

/* CPU 侧墙钟时间（秒） */
static double now_sec(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static double gflops(int n, double sec)
{
    return 2.0 * (double)n * n * n / sec / 1e9;
}

int main(int argc, char **argv)
{
    /* ---- 打印设备信息并推算理论峰值（报告"GPU 环境"一节直接可用）---- */
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    const double clk_ghz = (double)p.clockRate / 1e6; /* kHz -> GHz */
    /* 消费级 Ada：每 SM 128 个 FP32 单元；FP64 = FP32 / 64 */
    const double fp32_peak = (double)p.multiProcessorCount * 128.0 * 2.0 * clk_ghz;
    const double fp64_peak = fp32_peak / 64.0;

    fprintf(stderr, "GPU: %s\n", p.name);
    fprintf(stderr, "  SMs=%d  时钟上限=%.2f GHz  显存=%.1f GiB  计算能力=%d.%d\n",
            p.multiProcessorCount, clk_ghz,
            (double)p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
            p.major, p.minor);
    fprintf(stderr, "  理论峰值: FP32=%.2f TFLOPS  FP64=%.3f TFLOPS (FP32/64)\n",
            fp32_peak / 1000.0, fp64_peak / 1000.0);
    fprintf(stderr, "\n");

    /* 默认规模；命令行参数可覆盖 */
    int sizes[8] = {1024, 2048, 4096, 8192, 0, 0, 0, 0};
    int nsz = (int)(sizeof(sizes) / sizeof(sizes[0]));
    if (argc > 1) {
        nsz = argc - 1;
        if (nsz > 8) nsz = 8;
        for (int i = 0; i < nsz; i++)
            sizes[i] = atoi(argv[i + 1]);
    }

    printf("impl,N,gflops\n"); /* CSV 表头 */

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    for (int s = 0; s < nsz; s++) {
        const int N = sizes[s];
        const size_t n2 = (size_t)N * N;

        /* ---- 主机内存与显存 ---- */
        float *hA = (float *)malloc(n2 * sizeof(float));
        float *hB = (float *)malloc(n2 * sizeof(float));
        float *hC = (float *)malloc(n2 * sizeof(float));
        if (!hA || !hB || !hC) {
            fprintf(stderr, "host malloc failed at N=%d\n", N);
            return EXIT_FAILURE;
        }
        /* 数据内容不影响性能，简单填 0.5 即可（也避免溢出） */
        for (size_t i = 0; i < n2; i++) {
            hA[i] = 0.5f;
            hB[i] = 0.5f;
        }

        float *dA = NULL, *dB = NULL, *dC = NULL;
        CUDA_CHECK(cudaMalloc((void **)&dA, n2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **)&dB, n2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void **)&dC, n2 * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dA, hA, n2 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB, n2 * sizeof(float), cudaMemcpyHostToDevice));

        /* ---- 1. CPU OpenBLAS ---- */
        double best = 1e30;
        for (int r = 0; r < WARMUP + REPS; r++) {
            const double t0 = now_sec();
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        N, N, N,
                        1.0f, hA, N,
                        hB, N,
                        0.0f, hC, N);
            const double t = now_sec() - t0;
            if (r >= WARMUP && t < best) best = t;
        }
        printf("cpu_openblas,%d,%.2f\n", N, gflops(N, best));

        /* ---- 2. GPU 朴素内核 ---- */
        const dim3 block(BS, BS);
        const dim3 grid((N + BS - 1) / BS, (N + BS - 1) / BS);
        best = 1e30;
        for (int r = 0; r < WARMUP + REPS; r++) {
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventRecord(e0));
            naive_f32<<<grid, block>>>(N, N, N, dA, dB, dC);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
            const double t = ms / 1000.0;
            if (r >= WARMUP && t < best) best = t;
        }
        printf("gpu_naive,%d,%.2f\n", N, gflops(N, best));

        /* ---- 3. GPU cuBLAS（同样列主序换算：Cᵀ = Bᵀ·Aᵀ）---- */
        const float alpha = 1.0f, beta = 0.0f;
        best = 1e30;
        for (int r = 0; r < WARMUP + REPS; r++) {
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventRecord(e0));
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                     N, N, N,
                                     &alpha, dB, N, dA, N,
                                     &beta, dC, N));
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
            const double t = ms / 1000.0;
            if (r >= WARMUP && t < best) best = t;
        }
        printf("gpu_cublas,%d,%.2f\n", N, gflops(N, best));

        fflush(stdout);

        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(dB));
        CUDA_CHECK(cudaFree(dC));
        free(hA);
        free(hB);
        free(hC);
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    return EXIT_SUCCESS;
}
