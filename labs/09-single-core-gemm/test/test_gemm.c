/* test_gemm.c —— 统一测试驱动
 *
 * 用法: ./test_gemm <M> <N> <K> [block_size]
 *
 * 流程：
 *   1. 分配 64B 对齐的 A(M×K)、B(K×N)，随机初始化；C、Cref 清零；
 *   2. 用参考实现 ref_gemm（-O2 单独编译）计算基准答案 Cref；
 *   3. 被测实现 MY_MMult 预热 1 次 + 计时 3 次取最优（清零不计入时间）；
 *   4. 校验相对误差（double 累加顺序可能被优化改变，容限 1e-8）；
 *   5. stdout 输出一行 CSV，便于脚本汇总画图：
 *        M,N,K,block,time_s,gflops,status
 *
 * 若链接了提供 set_block_size 的实现（MMult_block.c），第 4 个参数
 * 会设置分块大小；否则该参数被忽略（弱符号检测）。
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "common.h"

/* set_block_size 为可选能力：仅 MMult_block.c 提供，弱符号判空调用 */
extern void set_block_size(int b) __attribute__((weak));

#define WARMUP 1   /* 预热次数 */
#define REPS   3   /* 计时重复次数，取最优 */
#define TOL    1e-8 /* 相对误差容限 */

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void init_rand(double *X, size_t n, unsigned seed)
{
    srand(seed);
    for (size_t i = 0; i < n; i++)
        X[i] = (double)rand() / (double)RAND_MAX;
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <M> <N> <K> [block_size]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int M = atoi(argv[1]);
    const int N = atoi(argv[2]);
    const int K = atoi(argv[3]);
    const int block = (argc >= 5) ? atoi(argv[4]) : 0;

    if (M <= 0 || N <= 0 || K <= 0) {
        fprintf(stderr, "invalid matrix size\n");
        return EXIT_FAILURE;
    }
    if (block > 0 && set_block_size) {
        set_block_size(block); /* 可选接口：仅分块实现存在 */
    }

    const size_t a_bytes = (size_t)M * K * sizeof(double);
    const size_t b_bytes = (size_t)K * N * sizeof(double);
    const size_t c_bytes = (size_t)M * N * sizeof(double);

    double *A = alloc_aligned_64(a_bytes);
    double *B = alloc_aligned_64(b_bytes);
    double *C = alloc_aligned_64(c_bytes);
    double *Cref = alloc_aligned_64(c_bytes);
    if (!A || !B || !C || !Cref) {
        fprintf(stderr, "memory allocation failed\n");
        return EXIT_FAILURE;
    }

    init_rand(A, (size_t)M * K, 42);
    init_rand(B, (size_t)K * N, 43);
    memset(C, 0, c_bytes);
    memset(Cref, 0, c_bytes);

    /* 参考答案（紧凑存储：lda=K, ldb=ldc=N） */
    ref_gemm(M, N, K, A, K, B, N, Cref, N);

    /* 计时：预热 + 重复取最优，矩阵清零不计入时间 */
    double best = 1e30;
    for (int rep = 0; rep < WARMUP + REPS; rep++) {
        memset(C, 0, c_bytes);
        const double t0 = now_sec();
        MY_MMult(M, N, K, A, K, B, N, C, N);
        const double t1 = now_sec();
        if (rep >= WARMUP && t1 - t0 < best)
            best = t1 - t0;
    }

    /* 相对误差校验 */
    double max_ref = 0.0, max_diff = 0.0;
    for (size_t i = 0; i < (size_t)M * N; i++) {
        const double d = fabs(C[i] - Cref[i]);
        if (d > max_diff)
            max_diff = d;
        if (fabs(Cref[i]) > max_ref)
            max_ref = fabs(Cref[i]);
    }
    const double rel = max_diff / (max_ref + 1e-300);
    const char *status = (rel < TOL) ? "PASS" : "FAIL";

    const double gflops = 2.0 * (double)M * N * K / best / 1e9;
    printf("%d,%d,%d,%d,%.6f,%.2f,%s\n", M, N, K, block, best, gflops, status);
    fprintf(stderr, "rel_err=%.3e  %s\n", rel, status);

    free_aligned_64(A);
    free_aligned_64(B);
    free_aligned_64(C);
    free_aligned_64(Cref);
    return (rel < TOL) ? EXIT_SUCCESS : EXIT_FAILURE;
}
