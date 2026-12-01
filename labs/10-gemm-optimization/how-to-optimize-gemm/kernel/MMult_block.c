/* MMult_block.c —— C 矩阵分块（实验9 任务3，原名 MMult_block.c）
 *
 * 只对 C 按 b×b 子块划分，块内仍为 naive 三重循环。
 * 分块大小 b 由测试程序在运行时通过 set_block_size() 设置
 * （例如 b 取 4/8/16/32/64，观察不同分块大小匹配缓存的效果）。
 *
 * 编译建议：-O2 -fno-tree-vectorize（与任务2手动版本保持一致，
 * 隔离编译器自动向量化对实验数据的干扰）。
 */
#include <stdio.h>
#include <stdlib.h>

#include "common.h"

static int g_block_size = 32; /* 默认分块大小 */

void set_block_size(int b)
{
    if (b < 1) {
        fprintf(stderr, "MMult_block: invalid block size %d\n", b);
        exit(EXIT_FAILURE);
    }
    g_block_size = b;
}

static int imin(int a, int b) { return a < b ? a : b; }

void MY_MMult(int M, int N, int K,
              const double *A, int lda,
              const double *B, int ldb,
              double *C, int ldc)
{
    const int b = g_block_size;

    /* 外层：按 b×b 遍历 C 的子块，让每个子块在缓存中被复用 */
    for (int ii = 0; ii < M; ii += b) {
        for (int jj = 0; jj < N; jj += b) {
            const int iend = imin(ii + b, M);
            const int jend = imin(jj + b, N);

            /* 块内：naive 累加 */
            for (int i = ii; i < iend; i++) {
                const double *Ap = A + (size_t)i * lda;
                double *Cp = C + (size_t)i * ldc;

                for (int j = jj; j < jend; j++) {
                    double sum = Cp[j];
                    for (int k = 0; k < K; k++) {
                        sum += Ap[k] * B[(size_t)k * ldb + j];
                    }
                    Cp[j] = sum;
                }
            }
        }
    }
}
