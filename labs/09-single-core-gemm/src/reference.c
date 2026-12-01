/* reference.c —— 参考实现
 *
 * 由 Makefile 单独以 -O2 编译并链接进所有测试程序，
 * 用于生成正确性校验的基准答案（与被测实现的优化级别无关，
 * 保证 -O0 基线与 -O3 自动向量化版本都对照同一份参考）。
 */
#include "common.h"

void ref_gemm(int M, int N, int K,
              const double *A, int lda,
              const double *B, int ldb,
              double *C, int ldc)
{
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double sum = C[i * ldc + j];
            for (int k = 0; k < K; k++)
                sum += A[i * lda + k] * B[k * ldb + j];
            C[i * ldc + j] = sum;
        }
    }
}
