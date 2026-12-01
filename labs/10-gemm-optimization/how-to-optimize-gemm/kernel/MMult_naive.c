/* MMult_naive.c —— naive 三重循环基线（实验9 任务2-1，原名 MMult0.c）
 *
 * 任务2-1：以 -O0 编译作为性能基线（不带任何架构相关选项）。
 *
 * 循环顺序 i-j-k：A[i][k]、C[i][j] 沿行连续访问，
 * B[k][j] 每次跨一行（步长 ldb），缓存行利用率低，
 * 且存在依赖链、无 SIMD —— 这正是后续所有优化要解决的问题。
 */
#include "common.h"

void MY_MMult(int M, int N, int K,
              const double *A, int lda,
              const double *B, int ldb,
              double *C, int ldc)
{
    for (int i = 0; i < M; i++) {           /* 遍历 C 的行 */
        for (int j = 0; j < N; j++) {       /* 遍历 C 的列 */
            for (int k = 0; k < K; k++) {   /* 沿 k 累加 */
                C[i * ldc + j] = C[i * ldc + j] + A[i * lda + k] * B[k * ldb + j];
            }
        }
    }
}
