/* MMult_openmp.c —— OpenMP 多线程（实验5 原 openmp.c）
 *
 * 优化方法：在最外层 i 循环加 #pragma omp parallel for，
 * 由 OpenMP 运行时把 C 的行分配给各线程并行计算；线程间不写同一行，无竞争。
 * 编译：make openmp（加 -fopenmp）；
 * 运行线程数由环境变量控制：OMP_NUM_THREADS=4 make run-openmp
 */
#include "common.h"

void MY_MMult(int M, int N, int K,
              const double *A, int lda,
              const double *B, int ldb,
              double *C, int ldc)
{
    int i, j, p;
#pragma omp parallel for private(j, p) schedule(static)
    for (i = 0; i < M; i++) {                     /* 按行并行 */
        for (j = 0; j < N; j++) {
            for (p = 0; p < K; p++) {
                C[i * ldc + j] += A[i * lda + p] * B[p * ldb + j];
            }
        }
    }
}
