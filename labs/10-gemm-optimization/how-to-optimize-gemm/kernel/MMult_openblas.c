/* MMult_openblas.c —— 调用 OpenBLAS 库（实验2 原 openblas.c）
 *
 * 优化方法：不自研内核，直接调 cblas_dgemm（CblasRowMajor），
 * 作为"厂商库优化水平"的对照上限。
 * 编译：make openblas（LDFLAGS 需含 -lopenblas）。
 */
#include <cblas.h>

#include "common.h"

/* C = A * B + C，全部交给 OpenBLAS 完成 */
void MY_MMult(int M, int N, int K,
              const double *A, int lda,
              const double *B, int ldb,
              double *C, int ldc)
{
    /* 参数：行主序、A/B 均不转置、alpha=1.0、beta=1.0（累加到 C） */
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K,
                1.0, A, lda,
                B, ldb,
                1.0, C, ldc);
}
