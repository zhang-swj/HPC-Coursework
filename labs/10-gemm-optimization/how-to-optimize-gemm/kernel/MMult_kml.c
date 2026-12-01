/* MMult_kml.c —— 调用华为鲲鹏数学库 KML_BLAS（实验十对比一）
 *
 * 优化方法：不自研内核，直接调 cblas_dgemm（CblasRowMajor），
 * 与 MMult_openblas.c 形成对照——同一框架、同一驱动，唯一变量是数学库。
 *
 * 编译：make kml（KML_ROOT/KML_VARIANT 可在 make 命令行覆盖，见 build/Makefile）
 * 运行：multi 版可用 KML_BLAS_THREAD_TYPE（PTHREAD/OMP/KUPL）和
 *       BLAS_NUM_THREADS 在运行期控制线程模型与线程数。
 */
#include "kblas.h"

#include "common.h"

/* C = A * B + C，全部交给 KML_BLAS 完成 */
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
