/* MMult_unroll8.c —— 内循环（k 方向）8 路手动展开（实验9 任务2-3）
 *
 * 任务2-3：在 naive 基础上对内循环做 8 路展开，尾部循环处理 K%8。
 * 编译建议：-O2 -fno-tree-vectorize（隔离编译器自动向量的影响）。
 *
 * 注意：sum 仍是单一累加变量，8 次加法构成一条依赖链，
 * 本版本的主要收益来自循环控制开销的减少与指令调度的空间，
 * 打破依赖链要靠向量化/寄存器分块（见 MMult_simd.c / MMult_pack_simd.c）。
 */
#include "common.h"

void MY_MMult(int M, int N, int K,
              const double *A, int lda,
              const double *B, int ldb,
              double *C, int ldc)
{
    for (int i = 0; i < M; i++) {
        const double *Ap = A + (size_t)i * lda;   /* A 的第 i 行 */
        double *Cp = C + (size_t)i * ldc;         /* C 的第 i 行 */

        for (int j = 0; j < N; j++) {
            double sum = Cp[j];
            int k = 0;

            /* 主体：一次迭代处理 8 个元素，减少循环控制开销 */
            for (; k + 8 <= K; k += 8) {
                sum += Ap[k + 0] * B[(size_t)(k + 0) * ldb + j];
                sum += Ap[k + 1] * B[(size_t)(k + 1) * ldb + j];
                sum += Ap[k + 2] * B[(size_t)(k + 2) * ldb + j];
                sum += Ap[k + 3] * B[(size_t)(k + 3) * ldb + j];
                sum += Ap[k + 4] * B[(size_t)(k + 4) * ldb + j];
                sum += Ap[k + 5] * B[(size_t)(k + 5) * ldb + j];
                sum += Ap[k + 6] * B[(size_t)(k + 6) * ldb + j];
                sum += Ap[k + 7] * B[(size_t)(k + 7) * ldb + j];
            }
            /* 尾部：K 不是 8 的倍数时的剩余元素 */
            for (; k < K; k++) {
                sum += Ap[k] * B[(size_t)k * ldb + j];
            }
            Cp[j] = sum;
        }
    }
}
