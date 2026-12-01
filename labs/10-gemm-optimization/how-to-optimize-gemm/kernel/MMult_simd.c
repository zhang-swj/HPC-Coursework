/* MMult_simd.c —— 手动向量化（实验9 任务2-5，原名 MMult_vector.c）
 *
 * 循环顺序改为 i-k-j，沿 j 方向（内存连续方向）做向量 FMA：
 *   C[i][j..j+3] += A[i][k] * B[k][j..j+3]
 *
 * - aarch64（鲲鹏）: NEON，128 位寄存器一次 2 个 double，每块 2 个寄存器
 * - x86_64（本地验证）: AVX+FMA，256 位寄存器一次 4 个 double，每块 1 个寄存器
 *
 * 编译建议：-O2 -fno-tree-vectorize，另加
 *   aarch64: -mcpu=native    x86_64: -march=native -mfma
 */
#include "common.h"

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define VEC_STEP 4 /* 每次处理 4 个 double（2 个 128 位 NEON 寄存器） */
#elif defined(__x86_64__)
#include <immintrin.h>
#define VEC_STEP 4 /* 每次处理 4 个 double（1 个 256 位 AVX 寄存器） */
#else
#error "本文件需要 aarch64(NEON) 或 x86_64(AVX/FMA) 架构"
#endif

void MY_MMult(int M, int N, int K,
              const double *A, int lda,
              const double *B, int ldb,
              double *C, int ldc)
{
    for (int i = 0; i < M; i++) {
        const double *Ap = A + (size_t)i * lda;
        double *Cp = C + (size_t)i * ldc;

        for (int k = 0; k < K; k++) {
            const double a = Ap[k]; /* A[i][k]：沿 j 广播的标量 */
            const double *Bp = B + (size_t)k * ldb;

            int j = 0;
            /* 主体：沿 j 连续方向一次累加 VEC_STEP 个元素 */
            for (; j + VEC_STEP <= N; j += VEC_STEP) {
#if defined(__aarch64__) || defined(__ARM_NEON)
                /* NEON：C[j..j+4] += a * B[j..j+4]，2 个 128 位寄存器 FMA */
                float64x2_t c0 = vld1q_f64(Cp + j);
                float64x2_t c1 = vld1q_f64(Cp + j + 2);
                float64x2_t b0 = vld1q_f64(Bp + j);
                float64x2_t b1 = vld1q_f64(Bp + j + 2);
                c0 = vfmaq_n_f64(c0, b0, a); /* c0 += b0 * a（向量×标量） */
                c1 = vfmaq_n_f64(c1, b1, a);
                vst1q_f64(Cp + j, c0);
                vst1q_f64(Cp + j + 2, c1);
#else
                /* AVX：C[j..j+4] += a * B[j..j+4]，1 个 256 位寄存器 FMA */
                __m256d va = _mm256_set1_pd(a);
                __m256d b0 = _mm256_loadu_pd(Bp + j);
                __m256d c0 = _mm256_loadu_pd(Cp + j);
                _mm256_storeu_pd(Cp + j, _mm256_fmadd_pd(va, b0, c0));
#endif
            }
            /* 尾部：不足 VEC_STEP 的剩余列 */
            for (; j < N; j++) {
                Cp[j] += a * Bp[j];
            }
        }
    }
}
