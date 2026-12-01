/* MMult_pack_simd.c —— 综合优化：分块 + 重排（pack）+ 向量化（实验9 任务4，原名 MMult_final.c）
 *
 * 课程资料"分块"与"Goto 算法"一节思想的简化实现，三者结合：
 *   1. 分块：C 沿 i 方向按 MC 行分块，k 方向按 KC 分块，
 *      让 A 面板、B 面板与 C 子块驻留 L1/L2；
 *   2. 重排（pack）：把 A 的 MR 行面板拷贝到连续缓冲，消除微内核
 *      中 A 的跨步访问。行主序下 B 的 NR 列微块沿内存天然连续，
 *      每次恰好一条 64B 缓存行，无需 pack；
 *   3. 向量化：4 行×8 列寄存器分块微内核，NEON/AVX FMA，
 *      每个 k 迭代执行 16 次乘加，充分利用流水线。
 *
 * 编译建议：-O2 -fno-tree-vectorize，另加
 *   aarch64: -mcpu=native    x86_64: -march=native -mfma
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common.h"

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#else
#error "本文件需要 aarch64(NEON) 或 x86_64(AVX/FMA) 架构"
#endif

/* ---- 分块参数：可按目标机器缓存大小调整 ----
 * MC=64 : C 子块 64×N，N=1024 时约 512KB，L2 量级
 * KC=128: B 面板 128×N，N=1024 时约 1MB；A 面板 4×128×8B=4KB，L1 级
 */
#define MC 64 /* C 的 i 方向分块行数 */
#define KC 128 /* k 方向分块长度（pack 缓冲行距） */
#define MR 4  /* 微内核行数（寄存器分块） */
#define NR 8  /* 微内核列数：8×8B=64B，恰好一条缓存行 */

static int imin(int a, int b) { return a < b ? a : b; }

/* 重排（pack）：把 A 的 mr 行、[k0, k0+kc) 列段拷贝到连续缓冲，
 * 行距固定 KC，使微内核中 A 面板沿 k 完全连续 */
static void pack_a_panel(double *restrict dst,
                         const double *A, int lda,
                         int i0, int mr, int k0, int kc)
{
    for (int r = 0; r < mr; r++) {
        memcpy(dst + (size_t)r * KC,
               A + (size_t)(i0 + r) * lda + k0,
               (size_t)kc * sizeof(double));
    }
}

#if defined(__aarch64__) || defined(__ARM_NEON)

/* NEON 微内核：C(4×8) += Apanel(4×kc) × B(kc×8)
 * 每行 C 用 4 个 float64x2 寄存器，共 16 个 C 寄存器；
 * 每个 k 迭代：1 条 B 缓存行（4 寄存器）+ 4 个 A 标量 → 16 次 FMA */
static void micro_4x8(double *C, int ldc,
                      const double *Ap, /* 行距 KC 的 A 面板 */
                      const double *Bp, int ldb, /* B 面板 [kk 行, j0 列] 处 */
                      int kc)
{
    /* 加载 C 现值（跨 k 块的累加语义） */
    float64x2_t c00 = vld1q_f64(C);
    float64x2_t c01 = vld1q_f64(C + 2);
    float64x2_t c02 = vld1q_f64(C + 4);
    float64x2_t c03 = vld1q_f64(C + 6);
    float64x2_t c10 = vld1q_f64(C + (size_t)ldc);
    float64x2_t c11 = vld1q_f64(C + (size_t)ldc + 2);
    float64x2_t c12 = vld1q_f64(C + (size_t)ldc + 4);
    float64x2_t c13 = vld1q_f64(C + (size_t)ldc + 6);
    float64x2_t c20 = vld1q_f64(C + 2 * (size_t)ldc);
    float64x2_t c21 = vld1q_f64(C + 2 * (size_t)ldc + 2);
    float64x2_t c22 = vld1q_f64(C + 2 * (size_t)ldc + 4);
    float64x2_t c23 = vld1q_f64(C + 2 * (size_t)ldc + 6);
    float64x2_t c30 = vld1q_f64(C + 3 * (size_t)ldc);
    float64x2_t c31 = vld1q_f64(C + 3 * (size_t)ldc + 2);
    float64x2_t c32 = vld1q_f64(C + 3 * (size_t)ldc + 4);
    float64x2_t c33 = vld1q_f64(C + 3 * (size_t)ldc + 6);

    for (int k = 0; k < kc; k++) {
        const double *Bk = Bp + (size_t)k * ldb;
        /* B 的 8 列连续：一条 64B 缓存行，4 个寄存器 */
        float64x2_t b0 = vld1q_f64(Bk);
        float64x2_t b1 = vld1q_f64(Bk + 2);
        float64x2_t b2 = vld1q_f64(Bk + 4);
        float64x2_t b3 = vld1q_f64(Bk + 6);
        /* A 已重排：4 行面板沿 k 连续 */
        double a0 = Ap[k];
        double a1 = Ap[KC + k];
        double a2 = Ap[2 * KC + k];
        double a3 = Ap[3 * KC + k];

        c00 = vfmaq_n_f64(c00, b0, a0);
        c01 = vfmaq_n_f64(c01, b1, a0);
        c02 = vfmaq_n_f64(c02, b2, a0);
        c03 = vfmaq_n_f64(c03, b3, a0);
        c10 = vfmaq_n_f64(c10, b0, a1);
        c11 = vfmaq_n_f64(c11, b1, a1);
        c12 = vfmaq_n_f64(c12, b2, a1);
        c13 = vfmaq_n_f64(c13, b3, a1);
        c20 = vfmaq_n_f64(c20, b0, a2);
        c21 = vfmaq_n_f64(c21, b1, a2);
        c22 = vfmaq_n_f64(c22, b2, a2);
        c23 = vfmaq_n_f64(c23, b3, a2);
        c30 = vfmaq_n_f64(c30, b0, a3);
        c31 = vfmaq_n_f64(c31, b1, a3);
        c32 = vfmaq_n_f64(c32, b2, a3);
        c33 = vfmaq_n_f64(c33, b3, a3);
    }

    vst1q_f64(C, c00);
    vst1q_f64(C + 2, c01);
    vst1q_f64(C + 4, c02);
    vst1q_f64(C + 6, c03);
    vst1q_f64(C + (size_t)ldc, c10);
    vst1q_f64(C + (size_t)ldc + 2, c11);
    vst1q_f64(C + (size_t)ldc + 4, c12);
    vst1q_f64(C + (size_t)ldc + 6, c13);
    vst1q_f64(C + 2 * (size_t)ldc, c20);
    vst1q_f64(C + 2 * (size_t)ldc + 2, c21);
    vst1q_f64(C + 2 * (size_t)ldc + 4, c22);
    vst1q_f64(C + 2 * (size_t)ldc + 6, c23);
    vst1q_f64(C + 3 * (size_t)ldc, c30);
    vst1q_f64(C + 3 * (size_t)ldc + 2, c31);
    vst1q_f64(C + 3 * (size_t)ldc + 4, c32);
    vst1q_f64(C + 3 * (size_t)ldc + 6, c33);
}

/* 剩余行（不足 4 行）的 1×8 微内核（单行内访问，无需行距 ldc） */
static void micro_1x8(double *C,
                      const double *Ap, const double *Bp, int ldb, int kc)
{
    float64x2_t c0 = vld1q_f64(C);
    float64x2_t c1 = vld1q_f64(C + 2);
    float64x2_t c2 = vld1q_f64(C + 4);
    float64x2_t c3 = vld1q_f64(C + 6);

    for (int k = 0; k < kc; k++) {
        const double *Bk = Bp + (size_t)k * ldb;
        float64x2_t b0 = vld1q_f64(Bk);
        float64x2_t b1 = vld1q_f64(Bk + 2);
        float64x2_t b2 = vld1q_f64(Bk + 4);
        float64x2_t b3 = vld1q_f64(Bk + 6);
        double a = Ap[k];
        c0 = vfmaq_n_f64(c0, b0, a);
        c1 = vfmaq_n_f64(c1, b1, a);
        c2 = vfmaq_n_f64(c2, b2, a);
        c3 = vfmaq_n_f64(c3, b3, a);
    }

    vst1q_f64(C, c0);
    vst1q_f64(C + 2, c1);
    vst1q_f64(C + 4, c2);
    vst1q_f64(C + 6, c3);
}

#else /* x86_64 AVX+FMA 版本 */

/* AVX 微内核：C(4×8) += Apanel(4×kc) × B(kc×8)
 * 每行 C 用 2 个 __m256d 寄存器（8 个 double） */
static void micro_4x8(double *C, int ldc,
                      const double *Ap, const double *Bp, int ldb, int kc)
{
    __m256d c00 = _mm256_loadu_pd(C);
    __m256d c01 = _mm256_loadu_pd(C + 4);
    __m256d c10 = _mm256_loadu_pd(C + (size_t)ldc);
    __m256d c11 = _mm256_loadu_pd(C + (size_t)ldc + 4);
    __m256d c20 = _mm256_loadu_pd(C + 2 * (size_t)ldc);
    __m256d c21 = _mm256_loadu_pd(C + 2 * (size_t)ldc + 4);
    __m256d c30 = _mm256_loadu_pd(C + 3 * (size_t)ldc);
    __m256d c31 = _mm256_loadu_pd(C + 3 * (size_t)ldc + 4);

    for (int k = 0; k < kc; k++) {
        const double *Bk = Bp + (size_t)k * ldb;
        __m256d b0 = _mm256_loadu_pd(Bk);
        __m256d b1 = _mm256_loadu_pd(Bk + 4);
        __m256d va0 = _mm256_set1_pd(Ap[k]);
        __m256d va1 = _mm256_set1_pd(Ap[KC + k]);
        __m256d va2 = _mm256_set1_pd(Ap[2 * KC + k]);
        __m256d va3 = _mm256_set1_pd(Ap[3 * KC + k]);

        c00 = _mm256_fmadd_pd(va0, b0, c00);
        c01 = _mm256_fmadd_pd(va0, b1, c01);
        c10 = _mm256_fmadd_pd(va1, b0, c10);
        c11 = _mm256_fmadd_pd(va1, b1, c11);
        c20 = _mm256_fmadd_pd(va2, b0, c20);
        c21 = _mm256_fmadd_pd(va2, b1, c21);
        c30 = _mm256_fmadd_pd(va3, b0, c30);
        c31 = _mm256_fmadd_pd(va3, b1, c31);
    }

    _mm256_storeu_pd(C, c00);
    _mm256_storeu_pd(C + 4, c01);
    _mm256_storeu_pd(C + (size_t)ldc, c10);
    _mm256_storeu_pd(C + (size_t)ldc + 4, c11);
    _mm256_storeu_pd(C + 2 * (size_t)ldc, c20);
    _mm256_storeu_pd(C + 2 * (size_t)ldc + 4, c21);
    _mm256_storeu_pd(C + 3 * (size_t)ldc, c30);
    _mm256_storeu_pd(C + 3 * (size_t)ldc + 4, c31);
}

/* 剩余行（不足 4 行）的 1×8 微内核（单行内访问，无需行距 ldc） */
static void micro_1x8(double *C,
                      const double *Ap, const double *Bp, int ldb, int kc)
{
    __m256d c0 = _mm256_loadu_pd(C);
    __m256d c1 = _mm256_loadu_pd(C + 4);

    for (int k = 0; k < kc; k++) {
        const double *Bk = Bp + (size_t)k * ldb;
        __m256d b0 = _mm256_loadu_pd(Bk);
        __m256d b1 = _mm256_loadu_pd(Bk + 4);
        __m256d va = _mm256_set1_pd(Ap[k]);
        c0 = _mm256_fmadd_pd(va, b0, c0);
        c1 = _mm256_fmadd_pd(va, b1, c1);
    }

    _mm256_storeu_pd(C, c0);
    _mm256_storeu_pd(C + 4, c1);
}

#endif

/* 标量兜底：处理 C 剩余 mr 行 × 剩余 ncols 列（ncols < NR） */
static void micro_tail(double *C, int ldc,
                       const double *Ap, const double *Bp, int ldb,
                       int mr, int kc, int ncols)
{
    for (int r = 0; r < mr; r++) {
        for (int j = 0; j < ncols; j++) {
            double sum = C[(size_t)r * ldc + j];
            for (int k = 0; k < kc; k++) {
                sum += Ap[(size_t)r * KC + k] * Bp[(size_t)k * ldb + j];
            }
            C[(size_t)r * ldc + j] = sum;
        }
    }
}

void MY_MMult(int M, int N, int K,
              const double *A, int lda,
              const double *B, int ldb,
              double *C, int ldc)
{
    /* A 面板 pack 缓冲：MR 行 × KC 列，缓存行对齐 */
    double *Ap = alloc_aligned_64((size_t)MR * KC * sizeof(double));
    if (Ap == NULL) {
        fprintf(stderr, "MMult_pack_simd: allocate pack buffer failed\n");
        exit(EXIT_FAILURE);
    }

    /* 1. i 方向大分块 */
    for (int ii = 0; ii < M; ii += MC) {
        const int mc = imin(MC, M - ii);

        /* 2. k 方向分块：每个 k 块对 C 子块累加一次 */
        for (int kk = 0; kk < K; kk += KC) {
            const int kc = imin(KC, K - kk);
            const double *Bpanel = B + (size_t)kk * ldb;

            int i = 0;
            /* 3. 微内核主体：每次处理 4 行（寄存器分块） */
            for (; i + MR <= mc; i += MR) {
                pack_a_panel(Ap, A, lda, ii + i, MR, kk, kc); /* 重排 A */

                int j = 0;
                for (; j + NR <= N; j += NR) {
                    micro_4x8(C + (size_t)(ii + i) * ldc + j, ldc,
                              Ap, Bpanel + j, ldb, kc);
                }
                if (j < N) { /* 列尾部（N 不是 8 的倍数） */
                    micro_tail(C + (size_t)(ii + i) * ldc + j, ldc,
                               Ap, Bpanel + j, ldb, MR, kc, N - j);
                }
            }
            /* 剩余 1~3 行 */
            for (; i < mc; i++) {
                pack_a_panel(Ap, A, lda, ii + i, 1, kk, kc);

                int j = 0;
                for (; j + NR <= N; j += NR) {
                    micro_1x8(C + (size_t)(ii + i) * ldc + j,
                              Ap, Bpanel + j, ldb, kc);
                }
                if (j < N) {
                    micro_tail(C + (size_t)(ii + i) * ldc + j, ldc,
                               Ap, Bpanel + j, ldb, 1, kc, N - j);
                }
            }
        }
    }

    free_aligned_64(Ap);
}
