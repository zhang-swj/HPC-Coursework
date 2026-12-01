#ifndef COMMON_H
#define COMMON_H

/* common.h —— 实验九：矩阵乘法单核优化，公共接口声明
 *
 * 矩阵布局：行主序（row-major）
 * 计算语义：C(M×N) += A(M×K) × B(K×N)
 * lda/ldb/ldc 为各行主序矩阵的行长度（本实验统一紧凑存储，即
 * lda=K、ldb=N、ldc=N，但实现一律按 ldc/ldb 访问以保持通用性）。
 */

#include <stddef.h>
#include <stdlib.h>

#ifdef _WIN32
#include <malloc.h> /* _aligned_malloc / _aligned_free */
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* 所有被测实现的统一接口 */
void MY_MMult(int M, int N, int K,
              const double *A, int lda,
              const double *B, int ldb,
              double *C, int ldc);

/* 参考实现（reference.c，由 Makefile 固定以 -O2 编译），
 * 仅用于生成正确性校验的基准答案 */
void ref_gemm(int M, int N, int K,
              const double *A, int lda,
              const double *B, int ldb,
              double *C, int ldc);

#ifdef __cplusplus
}
#endif

/* ---- 64 字节（缓存行）对齐分配，跨平台封装 ---- */

static inline void *alloc_aligned_64(size_t bytes)
{
    bytes = (bytes + 63) / 64 * 64;
#ifdef _WIN32
    return _aligned_malloc(bytes, 64);
#else
    {
        void *p = NULL;
        if (posix_memalign(&p, 64, bytes) != 0)
            return NULL;
        return p;
    }
#endif
}

static inline void free_aligned_64(void *p)
{
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

#endif /* COMMON_H */
