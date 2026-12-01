/*
 * MMult_pthread.c —— pthread 多线程 + 4×4 寄存器微内核（实验4 原 mult_thread.c）
 *
 * 优化方法：pthread 创建 THREAD_NUM 个线程，按行把 C 划分给各线程；
 * 每个线程内部用 4×4 微内核（C 子块全程驻留寄存器，只在头尾各读写一次内存），
 * 行列方向不足 4 的边界单独处理。
 * 编译：make pthread2 / pthread4（加 -pthread，并分别定义 THREAD_NUM=2/4）；
 * 也可 -DTHREAD_NUM=n 自行指定线程数。
 *
 * 本文件只实现 MY_MMult 接口，不包含 main；驱动为 support/test_gemm.c。
 * 存储约定：行主序，a: M×K(lda)，b: K×N(ldb)，c: M×N(ldc)。
 */

#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include "common.h"

/* ==================== 线程参数 ==================== */
/* 线程数：可按机器调整，也可在 makefile 中用 -DTHREAD_NUM=... 覆盖 */
#ifndef THREAD_NUM
#define THREAD_NUM 2
#endif

#define BLOCK 4   /* 4x4 微内核块大小 */

/* ==================== 线程任务结构体 ==================== */
typedef struct {
    int m, n, k;
    const double *a;  int lda;
    const double *b;  int ldb;
    double *c;  int ldc;
    int tid;
    int num_threads;
} thread_arg_t;

/* ==================== 4x4 微内核 ==================== */
/*
 * 计算 C[ib:ib+4][jb:jb+4] += A[ib:ib+4][0:k] * B[0:k][jb:jb+4]
 * p 循环在内部，C 的 4x4 块全程驻留寄存器，只在头尾各读写一次内存。
 */
static inline void micro_kernel_4x4(int k, int ib, int jb,
                                    const double *a, int lda,
                                    const double *b, int ldb,
                                    double *c, int ldc)
{
    double c00 = c[(ib+0)*ldc + (jb+0)];
    double c01 = c[(ib+0)*ldc + (jb+1)];
    double c02 = c[(ib+0)*ldc + (jb+2)];
    double c03 = c[(ib+0)*ldc + (jb+3)];
    double c10 = c[(ib+1)*ldc + (jb+0)];
    double c11 = c[(ib+1)*ldc + (jb+1)];
    double c12 = c[(ib+1)*ldc + (jb+2)];
    double c13 = c[(ib+1)*ldc + (jb+3)];
    double c20 = c[(ib+2)*ldc + (jb+0)];
    double c21 = c[(ib+2)*ldc + (jb+1)];
    double c22 = c[(ib+2)*ldc + (jb+2)];
    double c23 = c[(ib+2)*ldc + (jb+3)];
    double c30 = c[(ib+3)*ldc + (jb+0)];
    double c31 = c[(ib+3)*ldc + (jb+1)];
    double c32 = c[(ib+3)*ldc + (jb+2)];
    double c33 = c[(ib+3)*ldc + (jb+3)];

    for (int p = 0; p < k; ++p) {
        double a0 = a[(ib+0)*lda + p];
        double a1 = a[(ib+1)*lda + p];
        double a2 = a[(ib+2)*lda + p];
        double a3 = a[(ib+3)*lda + p];

        double b0 = b[p*ldb + (jb+0)];
        double b1 = b[p*ldb + (jb+1)];
        double b2 = b[p*ldb + (jb+2)];
        double b3 = b[p*ldb + (jb+3)];

        c00 += a0*b0;  c01 += a0*b1;  c02 += a0*b2;  c03 += a0*b3;
        c10 += a1*b0;  c11 += a1*b1;  c12 += a1*b2;  c13 += a1*b3;
        c20 += a2*b0;  c21 += a2*b1;  c22 += a2*b2;  c23 += a2*b3;
        c30 += a3*b0;  c31 += a3*b1;  c32 += a3*b2;  c33 += a3*b3;
    }

    c[(ib+0)*ldc + (jb+0)] = c00;  c[(ib+0)*ldc + (jb+1)] = c01;
    c[(ib+0)*ldc + (jb+2)] = c02;  c[(ib+0)*ldc + (jb+3)] = c03;
    c[(ib+1)*ldc + (jb+0)] = c10;  c[(ib+1)*ldc + (jb+1)] = c11;
    c[(ib+1)*ldc + (jb+2)] = c12;  c[(ib+1)*ldc + (jb+3)] = c13;
    c[(ib+2)*ldc + (jb+0)] = c20;  c[(ib+2)*ldc + (jb+1)] = c21;
    c[(ib+2)*ldc + (jb+2)] = c22;  c[(ib+2)*ldc + (jb+3)] = c23;
    c[(ib+3)*ldc + (jb+0)] = c30;  c[(ib+3)*ldc + (jb+1)] = c31;
    c[(ib+3)*ldc + (jb+2)] = c32;  c[(ib+3)*ldc + (jb+3)] = c33;
}

/* ==================== 线程工作函数 ==================== */
/*
 * 按行分块：每个线程计算 C 的一个连续行区间 [row_start, row_end)
 * 行块内按 4x4 划分，剩余边界单独处理。
 * 不同线程写 C 的不同行，天然无数据覆盖。
 */
static void *thread_worker(void *arg)
{
    thread_arg_t *t = (thread_arg_t *)arg;

    int m = t->m, n = t->n, k = t->k;
    const double *a = t->a;  int lda = t->lda;
    const double *b = t->b;  int ldb = t->ldb;
    double *c = t->c;  int ldc = t->ldc;

    /* 按线程编号划分行块 */
    int rows_per_thread = (m + t->num_threads - 1) / t->num_threads;
    int row_start = t->tid * rows_per_thread;
    int row_end   = row_start + rows_per_thread;
    if (row_end > m) row_end = m;
    if (row_start >= m) return NULL;

    int ib;
    for (ib = row_start; ib + BLOCK <= row_end; ib += BLOCK) {
        int jb;
        for (jb = 0; jb + BLOCK <= n; jb += BLOCK) {
            micro_kernel_4x4(k, ib, jb, a, lda, b, ldb, c, ldc);
        }
        /* 列方向剩余 */
        for (; jb < n; ++jb) {
            int i;
            for (i = ib; i < ib + BLOCK && i < row_end; ++i) {
                double sum = c[i*ldc + jb];
                int p;
                for (p = 0; p < k; ++p) {
                    sum += a[i*lda + p] * b[p*ldb + jb];
                }
                c[i*ldc + jb] = sum;
            }
        }
    }

    /* 行方向剩余 */
    for (; ib < row_end; ++ib) {
        int jb;
        for (jb = 0; jb < n; ++jb) {
            double sum = c[ib*ldc + jb];
            int p;
            for (p = 0; p < k; ++p) {
                sum += a[ib*lda + p] * b[p*ldb + jb];
            }
            c[ib*ldc + jb] = sum;
        }
    }

    return NULL;
}

/* ==================== MY_MMult 接口 ==================== */
/*
 * C = A * B + C
 * 内部创建 THREAD_NUM 个子线程，按行分块并行；
 * 主线程 pthread_join 等待全部完成后再返回。
 */
void MY_MMult(int m, int n, int k,
              const double *a, int lda,
              const double *b, int ldb,
              double *c, int ldc)
{
    pthread_t threads[THREAD_NUM];
    thread_arg_t args[THREAD_NUM];

    int i;
    for (i = 0; i < THREAD_NUM; ++i) {
        args[i].m = m;
        args[i].n = n;
        args[i].k = k;
        args[i].a = a;  args[i].lda = lda;
        args[i].b = b;  args[i].ldb = ldb;
        args[i].c = c;  args[i].ldc = ldc;
        args[i].tid = i;
        args[i].num_threads = THREAD_NUM;

        if (pthread_create(&threads[i], NULL, thread_worker, &args[i]) != 0) {
            perror("pthread_create");
            exit(EXIT_FAILURE);
        }
    }

    /* 主线程停滞等待所有子线程完成 */
    for (i = 0; i < THREAD_NUM; ++i) {
        pthread_join(threads[i], NULL);
    }
}