/*
 * dgemm_fork_2process.c —— fork 多进程演示（实验3，原名 fork_gemm.c）
 *
 * 功能：通过 fork 创建子进程，父子进程各自独立完成相同的
 *       naive GEMM (C = A*B + C) 计算（N=2048，i-k-j 循环），用于验证
 *       多进程对 CPU 利用率的提升效果（而非任务分解/结果聚合）。
 *       实验时用 top 观察两个进程各占 100% CPU，time 测 (user+sys)/real ≈ 2。
 *
 * 编译：gcc -O2 -o dgemm_fork_2process dgemm_fork_2process.c -lm
 * 运行：./dgemm_fork_2process
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/wait.h>

/* ===================== 宏定义 ===================== */
#define N 2048                  /* 矩阵规模 N x N */
#define IDX(i, j) ((i) * N + (j))   /* 行优先一维索引 */

/* ===================== 函数声明 ===================== */
static void  init_matrix(double *M, int seed);
static void  naive_gemm(const double *A, const double *B, double *C);
static double get_time_sec(void);
static int   run_one_process(const char *tag);

/*
 * 函数：init_matrix
 * 说明：使用给定种子随机初始化 N*N 矩阵，元素范围 [0, 1)。
 */
static void init_matrix(double *M, int seed)
{
    srand(seed);
    for (long i = 0; i < (long)N * N; ++i) {
        M[i] = (double)rand() / RAND_MAX;
    }
}

/*
 * 函数：naive_gemm
 * 说明：最朴素的三重循环矩阵乘法 C = A*B + C。
 *       循环顺序 i-k-j，以改善缓存局部性（仍属 naive 实现）。
 */
static void naive_gemm(const double *A, const double *B, double *C)
{
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            double a = A[IDX(i, k)];
            for (int j = 0; j < N; ++j) {
                C[IDX(i, j)] += a * B[IDX(k, j)];
            }
        }
    }
}

/*
 * 函数：get_time_sec
 * 说明：返回当前单调时钟时间（秒），用于计时。
 */
static double get_time_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/*
 * 函数：run_one_process
 * 说明：在单个进程内完成一次完整流程：
 *       分配矩阵 -> 初始化 -> 执行 naive GEMM -> 打印耗时与校验值。
 * 参数：tag 为进程标识（如 "parent" / "child"），用于区分输出。
 * 返回：0 表示成功。
 */
static int run_one_process(const char *tag)
{
    /* 1. 分配矩阵内存 */
    size_t bytes = (size_t)N * N * sizeof(double);
    double *A = (double *)malloc(bytes);
    double *B = (double *)malloc(bytes);
    double *C = (double *)malloc(bytes);
    if (!A || !B || !C) {
        fprintf(stderr, "[%s] 内存分配失败\n", tag);
        free(A); free(B); free(C);
        return -1;
    }

    /* 2. 初始化矩阵（父子进程使用不同种子，避免完全相同的访存模式） */
    int seed = (strcmp(tag, "parent") == 0) ? 20240101 : 20240102;
    init_matrix(A, seed);
    init_matrix(B, seed + 1);
    memset(C, 0, bytes);

    /* 3. 执行 naive GEMM 并计时 */
    double t0 = get_time_sec();
    naive_gemm(A, B, C);
    double t1 = get_time_sec();

    /* 4. 输出耗时与部分校验值，便于确认计算确实执行 */
    double checksum = 0.0;
    for (int i = 0; i < N; ++i) checksum += C[IDX(i, i)];

    printf("[%s] pid=%d, GEMM 耗时 = %.3f s, 对角线校验和 = %.6f\n",
           tag, (int)getpid(), t1 - t0, checksum);
    fflush(stdout);

    /* 5. 释放内存 */
    free(A); free(B); free(C);
    return 0;
}

/*
 * 函数：main
 * 说明：父进程 fork 出子进程，父子进程各自独立执行一次完整的
 *       naive GEMM 计算（重复计算），从而占用两个 CPU 核心。
 */
int main(void)
{
    printf("矩阵规模 N = %d, 双精度浮点, naive GEMM (C = A*B + C)\n", N);
    printf("启动父进程 pid = %d，准备 fork 子进程...\n\n", (int)getpid());
    fflush(stdout);

    double t_start = get_time_sec();

    /* 创建子进程 */
    pid_t pid = fork();
    if (pid < 0) {
        perror("fork 失败");
        return EXIT_FAILURE;
    }

    if (pid == 0) {
        /* ---------- 子进程分支 ---------- */
        int rc = run_one_process("child");
        _exit(rc == 0 ? EXIT_SUCCESS : EXIT_FAILURE);
    } else {
        /* ---------- 父进程分支 ---------- */
        run_one_process("parent");

        /* 等待子进程结束，回收资源 */
        int status = 0;
        waitpid(pid, &status, 0);
        if (WIFEXITED(status)) {
            printf("\n子进程正常退出，exit code = %d\n", WEXITSTATUS(status));
        } else {
            printf("\n子进程异常退出\n");
        }
    }

    double t_end = get_time_sec();
    printf("整个程序（含 fork 与并行执行）总墙钟耗时 = %.3f s\n",
           t_end - t_start);
    return EXIT_SUCCESS;
}