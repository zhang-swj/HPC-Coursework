/*
 * dgemm_mpi_row_split.c —— MPI 多进程并行 GEMM（实验6，原名 dgemm.c）
 *
 * C = A * B（单节点，按行划分）。主进程从 stdin 读 A、B，
 * 点对点 MPI_Send/Recv 分发给从进程；各进程计算 C 的一部分行后发回，
 * 主进程汇总输出 A、B、C。矩阵规模 N 由输入文件指定。
 *
 * 注意：矩阵用一维动态数组存储 (A[i*N+j])，保证内存连续，
 * 这样 MPI_Send/Recv 发送 N*N 个 double 就是整个矩阵。
 *
 * 编译：mpicc -O2 -o dgemm_mpi_row_split dgemm_mpi_row_split.c
 * 运行：mpirun -np 4 ./dgemm_mpi_row_split < 输入数据文件
 */
#include <stdio.h>
#include <stdlib.h>
#include "mpi.h"

/* 读取一个 NxN 矩阵，格式为 name={ ... }，存入一维数组 M */
void read_matrix(double *M, int N)
{
    int c;
    /* 跳过所有字符直到遇到 '{' */
    while ((c = getchar()) != '{')
        ;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            scanf("%lf", &M[i * N + j]);
            /* 跳过逗号和空白字符 */
            while ((c = getchar()) == ',' || c == ' ' || c == '\n' || c == '\t')
                ;
            ungetc(c, stdin);  /* 把非分隔符放回缓冲区 */
        }
    }
    /* 跳过直到遇到 '}' */
    while ((c = getchar()) != '}')
        ;
}

/* 打印一个 NxN 矩阵（一维数组存储） */
void print_matrix(const char *name, double *M, int N)
{
    printf("%s={\n", name);
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            printf("%.6e", M[i * N + j]);
            if (j < N - 1)
                printf(", ");
        }
        printf("\n");
    }
    printf("}\n");
}

int main(int argc, char *argv[])
{
    int rank, size;          /* 进程编号、进程总数 */
    int N;                   /* 矩阵阶数 */
    double *A, *B, *C;       /* 矩阵 A、B、C（一维动态数组，内存连续） */

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* ---------- 主进程读取输入 ---------- */
    if (rank == 0) {
        char buf[128];
        int dummy;
        scanf("%s", buf);          /* 跳过 "data1:" */
        scanf("%d", &N);           /* 读取 N */
        scanf("%*c");              /* 跳过 '*' */
        scanf("%d", &dummy);       /* 跳过第二个 N */
    }

    /* ---------- 先把 N 发给所有从进程（各进程需要 N 来分配内存） ---------- */
    if (rank == 0) {
        for (int r = 1; r < size; r++)
            MPI_Send(&N, 1, MPI_INT, r, 0, MPI_COMM_WORLD);
    } else {
        MPI_Recv(&N, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    /* ---------- 所有进程分配矩阵内存（一维数组，保证连续） ---------- */
    A = (double *)malloc(N * N * sizeof(double));
    B = (double *)malloc(N * N * sizeof(double));
    C = (double *)malloc(N * N * sizeof(double));

    /* 主进程读取 A、B */
    if (rank == 0) {
        read_matrix(A, N);
        read_matrix(B, N);
    }

    /* ---------- 点对点通信：主进程把 A、B 发给每个从进程 ---------- */
    if (rank == 0) {
        for (int r = 1; r < size; r++) {
            MPI_Send(A, N * N, MPI_DOUBLE, r, 1, MPI_COMM_WORLD);
            MPI_Send(B, N * N, MPI_DOUBLE, r, 2, MPI_COMM_WORLD);
        }
    } else {
        MPI_Recv(A, N * N, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(B, N * N, MPI_DOUBLE, 0, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    /* ---------- 矩阵 C 初始化为 0 ---------- */
    for (int i = 0; i < N * N; i++)
        C[i] = 0.0;

    /* ---------- 按行划分：每个进程负责 C 的 [my_start, my_end) 行 ---------- */
    int rows_per_proc = (N + size - 1) / size;  /* 向上取整，保证所有行都被覆盖 */
    int my_start = rank * rows_per_proc;
    int my_end = my_start + rows_per_proc;
    if (my_end > N)
        my_end = N;

    /* ---------- 分块计算 DGEMM: C[i][j] = sum_k A[i][k]*B[k][j] ---------- */
    for (int i = my_start; i < my_end; i++)
        for (int k = 0; k < N; k++)
            for (int j = 0; j < N; j++)
                C[i * N + j] += A[i * N + k] * B[k * N + j];

    /* ---------- 从进程把计算结果发回主进程 ---------- */
    if (rank != 0) {
        int my_rows = my_end - my_start;
        if (my_rows > 0)
            MPI_Send(&C[my_start * N], my_rows * N, MPI_DOUBLE, 0, 3, MPI_COMM_WORLD);
    } else {
        /* 主进程接收所有从进程的计算结果 */
        for (int r = 1; r < size; r++) {
            int r_start = r * rows_per_proc;
            int r_end = r_start + rows_per_proc;
            if (r_end > N)
                r_end = N;
            int r_rows = r_end - r_start;
            if (r_rows > 0)
                MPI_Recv(&C[r_start * N], r_rows * N, MPI_DOUBLE, r, 3,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        /* ---------- 主进程输出 A、B、C ---------- */
        print_matrix("A", A, N);
        print_matrix("B", B, N);
        print_matrix("C", C, N);
    }

    free(A);
    free(B);
    free(C);

    MPI_Finalize();
    return 0;
}
