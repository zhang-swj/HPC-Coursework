/* dgemm_cblas_colmajor_3x3.c —— cblas 列主序调用教学版（实验1，原名 test_cblas_dgemm.c）
 *
 * 固定 3×3×2 小矩阵，演示 cblas_dgemm 列主序（CblasColMajor）的
 * 参数与 lda/ldb/ldc 含义，打印结果 C。实验5 问题3 要求把它改成行主序，
 * 与 dgemm_teach_3x3.c 对照可看清两种存储的下标差异。
 * 编译：gcc -o dgemm_cblas_colmajor_3x3 dgemm_cblas_colmajor_3x3.c -lopenblas
 */
#include <cblas.h>
#include <stdio.h>

#define M 3
#define N 3
#define K 2
int main()
{
  int i = 0;
  double A[M * K] = {1.0, 2.0, 1.0, -3.0, 4.0, -1.0};
  double B[K * N] = {1.0, 2.0, 1.0, -3.0, 4.0, -1.0};
  double C[M * N] = {.5, .5, .5, .5, .5, .5, .5, .5, .5};

  double alpha = 1.0;
  double beta = 2.0;

  int lda = M;
  int ldb = K;
  int ldc = M;
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);

  for (i = 0; i < 9; i++)
    printf("%lf ", C[i]);
  printf("\n");

  return 0;
}