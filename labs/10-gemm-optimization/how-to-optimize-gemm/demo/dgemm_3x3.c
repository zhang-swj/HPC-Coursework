/* dgemm_teach_3x3.c —— 行主序教学版 naive GEMM（实验1，原名 dgemm_naive.c）
 *
 * 固定 3×3×2 小矩阵，C = A*B + beta*C 后打印 A、B、C，
 * 用于入门验证行主序下 C[i][j] += A[i][p]*B[p][j] 的下标关系。
 * 编译：gcc -o dgemm_teach_3x3 dgemm_teach_3x3.c
 */
#include <stdio.h>

#define M 3
#define N 3
#define K 2

void dgemm(int m, int n, int k, int beta,
          double A[][k], double B[][n], double C[][n]){
    for(int i=0; i< m;i ++){    //C[i] 
        for(int j=0; j< n; j++){  //C[i][j]
            C[i][j] = beta*C[i][j];
            for(int p=0; p< k; p++){  
                C[i][j] += A[i][p]*B[p][j]; 
             }
        }
    }
}

void printf_matrix(int row, int col, double matrix[row][col] ){
  for(int i=0; i<row; i++){
    for(int j=0; j<col;j++){
        printf("%lf ", matrix[i][j]);
    }
    printf("\n");
  }
  printf("\n\n");
}


void main()
{
    double A[M][K] = { {1.0,  -3.0},
                      {2.0,  4.0},
                      {1.0, -1.0} };         
    double B[K][N] = { {1.0,  2.0,  1.0},
                      {-3.0, 4.0, -1.0} };  
    double C[M][N] = { {.5, .5, .5}, 
                      {.5, .5, .5},
                      {.5, .5, .5} }; 

    //C=A*B + beta*C
    dgemm(M,N,K,2, A,B,C);

    printf_matrix(M,K,A);
    printf_matrix(K,N,B);
    printf_matrix(M,N,C);
}